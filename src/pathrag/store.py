from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from . import config
from .data import load_images
from .indexes import build_index, hamming_to_cosine, index_nbytes, set_search_params

# Constant fill suffixes
INDEX_FILE = "index.faiss"
META_FILE = "metadata.parquet"
INFO_FILE = "store.json"


# Save and load a FAISS index; fall back to Python file I/O for non-ASCII paths
def _write_index(index: faiss.Index, path: Path) -> None:
    if str(path).isascii():
        faiss.write_index(index, str(path))
    else:
        path.write_bytes(faiss.serialize_index(index).tobytes())


def _read_index(path: Path) -> faiss.Index:
    if str(path).isascii():
        return faiss.read_index(str(path))
    return faiss.deserialize_index(np.frombuffer(path.read_bytes(), dtype=np.uint8))


class VectorStore:
    """    
    VectorStore (or The Knowledge Base) stores the 2,599 library image vectors together with each image's record.
    A search returns image ids and it is built and saved once, then loaded by every script that 
    needs similar images: query.py (the 5 neighbours for one query), evaluate.py (neighbours 
    for all 858 test images), and the benchmarks (comparing the five index types).

    VectorStore encapsulates all of the build / search / save / load methods for every index type,
    so switching from flat to HNSW only changes one argument.

    In particular, vector id i corresponds to row i of `metadata`, and each search returns ids from `id_column`.
    """

    def __init__(self, metadata: pd.DataFrame, vectors: np.ndarray | None = None, id_column: str = "image_id"):
        if vectors is not None and len(vectors) != len(metadata):
            raise ValueError(f"{len(vectors)} vectors but {len(metadata)} metadata rows")
        self.metadata = metadata.reset_index(drop=True)
        self.vectors = None if vectors is None else np.ascontiguousarray(vectors, dtype=np.float32)
        self.id_column = id_column
        self._ids = self.metadata[id_column].to_numpy(dtype=object)
        self.index: faiss.Index | None = None
        self.kind: str | None = None
        self.build_params: dict = {}
        self.search_params: dict = {}
        self.build_seconds: float | None = None

    @classmethod
    def from_split(cls, split: str = config.KB_SPLIT, preprocess: str = config.DEFAULT_PREPROCESS) -> "VectorStore":
        '''
        Build VectorStore from splits (train/val/test)
        '''
        return cls(load_images(split), np.load(config.embedding_path(split, preprocess)))

    def __len__(self) -> int:
        return 0 if self.index is None else int(self.index.ntotal)

    def build(self, kind: str, threads: int | None = 1, **params) -> "VectorStore":
        if self.vectors is None:
            raise RuntimeError("no vectors to build from (store was loaded from disk)")
        t0 = time.perf_counter() # Track the time
        self.index, self.build_params = build_index(kind, self.vectors, threads=threads, **params) # Build the index for the VS
        self.build_seconds = time.perf_counter() - t0

        self.kind = kind
        self.search_params = set_search_params(self.index, kind)
        return self

    def configure(self, **search_params) -> dict:
        # Update the query search parameters
        self.search_params = set_search_params(self.index, self.kind, **search_params)
        return self.search_params

    def search_positions(self, queries: np.ndarray, k: int = config.DEFAULT_K, **search_params):
        """Return (scores, vector ids) of the top k results (vector ids are -1 where fewer than k results)."""
        if self.index is None:
            raise RuntimeError("index not built or loaded yet")
        if search_params:
            self.configure(**search_params) # Specify the query search parameters

        # Search the top-k positions
        q = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        dist, pos = self.index.search(q, k)
        scores = hamming_to_cosine(dist, self.index.nbits) if self.kind == "lsh" else dist.astype(np.float32)
        scores = np.where(pos < 0, np.nan, scores).astype(np.float32)
        return scores, pos


    def search(self, queries: np.ndarray, k: int = config.DEFAULT_K, **search_params):
        """
        Based on the scores and vector_ids that search_positions returned,
        return (scores, image_ids) of shape (n_queries, k); missing results have id "" and score NaN."""
        scores, pos = self.search_positions(queries, k, **search_params) # Return the vector ids
        ids = np.where(pos < 0, "", self._ids[np.clip(pos, 0, None)]) # Translate the vector ids to image ids.
        return scores, ids

    def nbytes(self) -> int:
        '''
        Measure the size of the index
        '''
        return index_nbytes(self.index)


    def save(self, directory) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        _write_index(self.index, directory / INDEX_FILE)
        self.metadata.to_parquet(directory / META_FILE, index=False)
        info = {
            "kind": self.kind,
            "build_params": self.build_params,
            "search_params": self.search_params,
            "id_column": self.id_column,
            "ntotal": len(self),
            "dim": int(self.index.d),
            "faiss_version": faiss.__version__,
        }
        (directory / INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
        return directory

    @classmethod
    def load(cls, directory) -> "VectorStore":
        directory = Path(directory)
        info = json.loads((directory / INFO_FILE).read_text(encoding="utf-8"))
        store = cls(pd.read_parquet(directory / META_FILE), id_column=info["id_column"])
        store.index = _read_index(directory / INDEX_FILE)
        if store.index.ntotal != len(store.metadata):
            raise ValueError(f"index has {store.index.ntotal} vectors but metadata has {len(store.metadata)} rows")
        store.kind = info["kind"]
        store.build_params = info["build_params"]
        store.search_params = set_search_params(store.index, store.kind, **info["search_params"])
        return store
