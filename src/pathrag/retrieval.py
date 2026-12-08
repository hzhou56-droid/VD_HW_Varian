"""
Implement the retrieval step of the RAG.
Query the train image store by dataset row, image file or text.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from . import config
from .data import image_path, load_images, load_qa, open_rgb
from .store import VectorStore

'''
Define the Query and Neighbor classes.
'''

@dataclass
class Query:
    vector: np.ndarray
    description: str
    image_path: Path | None = None
    text: str | None = None
    image_id: str | None = None
    qa: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Neighbour:
    rank: int
    score: float
    image_id: str
    first_row: int
    path: Path
    qa: list[tuple[str, str]]


class Retriever:
    '''
    Define a Retriever with an index type and a preprocess type.
    '''
    def __init__(self, index_kind: str = "flat", preprocess: str = config.DEFAULT_PREPROCESS):
        self.kind = index_kind
        self.preprocess = preprocess
        self.store = VectorStore.load(config.store_dir(index_kind, preprocess))
        meta = self.store.metadata
        self._path_by_id = dict(zip(meta["image_id"], meta["path"]))
        self._row_by_id = dict(zip(meta["image_id"], meta["first_row"]))
        qa = load_qa(config.KB_SPLIT) # Load the queries and answers from the training database

        self._qa_by_id = {iid: list(zip(g["question"], g["answer"])) for iid, g in qa.groupby("image_id", sort=False)}
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            from .embed import PLIPEncoder  # imported lazily so that only imported when the encoder is called.
            self._encoder = PLIPEncoder(preprocess=self.preprocess) # Use the PLIP Encoder with self.preprocess
        return self._encoder


    def query_row(self, split: str, row: int) -> Query:
        # Build a Query from the image of row `row` in `split`.
        qa = load_qa(split) # Load the query from a split
        if not 0 <= row < len(qa) or int(qa["row"].iloc[row]) != row: # Check that the provided row is in range
            raise ValueError(f"{split} has rows 0..{len(qa) - 1}; got {row}")
        rec = qa.iloc[row] # rec: (question, answer, image_id)
        images = load_images(split) # Reads the split's image table: (unique images, one per row).
        pos = int(np.flatnonzero(images["image_id"].to_numpy() == rec["image_id"])[0]) # Finds the position of that image_id in the image table
        vec = np.load(config.embedding_path(split, self.preprocess), mmap_mode="r")[pos] # Reads only that one vector from the embedding path file
        img_qa = qa[qa["image_id"] == rec["image_id"]] # Collects every QA of the same image.
        return Query(
            vector=np.asarray(vec, dtype=np.float32),
            description=f"{split} row {row}",
            image_path=image_path(images["path"].iloc[pos]),
            image_id=rec["image_id"],
            qa=list(zip(img_qa["question"], img_qa["answer"])),
        )


    def query_image(self, path) -> Query:
        # Read and vectorize the query image path into an Query object
        path = Path(path)
        vec = self.encoder.encode_images([open_rgb(path)])[0]
        return Query(vector=vec, description=f"image {path.name}", image_path=path)

    def query_text(self, text: str) -> Query:
        vec = self.encoder.encode_texts([text])[0] # Encode the QA
        return Query(vector=vec, description="text query", text=text)

    def neighbours(self, query: Query, k: int = config.DEFAULT_K, **search_params) -> list[Neighbour]:
        # Return the Top-k train images for one query, each with its score, file path and QA (the notes for generation).
        scores, ids = self.store.search(query.vector[None, :], k, **search_params)
        out = []
        for rank, (score, iid) in enumerate(zip(scores[0], ids[0]), start=1):
            if not iid:
                continue
            out.append(Neighbour(rank, float(score), iid, int(self._row_by_id[iid]),
                                 image_path(self._path_by_id[iid]), self._qa_by_id.get(iid, [])))
        return out