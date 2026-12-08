"""FAISS index construction and search-time parameters.

Five index kinds were implemented: flat (exact search), hnsw, ivf_flat, ivf_pq and lsh.
All of them work on L2-normalised vectors.
"""
from __future__ import annotations

import logging
import math
from contextlib import contextmanager

import faiss
import numpy as np

from . import config

log = logging.getLogger(__name__)

# The list of 5 index types and their default configurations
# use flat (exact search) by default.
KINDS = ("flat", "hnsw", "ivf_flat", "ivf_pq", "lsh")
BUILD_DEFAULTS = {
    "flat": {},
    "hnsw": {"M": 32, "efConstruction": 200},
    "ivf_flat": {"nlist": 50},
    "ivf_pq": {"nlist": 50, "m": 16, "nbits": 8},
    "lsh": {"nbits": 256},
}
SEARCH_DEFAULTS = {
    "flat": {},
    "hnsw": {"efSearch": 64},
    "ivf_flat": {"nprobe": 8},
    "ivf_pq": {"nprobe": 8},
    "lsh": {},
}


@contextmanager
def faiss_threads(n: int | None):
    """Temporarily set the number of OpenMP threads FAISS uses"""
    if n is None:
        yield
        return
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(n)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(previous)


def _check_params(kind: str, params: dict, allowed: dict, what: str):
    """Check that kind is a known index kind and every key in params is a legal build/search parameter."""
    if kind not in KINDS:
        raise ValueError(f"unknown index kind {kind!r}; expected one of {KINDS}")
    unknown = set(params) - set(allowed[kind])
    if unknown:
        raise ValueError(f"unknown {what} parameters for {kind}: {sorted(unknown)}")


def _ivf_pq(x: np.ndarray, nlist: int, m: int, nbits: int) -> tuple[faiss.Index, int]:
    """Train IVF-PQ, retry with fewer bits per code on failure (e.g. too few training vectors).
    
    x: training vector;
    nlist: number of IVF clsuters;
    m: num of subvectors;
    nbits: number of bits for each subvector.
    """
    d = x.shape[1]
    requested = nbits

    # k-means training fails when there are fewer training points than centroids (2**nbits per sub-vector),
    # so each failed training retries with one bit less per code (half as many centroids).
    while nbits >= 1:
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
        index.cp.seed = config.SEED
        index.pq.cp.seed = config.SEED
        try:
            index.train(x) #Try to build the inddex with the current nbits
        except RuntimeError as exc:
            log.warning("ivf_pq training failed with nbits=%d (%s); retrying with nbits=%d",
                        nbits, str(exc).splitlines()[0], nbits - 1)
            nbits -= 1 # Reduce by 1 (cut the number of centroids by half) if failed.
            continue
        if nbits != requested:
            log.warning("ivf_pq: reduced bits per code from %d to %d", requested, nbits)
        return index, nbits
    raise RuntimeError("ivf_pq training failed for every nbits from %d down to 1" % requested)


def build_index(kind: str, vectors: np.ndarray, threads: int | None = 1, **params) -> tuple[faiss.Index, dict]:
    """
    Create, train (if needed) and fill an index. Returns (index, effective build parameters).

    vectors: PLIP vectors;
    threads: number of threads used when building the index;

    Return the built index and the hyperparameters

    Set threads = 1 for deterministic results and reproduction.

    """
    _check_params(kind, params, BUILD_DEFAULTS, "build") # Check the validity of the parameters; Error will be raised.
    p = {**BUILD_DEFAULTS[kind], **params} # Load the hyperparameters
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    d = x.shape[1]

    with faiss_threads(threads): # Build the index based on the kind
        if kind == "flat":
            index = faiss.IndexFlatIP(d)
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(d, int(p["M"]), faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = int(p["efConstruction"])
        elif kind == "ivf_flat":
            quantizer = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFFlat(quantizer, d, int(p["nlist"]), faiss.METRIC_INNER_PRODUCT)
            index.cp.seed = config.SEED
            index.train(x)
        elif kind == "ivf_pq":
            index, p["nbits"] = _ivf_pq(x, int(p["nlist"]), int(p["m"]), int(p["nbits"]))
        else:
            index = faiss.IndexLSH(d, int(p["nbits"]))
            if not index.is_trained:
                index.train(x)
        index.add(x)
    return index, p


def set_search_params(index: faiss.Index, kind: str, **params) -> dict:
    """Apply query-time parameters (efSearch for hnsw, nprobe for ivf_*). Returns the effective values."""
    _check_params(kind, params, SEARCH_DEFAULTS, "search") # Check validity
    p = {**SEARCH_DEFAULTS[kind], **params} # Load and set the hyperparameters

    if kind == "hnsw":
        index.hnsw.efSearch = int(p["efSearch"])
    elif kind in ("ivf_flat", "ivf_pq"):
        index.nprobe = int(p["nprobe"])
    return p


def hamming_to_cosine(hamming: np.ndarray, nbits: int) -> np.ndarray:
    """Convert Hamming distances between LSH codes to approximate cosine similarity: cos(pi * hamming / nbits)."""
    return np.cos(math.pi * np.asarray(hamming, dtype=np.float32) / nbits).astype(np.float32)


def index_nbytes(index: faiss.Index) -> int:
    """Size of the index in bytes."""
    return int(faiss.serialize_index(index).nbytes)
