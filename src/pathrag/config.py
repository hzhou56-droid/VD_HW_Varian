"""Project-wide constants and paths."""

import os
from pathlib import Path

# config.py -> pathrag -> src -> project root; PATHRAG_ROOT overrides it.
PROJECT_ROOT = Path(os.environ.get("PATHRAG_ROOT", Path(__file__).resolve().parents[2]))

DATASET_ID = "flaviagiammarino/path-vqa"
MODEL_ID = "vinid/plip"
SPLITS = ("train", "validation", "test")
QUERY_SPLITS = ("validation", "test")
KB_SPLIT = "train"

EMBED_DIM = 512
DEFAULT_K = 5
BATCH_SIZE = 64
SEED = 0

PREPROCESS_MODES = ("crop", "pad")
DEFAULT_PREPROCESS = "crop"

# Generation and evaluation
GEN_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct" # Selected Qwen becaused it is lightweighted and runnable locally.
GEN_MAX_SIDE = 448 # query images are shrunk to at most this many pixels on the longer side
GEN_MODES = ("rag_image", "rag_text", "image_only") # Full RAG and ablation studies.
NEAR_DUP_COS = 0.95 # filter querys whose top-1 library image has cosine >= .95, to remove near-duplicate

# Expected sizes (dataset card and earlier sanity check); Split by approximately 3:1:1.
EXPECTED_UNIQUE_IMAGES = {"train": 2599, "validation": 832, "test": 858}
EXPECTED_QA_ROWS = {"train": 19654, "validation": 6259, "test": 6719}

# Directories
RESULTS_DIR = PROJECT_ROOT / "results"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
IMAGES_DIR = ARTIFACTS_DIR / "images"
CORPUS_DIR = ARTIFACTS_DIR / "corpus"
EMB_DIR = ARTIFACTS_DIR / "emb"
INDEX_DIR = ARTIFACTS_DIR / "index"


def images_table_path(split: str) -> Path:
    return CORPUS_DIR / f"images_{split}.parquet"


def qa_table_path(split: str) -> Path:
    return CORPUS_DIR / f"qa_{split}.parquet"


def embedding_path(split: str, preprocess: str) -> Path:
    return EMB_DIR / f"{split}_{preprocess}.npy"


def store_dir(kind: str, preprocess: str, split: str = KB_SPLIT) -> Path:
    return INDEX_DIR / f"{split}_{kind}_{preprocess}"
