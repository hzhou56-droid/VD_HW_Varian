"""PathVQA corpus: unique images and QA tables."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from datasets import DatasetDict, load_dataset
from datasets import Image as HFImage
from PIL import Image

from . import config

PIL_EXT = {"JPEG": "jpg", "PNG": "png", "GIF": "gif", "BMP": "bmp", "TIFF": "tif", "WEBP": "webp"}
IMAGE_COLUMNS = ["image_id", "split", "first_row", "n_qa", "width", "height", "mode", "path"]
QA_COLUMNS = ["row", "image_id", "question", "answer", "answer_type"]


@dataclass(frozen=True)
class DecodedImage:
    image_id: str
    digest: str
    width: int
    height: int
    mode: str
    ext: str


def load_pathvqa() -> DatasetDict:
    return load_dataset(config.DATASET_ID)


def pixel_digest(rgb: Image.Image) -> str:
    """SHA-256 over f"{width}x{height}" followed by the RGB pixel bytes. Used to deduplicate."""
    h = hashlib.sha256()
    h.update(f"{rgb.width}x{rgb.height}".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()


def answer_type(answer) -> str:
    a = (answer or "").strip().lower()
    return a if a in ("yes", "no") else "open"


def decode_image(raw: bytes) -> DecodedImage:
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        fmt = im.format or ""
        mode = im.mode
        rgb = im.convert("RGB") # Convert to RGB to adapt PLIP.
    digest = pixel_digest(rgb) #  fingerprint of the pixels, used to find duplicate images
    ext = PIL_EXT.get(fmt, fmt.lower() or "bin")
    return DecodedImage(digest[:16], digest, rgb.width, rgb.height, mode, ext)


class DecodeCache:
    """Decodes each distinct raw byte string once and guards against image_id prefix collisions."""
    def __init__(self):
        self._by_raw: dict[bytes, DecodedImage] = {} # hash of raw bytes -> Decoded Image
        self._digest_by_id: dict[str, str] = {} # image_id -> fingerprint

    def get(self, raw: bytes) -> DecodedImage:
        key = hashlib.sha256(raw).digest()
        dec = self._by_raw.get(key) # Check byte string to determine if cached, prevent duplicates
        if dec is None:
            dec = decode_image(raw)
            seen = self._digest_by_id.setdefault(dec.image_id, dec.digest) # Check collision
            if seen != dec.digest:
                raise RuntimeError(f"image_id collision on {dec.image_id}: {seen} vs {dec.digest}")
            self._by_raw[key] = dec
        return dec

    def __len__(self) -> int:
        return len(self._by_raw)


def build_split_tables(ds, split: str, cache: DecodeCache, images_dir: Path = config.IMAGES_DIR,
                       root: Path = config.PROJECT_ROOT, batch_size: int = 512):
    """Return (images_df, qa_df) for one split and write each unique image's original bytes."""

    ds = ds.select_columns(["image", "question", "answer"]).cast_column("image", HFImage(decode=False)) 

    out_dir = Path(images_dir) / split # Create a split (train/val/test) under images_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Record the data, images and QA rows
    images: dict[str, dict] = {}
    qa_rows = []
    row = 0 # Track the number of rows
    # Process by batches
    for batch in ds.iter(batch_size=batch_size):
        for ref, question, answer in zip(batch["image"], batch["question"], batch["answer"]):
            raw = ref["bytes"]
            if raw is None:
                raise ValueError(f"{split} row {row}: no embedded image bytes (path={ref.get('path')})")
            dec = cache.get(raw)
            rec = images.get(dec.image_id)
            if rec is None:
                path = out_dir / f"{dec.image_id}.{dec.ext}"
                if not path.exists() or path.stat().st_size != len(raw):
                    path.write_bytes(raw)
                rec = {
                    "image_id": dec.image_id,
                    "split": split,
                    "first_row": row,
                    "n_qa": 0,
                    "width": dec.width,
                    "height": dec.height,
                    "mode": dec.mode,
                    "path": path.relative_to(root).as_posix(),
                }
                images[dec.image_id] = rec
            rec["n_qa"] += 1
            qa_rows.append({
                "row": row,
                "image_id": dec.image_id,
                "question": question,
                "answer": answer,
                "answer_type": answer_type(answer),
            })
            row += 1

    # Build the split table
    images_df = pd.DataFrame(list(images.values()), columns=IMAGE_COLUMNS)
    qa_df = pd.DataFrame(qa_rows, columns=QA_COLUMNS)
    return images_df, qa_df


def load_images(split: str) -> pd.DataFrame:
    return pd.read_parquet(config.images_table_path(split))


def load_qa(split: str) -> pd.DataFrame:
    return pd.read_parquet(config.qa_table_path(split))


def image_path(rel_path: str) -> Path:
    return config.PROJECT_ROOT / rel_path


def open_rgb(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")
