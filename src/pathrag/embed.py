"""PLIP (vinid/plip) image and text encoder built on transformers CLIPModel / CLIPProcessor."""
from __future__ import annotations

import os

os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"  # must be set before transformers is imported

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import CLIPModel, CLIPProcessor  # noqa: E402

from . import config  # noqa: E402


def to_embedding(out) -> torch.Tensor:
    """Return the projected embedding from get_image_features / get_text_features.
    """
    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    if pooled is None:
        raise TypeError(f"cannot find projected embedding in {type(out).__name__}")
    return pooled


def pad_to_square(img: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    """Pad an RGB image to a square canvas, centred, and with a white background."""

    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


class PLIPEncoder:
    """Encodes PIL images and strings into L2-normalised float32 vectors of shape (n, 512).

    preprocess="crop" resizes shortest side to 224, centre crop.
    preprocess="pad" pads the RGB image to a white square.
    """

    def __init__(self, model_id: str = config.MODEL_ID, preprocess: str = config.DEFAULT_PREPROCESS,
                 device: str | None = None, batch_size: int = config.BATCH_SIZE):
        if preprocess not in config.PREPROCESS_MODES:
            raise ValueError(f"preprocess must be one of {config.PREPROCESS_MODES}, got {preprocess!r}")
        
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.preprocess = preprocess
        self.batch_size = batch_size
        self.dim = int(self.model.config.projection_dim)

    def _prepare(self, images) -> list[Image.Image]:
        out = []
        for im in images:
            rgb = im.convert("RGB")
            if self.preprocess == "pad":
                rgb = pad_to_square(rgb)
            out.append(rgb)
        return out

    def _finish(self, chunks) -> np.ndarray:
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)

    @torch.inference_mode()
    def encode_images(self, images) -> np.ndarray:
        images = list(images)
        chunks = []
        for i in range(0, len(images), self.batch_size):
            batch = self._prepare(images[i:i + self.batch_size])
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            emb = to_embedding(self.model.get_image_features(pixel_values=inputs["pixel_values"]))
            chunks.append(torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy())
        return self._finish(chunks)

    @torch.inference_mode()
    def encode_texts(self, texts) -> np.ndarray:
        texts = [texts] if isinstance(texts, str) else list(texts)
        chunks = []
        for i in range(0, len(texts), self.batch_size):
            inputs = self.processor(text=texts[i:i + self.batch_size], padding=True, truncation=True,
                                    max_length=77, return_tensors="pt").to(self.device)
            emb = to_embedding(self.model.get_text_features(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]))
            chunks.append(torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy())
        return self._finish(chunks)
