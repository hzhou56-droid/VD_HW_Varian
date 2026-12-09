"""
This script provides the implementation of the text generation with Qwen3-VL.

I implemented Qwen3-VL to describe a query image.

Here, we implemented the function describe_prompt() to buildd the prompt, and describe() writes the description shown to the user.

The three modes are:
  rag_image   the query image + question-answer notes of the retrieved reference images
  rag_text    only the notes (it never sees the query image)
  image_only  only the query image (no retrieval)

The rag_text and image_only serve as ablation studies.
"""
from __future__ import annotations

import os

os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"  # must be set before transformers is imported

import re  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

from . import config  # noqa: E402

# Describe the Task to the Qwen model and its introduction prompt
DESCRIBE_TASK = ("Write a short description (3 to 5 sentences) of the query image for a pathology student: "
                 "the organ or tissue, the main microscopic or gross findings, and the most likely diagnosis "
                 "if it can be inferred.")

NOTES_INTRO = ("Reference notes. These are question-answer pairs about the {k} images in a reference library "
               "that look most similar to the query image. They describe those reference images, which may "
               "differ from the query image.")


def shrink(img: Image.Image, max_side: int = config.GEN_MAX_SIDE) -> Image.Image:
    """Create a RGB copy whose longer side is at most max_side (fewer image tokens, faster generation)."""
    img = img.convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                         Image.Resampling.BICUBIC)
    return img


def describe_prompt(mode: str, notes: str | None, k: int) -> str:
    """Prepare the prompts for each mode."""
    if mode == "image_only": # Only the pathology image is and the example task is provided
        return "The image above is the query image, a pathology image. " + DESCRIBE_TASK
    
    intro = NOTES_INTRO.format(k=k) # Intro is used for the other two types of modes
    if mode == "rag_image": # Query Pathology image + retrieval are both provided
        return (f"The image above is the query image, a pathology image.\n\n{intro}\n\n{notes}\n\n"
                f"{DESCRIBE_TASK} Base the description on what you see in the query image; use a reference note "
                f"only where it agrees with the image.")
    
    if mode == "rag_text": # Only the retrieval are available.
        return (f"You cannot see the query image, a pathology image.\n\n{intro}\n\n{notes}\n\n"
                f"{DESCRIBE_TASK} Infer it from the reference notes; prefer findings that several reference "
                f"images share.")


def normalise(text: str) -> str:
    """Normalize a text: Lower case, no surrounding punctuation, single spaces."""
    text = re.sub(r"\s+", " ", str(text).strip().lower())
    return text.strip(" .,:;!?\"'()[]")


class Describer:
    """Qwen3-VL wrapper.
    
    Call describe() to  write the description of a query image.
    """
    def __init__(self, model_id: str = config.GEN_MODEL_ID, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        # accelerate is not installed, so move the model with .to() instead of device_map="auto".
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"  # batched generation needs the padding on the left

    @torch.inference_mode()
    def _generate(self, conversations: list[list[dict]], max_new_tokens: int, repetition_penalty: float = 1.0) -> list[str]:
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"padding": True}).to(self.device) # Convert to QWen compatible format
        
        # Set do_sample=False to apply Greedy Decoding so the same input always gives the same text.
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  repetition_penalty=repetition_penalty)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]  # drop the prompt, keep only the answer
        return [t.strip() for t in self.processor.batch_decode(new_tokens, skip_special_tokens=True)] # Decode the token to text

    def describe(self, mode: str, image: Image.Image | None = None, notes: str | None = None, k: int = 0, max_new_tokens: int = 200) -> tuple[str, str]:
        """Given the modes and input images and the retrievel results (notes), Return (description, prompt text)."""
        prompt = describe_prompt(mode, notes, k)
        content = []
        if mode in ("rag_image", "image_only"):
            content.append({"type": "image", "image": shrink(image)})
        content.append({"type": "text", "text": prompt})
        # Greedy decoding with a 2B model can loop on one sentence; a mild penalty on repeated tokens stops that.
        text = self._generate([[{"role": "user", "content": content}]], max_new_tokens, repetition_penalty=1.1)[0]
        return text, prompt
