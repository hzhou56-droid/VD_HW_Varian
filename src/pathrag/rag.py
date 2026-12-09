"""
This script implements the full implementation of the RAG pipeline

The full RAG query consist of: query image -> similar library images -> their QA text -> generated description.

"""
from __future__ import annotations

from dataclasses import dataclass

from . import config
from .data import open_rgb
from .retrieval import Neighbour, Query, Retriever


def format_notes(neighbours: list[Neighbour]) -> str:
    """
    Build the notes. One block is assigned to each retrieved image, and each answer stays next to its question."""
    blocks = []
    for n in neighbours: # Each neighbor QA is added to the notes.
        lines = [f"Reference image {n.rank} (similarity {n.score:.2f}):"]
        lines += [f"- Q: {q} A: {a}" for q, a in n.qa]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


@dataclass
class RAGResult:
    # A class that stores the result of one RAG query: the query, what Qwen was given, and its response
    query: Query  # the query image (or dataset row) and its vector
    mode: str  # rag_image, rag_text or image_only
    neighbours: list[Neighbour]   # the k retrieved library images with their QA (also retrieved for image_only, but not shown to Qwen)
    notes: str | None  # the neighbours' QA formatted as notes for Qwen; None for image_only
    prompt: str  # the text prompt given to Qwen
    description: str  # the description Qwen wrote


class RAGPipeline:
    '''
    The RAG Pipeline consists of a (1) retriever ; (2) Describer (QWen3)
    '''
    def __init__(self, index_kind: str = "flat", preprocess: str = config.DEFAULT_PREPROCESS, describer=None):
        self.retriever = Retriever(index_kind, preprocess)
        self._describer = describer

    @property
    def describer(self):
        if self._describer is None:
            from .generate import Describer  # imported lazily, loads the 2B generation model.
            self._describer = Describer()
        return self._describer

    def run(self, query: Query, mode: str = "rag_image", k: int = config.DEFAULT_K) -> RAGResult:
        neighbours =self.retriever.neighbours(query, k)
        notes = format_notes(neighbours) if mode != "image_only" else None # Structure the Notes
        image = open_rgb(query.image_path) if query.image_path is not None else None # Open and load the image
        description, prompt = self.describer.describe(mode, image=image, notes=notes, k=len(neighbours)) # Feed the image and notes to the describer
        return RAGResult(query, mode, neighbours, notes, prompt, description)
