"""Build the reference library.

Runs the three build steps in order (each one can also be run on its own):
  1. scripts/build_corpus.py   load PathVQA, find the unique images of each split, save them under
                               artifacts/images/ and write the image and QA tables (artifacts/corpus/)
  2. scripts/embed_images.py   PLIP vector for every unique image (artifacts/emb/), crop and pad variants
  3. scripts/build_index.py    FAISS vector stores over the train images: exact (flat) and HNSW
                               (artifacts/index/); each store keeps vector id -> image -> QA pairs

  python build_library.py      takes a few minutes; everything is written under artifacts/ (git-ignored)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Pipeline: Build corpus -> embed images with crop and pad -> build index
STEPS = [
    ["scripts/build_corpus.py"],
    ["scripts/embed_images.py", "--preprocess", "crop"],
    ["scripts/embed_images.py", "--preprocess", "pad"],
    ["scripts/build_index.py"],
]


def main():
    for step in STEPS:
        print(f"\n=== python {' '.join(step)}", flush=True)
        # Note: Claude proposed to use the subprocess function and the current structure, with the following prompt:
        # ' I'd like to call and run a list of scripts, please provide a template and specification on how to do these.'
        subprocess.run([sys.executable, "-X", "utf8", *step], cwd=ROOT, check=True) # Stop at the first step that fails,
    print("\nReference library is ready under artifacts/.")


if __name__ == "__main__":
    main()
