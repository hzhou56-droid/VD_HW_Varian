"""PathVQA retrieval: image corpus, PLIP embeddings and FAISS vector stores."""
import os

# vinid/plip ships only pytorch_model.bin. Without this, transformers starts a
# background thread that asks the safetensors-convert Space to open a PR on the repo.
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"

__version__ = "0.1.0"
