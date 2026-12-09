"""Check that the environment, models and data for this project are ready.

    python tests/test_env.py                 quick checks
    python tests/test_env.py --load-models   also load PLIP and Qwen3-VL onto the GPU

Nothing is downloaded: only the local Hugging Face cache is read.
"""
import argparse
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"  # must be set before transformers is imported
os.environ.setdefault("HF_HUB_OFFLINE", "1")       # read the local cache only, never download

REPO = Path(__file__).resolve().parents[1]
DATASET_ID = "flaviagiammarino/path-vqa"
IMAGE_ENCODER_ID = "vinid/plip"
GENERATOR_ID = "Qwen/Qwen3-VL-2B-Instruct"

failures = []


def report(name: str, ok: bool, detail: str = ""):
    if not ok:
        failures.append(name)
    print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)


def check(name: str):
    """Run a check function and report it as FAIL (with the error) if it raises."""
    def wrap(fn):
        def run():
            try:
                fn()
            except Exception as e:  # report every failure instead of stopping at the first one
                report(name, False, f"{type(e).__name__}: {e}")
        return run
    return wrap


@check("Python version")
def check_python():
    report("Python 3.11", sys.version_info[:2] == (3, 11), sys.version.split()[0])


@check("packages")
def check_packages():
    for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "--")):
            continue
        name, wanted = line.split("==")
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = None
        report(f"package {name}", installed == wanted, f"installed {installed}, required {wanted}")


@check("repository path")
def check_path():
    report("repository path is ASCII-only (needed by FAISS on Windows)", str(REPO).isascii(), str(REPO))


@check("project package")
def check_project_package():
    # The stage scripts import the project code as the package "pathrag" (installed by "pip install -e .").
    from pathrag import config
    report("pathrag package points to this repository", config.PROJECT_ROOT.resolve() == REPO,
           str(config.PROJECT_ROOT))


@check("CUDA GPU")
def check_gpu():
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report("CUDA GPU", True, f"{props.name}, {props.total_memory / 2**30:.1f} GB")
    else:
        report("CUDA GPU", False, "torch.cuda.is_available() is False")


@check("Hugging Face cache")
def check_cache():
    from huggingface_hub import scan_cache_dir
    cached = {(r.repo_type, r.repo_id): r.size_on_disk for r in scan_cache_dir().repos}
    for kind, repo_id in (("dataset", DATASET_ID), ("model", IMAGE_ENCODER_ID), ("model", GENERATOR_ID)):
        size = cached.get((kind, repo_id))
        report(f"{kind} {repo_id} downloaded", size is not None,
               f"{size / 1e9:.2f} GB in cache" if size else "missing: run once with internet access")


@check("dataset loads")
def check_dataset():
    from datasets import load_dataset
    ds = load_dataset(DATASET_ID)
    report("dataset loads from the cache", True, ", ".join(f"{s}: {len(ds[s])} rows" for s in ds))


@check("FAISS")
def check_faiss():
    import faiss
    import numpy as np
    vectors = np.eye(4, 8, dtype="float32")
    index = faiss.IndexFlatIP(8)
    index.add(vectors)
    _, ids = index.search(vectors[:1], 1)
    report("FAISS add / search", int(ids[0, 0]) == 0, f"faiss {faiss.__version__}")


@check("models load on the GPU")
def check_models():
    import torch
    from transformers import AutoProcessor, CLIPModel, CLIPProcessor, Qwen3VLForConditionalGeneration
    CLIPProcessor.from_pretrained(IMAGE_ENCODER_ID)
    plip = CLIPModel.from_pretrained(IMAGE_ENCODER_ID).to("cuda")
    report("PLIP loads on the GPU", True, f"{sum(p.numel() for p in plip.parameters()) / 1e6:.0f}M parameters")
    del plip
    torch.cuda.empty_cache()
    AutoProcessor.from_pretrained(GENERATOR_ID)
    generator = Qwen3VLForConditionalGeneration.from_pretrained(GENERATOR_ID, dtype=torch.bfloat16).to("cuda")
    report("Qwen3-VL loads on the GPU", True, f"{torch.cuda.memory_allocated() / 2**30:.1f} GB of GPU memory in use")
    del generator


def main():
    parser = argparse.ArgumentParser(description="Check the project environment.")
    parser.add_argument("--load-models", action="store_true", help="also load PLIP and Qwen3-VL onto the GPU")
    args = parser.parse_args()

    for run in (check_python, check_packages, check_path, check_project_package, check_gpu, check_cache,
                check_dataset, check_faiss):
        run()
    if args.load_models:
        check_models()

    print("\nAll checks passed." if not failures else f"\n{len(failures)} check(s) failed: {', '.join(failures)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
