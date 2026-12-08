"""Test approximate FAISS indexes against exact (flat) search.

Knowledge base: train embeddings. Queries: all validation and test embeddings (crop or pad, set by --preprocess).
Ground truth: flat top-10. 
Metrics: recall@k.
Latency: one query at a time with a single FAISS thread, after a warm-up. 
Output: writes results/index_bench_<preprocess>.csv, .md and .png.
"""

import argparse
import json
import platform
import time

import faiss
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pathrag import config  # noqa: E402
from pathrag.indexes import faiss_threads  # noqa: E402
from pathrag.store import VectorStore  # noqa: E402


GT_K = 10
WARMUP = 50 # Warmup period don't count in.

# Evaluate across multiple parameters
GRID = [
    ("flat", {}, [{}]),
    ("hnsw", {"M": 32, "efConstruction": 200}, [{"efSearch": e} for e in (16, 32, 64, 128)]),
    ("ivf_flat", {"nlist": 50}, [{"nprobe": n} for n in (1, 2, 4, 8, 16)]),
    ("ivf_pq", {"nlist": 50, "m": 16, "nbits": 8}, [{"nprobe": n} for n in (1, 2, 4, 8, 16)]),
    ("lsh", {"nbits": 128}, [{}]),
    ("lsh", {"nbits": 256}, [{}]),
    ("lsh", {"nbits": 512}, [{}]),
]

# Recall@k
def recall_at(approx: np.ndarray, truth: np.ndarray, k: int) -> float:
    return float(np.mean([len(set(a[:k][a[:k] >= 0]) & set(t[:k])) / k for a, t in zip(approx, truth)]))


# Evaluate the time taken by query of each index method
def time_queries(index: faiss.Index, queries: np.ndarray, k: int) -> np.ndarray:
    for i in range(min(WARMUP, len(queries))):
        index.search(queries[i:i + 1], k)
    out = np.empty(len(queries))
    for i in range(len(queries)):
        t0 = time.perf_counter()
        index.search(queries[i:i + 1], k)
        out[i] = time.perf_counter() - t0
    return out * 1e3

# A helper function to standardize the name of the experimental setting
def label(kind: str, build: dict, search: dict) -> str:
    if kind == "hnsw":
        return f"efSearch={search['efSearch']}"
    if kind.startswith("ivf"):
        return f"nprobe={search['nprobe']}"
    if kind == "lsh":
        return f"nbits={build['nbits']}"
    return "exact"

# Compile the markdown file to save the outputs
def write_markdown(df: pd.DataFrame, path, n_queries: int, n_base: int, preprocess: str):
    lines = [
        "# Index benchmark",
        "",
        f"Knowledge base: {n_base} train images (PLIP, {preprocess}), d={config.EMBED_DIM}, cosine via inner product. "
        f"Queries: {n_queries} validation + test images. Ground truth: exact flat top-{GT_K}.",
        "",
        f"recall@k = mean |approx top-k & flat top-k| / k. Latency: one query at a time, k={GT_K}, "
        f"1 FAISS thread, {WARMUP} warm-up queries, mean and median over all queries. "
        f"Build time includes training. Size = len(faiss.serialize_index(index)).",
        "",
        f"faiss {faiss.__version__}, {platform.processor() or platform.machine()}, {platform.platform()}",
        "",
        "| kind | build params | search | recall@1 | recall@5 | recall@10 | latency mean (ms) "
        "| latency p50 (ms) | build (s) | size (KB) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples(index=False):
        lines.append(
            f"| {r.kind} | {r.build_params} | {r.setting} | {r.recall_at_1:.3f} | {r.recall_at_5:.3f} "
            f"| {r.recall_at_10:.3f} | {r.latency_ms_mean:.4f} | {r.latency_ms_p50:.4f} | {r.build_s:.3f} "
            f"| {r.index_bytes / 1024:.0f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Plot the result figures.
def plot(df: pd.DataFrame, path, preprocess: str):
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    markers = {"flat": "*", "hnsw": "o", "ivf_flat": "s", "ivf_pq": "^", "lsh": "D"}
    for kind in ["hnsw", "ivf_flat", "ivf_pq", "lsh", "flat"]:
        sub = df[df["kind"] == kind]  # rows are in sweep order (efSearch / nprobe / nbits ascending)
        ax.plot(sub["latency_ms_mean"], sub["recall_at_10"], marker=markers[kind],
                markersize=12 if kind == "flat" else 6, linestyle="none" if kind == "flat" else "-", label=kind)
        for r in sub.itertuples(index=False):
            ax.annotate(r.setting.split("=")[-1] if kind != "flat" else "flat",
                        (r.latency_ms_mean, r.recall_at_10), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("mean single-query latency (ms, log scale, 1 thread)")
    ax.set_ylabel(f"recall@{GT_K} vs flat")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"PathVQA train store (2599 x 512, {preprocess}): recall@10 vs latency")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="index kind", loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():

    # Inputs to specify the preprocess types: crop/pad
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preprocess", choices=config.PREPROCESS_MODES, default="crop")
    args = parser.parse_args()

    # Build the validation and test queries and the training DB as the knowledge base
    queries = np.ascontiguousarray(np.concatenate(
        [np.load(config.embedding_path(s, args.preprocess)) for s in config.QUERY_SPLITS]), dtype=np.float32)
    base = VectorStore.from_split(config.KB_SPLIT, args.preprocess)
    rows = []
    with faiss_threads(1): # use only 1 thread to ensure deterministic outputs
        _, truth = base.build("flat").search_positions(queries, GT_K)
        for kind, build_params, settings in GRID:
            store = VectorStore.from_split(config.KB_SPLIT, args.preprocess).build(kind, threads=1, **build_params)
            size = store.nbytes()
            for search_params in settings:# Run over each query search parameters
                store.configure(**search_params)
                _, approx = store.search_positions(queries, GT_K)
                lat = time_queries(store.index, queries, GT_K)
                rows.append({
                    "kind": kind,
                    "build_params": json.dumps(store.build_params),
                    "search_params": json.dumps(store.search_params),
                    "setting": label(kind, store.build_params, store.search_params),
                    "recall_at_1": recall_at(approx, truth, 1),
                    "recall_at_5": recall_at(approx, truth, 5),
                    "recall_at_10": recall_at(approx, truth, 10),
                    "latency_ms_mean": float(lat.mean()),
                    "latency_ms_p50": float(np.median(lat)),
                    "build_s": store.build_seconds,
                    "index_bytes": size,
                    "n_queries": len(queries),
                })
                r = rows[-1]
                print(f"{kind:<8} {r['setting']:<12} R@1 {r['recall_at_1']:.3f} R@5 {r['recall_at_5']:.3f} "
                      f"R@10 {r['recall_at_10']:.3f}  {r['latency_ms_mean']:.4f} ms  build {r['build_s']:.3f}s  "
                      f"{size / 1024:.0f} KB", flush=True)

    # Save the results and figures.
    df = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"index_bench_{args.preprocess}"  # one file set per preprocess, so crop and pad don't overwrite each other
    df.to_csv(config.RESULTS_DIR / f"{stem}.csv", index=False, float_format="%.6g")
    write_markdown(df, config.RESULTS_DIR / f"{stem}.md", len(queries), len(base.metadata), args.preprocess)
    plot(df, config.RESULTS_DIR / f"{stem}.png", args.preprocess)
    for name in (f"{stem}.csv", f"{stem}.md", f"{stem}.png"):
        print(f"-> results/{name}")


if __name__ == "__main__":
    main()
