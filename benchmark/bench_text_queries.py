"""Do the search indexes work as well for text queries as for image queries?

We compared searching the train images in two ways:
  - with an image: each validation/test image (the same queries as bench_index.py)
  - with text: each distinct validation/test question, turned into a vector by PLIP

For both, exact search gives the correct top-10. For every faster index we check how much of that
top-10 it finds, how far off its wrong answers are, and how long one search takes.

Results are saved in results/text_query_bench_<preprocess>.md (tables to read) and two CSV files next to it
(text_query_bench_<preprocess>.csv, text_query_stats_<preprocess>.csv).

The question vectors are saved in artifacts/emb/, so the next run does not have to encode them again.
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_index import GT_K, WARMUP, label, recall_at, time_queries  # noqa: E402
from pathrag import config  # noqa: E402
from pathrag.data import load_qa  # noqa: E402
from pathrag.indexes import faiss_threads  # noqa: E402
from pathrag.store import VectorStore  # noqa: E402
from pathrag.embed import PLIPEncoder  # noqa: E402

# Indexes and settings to test. I added a few extra search settings than in bench_index.py(efSearch 8 and 256, nprobe 32)
# because text queries need more search effort.
GRID = [
    ("flat", {}, [{}]),
    ("hnsw", {"M": 32, "efConstruction": 200}, [{"efSearch": e} for e in (8, 16, 32, 64, 128, 256)]),
    ("ivf_flat", {"nlist": 50}, [{"nprobe": n} for n in (1, 2, 4, 8, 16, 32)]),
    ("ivf_pq", {"nlist": 50, "m": 16, "nbits": 8}, [{"nprobe": n} for n in (1, 2, 4, 8, 16)]),
    ("lsh", {"nbits": 128}, [{}]),
    ("lsh", {"nbits": 256}, [{}]),
    ("lsh", {"nbits": 512}, [{}]),
]


# Row names for the statistics table in the report. The entries in INT_STATS are whole numbers.
INT_STATS = {"n_queries", "distinct_base_in_top10", "max_occurrence_in_top10"}
STAT_LABELS = {
    "n_queries": "queries",
    "cos_to_base_mean": "mean cosine to the mean train direction",
    "top1_cos_mean": "mean top-1 cosine",
    "top10_cos_mean": f"mean top-{GT_K} cosine",
    "spread_1_to_10_median": f"median (top-1 minus top-{GT_K} cosine)",
    "margin_10_to_11_median": f"median (top-{GT_K} minus top-{GT_K + 1} cosine)",
    "distinct_base_in_top10": f"distinct train images in any top-{GT_K}",
    "top1pct_base_share_of_top10_slots": f"share of top-{GT_K} slots held by the 1% most frequent train images",
    "max_occurrence_in_top10": f"top-{GT_K} lists that the most frequent train image appears in",
}


def load_questions() -> tuple[list[str], int]:
    """Get every distinct validation/test question, plus the total number of QA rows.
    Some questions occur multiple times, we keep each question once, so that a few common questions do not decide the averages.
    """
    qa = pd.concat([load_qa(s) for s in config.QUERY_SPLITS], ignore_index=True)
    return [str(q) for q in pd.unique(qa["question"].astype(str).str.strip())], len(qa)


def question_embeddings(questions: list[str]) -> np.ndarray:
    """Embed the questions into PLIP vectors, or load the vectors saved by an earlier run.
    The saved vectors are only used if they came from the same model and exactly the same question list.
    """
    stem = "questions_" + "_".join(config.QUERY_SPLITS) # Concatenate the file name, e.g. questions_validation_test
    vec_path, meta_path = config.EMB_DIR / f"{stem}.npy", config.EMB_DIR / f"{stem}.json"
    meta = {"model_id": config.MODEL_ID, "questions": questions} # Metadata
    if vec_path.exists() and meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) == meta:
        return np.load(vec_path) # Check and load if already existed
    emb = PLIPEncoder().encode_texts(questions) # Embed otherwise and save it.
    vec_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, emb)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return emb


def exact_ranks(queries: np.ndarray, base: np.ndarray) -> np.ndarray:
    """For each query, sort all train images from most to least similar.
        ranks[i, j] is the index of train image j in query i's list (0 = most similar).
    """
    order = np.argsort(-(queries @ base.T), axis=1, kind="stable") # Sort by cosine similarity
    ranks = np.empty_like(order)
    ranks[np.arange(len(queries))[:, None], order] = np.arange(base.shape[0])[None, :] # provide the 'rank' of each image
    return ranks


def depth(pos: np.ndarray, ranks: np.ndarray) -> dict:
    """
    Return the hit rates at the top 20, 50 cutoffs, and the rate lies outside the top 100.

    Enable
    """
    
    valid = pos >= 0 # -1 means an empty slot which counts as a miss.
    r = np.take_along_axis(ranks, np.clip(pos, 0, None), axis=1)
    return {"within_top20": float(np.mean(valid & (r < 20))),
            "within_top50": float(np.mean(valid & (r < 50))),
            "beyond_top100": float(np.mean(valid & (r >= 100)))}


def describe(name: str, q: np.ndarray, base: np.ndarray, scores: np.ndarray, pos: np.ndarray) -> dict:
    """A few simple numbers that describe one set of queries, based on exact search."""
    # The direction of the "average" train image.
    mean_dir = base.mean(0) / np.linalg.norm(base.mean(0))
    # For each train image: number of times of' top-10 that it showed up
    counts = np.bincount(pos[:, :GT_K].ravel(), minlength=len(base))
    ranked = np.sort(counts)[::-1]
    return {
        "query_set": name,
        "n_queries": len(q),
        "cos_to_base_mean": float(np.mean(q @ mean_dir)),
        "top1_cos_mean": float(scores[:, 0].mean()),
        "top10_cos_mean": float(scores[:, GT_K - 1].mean()),
        "spread_1_to_10_median": float(np.median(scores[:, 0] - scores[:, GT_K - 1])),
        "margin_10_to_11_median": float(np.median(scores[:, GT_K - 1] - scores[:, GT_K])),
        "distinct_base_in_top10": int((counts > 0).sum()),
        "top1pct_base_share_of_top10_slots": float(ranked[:max(1, len(base) // 100)].sum() / counts.sum()),
        "max_occurrence_in_top10": int(ranked[0]),
    }


def write_markdown(df: pd.DataFrame, stats: pd.DataFrame, path: Path, preprocess: str, n_base: int,
                   n_qa: int, base_cos: float):
    """Helper function to compile the markdown report; GPT wrote this function"""
    st = stats.set_index("query_set")
    n_img, n_txt = int(st.loc["image", "n_queries"]), int(st.loc["text", "n_queries"])
    lines = [
        "# Text vs image queries",
        "",
        f"Knowledge base: {n_base} train images (PLIP, {preprocess}), d={config.EMBED_DIM}, cosine via inner product. "
        f"Image queries: {n_img} validation + test images. Text queries: {n_txt} unique validation + test questions "
        f"(from {n_qa} QA rows), PLIP text embeddings. Each query set has its own ground truth: exact flat top-{GT_K}.",
        "",
        f"recall@k = mean |approx top-k & flat top-k| / k. within top-N = share of the {GT_K} returned slots holding "
        f"an item whose exact rank is <= N (empty slots count as misses); beyond top-100 = share with exact rank "
        f"> 100. Latency: one query at a time, k={GT_K}, 1 FAISS thread, {WARMUP} warm-up queries, mean over all "
        f"queries. HNSW ndis = distance computations per query (faiss hnsw_stats).",
        "",
        f"faiss {faiss.__version__}, {platform.processor() or platform.machine()}, {platform.platform()}",
        "",
        "## Recall and search cost",
        "",
        "| kind | build params | search | R@10 image | R@10 text | within top-20 image | within top-20 text "
        "| beyond top-100 image | beyond top-100 text | latency image (ms) | latency text (ms) "
        "| HNSW ndis image | HNSW ndis text |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    # df has two rows for each setting (image and text). Put them side by side in one table row.
    for (kind, build, setting), g in df.groupby(["kind", "build_params", "setting"], sort=False):
        i, t = g.set_index("query_set").loc["image"], g.set_index("query_set").loc["text"]
        ndis = (f"{i.hnsw_ndis_per_query:.0f} | {t.hnsw_ndis_per_query:.0f}" if kind == "hnsw" else "- | -")
        lines.append(
            f"| {kind} | {build} | {setting} | {i.recall_at_10:.3f} | {t.recall_at_10:.3f} | {i.within_top20:.3f} "
            f"| {t.within_top20:.3f} | {i.beyond_top100:.3f} | {t.beyond_top100:.3f} | {i.latency_ms_mean:.4f} "
            f"| {t.latency_ms_mean:.4f} | {ndis} |")
    lines += [
        "",
        f"## Query distributions (exact search, top-{GT_K})",
        "",
        "| statistic | image | text |",
        "|---|---|---|",
    ]
    for col, text in STAT_LABELS.items():
        fmt = (lambda v: f"{int(v)}") if col in INT_STATS else (lambda v: f"{v:.4f}")
        lines.append(f"| {text} | {fmt(st.loc['image', col])} | {fmt(st.loc['text', col])} |")
    lines += ["", f"Reference: the train vectors themselves have mean cosine {base_cos:.4f} to the mean train direction."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    # Pick which image vectors to use, can be "crop" (the default) or "pad".
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preprocess", choices=config.PREPROCESS_MODES, default="crop",
                        help="image embeddings used for the knowledge base and the image queries")
    args = parser.parse_args()

    # Load both sets of queries: the validation/test image vectors and the question vectors.
    questions, n_qa = load_questions()
    queries = {
        "image": np.ascontiguousarray(np.concatenate(
            [np.load(config.embedding_path(s, args.preprocess)) for s in config.QUERY_SPLITS]), dtype=np.float32),
        "text": np.ascontiguousarray(question_embeddings(questions), dtype=np.float32),
    }
    print(f"QA rows {n_qa} | unique questions {len(questions)} | image queries {len(queries['image'])}", flush=True)

    rows, stats, truth = [], [], {}
    # Use one thread, so index builds are repeatable and the timings are fair.
    with faiss_threads(1):
        # Exact search first. It gives the correct top-10 for every query, the full rankings and the statistics.
        flat = VectorStore.from_split(config.KB_SPLIT, args.preprocess).build("flat")
        base = flat.vectors
        # For comparison in the report: how similar the train images are to their own average.
        base_cos = float(np.mean(base @ (base.mean(0) / np.linalg.norm(base.mean(0)))))
        ranks = {name: exact_ranks(q, base) for name, q in queries.items()}
        for name, q in queries.items():
            # Ask for 11 results, so we can also see the gap between the 10th and the 11th.
            scores, pos = flat.search_positions(q, GT_K + 1)
            truth[name] = pos[:, :GT_K]
            stats.append(describe(name, q, base, scores, pos))

        # Now the faster indexes. Build each one once and search it with both kinds of queries.
        for kind, build_params, settings in GRID:
            store = VectorStore.from_split(config.KB_SPLIT, args.preprocess).build(kind, threads=1, **build_params)
            for search_params in settings:
                store.configure(**search_params)
                for name, q in queries.items():
                    # For HNSW, count how many vectors it compares per query. FAISS keeps one global counter,
                    # so reset it before the search and read it right after, before the timing below adds to it.
                    if kind == "hnsw":
                        faiss.cvar.hnsw_stats.reset()
                    _, approx = store.search_positions(q, GT_K)
                    ndis = faiss.cvar.hnsw_stats.ndis / len(q) if kind == "hnsw" else float("nan")
                    # Time the queries one by one, separately from the search above.
                    lat = time_queries(store.index, q, GT_K)
                    rows.append({
                        "kind": kind,
                        "build_params": json.dumps(store.build_params),
                        "search_params": json.dumps(store.search_params),
                        "setting": label(kind, store.build_params, store.search_params),
                        "query_set": name,
                        "recall_at_1": recall_at(approx, truth[name], 1),
                        "recall_at_5": recall_at(approx, truth[name], 5),
                        "recall_at_10": recall_at(approx, truth[name], GT_K),
                        **depth(approx, ranks[name]),
                        "latency_ms_mean": float(lat.mean()),
                        "latency_ms_p50": float(np.median(lat)),
                        "hnsw_ndis_per_query": ndis,
                        "n_queries": len(q),
                    })
                i, t = rows[-2], rows[-1]
                print(f"{kind:<8} {i['setting']:<13} R@10 image {i['recall_at_10']:.3f} text {t['recall_at_10']:.3f}"
                      f" | top-20 image {i['within_top20']:.3f} text {t['within_top20']:.3f}"
                      f" | ms image {i['latency_ms_mean']:.4f} text {t['latency_ms_mean']:.4f}", flush=True)

    # Save the results
    df, st = pd.DataFrame(rows), pd.DataFrame(stats)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p = args.preprocess  # one file set per preprocess, so crop and pad don't overwrite each other
    df.to_csv(config.RESULTS_DIR / f"text_query_bench_{p}.csv", index=False, float_format="%.6g")
    st.to_csv(config.RESULTS_DIR / f"text_query_stats_{p}.csv", index=False, float_format="%.6g")
    write_markdown(df, st, config.RESULTS_DIR / f"text_query_bench_{p}.md", p, len(base), n_qa, base_cos)
    for name in (f"text_query_bench_{p}.csv", f"text_query_stats_{p}.csv", f"text_query_bench_{p}.md"):
        print(f"-> results/{name}")


if __name__ == "__main__":
    main()
