"""Stage 3 of the project guide: evaluate retrieval and the generated descriptions.

Reference library: train images. Queries: test images, which are never in the library.
The question-answer (QA) pairs of each test image are the ground truth.

Part 1 - retrieval (all test images, no generation). For every QA pair of a test image, look at the
QA pairs of its k retrieved train images:
  coverage      at least one retrieved image was asked the same question
  vote correct  the most common answer among those same-question pairs is the true answer
  open hit      (open questions) the true answer appears anywhere among the retrieved images' answers
The same numbers for k random train images give a no-retrieval baseline.

Part 2 - generation (a sample of test images). Qwen3-VL writes a description in three modes
(rag_image, rag_text, image_only). Every (description, true QA pair) was judged once against
results/generation/judging_rubric.md and stored in results/generation/judgments.csv:
  supported      the description states or clearly implies the true answer
  contradicted   it states or clearly implies a different answer
  not stated     it does not address the question
The judgments were made by Claude (an LLM, Anthropic) used as the judge, without knowing which
mode wrote which description. carry-over: on questions where the retrieved images' majority
answer is wrong, how often the description contradicts the true answer (image_only never sees
the notes, so it is the no-retrieval baseline).

Both parts are reported separately for near-duplicate queries (top-1 library cosine >= 0.95, i.e. the
same picture is probably in the library) and the other queries.

  python evaluate.py                     both parts
  python evaluate.py --part retrieval    part 1 only (seconds)
Part 2 runs Qwen3-VL only for descriptions that are not yet in results/generation/descriptions.jsonl;
counting the judgments takes seconds.
Writes results/evaluation.md, results/eval_retrieval.csv, results/eval_generation.csv,
the figures results/eval_retrieval.png and results/eval_generation.png, and
results/generation/descriptions.jsonl.
"""
import argparse
import json
import sys
import time
from collections import Counter

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # write image files only, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from pathrag import config  # noqa: E402
from pathrag.data import image_path, load_images, load_qa  # noqa: E402
from pathrag.generate import normalise  # noqa: E402
from pathrag.rag import RAGPipeline  # noqa: E402
from pathrag.retrieval import Query  # noqa: E402
from pathrag.store import VectorStore  # noqa: E402

QUERY_SPLIT = "test"
GEN_DIR = config.RESULTS_DIR / "generation"
JUDGMENTS = GEN_DIR / "judgments.csv"


# ---------------------------------------------------------------- shared data

def load_data(preprocess: str, k: int, seed: int) -> dict:
    """Library QA per train image, test images and QA, and retrieved/random neighbours per test image"""
    train_images = load_images(config.KB_SPLIT)
    train_qa = load_qa(config.KB_SPLIT)
    by_image = {iid: list(zip(g["question"].map(normalise), g["answer"].map(normalise)))
                for iid, g in train_qa.groupby("image_id", sort=False)}
    library_qa = [by_image.get(iid, []) for iid in train_images["image_id"]]  # index = vector position

    test_images = load_images(QUERY_SPLIT)
    test_qa = load_qa(QUERY_SPLIT)
    emb = np.load(config.embedding_path(QUERY_SPLIT, preprocess))
    store = VectorStore.load(config.store_dir("flat", preprocess))
    scores, retrieved = store.search_positions(emb, k)

    rng = np.random.default_rng(seed)
    random_pos = np.argsort(rng.random((len(test_images), len(train_images))), axis=1)[:, :k]

    near_dup = scores[:, 0] >= config.NEAR_DUP_COS
    return {"library_qa": library_qa, "test_images": test_images, "test_qa": test_qa, "emb": emb,
            "retrieved": retrieved, "random": random_pos, "top1": scores[:, 0], "near_dup": near_dup,
            "row_of_image": {iid: i for i, iid in enumerate(test_images["image_id"])}}


def evidence(library_qa, positions, question: str) -> list[str]:
    """Collect the answers that the given library images received for the same question.
    """
    return [a for p in positions if p >= 0 for q, a in library_qa[p] if q == question]


def subset_name(near_dup: bool) -> str:
    return "near-duplicate" if near_dup else "other"


# ---------------------------------------------------------------- part 1: retrieval
'''
Retrieval evaluation (Part 1)

This experiment asks whether the images that retrieval returns actually carry useful
information about the query image, before any text is generated.

In particular, each test image is used as a query against the library of train images, and its k nearest
train images are retrieved with the flat (exact) index. The question-answer pairs of the test
image are the ground truth. For every test question we look at the question-answer pairs of
the k retrieved images and record:
  - coverage:     at least one retrieved image was asked the same question;
  - vote correct: the most common answer those images gave to that question is the true answer;
  - open hit:     (open questions only) the true answer appears anywhere among the answers
                  of the retrieved images.

As a baseline, the same measurement is repeated with k train images picked at random. If
retrieval works, the retrieved images should score clearly higher than the random ones.
Results are reported separately for yes/no and open questions, and for near-duplicate queries
(top-1 cosine >= 0.95, where the same picture is probably already in the library) versus the
other queries.
'''

def retrieval_rows(d: dict) -> pd.DataFrame:
    """One row per (test QA pair, source): what the k library images say about that question.

    For every QA pair of every test image, look at two sets of k train images: the retrieved
    neighbours ("retrieved") and k random train images ("random", the baseline). For each set record:
      covered       at least one of the k images was asked the same (normalised) question
      vote          the most common answer those images gave to that question (None if not covered)
      vote_correct  if the vote equals the true answer
      open_hit      the true answer appears anywhere among all answers of the k images
    """
    rows = []
    for r in d["test_qa"].itertuples(index=False):
        i = d["row_of_image"][r.image_id]
        question, truth = normalise(r.question), normalise(r.answer)
        for source in ("retrieved", "random"):
            positions = d[source][i]
            ev = evidence(d["library_qa"], positions, question)
            vote = Counter(ev).most_common(1)[0][0] if ev else None
            all_answers = {a for p in positions if p >= 0 for _, a in d["library_qa"][p]}
            rows.append({"source": source, "image_id": r.image_id, "row": r.row, "answer_type": r.answer_type,
                         "subset": subset_name(d["near_dup"][i]), "covered": bool(ev), "vote": vote,
                         "vote_correct": vote == truth, "open_hit": truth in all_answers})
    return pd.DataFrame(rows)


def summarise_retrieval(rows: pd.DataFrame) -> pd.DataFrame:
    """Turn the per-question rows into shares, one row per (subset, source, question type).

    Subsets: all test images, near-duplicates and the others. 
    Question types: open and yes/no.
      coverage                    share of QA pairs that are covered
      vote_accuracy_when_covered  among covered QA pairs, share whose vote is correct
      vote_correct_overall        share of all QA pairs whose vote is correct (uncovered counts as wrong)
      open_hit                    (open questions only) share whose true answer appears among the answers
    """
    out = []
    rows = rows.assign(kind=np.where(rows["answer_type"] == "open", "open", "yes/no"))

    # Report the results in a DataFrame
    for subset in ("all", "near-duplicate", "other"):
        part = rows if subset == "all" else rows[rows["subset"] == subset]
        for (source, kind), g in part.groupby(["source", "kind"]):
            covered = g[g["covered"]]
            out.append({"subset": subset, "source": source, "questions": kind, "n_qa": len(g),
                        "n_images": g["image_id"].nunique(), "coverage": g["covered"].mean(),
                        "vote_accuracy_when_covered": covered["vote_correct"].mean() if len(covered) else np.nan,
                        "vote_correct_overall": g["vote_correct"].mean(),
                        "open_hit": g["open_hit"].mean() if kind == "open" else np.nan})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- part 2: generation
'''
Generation evaluation (Part 2)

We next asks how much useful information the generated descriptions contain, and
whether retrieval makes them better.

Experimental Setting: A sample of 100 test images is drawn with a fixed seed, half 
near-duplicates and half others. For each image, Qwen3-VL writes one description 
in each of three modes:
  - rag_image:  the model sees the query image and the question-answer notes of its k
                retrieved images;
  - rag_text:   the model sees only the notes, never the query image;
  - image_only: the model sees only the query image, with no retrieval.

The rag_text and image_only modes serve as ablation studies to evaluate how much each 
component (text/image) contributes.

PathVQA has no reference descriptions, so each description is judged against the true
question-answer pairs of its image. For every (description, question), I therefore let 
a judge (Claude Opus 5.5, an LLM by Anthropic) to read the description, the question and 
the true answer, and record one verdict (results/generation/judging_rubric.md):

  - supports:    the description states or clearly implies the true answer;
  - contradicts: it states or clearly implies a different answer;
  - not_stated:  it does not address the question.

The judge did not know which mode wrote which description. The verdicts are stored in 
results/generation/judgments.csv, so the numbers can be recomputed. carry-over: on 
questions where the retrieved images' majority answer is wrong, how often the description 
contradicts the true answer. image_only never sees the notes, so it is the no-retrieval baseline.

'''
def sample_images(d: dict, n: int, seed: int) -> list[int]:
    """ Sample 'n' test images, half near-duplicates and half others."""
    rng = np.random.default_rng(seed) # Set the random seed to ensure the same set of images are drawn everytime.
    dup, other = np.flatnonzero(d["near_dup"]), np.flatnonzero(~d["near_dup"])
    n_dup = min(n // 2, len(dup)) # The number of duplicates
    picked = list(rng.choice(dup, n_dup, replace=False)) + list(rng.choice(other, n - n_dup, replace=False))
    return sorted(int(i) for i in picked)


def load_descriptions(d: dict, k: int, n_images: int, seed: int, preprocess: str) -> list[tuple[int, dict]]:
    """(test image position, record) for the sampled images; Qwen3-VL runs only for images not cached yet."""
    # Check and create the directory if non-existent
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    desc_path = GEN_DIR / "descriptions.jsonl"
    done = {}
    if desc_path.exists():  # resume: keep images that were finished in an earlier run with the same settings
        for line in desc_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["k"] == k:
                done[rec["image_id"]] = rec
    pipeline = None  # loaded on first use, so counting cached results needs no model
    picked = sample_images(d, n_images, seed)  # Sample images; same seeds ensure the same images every round
    records = []
    t0 = time.time()

    with desc_path.open("a", encoding="utf-8") as fh:  # append new descriptions to the cache
        for n, i in enumerate(picked, 1):
            img = d["test_images"].iloc[i]
            rec = done.get(img["image_id"])  # cached record, or None
            if rec is None:  # if record is not cached, generate the three descriptions of it
                pipeline = pipeline or RAGPipeline("flat", preprocess)
                query = Query(vector=d["emb"][i], description=f"{QUERY_SPLIT} row {img['first_row']}",
                              image_path=image_path(img["path"]), image_id=img["image_id"])
                rec = {"image_id": img["image_id"], "first_row": int(img["first_row"]), "k": k,
                       "subset": subset_name(d["near_dup"][i]), "top1_cosine": float(d["top1"][i]),
                       "descriptions": {}}
                for mode in config.GEN_MODES:  # Run through rag_image, rag_text, image_only
                    result = pipeline.run(query, mode, k)
                    rec["descriptions"][mode] = result.description
                    rec["retrieved"] = [n_.image_id for n_ in result.neighbours]
                fh.write(json.dumps(rec) + "\n")
                fh.flush()  # save each image at once
                print(f"[{n}/{len(picked)}] {img['image_id']} ({rec['subset']}) {time.time() - t0:.0f}s", flush=True)
            records.append((i, rec))
    return records


def judged_rows(d: dict, records: list[tuple[int, dict]]) -> pd.DataFrame:
    """One row per (true QA pair, mode) with its verdict from JUDGEMENTS 'judgments.csv', the file that contains the judgements by Claude."""
    judgments = pd.read_csv(JUDGMENTS)
    # Build a dictionary verdict: (image_id, row, mode) -> verdict, for fast lookup
    verdict = {(r.image_id, int(r.row), r.mode): r.verdict for r in judgments.itertuples(index=False)}
    rows, missing = [], 0
    for i, rec in records:  # iterate over the test samples, i = position of the test image, rec = its descriptions
        qa = d["test_qa"][d["test_qa"]["image_id"] == rec["image_id"]]  # true QA pairs of this image
        notes_answers = {a for p in d["retrieved"][i] if p >= 0 for _, a in d["library_qa"][p]}  # every answer in the notes
        for r in qa.itertuples(index=False):
            question, truth = normalise(r.question), normalise(r.answer)
            # majority answer of the retrieved images to the same question (None if never asked)
            ev = evidence(d["library_qa"], d["retrieved"][i], question)
            vote = Counter(ev).most_common(1)[0][0] if ev else None
            kind = "open" if r.answer_type == "open" else "yes/no"
            for mode in rec["descriptions"]:  # rag_image, rag_text, image_only
                v = verdict.get((rec["image_id"], int(r.row), mode))
                if v is None:  # not judged (e.g. an accidentally newly generated description)
                    missing += 1
                    continue
                rows.append({"image_id": rec["image_id"], "subset": rec["subset"], "mode": mode, "row": r.row,
                             "kind": kind, "verdict": v,
                             "in_notes": (truth in notes_answers) if kind == "open" else np.nan,
                             "retrieval_wrong": vote is not None and vote != truth})  # for carry-over
    if missing: # Report any missing
        print(f"warning: {missing} (QA pair, mode) combinations have no judgment in {JUDGMENTS} and are left out")
    return pd.DataFrame(rows)


def summarise_generation(rows: pd.DataFrame) -> pd.DataFrame:
    # Summarize the evaluation results on generation.
    out = []
    for subset in ("all", "near-duplicate", "other"):
        part = rows if subset == "all" else rows[rows["subset"] == subset]
        for (mode, kind), g in part.groupby(["mode", "kind"], sort=False):
            wrong = g[g["retrieval_wrong"]]
            out.append({"subset": subset, "mode": mode, "questions": kind, "n_images": g["image_id"].nunique(),
                        "n_qa": len(g), "supported": (g["verdict"] == "supports").mean(),
                        "contradicted": (g["verdict"] == "contradicts").mean(),
                        "not_stated": (g["verdict"] == "not_stated").mean(),
                        "answer_in_notes": g["in_notes"].astype(float).mean() if kind == "open" else np.nan,
                        "n_retrieval_wrong": len(wrong),
                        "contradicted_when_retrieval_wrong": (wrong["verdict"] == "contradicts").mean()
                        if len(wrong) else np.nan})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- report

def table(df: pd.DataFrame) -> str:
    # Helper to build a table
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def write_report(ret: pd.DataFrame | None, gen: pd.DataFrame | None, d: dict, k: int, n_images: int):
    # Helper to write a report
    n_dup = int(d["near_dup"].sum())
    lines = ["# Evaluation", "",
             f"Library: {len(d['library_qa'])} train images. Queries: {len(d['test_images'])} test images "
             f"({len(d['test_qa'])} QA pairs). k = {k}. Near-duplicate queries (top-1 library cosine >= "
             f"{config.NEAR_DUP_COS}): {n_dup} of {len(d['test_images'])}.", ""]
    if ret is not None:
        lines += ["## Part 1: retrieval", "",
                  "coverage = share of QA pairs whose question was also asked about at least one retrieved image; "
                  "vote_accuracy_when_covered = the most common answer among those is correct; "
                  "vote_correct_overall = the same over all QA pairs (uncovered counts as wrong); "
                  "open_hit = the true open answer appears among all answers of the retrieved images. "
                  "random = k random train images instead of the retrieved ones.", "", table(ret), "",
                  "![Part 1: retrieved vs random](eval_retrieval.png)", ""]
    if gen is not None:
        lines += ["## Part 2: generated descriptions", "",
                  f"{gen[gen['subset'] == 'all']['n_images'].max()} test images (sampled {n_images}, half "
                  f"near-duplicates). Every (description, true QA pair) was judged once following "
                  f"results/generation/judging_rubric.md by Claude (an LLM) used as the judge, without knowing "
                  f"the mode; the verdicts are in results/generation/judgments.csv. "
                  f"supported = the description states or clearly implies the true answer; contradicted = it "
                  f"states or implies a different answer; not_stated = it does not address the question. "
                  f"answer_in_notes = the true open answer appears among the answers in the retrieved notes "
                  f"(the most a description built from the notes could contain). "
                  f"contradicted_when_retrieval_wrong = on questions where the retrieved images' majority answer "
                  f"is wrong, share of descriptions that contradict the true answer (image_only never sees the "
                  f"notes, so it is the no-retrieval baseline).", "", table(gen), "",
                  "![Part 2: judged descriptions](eval_generation.png)", ""]
    (config.RESULTS_DIR / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- figures
'''
The following functions were added post hoc to plot figures. They are not part of the central codes

'''

BLUE, ORANGE, GRAY, LIGHT_GRAY = "#257de0", "#f47230", "#9c9c9c", "#d4d4d4"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
STYLE = {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#c2c2c2",
         "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK_2, "ytick.color": INK_2,
         "axes.titlecolor": INK, "text.color": INK}


def plot_retrieval(ret: pd.DataFrame, path):
    """Bars: retrieved vs random library images, all test queries, open and yes/no questions."""
    metrics = [("coverage", "coverage"), ("vote_accuracy_when_covered", "vote accuracy\n(when covered)"),
               ("vote_correct_overall", "vote correct\n(overall)"), ("open_hit", "open hit")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, gridspec_kw={"width_ratios": [4, 3]})
        for ax, kind in zip(axes, ("open", "yes/no")):
            cols = metrics if kind == "open" else metrics[:3]  # open hit exists only for open questions
            x, w = np.arange(len(cols)), 0.38
            for off, source, color in ((-w / 2, "retrieved", BLUE), (w / 2, "random", GRAY)):
                row = ret[(ret["subset"] == "all") & (ret["source"] == source) & (ret["questions"] == kind)].iloc[0]
                vals = [float(row[c]) for c, _ in cols]
                bars = ax.bar(x + off, vals, w, color=color, edgecolor="white", linewidth=2,
                              label="retrieved (k nearest)" if source == "retrieved" else "random (baseline)")
                ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals], padding=2, fontsize=8, color=INK_2)
            ax.set_xticks(x, [label for _, label in cols])
            ax.set_title(f"{kind} questions (n = {int(row['n_qa'])})", loc="left")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
        axes[0].set_ylim(0, 1.1)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
        axes[0].legend(frameon=False, loc="upper left")
        fig.suptitle("Part 1 - do the retrieved images carry the right answers? (all test images)",
                     x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def plot_generation(gen: pd.DataFrame, path):
    """Stacked bars: share of supported / contradicted / not stated answers per mode, per subset and question type."""
    parts = [("supported", "supported", BLUE, "white"), ("contradicted", "contradicted", ORANGE, "white"),
             ("not_stated", "not stated", LIGHT_GRAY, INK)]
    subsets, kinds, modes = ("all", "near-duplicate", "other"), ("open", "yes/no"), list(config.GEN_MODES)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(subsets), len(kinds), figsize=(10, 6.5), sharex=True)
        for r, subset in enumerate(subsets):
            for c, kind in enumerate(kinds):
                ax = axes[r, c]
                g = gen[(gen["subset"] == subset) & (gen["questions"] == kind)].set_index("mode").loc[modes]
                left = np.zeros(len(modes))
                for col, label, color, text_color in parts:
                    vals = g[col].to_numpy(dtype=float)
                    ax.barh(range(len(modes)), vals, left=left, height=0.62, color=color, edgecolor="white",
                            linewidth=2, label=label)
                    for y, (v, x0) in enumerate(zip(vals, left)):
                        if v >= 0.07:  # label a segment only if the text fits
                            ax.text(x0 + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8, color=text_color)
                    left += vals
                ax.set_yticks(range(len(modes)), modes)
                ax.invert_yaxis()
                ax.set_xlim(0, 1)
                ax.xaxis.set_major_formatter(PercentFormatter(1.0))
                ax.tick_params(length=0)
                ax.set_title(f"{subset} images: {kind} questions (n = {int(g['n_qa'].iloc[0])})", loc="left")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 0.995))
        fig.suptitle("Part 2 - what each description says about the true answer", x=0.01, ha="left", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(path, dpi=150)
        plt.close(fig)


def main():

    # Run through the Evaluation pipeline and generate the final report, read the evaluation parameters first
    parser = argparse.ArgumentParser(description="Evaluate retrieval and generated descriptions.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--part", choices=["retrieval", "generation", "all"], default="all")
    parser.add_argument("--k", type=int, default=config.DEFAULT_K)
    parser.add_argument("--n-images", type=int, default=100, help="test images used in part 2")
    parser.add_argument("--seed", type=int, default=config.SEED) # Do not change the seed, because the groundtruth by Claude will be invalidated!
    parser.add_argument("--preprocess", choices=config.PREPROCESS_MODES, default=config.DEFAULT_PREPROCESS)
    args = parser.parse_args()

    sys.stdout.reconfigure(errors="replace")

    #Load the training data
    d = load_data(args.preprocess, args.k, args.seed)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ret = gen = None

    # Evaluate the retrieval first
    if args.part in ("retrieval", "all"):
        ret = summarise_retrieval(retrieval_rows(d))
        ret.to_csv(config.RESULTS_DIR / "eval_retrieval.csv", index=False, float_format="%.4f")
        print(table(ret))
    elif (config.RESULTS_DIR / "eval_retrieval.csv").exists():
        ret = pd.read_csv(config.RESULTS_DIR / "eval_retrieval.csv")

    # Then evaluate the generation of the model
    if args.part in ("generation", "all"):
        records = load_descriptions(d, args.k, args.n_images, args.seed, args.preprocess)
        gen = summarise_generation(judged_rows(d, records))
        gen.to_csv(config.RESULTS_DIR / "eval_generation.csv", index=False, float_format="%.4f")
        print(table(gen))

    # Read results and write the final report
    elif (config.RESULTS_DIR / "eval_generation.csv").exists():
        gen = pd.read_csv(config.RESULTS_DIR / "eval_generation.csv")
    write_report(ret, gen, d, args.k, args.n_images)
    print("-> results/evaluation.md")

    # Figures, drawn from the same tables. Uncomment to reproduce
    # if ret is not None:
    #     plot_retrieval(ret, config.RESULTS_DIR / "eval_retrieval.png")
    #     print("-> results/eval_retrieval.png")
    # if gen is not None:
    #     plot_generation(gen, config.RESULTS_DIR / "eval_generation.png")
    #     print("-> results/eval_generation.png")


if __name__ == "__main__":
    main()
