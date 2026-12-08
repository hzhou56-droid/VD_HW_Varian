"""Search the train image store and run retrieval checks.

Examples:
  python tests/test_search.py --split validation --row 0 --k 5 --index flat
  python tests/test_search.py --image path/to/image.jpg --index hnsw
  python tests/test_search.py --text "an H&E image of tumor tissue"
  python tests/test_search.py --checks
"""
import argparse
import re
import sys
from pathlib import Path

from pathrag import config
from test_retrieval import leakage_check, self_check
from pathrag.data import open_rgb
from pathrag.retrieval import Retriever
from pathrag.viz import fit_tile, query_sheet, text_tile


def status(ok: bool) -> str:
    return "OK" if ok else "MISMATCH"


def slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()[:n] or "query"


def run_query(args):
    retriever = Retriever(args.index, args.preprocess)
    if args.row is not None:
        query = retriever.query_row(args.split, args.row)
        name = f"{args.split}_row{args.row}"
    elif args.image is not None:
        query = retriever.query_image(args.image)
        name = f"image_{slug(Path(args.image).stem)}"
    else:
        query = retriever.query_text(args.text)
        name = f"text_{slug(args.text)}"
    name = args.name or f"{name}_{args.index}_{args.preprocess}_k{args.k}"

    neighbours = retriever.neighbours(query, args.k)
    print(f"Query: {query.description}" + (f' "{query.text}"' if query.text else "")
          + (f" (image_id {query.image_id})" if query.image_id else "")
          + f" | index {args.index} ({args.preprocess}) | k={args.k}")
    for q, a in query.qa:
        print(f"    query QA: {q} -> {a}")
    for n in neighbours:
        print(f"#{n.rank}  score {n.score:.4f}  image_id {n.image_id}  (train row {n.first_row}, {len(n.qa)} QA)")
        for q, a in n.qa:
            print(f"      Q: {q}  A: {a}")

    if query.image_path is not None:
        qtile = fit_tile(open_rgb(query.image_path))
    else:
        qtile = text_tile(query.text)
    qcap = ["QUERY: " + query.description] + ([query.image_id] if query.image_id else [])
    tiles = [(open_rgb(n.path), [f"#{n.rank}  cos {n.score:.4f}", n.image_id]) for n in neighbours]
    out = query_sheet(qtile, qcap, tiles, config.RESULTS_DIR / "demo" / f"{name}.png")
    print(f"contact sheet: {out.relative_to(config.PROJECT_ROOT).as_posix()}")


def run_checks(args):
    print("== Self-check: each train embedding vs the flat train store ==")
    for preprocess in config.PREPROCESS_MODES:
        res = self_check(preprocess)
        print(f"{preprocess:<4} top-1 is itself for {res['fraction']:.4%} of {res['n']} "
              f"{status(res['fraction'] == 1.0)}" + (f"; misses (query, got): {res['misses'][:10]}" if res["misses"] else ""))

    print(f"\n== Leakage check ({args.preprocess} embeddings, flat store, threshold {args.threshold}) ==")
    res = leakage_check(args.preprocess, args.threshold)
    if res["status"] == "missing":
        print(f"MISSING INPUT: {res['path']} not found, so leak labels are empty; check not run. "
              f"({res['n_above_threshold']} validation/test images have top-1 cosine >= {args.threshold}.)")
        return
    for split, a in res["agreement"].items():
        print(f"{split:<10} same_picture images whose top-1 train neighbour is the labelled train image: "
              f"{a['top1_is_labelled_train']}/{a['same_picture']} ({a['fraction']:.1%})")
    print(f"{res['n_above_threshold']} validation/test images have top-1 cosine >= {args.threshold}; "
          f"{res['n_flagged']} of them are not labelled same_picture/likely_same")
    print(f"-> {Path(res['csv']).relative_to(config.PROJECT_ROOT).as_posix()}")
    for s in res["sheets"]:
        print(f"-> {s.relative_to(config.PROJECT_ROOT).as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--row", type=int, help="dataset row in --split (mapped to its image)")
    mode.add_argument("--image", type=Path, help="query image file")
    mode.add_argument("--text", help="text query (PLIP text embedding vs the image index)")
    mode.add_argument("--checks", action="store_true", help="run the self-check and leakage check")
    parser.add_argument("--split", choices=config.SPLITS)
    parser.add_argument("--k", type=int, default=config.DEFAULT_K)
    parser.add_argument("--index", choices=["flat", "hnsw"], default="flat")
    parser.add_argument("--preprocess", choices=config.PREPROCESS_MODES, default=config.DEFAULT_PREPROCESS)
    parser.add_argument("--name", help="contact sheet name (default derived from the query)")
    parser.add_argument("--threshold", type=float, default=0.95, help="cosine threshold for --checks")
    args = parser.parse_args()
    if args.row is not None and args.split is None:
        parser.error("--row requires --split")
    sys.stdout.reconfigure(errors="replace")

    if args.checks:
        run_checks(args)
    else:
        run_query(args)


if __name__ == "__main__":
    main()
