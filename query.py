"""
This scripts provide the experiment and showcase of running one query from input to output.

Given a Query image, it is embedded by into a PLIP vector, then the most similar images in the reference library (train split) are retrieved.
Based on the retrieved question-answer pairs, Qwen3-VL writes a description of the query image.

To call the script:
  python query.py --split test --row 0             use the image of a dataset row as the query
  python query.py --image path/to/image.jpg        use any image file as the query

Options:
  --mode rag_image   the model sees the query image and the retrieved notes (default)
  --mode rag_text    the model sees only the retrieved notes, never the query image
  --mode image_only  the model sees only the query image (no retrieval)
  --k 5              number of reference images to retrieve
  --index flat|hnsw  exact search or the HNSW index

Writes results/demo/<name>.md (everything the model saw and wrote) and results/demo/<name>.png.
"""
import argparse
import re
import sys
from pathlib import Path

from pathrag import config
from pathrag.data import open_rgb
from pathrag.rag import RAGPipeline
from pathrag.viz import fit_tile, query_sheet

MODE_TEXT = {
    "rag_image": "the query image and the reference notes below",
    "rag_text": "only the reference notes below (not the query image)",
    "image_only": "only the query image (no retrieval)",
}


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()[:40] or "query"


def ground_truth(query) -> list[tuple[str, str]]:
    """Return the QA pairs of the query image when it comes from the dataset."""
    return list(query.qa)


def write_markdown(path: Path, result, name: str):
    '''
    Record the results.
    '''
    q = result.query
    lines = [f"# {name}", "", f"Query: {q.description}" + (f" (image_id {q.image_id})" if q.image_id else ""),
             f"Mode: `{result.mode}` - the generation model sees {MODE_TEXT[result.mode]}.", ""]
    if result.mode != "image_only":
        lines += ["## Retrieved reference images", "", "| rank | cosine | image_id | train row |", "|---|---|---|---|"]
        lines += [f"| {n.rank} | {n.score:.4f} | {n.image_id} | {n.first_row} |" for n in result.neighbours]
        lines += ["", "## Notes given to the model", "", "```text", result.notes, "```", ""]
    lines += ["## Generated description", "", result.description, ""]
    truth = ground_truth(q)
    if truth:
        lines += ["## Question-answer pairs of the query image (not shown to the model)", ""]
        lines += [f"- Q: {qq} A: {aa}" for qq, aa in truth]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    # Read in the experimental setting
    parser = argparse.ArgumentParser(description="Describe a pathology image with retrieval-augmented generation.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="query image file")
    source.add_argument("--row", type=int, help="dataset row in --split; its image is the query")
    parser.add_argument("--split", choices=config.QUERY_SPLITS, help="split of --row (validation or test)")
    parser.add_argument("--mode", choices=config.GEN_MODES, default="rag_image")
    parser.add_argument("--k", type=int, default=config.DEFAULT_K)
    parser.add_argument("--index", choices=["flat", "hnsw"], default="flat")
    args = parser.parse_args()


    if args.row is not None and args.split is None:
        parser.error("--row needs --split")
    sys.stdout.reconfigure(errors="replace")

    # Run the RAG Pipeline
    pipeline = RAGPipeline(args.index) # Build the RAG pipeline based on the index
    if args.row is not None:
        query = pipeline.retriever.query_row(args.split, args.row) # When the row information is available, read its embedding directly
        name = f"{args.split}_row{args.row}_{args.mode}_k{args.k}"
    else:
        query = pipeline.retriever.query_image(args.image) # Otherwise, use the PLIP Encoder to embed it first.
        name = f"image_{slug(args.image.stem)}_{args.mode}_k{args.k}"

    # Get the result from the RAG pipeline
    result = pipeline.run(query, args.mode, args.k)

    # Print the results
    print(f"Query: {query.description}" + (f" (image_id {query.image_id})" if query.image_id else ""))
    print(f"Mode: {args.mode} - the model sees {MODE_TEXT[args.mode]}")
    if args.mode != "image_only":
        for n in result.neighbours:
            print(f"  #{n.rank} cosine {n.score:.4f}  image_id {n.image_id}  ({len(n.qa)} QA pairs)")
    print(f"\nDescription:\n{result.description}\n")
    truth = ground_truth(query)
    if truth:
        print("Question-answer pairs of the query image (for checking only):")
        for qq, aa in truth:
            print(f"  Q: {qq}  A: {aa}")

    # Save the results
    out_dir = config.RESULTS_DIR / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_markdown(out_dir / f"{name}.md", result, name)
    tiles = [(open_rgb(n.path), [f"#{n.rank}  cos {n.score:.4f}", n.image_id]) for n in result.neighbours]
    query_sheet(fit_tile(open_rgb(query.image_path)), ["QUERY: " + query.description], tiles,
                out_dir / f"{name}.png")
    print(f"\n-> results/demo/{name}.md\n-> results/demo/{name}.png")
    
if __name__ == "__main__":
    main()
