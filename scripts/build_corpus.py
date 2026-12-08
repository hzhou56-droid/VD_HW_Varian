"""Build the PathVQA image corpus and QA tables.

Writes artifacts/images/<split>/<image_id>.<ext>, artifacts/corpus/images_<split>.parquet and
artifacts/corpus/qa_<split>.parquet, and prints the sanity checks.
"""
import time
from collections import Counter

from pathrag import config
from pathrag.data import DecodeCache, build_split_tables, load_pathvqa


def status(ok: bool) -> str:
    return "OK" if ok else "MISMATCH"


def main():
    t_0 = time.time() # Track the running time
    config.CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # Initialize model and DecodeCache
    dsd = load_pathvqa() 
    cache = DecodeCache()
    images, qa = {}, {}
    for split in config.SPLITS:
        # Record the train/val/test splits separately
        images[split], qa[split] = build_split_tables(dsd[split], split, cache)
        print(f"[{split}] {len(qa[split])} QA rows, {len(images[split])} unique images "
              f"({time.time() - t_0:.1f}s)", flush=True)

    # Save each split's image table and QA table to disk as Parquet files
    for split in config.SPLITS:
        images[split].to_parquet(config.images_table_path(split), index=False)
        qa[split].to_parquet(config.qa_table_path(split), index=False)


    print("\n== Checks ==")
    for split in config.SPLITS:
        # Data Metadata
        n_img, exp_img = len(images[split]), config.EXPECTED_UNIQUE_IMAGES[split]
        n_qa, exp_qa = len(qa[split]), config.EXPECTED_QA_ROWS[split]
        print(f"unique images {split:<10} {n_img:>6} (expected {exp_img}) {status(n_img == exp_img)}")
        print(f"QA rows       {split:<10} {n_qa:>6} (expected {exp_qa}) {status(n_qa == exp_qa)}")
        consistent = images[split]["n_qa"].sum() == n_qa and qa[split]["image_id"].isin(images[split]["image_id"]).all()
        files_ok = all((config.PROJECT_ROOT / p).exists() for p in images[split]["path"])
        print(f"tables consistent / files present {split:<10} {status(bool(consistent))} / {status(files_ok)}")
        print(f"answer_type {split:<10} {dict(Counter(qa[split]['answer_type']))}")
    print(f"distinct raw byte strings decoded: {len(cache)}")
    print(f"\ndone in {time.time() - t_0:.1f}s")


if __name__ == "__main__":
    main()
