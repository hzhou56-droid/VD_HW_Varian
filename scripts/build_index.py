"""Build the train-split vector stores and save them to artifacts/index/.

Call this script: python scripts/build_index.py [--kinds flat hnsw] [--preprocess crop pad]

"""
import argparse

import numpy as np

from pathrag import config
from pathrag.store import VectorStore


def status(ok: bool) -> str:
    return "OK" if ok else "MISMATCH"


def main():
    '''
    Specify the inputs: kinds are the index types; 
    preprocess: crop or pad

    Build one store for every (preprocess, index) combinations.
    '''
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kinds", nargs="+", choices=["flat", "hnsw"], default=["flat", "hnsw"])
    parser.add_argument("--preprocess", nargs="+", choices=config.PREPROCESS_MODES,
                        default=list(config.PREPROCESS_MODES))
    args = parser.parse_args()

    # Build one store for every (preprocess, index kind) combination
    for preprocess in args.preprocess:
        queries = np.load(config.embedding_path("validation", preprocess))
        # Exact search: the ground truth for recall; built once and reused below when "flat" is requested
        flat = VectorStore.from_split(config.KB_SPLIT, preprocess).build("flat")
        _, flat_ids = flat.search(queries, k=10)
        for kind in args.kinds:
            # flat is already buit so will be skipped
            if kind == "flat":
                store = flat
            else:
                store = VectorStore.from_split(config.KB_SPLIT, preprocess).build(kind) # Build the index with the kind

            # Sanity check: save the store, then reload it to check the saved copy
            out = store.save(config.store_dir(kind, preprocess))
            reloaded = VectorStore.load(out)
            # The in-memory and the reloaded store must return the same top-10 ids for every validation query
            _, ids_mem = store.search(queries, k=10)
            _, ids_disk = reloaded.search(queries, k=10)
            same = bool((ids_mem == ids_disk).all())
            # Report the size, build time, parameters and the sanity check
            print(f"{kind:<5} {preprocess:<4} ntotal {len(store)} (expected {config.EXPECTED_UNIQUE_IMAGES['train']}) "
                  f"{status(len(store) == config.EXPECTED_UNIQUE_IMAGES['train'])}; "
                  f"{store.nbytes() / 1e6:.2f} MB; build {store.build_seconds:.2f}s; "
                  f"params {store.build_params} {store.search_params}; reload identical {status(same)}; "
                  f"-> {out.relative_to(config.PROJECT_ROOT).as_posix()}")
            # Recall@10 against exact search
            if kind != "flat":
                r10 = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids_mem, flat_ids)])
                print(f"{'':<10} recall@10 vs flat on validation queries: {r10:.4f}")


if __name__ == "__main__":
    main()
