"""We use PLIP to encode every image

Order follows artifacts/corpus/images_<split>.parquet; output is artifacts/emb/<split>_<preprocess>.npy.
Usage: python scripts/embed_images.py --preprocess crop
"""
import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from pathrag import config
from pathrag.data import image_path, load_images, open_rgb
from pathrag.embed import PLIPEncoder


class ImageFiles(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return open_rgb(self.paths[i])


def collate_pil(batch):
    return list(batch)


def status(ok: bool) -> str:
    return "OK" if ok else "MISMATCH"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preprocess", choices=config.PREPROCESS_MODES, default=config.DEFAULT_PREPROCESS)
    parser.add_argument("--splits", nargs="+", choices=config.SPLITS, default=list(config.SPLITS))
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    config.EMB_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    encoder = PLIPEncoder(preprocess=args.preprocess, batch_size=args.batch_size) # Encode with the PLIP Encoder
    print(f"PLIP on {encoder.device}, preprocess={args.preprocess}, batch_size={args.batch_size}", flush=True)

    # For each split (train/val/test) in the input, load and embed the images
    for split in args.splits:
        table = load_images(split)
        loader = DataLoader(ImageFiles(image_path(p) for p in table["path"]), batch_size=args.batch_size,
                            shuffle=False, num_workers=0, collate_fn=collate_pil)
        chunks = [encoder.encode_images(batch) for batch in tqdm(loader, desc=split, disable=None)]
        emb = np.concatenate(chunks).astype(np.float32, copy=False)
        out = config.embedding_path(split, args.preprocess)
        np.save(out, emb) # Save to the local

        # Sanity Check: Length = 1
        expected = (config.EXPECTED_UNIQUE_IMAGES[split], config.EMBED_DIM)
        norm_err = float(np.abs(np.linalg.norm(emb, axis=1) - 1.0).max())
        print(f"{split:<10} shape {emb.shape} (expected {expected}) {status(emb.shape == expected)}; "
              f"max |norm-1| {norm_err:.2e} {status(norm_err <= 1e-4 and np.isfinite(emb).all())}; "
              f"-> {out.relative_to(config.PROJECT_ROOT).as_posix()} ({time.time() - t0:.1f}s)", flush=True)

        # Just viewing the results, a quick comparison between the pad and crop preprocessed vectors
        other = [m for m in config.PREPROCESS_MODES if m != args.preprocess]
        other_path = config.embedding_path(split, other[0]) if other else None
        if other_path is not None and other_path.exists():
            other_emb = np.load(other_path)
            if other_emb.shape == emb.shape:
                cos = (emb * other_emb).sum(axis=1)
                print(f"{'':<10} cosine({args.preprocess}, {other[0]}) per image: mean {cos.mean():.4f}, "
                      f"min {cos.min():.4f}")


if __name__ == "__main__":
    main()
