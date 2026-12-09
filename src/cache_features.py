"""Cache frozen-trunk activations for partial fine-tuning on CPU.

Train images: K views (view 0 = un-augmented, views 1..K-1 = seeded random
augmentations, identical across models). Val/test: the single eval view.

Usage:
    python -m src.cache_features --model resnet50 --views 3
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.common import seed_everything
from src.data import FundusDataset, eval_transform, load_split, train_transform
from src.models import build_model, data_config, forward_trunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--img_dir", default="data/processed/images_256")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed_everything(args.seed)
    torch.set_num_threads(os.cpu_count())

    model = build_model(args.model).eval()
    mean, std = data_config(model)
    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    for split in ["train", "val", "test"]:
        df = load_split(args.splits, split)
        K = args.views if split == "train" else 1
        arr = None
        for v in range(K):
            tf = eval_transform(mean, std) if v == 0 else train_transform(mean, std)
            ds = FundusDataset(df, args.img_dir, tf, view=v, view_seed=args.seed if v > 0 else None)
            dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0)
            pos = 0
            for x, _ in dl:
                f = forward_trunk(model, args.model, x).numpy().astype(np.float16)
                if arr is None:
                    arr = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}.npy"), mode="w+",
                                                    dtype=np.float16, shape=(len(df), K) + f.shape[1:])
                arr[pos:pos + len(f), v] = f
                pos += len(f)
            print(f"[{args.model}] {split} view {v + 1}/{K} done  ({time.time() - t0:.0f}s)", flush=True)
        arr.flush()
        np.save(os.path.join(out_dir, f"{split}_labels.npy"), df.diagnosis.values)
        del arr
    with open(os.path.join(out_dir, "cache_info.json"), "w") as f:
        json.dump({"views": args.views, "seconds": time.time() - t0}, f)


if __name__ == "__main__":
    main()
