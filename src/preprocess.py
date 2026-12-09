"""Stage 1: preprocess APTOS 2019 images and collect per-image quality statistics.

For every labelled training image this script
  1. records original width/height/file size,
  2. computes image-quality descriptors inside the fundus mask
     (brightness, contrast, sharpness = variance of Laplacian, fundus area),
  3. crops the black border, pads to a square and resizes to 256x256,
  4. computes a perceptual hash used later to detect duplicate images.

Usage:
    python -m src.preprocess --raw data/raw/data --out data/processed
"""
import argparse
import os
from multiprocessing import Pool

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from src.common import CACHE_SIZE, crop_and_square, fundus_mask


def process_one(args):
    img_path, out_path = args
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False}
    h, w = img.shape[:2]
    # quality statistics computed on a 512-px-wide copy for speed
    scale = 512.0 / w
    small = cv2.resize(img, (512, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    mask = fundus_mask(small)
    green = small[:, :, 1]
    inside = mask > 0
    lap = cv2.Laplacian(green, cv2.CV_64F)
    stats = {
        "ok": True,
        "width": w,
        "height": h,
        "file_kb": os.path.getsize(img_path) / 1024,
        "brightness": float(green[inside].mean()) if inside.any() else 0.0,
        "contrast": float(green[inside].std()) if inside.any() else 0.0,
        "sharpness": float(lap[cv2.erode(mask, np.ones((15, 15), np.uint8)) > 0].var()) if inside.any() else 0.0,
        "fundus_frac": float(inside.mean()),
    }
    sq = crop_and_square(img, CACHE_SIZE)
    cv2.imwrite(out_path, sq)
    pil = Image.fromarray(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB))
    stats["phash"] = str(imagehash.phash(pil, hash_size=8))
    stats["dhash"] = str(imagehash.dhash(pil, hash_size=8))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/data", help="folder containing train.csv and train_images/")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.raw, "train.csv"))
    img_dir = os.path.join(args.out, f"images_{CACHE_SIZE}")
    os.makedirs(img_dir, exist_ok=True)
    jobs = [(os.path.join(args.raw, "train_images", f"{i}.png"), os.path.join(img_dir, f"{i}.png"))
            for i in df.id_code]
    with Pool(args.workers) as pool:
        rows = []
        for k, r in enumerate(pool.imap(process_one, jobs, chunksize=8)):
            rows.append(r)
            if k % 250 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    meta = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    meta = meta[meta.ok].drop(columns="ok")
    meta.to_csv(os.path.join(args.out, "meta.csv"), index=False)
    print("saved", len(meta), "rows")


if __name__ == "__main__":
    main()
