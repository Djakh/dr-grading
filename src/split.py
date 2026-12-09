"""Leakage-aware train/validation/test split.

APTOS 2019 does not publish patient identifiers, so a patient-level split is
impossible. The dataset is, however, known to contain duplicated and
near-duplicated photographs (sometimes with different grades). We detect them
with perceptual hashing + vessel-pattern correlation, merge them into groups
with union-find, and then
perform a *stratified group* split so that every duplicate group lies entirely
in one subset (70 / 15 / 15).

Usage:
    python -m src.split --meta data/processed/meta.csv --out data/splits.csv
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PHASH_MAX_DIST = 8     # candidate pairs: perceptual-hash Hamming distance (out of 64 bits)
CORR_MIN = 0.5         # confirmed duplicates: vessel-pattern correlation inside the fundus mask

# Why two steps? On fundus photographs a 64-bit pHash mostly encodes the global
# layout (dark border, optic disc side), so different eyes often fall within a
# few bits of each other. Candidates are therefore confirmed by correlating the
# high-pass filtered green channel (vessel pattern) inside the eroded fundus
# mask; true duplicates score ~1.0, different eyes < 0.45 (see report).


def hex_to_bits(h):
    return np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))


def vessel_signature(path, size=128):
    im = cv2.resize(cv2.imread(path), (size, size), interpolation=cv2.INTER_AREA)
    g = im[:, :, 1].astype(np.float32)
    mask = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 15).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8)) > 0
    return g - cv2.GaussianBlur(g, (0, 0), 2.5), mask


def masked_corr(a, b):
    (x, mx), (y, my) = a, b
    m = mx & my
    if m.sum() < 500:
        return 0.0
    x, y = x[m] - x[m].mean(), y[m] - y[m].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-9))


def find_groups(meta, img_dir):
    P = np.stack([hex_to_bits(h) for h in meta.phash]).astype(np.uint8)
    n = len(meta)
    sig = {}

    def get(i):
        if i not in sig:
            sig[i] = vessel_signature(os.path.join(img_dir, f"{meta.id_code.iloc[i]}.png"))
        return sig[i]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = []
    for i in range(n):
        dp = (P[i + 1:] != P[i]).sum(1)
        for j in np.where(dp <= PHASH_MAX_DIST)[0] + i + 1:
            r = masked_corr(get(i), get(int(j)))
            if r < CORR_MIN:
                continue
            pairs.append((i, int(j), int(dp[j - i - 1]), r))
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    groups = np.array([find(i) for i in range(n)])
    return groups, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/processed/meta.csv")
    ap.add_argument("--out", default="data/splits.csv")
    ap.add_argument("--img_dir", default="data/processed/images_256")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    meta = pd.read_csv(args.meta)
    groups, pairs = find_groups(meta, args.img_dir)
    meta["group"] = groups

    # duplicate statistics for the report
    dup = meta[meta.duplicated("group", keep=False)]
    gstats = dup.groupby("group").diagnosis.agg(["size", "nunique"])
    stats = {
        "n_images": int(len(meta)),
        "n_duplicate_pairs": len(pairs),
        "n_images_in_duplicate_groups": int(len(dup)),
        "n_duplicate_groups": int(len(gstats)),
        "n_groups_with_conflicting_labels": int((gstats["nunique"] > 1).sum()),
        "n_images_in_conflicting_groups": int(gstats.loc[gstats["nunique"] > 1, "size"].sum()),
        "phash_candidate_max_dist": PHASH_MAX_DIST,
        "vessel_corr_min": CORR_MIN,
    }

    # 1) carve out ~15% test, 2) carve ~15% of the total from the rest as validation
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)
    rest_idx, test_idx = next(sgkf.split(meta, meta.diagnosis, meta.group))
    rest = meta.iloc[rest_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=args.seed)
    tr_rel, va_rel = next(sgkf2.split(rest, rest.diagnosis, rest.group))
    split = np.empty(len(meta), dtype=object)
    split[rest_idx[tr_rel]] = "train"
    split[rest_idx[va_rel]] = "val"
    split[test_idx] = "test"
    meta["split"] = split

    # sanity check: no group crosses subsets
    assert meta.groupby("group").split.nunique().max() == 1, "duplicate group leaked across splits"

    meta[["id_code", "diagnosis", "group", "split"]].to_csv(args.out, index=False)
    table = pd.crosstab(meta.split, meta.diagnosis, margins=True)
    print(table)
    stats["split_counts"] = {s: {str(k): int(v) for k, v in meta[meta.split == s].diagnosis.value_counts().sort_index().items()}
                             for s in ["train", "val", "test"]}
    os.makedirs("results/eda", exist_ok=True)
    with open("results/eda/split_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    pd.DataFrame(pairs, columns=["i", "j", "phash_dist", "vessel_corr"]).assign(
        id_i=lambda d: meta.id_code.values[d.i], id_j=lambda d: meta.id_code.values[d.j],
        grade_i=lambda d: meta.diagnosis.values[d.i], grade_j=lambda d: meta.diagnosis.values[d.j],
    ).to_csv("results/eda/duplicate_pairs.csv", index=False)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
