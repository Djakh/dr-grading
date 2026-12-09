"""Explainability analysis with Grad-CAM.

1. Qualitative: the same test images (correct and incorrect predictions of the
   best model) explained by all three models side by side.
2. Quantitative: fraction of Grad-CAM energy that falls inside the retinal disc
   (vs. the black camera border) over the whole test set - a simple check for
   shortcut learning from acquisition artefacts.

Usage:
    python -m src.xai_analysis --mode partial
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import cv2

from src.common import MODEL_SPECS, fundus_mask
from src.data import eval_transform, load_split
from src.gradcam import GradCAM, overlay
from src.models import data_config, load_checkpoint

SHORT = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="partial")
    ap.add_argument("--img_dir", default="data/processed/images_256")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--n_quant", type=int, default=200)
    args = ap.parse_args()
    os.makedirs("results/xai", exist_ok=True)
    torch.set_num_threads(os.cpu_count())

    preds = pd.read_csv(f"results/metrics/test_predictions_{args.mode}.csv")
    comp = pd.read_csv(f"results/metrics/comparison_{args.mode}.csv")
    keys = list(MODEL_SPECS)
    best_key = keys[[MODEL_SPECS[k][1] for k in keys].index(comp.sort_values("Macro-F1").Model.iloc[-1])]
    conf = preds[[f"p{c}_{best_key}" for c in range(5)]].max(1)
    preds["conf_best"] = conf
    preds["correct_best"] = preds[f"pred_{best_key}"] == preds.diagnosis

    # pick 4 correct (different grades, confident) and 4 incorrect (most confident errors, diverse)
    correct, wrong = [], []
    for g in [4, 2, 3, 1]:
        c = preds[(preds.correct_best) & (preds.diagnosis == g)].sort_values("conf_best", ascending=False)
        if len(c):
            correct.append(c.iloc[0])
    errs = preds[~preds.correct_best].copy()
    errs["gap"] = (errs[f"pred_{best_key}"] - errs.diagnosis).abs()
    seen = set()
    for _, r in errs.sort_values(["gap", "conf_best"], ascending=False).iterrows():
        pair = (r.diagnosis, r[f"pred_{best_key}"])
        if pair not in seen:
            wrong.append(r)
            seen.add(pair)
        if len(wrong) == 4:
            break

    models = {}
    for k in keys:
        m, _ = load_checkpoint(f"checkpoints/{k}_{args.mode}.pt")
        models[k] = (m, GradCAM(m, k), eval_transform(*data_config(m)))

    def explain(id_code):
        img = Image.open(os.path.join(args.img_dir, f"{id_code}.png")).convert("RGB")
        rgb = np.array(img.resize((224, 224)))
        out = {}
        for k, (m, cam, tf) in models.items():
            heat, probs = cam(tf(img).unsqueeze(0))
            out[k] = (overlay(rgb, heat), probs, heat)
        return rgb, out

    cases = [("correct", r) for r in correct] + [("incorrect", r) for r in wrong]
    fig, axes = plt.subplots(len(cases), 4, figsize=(11, 2.9 * len(cases)))
    records = []
    for i, (kind, r) in enumerate(cases):
        rgb, out = explain(r.id_code)
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(f"{'CORRECT' if kind == 'correct' else 'ERROR'} ({MODEL_SPECS[best_key][1]})\n"
                             f"true: {SHORT[r.diagnosis]}", fontsize=9,
                             color="#1b7f3b" if kind == "correct" else "#b3261e")
        rec = {"id_code": r.id_code, "case": kind, "true": SHORT[r.diagnosis]}
        for j, k in enumerate(keys):
            ov, probs, _ = out[k]
            p = int(probs.argmax())
            axes[i, j + 1].imshow(ov)
            axes[i, j + 1].set_title(f"{MODEL_SPECS[k][1]}: {SHORT[p]} ({probs[p]:.0%})", fontsize=9,
                                     color="#1b7f3b" if p == r.diagnosis else "#b3261e")
            rec[k] = {"pred": SHORT[p], "conf": float(probs[p]), "probs": [round(float(x), 4) for x in probs]}
        records.append(rec)
        for a in axes[i]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig("results/xai/gradcam_cases.png", dpi=130)
    plt.close(fig)
    # individual figures for the slides (correct / incorrect / 2+2 defence figure)
    defence = [x for x in cases if x[0] == "correct"][:2] + [x for x in cases if x[0] == "incorrect"][:2]
    for kind, sub in [("correct", [x for x in cases if x[0] == "correct"]),
                      ("incorrect", [x for x in cases if x[0] == "incorrect"]), ("defence", defence)]:
        fig, axes = plt.subplots(len(sub), 4, figsize=(11, 2.9 * len(sub)))
        for i, (k_, r) in enumerate(sub):
            rgb, out = explain(r.id_code)
            axes[i, 0].imshow(rgb)
            pre = ("CORRECT - " if k_ == "correct" else "ERROR - ") if kind == "defence" else ""
            axes[i, 0].set_title(f"{pre}true: {SHORT[r.diagnosis]}", fontsize=10)
            for j, k in enumerate(keys):
                ov, probs, _ = out[k]
                p = int(probs.argmax())
                axes[i, j + 1].imshow(ov)
                axes[i, j + 1].set_title(f"{MODEL_SPECS[k][1]}: {SHORT[p]} ({probs[p]:.0%})", fontsize=10,
                                         color="#1b7f3b" if p == r.diagnosis else "#b3261e")
            for a in axes[i]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(f"results/xai/gradcam_{kind}.png", dpi=130)
        plt.close(fig)
    json.dump({"best_model": best_key, "cases": records}, open("results/xai/cases.json", "w"), indent=2)

    # quantitative: CAM energy inside the retinal disc
    test = load_split(args.splits, "test").sample(min(args.n_quant, 524), random_state=0)
    inside = {k: [] for k in keys}
    disc_area = []
    for _, r in test.iterrows():
        img = Image.open(os.path.join(args.img_dir, f"{r.id_code}.png")).convert("RGB")
        bgr = cv2.cvtColor(np.array(img.resize((224, 224))), cv2.COLOR_RGB2BGR)
        mask = cv2.erode(fundus_mask(bgr), np.ones((7, 7), np.uint8)) > 0
        disc_area.append(mask.mean())
        for k, (m, cam, tf) in models.items():
            heat, _ = cam(tf(img).unsqueeze(0))
            inside[k].append(float(heat[mask].sum() / (heat.sum() + 1e-8)))
    q = {k: {"mean_cam_energy_inside_disc": float(np.mean(v)), "std": float(np.std(v)),
             "pct_images_lt_80pct_inside": float(np.mean(np.array(v) < 0.8) * 100)} for k, v in inside.items()}
    q["mean_disc_area_fraction"] = float(np.mean(disc_area))
    q["n_images"] = len(test)
    json.dump(q, open("results/xai/cam_inside_disc.json", "w"), indent=2)
    print(json.dumps(q, indent=2))


if __name__ == "__main__":
    main()
