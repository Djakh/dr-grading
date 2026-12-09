"""Landscape version of the Grad-CAM case figure (cases as columns) for the two-column paper and slides."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.common import MODEL_SPECS
from src.data import eval_transform
from src.gradcam import GradCAM, overlay
from src.models import data_config, load_checkpoint

SHORT = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


def main(mode="partial", img_dir="data/processed/images_256"):
    cases = json.load(open("results/xai/cases.json"))["cases"]
    keys = list(MODEL_SPECS)
    models = {}
    for k in keys:
        m, _ = load_checkpoint(f"checkpoints/{k}_{mode}.pt")
        models[k] = (m, GradCAM(m, k), eval_transform(*data_config(m)))
    fig, axes = plt.subplots(4, len(cases), figsize=(2.05 * len(cases), 8.9))
    for j, c in enumerate(cases):
        img = Image.open(os.path.join(img_dir, f"{c['id_code']}.png")).convert("RGB")
        rgb = np.array(img.resize((224, 224)))
        axes[0, j].imshow(rgb)
        tag = "CORRECT" if c["case"] == "correct" else "ERROR"
        axes[0, j].set_title(f"({j + 1}) {tag}\ntrue: {c['true']}", fontsize=9,
                             color="#1b7f3b" if c["case"] == "correct" else "#b3261e")
        for i, k in enumerate(keys):
            m, cam, tf = models[k]
            heat, probs = cam(tf(img).unsqueeze(0))
            p = int(probs.argmax())
            axes[i + 1, j].imshow(overlay(rgb, heat))
            axes[i + 1, j].set_title(f"{SHORT[p]} {probs[p]:.0%}", fontsize=9,
                                     color="#1b7f3b" if SHORT[p] == c["true"] else "#b3261e")
    for i, lab in enumerate(["Input"] + [MODEL_SPECS[k][1] for k in keys]):
        axes[i, 0].text(-18, 112, lab, rotation=90, ha="right", va="center", fontsize=10, fontweight="bold")
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig("results/xai/gradcam_cases_wide.png", dpi=140)
    print("saved results/xai/gradcam_cases_wide.png")


if __name__ == "__main__":
    main()
