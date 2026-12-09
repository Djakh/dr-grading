"""Evaluate trained checkpoints on the held-out test set with the *full* model
(images -> network), independently of the feature cache.

Produces metrics JSON, per-image predictions, confusion matrices, ROC and PR
curves, learning curves, a comparison table and CPU inference timings.

Usage:
    python -m src.evaluate --models resnet50 efficientnet_b0 vit_b16 --mode partial
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_curve
from torch.utils.data import DataLoader

from src.common import CLASS_NAMES, MODEL_SPECS, NUM_CLASSES
from src.data import FundusDataset, eval_transform, load_split
from src.metrics import compute_metrics
from src.models import count_params, data_config, load_checkpoint

COLORS = {"resnet50": "#2a6fdb", "efficientnet_b0": "#e07b28", "vit_b16": "#2e9e6a"}


@torch.no_grad()
def predict(model, loader, device):
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


@torch.no_grad()
def time_inference(model, device, n=30):
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(5):
        model(x)
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    single = (time.perf_counter() - t) / n * 1000
    xb = torch.randn(32, 3, 224, 224, device=device)
    model(xb)
    t = time.perf_counter()
    model(xb)
    batch = (time.perf_counter() - t) / 32 * 1000
    return single, batch


def plot_cm(cm, title, path):
    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else "#1a1a1a")
    short = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
    ax.set_xticks(range(5), short, rotation=30)
    ax.set_yticks(range(5), short)
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("True grade")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODEL_SPECS))
    ap.add_argument("--mode", default="partial")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--img_dir", default="data/processed/images_256")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    test_df = load_split(args.splits, "test")
    rows, curves = [], {}
    pred_table = test_df[["id_code", "diagnosis"]].copy()

    for key in args.models:
        tag = f"{key}_{args.mode}"
        model, ck = load_checkpoint(os.path.join(args.ckpt_dir, f"{tag}.pt"))
        model.to(args.device)
        mean, std = data_config(model)
        dl = DataLoader(FundusDataset(test_df, args.img_dir, eval_transform(mean, std)), batch_size=32)
        y, p = predict(model, dl, args.device)
        m = compute_metrics(y, p)
        single, batch = time_inference(model, args.device)
        hist = json.load(open(f"results/metrics/history_{tag}.json"))
        total, _ = count_params(model)
        m.update({"model": MODEL_SPECS[key][1], "best_epoch": ck["epoch"], "params_total": total,
                  "params_trainable": hist["params_trainable"], "inference_ms_batch1": single,
                  "inference_ms_per_img_batch32": batch, "train_minutes": hist["train_seconds"] / 60,
                  "device": args.device})
        json.dump(m, open(f"results/metrics/test_{tag}.json", "w"), indent=2)
        pred_table[f"pred_{key}"] = p.argmax(1)
        for c in range(NUM_CLASSES):
            pred_table[f"p{c}_{key}"] = p[:, c]
        curves[key] = (y, p)
        plot_cm(m["confusion_matrix"], f"{MODEL_SPECS[key][1]} - test confusion matrix",
                f"results/figures/cm_{tag}.png")
        cache_info = os.path.join("cache", key, "cache_info.json")
        cache_min = json.load(open(cache_info))["seconds"] / 60 if (args.mode == "partial" and os.path.exists(cache_info)) else 0.0
        m["cache_minutes"] = cache_min
        json.dump(m, open(f"results/metrics/test_{tag}.json", "w"), indent=2)
        rows.append({"Model": MODEL_SPECS[key][1], "Params (M)": total / 1e6,
                     "Trainable (M)": hist["params_trainable"] / 1e6,
                     "Accuracy": m["accuracy"], "Macro-P": m["macro_precision"], "Macro-R": m["macro_recall"],
                     "Macro-F1": m["macro_f1"], "QWK": m["qwk"], "Macro ROC-AUC": m["macro_roc_auc_ovr"],
                     "Macro PR-AUC": m["macro_pr_auc"], "Referable-DR AUC": m["referable_dr_auc"],
                     "CPU ms/img (bs=1)": single, "CPU ms/img (bs=32)": batch,
                     "Cache min": cache_min, "Train min": hist["train_seconds"] / 60, "Best epoch": ck["epoch"]})
        print(key, {k: round(v, 4) for k, v in m.items() if isinstance(v, float)}, flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(f"results/metrics/comparison_{args.mode}.csv", index=False)
    pred_table.to_csv(f"results/metrics/test_predictions_{args.mode}.csv", index=False)
    print(table.round(4).to_string(index=False))

    # ROC / PR curves: one panel per model, one line per class
    for kind in ["roc", "pr"]:
        fig, axes = plt.subplots(1, len(curves), figsize=(4.6 * len(curves), 4.2), squeeze=False)
        for ax, (key, (y, p)) in zip(axes[0], curves.items()):
            for c in range(NUM_CLASSES):
                yt = (y == c).astype(int)
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(yt, p[:, c])
                    auc = json.load(open(f"results/metrics/test_{key}_{args.mode}.json"))["per_class"][CLASS_NAMES[c]]["roc_auc"]
                    ax.plot(fpr, tpr, lw=1.6, label=f"{CLASS_NAMES[c]} ({auc:.3f})")
                else:
                    pr, rc, _ = precision_recall_curve(yt, p[:, c])
                    ap_ = json.load(open(f"results/metrics/test_{key}_{args.mode}.json"))["per_class"][CLASS_NAMES[c]]["pr_auc"]
                    ax.plot(rc, pr, lw=1.6, label=f"{CLASS_NAMES[c]} ({ap_:.3f})")
            if kind == "roc":
                ax.plot([0, 1], [0, 1], ls="--", c="#999", lw=1)
                ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
            else:
                ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
            ax.set_title(f"{MODEL_SPECS[key][1]} - one-vs-rest {kind.upper()}", fontsize=11)
            ax.legend(fontsize=7.5, loc="lower right" if kind == "roc" else "lower left")
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(f"results/figures/{kind}_curves_{args.mode}.png", dpi=160)
        plt.close(fig)

    # learning curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for key in curves:
        h = pd.DataFrame(json.load(open(f"results/metrics/history_{key}_{args.mode}.json"))["history"])
        c = COLORS[key]
        n = MODEL_SPECS[key][1]
        axes[0].plot(h.epoch, h.train_loss, c=c, ls="--", label=f"{n} train")
        axes[0].plot(h.epoch, h.val_loss, c=c, label=f"{n} val")
        axes[1].plot(h.epoch, h.train_macro_f1, c=c, ls="--", label=f"{n} train")
        axes[1].plot(h.epoch, h.val_macro_f1, c=c, label=f"{n} val")
        axes[2].plot(h.epoch, h.val_qwk, c=c, label=n)
    for ax, t in zip(axes, ["Loss (weighted CE)", "Macro-F1", "Validation QWK"]):
        ax.set_title(t, fontsize=11); ax.set_xlabel("Epoch"); ax.grid(alpha=0.25); ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(f"results/figures/learning_curves_{args.mode}.png", dpi=160)
    plt.close(fig)

    # metric comparison bar chart
    mets = ["Accuracy", "Macro-F1", "QWK", "Macro ROC-AUC", "Macro PR-AUC"]
    fig, ax = plt.subplots(figsize=(9, 4))
    wdt = 0.8 / len(rows)
    for i, r in enumerate(rows):
        key = [k for k in curves][i]
        ax.bar(np.arange(len(mets)) + i * wdt - 0.4 + wdt / 2, [r[m] for m in mets], wdt,
               label=r["Model"], color=COLORS[key])
    ax.set_xticks(range(len(mets)), mets)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test score")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Held-out test set comparison", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"results/figures/model_comparison_{args.mode}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
