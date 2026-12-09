"""Stage 1 exploratory data analysis for APTOS 2019.

Usage:
    python -m src.eda
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.common import CLASS_NAMES

OUT = "results/eda"
PAL = ["#4c9f70", "#e3b23c", "#e07b28", "#c8423b", "#7a2e8e"]
SHORT = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=160)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_csv("data/processed/meta.csv")
    splits = pd.read_csv("data/splits.csv")
    meta = meta.merge(splits[["id_code", "group", "split"]], on="id_code")
    img_dir = "data/processed/images_256"
    summary = {}

    # 1. class distribution
    cnt = meta.diagnosis.value_counts().sort_index()
    summary["class_counts"] = {CLASS_NAMES[k]: int(v) for k, v in cnt.items()}
    summary["class_pct"] = {CLASS_NAMES[k]: round(100 * v / len(meta), 2) for k, v in cnt.items()}
    summary["imbalance_ratio_max_min"] = round(cnt.max() / cnt.min(), 2)
    summary["n_images"] = int(len(meta))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(SHORT, cnt.values, color=PAL)
    for b, v in zip(bars, cnt.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 20, f"{v}\n({100 * v / len(meta):.1f}%)", ha="center", fontsize=9)
    ax.set_ylabel("Images")
    ax.set_title(f"APTOS 2019 class distribution (n={len(meta)})", fontsize=11)
    ax.set_ylim(0, cnt.max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "class_distribution.png")

    # 2. split distribution
    ct = pd.crosstab(meta.split, meta.diagnosis).reindex(["train", "val", "test"])
    ct.columns = SHORT
    ct.to_csv(os.path.join(OUT, "split_class_table.csv"))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    pct = ct.div(ct.sum(1), axis=0) * 100
    left = np.zeros(3)
    for i, c in enumerate(SHORT):
        ax.barh(pct.index, pct[c], left=left, color=PAL[i], label=c)
        left += pct[c].values
    for j, s in enumerate(pct.index):
        ax.text(101, j, f"n={ct.loc[s].sum()}", va="center", fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("% of subset")
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    ax.invert_yaxis()
    savefig(fig, "split_distribution.png")

    # 3. image dimensions
    meta["res"] = meta.width.astype(str) + "x" + meta.height.astype(str)
    top_res = meta.res.value_counts().head(10)
    summary["n_distinct_resolutions"] = int(meta.res.nunique())
    summary["top_resolutions"] = {k: int(v) for k, v in top_res.items()}
    summary["width_range"] = [int(meta.width.min()), int(meta.width.max())]
    summary["height_range"] = [int(meta.height.min()), int(meta.height.max())]
    summary["median_size"] = [int(meta.width.median()), int(meta.height.median())]
    summary["file_mb_mean"] = round(meta.file_kb.mean() / 1024, 2)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for c in range(5):
        d = meta[meta.diagnosis == c]
        ax.scatter(d.width + np.random.uniform(-25, 25, len(d)), d.height + np.random.uniform(-25, 25, len(d)),
                   s=8, alpha=0.45, color=PAL[c], label=SHORT[c])
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title(f"Original image sizes ({meta.res.nunique()} distinct resolutions)", fontsize=11)
    ax.legend(markerscale=2.5, fontsize=8)
    ax.grid(alpha=0.25)
    savefig(fig, "image_dimensions.png")

    # resolution vs grade (possible acquisition shortcut)
    meta["res_group"] = np.where(meta.res.isin(top_res.index[:6]), meta.res, "other")
    rg = pd.crosstab(meta.res_group, meta.diagnosis, normalize="index") * 100
    rg.columns = SHORT
    rg["n"] = meta.res_group.value_counts()
    rg = rg.sort_values("n", ascending=False)
    rg.round(1).to_csv(os.path.join(OUT, "resolution_vs_grade.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    left = np.zeros(len(rg))
    for i, c in enumerate(SHORT):
        ax.barh(rg.index, rg[c], left=left, color=PAL[i], label=c)
        left += rg[c].values
    for j, (idx, n) in enumerate(rg.n.items()):
        ax.text(101, j, f"n={n}", va="center", fontsize=8)
    ax.set_xlim(0, 115)
    ax.invert_yaxis()
    ax.set_xlabel("% of images with this resolution")
    ax.set_title("Grade mix differs strongly by camera resolution (shortcut risk)", fontsize=11)
    ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.45, -0.38), frameon=False)
    savefig(fig, "resolution_vs_grade.png")

    # 4. quality descriptors
    q = ["brightness", "contrast", "sharpness", "fundus_frac"]
    titles = ["Brightness (mean green, 0-255)", "Contrast (std green)", "Sharpness (var. of Laplacian, log)",
              "Fundus area fraction"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, col, t in zip(axes, q, titles):
        data = [np.log10(meta[meta.diagnosis == c][col] + 1) if col == "sharpness" else meta[meta.diagnosis == c][col]
                for c in range(5)]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, col_ in zip(bp["boxes"], PAL):
            patch.set_facecolor(col_)
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, 6), SHORT, rotation=30, fontsize=8)
        ax.set_title(t, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    savefig(fig, "quality_by_grade.png")
    qs = meta.groupby("diagnosis")[q].median()
    qs.index = SHORT
    qs.round(2).to_csv(os.path.join(OUT, "quality_medians_by_grade.csv"))
    blur_thr = meta.sharpness.quantile(0.05)
    dark_thr = 40
    meta["flag_blurry"] = meta.sharpness < blur_thr
    meta["flag_dark"] = meta.brightness < dark_thr
    meta["flag_overexposed"] = meta.brightness > 170
    summary["quality"] = {
        "sharpness_p05": round(float(blur_thr), 2),
        "n_blurry_p05": int(meta.flag_blurry.sum()),
        "n_dark_lt40": int(meta.flag_dark.sum()),
        "n_overexposed_gt170": int(meta.flag_overexposed.sum()),
        "blurry_by_grade": {SHORT[k]: int(v) for k, v in meta[meta.flag_blurry].diagnosis.value_counts().sort_index().items()},
        "brightness_median": round(float(meta.brightness.median()), 1),
    }

    def grid(df, name, title, ncol=6):
        n = len(df)
        rows = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(rows, ncol, figsize=(2.1 * ncol, 2.3 * rows))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (_, r) in zip(axes.ravel(), df.iterrows()):
            ax.imshow(Image.open(os.path.join(img_dir, f"{r.id_code}.png")))
            ax.set_title(f"{SHORT[r.diagnosis]}  {r.width}x{r.height}", fontsize=7.5)
        fig.suptitle(title, fontsize=11)
        savefig(fig, name)

    # 5. representative samples
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(5, 5, figsize=(11, 11.6))
    for c in range(5):
        ids = meta[meta.diagnosis == c].sample(5, random_state=rng).id_code
        for j, i in enumerate(ids):
            axes[c, j].imshow(Image.open(os.path.join(img_dir, f"{i}.png")))
            axes[c, j].axis("off")
        axes[c, 0].text(-20, 128, SHORT[c], rotation=90, va="center", ha="right", fontsize=11, color=PAL[c],
                        fontweight="bold")
    fig.suptitle("Representative samples per grade (after border crop, 256x256)", fontsize=12)
    savefig(fig, "samples_per_grade.png")

    # 6. quality problems
    worst = pd.concat([meta.nsmallest(4, "sharpness"), meta.nsmallest(4, "brightness"), meta.nlargest(4, "brightness")])
    grid(worst, "quality_issues.png", "Quality issues: blurriest (row 1), darkest (row 2), brightest (row 3)", ncol=4)

    # 7. adjacent-stage zoom (centre crops at higher resolution from the raw image)
    raw_dir = "data/raw/data/train_images"
    if os.path.isdir(raw_dir):
        fig, axes = plt.subplots(2, 5, figsize=(13, 5.6))
        for c in range(5):
            ids = meta[(meta.diagnosis == c) & (meta.width >= 2000)].sample(2, random_state=3).id_code.values
            for row, i in enumerate(ids):
                im = Image.open(os.path.join(raw_dir, f"{i}.png")).convert("RGB")
                w, h = im.size
                s = min(w, h) // 3
                crop = im.crop((w // 2 - s // 2 + w // 10, h // 2 - s // 2, w // 2 + s // 2 + w // 10, h // 2 + s // 2))
                axes[row, c].imshow(crop.resize((400, 400)))
                axes[row, c].axis("off")
            axes[0, c].set_title(SHORT[c], fontsize=11, color=PAL[c], fontweight="bold")
        fig.suptitle("Full-resolution central crops: lesions that separate adjacent grades are only a few pixels "
                     "wide after downsampling", fontsize=10.5)
        savefig(fig, "adjacent_grades_zoom.png")

    # 8. feature-space overlap between grades (ImageNet EfficientNet-B0 embeddings)
    import timm
    from sklearn.manifold import TSNE
    from src.data import eval_transform
    m = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_data_config({}, model=m)
    tf = eval_transform(cfg["mean"], cfg["std"])
    feats = []
    with torch.no_grad():
        for k in range(0, len(meta), 64):
            x = torch.stack([tf(Image.open(os.path.join(img_dir, f"{i}.png")).convert("RGB"))
                             for i in meta.id_code.values[k:k + 64]])
            feats.append(m(x).numpy())
    F = np.concatenate(feats)
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    cents = np.stack([F[meta.diagnosis.values == c].mean(0) for c in range(5)])
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True)
    dist = 1 - cents @ cents.T
    pd.DataFrame(dist, index=SHORT, columns=SHORT).round(4).to_csv(os.path.join(OUT, "grade_centroid_cosine_distance.csv"))
    summary["centroid_cosine_distance"] = {f"{SHORT[i]}-{SHORT[j]}": round(float(dist[i, j]), 4)
                                           for i in range(5) for j in range(i + 1, 5)}
    emb = TSNE(n_components=2, perplexity=35, random_state=0, init="pca").fit_transform(F)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    for c in range(5):
        sel = meta.diagnosis.values == c
        axes[0].scatter(emb[sel, 0], emb[sel, 1], s=5, alpha=0.55, color=PAL[c], label=SHORT[c])
    axes[0].legend(markerscale=3, fontsize=8)
    axes[0].set_title("t-SNE of ImageNet EfficientNet-B0 embeddings", fontsize=11)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    im = axes[1].imshow(dist, cmap="viridis")
    for i in range(5):
        for j in range(5):
            axes[1].text(j, i, f"{dist[i, j]:.3f}", ha="center", va="center", fontsize=8,
                         color="white" if dist[i, j] < dist.max() * 0.6 else "black")
    axes[1].set_xticks(range(5), SHORT, rotation=30, fontsize=8)
    axes[1].set_yticks(range(5), SHORT, fontsize=8)
    axes[1].set_title("Cosine distance between grade centroids", fontsize=11)
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    savefig(fig, "feature_space_grades.png")

    meta.to_csv(os.path.join(OUT, "image_level_stats.csv"), index=False)
    summary["split"] = json.load(open(os.path.join(OUT, "split_stats.json")))
    json.dump(summary, open(os.path.join(OUT, "eda_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
