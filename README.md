# Multiclass Diabetic Retinopathy Classification (APTOS 2019)

Five-grade diabetic retinopathy (DR) classification of retinal fundus photographs on the
[ICDR scale](https://doi.org/10.1016/S0161-6420(03)00475-5) — **0 No DR · 1 Mild · 2 Moderate · 3 Severe · 4 Proliferative DR** —
comparing three deep-learning architectures (**ResNet50, EfficientNet-B0, ViT-B/16**) under one controlled protocol, with
Grad-CAM explanations and a Gradio demo application.

> Course project, Variant 1 (Stages 1–3). Research prototype — **not a medical device**.

## Results (held-out test set, n = 524)

Leakage-safe split (duplicate-aware), partial fine-tuning on a 2-core CPU, identical protocol for all models.

| Model | Params | Fine-tuned | Accuracy | Macro-P | Macro-R | Macro-F1 | QWK | Macro ROC-AUC | Macro PR-AUC | Referable-DR AUC | CPU ms/img |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet50 | 23.5M | 15.0M | 0.815 | 0.676 | 0.625 | **0.640** | 0.878 | 0.910 | 0.678 | 0.982 | 51 |
| EfficientNet-B0 | 4.0M | 3.2M | 0.821 | 0.692 | 0.694 | **0.687** | 0.894 | 0.923 | 0.682 | 0.966 | 16 |
| ViT-B/16 | 85.8M | 7.1M | 0.815 | 0.663 | 0.662 | **0.660** | 0.894 | 0.927 | 0.680 | 0.981 | 147 |

* **EfficientNet-B0** has the best macro-F1, accuracy and QWK and is the fastest model; **ViT-B/16** has the best macro ROC-AUC;
  **ResNet50** has the best referable-DR AUC (grade ≥ 2).
* 74 % of errors are between adjacent grades; Severe and PDR are the hardest grades (mean recall 0.40 and 0.48).
* Grad-CAM mass on the retina (a uniform map would give 69 %): ResNet50 85 %,
  ViT-B/16 76 %, EfficientNet-B0 67 % — the best-scoring model also uses the field-of-view border most
  (possible acquisition shortcut; see the report).

![Learning curves](results/figures/learning_curves_partial.png)
![Grad-CAM](results/xai/gradcam_cases_wide.png)


## Repository structure

```
dr-grading/
├── app/
│   ├── app.py                  # Gradio demo (upload / samples, model choice, probabilities, Grad-CAM, comparison tab)
│   └── examples/               # sample test images (created locally by src.make_examples, not committed)
├── configs/
│   ├── resnet50.json, efficientnet_b0.json, vit_b16.json   # CPU partial fine-tuning (reported results)
│   └── full/*.json             # GPU end-to-end fine-tuning
├── data/
│   └── splits.csv              # leakage-safe train/val/test split (committed; images are NOT)
├── docs/                       # generators for reports, paper and slide decks (built from results/)
├── notebooks/
│   └── colab_full_finetune.ipynb   # full end-to-end fine-tuning on a free GPU
├── src/
│   ├── download_data.py        # Kaggle API or Hugging Face mirror
│   ├── preprocess.py           # border crop, 256-px cache, quality stats, perceptual hashes
│   ├── split.py                # duplicate detection + stratified group split
│   ├── eda.py                  # exploratory data analysis figures and statistics
│   ├── models.py               # timm models, trunk/tail split, checkpoint loading
│   ├── cache_features.py       # frozen-trunk activation cache (CPU partial fine-tuning)
│   ├── train.py                # training (--mode partial | full)
│   ├── evaluate.py             # test metrics, confusion matrices, ROC/PR, learning curves, timing
│   ├── gradcam.py              # Grad-CAM for CNNs and ViT
│   ├── xai_analysis.py         # correct/incorrect case analysis, CAM-on-retina statistic
│   └── metrics.py, data.py, common.py, make_examples.py
├── results/
│   ├── eda/                    # EDA figures + JSON/CSV statistics
│   ├── metrics/                # per-model test metrics, histories, comparison table, predictions
│   ├── figures/                # learning curves, confusion matrices, ROC/PR curves
│   └── xai/                    # Grad-CAM figures and statistics
├── reports/                    # Stage 1, Stage 2 and Final reports (PDF)
├── paper/                      # scientific paper (PDF)
├── presentations/              # Stage 1, Stage 2 and Final presentations (PPTX)
├── checkpoints/                # trained weights (not committed – see "Model weights")
├── requirements.txt            # dependencies; requirements-lock.txt = exact tested versions
└── scripts_run_cpu.sh          # reproduces the reported experiments end-to-end
```

## Dataset

**APTOS 2019 Blindness Detection** — 3,662 labelled fundus photographs from Aravind Eye Hospital (India), 17 different
resolutions, strongly imbalanced (49 % No DR, 5 % Severe).

* Official source: <https://www.kaggle.com/competitions/aptos2019-blindness-detection> (accept the competition rules first).
* Licence: Kaggle competition rules — non-commercial research/education use, **no redistribution**. For this reason the
  repository contains no images; only `data/splits.csv` (image IDs + split) is committed.

```bash
# Option A – official Kaggle API (needs ~/.kaggle/kaggle.json)
python -m src.download_data --source kaggle
# Option B – public Hugging Face mirror with identical files
python -m src.download_data --source hf
```

## Installation

```bash
git clone https://github.com/<your-username>/dr-grading.git
cd dr-grading
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # exact versions: requirements-lock.txt
```

Python ≥ 3.10. CPU is enough for the demo; a GPU is recommended for full fine-tuning.

## Model weights

Checkpoints are too large for Git and are distributed separately (GitHub Release asset / Google Drive / Git LFS):

| File | Size | Contents |
|---|---|---|
| `checkpoints/resnet50_partial.pt` | 60 MB | fine-tuned `layer4` + head |
| `checkpoints/efficientnet_b0_partial.pt` | 13 MB | fine-tuned `blocks.5-6`, `conv_head`, head |
| `checkpoints/vit_b16_partial.pt` | 28 MB | fine-tuned last transformer block + head |

The partial checkpoints contain only the fine-tuned layers; the frozen layers are restored automatically from the public
ImageNet weights by `timm` (downloaded from the Hugging Face Hub on first use). Full checkpoints from the GPU notebook
(`*_full.pt`) are picked up automatically by the app when present.

## Run the demo application

```bash
python -m src.make_examples      # optional: copies sample test images into app/examples/ (needs the dataset)
python app/app.py                # open http://127.0.0.1:7860
python app/app.py --share        # temporary public URL
```

The app lets you upload an image or pick a sample, choose a model, and shows the preprocessed input, the probability of each
grade, the referable-DR probability (grade ≥ 2), the Grad-CAM heat-map and the inference time. A second tab runs all three models
side by side. Invalid inputs (no image, tiny, uniform or completely dark images, non-fundus colour profiles) are rejected or flagged.

## Reproduce the experiments

```bash
python -m src.preprocess                       # crop + cache 256-px images, quality statistics (~4 min)
python -m src.split                            # duplicate detection + leakage-safe split (data/splits.csv)
python -m src.eda                              # EDA figures -> results/eda/
./scripts_run_cpu.sh                           # cache trunk features, train 3 models, evaluate (CPU, ~1.5 h)
python -m src.xai_wide                         # landscape Grad-CAM figure
python -m src.xai_analysis --mode partial      # Grad-CAM analysis -> results/xai/
```

GPU end-to-end fine-tuning (same split, loss and metrics): open `notebooks/colab_full_finetune.ipynb` in Colab, or

```bash
python -m src.train --config configs/full/vit_b16.json --mode full --device cuda
python -m src.evaluate --mode full
```

### Training protocol (identical for all models)

| Setting | Value |
|---|---|
| Input | border-cropped, square-padded, 224×224, per-model pretrained normalisation |
| Augmentation | rotation 0–360°, h/v flips, random resized crop (0.85–1.0), mild colour jitter |
| Initialisation | ImageNet weights from `timm` (ViT: AugReg IN-21k → IN-1k), new 5-way head, dropout 0.2 |
| Fine-tuning (reported) | partial: frozen trunk, trainable last stage + head; 3 cached augmented views per training image |
| Loss | class-weighted cross-entropy, w_c ∝ n_c^-0.5, label smoothing 0.05 |
| Optimiser | AdamW, weight decay 0.01, cosine schedule with 1 warm-up epoch, batch 32 |
| LR / epochs | ResNet50 3e-4 / 12, EfficientNet-B0 1e-3 / 15, ViT-B/16 1e-4 / 10 |
| Selection | best validation macro-F1; test set evaluated once |
| Hardware | 2-core CPU, 8 GB RAM, no GPU (PyTorch 2.15 CPU) |

## Expected outputs

* `results/metrics/comparison_partial.csv` – the comparison table above
* `results/metrics/test_<model>_partial.json` – all metrics incl. per-class P/R/F1, ROC-AUC, PR-AUC and the confusion matrix
* `results/figures/` – learning curves, confusion matrices, ROC and PR curves, metric bar chart
* `results/xai/` – Grad-CAM for correct and incorrect predictions; share of CAM energy on the retina

## Documents

* `reports/Report1_Stage1_Dataset_and_Research_Design.pdf`
* `reports/Report2_Stage2_Model_Development_and_Comparison.pdf`
* `reports/Final_Report.pdf`
* `paper/Scientific_Paper.pdf`
* `presentations/Presentation1_Stage1.pptx`, `Presentation2_Stage2.pptx`, `Final_Presentation.pptx`

## Limitations

Single dataset and single grader per image; no patient IDs (duplicate-aware split only); partial fine-tuning on CPU at 224 px
(full fine-tuning at higher resolution is expected to improve the minority grades); Grad-CAM is a coarse explanation, not a lesion
segmentation. Not validated for clinical use.

## Citation of data and key methods

APTOS 2019 Blindness Detection (Kaggle, 2019); He et al. 2016 (ResNet); Tan & Le 2019 (EfficientNet); Dosovitskiy et al. 2021 (ViT);
Selvaraju et al. 2017 (Grad-CAM). Full reference list in the reports.
