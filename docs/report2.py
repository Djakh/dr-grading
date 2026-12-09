"""Stage 2 report: architectures, loss justification, training methodology, metrics, comparison."""
import json

import pandas as pd

from docs.analysis import comparison_df, cost_df, facts
from docs.common import (KEYS, NAMES, REPORT_CSS, SHORT, Cite, R, cover, fig, load_all, render_pdf, table)
from docs.sections import LOSS_HTML, METRICS_HTML, arch_table_rows


def pct(x):
    return f"{100 * x:.1f}%"


def build():
    d = load_all()
    f = facts(d)
    t = d["test"]
    c = Cite()
    cfgs = {k: d["hist"][k]["config"] for k in KEYS}
    wts = json.load(open(R("results/metrics/class_weights.json")))
    bf, bq = NAMES[f["best_f1"]], NAMES[f["best_qwk"]]
    g = f["gaps"]

    comp = comparison_df(d)
    pc = f["per_class"]
    pc_cols = ["Grade", "Support"] + [f"{NAMES[k]} R" for k in KEYS] + [f"{NAMES[k]} F1" for k in KEYS]
    hp = pd.DataFrame([
        ["Input resolution", "224 x 224", "224 x 224", "224 x 224"],
        ["Pretrained weights", "ImageNet-1k (tv2)", "ImageNet-1k (RA)", "IN-21k -> IN-1k (AugReg)"],
        ["Trainable part", "layer4 + fc", "blocks 6-7 + conv_head + fc", "block 12 + norm + head"],
        ["Batch size", *[cfgs[k]["batch_size"] for k in KEYS]],
        ["Peak learning rate", *[f"{cfgs[k]['lr']:.0e}" for k in KEYS]],
        ["Optimizer", *["AdamW (wd 0.01)"] * 3],
        ["Schedule", *["1-epoch linear warm-up + cosine"] * 3],
        ["Epochs (max)", *[cfgs[k]["epochs"] for k in KEYS]],
        ["Best epoch (val macro-F1)", *[g[k]["best_epoch"] for k in KEYS]],
        ["Loss", *["weighted CE, beta 0.5, smoothing 0.05"] * 3],
        ["Head dropout", *[cfgs[k]["drop_rate"] for k in KEYS]],
        ["Augmented views cached / image", *["3 (1 clean + 2 random)"] * 3],
        ["Seconds per epoch (CPU)", *[f"{g[k]['epoch_sec']:.0f}" for k in KEYS]],
        ["Hardware", *["2 vCPU, 8 GB RAM, no GPU"] * 3],
    ], columns=["Setting", "ResNet50", "EfficientNet-B0", "ViT-B/16"])

    html = cover("Stage 2 Report - Model Development and Experimental Comparison",
                 "Multiclass Diabetic Retinopathy Classification: ResNet50 vs. EfficientNet-B0 vs. ViT-B/16",
                 "Controlled comparison of three deep-learning architectures on the leakage-safe APTOS 2019 split",
                 [("Deliverable", "Report 2 (Stage 2)"), ("Code", "src/train.py, src/evaluate.py, configs/")])
    html += f"""
<h1>Summary</h1>
<div class="kpis">{''.join(f'<div class="kpi"><div class="v">{t[k]["macro_f1"]:.3f}</div><div class="l">{NAMES[k]} test macro-F1</div></div>' for k in KEYS)}
{''.join(f'<div class="kpi"><div class="v">{t[k]["qwk"]:.3f}</div><div class="l">{NAMES[k]} QWK</div></div>' for k in KEYS)}</div>
<p>Three ImageNet-pretrained architectures were fine-tuned under an identical protocol (same split, preprocessing, augmented views,
loss, optimiser, schedule and model-selection rule) and evaluated once on the held-out test set of {t[KEYS[0]]['per_class']['No DR']['support'] + sum(t[KEYS[0]]['per_class'][n]['support'] for n in ['Mild','Moderate','Severe','Proliferative DR'])} images.
<b>{bf}</b> obtained the highest macro-F1 ({t[f['best_f1']]['macro_f1']:.3f}), accuracy ({t[f['best_f1']]['accuracy']:.3f}) and
quadratic weighted kappa ({t[f['best_qwk']]['qwk']:.4f}; ViT-B/16 {t['vit_b16']['qwk']:.4f}, practically tied). <!--SUMMARY_EXTRA--></p>

<h2>1. Changes since Stage 1</h2>
<ul><li>Duplicate detection was refined: perceptual-hash candidates are now confirmed by vessel-pattern correlation, which reduced false
duplicate groups from a single 368-image chain to {d['split']['n_duplicate_groups']} genuine groups (Report 1, Section 7).</li>
<li>Augmented views are generated with a fixed seed per (image, view) so that all three models see exactly the same pixels.</li>
<li>A GPU notebook for end-to-end fine-tuning was added (<code>notebooks/colab_full_finetune.ipynb</code>) using the same code path.</li>
<li><i>Instructor feedback on Stage 1: [add the comments you received and how they were addressed].</i></li></ul>

<h2>2. Model architectures</h2>
<p><b>ResNet50</b> {c('resnet')} stacks 16 bottleneck residual blocks (1x1-3x3-1x1 convolutions) in four stages; identity shortcuts
<i>y</i> = <i>F</i>(<i>x</i>) + <i>x</i> keep gradients well-conditioned in deep networks. It is the standard CNN baseline in DR studies
{c('li', 'dai')}. <b>EfficientNet-B0</b> {c('effnet')} is built from mobile inverted bottleneck (MBConv) blocks with depth-wise
convolutions and squeeze-and-excitation channel attention; its width, depth and resolution were found by neural architecture search
and compound scaling, giving ImageNet accuracy comparable to ResNet50 with ~6x fewer parameters. <b>ViT-B/16</b> {c('vit')} splits the
224x224 image into 196 patches of 16x16 px, embeds them linearly, adds a [CLS] token and learned position embeddings and processes
the sequence with 12 transformer blocks (multi-head self-attention, 12 heads, width 768). Self-attention gives a global receptive
field from the first layer but has weaker inductive biases (locality, translation equivariance), so it needs large-scale pre-training;
we therefore use the AugReg ImageNet-21k weights {c('augreg')}. All models come from <code>timm</code> {c('timm')}; the 1000-class
classifier is replaced by a randomly initialised 5-way linear layer with dropout 0.2.</p>
{table(pd.DataFrame(arch_table_rows(d), columns=["Model", "timm weights", "Pre-training", "Frozen trunk", "Fine-tuned tail", "Params (M)", "Trainable (M)"]), "Architectures, initialisation and the frozen/fine-tuned split used in the reported experiments.", 1)}

<h3>2.1 Fine-tuning procedure (initialisation and partial fine-tuning)</h3>
<p>Training was performed on a 2-core CPU without a GPU. Full end-to-end fine-tuning was benchmarked at 286 ms (ResNet50),
148 ms (EfficientNet-B0) and 761 ms (ViT-B/16) per training image, i.e. up to 33 minutes per epoch for ViT. We therefore use
<b>partial fine-tuning</b>, a standard transfer-learning regime {c('yosinski')}: early layers, which encode generic edges and textures,
are frozen; the last stage - where task-specific, high-level features are formed - and the classifier are trained. Each network is split
into a frozen <i>trunk</i> and a trainable <i>tail</i> (Table 1). Because the trunk is fixed and in evaluation mode, its output for a given
input is deterministic, so we compute it once and cache it: for every training image three views (the clean image and two seeded random
augmentations) and one clean view for validation/test images. During training, each epoch samples one of the three cached views per image,
so augmentation is still applied. We verified numerically that <code>tail(trunk(x))</code> equals <code>model(x)</code> exactly
(maximum absolute difference 0.0) for all three models. The tails contain 63% (ResNet50), 79% (EfficientNet-B0) and 8% (ViT-B/16) of
the parameters. Final <b>test evaluation always runs the complete model on images</b> (<code>src/evaluate.py</code>), independently of
the cache. The GPU notebook trains the same models end-to-end with identical loss and metrics.</p>

<h2>3. Loss function: mathematical justification</h2>
{LOSS_HTML.replace('<span class="wts"></span>', ', '.join(f'{w:.3f}' for w in wts['weights']))}

<h2>4. Training methodology and hyper-parameters</h2>
<p>All runs use seed 42, the split in <code>data/splits.csv</code> (train {d['split_table'].loc['train'].sum()}, validation
{d['split_table'].loc['val'].sum()}, test {d['split_table'].loc['test'].sum()} images) and AdamW {c('adamw')}. Learning rates were set
per architecture following common fine-tuning practice (transformers need smaller rates than CNNs; the small EfficientNet head tolerates a
larger one); no test-set information was used for any choice. After every epoch, loss, accuracy, macro-F1 and QWK are computed on the
validation set and the checkpoint with the highest validation macro-F1 is kept. Configurations are stored as JSON in
<code>configs/</code> and copied into every checkpoint and history file.</p>
{table(hp, "Training configuration (identical except for the learning rate and number of epochs).", 2)}

<h2>5. Evaluation metrics</h2>
{METRICS_HTML}

<h2>6. Results</h2>
<h3>6.1 Learning curves</h3>
{fig("results/figures/learning_curves_partial.png", "Training (dashed) and validation (solid) loss and macro-F1 per epoch, and validation QWK.", 1)}
<p><!--CURVES_TEXT--></p>

<h3>6.2 Test-set comparison</h3>
{table(comp, "Held-out test results (n = 524). Macro metrics weight all five grades equally.", 3, {"Params (M)": lambda v: f"{v:.2f}", "Trainable (M)": lambda v: f"{v:.2f}"})}
{fig("results/figures/model_comparison_partial.png", "Test metrics per model.", 2, "82%")}
<p><!--COMPARISON_TEXT--></p>

<h3>6.3 Per-class performance and confusion matrices</h3>
{table(pc[pc_cols], "Per-grade recall (R) and F1 on the test set.", 4)}
<div class="two">{fig("results/figures/cm_resnet50_partial.png", "ResNet50", "3a")}{fig("results/figures/cm_efficientnet_b0_partial.png", "EfficientNet-B0", "3b")}{fig("results/figures/cm_vit_b16_partial.png", "ViT-B/16", "3c")}</div>
<p class="small">Confusion matrices: counts and row-normalised percentages (recall per true grade).</p>
<p><!--CM_TEXT--></p>

<h3>6.4 ROC and precision-recall curves</h3>
{fig("results/figures/roc_curves_partial.png", "One-vs-rest ROC curves per grade (AUC in legend).", 4)}
{fig("results/figures/pr_curves_partial.png", "One-vs-rest precision-recall curves (average precision in legend). The chance level of each curve equals the grade prevalence.", 5)}
<p><!--ROC_TEXT--></p>

<h3>6.5 Computational cost</h3>
{table(cost_df(d), "Model size and cost. Latency: CPU, 2 threads, mean after warm-up. Cache min = one-off frozen-trunk feature extraction (EfficientNet-B0 timing was slowed by a concurrent EDA job); Train min = tail training.", 5, {"Params (M)": lambda v: f"{v:.2f}", "Trainable (M)": lambda v: f"{v:.2f}", "CPU ms/img (bs=1)": lambda v: f"{v:.0f}", "CPU ms/img (bs=32)": lambda v: f"{v:.0f}", "Cache min": lambda v: f"{v:.1f}", "Train min": lambda v: f"{v:.1f}"})}

<h2>7. Discussion: strengths, weaknesses and errors</h2>
<!--DISCUSSION-->

<h2>8. Conclusions and plan for Stage 3</h2>
<!--CONCLUSION-->
<h2>References</h2>{c.bibliography()}
"""
    from docs.narrative import fill_report2
    html = fill_report2(html, d, f)
    render_pdf(html, REPORT_CSS, R("reports/Report2_Stage2_Model_Development_and_Comparison.pdf"),
               "Stage 2 Report - Diabetic Retinopathy Classification")


if __name__ == "__main__":
    build()
