"""Final project report (Stage 3)."""
import pandas as pd

from docs.analysis import comparison_df, cost_df, facts
from docs.common import (KEYS, NAMES, REPO_URL, REPORT_CSS, Cite, R, cover, fig, load_all, render_pdf, table)
from docs.sections import LOSS_HTML, METRICS_HTML
import json


def build():
    d = load_all()
    f = facts(d)
    t = d["test"]
    e, s = d["eda"], d["split"]
    c = Cite()
    wts = json.load(open(R("results/metrics/class_weights.json")))
    xq = d["xai_quant"]
    best = f["best_f1"]

    err_tbl = pd.DataFrame([
        ["No image submitted", "Error message 'No image was provided.'"],
        ["Image smaller than 128 px", "Rejected with the actual size in the message"],
        ["Almost black image (fundus area < 20%)", "Rejected: 'does not look like a fundus photograph'"],
        ["Uniform colour / no structure", "Rejected"],
        ["No dark border or atypical colour (red channel not dominant)", "Prediction shown with an explicit reliability warning"],
        ["Greyscale or RGBA input", "Converted to RGB automatically"],
        ["Checkpoint missing", "Clear message naming the expected file in checkpoints/"],
        ["Any other runtime exception", "Caught, logged to console, reported in the UI without crashing the server"],
    ], columns=["Situation", "Behaviour"])

    html = cover("Final Project Report - Stage 3",
                 "Multiclass Diabetic Retinopathy Classification with CNNs and Vision Transformers",
                 "Dataset preparation, comparison of three deep-learning models, explainability and a working Gradio application",
                 [("Repository", REPO_URL), ("Deliverable", "Final report (Stage 3)")])
    html += f"""
<h1>Executive summary</h1>
<div class="kpis">{''.join(f'<div class="kpi"><div class="v">{t[k]["macro_f1"]:.3f}</div><div class="l">{NAMES[k]}<br>macro-F1</div></div>' for k in KEYS)}
<div class="kpi"><div class="v">{t[best]["qwk"]:.3f}</div><div class="l">{NAMES[best]}<br>QWK</div></div>
<div class="kpi"><div class="v">{t[best]["referable_dr_auc"]:.3f}</div><div class="l">{NAMES[best]}<br>referable-DR AUC</div></div></div>
<!--EXEC_SUMMARY-->

<h2>1. Introduction and objectives</h2>
<p>Diabetic retinopathy (DR) affects roughly one in five people with diabetes {c('teo')} and is graded on the five-level ICDR scale
{c('wilkinson')}. Deep learning matches specialists for <i>referable</i> DR {c('gulshan', 'ting', 'abramoff')}, but the full five-grade task
remains difficult because adjacent grades differ only in small lesions {c('pratt', 'li')}. This project (Variant 1) set out to
(O1) build a leakage-aware, reproducible pipeline for APTOS 2019 {c('aptos')}; (O2) train and compare ResNet50 {c('resnet')},
EfficientNet-B0 {c('effnet')} and ViT-B/16 {c('vit')} under identical conditions; (O3) evaluate with imbalance-aware metrics, parameter
counts and inference time; (O4) explain predictions with Grad-CAM {c('gradcam')}; and (O5) deliver a working application and a public
repository. All numbers in this report are read programmatically from the <code>results/</code> folder of the repository.</p>

<h2>2. Development process</h2>
{fig("results/figures/pipeline_diagram.png", "End-to-end pipeline implemented in the repository.", 1)}
<table><thead><tr><th>Stage</th><th>Work done</th><th>Main outputs</th></tr></thead><tbody>
<tr><td>1 - Data and design</td><td>Literature review (12 DR studies + method papers), download script, preprocessing, quality statistics, duplicate detection, leakage-safe split, EDA</td><td>Report 1, Presentation 1, <code>results/eda/</code>, <code>data/splits.csv</code></td></tr>
<tr><td>2 - Models</td><td>Three architectures, partial fine-tuning with cached trunk activations, weighted label-smoothed CE, full evaluation suite</td><td>Report 2, Presentation 2, <code>results/metrics</code>, <code>results/figures</code>, checkpoints</td></tr>
<tr><td>3 - Product</td><td>Grad-CAM for CNN and ViT, error analysis, Gradio app, GitHub packaging, GPU notebook, paper</td><td>App, README, final report, paper, final presentation</td></tr>
</tbody></table>

<h2>3. Dataset preparation</h2>
<p>APTOS 2019 contains {e['n_images']:,} labelled photographs from {e['n_distinct_resolutions']} camera resolutions. The class
distribution is strongly imbalanced ({e['class_pct']['No DR']}% No DR, {e['class_pct']['Severe']}% Severe; ratio {e['imbalance_ratio_max_min']}:1).
EDA revealed two acquisition effects that a model could exploit as shortcuts {c('geirhos')}: grade composition varies drastically with
resolution (all 351 images at 2048x1536 are No DR) and healthy images are brighter and sharper. Preprocessing therefore crops the black
border, pads to a square and resizes to 224 px, removing the aspect-ratio and border cues. We found {s['n_duplicate_pairs']} confirmed
duplicate pairs ({s['n_images_in_duplicate_groups']} images, {s['n_duplicate_groups']} groups), {s['n_groups_with_conflicting_labels']} of them
with conflicting grades, using perceptual hashing confirmed by vessel-pattern correlation; a stratified group split keeps every group in
one subset (train 2,614 / validation 524 / test 524).</p>
<div class="two">{fig("results/eda/class_distribution.png", "Class distribution.", 2)}{fig("results/eda/resolution_vs_grade.png", "Grade mix by camera resolution.", 3)}</div>

<h2>4. Model implementation</h2>
<p>All models are ImageNet-pretrained <code>timm</code> {c('timm')} networks with a new 5-way head (dropout 0.2). Because training ran on a
2-core CPU, each network was split into a frozen trunk and a fine-tuned tail (ResNet50: <code>layer4</code>+fc, 14.97M trainable;
EfficientNet-B0: last two MBConv stages + conv head, 3.16M; ViT-B/16: last transformer block + head, 7.09M). Trunk activations for three
seeded augmented views per training image are cached once, then the tails are trained with AdamW {c('adamw')}, a cosine schedule and
batch size 32; the checkpoint with the best validation macro-F1 is kept. Test evaluation always runs the complete network on images.
<code>tail(trunk(x)) = model(x)</code> was verified to hold exactly. The same code trains every layer on a GPU
(<code>--mode full</code>, Colab notebook).</p>
<h3>4.1 Loss function</h3>
{LOSS_HTML.replace('<span class="wts"></span>', ', '.join(f'{w:.3f}' for w in wts['weights'])).replace('Cui et al.', 'Cui et al. ' + c('cui'))}
<h3>4.2 Metrics</h3>
{METRICS_HTML}

<h2>5. Comparison of the three models</h2>
{table(comparison_df(d), "Held-out test results (n = 524).", 1, {"Params (M)": lambda v: f"{v:.2f}", "Trainable (M)": lambda v: f"{v:.2f}"})}
{fig("results/figures/learning_curves_partial.png", "Learning curves (dashed = training, solid = validation).", 4)}
<div class="two">{fig("results/figures/cm_resnet50_partial.png", "ResNet50", "5a")}{fig("results/figures/cm_efficientnet_b0_partial.png", "EfficientNet-B0", "5b")}{fig("results/figures/cm_vit_b16_partial.png", "ViT-B/16", "5c")}</div>
{fig("results/figures/roc_curves_partial.png", "One-vs-rest ROC curves per grade.", 6)}
{table(cost_df(d), "Computational cost on the 2-core CPU.", 2, {"Params (M)": lambda v: f"{v:.2f}", "Trainable (M)": lambda v: f"{v:.2f}", "CPU ms/img (bs=1)": lambda v: f"{v:.0f}", "CPU ms/img (bs=32)": lambda v: f"{v:.0f}", "Cache min": lambda v: f"{v:.1f}", "Train min": lambda v: f"{v:.1f}"})}
<!--COMPARISON_DISCUSSION-->

<h2>6. Explainability analysis</h2>
<p>Grad-CAM {c('gradcam')} weights the feature maps <i>A</i><sup>k</sup> of a target layer by the spatially averaged gradient of the class
score, L = ReLU(&Sigma;<sub>k</sub> &alpha;<sub>k</sub> A<sup>k</sup>), &alpha;<sub>k</sub> = mean<sub>ij</sub> &part;y<sup>c</sup>/&part;A<sup>k</sup><sub>ij</sub>.
For the CNNs the target is the last 7x7 feature map. For ViT-B/16 the [CLS] token alone feeds the classifier, so gradients of the final
patch tokens are zero; we therefore use the input of the last block's attention (<code>blocks[11].norm1</code>) and reshape the 196 patch
tokens to a 14x14 map.</p>
{fig("results/xai/gradcam_correct.png", "Grad-CAM for correctly classified test images (selected as the most confident correct prediction of the best model per grade). Title colour: green = correct, red = wrong for that model.", 7, "92%")}
{fig("results/xai/gradcam_incorrect.png", "Grad-CAM for misclassified test images (the most confident errors of the best model, one per error type).", 8, "92%")}
<!--XAI_TEXT-->

<h2>7. Application</h2>
<p>The demonstration application (<code>app/app.py</code>) is built with Gradio. It reuses the exact preprocessing and model-loading code
of the training pipeline, so there is no train/serve skew. Models are loaded lazily and cached in memory; GPU-trained full checkpoints are
preferred automatically when present.</p>
{fig("results/figures/app_architecture.png", "Application architecture.", 9, "90%")}
{fig("results/figures/app_screenshot.png", "The running application on a held-out sample whose true grade is PDR: EfficientNet-B0 predicts Severe (69%) - an adjacent-grade under-estimate - with a referable-DR probability of 98.8%; probabilities, preprocessed input and Grad-CAM are shown.", 10, "96%")}
{fig("results/figures/app_screenshot_compare.png", "'Compare all models' tab on the same image: ResNet50 predicts Moderate, EfficientNet-B0 and ViT-B/16 Severe (true grade PDR), with per-class probabilities, latency and one Grad-CAM per model.", 11, "96%")}
{table(err_tbl, "Input validation and error handling.", 3)}

<h2>8. Repository and reproducibility</h2>
<p>The repository ({REPO_URL}) contains the complete source code, <code>requirements.txt</code> (and exact versions in
<code>requirements-lock.txt</code>), the README with installation and execution instructions, training and evaluation scripts for all
three models, the committed split file, all result files and figures, the reports, the paper and the presentations. Images and
checkpoints are not committed (licence and size); the README documents how to obtain the data (Kaggle API or mirror) and the weights.</p>
<pre>pip install -r requirements.txt
python -m src.download_data --source hf        # or --source kaggle
python -m src.preprocess &amp;&amp; python -m src.split &amp;&amp; python -m src.eda
./scripts_run_cpu.sh                            # cache, train and evaluate the 3 models
python -m src.xai_analysis --mode partial
python app/app.py                               # http://127.0.0.1:7860</pre>

<h2>9. Limitations and future work</h2>
<!--LIMITATIONS-->

<h2>10. Conclusion</h2>
<!--CONCLUSION-->
<h2>References</h2>{c.bibliography()}
"""
    from docs.narrative import fill_final
    html = fill_final(html, d, f)
    render_pdf(html, REPORT_CSS, R("reports/Final_Report.pdf"), "Final Report - Diabetic Retinopathy Classification")


if __name__ == "__main__":
    build()
