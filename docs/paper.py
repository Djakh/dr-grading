"""Scientific paper (two-column academic format) based on the actual experimental results."""
import json

import pandas as pd

from docs.analysis import facts
from docs.common import AUTHOR, KEYS, NAMES, PAPER_CSS, SHORT, UNIVERSITY, Cite, R, load_all, render_pdf


def tbl(df, caption, num, wide=False, fmt=None):
    fmt = fmt or {}
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = ""
    for _, r in df.iterrows():
        body += "<tr>" + "".join(
            f"<td>{fmt[c](r[c]) if c in fmt else (f'{r[c]:.3f}' if isinstance(r[c], float) else r[c])}</td>" for c in df.columns) + "</tr>"
    return (f'<div class="tbl{" wide" if wide else ""}"><div class="tcap">Table {num}. {caption}</div>'
            f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def fg(path, caption, num, wide=False, width="100%"):
    return (f'<figure class="{"wide" if wide else ""}"><img src="file://{R(path)}" style="width:{width}">'
            f"<figcaption>Fig. {num}. {caption}</figcaption></figure>")


def build():
    d = load_all()
    f = facts(d)
    t = d["test"]
    e, s = d["eda"], d["split"]
    c = Cite()
    wts = json.load(open(R("results/metrics/class_weights.json")))["weights"]

    res = pd.DataFrame([{
        "Model": NAMES[k], "Params": f"{t[k]['params_total'] / 1e6:.1f}M", "Acc.": t[k]["accuracy"],
        "M-P": t[k]["macro_precision"], "M-R": t[k]["macro_recall"], "M-F1": t[k]["macro_f1"], "QWK": t[k]["qwk"],
        "ROC-AUC": t[k]["macro_roc_auc_ovr"], "PR-AUC": t[k]["macro_pr_auc"], "Ref. AUC": t[k]["referable_dr_auc"],
        "ms/img": f"{t[k]['inference_ms_batch1']:.0f}"} for k in KEYS])
    pcl = []
    for i, name in enumerate(["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]):
        row = {"Grade": SHORT[i], "n": t[KEYS[0]]["per_class"][name]["support"]}
        for k in KEYS:
            row[NAMES[k].split("-")[0] + " F1"] = t[k]["per_class"][name]["f1"]
        for k in KEYS:
            row[NAMES[k].split("-")[0] + " AP"] = t[k]["per_class"][name]["pr_auc"]
        pcl.append(row)
    pcl = pd.DataFrame(pcl)

    html = f"""
<div class="ptitle">Controlled Comparison of Residual, Efficient and Transformer Networks for Five-Grade Diabetic Retinopathy
Classification on a Leakage-Safe APTOS 2019 Split</div>
<div class="authors">{AUTHOR}</div>
<div class="affil">{UNIVERSITY}</div>
<div class="abstract"><b>Abstract</b> - <!--ABSTRACT--></div>
<div class="kw"><b><i>Index Terms</i></b> - diabetic retinopathy, fundus photography, deep learning, vision transformer, EfficientNet,
ResNet, Grad-CAM, data leakage, class imbalance.</div>
<div class="cols">
<h2>I. Introduction</h2>
<p>Diabetic retinopathy (DR) is a leading cause of preventable blindness; about one in five people with diabetes is affected and the
number is projected to reach ~160 million by 2045 {c('teo')}. Screening relies on grading colour fundus photographs on the International
Clinical DR (ICDR) scale {c('wilkinson')}, from 0 (no DR) to 4 (proliferative DR). Deep networks reach specialist-level performance for
the binary <i>referable</i> decision {c('gulshan', 'ting', 'gargeya')} and autonomous systems have passed prospective trials
{c('abramoff')}. The full five-grade problem is harder: neighbouring grades differ only in the number and extent of lesions a few pixels
wide, minority grades are rare, and public datasets are small and noisy {c('pratt', 'li')}.</p>
<p>Recent work moved from CNNs to transformers {c('wu', 'sun')} and retinal foundation models {c('zhou', 'qiu')}. However, published
APTOS 2019 {c('aptos')} results are hard to compare because architectures are seldom evaluated under a common protocol, image-level random
splits ignore duplicated photographs, and accuracy or kappa hide minority-grade failures. We address these issues with a controlled
study. Our contributions are: (1) a leakage-safe split of APTOS 2019 based on duplicate detection with perceptual hashing confirmed by
vessel-pattern correlation, revealing {s['n_duplicate_pairs']} duplicate pairs of which {s['n_groups_with_conflicting_labels']} groups carry
conflicting grades; (2) an analysis showing that camera resolution is strongly associated with grade, a potential shortcut
{c('geirhos')}; (3) a like-for-like comparison of ResNet50, EfficientNet-B0 and ViT-B/16 with imbalance-aware metrics, parameter counts and
CPU latency under a compute budget typical of screening sites; and (4) a Grad-CAM analysis, including a quantitative test of whether
evidence lies on the retina, integrated in an open-source application.</p>

<h2>II. Related Work</h2>
<p>Gulshan et al. {c('gulshan')} trained an Inception-v3 ensemble on ~128k images, and Ting et al. {c('ting')} validated a VGG-based system on
multi-ethnic cohorts. DeepDR {c('dai')} combined grading with quality assessment and lesion detection across the disease spectrum. For
five-grade classification, Pratt et al. {c('pratt')} reported that Mild DR was rarely detected, and the DDR benchmark {c('li')} showed that
Mild and Severe grades are the weakest for all standard CNNs. Graham's Kaggle 2015 solution {c('graham')} popularised local colour
normalisation. Transformers were introduced by Wu et al. {c('wu')} with a pure ViT and by Sun et al. {c('sun')} with lesion-aware queries.
RETFound {c('zhou')} and VisionFM {c('qiu')} pre-train ViTs on millions of ophthalmic images and fine-tune on APTOS, IDRiD {c('idrid')} and
Messidor-2 {c('messidor')}. Grad-CAM {c('gradcam')} is the most used explanation method in this domain.</p>

<h2>III. Materials and Methods</h2>
<h3>A. Dataset</h3>
<p>APTOS 2019 provides {e['n_images']:,} graded fundus photographs (Aravind Eye Hospital, India), {e['n_distinct_resolutions']} distinct
resolutions from {e['width_range'][0]} to {e['width_range'][1]} px wide. The grade distribution is {', '.join(f"{k} {v}%" for k, v in e['class_pct'].items())}
(imbalance {e['imbalance_ratio_max_min']}:1). Grade composition depends strongly on resolution: all 351 images at 2048x1536 are graded No DR,
versus 0.5% of the 410 images at 3216x2136.</p>
<h3>B. Leakage-safe split</h3>
<p>No patient identifiers are available. Candidate duplicates are pairs whose 64-bit perceptual hashes differ by at most 8 bits; because
fundus images share a global layout, candidates are confirmed only if the Pearson correlation of the high-pass filtered green channel inside
the eroded fundus mask is at least 0.5 (true copies score about 1.0, distinct eyes below 0.45). This yields {s['n_duplicate_pairs']} pairs in
{s['n_duplicate_groups']} groups ({s['n_images_in_duplicate_groups']} images). A stratified group split (seed 42) assigns whole groups to
training (2,614), validation (524) or test (524) sets with preserved grade proportions.</p>
<h3>C. Preprocessing and augmentation</h3>
<p>The fundus is segmented by thresholding (grey &gt; 10), cropped to its bounding box, zero-padded to a square and resized to 224x224,
removing aspect-ratio and border cues. Training augmentation uses rotations in [0, 360), horizontal/vertical flips, random resized crops
(scale 0.85-1.0) and mild colour jitter; blur and cut-out are avoided because they can erase microaneurysms.</p>
<h3>D. Models and fine-tuning</h3>
<p>We compare ResNet50 {c('resnet')} (ImageNet-1k), EfficientNet-B0 {c('effnet')} (ImageNet-1k) and ViT-B/16 {c('vit')} (AugReg
ImageNet-21k&rarr;1k {c('augreg')}) from timm {c('timm')}, each with a new 5-way head and dropout 0.2. Experiments ran on a 2-core CPU, so we
use partial fine-tuning {c('yosinski')}: a frozen trunk (ResNet50 up to <i>layer3</i>; EfficientNet-B0 up to stage 5; ViT up to block 11)
and a trainable tail (ResNet50 <i>layer4</i>, 14.97M parameters; EfficientNet-B0 stages 6-7 and head, 3.16M; ViT block 12 and head,
7.09M). Trunk activations of three seeded views per training image (one clean, two augmented) are cached; we verified that
tail(trunk(<i>x</i>)) reproduces the full forward pass exactly. Test evaluation uses the full networks on images.</p>
<h3>E. Loss</h3>
<p>We minimise a class-weighted cross-entropy with label smoothing &epsilon; = 0.05, &#8467; = &minus;<i>w</i><sub>y</sub>&Sigma;<sub>k</sub><i>q</i><sub>k</sub>log<i>p</i><sub>k</sub>,
with <i>w</i><sub>c</sub> &prop; <i>n</i><sub>c</sub><sup>&minus;1/2</sup> normalised to unit expected weight (w = {', '.join(f'{w:.2f}' for w in wts)} for grades 0-4).
Weighting changes the effective class prior from <i>n</i><sub>c</sub> to <i>n</i><sub>c</sub><sup>1/2</sup>, reducing the 9.4:1 imbalance to about
3.1:1 without the gradient variance of full inverse-frequency weights {c('cui')}; smoothing {c('smoothing')} bounds the optimal logit gap
(log 96 &asymp; 4.6) and limits over-fitting to the conflicting labels.</p>
<h3>F. Training</h3>
<p>AdamW {c('adamw')} (weight decay 0.01), batch 32, one warm-up epoch and cosine decay; peak learning rates 3&times;10<sup>&minus;4</sup>
(ResNet50, 12 epochs), 10<sup>&minus;3</sup> (EfficientNet-B0, 15 epochs) and 10<sup>&minus;4</sup> (ViT-B/16, 10 epochs). The checkpoint with
the best validation macro-F1 is evaluated once on the test set.</p>
<h3>G. Evaluation and explainability</h3>
<p>We report accuracy, macro precision, recall and F1, quadratic weighted kappa (QWK) {c('cohen')}, macro one-vs-rest ROC-AUC and PR-AUC,
referable-DR AUC (P(grade &ge; 2)), parameter count and CPU latency (2 threads). Grad-CAM uses the last 7x7 feature map for the CNNs; for ViT,
whose classifier reads only the [CLS] token, the input of the last block's attention is used and the 196 patch tokens are reshaped to 14x14.
To test for border shortcuts we measure the fraction of Grad-CAM mass inside the eroded fundus mask on {d['xai_quant']['n_images']} test images.</p>

<h2>IV. Results</h2>
{tbl(res, "Test-set results (n = 524). M = macro average; Ref. AUC = referable DR (grade &ge; 2); latency on CPU, batch 1.", "I", wide=True, fmt={"M-P": lambda v: f"{v:.3f}"})}
<!--RESULTS_A-->
{fg("results/figures/learning_curves_partial.png", "Training (dashed) and validation (solid) loss and macro-F1, and validation QWK.", 1, wide=True, width="92%")}
{tbl(pcl, "Per-grade test F1 and average precision (AP).", "II", wide=True)}
<!--RESULTS_B-->
{fg("results/figures/cm_" + f["best_f1"] + "_partial.png", f"Test confusion matrix of {NAMES[f['best_f1']]} (counts and recall per true grade).", 2, width="88%")}
{fg("results/figures/roc_curves_partial.png", "One-vs-rest ROC curves per grade for the three models.", 3, wide=True, width="96%")}
<!--RESULTS_C-->
{fg("results/xai/gradcam_cases_wide.png", "Grad-CAM on the same eight test images for all models. Cases 1-4: the most confident correct prediction of the best model (EfficientNet-B0) for four grades; cases 5-8: its most confident errors. Green/red labels: correct/incorrect prediction of that model.", 4, wide=True)}
<!--RESULTS_D-->

<h2>V. Discussion</h2>
<!--DISCUSSION-->

<h2>VI. Conclusion</h2>
<!--CONCLUSION-->
<p class="ni"><b>Code and data availability.</b> Code, split file, configurations, results and the application are available in the
project repository; APTOS 2019 is available from Kaggle under the competition rules.</p>
<h2>References</h2>
{c.bibliography()}
</div>
"""
    from docs.narrative import fill_paper
    html = fill_paper(html, d, f)
    render_pdf(html, PAPER_CSS, R("paper/Scientific_Paper.pdf"), "", page_numbers=True)


if __name__ == "__main__":
    build()
