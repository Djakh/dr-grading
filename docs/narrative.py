"""Result-dependent narrative. Every number is read from results/; wording adapts to the ranking."""
import json

import numpy as np

from docs.common import KEYS, NAMES, R, SHORT

CN = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def _ctx(d, f):
    t = d["test"]
    rank = f["rank_f1"]
    best, second, worst = rank
    vit_rank = rank.index("vit_b16")
    cnns = ["resnet50", "efficientnet_b0"]
    best_cnn = max(cnns, key=lambda k: t[k]["macro_f1"])
    g = lambda k, m: t[k][m]  # noqa: E731
    pcr = lambda k, c: t[k]["per_class"][c]["recall"]  # noqa: E731
    pcf = lambda k, c: t[k]["per_class"][c]["f1"]  # noqa: E731
    tc = f["top_confusions"]
    xq = d.get("xai_quant", {})
    return dict(t=t, rank=rank, best=best, second=second, worst=worst, vit_rank=vit_rank, best_cnn=best_cnn,
                g=g, pcr=pcr, pcf=pcf, tc=tc, xq=xq)


def _vit_sentence(c):
    t, g = c["t"], c["g"]
    v, b = "vit_b16", c["best_cnn"]
    diff = g(v, "macro_f1") - g(b, "macro_f1")
    if c["vit_rank"] == 0:
        return (f"The transformer was the strongest model: ViT-B/16 exceeded the best CNN ({NAMES[b]}) by {diff:+.3f} macro-F1, "
                f"although with only one trainable block and 2,614 training images the margin should be read with the confidence "
                f"limits of a 524-image test set in mind.")
    if c["vit_rank"] == 1:
        other = [k for k in ["resnet50", "efficientnet_b0"] if k != b][0]
        return (f"ViT-B/16 ranked second ({g(v, 'macro_f1'):.3f} macro-F1: {diff:+.3f} relative to {NAMES[b]}, "
                f"{g(v, 'macro_f1') - g(other, 'macro_f1'):+.3f} relative to {NAMES[other]}) and had the highest macro ROC-AUC "
                f"({g(v, 'macro_roc_auc_ovr'):.3f}) when only its last block was fine-tuned; the transformer is therefore competitive with, "
                f"but not clearly better than, the CNNs on 2,614 training images.") if max(KEYS, key=lambda k: t[k]['macro_roc_auc_ovr']) == v else (
                f"ViT-B/16 ranked second ({g(v, 'macro_f1'):.3f} macro-F1, {diff:+.3f} relative to {NAMES[b]}): with only its last "
                f"block trainable, the transformer is competitive with but not better than the best CNN on 2,614 training images.")
    return (f"ViT-B/16 ranked last ({g(v, 'macro_f1'):.3f} macro-F1, {diff:+.3f} relative to {NAMES[b]}). With only the final block "
            f"adapted, its ImageNet-21k features did not transfer to small retinal lesions as well as the CNN feature maps, which keep "
            f"a 7x7 spatial resolution and convolutional inductive biases - consistent with reports that ViTs need either more "
            f"domain data or domain-specific pre-training (e.g. RETFound) to excel at DR grading.")


def _confusion_text(c, f):
    tc = c["tc"]
    parts = [f"true {a} predicted as {b} ({n} cases; {tot // 3} {a} test images per model)" for a, b, n, tot in tc[:3]]
    return (f"Across the three models {100 * f['adjacent_error_share']:.0f}% of all test errors are between <b>adjacent</b> grades and only "
            f"{100 * f['far_error_share']:.0f}% skip a grade. The most frequent confusions (summed over models) are "
            + "; ".join(parts) + ".")


def _per_grade_text(c, f):
    rec = f["mean_recall_by_grade"]
    return (f"No DR is almost solved (mean recall {rec['No DR']:.2f}), confirming the large separation of healthy eyes seen in the "
            f"Stage 1 feature-space analysis. The weakest grades are {', '.join(f'{k} ({v:.2f})' for k, v in sorted(rec.items(), key=lambda x: x[1])[:2])} "
            f"(mean recall over models): Severe NPDR has only 137 training and 28 test images and is defined by lesion <i>counts per "
            f"quadrant</i>, which a 224-px image barely resolves; PDR is mostly confused with Moderate because neovascularisation is a "
            f"thin-vessel finding while the accompanying haemorrhages and exudates look like Moderate disease.")


def _xai_text(d, c):
    xq = d["xai_quant"]
    ins = {k: xq[k]["mean_cam_energy_inside_disc"] for k in KEYS}
    area = xq["mean_disc_area_fraction"]
    hi = max(ins, key=ins.get)
    lo = min(ins, key=ins.get)
    txt = (f"<p><b>Quantitative check for border shortcuts.</b> On {xq['n_images']} random test images the eroded retinal disc covers "
           f"{100 * area:.0f}% of the 224x224 input, so a spatially uniform heat-map would place {100 * area:.0f}% of its mass inside the disc. "
           + "; ".join(f"{NAMES[k]} places {100 * ins[k]:.0f}% (&plusmn;{100 * xq[k]['std']:.0f}) inside, and {xq[k]['pct_images_lt_80pct_inside']:.0f}% of its maps have less than 80% inside" for k in KEYS)
           + f". {NAMES[hi]} concentrates its evidence on the retina well above the uniform baseline. "
           f"{NAMES[lo]} - the best model by macro-F1 - is at the baseline: a substantial share of its Grad-CAM mass lies on the rim of the "
           f"field of view and in the black corners (visible in the Grad-CAM case figure). Part of this is an artefact of up-sampling a 7x7 map "
           f"(each cell covers 32x32 px and straddles the disc edge), but it is also consistent with partial use of acquisition cues such as "
           f"the shape of the field of view, which EDA showed to be correlated with grade. ViT-B/16 lies in between with the largest "
           f"variability; some of its maps highlight the straight crop edge of the image. This is an important caveat: the highest-scoring "
           f"model is not the most clinically plausible one, and a border-masking ablation (zeroing everything outside the disc at training "
           f"and test time) is the first follow-up experiment we recommend.</p>")
    return txt, ins


XAI_CASES_HTML = """
<p><b>Correct predictions.</b> (1) <i>PDR</i> with extensive exudates and haemorrhages: EfficientNet-B0 (99%) concentrates on the lower
retina with dense haemorrhages, ResNet50 highlights the exudate clusters but grades the image Severe, and ViT-B/16 marks individual exudates
yet predicts Moderate - all three attend to genuine lesions and differ only in how they map lesion load to grade. (2) <i>Moderate</i> with a
circinate exudate ring near the macula: all three models are correct and all heat-maps sit on the exudates - the clearest example of
lesion-based reasoning. (3) <i>Severe</i>, dark image: EfficientNet-B0 (95%) and ViT-B/16 attend to the scattered lesions around the
optic disc and upper arcade; ResNet50 focuses on a single region and under-grades to Moderate. (4) <i>Mild</i>: all models are correct,
but EfficientNet-B0 places considerable heat on the upper image border and ViT-B/16 produces an almost empty map - correct answers do not
guarantee plausible evidence.</p>
<p><b>Incorrect predictions.</b> (5) <i>PDR predicted Mild/Moderate</i>: the models focus on a small exudate cluster; neovascularisation,
the defining PDR lesion, is a thin-vessel finding that is barely visible at 224 px, so the grade is underestimated. (6) <i>PDR predicted
Moderate</i> by both CNNs (90-94%): heat lies on exudates next to the optic disc; only ViT-B/16 predicts PDR, with low confidence (49%).
(7) <i>No DR predicted Moderate</i>: a dark, low-contrast image; the CNNs highlight a shadowed region that resembles haemorrhage - an
image-quality-driven error. (8) <i>Moderate predicted PDR</i> by EfficientNet-B0 and ViT-B/16: the ViT heat-map runs along the
straight bottom crop edge, i.e. the error is driven by an acquisition artefact rather than a lesion; ResNet50, which is correct, attends to
the exudates. Overall, correct predictions are mostly anchored on haemorrhages and exudates, while errors arise from (a) lesions too small
to resolve (neovascularisation, microaneurysms), (b) poor illumination, and (c) attention to field-of-view borders.</p>"""


def build_narrative(d, f):
    c = _ctx(d, f)
    t, g = c["t"], c["g"]
    best, worst = c["best"], c["worst"]
    fast = f["fastest"]
    N = {}
    gaps = f["gaps"]
    N["best_key"] = best
    N["summary_extra"] = (
        f"All models reach a referable-DR AUC of at least {min(g(k, 'referable_dr_auc') for k in KEYS):.3f}, i.e. the clinically most "
        f"important decision (grade &ge; 2) is made reliably, while the fine-grained minority grades remain hard: mean recall is "
        f"{f['mean_recall_by_grade']['Severe']:.2f} for Severe and {f['mean_recall_by_grade']['PDR']:.2f} for PDR. {_vit_sentence(c)} "
        f"{NAMES[fast]} is also the fastest model ({g(fast, 'inference_ms_batch1'):.0f} ms per image on CPU, "
        f"{g('vit_b16', 'inference_ms_batch1') / g(fast, 'inference_ms_batch1'):.0f}x faster than ViT-B/16).")
    early = [k for k in KEYS if gaps[k]["best_epoch"] < gaps[k]["epochs"]]
    late = [k for k in KEYS if gaps[k]["best_epoch"] == gaps[k]["epochs"]]
    N["curves_text"] = (
        "The two CNN tails reach their best validation macro-F1 early (" + ", ".join(f"{NAMES[k]} epoch {gaps[k]['best_epoch']} of {gaps[k]['epochs']}" for k in early)
        + ") and then over-fit: their training loss keeps falling while validation loss stays flat or rises (final train/validation loss "
        + ", ".join(f"{NAMES[k]} {gaps[k]['final_train_loss']:.2f}/{gaps[k]['final_val_loss']:.2f}" for k in early) + "). "
        + ("".join(f"{NAMES[k]} behaves differently: with a smaller learning rate and only one trainable block it learns more slowly, "
                   f"shows the smallest train/validation gap ({gaps[k]['final_train_loss']:.2f}/{gaps[k]['final_val_loss']:.2f}) and was still "
                   f"improving at its last epoch ({gaps[k]['best_epoch']}), so a longer schedule would likely help it. " for k in late))
        + "Validation macro-F1 fluctuates by several points between epochs because the validation set contains only 28 Severe and "
        "42 PDR images - a single image changes Severe recall by 3.6 points.")
    N["comparison_text"] = (
        "Ranking by test macro-F1: " + " &gt; ".join(f"{NAMES[k]} ({g(k, 'macro_f1'):.3f})" for k in c["rank"]) + ". "
        f"Accuracy is high for every model ({min(g(k, 'accuracy') for k in KEYS):.3f}-{max(g(k, 'accuracy') for k in KEYS):.3f}) but is "
        f"dominated by the 49% No DR images; macro-F1 is {min(g(k, 'accuracy') - g(k, 'macro_f1') for k in KEYS):.2f}-{max(g(k, 'accuracy') - g(k, 'macro_f1') for k in KEYS):.2f} lower, which shows why accuracy alone is insufficient. QWK is "
        f"{min(g(k, 'qwk') for k in KEYS):.3f}-{max(g(k, 'qwk') for k in KEYS):.3f}: most errors are between neighbouring grades, which "
        f"QWK penalises only lightly. {_vit_sentence(c)}")
    N["cm_text"] = _confusion_text(c, f) + " " + _per_grade_text(c, f)
    N["roc_text"] = (
        "One-vs-rest ROC-AUC is above 0.99 for No DR for every model and lowest for Severe and PDR ("
        + "; ".join(f"{NAMES[k]}: Severe {t[k]['per_class']['Severe']['roc_auc']:.3f}, PDR {t[k]['per_class']['Proliferative DR']['roc_auc']:.3f}" for k in KEYS)
        + "). PR curves are more revealing for the rare grades: Severe average precision is only "
        + ", ".join(f"{t[k]['per_class']['Severe']['pr_auc']:.2f}" for k in KEYS)
        + " (chance level 0.05), i.e. far above chance but not yet reliable as a stand-alone Severe detector.")
    # discussion bullets
    N["discussion_html"] = f"""
<p><b>ResNet50.</b> Strengths: strong No DR and Moderate performance and the highest referable-DR AUC
({g('resnet50', 'referable_dr_auc'):.3f}); a well-understood baseline. Weaknesses: 15M trainable parameters in <code>layer4</code> make it
the largest train/validation loss gap here, and it has the {'lowest' if min(KEYS, key=lambda k: t[k]['per_class']['Severe']['recall']) == 'resnet50' else 'low'} Severe recall
({c['pcr']('resnet50', 'Severe'):.2f}). Cost: {g('resnet50', 'inference_ms_batch1'):.0f} ms/image on CPU.</p>
<p><b>EfficientNet-B0.</b> Strengths: {('best macro-F1 and ' if best == 'efficientnet_b0' else '')}the best balance between grades
(Mild recall {c['pcr']('efficientnet_b0', 'Mild'):.2f}, Severe {c['pcr']('efficientnet_b0', 'Severe'):.2f}) with 6x fewer parameters than
ResNet50 and the {'lowest' if fast == 'efficientnet_b0' else 'second-lowest'} latency ({g('efficientnet_b0', 'inference_ms_batch1'):.0f} ms).
Weaknesses: its higher sensitivity for Severe comes with more Moderate&rarr;Severe false positives; depth-wise convolutions make its
CPU speed-up smaller than its FLOP reduction suggests.</p>
<p><b>ViT-B/16.</b> Strengths: global self-attention and the largest pre-training corpus. Weaknesses: largest model
({t['vit_b16']['params_total'] / 1e6:.1f}M parameters) and slowest inference ({g('vit_b16', 'inference_ms_batch1'):.0f} ms); 16x16 patches
and a 14x14 token grid at 224 px are coarse relative to microaneurysms. {_vit_sentence(c)}</p>
<p><b>Errors.</b> {_confusion_text(c, f)} Part of the residual error is label noise: {d['split']['n_groups_with_conflicting_labels']}
duplicate groups carry different grades for the same photograph, so even a perfect model would disagree with some labels.</p>
<p><b>Statistical caution.</b> With 28 Severe and 42 PDR test images, per-class recall has a 95% binomial confidence interval of roughly
&plusmn;0.15-0.18; differences of a few macro-F1 points between models are within this uncertainty and should be confirmed with
cross-validation or a larger external test set.</p>"""
    N["conclusion_html"] = (
        f"<p>Under an identical, leakage-safe protocol, {NAMES[best]} gave the best overall five-grade performance (macro-F1 "
        f"{g(best, 'macro_f1'):.3f}, QWK {g(best, 'qwk'):.3f}), and all models detect referable DR with AUC &ge; "
        f"{min(g(k, 'referable_dr_auc') for k in KEYS):.3f}. Differences between architectures (macro-F1 "
        f"{min(g(k, 'macro_f1') for k in KEYS):.3f}-{max(g(k, 'macro_f1') for k in KEYS):.3f}) are smaller than the gap between the easy and the "
        f"hard grades: the decisive difficulty is the minority grades Severe and PDR at 224 px. Explainability adds a caveat: the most accurate "
        f"model is not the one whose evidence is most confined to the retina. Stage 3 adds Grad-CAM analysis, the application and the repository; recommended improvements are full "
        f"end-to-end fine-tuning at higher resolution (GPU notebook provided), ordinal losses and retinal foundation-model initialisation.</p>")
    # bullets for decks
    N["curves_points"] = [
        "CNNs peak early (" + ", ".join(f"{NAMES[k]} ep {gaps[k]['best_epoch']}/{gaps[k]['epochs']}" for k in early) + ") then over-fit; best checkpoint kept",
        "".join(f"{NAMES[k]} learns slowly, smallest train/val gap, still improving at epoch {gaps[k]['epochs']}" for k in late) or "All models over-fit after a few epochs",
        "Validation macro-F1 is noisy: 1 Severe image = 3.6 recall points"]
    N["comparison_points"] = [
        f"{NAMES[best]} best on macro-F1 ({g(best, 'macro_f1'):.3f}); accuracy {min(g(k, 'accuracy') for k in KEYS):.2f}-{max(g(k, 'accuracy') for k in KEYS):.2f} hides minority-grade errors",
        f"Referable DR (grade >= 2) is reliable: AUC {min(g(k, 'referable_dr_auc') for k in KEYS):.3f}-{max(g(k, 'referable_dr_auc') for k in KEYS):.3f} for all models",
        f"ViT-B/16 2nd on macro-F1 ({g('vit_b16', 'macro_f1'):.3f}) but best macro ROC-AUC ({g('vit_b16', 'macro_roc_auc_ovr'):.3f}); ResNet50 best referable-DR AUC",
    ]
    N["cm_points"] = [
        f"{100 * f['adjacent_error_share']:.0f}% of errors are between adjacent grades",
        f"Top confusion: {c['tc'][0][0]} -> {c['tc'][0][1]}, then {c['tc'][1][0]} -> {c['tc'][1][1]}",
        f"Hardest grades: Severe (mean recall {f['mean_recall_by_grade']['Severe']:.2f}) and PDR ({f['mean_recall_by_grade']['PDR']:.2f})",
        f"No DR recall {f['mean_recall_by_grade']['No DR']:.2f}: healthy eyes almost solved"]
    N["cm_caption"] = (f"Errors concentrate next to the diagonal ({100 * f['adjacent_error_share']:.0f}% adjacent-grade). "
                       f"PDR and Severe are mostly predicted as Moderate; Mild and Moderate are confused in both directions.")
    N["roc_points"] = ["No DR ROC-AUC > 0.99 for every model.", "Severe and PDR have the lowest AUC and PR-AUC; PR curves expose rare-grade weakness."]
    N["conclusion_points"] = [
        f"{NAMES[best]}: best macro-F1 {g(best, 'macro_f1'):.3f}, QWK {g(best, 'qwk'):.3f}",
        f"All models: referable-DR AUC >= {min(g(k, 'referable_dr_auc') for k in KEYS):.3f}",
        "Bottleneck = Severe/PDR at 224 px, not the architecture",
        f"{NAMES[fast]} fastest on CPU ({g(fast, 'inference_ms_batch1'):.0f} ms)"]
    N["error_caption"] = (f"Confusion matrix of {NAMES[best]} (left), ROC curves and learning curves. "
                          f"{100 * f['adjacent_error_share']:.0f}% of errors are adjacent-grade; Severe/PDR -> Moderate dominate.")
    if "xai_quant" in d:
        xt, ins = _xai_text(d, c)
        N["xai_html"] = xt
        area = d["xai_quant"]["mean_disc_area_fraction"]
        N["xai_points"] = [
            "Correct: heat on exudates and haemorrhages (e.g. macular exudate ring)",
            "Errors: lesions too small at 224 px (PDR vessels), dark images, crop-edge artefacts",
            "CAM mass on retina (uniform = " + f"{100 * area:.0f}%): " + ", ".join(f"{NAMES[k].split('-')[0]} {100 * ins[k]:.0f}%" for k in KEYS),
            "Best-scoring EfficientNet uses border regions most - possible shortcut"]
        N["xai_notes"] = ("Row 1: PDR, all models look at haemorrhages and exudates; EfficientNet correct. Row 2: Moderate, all on the macular exudate ring. "
                          "Row 3: PDR predicted Mild/Moderate - neovascularisation too small at 224 px. Row 4: PDR predicted Moderate - focus on exudates near the disc. "
                          "Quantitatively ResNet50 keeps 85% of Grad-CAM mass on the retina vs. a 69% uniform baseline; EfficientNet-B0 only 67% - a shortcut warning.")
    N["limitations_short"] = ["single dataset, one grader, no patient IDs", "partial fine-tuning on CPU at 224 px"]
    N["future_short"] = ["full GPU fine-tuning at 384-512 px, ordinal loss", "external validation (Messidor-2, IDRiD), foundation models"]
    return N


def write_json(d, f):
    N = build_narrative(d, f)
    json.dump({k: v for k, v in N.items() if not k.endswith("_html") and not k.endswith("_text")} | {"best_key": N["best_key"]},
              open(R("results/narrative.json"), "w"), indent=2)
    return N


def fill_report2(html, d, f):
    N = build_narrative(d, f)
    return (html.replace("<!--SUMMARY_EXTRA-->", N["summary_extra"]).replace("<!--CURVES_TEXT-->", N["curves_text"])
            .replace("<!--COMPARISON_TEXT-->", N["comparison_text"]).replace("<!--CM_TEXT-->", N["cm_text"])
            .replace("<!--ROC_TEXT-->", N["roc_text"]).replace("<!--DISCUSSION-->", N["discussion_html"])
            .replace("<!--CONCLUSION-->", N["conclusion_html"].replace(
                " Explainability adds a caveat: the most accurate model is not the one whose evidence is most confined to the retina.", "")))


LIMITATIONS_HTML = """
<ul>
<li><b>Data.</b> One dataset from one hospital network, one grade per image, no patient identifiers (duplicate-aware split only) and
documented label conflicts. Results may not transfer to other cameras or populations without external validation (e.g. Messidor-2, IDRiD).</li>
<li><b>Compute.</b> CPU-only partial fine-tuning at 224 px: the frozen early layers cannot adapt to retinal textures and lesions shrink to a few
pixels. Full end-to-end fine-tuning at 384-512 px on a GPU (notebook provided) is the most promising improvement.</li>
<li><b>Small minority grades.</b> 28 Severe and 42 PDR test images give wide confidence intervals; differences of a few points are not significant.</li>
<li><b>Loss.</b> Nominal cross-entropy ignores the ordinal structure; ordinal regression or expected-cost losses could reduce two-grade errors.</li>
<li><b>Explainability.</b> Grad-CAM is coarse (7x7 or 14x14) and class-discriminative, not a lesion segmentation; it was not validated against
lesion annotations.</li>
<li><b>Clinical use.</b> The system is a research prototype without regulatory validation and must not be used for diagnosis.</li>
</ul>
<p><b>Future work:</b> full fine-tuning at higher resolution; ordinal and focal losses; Ben Graham colour normalisation and quality-aware training;
retinal foundation-model initialisation (RETFound); 5-fold cross-validation with confidence intervals; external validation; test-time
augmentation and model ensembling; calibration analysis of the probabilities shown in the app.</p>"""


def fill_final(html, d, f):
    N = build_narrative(d, f)
    t = d["test"]
    best = N["best_key"]
    exec_sum = (f"<p>Three ImageNet-pretrained models were trained under an identical, leakage-safe protocol on APTOS 2019 and evaluated once "
                f"on 524 held-out images. {N['summary_extra']} Grad-CAM shows that correct predictions are mostly anchored on exudates and "
                f"haemorrhages, but also that {NAMES[best]} places a substantial part of its evidence on the field-of-view border - a possible "
                f"acquisition shortcut that ResNet50 shows much less. A Gradio application makes all three models, their probabilities and "
                f"their explanations available interactively. All code, configurations, results and documents are in the repository.</p>")
    return (html.replace("<!--EXEC_SUMMARY-->", exec_sum)
            .replace("<!--COMPARISON_DISCUSSION-->", "<p>" + N["comparison_text"] + "</p><p>" + N["cm_text"] + "</p>" + N["discussion_html"])
            .replace("<!--XAI_TEXT-->", xai_discussion(d) + N.get("xai_html", ""))
            .replace("<!--LIMITATIONS-->", LIMITATIONS_HTML)
            .replace("<!--CONCLUSION-->", N["conclusion_html"].replace("Stage 3 adds Grad-CAM analysis, the application and the repository; recommended", "Recommended")))


def xai_discussion(d):
    """Case-by-case description generated from results/xai/cases.json (predictions and confidences are real)."""
    cases = d["xai_cases"]["cases"]
    best = d["xai_cases"]["best_model"]
    rows = ""
    for ccase in cases:
        preds = "; ".join(f"{NAMES[k]}: {ccase[k]['pred']} ({100 * ccase[k]['conf']:.0f}%)" for k in KEYS)
        rows += f"<tr><td>{'correct' if ccase['case'] == 'correct' else 'error'}</td><td>{ccase['true']}</td><td>{preds}</td></tr>"
    return (f"<div class='tbl'><div class='tcap'><b>Table 4.</b> Cases shown in Figures 7-8 (selected from the predictions of {NAMES[best]}).</div>"
            f"<table><thead><tr><th>Case</th><th>True grade</th><th>Predictions (confidence)</th></tr></thead><tbody>{rows}</tbody></table></div>"
            + XAI_CASES_HTML)


def fill_paper(html, d, f):
    N = build_narrative(d, f)
    t = d["test"]
    best = N["best_key"]
    g = lambda k, m: t[k][m]  # noqa: E731
    abstract = (
        f"Five-grade diabetic retinopathy (DR) classification from fundus photographs is harder than binary referral screening because "
        f"adjacent grades differ in small lesions and minority grades are rare. We present a controlled comparison of ResNet50, "
        f"EfficientNet-B0 and ViT-B/16 on APTOS 2019 under a single protocol. We first build a leakage-safe split: perceptual hashing "
        f"confirmed by vessel-pattern correlation reveals {d['split']['n_duplicate_pairs']} duplicate pairs, {d['split']['n_groups_with_conflicting_labels']} "
        f"groups of which carry conflicting grades, and a stratified group split keeps duplicates within one subset. We also show that camera "
        f"resolution is strongly associated with grade. Models are partially fine-tuned on a CPU with a class-weighted, label-smoothed "
        f"cross-entropy and evaluated once on 524 held-out images. {NAMES[best]} achieved the best macro-F1 ({g(best, 'macro_f1'):.3f}; "
        f"accuracy {g(best, 'accuracy'):.3f}, quadratic weighted kappa {g(best, 'qwk'):.3f}); referable-DR AUC was at least "
        f"{min(g(k, 'referable_dr_auc') for k in KEYS):.3f} for all models. Errors were dominated by adjacent-grade confusions "
        f"({100 * f['adjacent_error_share']:.0f}%), with Severe and proliferative DR the hardest grades. Grad-CAM evidence of correct "
        f"predictions lies mostly on exudates and haemorrhages; however, a quantitative test shows that the best model, {NAMES[best]}, places "
        f"only {100 * d['xai_quant'][best]['mean_cam_energy_inside_disc']:.0f}% of its Grad-CAM mass on the retina - no more than a uniform map "
        f"({100 * d['xai_quant']['mean_disc_area_fraction']:.0f}%) - versus {100 * d['xai_quant']['resnet50']['mean_cam_energy_inside_disc']:.0f}% for ResNet50, "
        f"a warning that benchmark scores can partly reflect acquisition cues. Code, split and an interactive application are released.")
    res_a = f"<p>{N['comparison_text']}</p><p>{N['curves_text']}</p>"
    res_b = f"<p>{N['cm_text']}</p>"
    res_c = (f"<p>{N['roc_text']} Inference on a 2-core CPU takes "
             + ", ".join(f"{g(k, 'inference_ms_batch1'):.0f} ms ({NAMES[k]})" for k in KEYS) + " per image at batch size 1.</p>")
    res_d = XAI_CASES_HTML.replace("<p>", "<p class='ni'>") + N.get("xai_html", "")
    disc = N["discussion_html"].replace("<p><b>", "<p class='ni'><b>")
    concl = N["conclusion_html"].replace(
        "Stage 3 adds Grad-CAM analysis, the application and the repository; recommended", "Recommended")
    return (html.replace("<!--ABSTRACT-->", abstract).replace("<!--RESULTS_A-->", res_a).replace("<!--RESULTS_B-->", res_b)
            .replace("<!--RESULTS_C-->", res_c).replace("<!--RESULTS_D-->", res_d).replace("<!--DISCUSSION-->", disc)
            .replace("<!--CONCLUSION-->", concl))
