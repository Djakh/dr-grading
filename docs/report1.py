"""Stage 1 report: research background, literature review, dataset, EDA, preprocessing plan, methodology."""
import pandas as pd

from docs.common import (REPORT_CSS, SHORT, Cite, R, cover, fig, load_all, render_pdf, table)


def build():
    d = load_all()
    e, s = d["eda"], d["split"]
    c = Cite()
    n = e["n_images"]
    cc = e["class_counts"]
    pct = e["class_pct"]
    q = e["quality"]
    cd = e["centroid_cosine_distance"]
    rg = d["res_grade"]
    st = d["split_table"].copy()
    st.insert(0, "Subset", st.index)
    st["Total"] = st[SHORT].sum(axis=1)
    for col in SHORT:
        st[col] = st[col].astype(int)

    for k in ["teo", "aptos", "wilkinson", "gulshan", "ting", "gargeya", "abramoff", "pratt", "li", "graham", "dai", "wu", "sun",
              "zhou", "qiu", "idrid", "messidor", "resnet", "effnet", "vit", "gradcam"]:
        c(k)  # register citations in order of appearance in the text
    lit = pd.DataFrame([
        ["Gulshan et al., 2016 " + c("gulshan"), "EyePACS + Messidor-2, ~128k images", "Inception-v3 ensemble, 299 px", "Referable DR AUC 0.991 / 0.990", "Expert-level referable DR detection; binary, not 5-grade"],
        ["Gargeya & Leng, 2017 " + c("gargeya"), "EyePACS 75k; Messidor-2, E-Ophtha", "Custom residual CNN + boosted trees", "AUC 0.97 (any DR)", "Heat-map visualisation of lesions"],
        ["Ting et al., 2017 " + c("ting"), "~494k images, multi-ethnic (SG)", "VGG-19 based DLS", "Referable DR AUC 0.936", "External validation across 10 cohorts"],
        ["Abr&agrave;moff et al., 2018 " + c("abramoff"), "Prospective trial, 900 patients", "IDx-DR (lesion detectors)", "Sens. 87.2%, spec. 90.7%", "First FDA-authorised autonomous AI"],
        ["Pratt et al., 2016 " + c("pratt"), "Kaggle EyePACS ~80k", "CNN from scratch, 512 px", "Acc. 75%, low Mild recall", "Early 5-class CNN; showed difficulty of Mild grade"],
        ["Li et al., 2019 (DDR) " + c("li"), "DDR, 13,673 images", "VGG-16, ResNet-18, GoogLeNet, DenseNet-121, SE-BN-Inception", "No backbone recognised Mild/Severe reliably", "Benchmark: Mild/Severe hardest for all CNNs"],
        ["Sun et al., 2021 " + c("sun"), "Messidor-1, EyePACS", "Lesion-aware transformer (LAT)", "State-of-the-art kappa on Messidor-1 and EyePACS at publication", "Lesion queries + weak localisation"],
        ["Wu et al., 2021 " + c("wu"), "Kaggle EyePACS", "ViT (patch-based)", "Competitive with CNNs on 5-grade task", "Early pure-ViT DR grading"],
        ["Dai et al., 2021 (DeepDR) " + c("dai"), "466k images, 121k patients", "ResNet + lesion and quality sub-nets", "High AUC for every severity level, external validation", "Image-quality + lesion-aware grading, all severity levels"],
        ["Zhou et al., 2023 (RETFound) " + c("zhou"), "1.6M unlabeled retinal images; APTOS, IDRiD, Messidor-2", "Self-supervised ViT-L (MAE)", "Strong label-efficient transfer on DR grading", "Foundation model for retina"],
        ["Qiu et al., 2024 (VisionFM) " + c("qiu"), "3.4M images, 8 ophthalmic modalities", "Multi-modal ViT foundation model", "Expert-comparable DR grading", "Generalist ophthalmic model"],
        ["Graham, 2015 " + c("graham"), "Kaggle EyePACS (35k train)", "SparseConvNet + Ben-Graham normalisation", "Kaggle QWK ~0.85 (1st place)", "Local-mean colour normalisation widely reused"],
    ], columns=["Study", "Data", "Model", "Reported result", "Contribution / relevance"])

    html = cover("Stage 1 Report - Dataset Preparation and Research Design",
                 "Multiclass Diabetic Retinopathy Classification from Retinal Fundus Photographs",
                 "Five-grade ICDR classification on APTOS 2019: literature review, dataset analysis and experimental design",
                 [("Dataset", "APTOS 2019 Blindness Detection (3,662 labelled images)"), ("Deliverable", "Report 1 (Stage 1)")])

    html += f"""
<h1>Contents</h1>
<ol class="toc"><li>Research background and problem statement</li><li>Literature review and research gap</li>
<li>Research objectives and questions</li><li>Dataset description (source, licence, structure)</li>
<li>Exploratory data analysis</li><li>Variant-specific analysis: severity levels, imbalance, quality, adjacent grades</li>
<li>Data leakage prevention and train/validation/test split</li><li>Preprocessing and augmentation pipeline</li>
<li>Proposed methodology and experimental design</li><li>Reproducibility, risks and plan for Stages 2-3</li><li>References</li></ol>

<h2>1. Research background and problem statement</h2>
<p>Diabetic retinopathy (DR) is a microvascular complication of diabetes and a leading cause of preventable vision loss in
working-age adults. A meta-analysis estimated that roughly one in five people with diabetes has some degree of DR and projected
the number of affected people to rise to about 160 million by 2045 {c('teo')}. Because early DR is asymptomatic, guidelines recommend
regular fundus photography screening; the bottleneck is the number of trained graders, particularly in low-resource settings such as
the rural Indian clinics in which the APTOS 2019 images were collected {c('aptos')}.</p>
<p>Severity is graded on the International Clinical Diabetic Retinopathy (ICDR) scale {c('wilkinson')}: <b>0 - No DR</b>;
<b>1 - Mild</b> non-proliferative DR (microaneurysms only); <b>2 - Moderate</b> NPDR (more than microaneurysms but less than severe);
<b>3 - Severe</b> NPDR (e.g. &gt;20 intraretinal haemorrhages in each quadrant, venous beading in two quadrants or IRMA, without
proliferation); <b>4 - Proliferative DR</b> (neovascularisation and/or vitreous/pre-retinal haemorrhage). Grades &ge;2 are "referable"
and require specialist review. The task in this project is the full <b>five-class</b> problem, which is harder than the
referable/non-referable decision studied in most clinical validation papers, because neighbouring grades differ only in the number,
type and spatial extent of small lesions.</p>
<div class="box"><b class="h">Problem statement.</b> Given a single colour fundus photograph, predict its ICDR grade (0-4). The
system must cope with (i) severe class imbalance, (ii) heterogeneous image quality and camera resolution, (iii) fine-grained
differences between adjacent grades, and (iv) label noise; it must also expose <i>why</i> it made a prediction.</div>

<h2>2. Literature review</h2>
<p>Deep learning for DR screening was established by Gulshan et al. {c('gulshan')}, who trained an Inception-v3 ensemble on ~128k
EyePACS images and reached specialist-level sensitivity and specificity for referable DR. Ting et al. {c('ting')} validated a
VGG-based system on multi-ethnic populations, and Gargeya &amp; Leng {c('gargeya')} added heat-map visualisation. Abr&agrave;moff et al.
{c('abramoff')} ran the pivotal prospective trial of IDx-DR, the first autonomous AI diagnostic system authorised by the FDA.
These studies demonstrate clinical feasibility but focus on <i>binary</i> referral decisions and rely on very large private datasets.</p>
<p>For <i>five-grade</i> classification, Pratt et al. {c('pratt')} reported 75% accuracy with a CNN trained from scratch and
noted that Mild DR was almost never detected. The DDR benchmark of Li et al. {c('li')} compared classic CNN backbones on 13,673
images and confirmed that Mild and Severe NPDR are the hardest grades for all architectures. Graham's winning Kaggle 2015 solution
{c('graham')} introduced a local-average colour normalisation that remains a common preprocessing step. Dai et al. {c('dai')}
(DeepDR) showed that coupling grading with image-quality assessment and lesion detection improves performance across the disease spectrum.</p>
<p>Transformers have recently been applied to DR. Wu et al. {c('wu')} used a pure ViT on EyePACS, while Sun et al. {c('sun')}
proposed lesion-aware transformers that learn lesion queries and achieve state-of-the-art kappa on Messidor and EyePACS. Retinal
foundation models pre-trained with self-supervision on millions of images - RETFound {c('zhou')} and VisionFM {c('qiu')} - report
strong label-efficient transfer to DR grading on APTOS, IDRiD and Messidor-2 {c('idrid', 'messidor')}. Underlying architectures are
ResNet {c('resnet')}, EfficientNet {c('effnet')} and the Vision Transformer {c('vit')}; Grad-CAM {c('gradcam')} is the dominant
explanation method.</p>
{table(lit, "Summary of reviewed studies (results as reported by the authors; not directly comparable across datasets).", 1, cls="tbl long")}

<h3>2.1 Research gap</h3>
<ul>
<li><b>Controlled comparisons are rare.</b> Most APTOS papers report one architecture with dataset-specific tricks; CNNs and ViTs are
seldom compared under an identical split, loss, augmentation and compute budget, with parameter count and latency reported.</li>
<li><b>Leakage is under-reported.</b> APTOS contains duplicated photographs, some with conflicting grades, and no patient identifiers.
Random image-level splits can place copies of the same image in training and test sets, inflating reported scores.</li>
<li><b>Accuracy and QWK dominate reporting</b>, hiding poor recall on Mild and Severe grades; macro-averaged metrics and per-class
ROC/PR analysis are often missing.</li>
<li><b>Acquisition shortcuts are rarely checked.</b> We show in Section 5 that camera resolution is strongly associated with grade in
APTOS, so models can partially "grade the camera" {c('geirhos')}; explainability is seldom used to test for this.</li>
<li><b>Low-compute settings</b> (CPU-only screening sites) are under-studied, although they are exactly where APTOS-style screening runs.</li>
</ul>

<h2>3. Objectives and research questions</h2>
<ol>
<li><b>O1</b> - Build a documented, leakage-aware data pipeline for APTOS 2019 (duplicate-aware split, preprocessing, augmentation).</li>
<li><b>O2</b> - Train and compare three architectures from different families - ResNet50 (residual CNN), EfficientNet-B0 (compound-scaled
efficient CNN) and ViT-B/16 (transformer) - under identical conditions.</li>
<li><b>O3</b> - Evaluate with imbalance-aware metrics (macro P/R/F1, per-class one-vs-rest ROC-AUC and PR-AUC, confusion matrices,
quadratic weighted kappa) plus parameter count and inference time.</li>
<li><b>O4</b> - Explain predictions with Grad-CAM, analyse correct and incorrect cases, and quantify whether attention stays on the retina.</li>
<li><b>O5</b> - Deliver a working demonstration application and a reproducible public repository.</li>
</ol>
<p><b>RQ1:</b> Under the same budget, does a transformer outperform CNNs on 5-grade DR classification with ~2.6k training images?
<b>RQ2:</b> Which adjacent-grade confusions dominate, and are they consistent across architectures?
<b>RQ3:</b> What is the accuracy/efficiency trade-off relevant for deployment on modest hardware?</p>

<h2>4. Dataset description</h2>
<div class="kpis"><div class="kpi"><div class="v">{n:,}</div><div class="l">labelled images</div></div>
<div class="kpi"><div class="v">5</div><div class="l">ICDR grades</div></div>
<div class="kpi"><div class="v">{e['n_distinct_resolutions']}</div><div class="l">distinct resolutions</div></div>
<div class="kpi"><div class="v">{e['imbalance_ratio_max_min']}:1</div><div class="l">max/min class ratio</div></div>
<div class="kpi"><div class="v">{e['file_mb_mean']} MB</div><div class="l">mean PNG size</div></div></div>
<table><tbody>
<tr><td><b>Name</b></td><td>APTOS 2019 Blindness Detection {c('aptos')} (Asia Pacific Tele-Ophthalmology Society; images from Aravind Eye Hospital, India)</td></tr>
<tr><td><b>Source</b></td><td>Kaggle competition <code>aptos2019-blindness-detection</code>; identical copy with original file names on Hugging Face (<code>Tejaswini628/aptos-fundus-images</code>), used here for scripted download</td></tr>
<tr><td><b>Licence / terms</b></td><td>Kaggle competition rules: data may be used for the competition and non-commercial research/education; redistribution is not permitted. Therefore no images are committed to the GitHub repository - the repository provides a download script instead.</td></tr>
<tr><td><b>Structure</b></td><td><code>train.csv</code> (columns <code>id_code</code>, <code>diagnosis</code> 0-4) and <code>train_images/&lt;id_code&gt;.png</code>. The 1,928-image Kaggle test set has no public labels and is not used.</td></tr>
<tr><td><b>Labels</b></td><td>Single grade per image assigned by clinicians; no patient ID, eye laterality or second reading is provided.</td></tr>
<tr><td><b>Images</b></td><td>Colour PNG, {e['width_range'][0]}-{e['width_range'][1]} px wide, {e['height_range'][0]}-{e['height_range'][1]} px high (median {e['median_size'][0]}x{e['median_size'][1]}); total ~8.1 GB</td></tr>
</tbody></table>

<h2>5. Exploratory data analysis</h2>
<h3>5.1 Class distribution</h3>
<p>The distribution is strongly skewed (Figure 1): No DR accounts for {pct['No DR']}% of images, Moderate for {pct['Moderate']}%,
whereas Mild ({pct['Mild']}%), Proliferative ({pct['Proliferative DR']}%) and Severe ({pct['Severe']}%) are minority classes. The largest
class is {e['imbalance_ratio_max_min']} times the smallest. Note also the <i>non-monotonic</i> shape: Moderate is 2.7x more frequent
than Mild, so a classifier is pulled toward predicting Moderate for any visible pathology.</p>
{fig("results/eda/class_distribution.png", "Class distribution of the 3,662 labelled APTOS 2019 images.", 1, "78%")}
<h3>5.2 Image dimensions and acquisition</h3>
<p>The images come from {e['n_distinct_resolutions']} different resolutions, i.e. several camera models and settings (Figure 2).
The five most common are {', '.join(f"{k} ({v})" for k, v in list(e['top_resolutions'].items())[:5])}. Some cameras produce a full circular
field of view on a black background, others crop the top and bottom of the disc (visible in Figure 4).</p>
{fig("results/eda/image_dimensions.png", "Original width and height of every image, coloured by grade (small jitter added).", 2, "72%")}
<p><b>Finding - acquisition shortcut.</b> Resolution is strongly associated with grade (Figure 3). All {int(rg.loc['2048x1536','n'])}
images at 2048x1536 are graded No DR, as are {rg.loc['819x614','No DR']:.0f}% of 819x614 and {rg.loc['1050x1050','No DR']:.0f}% of
1050x1050 images, whereas only {rg.loc['3216x2136','No DR']:.1f}% of 3216x2136 images are healthy. A network could therefore learn
camera-specific cues (field-of-view shape, border, colour response, compression) instead of lesions {c('geirhos')}. We mitigate this by
cropping borders and resizing everything to a common square input, by using colour augmentation, and we will test for it with Grad-CAM
(how much evidence lies on the retina vs. the border) in Stages 2-3.</p>
{fig("results/eda/resolution_vs_grade.png", "Grade composition per original resolution: some cameras captured almost only healthy eyes.", 3, "80%")}
<h3>5.3 Representative samples</h3>
{fig("results/eda/samples_per_grade.png", "Five random images per grade after border cropping (256x256). Large variation in illumination, colour cast and field of view is visible within every grade.", 4, "82%")}

<h2>6. Variant-specific analysis</h2>
<h3>6.1 The five severity levels and fine-grained differences between adjacent grades</h3>
<p>Adjacent grades are separated by small structures: microaneurysms (Mild) are typically 10-100 um, i.e. only a few pixels after
downsampling a 3000-px image to 224 px; Moderate adds haemorrhages and hard exudates; Severe requires their extent in all four quadrants
or venous beading; PDR requires new vessels that are thin and often near the optic disc. Figure 5 shows full-resolution central crops
in which these lesions are visible, and illustrates why input resolution is a key design choice.</p>
{fig("results/eda/adjacent_grades_zoom.png", "Full-resolution central crops (two per grade). Exudates and haemorrhages are clearly visible at native resolution but shrink to a few pixels at 224 px.", 5)}
<p>To quantify how separable the grades are <i>before</i> training, we embedded every image with an ImageNet-pretrained EfficientNet-B0
and computed cosine distances between grade centroids (Figure 6). No DR is clearly separated from all other grades (distance
{cd['No DR-Mild']:.3f}-{cd['No DR-Severe']:.3f}), whereas the diseased grades are almost indistinguishable in generic feature space:
Moderate-PDR {cd['Moderate-PDR']:.4f}, Moderate-Severe {cd['Moderate-Severe']:.4f}, Severe-PDR {cd['Severe-PDR']:.4f} and Mild-Moderate
{cd['Mild-Moderate']:.4f}. Fine-tuning therefore has to create features specific to DR lesions; a frozen feature extractor is insufficient.</p>
{fig("results/eda/feature_space_grades.png", "Left: t-SNE of ImageNet EfficientNet-B0 embeddings. Right: cosine distance between grade centroids. Healthy eyes form a separate cluster; diseased grades overlap heavily.", 6)}

<h3>6.2 Class imbalance</h3>
<p>Implications: (i) accuracy is dominated by No DR and is not sufficient - we report macro-averaged precision, recall and F1 and
per-class ROC/PR curves; (ii) the loss must counteract imbalance. We plan a class-weighted cross-entropy with weights
w<sub>c</sub> &prop; n<sub>c</sub><sup>-1/2</sup> (a softened inverse-frequency scheme, cf. class-balanced loss {c('cui')}) because full
inverse-frequency weights (9.4:1) would multiply the gradient of the ~140 Severe training images - which also carry the most label noise -
by almost an order of magnitude; focal loss {c('focal')} is kept as an alternative;
(iii) the split must be stratified so that every subset contains all grades.</p>

<h3>6.3 Retinal image quality</h3>
<p>We computed, inside the fundus mask, mean brightness and contrast of the green channel (the channel with the best vessel/lesion
contrast) and sharpness as the variance of the Laplacian. Figure 7 shows the distributions per grade; Table 2 gives medians.
{q['n_dark_lt40']} images are very dark (mean green &lt; 40) and the 5% blurriest images (variance of Laplacian &lt; {q['sharpness_p05']})
number {q['n_blurry_p05']}, of which {q['blurry_by_grade']['Moderate']} are Moderate. Healthy images are systematically brighter and
sharper (median sharpness {d['quality'].loc['No DR','sharpness']:.1f} vs. ~20 for diseased grades) - another acquisition-related
difference rather than a pathology. Low-quality images are kept (they reflect real screening conditions) but are tracked for error analysis.</p>
{fig("results/eda/quality_by_grade.png", "Image-quality descriptors per grade (inside the fundus mask, outliers hidden).", 7)}
{table(d['quality'].reset_index().rename(columns={'index': 'Grade', 'brightness': 'Brightness', 'contrast': 'Contrast', 'sharpness': 'Sharpness', 'fundus_frac': 'Fundus area'}), "Median image-quality descriptors per grade.", 2, {"Brightness": lambda v: f"{v:.1f}", "Contrast": lambda v: f"{v:.1f}", "Sharpness": lambda v: f"{v:.1f}", "Fundus area": lambda v: f"{v:.2f}"})}
{fig("results/eda/quality_issues.png", "Examples of quality problems: blur (top), under-exposure (middle) and the brightest images (bottom).", 8, "62%")}

<h2>7. Data leakage prevention and data split</h2>
<p>APTOS provides no patient identifiers, so a patient-level split is impossible; however the dataset contains duplicated photographs.
We therefore detect duplicates in two steps: (1) candidate pairs with perceptual-hash (pHash) Hamming distance &le; {s['phash_candidate_max_dist']}
of 64 bits; (2) confirmation by correlating the high-pass-filtered green channel (vessel pattern) inside the eroded fundus mask,
threshold r &ge; {s['vessel_corr_min']}. Step 2 is necessary because pHash alone matched thousands of different eyes with similar
global layout: true duplicates scored r &asymp; 1.0, different eyes r &lt; 0.45. Confirmed pairs are merged into groups with union-find.</p>
<div class="kpis"><div class="kpi"><div class="v">{s['n_duplicate_pairs']}</div><div class="l">duplicate pairs</div></div>
<div class="kpi"><div class="v">{s['n_images_in_duplicate_groups']}</div><div class="l">images in {s['n_duplicate_groups']} groups</div></div>
<div class="kpi"><div class="v">{s['n_groups_with_conflicting_labels']}</div><div class="l">groups with conflicting grades</div></div>
<div class="kpi"><div class="v">{s['n_images_in_conflicting_groups']}</div><div class="l">images affected by label conflict</div></div></div>
<p>A <b>stratified group split</b> (scikit-learn <code>StratifiedGroupKFold</code>, seed 42) keeps every duplicate group inside a single
subset while preserving class proportions: one of seven folds is the test set (~14%), and one of six folds of the remainder the
validation set (~14%). An assertion in <code>src/split.py</code> verifies that no group crosses subsets. The split is saved to
<code>data/splits.csv</code> and committed so that every model and every later stage uses exactly the same images. Conflicting-grade
duplicates are kept (they quantify label noise and bound achievable accuracy) and are reported.</p>
{table(st, "Images per subset and grade (leakage-safe stratified group split).", 3)}
{fig("results/eda/split_distribution.png", "Class proportions are preserved in all three subsets.", 9, "72%")}

<h2>8. Preprocessing and data augmentation</h2>
<ol>
<li><b>Border crop:</b> threshold the grey image (&gt;10) to obtain the fundus mask, crop to its bounding box, zero-pad to a square
(this handles cameras that cut the top/bottom of the disc) - removes most resolution/aspect-ratio cues.</li>
<li><b>Resize</b> to a 256x256 cache (INTER_AREA), then to the 224x224 network input.</li>
<li><b>Normalise</b> with the mean/std of each pretrained model (ImageNet statistics for the CNNs, 0.5/0.5 for ViT-B/16 AugReg).</li>
<li><b>Augmentation (training only):</b> random rotation 0-360&deg;, horizontal and vertical flips (fundus images have no canonical
orientation and left/right eyes are mirror images), random resized crop (scale 0.85-1.0, aspect 0.95-1.05), mild colour jitter
(brightness/contrast 0.2, saturation 0.1, hue 0.02) to simulate camera differences. Blur, cutout and strong colour transforms are
avoided because they can erase or imitate microaneurysms and exudates.</li>
</ol>
<p>Ben Graham's local-mean subtraction {c('graham')} was considered; we keep the plain RGB pipeline as the controlled baseline so that
all three architectures receive the same input, and list colour normalisation as an ablation for future work.</p>

<h2>9. Proposed methodology and experimental design</h2>
<table><thead><tr><th>Component</th><th>Design decision</th></tr></thead><tbody>
<tr><td>Models</td><td>ResNet50 (23.5M params with a 5-class head, residual CNN) {c('resnet')}; EfficientNet-B0 (4.0M, compound-scaled MBConv) {c('effnet')}; ViT-B/16 (85.8M, transformer, AugReg ImageNet-21k&rarr;1k) {c('vit', 'augreg')}; all ImageNet-pretrained via <code>timm</code> {c('timm')}, new 5-way head</td></tr>
<tr><td>Fine-tuning</td><td>Transfer learning {c('yosinski')}. Primary run: partial fine-tuning (frozen early layers, trainable last stage + head) on CPU; GPU notebook for full end-to-end fine-tuning with the same code</td></tr>
<tr><td>Loss</td><td>Class-weighted cross-entropy, w<sub>c</sub> &prop; n<sub>c</sub><sup>-0.5</sup>, label smoothing 0.05 {c('smoothing')} (label noise)</td></tr>
<tr><td>Optimiser</td><td>AdamW {c('adamw')}, weight decay 0.01, cosine schedule with 1 warm-up epoch, batch 32</td></tr>
<tr><td>Model selection</td><td>Checkpoint with the best validation macro-F1; test set used exactly once per model</td></tr>
<tr><td>Metrics</td><td>Accuracy, macro precision/recall/F1, confusion matrix, one-vs-rest ROC-AUC and PR-AUC per class, quadratic weighted kappa {c('cohen')}, referable-DR AUC, parameters, CPU latency</td></tr>
<tr><td>Explainability</td><td>Grad-CAM {c('gradcam')} for CNNs (last conv block) and ViT (tokens before the last attention block); correct vs. incorrect cases; fraction of CAM energy on the retina</td></tr>
<tr><td>Application</td><td>Gradio app: upload/sample selection, preprocessing, prediction with probabilities, Grad-CAM, model selection, input validation</td></tr>
</tbody></table>
<h2>10. Reproducibility and plan</h2>
<p>All steps are scripted (<code>src/download_data.py &rarr; preprocess.py &rarr; split.py &rarr; eda.py</code>), seeded (42) and
version-pinned (<code>requirements-lock.txt</code>). All figures and numbers in this report are generated from
<code>results/eda/*.json|csv</code>. Stage 2 trains and compares the three models; Stage 3 delivers the application, the GitHub
repository, the final report and the scientific paper.</p>
<p><b>Risks:</b> small minority classes (27-28 Severe images in validation/test) make per-class estimates noisy - we report
per-class supports and confusion matrices; label noise (Section 7); acquisition shortcuts (Section 5.2); limited compute - addressed by
the partial fine-tuning design and a GPU notebook.</p>
<h2>References</h2>{c.bibliography()}
"""
    render_pdf(html, REPORT_CSS, R("reports/Report1_Stage1_Dataset_and_Research_Design.pdf"),
               "Stage 1 Report - Diabetic Retinopathy Classification")


if __name__ == "__main__":
    build()
