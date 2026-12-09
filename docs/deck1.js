// Presentation 1 (Stage 1): problem, dataset, research gap, experimental design. 10 slides.
const { newDeck, titleSlide, content, card, stat, img, caption, readJSON, R, GRADE_COLORS, META, THEME } = require("./deck_common");
// optional: writes the theme colours into the .pptx theme part (falls back to no-op if the helper is not installed)
const applyTheme = (() => { try { return require(process.env.PPTX_SKILL + "/scripts/apply_theme.js").applyTheme; } catch (e) { return async () => {}; } })();

(async () => {
  const eda = readJSON("results/eda/eda_summary.json");
  const sp = eda.split;
  const { pres, C } = newDeck("Stage 1 - DR classification: dataset and research design");
  const SHORT = ["No DR", "Mild", "Moderate", "Severe", "PDR"];
  const counts = Object.values(eda.class_counts);

  // 1 Title
  pres.addSection({ title: "Introduction" });
  const t = titleSlide(pres, "Introduction", "STAGE 1  |  DATASET PREPARATION AND RESEARCH DESIGN",
    "Multiclass Diabetic Retinopathy Classification",
    ["Five-grade ICDR grading of retinal fundus photographs (APTOS 2019)",
      `${META.student}   |   Supervisor: ${META.supervisor}   |   ${META.uni}`]);
  t.addNotes("Introduce the project: five-class diabetic retinopathy grading on APTOS 2019. Stage 1 covers the literature, the dataset analysis and the experimental design.");

  // 2 Problem
  let s = content(pres, "Introduction", "Why grade diabetic retinopathy automatically?");
  card(s, pres, { x: 0.5, y: 1.1, w: 3.9, h: 3.9, head: "The problem", body: [
    "Leading cause of preventable blindness in working-age adults",
    "~1 in 5 people with diabetes has DR; ~160 M projected by 2045 (Teo et al., 2021)",
    "Early stages are symptomatic only on fundus photographs - screening is limited by grader availability",
    "Task: predict the ICDR grade 0-4 from one photograph"], bodySize: 13 });
  const grades = [["0  No DR", "no abnormalities"], ["1  Mild", "microaneurysms only"], ["2  Moderate", "haemorrhages, exudates"], ["3  Severe", ">20 haemorrhages / quadrant, venous beading"], ["4  Proliferative", "neovascularisation"]];
  grades.forEach(([g, d], i) => {
    const y = 1.1 + i * 0.79;
    s.addShape(pres.shapes.OVAL, { x: 4.75, y: y + 0.12, w: 0.42, h: 0.42, fill: { color: GRADE_COLORS[i] }, line: { color: GRADE_COLORS[i] }, objectName: `grade-${i}` });
    s.addText([{ text: g, options: { bold: true, fontSize: 15, color: C.text2, breakLine: true } }, { text: d, options: { fontSize: 12, color: "555555" } }],
      { x: 5.35, y, w: 4.15, h: 0.68, margin: 0, valign: "middle", isTextBox: true });
  });
  caption(s, "Grades >= 2 are referable to an ophthalmologist (ICDR scale, Wilkinson et al., 2003)", { x: 4.75, y: 5.0, w: 4.7 });
  s.addNotes("DR burden and the ICDR scale. Adjacent grades differ by the number and type of small lesions, which is what makes 5-class grading hard.");

  // 3 Literature
  s = content(pres, "Introduction", "Literature: from binary screening to transformers");
  const lit = [["2016", "Gulshan et al.", "Inception-v3, referable DR AUC 0.99 (JAMA)"], ["2017", "Ting / Gargeya", "Multi-ethnic validation; heat-maps"],
    ["2018", "Abramoff et al.", "IDx-DR: first FDA-cleared autonomous AI"], ["2019", "Li et al. (DDR)", "CNN benchmark: Mild & Severe hardest"],
    ["2021", "Sun / Wu / Dai", "Lesion-aware transformers, ViT, DeepDR"], ["2023-24", "RETFound / VisionFM", "Retinal foundation models"]];
  s.addShape(pres.shapes.LINE, { x: 0.8, y: 2.35, w: 8.4, h: 0, line: { color: "C9B8B4", width: 2 }, objectName: "timeline" });
  lit.forEach(([yr, who, what], i) => {
    const x = 0.5 + i * 1.5;
    s.addShape(pres.shapes.OVAL, { x: x + 0.53, y: 2.2, w: 0.3, h: 0.3, fill: { color: i < 4 ? "8A2B20" : "E07B28" }, line: { color: "FFFFFF", width: 2 }, objectName: `tl-dot-${i}` });
    s.addText(yr, { x, y: 1.6, w: 1.36, h: 0.45, fontSize: 18, bold: true, color: C.text2, align: "center", margin: 0, fontFace: "Cambria", isTextBox: true });
    card(s, pres, { x, y: 2.75, w: 1.36, h: 2.15, head: who, body: what, headSize: 12, bodySize: 11, name: `lit-${i}` });
  });
  caption(s, "12 studies reviewed in Report 1 (Table 1), plus architecture and method papers - 30 references in total", { x: 0.5, y: 4.95, w: 9 });
  s.addNotes("Walk through the timeline. Clinical papers solve binary referral with huge private data; 5-grade work shows Mild and Severe are hardest; transformers and foundation models are the current direction.");

  // 4 Gap & objectives
  s = content(pres, "Introduction", "Research gap and objectives");
  card(s, pres, { x: 0.5, y: 1.1, w: 4.35, h: 3.95, head: "Gaps we address", body: [
    "CNN vs. ViT rarely compared under one split, loss and budget",
    "Duplicates in APTOS leak across random splits - rarely handled",
    "Accuracy/QWK hide low recall on Mild and Severe",
    "Acquisition shortcuts (camera) seldom tested with XAI",
    "CPU-only screening settings under-studied"], bodySize: 13 });
  card(s, pres, { x: 5.15, y: 1.1, w: 4.35, h: 3.95, head: "Objectives", fill: "FBEDE3", headColor: "8A2B20", body: [
    "O1 leakage-aware, reproducible data pipeline",
    "O2 train ResNet50, EfficientNet-B0, ViT-B/16 identically",
    "O3 macro metrics, ROC/PR, QWK, params, latency",
    "O4 Grad-CAM on correct and wrong predictions",
    "O5 Gradio demo app + public GitHub repository"], bodySize: 13 });
  s.addNotes("Research questions: does a transformer beat CNNs with 2.6k training images; which adjacent-grade confusions dominate; what is the accuracy/efficiency trade-off.");

  // 5 Dataset
  pres.addSection({ title: "Dataset and EDA" });
  s = content(pres, "Dataset and EDA", "APTOS 2019: 3,662 graded fundus photographs");
  stat(s, { x: 0.5, y: 1.15, w: 1.4, value: "3,662", label: "labelled images" });
  stat(s, { x: 2.0, y: 1.15, w: 1.4, value: String(eda.n_distinct_resolutions), label: "camera resolutions" });
  stat(s, { x: 0.5, y: 2.45, w: 1.4, value: `${eda.imbalance_ratio_max_min}:1`, label: "max/min class ratio" });
  stat(s, { x: 2.0, y: 2.45, w: 1.4, value: "8.1 GB", label: "original PNGs" });
  s.addText([
    { text: "Source: ", options: { bold: true } }, { text: "Kaggle APTOS 2019 (Aravind Eye Hospital, India)", options: { breakLine: true } },
    { text: "Licence: ", options: { bold: true } }, { text: "competition rules, non-commercial research; no redistribution", options: { breakLine: true } },
    { text: "Structure: ", options: { bold: true } }, { text: "train.csv (id_code, diagnosis) + PNG images" }],
    { x: 0.5, y: 3.75, w: 3.0, h: 1.3, fontSize: 11, color: "333333", margin: 0, valign: "top", isTextBox: true });
  s.addChart(pres.charts.BAR, [{ name: "Images", labels: SHORT, values: counts }], {
    x: 3.8, y: 1.0, w: 5.7, h: 4.1, barDir: "col", chartColors: GRADE_COLORS, varyColors: true,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: "333333", dataLabelFontFace: "+mn-lt",
    showTitle: true, title: "Class distribution (49% No DR)", titleFontSize: 13, titleColor: "4A1414", titleFontFace: "+mn-lt",
    catAxisLabelColor: "555555", valAxisLabelColor: "777777", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
    valGridLine: { color: "E6E0DE", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
  });
  s.addNotes("Dataset facts. Imbalance: Severe is only 5.3% of images. Licence prevents uploading images to GitHub, so the repo ships a download script.");

  // 6 Shortcut
  s = content(pres, "Dataset and EDA", "Finding: camera resolution predicts the grade");
  img(s, "results/eda/resolution_vs_grade.png", { x: 0.4, y: 1.0, w: 5.9, h: 4.1, name: "resolution-vs-grade" });
  card(s, pres, { x: 6.5, y: 1.1, w: 3.0, h: 3.9, head: "Shortcut risk", body: [
    "All 351 images at 2048x1536 are No DR",
    "Only 0.5% of 3216x2136 images are healthy",
    "A model can learn the camera, not the lesions",
    "Mitigation: border crop, square resize, colour jitter; test with Grad-CAM"], bodySize: 12 });
  s.addNotes("Key EDA insight: strong association between acquisition device and grade. We neutralise the obvious cues in preprocessing and check with Grad-CAM where the evidence lies.");

  // 7 Fine-grained + quality
  s = content(pres, "Dataset and EDA", "Adjacent grades overlap; quality varies widely");
  img(s, "results/eda/feature_space_grades.png", { x: 0.4, y: 1.0, w: 5.6, h: 2.6, name: "feature-space" });
  img(s, "results/eda/quality_by_grade.png", { x: 0.4, y: 3.65, w: 5.6, h: 1.5, name: "quality" });
  const cd = eda.centroid_cosine_distance;
  card(s, pres, { x: 6.25, y: 1.1, w: 3.25, h: 3.9, head: "What EDA shows", body: [
    `ImageNet features separate No DR (dist. ${cd["No DR-Mild"].toFixed(2)}+) but not diseased grades (Moderate-PDR ${cd["Moderate-PDR"].toFixed(3)})`,
    "Lesions are a few pixels wide at 224 px",
    `${eda.quality.n_dark_lt40} very dark and ${eda.quality.n_blurry_p05} blurry images kept for realism`,
    "Healthy images are brighter and sharper - another acquisition cue"], bodySize: 12 });
  s.addNotes("Fine-grained analysis: generic features cluster healthy eyes but mix all diseased grades, so fine-tuning is necessary. Quality descriptors were computed inside the fundus mask.");

  // 8 Leakage
  pres.addSection({ title: "Methodology" });
  s = content(pres, "Methodology", "Leakage-safe split: duplicates stay together");
  stat(s, { x: 0.5, y: 1.15, w: 2.0, value: String(sp.n_duplicate_pairs), label: "confirmed duplicate pairs" });
  stat(s, { x: 2.6, y: 1.15, w: 2.0, value: String(sp.n_images_in_duplicate_groups), label: `images in ${sp.n_duplicate_groups} groups` });
  stat(s, { x: 4.7, y: 1.15, w: 2.0, value: String(sp.n_groups_with_conflicting_labels), label: "groups with conflicting grades" });
  card(s, pres, { x: 6.9, y: 1.1, w: 2.6, h: 1.15, head: "No patient IDs", body: "so we group by image identity", headSize: 13, bodySize: 11 });
  const sc = sp.split_counts;
  const rows = [[{ text: "Subset", options: { bold: true, color: "FFFFFF", fill: { color: "4A1414" } } }, ...SHORT.map(g => ({ text: g, options: { bold: true, color: "FFFFFF", fill: { color: "4A1414" } } })), { text: "Total", options: { bold: true, color: "FFFFFF", fill: { color: "4A1414" } } }]];
  ["train", "val", "test"].forEach(k => { const v = Object.values(sc[k]); rows.push([k, ...v.map(String), String(v.reduce((a, b) => a + b, 0))]); });
  s.addTable(rows, { x: 0.5, y: 2.55, w: 5.6, colW: [0.9, 0.8, 0.75, 0.95, 0.75, 0.65, 0.8], fontSize: 12, color: "333333", border: { type: "solid", color: "E6E0DE", pt: 0.75 }, align: "center", valign: "middle", rowH: 0.36 });
  card(s, pres, { x: 6.4, y: 2.55, w: 3.1, h: 2.45, head: "Method", body: [
    "pHash candidates (<= 8 bits)", "confirm with vessel-pattern correlation r >= 0.5", "union-find groups", "StratifiedGroupKFold 70/15/15, seed 42"], bodySize: 12, headSize: 13 });
  caption(s, "pHash alone matched thousands of different eyes - correlation of vessel patterns separates true copies (r ~ 1.0) from other eyes (r < 0.45)", { x: 0.5, y: 4.15, w: 5.6, h: 0.6 });
  s.addNotes("Duplicates exist, some with different grades. We keep each duplicate group in one subset; an assertion in split.py verifies it. The split is committed as data/splits.csv.");

  // 9 Preprocessing
  s = content(pres, "Methodology", "Preprocessing and augmentation pipeline");
  const steps = [["1", "Border crop", "mask > 10, bounding box, pad to square"], ["2", "Resize", "256 px cache -> 224 px input"], ["3", "Normalise", "per-model pretrained mean/std"], ["4", "Augment (train)", "rotate 0-360, flips, crop 0.85-1, mild colour jitter"]];
  steps.forEach(([n, h, b], i) => {
    const x = 0.5 + i * 2.32;
    s.addShape(pres.shapes.OVAL, { x: x + 0.75, y: 1.15, w: 0.6, h: 0.6, fill: { color: "8A2B20" }, line: { color: "8A2B20" }, objectName: `step-${n}` });
    s.addText(n, { x: x + 0.75, y: 1.15, w: 0.6, h: 0.6, fontSize: 20, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
    card(s, pres, { x, y: 1.95, w: 2.1, h: 1.45, head: h, body: b, headSize: 14, bodySize: 12, name: `step-card-${n}` });
  });
  card(s, pres, { x: 0.5, y: 3.65, w: 9.0, h: 1.35, head: "Deliberately avoided", fill: "FBEDE3", headColor: "8A2B20",
    body: "Blur, cutout and strong colour transforms - they can erase or imitate microaneurysms and exudates. Ben Graham's colour normalisation is kept as a future ablation so that all models see identical inputs.", bodySize: 12 });
  s.addNotes("Every step is scripted in src/preprocess.py and src/data.py. Augmentations are seeded so all three models see identical augmented views.");

  // 10 Experimental design
  s = content(pres, "Methodology", "Experimental design for Stage 2");
  const models = [["ResNet50", "residual CNN baseline", "23.5 M params (5-class head)", "2A6FDB"], ["EfficientNet-B0", "compound-scaled efficient CNN", "4.0 M params (5-class head)", "E07B28"], ["ViT-B/16", "self-attention transformer", "85.8 M params (5-class head)", "2E9E6A"]];
  models.forEach(([m, d, p, col], i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.1, w: 2.85, h: 1.3, fill: { color: col }, line: { color: col }, rectRadius: 0.08, objectName: `model-${i}` });
    s.addText([{ text: m, options: { bold: true, fontSize: 17, color: "FFFFFF", breakLine: true } }, { text: d, options: { fontSize: 12, color: "FFFFFF", breakLine: true } }, { text: p, options: { fontSize: 12, color: "FFFFFF" } }],
      { x: x + 0.15, y: 1.15, w: 2.6, h: 1.2, margin: 0, valign: "middle", isTextBox: true });
  });
  card(s, pres, { x: 0.5, y: 2.65, w: 4.4, h: 2.4, head: "Identical training protocol", body: [
    "ImageNet-pretrained (timm), new 5-way head", "Weighted CE (w ~ n^-0.5) + label smoothing 0.05", "AdamW, cosine schedule, batch 32, seed 42", "Best checkpoint by validation macro-F1"], bodySize: 12 });
  card(s, pres, { x: 5.1, y: 2.65, w: 4.4, h: 2.4, head: "Evaluation and explainability", fill: "FBEDE3", headColor: "8A2B20", body: [
    "Accuracy, macro P/R/F1, confusion matrix", "One-vs-rest ROC-AUC and PR-AUC, QWK", "Parameters and CPU inference time", "Grad-CAM: correct vs. wrong, evidence on retina"], bodySize: 12 });
  s.addNotes("Plan for Stage 2: three architecture families, same split and loss, evaluated with imbalance-aware metrics, plus Grad-CAM. Questions welcome.");

  const out = R("presentations/Presentation1_Stage1.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
