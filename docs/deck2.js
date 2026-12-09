// Presentation 2 (Stage 2): training, learning curves, comparison, confusion matrices, ROC/PR. 12 slides.
const { newDeck, titleSlide, content, card, stat, img, caption, readJSON, R, GRADE_COLORS, MODEL_COLORS, META, THEME } = require("./deck_common");
// optional: writes the theme colours into the .pptx theme part (falls back to no-op if the helper is not installed)
const applyTheme = (() => { try { return require(process.env.PPTX_SKILL + "/scripts/apply_theme.js").applyTheme; } catch (e) { return async () => {}; } })();

(async () => {
  const N = readJSON("results/narrative.json");
  const KEYS = ["resnet50", "efficientnet_b0", "vit_b16"];
  const NAMES = { resnet50: "ResNet50", efficientnet_b0: "EfficientNet-B0", vit_b16: "ViT-B/16" };
  const T = Object.fromEntries(KEYS.map(k => [k, readJSON(`results/metrics/test_${k}_partial.json`)]));
  const H = Object.fromEntries(KEYS.map(k => [k, readJSON(`results/metrics/history_${k}_partial.json`)]));
  const W = readJSON("results/metrics/class_weights.json");
  const SHORT = ["No DR", "Mild", "Moderate", "Severe", "PDR"];
  const CN = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"];
  const f3 = (x) => x.toFixed(3);
  const { pres, C } = newDeck("Stage 2 - Model development and experimental comparison");

  pres.addSection({ title: "Introduction" });
  let s = titleSlide(pres, "Introduction", "STAGE 2  |  MODEL DEVELOPMENT AND EXPERIMENTAL COMPARISON",
    "Model Development and Comparison",
    ["ResNet50 vs. EfficientNet-B0 vs. ViT-B/16 on the leakage-safe APTOS 2019 split", `${META.student}   |   Supervisor: ${META.supervisor}   |   ${META.uni}`]);
  s.addNotes("Stage 2: three architectures trained and compared under one protocol.");

  s = content(pres, "Introduction", "Recap and changes since Stage 1");
  card(s, pres, { x: 0.5, y: 1.1, w: 4.35, h: 3.95, head: "From Stage 1", body: [
    "3,662 images, 5 grades, 9.4:1 imbalance", "Duplicate-aware split: 2,614 / 524 / 524", "Border crop + 224 px input, seeded augmentation", "Shortcut risk: camera resolution vs. grade"], bodySize: 13 });
  card(s, pres, { x: 5.15, y: 1.1, w: 4.35, h: 3.95, head: "New in Stage 2", fill: "FBEDE3", headColor: "8A2B20", body: [
    "Duplicate detection refined (vessel-pattern check)", "Identical augmented views for all models", "Partial fine-tuning with cached trunk activations (CPU)", "GPU notebook for full end-to-end fine-tuning", "[Add instructor feedback and response]"], bodySize: 13 });
  s.addNotes("Mention the instructor's Stage 1 feedback and how it was addressed.");

  pres.addSection({ title: "Methods" });
  s = content(pres, "Methods", "Three architecture families");
  const desc = { resnet50: ["Residual CNN", "16 bottleneck blocks, identity shortcuts", "ImageNet-1k (tv2)"], efficientnet_b0: ["Efficient CNN", "MBConv + squeeze-excitation, compound scaling", "ImageNet-1k (RandAugment)"], vit_b16: ["Transformer", "196 patches of 16 px, 12 attention blocks", "ImageNet-21k -> 1k (AugReg)"] };
  KEYS.forEach((k, i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.1, w: 2.85, h: 0.9, fill: { color: MODEL_COLORS[k] }, line: { color: MODEL_COLORS[k] }, rectRadius: 0.08, objectName: `model-${k}` });
    s.addText([{ text: NAMES[k], options: { bold: true, fontSize: 18, color: "FFFFFF", breakLine: true } }, { text: desc[k][0], options: { fontSize: 12, color: "FFFFFF" } }], { x: x + 0.15, y: 1.12, w: 2.6, h: 0.86, margin: 0, valign: "middle", isTextBox: true });
    stat(s, { x, y: 2.15, w: 1.4, value: (H[k].params_total / 1e6).toFixed(1) + "M", label: "parameters", vSize: 24 });
    stat(s, { x: x + 1.45, y: 2.15, w: 1.4, value: (H[k].params_trainable / 1e6).toFixed(1) + "M", label: "fine-tuned", vSize: 24, color: MODEL_COLORS[k] });
    card(s, pres, { x, y: 3.35, w: 2.85, h: 1.7, body: [desc[k][1], "Pre-training: " + desc[k][2]], bodySize: 12, name: `model-desc-${k}` });
  });
  s.addNotes("All from timm with a new 5-way head and dropout 0.2.");

  s = content(pres, "Methods", "Partial fine-tuning on a 2-core CPU");
  const blocks = [["Image 224 px", "F6F0EE", "333333"], ["Frozen trunk", "D9CFCC", "333333"], ["Cached activations\n3 views / image", "FBEDE3", "8A2B20"], ["Trainable tail\n+ 5-way head", "8A2B20", "FFFFFF"], ["Softmax\n5 grades", "4A1414", "FFFFFF"]];
  blocks.forEach(([txt, fill, col], i) => {
    const x = 0.5 + i * 1.86;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.25, w: 1.6, h: 1.0, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: `flow-${i}` });
    s.addText(txt, { x, y: 1.25, w: 1.6, h: 1.0, fontSize: 13, bold: true, color: col, align: "center", valign: "middle", margin: 0, isTextBox: true });
    if (i < 4) s.addText("→", { x: x + 1.6, y: 1.25, w: 0.26, h: 1.0, fontSize: 18, bold: true, color: "8A2B20", align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  card(s, pres, { x: 0.5, y: 2.6, w: 4.35, h: 2.45, head: "Why", body: [
    "Full fine-tuning: 286 / 148 / 761 ms per training image (ResNet / EffNet / ViT)", "Up to 33 min per ViT epoch on CPU", "Early layers = generic features; last stage = task-specific"], bodySize: 12 });
  card(s, pres, { x: 5.15, y: 2.6, w: 4.35, h: 2.45, head: "Guarantees", fill: "FBEDE3", headColor: "8A2B20", body: [
    "tail(trunk(x)) == model(x) verified exactly", "Augmentation preserved: random view per epoch", "Test set evaluated with the full model on images", "Same code trains end-to-end on GPU (--mode full)"], bodySize: 12 });
  s.addNotes("Trainable: ResNet layer4+fc (15.0M), EfficientNet stages 6-7+head (3.2M), ViT last block+head (7.1M).");

  s = content(pres, "Methods", "Loss: class-weighted, label-smoothed cross-entropy");
  s.addText([
    { text: "L = - w_y Σ_k q_k log p_k", options: { fontSize: 20, bold: true, color: "4A1414", breakLine: true, fontFace: "Cambria" } },
    { text: "w_c ∝ n_c^-0.5  (normalised to mean 1)      q = (1-ε) one-hot + ε/5,  ε = 0.05", options: { fontSize: 13, color: "555555" } }],
    { x: 0.5, y: 1.05, w: 9, h: 0.9, margin: 0, isTextBox: true });
  card(s, pres, { x: 0.5, y: 2.1, w: 4.4, h: 2.95, head: "Justification", body: [
    "Plain CE learns the 49% No DR prior: Severe needs ~9x more evidence",
    "Weights shift the effective prior to sqrt(n): 9.4:1 becomes ~3.1:1",
    "Full inverse weighting = high gradient variance from ~140 Severe images",
    "Smoothing caps the logit gap at log 96 = 4.6: robust to 37 conflicting-label groups"], bodySize: 12 });
  s.addChart(pres.charts.BAR, [{ name: "weight", labels: SHORT, values: W.weights.map(v => +v.toFixed(2)) }], {
    x: 5.1, y: 2.05, w: 4.4, h: 3.05, barDir: "col", chartColors: GRADE_COLORS, varyColors: true, showValue: true, dataLabelPosition: "outEnd",
    dataLabelFontSize: 11, dataLabelColor: "333333", dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", showTitle: true, title: "Class weights (training split)", titleFontSize: 12, titleColor: "4A1414", titleFontFace: "+mn-lt",
    catAxisLabelColor: "555555", valAxisLabelColor: "777777", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
    valGridLine: { color: "E6E0DE", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, valAxisMinVal: 0 });
  s.addNotes("Mathematical justification in Report 2, Section 3.");

  s = content(pres, "Methods", "Training configuration");
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: "4A1414" } } });
  const cfg = KEYS.map(k => H[k].config);
  const rows = [[hdr("Setting"), ...KEYS.map(k => hdr(NAMES[k]))],
    ["Input / batch", ...KEYS.map(() => "224 px / 32")],
    ["Peak LR (AdamW, wd 0.01)", ...cfg.map(c => c.lr.toExponential(0))],
    ["Schedule", ...KEYS.map(() => "1 warm-up + cosine")],
    ["Epochs / best epoch", ...KEYS.map(k => `${H[k].config.epochs} / ${H[k].best_epoch}`)],
    ["Loss", ...KEYS.map(() => "weighted CE + LS 0.05")],
    ["Sec / epoch (CPU)", ...KEYS.map(k => (H[k].history.reduce((a, h) => a + h.epoch_seconds, 0) / H[k].history.length).toFixed(0))],
    ["Selection", ...KEYS.map(() => "best val macro-F1")],
    ["Hardware", ...KEYS.map(() => "2 vCPU, 8 GB, no GPU")]];
  s.addTable(rows, { x: 0.5, y: 1.15, w: 9.0, colW: [2.7, 2.1, 2.1, 2.1], fontSize: 13, color: "333333", border: { type: "solid", color: "E6E0DE", pt: 0.75 }, valign: "middle", rowH: 0.4 });
  caption(s, "Seed 42, identical split and augmented views for all models; configs/ JSON files are copied into each checkpoint", { x: 0.5, y: 4.9, w: 9 });
  s.addNotes("Learning rates follow common fine-tuning practice; no test-set information was used.");

  pres.addSection({ title: "Results" });
  s = content(pres, "Results", "Learning curves");
  img(s, "results/figures/learning_curves_partial.png", { x: 0.4, y: 1.0, w: 9.2, h: 2.75, name: "learning-curves" });
  card(s, pres, { x: 0.5, y: 3.85, w: 9.0, h: 1.25, body: N.curves_points, bodySize: 12 });
  s.addNotes("Dashed = training, solid = validation.");

  s = content(pres, "Results", "Held-out test comparison (n = 524)");
  const mets = [["Accuracy", "accuracy"], ["Macro-P", "macro_precision"], ["Macro-R", "macro_recall"], ["Macro-F1", "macro_f1"], ["QWK", "qwk"], ["ROC-AUC", "macro_roc_auc_ovr"], ["PR-AUC", "macro_pr_auc"]];
  const trows = [[hdr("Model"), ...mets.map(m => hdr(m[0]))]];
  KEYS.forEach(k => trows.push([{ text: NAMES[k], options: { bold: true, color: MODEL_COLORS[k] } }, ...mets.map(([, key]) => {
    const best = Math.max(...KEYS.map(q => T[q][key]));
    return { text: f3(T[k][key]), options: { bold: T[k][key] === best, color: T[k][key] === best ? "8A2B20" : "333333" } };
  })]));
  s.addTable(trows, { x: 0.5, y: 1.1, w: 9.0, colW: [1.7, 1.05, 1.05, 1.05, 1.05, 1.0, 1.05, 1.05], fontSize: 13, color: "333333", border: { type: "solid", color: "E6E0DE", pt: 0.75 }, align: "center", valign: "middle", rowH: 0.42 });
  card(s, pres, { x: 0.5, y: 3.05, w: 9.0, h: 2.0, head: "Takeaways", body: N.comparison_points, bodySize: 13 });
  s.addNotes("Bold = best per column. Macro metrics weight all five grades equally.");

  s = content(pres, "Results", "Per-grade recall: where the models fail");
  s.addChart(pres.charts.BAR, KEYS.map(k => ({ name: NAMES[k], labels: SHORT, values: CN.map(n => +T[k].per_class[n].recall.toFixed(3)) })), {
    x: 0.4, y: 1.0, w: 5.9, h: 4.1, barDir: "col", barGrouping: "clustered", chartColors: KEYS.map(k => MODEL_COLORS[k]),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: "333333", dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00",
    showTitle: true, title: "Test recall per grade", titleFontSize: 12, titleColor: "4A1414", titleFontFace: "+mn-lt",
    catAxisLabelColor: "555555", valAxisLabelColor: "777777", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
    valAxisMaxVal: 1, valAxisMinVal: 0, valGridLine: { color: "E6E0DE", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt" });
  card(s, pres, { x: 6.5, y: 1.1, w: 3.0, h: 3.95, head: "Error analysis", body: N.cm_points, bodySize: 12 });
  s.addNotes("Support in the test set: No DR 258, Mild 53, Moderate 143, Severe 28, PDR 42.");

  s = content(pres, "Results", "Confusion matrices");
  KEYS.forEach((k, i) => img(s, `results/figures/cm_${k}_partial.png`, { x: 0.35 + i * 3.1, y: 1.0, w: 3.0, h: 3.2, name: `cm-${k}` }));
  caption(s, N.cm_caption, { x: 0.5, y: 4.4, w: 9.0, h: 0.7 });
  s.addNotes("Rows = true grade, columns = predicted grade; percentages are recall per true grade.");

  s = content(pres, "Results", "ROC and precision-recall curves");
  img(s, "results/figures/roc_curves_partial.png", { x: 0.4, y: 0.98, w: 9.2, h: 2.05, name: "roc" });
  img(s, "results/figures/pr_curves_partial.png", { x: 0.4, y: 3.05, w: 9.2, h: 2.05, name: "pr" });
  s.addNotes(N.roc_points.join(" "));

  s = content(pres, "Results", "Cost, conclusions and next steps");
  KEYS.forEach((k, i) => {
    stat(s, { x: 0.5 + i * 1.5, y: 1.15, w: 1.4, value: T[k].inference_ms_batch1.toFixed(0) + " ms", label: NAMES[k] + " / image", vSize: 22, color: MODEL_COLORS[k] });
  });
  caption(s, "CPU latency, batch 1, 2 threads", { x: 0.5, y: 2.25, w: 4.4 });
  card(s, pres, { x: 0.5, y: 2.65, w: 4.4, h: 2.4, head: "Conclusions", body: N.conclusion_points, bodySize: 12 });
  card(s, pres, { x: 5.15, y: 1.1, w: 4.35, h: 3.95, head: "Stage 3 plan", fill: "FBEDE3", headColor: "8A2B20", body: [
    "Grad-CAM for CNNs and ViT; 2 correct + 2 wrong cases", "Gradio app: upload, model choice, probabilities, heat-map", "GitHub repo with README, requirements, scripts", "Final report, scientific paper, live demo", "Optional: full GPU fine-tuning via Colab notebook"], bodySize: 12 });
  s.addNotes("Close with the trade-off and what comes in Stage 3.");

  const out = R("presentations/Presentation2_Stage2.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
