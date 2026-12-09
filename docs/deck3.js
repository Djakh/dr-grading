// Final presentation (Stage 3): 15 slides following the recommended structure.
const { newDeck, titleSlide, content, card, stat, img, caption, readJSON, R, GRADE_COLORS, MODEL_COLORS, META, THEME } = require("./deck_common");
// optional: writes the theme colours into the .pptx theme part (falls back to no-op if the helper is not installed)
const applyTheme = (() => { try { return require(process.env.PPTX_SKILL + "/scripts/apply_theme.js").applyTheme; } catch (e) { return async () => {}; } })();

(async () => {
  const N = readJSON("results/narrative.json");
  const eda = readJSON("results/eda/eda_summary.json");
  const sp = eda.split;
  const KEYS = ["resnet50", "efficientnet_b0", "vit_b16"];
  const NAMES = { resnet50: "ResNet50", efficientnet_b0: "EfficientNet-B0", vit_b16: "ViT-B/16" };
  const T = Object.fromEntries(KEYS.map(k => [k, readJSON(`results/metrics/test_${k}_partial.json`)]));
  const H = Object.fromEntries(KEYS.map(k => [k, readJSON(`results/metrics/history_${k}_partial.json`)]));
  const SHORT = ["No DR", "Mild", "Moderate", "Severe", "PDR"];
  const f3 = (x) => x.toFixed(3);
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: "4A1414" } } });
  const { pres, C } = newDeck("Final presentation - Multiclass Diabetic Retinopathy Classification");

  // 1
  pres.addSection({ title: "Introduction" });
  let s = titleSlide(pres, "Introduction", "FINAL PROJECT DEFENCE  |  VARIANT 1",
    "Multiclass Diabetic Retinopathy Classification",
    ["CNNs vs. Vision Transformer on APTOS 2019, with Grad-CAM and a working application",
      `Student: ${META.student}`, `Supervisor: ${META.supervisor}   |   ${META.uni}`]);
  s.addNotes("Introduce yourself, the supervisor and the project.");

  // 2
  s = content(pres, "Introduction", "Research problem and objectives");
  card(s, pres, { x: 0.5, y: 1.1, w: 4.0, h: 3.95, head: "Problem", body: [
    "DR affects ~1 in 5 people with diabetes; screening needs graders",
    "Task: ICDR grade 0-4 from one fundus photo",
    "Hard: tiny lesions, 9.4:1 imbalance, label noise, camera variety"], bodySize: 13 });
  const objs = [["O1", "Leakage-safe, reproducible data pipeline"], ["O2", "Train ResNet50, EfficientNet-B0, ViT-B/16 identically"], ["O3", "Imbalance-aware metrics, size and latency"], ["O4", "Grad-CAM on correct and wrong predictions"], ["O5", "Gradio app + public GitHub repository"]];
  objs.forEach(([o, t], i) => {
    const y = 1.1 + i * 0.79;
    s.addShape(pres.shapes.OVAL, { x: 4.8, y: y + 0.1, w: 0.5, h: 0.5, fill: { color: "8A2B20" }, line: { color: "8A2B20" }, objectName: `obj-${o}` });
    s.addText(o, { x: 4.8, y: y + 0.1, w: 0.5, h: 0.5, fontSize: 12, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { x: 5.45, y, w: 4.05, h: 0.7, fontSize: 14, color: "333333", valign: "middle", margin: 0, isTextBox: true });
  });
  s.addNotes("Research questions: does a transformer beat CNNs with ~2.6k training images; which grades are confused; accuracy vs. cost.");

  // 3
  s = content(pres, "Introduction", "Related work and research gap");
  const lit = [["2016-18", "Clinical-grade binary screening", "Gulshan (JAMA), Ting (JAMA), IDx-DR trial (Abramoff)"], ["2016-19", "Five-grade CNNs", "Pratt; DDR benchmark (Li): Mild and Severe hardest"], ["2021", "Transformers & lesion-aware", "ViT (Wu), LAT (Sun, CVPR), DeepDR (Dai)"], ["2023-24", "Foundation models", "RETFound (Nature), VisionFM (NEJM AI)"]];
  lit.forEach(([y, h, b], i) => card(s, pres, { x: 0.5 + i * 2.27, y: 1.1, w: 2.1, h: 1.9, head: `${y}  ${h}`, body: b, headSize: 12, bodySize: 11, name: `lit-${i}` }));
  card(s, pres, { x: 0.5, y: 3.2, w: 9.0, h: 1.85, head: "Gap addressed", fill: "FBEDE3", headColor: "8A2B20", body: [
    "CNN vs. ViT rarely compared under one split, loss and compute budget - with params and latency",
    "Duplicates in APTOS leak across random splits; acquisition shortcuts rarely tested with XAI",
    "Macro metrics and per-grade analysis often missing (accuracy and QWK hide Mild/Severe failures)"], bodySize: 12 });
  s.addNotes("12 DR studies reviewed in Report 1 plus method papers.");

  // 4
  pres.addSection({ title: "Data and methods" });
  s = content(pres, "Data and methods", "Dataset and exploratory data analysis");
  s.addChart(pres.charts.BAR, [{ name: "Images", labels: SHORT, values: Object.values(eda.class_counts) }], {
    x: 0.4, y: 1.0, w: 4.2, h: 2.6, barDir: "col", chartColors: GRADE_COLORS, varyColors: true, showValue: true, dataLabelPosition: "outEnd",
    dataLabelFontSize: 10, dataLabelColor: "333333", dataLabelFontFace: "+mn-lt", showTitle: true, title: "APTOS 2019: 3,662 images", titleFontSize: 12, titleColor: "4A1414", titleFontFace: "+mn-lt",
    catAxisLabelColor: "555555", valAxisLabelColor: "777777", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
    valGridLine: { color: "E6E0DE", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false });
  img(s, "results/eda/resolution_vs_grade.png", { x: 4.8, y: 1.0, w: 4.8, h: 2.6, name: "res-vs-grade" });
  stat(s, { x: 0.5, y: 3.75, w: 1.6, value: `${eda.imbalance_ratio_max_min}:1`, label: "imbalance", vSize: 22 });
  stat(s, { x: 2.2, y: 3.75, w: 1.6, value: String(eda.n_distinct_resolutions), label: "resolutions", vSize: 22 });
  stat(s, { x: 3.9, y: 3.75, w: 1.6, value: String(sp.n_duplicate_pairs), label: "duplicate pairs", vSize: 22 });
  stat(s, { x: 5.6, y: 3.75, w: 1.6, value: String(sp.n_groups_with_conflicting_labels), label: "conflicting-grade groups", vSize: 22 });
  stat(s, { x: 7.3, y: 3.75, w: 2.2, value: "2614/524/524", label: "train / val / test", vSize: 20 });
  s.addNotes("Key EDA: imbalance; camera resolution strongly linked to grade (all 2048x1536 images are No DR); duplicates with conflicting grades; duplicate-aware stratified group split.");

  // 5
  s = content(pres, "Data and methods", "Preprocessing and data augmentation");
  img(s, "results/eda/samples_per_grade.png", { x: 0.4, y: 1.0, w: 3.9, h: 4.1, name: "samples" });
  const steps = [["Border crop", "threshold mask, bounding box, pad to square - removes aspect/border cues"], ["Resize + normalise", "256 px cache, 224 px input, per-model mean/std"], ["Augment (train only)", "rotation 0-360, flips, crop 0.85-1, mild colour jitter; seeded views"], ["Avoided", "blur / cut-out / strong colour shifts erase microaneurysms"]];
  steps.forEach(([h, b], i) => card(s, pres, { x: 4.6, y: 1.05 + i * 1.01, w: 4.9, h: 0.9, head: h, body: b, headSize: 13, bodySize: 11, name: `pp-${i}`, fill: i === 3 ? "FBEDE3" : "F6F0EE" }));
  s.addNotes("Same preprocessing code is used by training and by the application, avoiding train/serve skew.");

  // 6
  s = content(pres, "Data and methods", "Three deep-learning architectures");
  const desc = { resnet50: "Residual CNN, 16 bottleneck blocks", efficientnet_b0: "MBConv + SE, compound scaling", vit_b16: "16 px patches, 12 self-attention blocks" };
  KEYS.forEach((k, i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.15, w: 2.85, h: 1.05, fill: { color: MODEL_COLORS[k] }, line: { color: MODEL_COLORS[k] }, rectRadius: 0.08, objectName: `m-${k}` });
    s.addText([{ text: NAMES[k], options: { bold: true, fontSize: 18, color: "FFFFFF", breakLine: true } }, { text: desc[k], options: { fontSize: 11, color: "FFFFFF" } }], { x: x + 0.15, y: 1.17, w: 2.6, h: 1.0, margin: 0, valign: "middle", isTextBox: true });
    stat(s, { x, y: 2.4, w: 1.4, value: (H[k].params_total / 1e6).toFixed(1) + "M", label: "parameters", vSize: 24 });
    stat(s, { x: x + 1.45, y: 2.4, w: 1.4, value: (H[k].params_trainable / 1e6).toFixed(1) + "M", label: "fine-tuned", vSize: 24, color: MODEL_COLORS[k] });
  });
  card(s, pres, { x: 0.5, y: 3.65, w: 9.0, h: 1.4, head: "Initialisation", body: "ImageNet weights from timm (ViT: AugReg ImageNet-21k -> 1k), new 5-way head with dropout 0.2. Partial fine-tuning: frozen trunk, trainable last stage + head; full end-to-end fine-tuning available on GPU.", bodySize: 12 });
  s.addNotes("Explain inductive biases: CNN locality vs. global self-attention that needs large-scale pre-training.");

  // 7
  s = content(pres, "Data and methods", "Training configuration and methodology");
  const cfg = KEYS.map(k => H[k].config);
  const rows = [[hdr("Setting"), ...KEYS.map(k => hdr(NAMES[k]))],
    ["Loss", { text: "class-weighted CE (w ~ n^-0.5) + label smoothing 0.05", options: { colspan: 3 } }],
    ["Optimiser / schedule", { text: "AdamW, wd 0.01, batch 32, 1 warm-up epoch + cosine", options: { colspan: 3 } }],
    ["Peak learning rate", ...cfg.map(c => c.lr.toExponential(0))],
    ["Epochs / best epoch", ...KEYS.map(k => `${H[k].config.epochs} / ${H[k].best_epoch}`)],
    ["Trainable part", "layer4 + fc", "stages 6-7 + head", "block 12 + head"],
    ["Selection / test", { text: "best validation macro-F1; test set evaluated once with the full model", options: { colspan: 3 } }],
    ["Hardware", { text: "2 vCPU, 8 GB RAM, no GPU; trunk activations cached (3 views per image)", options: { colspan: 3 } }]];
  s.addTable(rows, { x: 0.5, y: 1.15, w: 9.0, colW: [2.4, 2.2, 2.2, 2.2], fontSize: 13, color: "333333", border: { type: "solid", color: "E6E0DE", pt: 0.75 }, valign: "middle", rowH: 0.45 });
  s.addNotes("Loss justification: weights move the effective prior from n to sqrt(n); smoothing limits over-confidence on conflicting labels.");

  // 8
  pres.addSection({ title: "Results" });
  s = content(pres, "Results", "Comparative experimental results");
  const mets = [["Acc.", "accuracy"], ["Macro-F1", "macro_f1"], ["Macro-R", "macro_recall"], ["QWK", "qwk"], ["ROC-AUC", "macro_roc_auc_ovr"], ["PR-AUC", "macro_pr_auc"], ["ms/img", "inference_ms_batch1"]];
  const trows = [[hdr("Model"), ...mets.map(m => hdr(m[0]))]];
  KEYS.forEach(k => trows.push([{ text: NAMES[k], options: { bold: true, color: MODEL_COLORS[k] } }, ...mets.map(([, key]) => {
    const vals = KEYS.map(q => T[q][key]);
    const best = key === "inference_ms_batch1" ? Math.min(...vals) : Math.max(...vals);
    const txt = key === "inference_ms_batch1" ? T[k][key].toFixed(0) : f3(T[k][key]);
    return { text: txt, options: { bold: T[k][key] === best, color: T[k][key] === best ? "8A2B20" : "333333" } };
  })]));
  s.addTable(trows, { x: 0.5, y: 1.1, w: 9.0, colW: [1.8, 1.0, 1.05, 1.05, 1.0, 1.05, 1.05, 1.0], fontSize: 13, color: "333333", border: { type: "solid", color: "E6E0DE", pt: 0.75 }, align: "center", valign: "middle", rowH: 0.42 });
  card(s, pres, { x: 0.5, y: 3.05, w: 9.0, h: 2.0, head: "Takeaways", body: N.comparison_points, bodySize: 13 });
  s.addNotes("Held-out test set, n = 524. Bold = best in column.");

  // 9
  s = content(pres, "Results", "Evaluation graphs and error analysis");
  img(s, `results/figures/cm_${N.best_key}_partial.png`, { x: 0.4, y: 1.0, w: 3.3, h: 3.4, name: "cm-best" });
  img(s, "results/figures/roc_curves_partial.png", { x: 3.8, y: 1.0, w: 5.8, h: 1.75, name: "roc" });
  img(s, "results/figures/learning_curves_partial.png", { x: 3.8, y: 2.8, w: 5.8, h: 1.7, name: "curves" });
  caption(s, N.error_caption, { x: 0.5, y: 4.5, w: 9.0, h: 0.65 });
  s.addNotes(N.cm_points.join(" "));

  // 10
  s = content(pres, "Results", "Grad-CAM: two correct and two incorrect predictions");
  img(s, "results/xai/gradcam_defence.png", { x: 0.4, y: 0.98, w: 6.0, h: 4.15, name: "gradcam" });
  card(s, pres, { x: 6.6, y: 1.05, w: 2.9, h: 4.05, head: "What the heat-maps show", body: N.xai_points, bodySize: 11 });
  s.addNotes(N.xai_notes);

  // 11
  pres.addSection({ title: "Application" });
  s = content(pres, "Application", "Application architecture and user interface");
  img(s, "results/figures/app_architecture.png", { x: 0.4, y: 1.0, w: 4.6, h: 2.1, name: "app-arch" });
  img(s, "results/figures/app_ui_top.png", { x: 5.2, y: 1.0, w: 4.4, h: 1.8, name: "app-ui-top" });
  img(s, "results/figures/app_ui_bottom.png", { x: 5.2, y: 2.95, w: 4.4, h: 1.8, name: "app-ui-bottom" });
  caption(s, "Sample with true grade PDR: predicted Severe (adjacent-grade error), referable-DR probability 98.8%", { x: 5.2, y: 4.8, w: 4.4, h: 0.4 });
  card(s, pres, { x: 0.5, y: 3.3, w: 4.5, h: 1.75, head: "Robustness", body: [
    "Rejects missing, tiny, dark or uniform images", "Warns on non-fundus colour profiles", "Errors reported in the UI, server keeps running"], bodySize: 12 });
  s.addNotes("The app reuses crop_and_square and load_checkpoint from src/, so serving equals training. Partial checkpoints rebuild the frozen trunk from public ImageNet weights.");

  // 12
  s = content(pres, "Application", "Live demonstration");
  img(s, "results/figures/app_screenshot_compare_top.png", { x: 0.4, y: 1.0, w: 5.5, h: 4.1, name: "app-compare" });
  const demo = ["Open http://127.0.0.1:7860 (python app/app.py)", "Pick a sample or upload a fundus photo", "Choose a model, press Grade image", "Read probabilities, referable-DR risk, Grad-CAM", "Compare all models tab: three models side by side", "Show an invalid input (e.g. a black image)"];
  demo.forEach((t, i) => {
    const y = 1.05 + i * 0.67;
    s.addShape(pres.shapes.OVAL, { x: 6.05, y: y + 0.08, w: 0.42, h: 0.42, fill: { color: "8A2B20" }, line: { color: "8A2B20" }, objectName: `demo-${i}` });
    s.addText(String(i + 1), { x: 6.05, y: y + 0.08, w: 0.42, h: 0.42, fontSize: 12, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { x: 6.6, y, w: 2.9, h: 0.6, fontSize: 12, color: "333333", valign: "middle", margin: 0, isTextBox: true });
  });
  s.addNotes("Live demo script. Explain: the image is cropped and resized like in training, the model returns softmax probabilities, Grad-CAM back-propagates the top class score to the last feature map.");

  // 13
  s = content(pres, "Application", "GitHub repository structure and execution");
  s.addText([
    { text: "dr-grading/", options: { bold: true, breakLine: true } },
    { text: "  app/app.py         Gradio demo", options: { breakLine: true } },
    { text: "  src/               pipeline code", options: { breakLine: true } },
    { text: "  configs/           hyper-parameters", options: { breakLine: true } },
    { text: "  data/splits.csv    leakage-safe split", options: { breakLine: true } },
    { text: "  notebooks/         Colab GPU notebook", options: { breakLine: true } },
    { text: "  results/           metrics, figures, XAI", options: { breakLine: true } },
    { text: "  reports/ paper/ presentations/", options: { breakLine: true } },
    { text: "  README.md", options: { breakLine: true } },
    { text: "  requirements.txt", options: {  } },],
    { x: 0.5, y: 1.1, w: 4.6, h: 3.95, fontFace: "Courier New", fontSize: 12, color: "333333", margin: 0.12, valign: "top", fill: { color: "F6F0EE" }, isTextBox: true });
  s.addText([
    { text: "pip install -r requirements.txt", options: { breakLine: true } },
    { text: "python -m src.download_data --source hf", options: { breakLine: true } },
    { text: "python -m src.preprocess", options: { breakLine: true } },
    { text: "python -m src.split && python -m src.eda", options: { breakLine: true } },
    { text: "./scripts_run_cpu.sh", options: { breakLine: true } },
    { text: "python -m src.xai_analysis", options: { breakLine: true } },
    { text: "python app/app.py", options: {} }],
    { x: 5.3, y: 1.1, w: 4.2, h: 2.5, fontFace: "Courier New", fontSize: 11, color: "FFFFFF", margin: 0.12, valign: "top", fill: { color: "2A0F0F" }, isTextBox: true });
  card(s, pres, { x: 5.3, y: 3.8, w: 4.2, h: 1.25, head: "Not committed", body: "images (licence) and checkpoints (size): download script + release assets / Git LFS", headSize: 13, bodySize: 11, fill: "FBEDE3", headColor: "8A2B20" });
  s.addNotes("Open the repository live and walk through README instructions.");

  // 14
  pres.addSection({ title: "Conclusions" });
  s = content(pres, "Conclusions", "Research paper: contributions and conclusions");
  const contrib = [["1", "Leakage-safe APTOS split", `${sp.n_duplicate_pairs} duplicate pairs, ${sp.n_groups_with_conflicting_labels} conflicting groups; split released`], ["2", "Shortcut analysis", "camera resolution strongly linked to grade; CAM-on-retina check"], ["3", "Controlled comparison", "3 families, same protocol, macro metrics, params, latency"], ["4", "Open application", "Gradio + Grad-CAM, reproducible repository"]];
  contrib.forEach(([n, h, b], i) => card(s, pres, { x: 0.5 + (i % 2) * 4.55, y: 1.1 + Math.floor(i / 2) * 1.2, w: 4.45, h: 1.05, head: `${n}. ${h}`, body: b, headSize: 13, bodySize: 11, name: `contrib-${n}` }));
  card(s, pres, { x: 0.5, y: 3.6, w: 9.0, h: 1.45, head: "Conclusions", fill: "FBEDE3", headColor: "8A2B20", body: N.conclusion_points, bodySize: 12 });
  s.addNotes("Summarise the paper's contributions and the main empirical conclusions.");

  // 15
  s = titleSlide(pres, "Conclusions", "LIMITATIONS, FUTURE WORK AND QUESTIONS", "Thank you - questions?",
    [...N.limitations_short.map(t => "Limitation: " + t), ...N.future_short.map(t => "Next: " + t)]);
  s.addNotes("Limitations and future work; invite questions.");

  const out = R("presentations/Final_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
