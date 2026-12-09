// Shared theme, layouts and helpers for the three project decks (pptxgenjs).
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const R = (...p) => path.join(ROOT, ...p);
const readJSON = (p) => JSON.parse(fs.readFileSync(R(p), "utf8"));

const THEME = {
  name: "Fundus",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F1A1A", lt1: "FFFFFF", dk2: "4A1414", lt2: "F6F0EE",
    accent1: "8A2B20", accent2: "E07B28", accent3: "4C9F70", accent4: "E3B23C",
    accent5: "7A2E8E", accent6: "2A6FDB", hlink: "2A6FDB", folHlink: "7A2E8E",
  },
};
const HEX = THEME.colors;
const GRADE_COLORS = ["4C9F70", "E3B23C", "E07B28", "C8423B", "7A2E8E"];
const MODEL_COLORS = { resnet50: "2A6FDB", efficientnet_b0: "E07B28", vit_b16: "2E9E6A" };

const META = {
  student: "Bositxonov Shoxjahon",
  supervisor: "Maxmudjanov Sarvar",
  uni: "AI, group 210-25",
};

function newDeck(title) {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
  pres.title = title;
  pres.author = META.student;
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: "2A0F0F" },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 1.05, w: 8.8, h: 0.4, fontSize: 13, bold: true, color: "F2A65A", charSpacing: 2 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.45, w: 8.8, h: 1.6, fontSize: 36, bold: true, color: "FFFFFF", valign: "top", align: "left" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.2, w: 8.8, h: 1.9, fontSize: 14, color: "E9DCD8", valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: "FFFFFF" },
    margin: [0.5, 0.5, 0.5, 0.5],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.62, fontSize: 26, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: "Diabetic Retinopathy Grading - APTOS 2019", options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: "8C7F7C", fontFace: "Calibri", margin: 0 } } },
    ],
    slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: "8C7F7C", align: "right" },
  });
  return { pres, C };
}

function titleSlide(pres, sectionTitle, kicker, title, lines) {
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle });
  s.addText(kicker, { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  s.addText(lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1 } })), { placeholder: "body" });
  // motif: five grade dots
  GRADE_COLORS.forEach((c, i) => s.addShape(pres.shapes.OVAL, { x: 0.6 + i * 0.32, y: 0.62, w: 0.2, h: 0.2, fill: { color: c }, line: { color: c }, objectName: `grade-dot-${i}` }));
  return s;
}

function content(pres, sectionTitle, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle });
  s.addText(title, { placeholder: "title" });
  return s;
}

// rounded card with optional heading + body text
function card(s, pres, { x, y, w, h, head, body, fill = "F6F0EE", headColor = "4A1414", bodySize = 12, headSize = 14, name = "card" }) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: name });
  const runs = [];
  if (head) runs.push({ text: head, options: { bold: true, color: headColor, fontSize: headSize, breakLine: !!body, paraSpaceAfter: 4 } });
  if (body) {
    const arr = Array.isArray(body) ? body : [body];
    arr.forEach((t, i) => runs.push({ text: t, options: { fontSize: bodySize, color: "333333", breakLine: i < arr.length - 1, bullet: Array.isArray(body) && arr.length > 1 ? { indent: 12 } : false, paraSpaceAfter: 3 } }));
  }
  s.addText(runs, { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h - 0.16, valign: "top", margin: 0, isTextBox: true, objectName: name + "-text" });
}

function stat(s, { x, y, w, value, label, color = "8A2B20", vSize = 30 }) {
  s.addText(value, { x, y, w, h: 0.6, fontSize: vSize, bold: true, color, align: "center", margin: 0, fontFace: "Cambria", isTextBox: true });
  s.addText(label, { x, y: y + 0.6, w, h: 0.45, fontSize: 11, color: "555555", align: "center", valign: "top", margin: 0, isTextBox: true });
}

function img(s, file, { x, y, w, h, name }) {
  // keep aspect ratio inside the box
  const sizeOf = require("image-size-lite");
  const dim = sizeOf(R(file));
  const ar = dim.width / dim.height;
  let iw = w, ih = w / ar;
  if (ih > h) { ih = h; iw = h * ar; }
  s.addImage({ path: R(file), x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih, altText: name || path.basename(file), objectName: name || path.basename(file) });
}

function caption(s, text, { x, y, w, h = 0.3 }) {
  s.addText(text, { x, y, w, h, fontSize: 10, italic: true, color: "6B5F5C", margin: 0, isTextBox: true, valign: "top" });
}

module.exports = { pptxgen, THEME, HEX, GRADE_COLORS, MODEL_COLORS, META, R, readJSON, newDeck, titleSlide, content, card, stat, img, caption };
