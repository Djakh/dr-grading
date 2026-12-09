"""Shared helpers for building the PDF reports and paper from the real results files."""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)  # noqa: E731

AUTHOR = "[Student Name]"
UNIVERSITY = "[University / Faculty]"
SUPERVISOR = "[Supervisor Name]"
COURSE = "Deep Learning for Medical Image Analysis - Project Variant 1"
REPO_URL = "https://github.com/[your-username]/dr-grading"
SHORT = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
KEYS = ["resnet50", "efficientnet_b0", "vit_b16"]
NAMES = {"resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0", "vit_b16": "ViT-B/16"}

REFS = [
    ("wilkinson", "Wilkinson CP, Ferris FL 3rd, Klein RE, et al. Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales. <i>Ophthalmology</i>. 2003;110(9):1677-1682."),
    ("teo", "Teo ZL, Tham YC, Yu M, et al. Global prevalence of diabetic retinopathy and projection of burden through 2045: systematic review and meta-analysis. <i>Ophthalmology</i>. 2021;128(11):1580-1591."),
    ("gulshan", "Gulshan V, Peng L, Coram M, et al. Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs. <i>JAMA</i>. 2016;316(22):2402-2410."),
    ("gargeya", "Gargeya R, Leng T. Automated identification of diabetic retinopathy using deep learning. <i>Ophthalmology</i>. 2017;124(7):962-969."),
    ("ting", "Ting DSW, Cheung CY, Lim G, et al. Development and validation of a deep learning system for diabetic retinopathy and related eye diseases using retinal images from multiethnic populations with diabetes. <i>JAMA</i>. 2017;318(22):2211-2223."),
    ("abramoff", "Abr&agrave;moff MD, Lavin PT, Birch M, Shah N, Folk JC. Pivotal trial of an autonomous AI-based diagnostic system for detection of diabetic retinopathy in primary care offices. <i>npj Digital Medicine</i>. 2018;1:39."),
    ("pratt", "Pratt H, Coenen F, Broadbent DM, Harding SP, Zheng Y. Convolutional neural networks for diabetic retinopathy. <i>Procedia Computer Science</i>. 2016;90:200-205."),
    ("li", "Li T, Gao Y, Wang K, Guo S, Liu H, Kang H. Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening. <i>Information Sciences</i>. 2019;501:511-522."),
    ("sun", "Sun R, Li Y, Zhang T, Mao Z, Wu F, Zhang Y. Lesion-aware transformers for diabetic retinopathy grading. In: <i>Proc. IEEE/CVF CVPR</i>; 2021:10938-10947."),
    ("wu", "Wu J, Hu R, Xiao Z, Chen J, Liu J. Vision Transformer-based recognition of diabetic retinopathy grade. <i>Medical Physics</i>. 2021;48(12):7850-7863."),
    ("dai", "Dai L, Wu L, Li H, et al. A deep learning system for detecting diabetic retinopathy across the disease spectrum. <i>Nature Communications</i>. 2021;12:3242."),
    ("zhou", "Zhou Y, Chia MA, Wagner SK, et al. A foundation model for generalizable disease detection from retinal images. <i>Nature</i>. 2023;622:156-163."),
    ("qiu", "Qiu J, Wu J, Wei H, et al. Development and validation of a multimodal multitask vision foundation model for generalist ophthalmic artificial intelligence. <i>NEJM AI</i>. 2024;1(12). (arXiv:2310.04992)"),
    ("aptos", "Karthik, Maggie, Dane S. APTOS 2019 Blindness Detection. Kaggle competition; 2019. https://www.kaggle.com/competitions/aptos2019-blindness-detection"),
    ("graham", "Graham B. Kaggle Diabetic Retinopathy Detection competition report. University of Warwick; 2015."),
    ("messidor", "Decenci&egrave;re E, Zhang X, Cazuguel G, et al. Feedback on a publicly distributed image database: the Messidor database. <i>Image Analysis &amp; Stereology</i>. 2014;33(3):231-234."),
    ("idrid", "Porwal P, Pachade S, Kamble R, et al. Indian Diabetic Retinopathy Image Dataset (IDRiD): a database for diabetic retinopathy screening research. <i>Data</i>. 2018;3(3):25."),
    ("resnet", "He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: <i>Proc. IEEE CVPR</i>; 2016:770-778."),
    ("effnet", "Tan M, Le QV. EfficientNet: rethinking model scaling for convolutional neural networks. In: <i>Proc. ICML</i>; 2019:6105-6114."),
    ("vit", "Dosovitskiy A, Beyer L, Kolesnikov A, et al. An image is worth 16x16 words: transformers for image recognition at scale. In: <i>Proc. ICLR</i>; 2021."),
    ("augreg", "Steiner A, Kolesnikov A, Zhai X, Wightman R, Uszkoreit J, Beyer L. How to train your ViT? Data, augmentation, and regularization in vision transformers. <i>Transactions on Machine Learning Research</i>; 2022."),
    ("gradcam", "Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: visual explanations from deep networks via gradient-based localization. In: <i>Proc. IEEE ICCV</i>; 2017:618-626."),
    ("cui", "Cui Y, Jia M, Lin TY, Song Y, Belongie S. Class-balanced loss based on effective number of samples. In: <i>Proc. IEEE/CVF CVPR</i>; 2019:9268-9277."),
    ("focal", "Lin TY, Goyal P, Girshick R, He K, Doll&aacute;r P. Focal loss for dense object detection. In: <i>Proc. IEEE ICCV</i>; 2017:2980-2988."),
    ("smoothing", "Szegedy C, Vanhoucke V, Ioffe S, Shlens J, Wojna Z. Rethinking the Inception architecture for computer vision. In: <i>Proc. IEEE CVPR</i>; 2016:2818-2826."),
    ("cohen", "Cohen J. Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. <i>Psychological Bulletin</i>. 1968;70(4):213-220."),
    ("adamw", "Loshchilov I, Hutter F. Decoupled weight decay regularization. In: <i>Proc. ICLR</i>; 2019."),
    ("yosinski", "Yosinski J, Clune J, Bengio Y, Lipson H. How transferable are features in deep neural networks? In: <i>Advances in NeurIPS</i>; 2014:3320-3328."),
    ("geirhos", "Geirhos R, Jacobsen JH, Michaelis C, et al. Shortcut learning in deep neural networks. <i>Nature Machine Intelligence</i>. 2020;2:665-673."),
    ("timm", "Wightman R. PyTorch Image Models (timm). GitHub repository; 2019. https://github.com/huggingface/pytorch-image-models"),
]


class Cite:
    """Numbered citations in order of first appearance; ``c('gulshan','ting')`` -> [3, 5]."""

    def __init__(self):
        self.order = []
        self.lookup = dict(REFS)

    def __call__(self, *keys):
        nums = []
        for k in keys:
            if k not in self.lookup:
                raise KeyError(k)
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        nums = sorted(nums)
        return "[" + ", ".join(map(str, nums)) + "]"

    def bibliography(self):
        items = "".join(f"<li>{self.lookup[k]}</li>" for k in self.order)
        return f'<ol class="refs">{items}</ol>'


def load_all(mode="partial"):
    d = {"eda": json.load(open(R("results/eda/eda_summary.json")))}
    d["split"] = d["eda"]["split"]
    d["split_table"] = pd.read_csv(R("results/eda/split_class_table.csv"), index_col=0)
    d["quality"] = pd.read_csv(R("results/eda/quality_medians_by_grade.csv"), index_col=0)
    d["res_grade"] = pd.read_csv(R("results/eda/resolution_vs_grade.csv"), index_col=0)
    d["centroid"] = pd.read_csv(R("results/eda/grade_centroid_cosine_distance.csv"), index_col=0)
    cmp_path = R(f"results/metrics/comparison_{mode}.csv")
    if os.path.exists(cmp_path) and all(os.path.exists(R(f"results/metrics/test_{k}_{mode}.json")) for k in KEYS):
        d["cmp"] = pd.read_csv(cmp_path)
        d["test"] = {k: json.load(open(R(f"results/metrics/test_{k}_{mode}.json"))) for k in KEYS}
        d["hist"] = {k: json.load(open(R(f"results/metrics/history_{k}_{mode}.json"))) for k in KEYS}
    if os.path.exists(R("results/xai/cases.json")):
        d["xai_cases"] = json.load(open(R("results/xai/cases.json")))
        d["xai_quant"] = json.load(open(R("results/xai/cam_inside_disc.json")))
    return d


def fig(path, caption, num, width="100%", cls="fig"):
    return (f'<figure class="{cls}"><img src="file://{R(path)}" style="width:{width}">'
            f'<figcaption><b>Figure {num}.</b> {caption}</figcaption></figure>')


def table(df, caption, num, fmt=None, cls="tbl"):
    fmt = fmt or {}
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = ""
    for _, r in df.iterrows():
        cells = ""
        for c in df.columns:
            v = r[c]
            if c in fmt:
                v = fmt[c](v)
            elif isinstance(v, float):
                v = f"{v:.3f}"
            cells += f"<td>{v}</td>"
        rows += f"<tr>{cells}</tr>"
    return (f'<div class="{cls}"><div class="tcap"><b>Table {num}.</b> {caption}</div>'
            f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>")


REPORT_CSS = """
@page { size: A4; margin: 22mm 20mm 20mm 20mm; }
body { font-family: 'Lora', 'DejaVu Serif', serif; font-size: 10.6pt; line-height: 1.5; color: #1c1c1c; }
h1, h2, h3, h4, .title, .tcap, figcaption, th, .meta, .kpi { font-family: 'Inter', 'DejaVu Sans', sans-serif; }
h1 { font-size: 17pt; margin: 0 0 6pt; color: #5b1a1a; break-after: avoid; }
h2 { font-size: 13.5pt; margin: 18pt 0 6pt; color: #5b1a1a; break-after: avoid; }
h3 { font-size: 11.2pt; margin: 12pt 0 4pt; color: #333; break-after: avoid; }
p { margin: 0 0 7pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 8pt; padding-left: 18pt; } li { margin-bottom: 2pt; }
.cover { height: 245mm; display: flex; flex-direction: column; justify-content: center; break-after: page; }
.cover .kicker { font-family: 'Inter'; font-size: 10pt; letter-spacing: .12em; text-transform: uppercase; color: #a33b2c; }
.cover .title { font-size: 25pt; font-weight: 700; line-height: 1.18; margin: 10pt 0 14pt; color: #2a0f0f; }
.cover .sub { font-size: 13pt; color: #444; margin-bottom: 30pt; font-family: 'Inter'; }
.cover table.meta-t td { font-family: 'Inter'; font-size: 10.5pt; padding: 3pt 14pt 3pt 0; border: none; }
.cover table.meta-t td:first-child { color: #777; }
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.8pt; color: #444; margin-top: 4pt; text-align: left; line-height: 1.35; }
.tbl { margin: 8pt 0 12pt; break-inside: avoid; } .tbl.long { break-inside: auto; } tr { break-inside: avoid; }
.tcap { font-size: 8.8pt; color: #333; margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; }
th { background: #f3eceb; text-align: left; padding: 3.5pt 5pt; border-bottom: 1.2pt solid #8a3a30; font-weight: 600; }
td { padding: 3pt 5pt; border-bottom: .5pt solid #ddd; vertical-align: top; font-family: 'Inter', sans-serif; }
.box { background: #f7f3f2; border-radius: 6pt; padding: 8pt 11pt; margin: 8pt 0 10pt; break-inside: avoid; }
.box b.h { font-family: 'Inter'; color: #5b1a1a; }
.kpis { display: flex; gap: 8pt; margin: 8pt 0 12pt; }
.kpi { flex: 1; background: #f7f3f2; border-radius: 6pt; padding: 8pt; text-align: center; }
.kpi .v { font-size: 17pt; font-weight: 700; color: #8a2b20; } .kpi .l { font-size: 8pt; color: #555; }
.eq { text-align: center; margin: 6pt 0 8pt; font-family: 'Latin Modern Roman', serif; font-size: 11.5pt; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; background: #f2f2f2; padding: 0 2pt; border-radius: 2pt; }
pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 8pt; background: #f6f6f6; padding: 7pt 9pt; border-radius: 4pt; line-height: 1.35; white-space: pre-wrap; break-inside: avoid; }
.refs { font-size: 8.8pt; line-height: 1.38; padding-left: 20pt; } .refs li { margin-bottom: 3pt; text-align: left; }
.toc { font-family: 'Inter'; font-size: 10pt; } .toc li { margin-bottom: 3pt; }
.pb { break-before: page; }
.two { display: flex; gap: 12pt; } .two > * { flex: 1; }
.small { font-size: 9pt; color: #555; }
"""

PAPER_CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: 'Latin Modern Roman', 'LM Roman 10', serif; font-size: 10pt; line-height: 1.32; color: #000; }
.ptitle { font-size: 17pt; font-weight: bold; text-align: center; margin: 4pt 0 8pt; line-height: 1.2; }
.authors { text-align: center; font-size: 10.5pt; margin-bottom: 2pt; }
.affil { text-align: center; font-size: 9pt; font-style: italic; margin-bottom: 10pt; }
.abstract { margin: 0 18pt 10pt; font-size: 9.2pt; text-align: justify; }
.abstract b { font-style: normal; }
.kw { margin: 0 18pt 12pt; font-size: 9pt; }
.cols { column-count: 2; column-gap: 7mm; text-align: justify; }
h2 { font-size: 10.5pt; text-transform: uppercase; letter-spacing: .03em; text-align: center; margin: 10pt 0 4pt; break-after: avoid; font-weight: bold; }
h3 { font-size: 10pt; font-style: italic; font-weight: normal; margin: 7pt 0 3pt; break-after: avoid; }
p { margin: 0 0 4pt; text-indent: 1.2em; hyphens: auto; }
p.ni { text-indent: 0; }
figure { margin: 6pt 0 8pt; text-align: center; break-inside: avoid; }
figure.wide { column-span: all; }
figure img { max-width: 100%; }
figcaption { font-size: 8.3pt; text-align: justify; margin-top: 3pt; line-height: 1.25; }
.tbl { margin: 6pt 0 8pt; break-inside: avoid; }
.tbl.wide { column-span: all; }
.tcap { font-size: 8.3pt; text-align: center; margin-bottom: 3pt; font-variant: small-caps; }
table { border-collapse: collapse; width: 100%; font-size: 8.1pt; }
th { border-top: 1pt solid #000; border-bottom: .6pt solid #000; padding: 2pt 3pt; font-weight: bold; text-align: center; }
td { padding: 1.8pt 3pt; text-align: center; }
tbody tr:last-child td { border-bottom: 1pt solid #000; }
.eq { text-align: center; margin: 4pt 0 6pt; font-size: 10pt; }
.refs { font-size: 7.9pt; line-height: 1.25; padding-left: 16pt; } .refs li { margin-bottom: 1.5pt; text-align: left; }
ul { margin: 0 0 4pt; padding-left: 14pt; }
"""


def render_pdf(html, css, out_pdf, header_title="", page_numbers=True):
    from playwright.sync_api import sync_playwright
    doc = f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{html}</body></html>"
    tmp = out_pdf.replace(".pdf", ".html")
    with open(tmp, "w") as f:
        f.write(doc)
    footer = ('<div style="font-family:Inter,sans-serif;font-size:7.5pt;color:#888;width:100%;padding:0 20mm;'
              'display:flex;justify-content:space-between"><span>' + header_title +
              '</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>')
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page()
        pg.goto("file://" + tmp)
        pg.wait_for_timeout(400)
        pg.pdf(path=out_pdf, format="A4", print_background=True, prefer_css_page_size=True,
               display_header_footer=page_numbers, header_template="<div></div>", footer_template=footer)
        b.close()
    os.remove(tmp)
    print("wrote", out_pdf)


def cover(kicker, title, subtitle, extra_rows=()):
    rows = [("Student", AUTHOR), ("Supervisor", SUPERVISOR), ("Institution", UNIVERSITY), ("Course", COURSE)]
    rows += list(extra_rows)
    t = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
    return (f'<div class="cover"><div class="kicker">{kicker}</div><div class="title">{title}</div>'
            f'<div class="sub">{subtitle}</div><table class="meta-t">{t}</table></div>')
