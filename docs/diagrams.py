"""Render the pipeline and application-architecture diagrams to PNG (HTML + Playwright)."""
from docs.common import R

CSS = """
body{margin:0;font-family:Inter,sans-serif;background:#fff}
.wrap{padding:22px 26px;display:inline-block}
.row{display:flex;align-items:stretch;gap:0}
.box{border-radius:10px;padding:10px 12px;min-width:120px;background:#f6f0ee;color:#2a0f0f;font-size:13px;line-height:1.35}
.box b{display:block;font-size:14px;margin-bottom:3px;color:#5b1a1a}
.dark{background:#4a1414;color:#fff}.dark b{color:#f2a65a}
.acc{background:#fbede3}
.arrow{display:flex;align-items:center;padding:0 8px;color:#8a2b20;font-size:22px;font-weight:700}
.col{display:flex;flex-direction:column;gap:8px}
.m{border-radius:8px;padding:6px 10px;color:#fff;font-weight:600;font-size:13px}
.lbl{font-size:11px;color:#777;text-transform:uppercase;letter-spacing:.08em;margin:0 0 6px 2px}
"""

PIPELINE = """
<div class="wrap"><div class="row">
<div class="box dark"><b>APTOS 2019</b>3,662 fundus images<br>5 ICDR grades<br>17 resolutions</div>
<div class="arrow">&rarr;</div>
<div class="box"><b>Preprocess</b>mask &gt; 10<br>crop + pad square<br>resize 256 / 224</div>
<div class="arrow">&rarr;</div>
<div class="box"><b>Leakage-safe split</b>pHash + vessel corr.<br>132 duplicate groups<br>stratified group 70/15/15</div>
<div class="arrow">&rarr;</div>
<div class="col"><div class="lbl">same protocol</div>
<div class="m" style="background:#2a6fdb">ResNet50</div><div class="m" style="background:#e07b28">EfficientNet-B0</div><div class="m" style="background:#2e9e6a">ViT-B/16</div></div>
<div class="arrow">&rarr;</div>
<div class="box"><b>Evaluate (test)</b>macro P/R/F1, QWK<br>ROC / PR-AUC<br>params, latency</div>
<div class="arrow">&rarr;</div>
<div class="box acc"><b>Explain + deploy</b>Grad-CAM analysis<br>Gradio application</div>
</div></div>
"""

APP = """
<div class="wrap"><div class="row">
<div class="col"><div class="lbl">User interface (Gradio)</div>
<div class="box acc"><b>Input</b>upload image or<br>pick sample; choose model</div>
<div class="box acc"><b>Output</b>probabilities per grade<br>referable-DR probability<br>Grad-CAM overlay, latency</div></div>
<div class="arrow">&harr;</div>
<div class="col"><div class="lbl">app/app.py</div>
<div class="box"><b>1. Validate</b>size, darkness, uniform colour,<br>fundus colour profile &rarr; error / warning</div>
<div class="box"><b>2. Preprocess</b>crop_and_square (same code as training),<br>resize 224, normalise</div>
<div class="box"><b>3. Predict + explain</b>forward pass &rarr; softmax;<br>backward of top class &rarr; Grad-CAM</div></div>
<div class="arrow">&harr;</div>
<div class="col"><div class="lbl">model layer</div>
<div class="box dark"><b>load_checkpoint()</b>timm architecture<br>+ ImageNet trunk weights<br>+ fine-tuned tail (.pt)<br>cached in memory</div>
<div class="box"><b>checkpoints/</b>*_partial.pt (CPU)<br>*_full.pt (GPU, preferred)</div></div>
</div></div>
"""


def render(html, out):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(device_scale_factor=2)
        pg.set_content(f"<html><head><style>{CSS}</style></head><body>{html}</body></html>")
        pg.locator(".wrap").screenshot(path=out)
        b.close()
    print("wrote", out)


if __name__ == "__main__":
    render(PIPELINE, R("results/figures/pipeline_diagram.png"))
    render(APP, R("results/figures/app_architecture.png"))
