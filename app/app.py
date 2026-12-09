"""Gradio demo: diabetic retinopathy grading with Grad-CAM explanations.

Run from the repository root:
    python app/app.py            # http://127.0.0.1:7860
    python app/app.py --share    # temporary public link
"""
import argparse
import glob
import os
import sys
import time
import traceback

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import CACHE_SIZE, CLASS_NAMES, MODEL_SPECS, ROOT, crop_and_square, validate_fundus  # noqa: E402
from src.data import eval_transform  # noqa: E402
from src.gradcam import GradCAM, overlay  # noqa: E402
from src.models import data_config, load_checkpoint  # noqa: E402

CKPT_DIR = os.path.join(ROOT, "checkpoints")
EXAMPLES_DIR = os.path.join(ROOT, "app", "examples")
DISPLAY = {MODEL_SPECS[k][1]: k for k in MODEL_SPECS}
_cache = {}


def available_checkpoints():
    found = {}
    for k in MODEL_SPECS:
        for mode in ["full", "partial"]:  # prefer GPU fully fine-tuned weights if present
            p = os.path.join(CKPT_DIR, f"{k}_{mode}.pt")
            if os.path.exists(p):
                found[MODEL_SPECS[k][1]] = p
                break
    return found


def get_model(display_name):
    ckpts = available_checkpoints()
    if display_name not in ckpts:
        raise gr.Error(f"No checkpoint found for {display_name}. Put '<model>_partial.pt' or '<model>_full.pt' "
                       f"in the checkpoints/ folder (see README).")
    path = ckpts[display_name]
    if path not in _cache:
        model, ck = load_checkpoint(path)
        key = ck["model_key"]
        _cache[path] = (model, key, GradCAM(model, key), eval_transform(*data_config(model)), ck)
    return _cache[path]


def preprocess(img):
    """numpy RGB (any size) -> cropped 256x256 RGB PIL image (same as training)."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img[:, :, :3]
    sq = crop_and_square(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), CACHE_SIZE)
    return Image.fromarray(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB))


def predict(img, model_name):
    try:
        ok, msg = validate_fundus(img)
        if not ok:
            raise gr.Error(msg)
        model, key, cam, tf, ck = get_model(model_name)
        pil = preprocess(img)
        x = tf(pil).unsqueeze(0)
        t = time.perf_counter()
        heat, probs = cam(x)
        ms = (time.perf_counter() - t) * 1000
        rgb = np.array(pil.resize((224, 224)))
        pred = int(probs.argmax())
        referable = probs[2:].sum()
        info = (f"**Prediction:** {CLASS_NAMES[pred]} (confidence {probs[pred]:.1%})  \n"
                f"**Referable DR probability (Moderate or worse):** {referable:.1%}  \n"
                f"**Model:** {model_name} ({'end-to-end' if not ck.get('partial', True) else 'partial'} "
                f"fine-tuning, best epoch {ck['epoch']}) · inference + Grad-CAM {ms:.0f} ms on "
                f"{'GPU' if next(model.parameters()).is_cuda else 'CPU'}  \n"
                f"**Input check:** {msg}  \n\n"
                "_Research prototype - not a medical device. Grad-CAM highlights regions that increased the "
                "predicted class score; it is not a lesion segmentation._")
        return {CLASS_NAMES[i]: float(probs[i]) for i in range(5)}, overlay(rgb, heat), rgb, info
    except gr.Error:
        raise
    except Exception as e:  # unexpected runtime problems are reported, not crashed on
        traceback.print_exc()
        raise gr.Error(f"Could not process this image: {type(e).__name__}: {e}")


def compare_all(img):
    ok, msg = validate_fundus(img)
    if not ok:
        raise gr.Error(msg)
    rows, cams = [], []
    pil = preprocess(img)
    rgb = np.array(pil.resize((224, 224)))
    for name in available_checkpoints():
        model, key, cam, tf, ck = get_model(name)
        t = time.perf_counter()
        heat, probs = cam(tf(pil).unsqueeze(0))
        ms = (time.perf_counter() - t) * 1000
        p = int(probs.argmax())
        rows.append([name, CLASS_NAMES[p], f"{probs[p]:.1%}"] + [f"{v:.3f}" for v in probs] + [f"{ms:.0f}"])
        cams.append((overlay(rgb, heat), f"{name}: {CLASS_NAMES[p]} ({probs[p]:.0%})"))
    df = pd.DataFrame(rows, columns=["Model", "Prediction", "Confidence"] + CLASS_NAMES + ["ms"])
    return df, cams


def build_ui():
    names = list(available_checkpoints()) or [MODEL_SPECS[k][1] for k in MODEL_SPECS]
    default = "EfficientNet-B0" if "EfficientNet-B0" in names else names[0]
    examples = sorted(glob.glob(os.path.join(EXAMPLES_DIR, "*.png")) + glob.glob(os.path.join(EXAMPLES_DIR, "*.jpg")))
    with gr.Blocks(title="Diabetic Retinopathy Grading") as demo:
        gr.Markdown("# Diabetic Retinopathy Grading from Fundus Photographs\n"
                    "Upload a retinal fundus image (or pick a sample). The image is border-cropped, resized to "
                    "224x224 and graded on the 5-level ICDR scale: No DR, Mild, Moderate, Severe, Proliferative DR.")
        with gr.Tab("Single model"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(type="numpy", label="Fundus image", height=320)
                    model_dd = gr.Dropdown(names, value=default, label="Model")
                    btn = gr.Button("Grade image", variant="primary")
                    if examples:
                        gr.Examples(examples, inputs=inp, label="Sample test images")
                with gr.Column(scale=1):
                    lbl = gr.Label(num_top_classes=5, label="Class probabilities")
                    info = gr.Markdown()
            with gr.Row():
                pre = gr.Image(label="Preprocessed input (224x224)", height=300)
                cam = gr.Image(label="Grad-CAM heat-map", height=300)
            btn.click(predict, [inp, model_dd], [lbl, cam, pre, info])
        with gr.Tab("Compare all models"):
            with gr.Row():
                inp2 = gr.Image(type="numpy", label="Fundus image", height=300)
                gal = gr.Gallery(label="Grad-CAM per model", columns=3, height=300)
            btn2 = gr.Button("Run all models", variant="primary")
            table = gr.Dataframe(label="Predictions")
            if examples:
                gr.Examples(examples, inputs=inp2, label="Sample test images")
            btn2.click(compare_all, inp2, [table, gal])
        gr.Markdown("Models: ResNet50, EfficientNet-B0 and ViT-B/16 fine-tuned on APTOS 2019. "
                    "See the README and the report for metrics and limitations.")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    build_ui().launch(share=a.share, server_port=a.port)
