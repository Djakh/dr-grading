"""Shared constants and helpers for the diabetic retinopathy grading project."""
import os
import random
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
NUM_CLASSES = 5
CACHE_SIZE = 256   # side length of the cached, cropped fundus image
INPUT_SIZE = 224   # network input resolution

MODEL_SPECS = {
    # key: (timm name, human name)
    "resnet50": ("resnet50.tv2_in1k", "ResNet50"),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k", "EfficientNet-B0"),
    "vit_b16": ("vit_base_patch16_224.augreg2_in21k_ft_in1k", "ViT-B/16"),
}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def fundus_mask(img_bgr: np.ndarray, thresh: int = 10) -> np.ndarray:
    """Binary mask of the illuminated retinal disc (excludes the black camera border)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray > thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask


def crop_and_square(img_bgr: np.ndarray, size: int = CACHE_SIZE, thresh: int = 10) -> np.ndarray:
    """Crop the black border around the fundus, pad to a square and resize.

    Works for full-circle fundus images and for images whose top/bottom of the
    circle was already cut off by the camera (common in APTOS).
    """
    mask = fundus_mask(img_bgr, thresh)
    ys, xs = np.where(mask > 0)
    if len(xs) < 100:  # nearly black image: fall back to the full frame
        crop = img_bgr
    else:
        crop = img_bgr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side, 3), dtype=crop.dtype)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def validate_fundus(img_rgb: np.ndarray):
    """Heuristic sanity check used by the demo app. Returns (ok, message)."""
    if img_rgb is None:
        return False, "No image was provided."
    if img_rgb.ndim != 3 or img_rgb.shape[2] not in (3, 4):
        return False, "Expected a colour (RGB) fundus photograph."
    h, w = img_rgb.shape[:2]
    if min(h, w) < 128:
        return False, f"Image is too small ({w}x{h}); at least 128 px per side is required."
    bgr = cv2.cvtColor(img_rgb[:, :, :3], cv2.COLOR_RGB2BGR)
    mask = fundus_mask(bgr)
    frac = mask.mean()
    border = np.concatenate([mask[:, : w // 20].ravel(), mask[:, -w // 20:].ravel()]).mean()
    r, g, b = [img_rgb[:, :, i][mask > 0].mean() if mask.any() else 0 for i in range(3)]
    warnings = []
    if frac < 0.2:
        return False, "Image is almost completely dark - it does not look like a fundus photograph."
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if gray[mask > 0].std() < 3:
        return False, "Image has no visible structure (uniform colour) - please upload a fundus photograph."
    if border > 0.9 and frac > 0.97:
        warnings.append("no dark camera border detected")
    if not (r > g and r > b):
        warnings.append("colour profile is not typical of a fundus image (red channel should dominate)")
    if warnings:
        return True, "Warning: " + "; ".join(warnings) + ". The prediction may be unreliable."
    return True, "Input looks like a retinal fundus photograph."
