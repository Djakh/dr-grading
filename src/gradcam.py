"""Grad-CAM for CNNs and Vision Transformers (Selvaraju et al., ICCV 2017).

CNNs: the target layer is the last convolutional feature map (7x7).
ViT : the target is the LayerNorm in front of the last block's attention
      (``blocks[-1].norm1``); patch tokens are reshaped to a 14x14 grid. The
      output of the last block cannot be used because the classifier reads
      only the [CLS] token, so patch-token gradients there are zero.
"""
import cv2
import numpy as np
import torch


def target_layer(model, key):
    if key == "resnet50":
        return model.layer4
    if key == "efficientnet_b0":
        return model.bn2
    if key == "vit_b16":
        return model.blocks[-1].norm1
    raise KeyError(key)


class GradCAM:
    def __init__(self, model, key):
        self.model, self.key = model, key
        self.acts = None
        self.grads = None
        layer = target_layer(model, key)
        self.h = layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def remove(self):
        self.h.remove()

    def __call__(self, x, class_idx=None):
        """x: (1,3,H,W) normalised tensor. Returns (cam[H,W] in 0..1, probs[5])."""
        self.model.eval()
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            probs = torch.softmax(logits, 1)[0].detach().cpu().numpy()
            c = int(probs.argmax()) if class_idx is None else class_idx
            self.model.zero_grad(set_to_none=True)
            logits[0, c].backward()
        A, G = self.acts.detach(), self.grads.detach()
        if self.key == "vit_b16":  # (1, 1+196, D) -> (1, D, 14, 14)
            A, G = A[:, 1:], G[:, 1:]
            s = int(round(A.shape[1] ** 0.5))
            A = A.reshape(1, s, s, -1).permute(0, 3, 1, 2)
            G = G.reshape(1, s, s, -1).permute(0, 3, 1, 2)
        w = G.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * A).sum(1))[0].cpu().numpy()
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]), interpolation=cv2.INTER_CUBIC)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam, probs


def overlay(rgb_uint8, cam, alpha=0.45):
    """Blend a JET heat-map on top of an RGB image (both HxW)."""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * rgb_uint8 + alpha * heat)
