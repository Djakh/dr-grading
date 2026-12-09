"""Model factory and trunk/tail decomposition used for partial fine-tuning.

All three backbones are ImageNet-pretrained timm models with a new 5-way head.
For CPU-friendly *partial fine-tuning* every network is split into

    trunk  (frozen, early layers)   ->   tail  (trainable, last stage + classifier)

so that trunk activations can be cached once and the tail trained for many epochs.
On a GPU the same models can instead be fine-tuned end-to-end (``--mode full``).

  ResNet50        trunk = stem..layer3          tail = layer4 + pool + fc
  EfficientNet-B0 trunk = stem..blocks[4]       tail = blocks[5:6] + conv_head + pool + fc
  ViT-B/16        trunk = embed..blocks[0:11]   tail = blocks[11] + norm + head
"""
import timm
import torch
import torch.nn as nn

from src.common import MODEL_SPECS, NUM_CLASSES

TAIL_PREFIXES = {
    "resnet50": ("layer4.", "fc."),
    "efficientnet_b0": ("blocks.5.", "blocks.6.", "conv_head.", "bn2.", "classifier."),
    "vit_b16": ("blocks.11.", "norm.", "fc_norm.", "head."),
}


def build_model(key: str, pretrained: bool = True, drop_rate: float = 0.2) -> nn.Module:
    timm_name = MODEL_SPECS[key][0]
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=NUM_CLASSES, drop_rate=drop_rate)


def data_config(model):
    """Normalisation constants expected by the pretrained weights."""
    cfg = timm.data.resolve_data_config({}, model=model)
    return cfg["mean"], cfg["std"]


@torch.no_grad()
def forward_trunk(model, key, x):
    if key == "resnet50":
        x = model.act1(model.bn1(model.conv1(x)))
        x = model.maxpool(x)
        x = model.layer3(model.layer2(model.layer1(x)))
        return x
    if key == "efficientnet_b0":
        x = model.bn1(model.conv_stem(x))
        for b in model.blocks[:5]:
            x = b(x)
        return x
    if key == "vit_b16":
        x = model.patch_embed(x)
        x = model._pos_embed(x)
        x = model.patch_drop(x)
        x = model.norm_pre(x)
        for b in model.blocks[:11]:
            x = b(x)
        return x
    raise KeyError(key)


def forward_tail(model, key, f):
    if key == "resnet50":
        return model.forward_head(model.layer4(f))
    if key == "efficientnet_b0":
        for b in model.blocks[5:]:
            f = b(f)
        f = model.bn2(model.conv_head(f))
        return model.forward_head(f)
    if key == "vit_b16":
        f = model.blocks[11](f)
        f = model.norm(f)
        return model.forward_head(f)
    raise KeyError(key)


def is_tail_param(key, name):
    return name.startswith(TAIL_PREFIXES[key])


def freeze_trunk(model, key):
    for n, p in model.named_parameters():
        p.requires_grad = is_tail_param(key, n)
    return [p for p in model.parameters() if p.requires_grad]


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def tail_state_dict(model, key):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if is_tail_param(key, k)}


def load_checkpoint(path, map_location="cpu"):
    """Rebuild a trained model from a checkpoint.

    A *partial* checkpoint stores only the fine-tuned tail; the frozen trunk is
    restored from the public ImageNet weights (downloaded automatically by timm).
    A *full* checkpoint (GPU end-to-end training) stores every weight.
    """
    ck = torch.load(path, map_location=map_location, weights_only=False)
    key = ck["model_key"]
    partial = ck.get("partial", True)
    model = build_model(key, pretrained=partial)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=not partial)
    if partial:
        bad = [m for m in missing if is_tail_param(key, m)]
        assert not bad and not unexpected, f"checkpoint mismatch: {bad[:5]} {unexpected[:5]}"
    model.eval()
    return model, ck
