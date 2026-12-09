"""Train one model.

Two modes share the same loss, optimiser, schedule, split and metrics:

  --mode partial  (default, CPU-friendly) trains only the tail on cached trunk
                  activations produced by ``src.cache_features``.
  --mode full     end-to-end fine-tuning of every layer from images (GPU).

Usage:
    python -m src.train --config configs/resnet50.json
    python -m src.train --config configs/resnet50.json --mode full --device cuda --epochs 20
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common import NUM_CLASSES, seed_everything
from src.data import CachedFeatureDataset, FundusDataset, eval_transform, load_split, train_transform
from src.metrics import compute_metrics
from src.models import (build_model, count_params, data_config, forward_tail, freeze_trunk,
                        tail_state_dict)


def class_weights(labels, power=0.5):
    """w_c proportional to n_c^-power, rescaled so that the expected weight is 1."""
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
    w = counts ** (-power)
    w = w / (w * counts).sum() * counts.sum()
    return torch.tensor(w, dtype=torch.float32)


def cosine_with_warmup(opt, warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * p))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def run_epoch(model, key, loader, criterion, device, partial, opt=None, sched=None, scaler=None):
    train = opt is not None
    model.train(train)
    amp = device.startswith("cuda")
    tot, n, probs, ys = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = forward_tail(model, key, x) if partial else model(x)
            loss = criterion(logits.float(), y)
        if train:
            opt.zero_grad(set_to_none=True)
            if scaler is not None and amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
        tot += loss.item() * len(y)
        n += len(y)
        probs.append(torch.softmax(logits.detach().float(), 1).cpu().numpy())
        ys.append(y.cpu().numpy())
    probs, ys = np.concatenate(probs), np.concatenate(ys)
    m = compute_metrics(ys, probs)
    return tot / n, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["partial", "full"], default="partial")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--img_dir", default="data/processed/images_256")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    if args.epochs:
        cfg["epochs"] = args.epochs
    key = cfg["model"]
    partial = args.mode == "partial"
    seed_everything(cfg["seed"])
    if args.device == "cpu":
        torch.set_num_threads(os.cpu_count())

    model = build_model(key, drop_rate=cfg["drop_rate"])
    if partial:
        params = freeze_trunk(model, key)
    else:
        params = list(model.parameters())
    model.to(args.device)
    total_p, train_p = count_params(model)

    if partial:
        cdir = os.path.join(args.cache, key)
        tr_f = np.load(os.path.join(cdir, "train.npy"), mmap_mode="r")
        va_f = np.load(os.path.join(cdir, "val.npy"), mmap_mode="r")
        tr_y = np.load(os.path.join(cdir, "train_labels.npy"))
        va_y = np.load(os.path.join(cdir, "val_labels.npy"))
        tr_ds = CachedFeatureDataset(tr_f, tr_y, random_view=True)
        va_ds = CachedFeatureDataset(va_f, va_y, random_view=False)
        nw = 0
    else:
        mean, std = data_config(model)
        tr_df, va_df = load_split(args.splits, "train"), load_split(args.splits, "val")
        tr_y = tr_df.diagnosis.values
        tr_ds = FundusDataset(tr_df, args.img_dir, train_transform(mean, std))
        va_ds = FundusDataset(va_df, args.img_dir, eval_transform(mean, std))
        nw = min(4, os.cpu_count())
    pin = args.device.startswith("cuda")
    tr_dl = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=nw, drop_last=True, pin_memory=pin)
    va_dl = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=nw, pin_memory=pin)

    w = class_weights(tr_y, cfg["class_weight_power"]).to(args.device)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg["label_smoothing"])
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(tr_dl)
    sched = cosine_with_warmup(opt, cfg["warmup_epochs"] * len(tr_dl), steps)
    scaler = torch.amp.GradScaler("cuda") if args.device.startswith("cuda") else None

    tag = f"{key}_{args.mode}"
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    hist, best, best_ep = [], -1, -1
    t0 = time.time()
    print(f"{tag}: {total_p / 1e6:.2f}M params, {train_p / 1e6:.2f}M trainable, class weights {w.cpu().numpy().round(3)}")
    for ep in range(1, cfg["epochs"] + 1):
        te = time.time()
        tl, tm = run_epoch(model, key, tr_dl, criterion, args.device, partial, opt, sched, scaler)
        vl, vm = run_epoch(model, key, va_dl, criterion, args.device, partial)
        rec = {"epoch": ep, "train_loss": tl, "val_loss": vl,
               "train_acc": tm["accuracy"], "val_acc": vm["accuracy"],
               "train_macro_f1": tm["macro_f1"], "val_macro_f1": vm["macro_f1"],
               "val_qwk": vm["qwk"], "lr": sched.get_last_lr()[0], "epoch_seconds": time.time() - te}
        hist.append(rec)
        flag = ""
        if vm["macro_f1"] > best:
            best, best_ep, flag = vm["macro_f1"], ep, " *"
            sd = tail_state_dict(model, key) if partial else {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save({"model_key": key, "partial": partial, "state_dict": sd, "config": cfg,
                        "epoch": ep, "val_metrics": vm}, os.path.join(args.out, f"{tag}.pt"))
        print(f"ep {ep:02d} train_loss {tl:.4f} val_loss {vl:.4f} val_acc {vm['accuracy']:.4f} "
              f"val_mF1 {vm['macro_f1']:.4f} val_QWK {vm['qwk']:.4f} ({rec['epoch_seconds']:.0f}s){flag}", flush=True)
        json.dump({"config": cfg, "mode": args.mode, "history": hist, "best_epoch": best_ep,
                   "best_val_macro_f1": best, "params_total": total_p, "params_trainable": train_p,
                   "train_seconds": time.time() - t0, "device": args.device},
                  open(f"results/metrics/history_{tag}.json", "w"), indent=2)
    print(f"done. best val macro-F1 {best:.4f} at epoch {best_ep}")


if __name__ == "__main__":
    main()
