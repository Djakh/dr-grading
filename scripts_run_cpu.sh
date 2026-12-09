#!/usr/bin/env bash
# Reproduces the CPU partial fine-tuning experiments reported in the paper.
set -e
for m in efficientnet_b0 resnet50 vit_b16; do
  python -m src.cache_features --model $m --views 3
  python -m src.train --config configs/$m.json --mode partial
done
python -m src.evaluate --models resnet50 efficientnet_b0 vit_b16 --mode partial
