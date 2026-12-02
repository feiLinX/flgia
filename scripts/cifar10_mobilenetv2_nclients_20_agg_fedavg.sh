#!/usr/bin/env bash
# CIFAR-10 | model=MobileNetV2 | nclients=20 | nrounds=100 | aggregation=fedavg
# Basic FL training test (no attack, no defense)
set -euo pipefail

PYTHON="${PYTHON:-python}"
SCRIPT="$(dirname "$0")/../main.py"

"$PYTHON" "$SCRIPT" \
    --dataset cifar10 \
    --model mobilenetv2 \
    --lr 5e-4 \
    --wd 1e-5 \
    --aggregation fedavg \
    --nclients 20 \
    --nrounds 100 \
    --epochs 5 \
    --log_file_name cifar10_mobilenetv2_nclients_20_agg_fedavg \
    "$@"
