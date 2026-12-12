#!/usr/bin/env bash
# Q0 + Q1 on the GPU server (research/docs/PLAN.md section 6), run inside tmux by:
#   bash research/scripts/cloud/server.sh run q1 bash research/scripts/queue_q1.sh
# 1. v2 splits U / V / T + COCO files   2. unit tests   3. zero-shot of each committee member on V
#    (COCO weights, no finetune): mAP over 10 classes and over the 8 mapped classes, speed, VRAM.
# Every step writes its own research/outputs/runs/<ts>_... dir; this queue only prints progress.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== $(date) Q0: splits"
.venvs/core/bin/python research/scripts/04_make_splits.py
echo "== $(date) Q0: unit tests"
.venvs/core/bin/python -m pytest -q
for m in c1_frcnn:torchvision c2_yolox:yolox c3_dfine:dfine; do
    name="${m%%:*}"; venv="${m##*:}"
    echo "== $(date) Q1: zero-shot $name on V"
    ".venvs/$venv/bin/python" research/scripts/11_predict.py --model "configs/models/$name.yaml" --checkpoint coco \
        --split V --eval --workers 6 --tag q1
done
echo "== $(date) Q1 done"
tail -n 4 research/outputs/runs/index.csv
