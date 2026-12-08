#!/usr/bin/env bash
# Q4 pilot on the GPU server (docs/PLAN.md section 6): downstream RF-DETR-M on the locked RND-s0@10k list,
# 20 epochs (lr drop x0.1 after 15), COCO eval on V after EVERY epoch (rfdetr's validation) -> the V curve
# decides the final number of epochs for all runs (decisions.md). T is NOT evaluated here.
#   bash scripts/cloud/server.sh run q4 bash scripts/queue_q4.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== $(date) Q4 pilot: ds_rfdetr_m on rnd-s0_10000"
.venvs/rfdetr/bin/python scripts/10_train.py --model configs/models/ds_rfdetr_m.yaml --train U \
    --train-list data/splits/selections/rnd-s0_10000.txt --val V --eval --tag q4pilot
echo "== $(date) Q4 done"
