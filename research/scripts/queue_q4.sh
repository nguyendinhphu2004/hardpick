#!/usr/bin/env bash
# Q4 pilot on the GPU server (research/docs/PLAN.md section 6): downstream RF-DETR-M on the locked RND-s0@10k list,
# 20 epochs (lr drop x0.1 after 15), COCO eval on V after EVERY epoch (rfdetr's validation) -> the V curve
# decides the final number of epochs for all runs (decisions.md). T is NOT evaluated here.
#   bash research/scripts/cloud/server.sh run q4 bash research/scripts/queue_q4.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== $(date) Q4 pilot: ds_rfdetr_m on rnd-s0_10000"
.venvs/rfdetr/bin/python research/scripts/10_train.py --model configs/models/ds_rfdetr_m.yaml --train U \
    --train-list research/data/splits/selections/rnd-s0_10000.txt --val V --eval --tag q4pilot
echo "== $(date) Q4 done"
