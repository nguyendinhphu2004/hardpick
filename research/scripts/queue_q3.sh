#!/usr/bin/env bash
# Q3 on the GPU server: waits for Q2 (committee caches on U) and the DINOv2 embeddings of U, then
#   1. scores U (research/scripts/20_score.py)   2. builds and LOCKS every selection list (research/scripts/30_select.py)
#   bash research/scripts/cloud/server.sh run q3 bash research/scripts/queue_q3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== $(date) Q3: waiting for Q2 and the U embeddings"
until grep -q "Q2 done" research/outputs/console/q2.log 2>/dev/null && [ -f research/outputs/embeddings/U_dinov2_vits14.npy.ids.txt ]; do
    sleep 60
done
echo "== $(date) Q3: score U"
.venvs/core/bin/python research/scripts/20_score.py --split U --tag q2 --out-tag q3 --workers 14
echo "== $(date) Q3: select + lock"
.venvs/torchvision/bin/python research/scripts/30_select.py --split U --scores q3
echo "== $(date) Q3 done"
