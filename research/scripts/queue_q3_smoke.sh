#!/usr/bin/env bash
# Smoke test of the Q3 chain on V (no effect on U): score V from the Q1 caches, embed V, select with B = 200.
#   bash research/scripts/cloud/server.sh run q3-smoke bash research/scripts/queue_q3_smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."
.venvs/core/bin/python research/scripts/20_score.py --split V --tag q1 --out-tag smoke --workers 8
.venvs/torchvision/bin/python research/scripts/13_embed.py --split V
.venvs/torchvision/bin/python research/scripts/30_select.py --split V --scores smoke --budgets 100 200 --out selections_smoke
echo "== smoke ok"
