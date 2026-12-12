#!/usr/bin/env bash
# Q5 analysis on the server: pack every run's T evaluation in parallel (6 at a time), then the paired bootstrap.
#   bash research/scripts/cloud/server.sh run q5boot bash research/scripts/queue_q5boot.sh
set -euo pipefail
PY=.venvs/torchvision/bin/python
RUNS="rnd-s0 rnd-s1 rnd-s2 rnd-isobox cmt-div-s0 cmt-div-s1 cmt cnt ent div div-cmt-s0 div-cmt-s1"
echo "== $(date -u) packing (pycocotools evaluate) in parallel"
printf '%s\n' $RUNS | xargs -P 6 -I{} $PY research/scripts/40_bootstrap.py --boots 0 --runs {}
echo "== $(date -u) paired bootstrap B=1000"
$PY research/scripts/40_bootstrap.py --boots 1000
echo "== $(date -u) tables"
.venvs/core/bin/python research/scripts/41_q5_tables.py
echo "== $(date -u) Q5 analysis done"
