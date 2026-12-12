#!/usr/bin/env bash
# Q2 on the GPU server (research/docs/PLAN.md section 6): the 3 COCO-pretrained committee members predict the whole
# unlabeled pool U (70,000 images), original view + horizontal flip (S_TTA variant). No labels are read.
#   bash research/scripts/cloud/server.sh run q2 bash research/scripts/queue_q2.sh
# Output: research/outputs/cache/<member>/U_<view>_q2.parquet ; one research/outputs/runs/<ts>_predict_... dir per call.
# Speeds measured in Q1 on V (A4000): C1 31 img/s, C2 203 img/s, C3 95 img/s -> ~2 h in total.
set -euo pipefail
cd "$(dirname "$0")/.."
for m in c2_yolox:yolox c3_dfine:dfine c1_frcnn:torchvision; do
    name="${m%%:*}"; venv="${m##*:}"
    for view in orig hflip; do
        out="research/outputs/cache/$name/U_${view}_q2.parquet"
        if [ -f "$out" ]; then echo "== skip $out (exists)"; continue; fi
        echo "== $(date) Q2: $name U $view"
        ".venvs/$venv/bin/python" research/scripts/11_predict.py --model "configs/models/$name.yaml" --checkpoint coco \
            --split U --view "$view" --workers 8 --tag q2
    done
done
echo "== $(date) Q2 done"
du -sh research/outputs/cache/*/U_*_q2.parquet
