#!/usr/bin/env bash
# Q5d embeddings on the GPU server, run next to the Q6 training (small batches, 4 workers):
#   bash research/scripts/cloud/server.sh run q5demb bash research/scripts/queue_q5d_embed.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venvs/torchvision/bin/python
echo "== $(date) SigLIP 2 image embeddings of U"
$PY research/scripts/13_embed.py --split U --model siglip2_base --workers 4 --batch-size 64 || echo "!! siglip2 failed"
echo "== $(date) DINOv2 crops of committee objects"
$PY research/scripts/14_embed_objects.py --split U --workers 4 --batch-images 32 || echo "!! object crops failed"
echo "== $(date) Q5d embeddings done"
ls -la research/outputs/embeddings
