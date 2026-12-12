#!/usr/bin/env bash
# Q5d exploratory training (preregistration amendment 2026-12-09): 4 locked lists x train seeds {0, 1}, exactly the Q5
# config and protocol (ds_rfdetr_m, best EMA on V, T evaluated once). Waits for Q6 to finish first.
#   bash research/scripts/cloud/server.sh run q5d bash research/scripts/queue_q5d.sh
# Order: seed 0 of all four, then seed 1. Each list's SHA-256 is checked against manifest.json before training.
# Per run: up to 2 attempts with faulthandler, then the E9 fallback (eval_backend=faster_coco_eval) once.
# Idempotent: done markers in research/outputs/q5d_done/.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venvs/rfdetr/bin/python
CFG=configs/models/ds_rfdetr_m.yaml
SEL=research/data/splits/selections
mkdir -p research/outputs/q5d_done

echo "== $(date) Q5d: waiting for Q6"
until grep -aq "Q6 done" research/outputs/console/q6.log 2>/dev/null; do sleep 120; done

for list in obj-cmt_10000 cmt-n_10000 div-cmt-h_10000 div-cmt-s_10000; do
    want=$($PY -c "import json;print(json.load(open('$SEL/manifest.json'))['lists']['$list']['sha256'])")
    have=$(sha256sum "$SEL/$list.txt" | cut -d' ' -f1)
    [ "$want" = "$have" ] || { echo "!! SHA mismatch for $list, stopping"; exit 1; }
done
echo "== all 4 lists match manifest.json"

for item in obj-cmt_10000:0:obj-cmt-s0 cmt-n_10000:0:cmt-n-s0 div-cmt-h_10000:0:div-cmt-h-s0 div-cmt-s_10000:0:div-cmt-s-s0 \
            obj-cmt_10000:1:obj-cmt-s1 cmt-n_10000:1:cmt-n-s1 div-cmt-h_10000:1:div-cmt-h-s1 div-cmt-s_10000:1:div-cmt-s-s1; do
    list="${item%%:*}"; rest="${item#*:}"; seed="${rest%%:*}"; name="${rest#*:}"
    if [ -f "research/outputs/q5d_done/$name" ]; then echo "== skip $name (done)"; continue; fi
    ok=0
    for attempt in 1 2 3; do
        extra=()
        if [ $attempt -eq 3 ]; then extra=(--set train.eval_backend=faster_coco_eval); echo "== E9 fallback for $name"; fi
        echo "== $(date) Q5d train: $name (list $list, train seed $seed, attempt $attempt)"
        if PYTHONFAULTHANDLER=1 $PY research/scripts/10_train.py --model "$CFG" --train U --train-list "$SEL/$list.txt" \
                --val V --eval --set train.seed=$seed "${extra[@]}" --tag "q5d-$name"; then
            ok=1; break
        fi
        echo "!! train failed for $name (attempt $attempt)"
    done
    [ $ok -eq 1 ] || { echo "!! giving up on $name"; continue; }
    ck="$(ls -td research/outputs/models/ds_rfdetr_m/*"${list}-q5d-${name}"*/ | head -1 | sed 's#/$##;s#$#/checkpoint_best_ema.pth#')"
    echo "== $(date) T eval: $name ($ck)"
    if $PY research/scripts/11_predict.py --model "$CFG" --checkpoint "$ck" --split T --eval --workers 8 --tag "q5d-$name"; then
        echo "$ck" > "research/outputs/q5d_done/$name"
    else
        echo "!! T eval failed for $name"
    fi
    rm -f research/outputs/models/ds_rfdetr_m/*"${list}-q5d-${name}"*/checkpoint_[0-9]*.ckpt
done
echo "== $(date) Q5d done"
ls research/outputs/q5d_done
