#!/usr/bin/env bash
# Q6 budget curve (research/docs/PLAN.md sections 6-7, preregistration H4): RND-s0 and CMT-DIV at 5k and 2.5k images, train
# seed 0, exactly the Q5 config and protocol (ds_rfdetr_m, 20 epochs / lr drop 15, best EMA on V, T evaluated once).
#   bash research/scripts/cloud/server.sh run q6 bash research/scripts/queue_q6.sh
# Order: 5k before 2.5k (PLAN section 7 cuts 2.5k first if time runs out).
# Each run: up to 2 attempts with faulthandler; if both fail, the E9 fallback (eval_backend=faster_coco_eval) once.
# Idempotent: runs with a done marker in outputs/q6_done/ are skipped, so the queue can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venvs/rfdetr/bin/python
CFG=configs/models/ds_rfdetr_m.yaml
mkdir -p research/outputs/q6_done

for item in rnd-s0_5000:0:rnd-s0-5k cmt-div_5000:0:cmt-div-5k rnd-s0_2500:0:rnd-s0-2k5 cmt-div_2500:0:cmt-div-2k5; do
    list="${item%%:*}"; rest="${item#*:}"; seed="${rest%%:*}"; name="${rest#*:}"
    if [ -f "outputs/q6_done/$name" ]; then echo "== skip $name (done)"; continue; fi
    ok=0
    for attempt in 1 2 3; do
        extra=()
        if [ $attempt -eq 3 ]; then extra=(--set train.eval_backend=faster_coco_eval); echo "== E9 fallback for $name"; fi
        echo "== $(date) Q6 train: $name (list $list, train seed $seed, attempt $attempt)"
        if PYTHONFAULTHANDLER=1 $PY research/scripts/10_train.py --model "$CFG" --train U --train-list "research/data/splits/selections/$list.txt" \
                --val V --eval --set train.seed=$seed "${extra[@]}" --tag "q6-$name"; then
            ok=1; break
        fi
        echo "!! train failed for $name (attempt $attempt)"
    done
    [ $ok -eq 1 ] || { echo "!! giving up on $name"; continue; }
    ck="$(ls -td research/outputs/models/ds_rfdetr_m/*"${list}-q6-${name}"*/ | head -1 | sed 's#/$##;s#$#/checkpoint_best_ema.pth#')"
    echo "== $(date) T eval: $name ($ck)"
    if $PY research/scripts/11_predict.py --model "$CFG" --checkpoint "$ck" --split T --eval --workers 8 --tag "q6-$name"; then
        echo "$ck" > "outputs/q6_done/$name"
    else
        echo "!! T eval failed for $name"
    fi
    rm -f research/outputs/models/ds_rfdetr_m/*"${list}-q6-${name}"*/checkpoint_[0-9]*.ckpt
done
echo "== $(date) Q6 done"
ls outputs/q6_done
