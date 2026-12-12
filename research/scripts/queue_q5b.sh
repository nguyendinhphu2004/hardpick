#!/usr/bin/env bash
# Q5b (exploratory, research/docs/PLAN.md section 12, decisions.md E8): DIV-CMT@10k with train seeds 0 and 1, same config and
# protocol as Q5 (train ds_rfdetr_m, best EMA on V, evaluate T once). Started by tmux `q5x` right after ENT finished,
# in place of the old q5/q5r queues. Afterwards the rest of Q5 runs: DIV, then the failed CNT and CMT, through the
# idempotent queue_q5.sh (at most 2 passes, faulthandler on).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venvs/rfdetr/bin/python
CFG=configs/models/ds_rfdetr_m.yaml
mkdir -p research/outputs/q5_done
sleep 10  # let a just-pushed list finish writing

for item in div-cmt_10000:0:div-cmt-s0 div-cmt_10000:1:div-cmt-s1; do
    list="${item%%:*}"; rest="${item#*:}"; seed="${rest%%:*}"; name="${rest#*:}"
    if [ -f "outputs/q5_done/$name" ]; then echo "== skip $name (done)"; continue; fi
    for attempt in 1 2; do
        echo "== $(date) Q5b train: $name (list $list, train seed $seed, attempt $attempt)"
        if PYTHONFAULTHANDLER=1 $PY research/scripts/10_train.py --model "$CFG" --train U --train-list "research/data/splits/selections/$list.txt" \
                --val V --eval --set train.seed=$seed --tag "q5-$name"; then
            ck="$(ls -td research/outputs/models/ds_rfdetr_m/*"${list}-q5-${name}"*/ | head -1 | sed 's#/$##;s#$#/checkpoint_best_ema.pth#')"
            echo "== $(date) T eval: $name ($ck)"
            if $PY research/scripts/11_predict.py --model "$CFG" --checkpoint "$ck" --split T --eval --workers 8 --tag "q5-$name"; then
                echo "$ck" > "outputs/q5_done/$name"
            else
                echo "!! T eval failed for $name"
            fi
            rm -f research/outputs/models/ds_rfdetr_m/*"${list}-q5-${name}"*/checkpoint_[0-9]*.ckpt
            break
        fi
        echo "!! train failed for $name (attempt $attempt)"
    done
done
echo "== $(date) Q5b done"

for attempt in 1 2; do
    echo "== $(date) rest of Q5 (DIV, CNT, CMT), pass $attempt"
    PYTHONFAULTHANDLER=1 bash research/scripts/queue_q5.sh
done
echo "== $(date) Q5 + Q5b all done"
ls outputs/q5_done
