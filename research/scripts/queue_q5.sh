#!/usr/bin/env bash
# Q5 main experiment @10k on the GPU server (research/docs/PLAN.md sections 5-7), queued behind the Q4 pilot.
#   bash research/scripts/cloud/server.sh run q5 bash research/scripts/queue_q5.sh
# For every locked list (priority order of PLAN section 7): train ds_rfdetr_m (same config, 20 ep / lr drop 15,
# decisions.md E6) with V as validation (best EMA on V), then evaluate that checkpoint ONCE on T.
# The Q4 pilot IS the RND-s0 run (same config): only its T evaluation is added here.
# Idempotent: a run whose T evaluation exists (outputs/q5_done/<name>) is skipped, so the queue can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venvs/rfdetr/bin/python
CFG=configs/models/ds_rfdetr_m.yaml
mkdir -p research/outputs/q5_done

echo "== $(date) Q5: waiting for the Q4 pilot"
until grep -q "Q4 done" research/outputs/console/q4.log 2>/dev/null; do sleep 60; done

eval_T() {  # $1 = run name, $2 = checkpoint
    local name="$1" ck="$2"
    echo "== $(date) T eval: $name ($ck)"
    if $PY research/scripts/11_predict.py --model "$CFG" --checkpoint "$ck" --split T --eval --workers 8 --tag "q5-$name"; then
        echo "$ck" > "outputs/q5_done/$name"
    else
        echo "!! T eval failed for $name"
    fi
}

latest_ckpt() {  # newest best-EMA checkpoint of runs whose dir name contains $1
    ls -td research/outputs/models/ds_rfdetr_m/*"$1"*/ 2>/dev/null | head -1 | sed 's#/$##;s#$#/checkpoint_best_ema.pth#'
}

# 1) pilot = RND-s0 (seed 0)
[ -f outputs/q5_done/rnd-s0 ] || eval_T rnd-s0 "$(latest_ckpt rnd-s0_10000-q4pilot)"

# 2) the rest, in priority order: list:train_seed:name
for item in cmt-div_10000:0:cmt-div-s0 rnd-s1_10000:0:rnd-s1 rnd-s2_10000:0:rnd-s2 cnt_10000:0:cnt \
            cmt-div_10000:1:cmt-div-s1 rnd-isobox_10000:0:rnd-isobox cmt_10000:0:cmt ent_10000:0:ent div_10000:0:div; do
    list="${item%%:*}"; rest="${item#*:}"; seed="${rest%%:*}"; name="${rest#*:}"
    if [ -f "outputs/q5_done/$name" ]; then echo "== skip $name (done)"; continue; fi
    echo "== $(date) Q5 train: $name (list $list, train seed $seed)"
    if $PY research/scripts/10_train.py --model "$CFG" --train U --train-list "research/data/splits/selections/$list.txt" --val V \
            --eval --set train.seed=$seed --tag "q5-$name"; then
        eval_T "$name" "$(latest_ckpt "${list}-q5-${name}")"
    else
        echo "!! train failed for $name, continuing with the next list"
    fi
    # keep disk small: periodic Lightning checkpoints are not needed (best EMA + last_ema stay)
    rm -f research/outputs/models/ds_rfdetr_m/*"${list}-q5-${name}"*/checkpoint_[0-9]*.ckpt
done
echo "== $(date) Q5 done"
ls outputs/q5_done
