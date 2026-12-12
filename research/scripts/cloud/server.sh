#!/usr/bin/env bash
# Drive the rented GPU server (configs/server.env) from the local machine (Git Bash on Windows).
#
#   bash research/scripts/cloud/server.sh check                 # GPU, disk, what is already on the server
#   bash research/scripts/cloud/server.sh push-code             # src configs scripts tests envs third_party docs ...
#   bash research/scripts/cloud/server.sh push-data             # BDD100K train+val images/labels + research/data/processed + research/data/splits
#   bash research/scripts/cloud/server.sh setup core torchvision rfdetr yolox dfine   # build venvs on the server
#   bash research/scripts/cloud/server.sh run <name> <command...>   # start a job in a detached tmux session
#   bash research/scripts/cloud/server.sh logs <name>           # tail the job's console log
#   bash research/scripts/cloud/server.sh pull [--with-models]  # research/outputs/runs + research/outputs/cache (+ trained models) back home
#
# Transfers are tar streams over ssh (no rsync on Windows). Every call logs to
# research/outputs/runs/<ts>_server_<cmd>/run.log and appends one row to research/outputs/runs/index.csv.
# The BDD100K images pushed here are the project's own copy of the official zip (dl.yf.io, decision D6 of v1).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# configs/server.env is git-ignored (instance address); template: configs/server.env.example
[ -f "$ROOT/configs/server.env" ] || { echo "missing configs/server.env (copy configs/server.env.example)"; exit 2; }
# shellcheck disable=SC1091
source "$ROOT/configs/server.env"
KEY="${SERVER_KEY/#\~/$HOME}"
SSH=(ssh -i "$KEY" -p "$SERVER_PORT" -o BatchMode=yes -o ServerAliveInterval=30 -o LogLevel=ERROR "$SERVER_USER@$SERVER_HOST")
R="$SERVER_ROOT"

cmd="${1:-}"; shift || true
[ -n "$cmd" ] || { sed -n '2,12p' "$0"; exit 1; }

stamp="$(date +%Y%m%d-%H%M%S)"
run_id="${stamp}_server_${cmd}"
run_dir="$ROOT/outputs/runs/$run_id"
mkdir -p "$run_dir"
LOG="$run_dir/run.log"
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
status=ok; metric=""
finish() {
    rc=$?
    [ $rc -ne 0 ] && status="failed rc=$rc"
    log "status: $status"
    printf '%s,server_%s,%s,%s,%s\n' "$run_id" "$cmd" "server" "$status" "$metric" >> "$ROOT/outputs/runs/index.csv"
}
trap finish EXIT
remote() { "${SSH[@]}" "$@" 2>&1 | grep -v -e '^Welcome to vast.ai' -e '^Have fun' -e '^AI agents' | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }

log "server (configs/server.env) root=$R cmd=$cmd args=$*"  # address kept out of logs (repo is shared)

case "$cmd" in
check)
    remote "nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv; df -h /workspace | tail -1;
            free -g | sed -n 2p; ls $R 2>/dev/null; ls $R/.venvs 2>/dev/null; tmux ls 2>/dev/null || true"
    ;;
push-code)
    cd "$ROOT"
    items=(src configs scripts tests envs third_party docs pyproject.toml README.md research/data/splits)
    log "pushing: ${items[*]}"
    tar --exclude='__pycache__' --exclude='*.egg-info' --exclude='.pytest_cache' -cf - "${items[@]}" \
        | "${SSH[@]}" "mkdir -p $R && tar -C $R -xf - && du -sh $R/src $R/third_party" 2>&1 | tee -a "$LOG"
    metric="code pushed"
    ;;
push-data)
    cd "$ROOT/data"
    parts=(raw/bdd100k/images/100k/train raw/bdd100k/images/100k/val raw/bdd100k/labels/100k/train
           raw/bdd100k/labels/100k/val processed splits)
    log "pushing data: ${parts[*]} (official-test images are not needed and stay local)"
    t0=$(date +%s)
    tar --exclude='.gitkeep' -cf - "${parts[@]}" | "${SSH[@]}" "mkdir -p $R/data && tar -C $R/data -xf -"
    remote "cd $R/data/raw/bdd100k && for d in images/100k/train images/100k/val labels/100k/train labels/100k/val; do
              echo \$d \$(ls \$d | wc -l); done; du -sh $R/data"
    metric="data pushed in $(( $(date +%s) - t0 )) s"
    ;;
setup)
    [ $# -gt 0 ] || set -- core torchvision rfdetr yolox dfine
    remote "cd $R && bash research/envs/setup_envs.sh $*"
    metric="venvs: $*"
    ;;
run)
    name="$1"; shift
    [ $# -gt 0 ] || { log "usage: run <name> <command...>"; exit 2; }
    # Runs inside tmux so it survives the ssh session; console goes to research/outputs/console/<name>.log on the server
    # (the job's own run dir under research/outputs/runs/ is written by RunContext as usual).
    q="$(printf '%q ' "$@")"
    remote "cd $R && mkdir -p research/outputs/console && tmux new-session -d -s '$name' \"bash -lc 'cd $R && $q 2>&1 | tee research/outputs/console/$name.log; echo EXIT \\\${PIPESTATUS[0]} >> research/outputs/console/$name.log'\" && tmux ls"
    metric="started $name"
    ;;
logs)
    remote "tail -n ${2:-40} $R/outputs/console/$1.log"
    ;;
pull)
    with_models=0; [ "${1:-}" = "--with-models" ] && with_models=1
    parts="research/outputs/runs research/outputs/cache research/outputs/console research/outputs/scores research/outputs/embeddings research/data/splits"
    [ $with_models -eq 1 ] && parts="$parts research/outputs/models"
    log "pulling: $parts"
    mkdir -p "$ROOT/outputs/_server_pull"
    # Remote index.csv is merged row by row (no overwrite of the local index).
    "${SSH[@]}" "cd $R && tar --ignore-failed-read --exclude='research/outputs/runs/index.csv' -cf - $parts 2>/dev/null" \
        | tar -C "$ROOT" -xf -
    "${SSH[@]}" "cat $R/outputs/runs/index.csv 2>/dev/null" > "$ROOT/outputs/_server_pull/index_remote.csv" || true
    n_new=0
    while IFS= read -r line; do
        [ -z "$line" ] && continue
        case "$line" in run_id,*) continue;; esac
        grep -qxF "$line" "$ROOT/outputs/runs/index.csv" || { echo "$line" >> "$ROOT/outputs/runs/index.csv"; n_new=$((n_new+1)); }
    done < "$ROOT/outputs/_server_pull/index_remote.csv"
    metric="pulled; $n_new new index rows"
    log "$metric"
    ;;
*)
    log "unknown command: $cmd"; exit 2;;
esac
