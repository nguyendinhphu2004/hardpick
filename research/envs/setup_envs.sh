#!/usr/bin/env bash
# Linux twin of research/envs/setup_envs.ps1 (used on the rented GPU server, see research/scripts/cloud/server.sh).
#
#   bash research/envs/setup_envs.sh core torchvision rfdetr yolox dfine
#
# One venv per framework in .venvs/<name>, built with uv from the SAME pinned lock files as the Windows
# machine (research/envs/lock/<name>.lock.txt). Lines that only exist on Windows (pywinpty, win32-setctime, pywin32)
# and the lock's "-e <old path>" line are dropped; this project root is installed editable instead.
# torch comes from the official PyTorch index (cu126 wheels), everything else from PyPI.
# Each venv logs to research/outputs/runs/<ts>_setup_envs_<name>/run.log + one row in research/outputs/runs/index.csv.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # repository root (this file is research/envs/)
cd "$ROOT"
PY_VER="${PY_VER:-3.12}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
export UV_CACHE_DIR="$ROOT/.cache/uv"
export UV_LINK_MODE=hardlink
mkdir -p research/outputs/runs
[ -f research/outputs/runs/index.csv ] || echo "run_id,script,host,status,main_metric" > research/outputs/runs/index.csv

install_venv() {
    local venv="$1" stamp run_dir log status py req
    stamp="$(date +%Y%m%d-%H%M%S)"
    run_dir="research/outputs/runs/${stamp}_setup_envs_${venv}"
    mkdir -p "$run_dir"; log="$run_dir/run.log"
    status=ok
    {
        echo "setup $venv on $(hostname) python=$PY_VER torch_index=$TORCH_INDEX"
        py=".venvs/$venv/bin/python"
        [ -x "$py" ] || uv venv ".venvs/$venv" --python "$PY_VER" || return 1
        req="$run_dir/lock_linux.txt"
        grep -v -E '^-e |^(pywinpty|win32-setctime|pywin32)==' "research/envs/lock/$venv.lock.txt" | sed 's/^\xEF\xBB\xBF//' > "$req"
        uv pip install --python "$py" -r "$req" --index-url https://pypi.org/simple \
            --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match || return 1
        uv pip install --python "$py" --no-deps -e "$ROOT" || return 1
        if [ "$venv" = yolox ]; then
            sp="$("$py" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")"
            echo "$ROOT/third_party/YOLOX" > "$sp/hardsel_yolox_src.pth"
        fi
        "$py" -c "import sys, hardsel; print('python', sys.version.split()[0]); print('hardsel OK', hardsel.__file__)" || return 1
        if [ "$venv" != core ] && [ "$venv" != vast ]; then
            "$py" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || return 1
        fi
    } >> "$log" 2>&1 || status="failed"
    tail -n 3 "$log"
    echo "${stamp}_setup_envs_${venv},setup_envs,$(hostname),$status," >> research/outputs/runs/index.csv
    echo "[$venv] $status (log: $log)"
}

[ $# -gt 0 ] || set -- core torchvision rfdetr yolox dfine
for v in "$@"; do install_venv "$v"; done
