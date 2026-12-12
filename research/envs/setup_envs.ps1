<#
.SYNOPSIS
  Create the project's virtual environments inside .venvs/ with uv.

.DESCRIPTION
  One venv per framework (see research/docs/PLAN.md):
    core        - data prep, scoring, evaluation, analysis, Kaggle CLI (no torch)
    torchvision - Faster R-CNN v2 + DINOv2 embeddings (torch CUDA)
    rfdetr      - RF-DETR-M (M1) and RF-DETR-L (reference R)
  yolox       - YOLOX-m (M3, P5, D17)
    dfine       - D-FINE-M (M4, P5, D19)

  The uv cache lives in .cache/uv on the same drive, so the CUDA torch wheels are
  hard-linked (stored once) across venvs. Every run writes a transcript to
  research/outputs/runs/<timestamp>_setup_envs_<name>/run.log and a pinned lock file to envs/lock/.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File research/envs/setup_envs.ps1 -Name core
  powershell -ExecutionPolicy Bypass -File research/envs/setup_envs.ps1 -Name all
#>
param(
    [ValidateSet('all', 'core', 'torchvision', 'rfdetr', 'yolox', 'dfine', 'vast')]
    [string]$Name = 'all',
    [string]$Python = '3.12',
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu126',
    [switch]$FromLock   # install the exact versions of envs/lock/<name>.lock.txt offline from .cache/uv
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)  # repository root (this file is research/envs/)
Set-Location $Root
$env:UV_CACHE_DIR = Join-Path $Root '.cache\uv'
$env:UV_LINK_MODE = 'hardlink'

function Install-Venv([string]$venv) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $runDir = Join-Path $Root "outputs\runs\${stamp}_setup_envs_$venv"
    New-Item -ItemType Directory -Force $runDir | Out-Null
    Start-Transcript -Path (Join-Path $runDir 'run.log') | Out-Null
    $status = 'ok'
    try {
        $venvDir = Join-Path $Root ".venvs\$venv"
        $py = Join-Path $venvDir 'Scripts\python.exe'
        if (-not (Test-Path $py)) { uv venv $venvDir --python $Python }
        if ($FromLock) {
            # Exact pinned versions from envs/lock/<venv>.lock.txt, OFFLINE from the project uv cache
            # (v1 -> v2 move, 2026-12-07; download.pytorch.org was timing out). The lock's own "-e <path>"
            # line points at the old project root, so it is dropped and this root is installed instead.
            $req = Join-Path $runDir 'lock_without_editable.txt'
            Get-Content (Join-Path $Root "research\envs\lock\$venv.lock.txt") | Where-Object { $_ -notmatch '^-e ' } |
                Out-File -Encoding utf8 $req
            uv pip install --python $py --offline -r $req --index-url https://pypi.org/simple `
                --extra-index-url $TorchIndex --index-strategy unsafe-best-match
            if ($LASTEXITCODE -ne 0) { throw "offline install from lock failed" }
            uv pip install --python $py --offline --no-deps -e $Root
            if ($LASTEXITCODE -ne 0) { throw "editable install failed" }
            if ($venv -eq 'yolox') {
                $sp = & $py -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
                (Join-Path $Root 'third_party\YOLOX') | Out-File -Encoding ascii (Join-Path $sp 'hardsel_yolox_src.pth')
            }
            & $py -c "import sys, hardsel; print('python', sys.version); print('hardsel OK', hardsel.__file__)"
            return
        }
        if ($venv -notin @('core', 'vast')) {
            # CUDA torch first, from the PyTorch index, so later deps do not pull the CPU wheel.
            uv pip install --python $py torch torchvision --index-url $TorchIndex
            if ($LASTEXITCODE -ne 0) { throw "torch install failed" }
        }
        uv pip install --python $py -r (Join-Path $Root "research\envs\$venv.txt") -e $Root
        if ($LASTEXITCODE -ne 0) { throw "requirements install failed" }
        if ($venv -eq 'yolox') {
            # official YOLOX 0.3.0 source (third_party/YOLOX, Apache-2.0) on sys.path, no C++ build (D17)
            $sp = & $py -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
            (Join-Path $Root 'third_party\YOLOX') | Out-File -Encoding ascii (Join-Path $sp 'hardsel_yolox_src.pth')
        }
        # Pin what was actually installed (reproducibility).
        uv pip freeze --python $py | Out-File -Encoding utf8 (Join-Path $Root "research\envs\lock\$venv.lock.txt")
        & $py -c "import sys, hardsel; print('python', sys.version); print('hardsel OK')"
    } catch {
        $status = "failed: $_"
        Write-Host $status
    } finally {
        Stop-Transcript | Out-Null
        $index = Join-Path $Root 'outputs\runs\index.csv'
        if (-not (Test-Path $index)) { 'run_id,script,host,status,main_metric' | Out-File -Encoding utf8 $index }
        "${stamp}_setup_envs_$venv,setup_envs,$env:COMPUTERNAME,$status," | Out-File -Append -Encoding utf8 $index
    }
}

$targets = if ($Name -eq 'all') { @('core', 'torchvision', 'rfdetr') } else { @($Name) }
foreach ($t in $targets) { Install-Venv $t }

