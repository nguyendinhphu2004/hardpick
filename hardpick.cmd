@echo off
rem HardPick launcher for Windows: hardpick setup | start | doctor   (see README.md)
setlocal
where uv >nul 2>nul
if errorlevel 1 (
  echo uv is required. Install it, then open a new terminal:
  echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  echo More: https://docs.astral.sh/uv/getting-started/installation/
  exit /b 1
)
uv run --no-project --python 3.12 "%~dp0scripts\hardpick.py" %*
