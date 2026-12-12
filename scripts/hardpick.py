"""HardPick command line: set up a fresh clone and start the app. Standard library only.

Run it through the launcher next to the repository root, which finds uv and a Python 3.12 for it:

    hardpick setup              # install the app runtime (core) and build the web UI
    hardpick setup --ml auto    # also install the model runtime for this computer (several GB)
    hardpick start              # start the server and open the browser
    hardpick doctor             # show what is installed and what is missing
    hardpick test               # run the app's test suite

Runtimes are installed from the hashed lockfiles in envs/lock/ into the app data folder
(%LOCALAPPDATA%\\HardPick on Windows, ~/.local/share/hardpick on Linux, ~/Library/Application Support/HardPick on macOS).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BACKEND = REPO / "webapp" / "backend"
FRONTEND = REPO / "webapp" / "frontend"
sys.path.insert(0, str(BACKEND))
import runtimes as RT  # noqa: E402  (stdlib only, like this script)


def say(msg: str) -> None:
    print(f"[hardpick] {msg}", flush=True)


def fail(msg: str, code: int = 1) -> int:
    print(f"[hardpick] error: {msg}", file=sys.stderr, flush=True)
    return code


# ---------------------------------------------------------------------------------------------- setup
def install_runtime(rid: str) -> bool:
    if RT.usable(rid):
        say(f"runtime {rid}: already installed")
        return True
    try:
        argv = RT.install_argv(rid)
    except RuntimeError as e:
        say(f"runtime {rid}: {e}")
        return False
    say(f"runtime {rid}: installing (about {RT.config()['runtimes'][rid].get('size_gb', '?')} GB) ...")
    env = {**os.environ, **RT.worker_env(), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(argv, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith("@@hp "):
            try:
                ev = json.loads(line[5:])
            except ValueError:
                continue
            if ev.get("type") == "progress" and ev.get("msg"):
                say(f"  {ev['msg']}")
            elif ev.get("type") == "error":
                say(f"  failed: {ev.get('msg')}")
        elif line:
            print("    " + line, flush=True)
    ok = proc.wait() == 0 and RT.usable(rid)
    say(f"runtime {rid}: {'ready' if ok else 'NOT installed'}")
    return ok


def build_ui(force: bool) -> bool:
    if (FRONTEND / "dist" / "index.html").exists() and not force:
        say("web UI: already built (use --rebuild-ui to build again)")
        return True
    npm = shutil.which("npm")
    if not npm:
        say("web UI: Node.js 20 or newer is needed to build it once: https://nodejs.org")
        return False
    for cmd in ([npm, "ci", "--no-audit", "--no-fund"], [npm, "run", "build"]):
        say("web UI: " + " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)))
        if subprocess.run(cmd, cwd=FRONTEND).returncode:
            return False
    return (FRONTEND / "dist" / "index.html").exists()


def cmd_setup(a) -> int:
    if not RT.uv_path():
        return fail("uv was not found. Install it: https://docs.astral.sh/uv/getting-started/installation/")
    ok = install_runtime("core")
    if a.ml != "none":
        rid = RT.preferred_ml() if a.ml == "auto" else f"ml-{a.ml}"
        if rid not in RT.config()["runtimes"]:
            return fail(f"unknown runtime {rid}; choose from {', '.join(r for r in RT.config()['runtimes'] if r.startswith('ml-'))}")
        ok = install_runtime(rid) and ok
    ok = build_ui(a.rebuild_ui) and ok
    if not ok:
        return fail("setup did not finish; see the messages above, fix the cause and run it again (it continues where it stopped)")
    say("setup done. Start the app with:  hardpick start")
    if a.ml == "none":
        say("the model runtime is not installed yet: install it from Settings > Computer in the app, or run  hardpick setup --ml auto")
    return 0


# ---------------------------------------------------------------------------------------------- start
def cmd_start(a) -> int:
    if not RT.usable("core"):
        return fail("the app runtime is not installed. Run  hardpick setup  first.")
    if not (FRONTEND / "dist" / "index.html").exists():
        return fail("the web UI is not built. Run  hardpick setup  first.")
    py = str(RT.exe_of(RT.root() / "core"))
    argv = [py, str(BACKEND / "serve.py"), "--port", str(a.port)] + (["--data", a.data] if a.data else [])
    env = {**os.environ, **RT.worker_env(), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(argv, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    ready = threading.Event()

    def pump():
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("@@hp ") and '"ready"' in line:
                url = json.loads(line[5:])["url"]
                say(f"HardPick is running at {url}  (Ctrl+C to stop)")
                if not a.no_browser:
                    webbrowser.open(url)
                ready.set()
            else:
                print(line, flush=True)

    threading.Thread(target=pump, daemon=True).start()
    try:
        while proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        say("stopping ...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0
    if not ready.is_set():
        return fail(f"the server stopped (exit code {proc.returncode}); see the messages above. Is port {a.port} already used?")
    return proc.returncode or 0


# ---------------------------------------------------------------------------------------------- doctor
def cmd_doctor(a) -> int:
    say(f"repository   {REPO}")
    say(f"python       {sys.version.split()[0]} ({sys.executable})")
    say(f"uv           {RT.uv_path() or 'MISSING: https://docs.astral.sh/uv/'}")
    say(f"node / npm   {shutil.which('npm') or 'missing (only needed to build the web UI)'}")
    say(f"web UI       {'built' if (FRONTEND / 'dist' / 'index.html').exists() else 'not built'}")
    say(f"runtimes in  {RT.root()}")
    for rid in RT.config()["runtimes"]:
        say(f"  {rid:<10} {RT.state(rid)['state']}")
    say(f"model runtime for this computer: {RT.preferred_ml()}")
    return 0


def cmd_test(a) -> int:
    """The app's test suite on the app runtime. Tests that need the model runtime, a GPU or the BDD100K data skip themselves."""
    if not RT.usable("core"):
        return fail("the app runtime is not installed. Run  hardpick setup  first.")
    py = str(RT.exe_of(RT.root() / "core"))
    env = {**os.environ, **RT.worker_env(), "PYTHONUTF8": "1"}
    say("app tests (webapp/tests)")
    code = subprocess.run([py, "-m", "pytest", "tests", "-q", "-p", "no:warnings", *a.pytest_args], cwd=REPO / "webapp", env=env).returncode
    say("method tests (tests); the ones that need PyTorch skip on this runtime")
    code2 = subprocess.run([py, "-m", "pytest", "tests", "-q", "-p", "no:warnings", *a.pytest_args], cwd=REPO, env=env).returncode
    return code or code2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hardpick", description="Set up and start HardPick.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup", help="install the runtimes and build the web UI")
    s.add_argument("--ml", default="none", choices=["none", "auto", "cu126", "cpu"],
                   help="also install a model runtime: auto picks one for this computer (default: none, install it later from the app)")
    s.add_argument("--rebuild-ui", action="store_true", help="build the web UI again")
    s.set_defaults(fn=cmd_setup)
    r = sub.add_parser("start", help="start the server and open the browser")
    r.add_argument("--port", type=int, default=8000, help="0 = any free port")
    r.add_argument("--data", default="", help="folder for the project library (default: workspaces/ in the repository)")
    r.add_argument("--no-browser", action="store_true")
    r.set_defaults(fn=cmd_start)
    t = sub.add_parser("test", help="run the app's test suite (extra arguments go to pytest)")
    t.set_defaults(fn=cmd_test)
    d = sub.add_parser("doctor", help="show what is installed")
    d.set_defaults(fn=cmd_doctor)
    a, extra = ap.parse_known_args(argv)
    if extra and a.cmd != "test":
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    a.pytest_args = extra  # everything after "test" that hardpick does not know goes to pytest
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
