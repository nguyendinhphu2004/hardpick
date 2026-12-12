"""Stands in for uv in the runtime installer tests: `venv` makes a real (pip-less) venv, `pip sync` pretends to install.
Every call is appended to $FAKEUV_LOG. FAKEUV_FAIL=network makes `pip sync` fail like a lost connection."""
import json
import os
import subprocess
import sys

args = sys.argv[1:]
with open(os.environ["FAKEUV_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps(args) + "\n")
if args[:1] == ["venv"]:
    subprocess.check_call([sys.executable, "-m", "venv", "--without-pip", args[1]])
    print(f"Creating virtual environment at: {args[1]}")
elif args[:2] == ["pip", "sync"]:
    if os.environ.get("FAKEUV_FAIL") == "network":
        print("error: Failed to fetch: `https://pypi.org/simple/numpy/` (connection refused)")
        sys.exit(2)
    print("Resolved 2 packages in 10ms")
    print("Prepared 2 packages in 20ms")
    print("Installed 2 packages in 5ms")
else:
    sys.exit(f"fakeuv: unsupported {args}")
