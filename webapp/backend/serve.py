"""Start the HardPick server in one command (docs/DESKTOP_ARCHITECTURE.md 7.2, P1b step 6):

    <core runtime python> webapp/backend/serve.py [--port 0] [--host 127.0.0.1] [--data <folder>]

--port 0 picks a free port. The real port is printed as one event line once the server listens, so the desktop shell (P2)
can read it from stdout:  @@hp {"v": 1, "type": "ready", "port": 51234, "url": "http://127.0.0.1:51234"}
--data sets where the project library lives (HARDPICK_WORKSPACES); without it the default of projects.py applies.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000, help="0 = any free port")
    ap.add_argument("--data", default="", help="folder of the project library (library.json)")
    a = ap.parse_args(argv)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print("error: the server only listens on this computer (127.0.0.1)", file=sys.stderr)
        return 2
    if a.data:
        os.environ["HARDPICK_WORKSPACES"] = str(Path(a.data).resolve())
    os.environ.setdefault("PYTHONUTF8", "1")
    sys.path.insert(0, str(BACKEND))

    import uvicorn  # after the environment is set: the app reads it on import

    sock = socket.socket(socket.AF_INET6 if a.host == "::1" else socket.AF_INET, socket.SOCK_STREAM)
    sock.bind((a.host, a.port))  # bound here, so the real port is known before the server starts
    port = sock.getsockname()[1]
    config = uvicorn.Config("app:app", log_level="info")  # BACKEND is on sys.path (above)
    server = uvicorn.Server(config)
    url = f"http://{'[::1]' if a.host == '::1' else a.host}:{port}"

    startup = server.startup

    async def announce(sockets=None):  # print the ready line only once the app has started and listens
        await startup(sockets=sockets)
        print("@@hp " + json.dumps({"v": 1, "type": "ready", "port": port, "url": url}), flush=True)

    server.startup = announce
    server.run(sockets=[sock])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
