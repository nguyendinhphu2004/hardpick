"""Render a Markdown report into ONE self-contained HTML file (images embedded as base64). Logs to runs/.

    .venvs/core/Scripts/python.exe research/scripts/32_report_html.py [--md research/analysis/REPORT_tong_hop.md]

Output: the same path with .html. Relative links to other repo files are kept as they are (they work when the
HTML is opened inside the repo); local images are inlined so the file can be shared on its own.
"""
from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import markdown  # noqa: E402

from hardsel.utils import RunContext, project_root  # noqa: E402

CSS = """
body{font-family:'Segoe UI',system-ui,-apple-system,sans-serif;color:#1f2328;max-width:1100px;margin:32px auto;
padding:0 24px;line-height:1.55;font-size:15px}
h1{font-size:26px;border-bottom:2px solid #d0d7de;padding-bottom:8px}
h2{font-size:21px;margin-top:36px;border-bottom:1px solid #d0d7de;padding-bottom:4px}
h3{font-size:17px;margin-top:24px}
table{border-collapse:collapse;margin:12px 0;font-size:13.5px;display:block;overflow-x:auto}
th,td{border:1px solid #d0d7de;padding:5px 9px;text-align:left;vertical-align:top}
th{background:#f6f8fa;font-weight:600}
tr:nth-child(even) td{background:#fbfcfd}
td:not(:first-child){font-variant-numeric:tabular-nums}
code{background:#f6f8fa;padding:1px 5px;border-radius:4px;font-size:90%}
img{max-width:100%;border:1px solid #d0d7de;border-radius:6px;margin:8px 0}
hr{border:0;border-top:1px solid #d0d7de;margin:28px 0}
em{color:#57606a}
"""


def inline_images(html: str, base: Path, log) -> str:
    def repl(m):
        src = m.group(2)
        if src.startswith(("http:", "https:", "data:")):
            return m.group(0)
        p = (base / src).resolve()
        if not p.exists():
            log.warning("image not found, left as link: %s", p)
            return m.group(0)
        b64 = base64.b64encode(p.read_bytes()).decode()
        log.info("inlined %s (%.0f KB)", p.name, p.stat().st_size / 1024)
        return f'{m.group(1)}data:image/{p.suffix.lstrip(".").lower()};base64,{b64}{m.group(3)}'
    return re.sub(r'(<img[^>]*src=")([^"]+)(")', repl, html)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="research/analysis/REPORT_tong_hop.md")
    args = ap.parse_args()
    md_path = (project_root() / args.md).resolve()
    with RunContext("report_html", config=vars(args), tag=md_path.stem) as run:
        text = md_path.read_text(encoding="utf-8")
        body = markdown.markdown(text, extensions=["tables", "sane_lists"])
        body = inline_images(body, md_path.parent, run.log)
        title = re.search(r"^# (.+)$", text, re.M)
        title = title.group(1) if title else md_path.stem
        html = (f'<!DOCTYPE html>\n<html lang="vi"><head><meta charset="utf-8"><title>{title}</title>'
                f"<style>{CSS}</style></head><body>\n{body}\n</body></html>\n")
        out = md_path.with_suffix(".html")
        out.write_text(html, encoding="utf-8")
        run.log_metrics({"out": str(out), "kb": round(out.stat().st_size / 1024)})
        run.main_metric = f"{out.name} {out.stat().st_size / 1024:.0f} KB"


if __name__ == "__main__":
    main()
