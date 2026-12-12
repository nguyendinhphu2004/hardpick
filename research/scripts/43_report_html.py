"""Render research/analysis/REPORT_v2.md to a self-contained REPORT_v2.html (no external deps)."""
import html, re, sys
from pathlib import Path

SRC = Path("research/analysis/REPORT_v2.md")
DST = SRC.with_suffix(".html")


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', s)
    return s


def convert(md: str) -> str:
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            out.append("<pre>" + html.escape("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
        elif ln.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [[c.strip() for c in r.strip("|").split("|")] for k, r in enumerate(lines[i:j]) if k != 1]
            t = ["<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>"]
            t += ["<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:]]
            out.append("".join(t) + "</tbody></table>")
            i = j
        elif ln.startswith(">"):
            j = i
            while j < len(lines) and lines[j].startswith(">"):
                j += 1
            out.append("<blockquote>" + inline(" ".join(l.lstrip("> ").strip() for l in lines[i:j])) + "</blockquote>")
            i = j
        elif re.match(r"#{1,3} ", ln):
            n = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{n}>{inline(ln[n + 1:])}</h{n}>")
            i += 1
        elif re.match(r"\s*(- |\d+\. )", ln):
            ordered = bool(re.match(r"\s*\d+\. ", ln))
            items, j = [], i
            while j < len(lines) and (re.match(r"\s*(- |\d+\. )", lines[j]) or (lines[j].startswith("   ") and lines[j].strip())):
                if re.match(r"\s*(- |\d+\. )", lines[j]):
                    items.append(re.sub(r"^\s*(- |\d+\. )", "", lines[j]))
                else:
                    items[-1] += " " + lines[j].strip()
                j += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
            i = j
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
            i += 1
        else:
            i += 1
    return "\n".join(out)


CSS = """body{font:15px/1.6 system-ui,Segoe UI,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1f2430}
h1{font-size:1.6rem}h2{margin-top:2rem;border-bottom:1px solid #dde;padding-bottom:.2rem}
table{border-collapse:collapse;margin:1rem 0;font-size:.9rem;width:100%}th,td{border:1px solid #d5d9e2;padding:.35rem .6rem;text-align:left;vertical-align:top}
th{background:#f1f4fa}blockquote{background:#f6f8fc;border-left:4px solid #3b6fd4;margin:1rem 0;padding:.6rem 1rem}
pre{background:#f6f8fc;padding:1rem;overflow:auto;font-size:.8rem;line-height:1.35}code{background:#eef1f7;padding:0 .25rem;border-radius:3px}"""

md = SRC.read_text(encoding="utf-8")
DST.write_text(f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo v2</title><style>{CSS}</style></head><body>\n{convert(md)}\n</body></html>', encoding="utf-8")
print("wrote", DST, DST.stat().st_size, "bytes")
