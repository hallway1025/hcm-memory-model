#!/usr/bin/env python3
"""export_html.py —— PAPER_final.md -> 单文件学术排版可打印 HTML（无外部依赖）。"""
import os, re, html

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "paper", "PAPER_final.md")
OUT = os.path.join(ROOT, "paper", "HCM_PAPER.html")
IMG = re.compile(r"!\[(.*?)\]\((.*?)\)")

CSS_BASE = """
body{max-width:840px;margin:34px auto;padding:0 24px;line-height:1.72;color:#1a1a1a;font-size:15px}
body.lang-zh{font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif}
body.lang-en{font-family:"Cambria","Georgia","Times New Roman",serif;font-size:15.5px;line-height:1.68}
h1,h2,h3,h4{font-family:"Segoe UI","Microsoft YaHei","Helvetica Neue",Arial,sans-serif;color:#111}
h1{font-size:23px;text-align:center;margin:6px 0 10px;line-height:1.35}
p.author{text-align:center;color:#444;font-size:13.5px;margin:0 0 16px}
h2{font-size:18px;margin:28px 0 10px;border-bottom:1px solid #d0d7de;padding-bottom:4px}
h3{font-size:15.5px;margin:20px 0 8px}
p{text-align:justify;margin:8px 0}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:12.5px;border-top:1.5px solid #222;border-bottom:1.5px solid #222}
th,td{border:none;padding:5px 7px;text-align:left;vertical-align:top}
thead tr, tr:first-child th{border-bottom:1px solid #333;background:transparent;font-weight:600}
tbody tr:nth-child(even) td{background:#fafbfc}
img{max-width:100%;display:block;margin:12px auto}
figure{text-align:center;font-size:12.5px;color:#444;margin:16px 0}
pre{background:#f7f8fa;border:1px solid #e1e4e8;border-radius:4px;padding:10px 12px;overflow-x:auto;font-size:12.5px;line-height:1.55}
pre.eq{background:#fafbfd;border:none;border-left:2.5px solid #b8c4d0;padding:7px 14px;margin:10px 18px;font-family:"Cambria Math","Consolas",monospace;font-size:13.5px;line-height:1.6;white-space:pre-wrap}
code{font-family:Consolas,"Courier New",monospace;font-size:12.5px}
hr{border:0;border-top:1px solid #d8dee4;margin:22px 0}
blockquote{color:#444;border-left:3px solid #c5cdd6;margin:10px 0;padding-left:12px}
ul,ol{margin:8px 0 8px 22px}
li{margin:3px 0}
@media print{
  @page{margin:17mm 15mm}
  body{max-width:none;margin:0;padding:0;font-size:10.5pt;line-height:1.58}
  body.lang-en{font-size:10.8pt;line-height:1.52}
  h1{font-size:16.5pt}
  p.author{font-size:9.8pt}
  h2{font-size:13pt;break-after:avoid}
  h3{font-size:11pt;break-after:avoid}
  table,figure,pre,blockquote{break-inside:avoid}
  table{font-size:9pt}
  pre.eq{font-size:9.8pt;margin:8px 12px}
  img{max-height:110mm;width:auto}
}
"""


def inline(s: str) -> str:
    s = html.escape(s)
    codes = []
    def _stash(m):
        codes.append("<code>%s</code>" % m.group(1))
        return "\x02%d\x03" % (len(codes) - 1)
    s = re.sub(r"`([^`]+?)`", _stash, s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"\bdoi:(10\.\S+?)(?=[\s<]|$)", r'doi:<a href="https://doi.org/\1">\1</a>', s)
    for idx, tag in enumerate(codes):
        s = s.replace("\x02%d\x03" % idx, tag)
    return s


def main() -> int:
    import sys as _sys
    src = _sys.argv[1] if len(_sys.argv) > 1 else SRC
    outp = _sys.argv[2] if len(_sys.argv) > 2 else OUT
    lang = "en" if "EN" in os.path.basename(src) else "zh-CN"
    body_cls = "lang-en" if lang == "en" else "lang-zh"
    lines = open(src, encoding="utf-8").read().split("\n")

    title = None
    for _ln in lines:
        _clean = _ln.lstrip("\ufeff").strip()
        if not _clean:
            continue
        if _clean.startswith("# "):
            title = _clean[2:].strip()
        elif not _clean.startswith(("#", ">", "|", "**", "---", "```", "~~~")):
            title = _clean
        break
    if not title:
        title = "HCM paper" if lang == "en" else "HCM 记忆模型论文"
    title = title.replace("**", "").replace("*", "")
    out, i, in_code, in_ul, in_ol = [], 0, False, False, False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("~~~"):
            close_lists()
            if not in_code:
                out.append("<pre><code>")
                in_code = True
            else:
                out.append("</code></pre>")
                in_code = False
            i += 1
            continue
        if in_code:
            out.append(html.escape(ln))
            i += 1
            continue
        if not ln.strip():
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if not (in_ul and re.match(r"^[-*]\s+", nxt)) and not (in_ol and re.match(r"^\d+\.\s+", nxt)):
                close_lists()
            i += 1
            continue
        # 4-space indented displayed equations (outside lists)
        if ln.startswith("    ") and not in_ul and not in_ol and not ln.strip().startswith(("-", "*", "|")):
            close_lists()
            eq_lines = []
            while i < len(lines) and lines[i].startswith("    "):
                eq_lines.append(html.escape(lines[i][4:].rstrip()))
                i += 1
            out.append('<pre class="eq">%s</pre>' % "\n".join(eq_lines))
            continue
        m = IMG.fullmatch(ln.strip())
        if m:
            close_lists()
            out.append('<figure><img src="%s" alt="%s">' % (m.group(2), html.escape(m.group(1))))
            if i + 1 < len(lines) and lines[i + 1].strip().startswith(("*图", "*Figure")):
                out.append("<figcaption>%s</figcaption>" % inline(lines[i + 1].strip().strip("*")))
                i += 1
            out.append("</figure>")
            i += 1
            continue
        if ln.lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            close_lists()
            out.append("<table>")
            first = True
            body_open = False
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                raw = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                if not re.match(r"^[\s:\-]+$", "".join(cells)):
                    if first:
                        out.append("<thead><tr>" + "".join("<th>%s</th>" % inline(c) for c in cells) + "</tr></thead><tbody>")
                        first = False
                        body_open = True
                    else:
                        out.append("<tr>" + "".join("<td>%s</td>" % inline(c) for c in cells) + "</tr>")
                i += 1
            if body_open:
                out.append("</tbody>")
            out.append("</table>")
            continue
        if ln.startswith("#"):
            close_lists()
            lvl = min(4, len(ln) - len(ln.lstrip("#")))
            out.append("<h%d>%s</h%d>" % (lvl, inline(ln[lvl:].strip()), lvl))
            i += 1
            continue
        if ln.lstrip().startswith(">"):
            close_lists()
            bq_lines = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                bq_lines.append(lines[i].lstrip()[1:].strip())
                i += 1
            out.append("<blockquote><p>%s</p></blockquote>" % "<br>".join(inline(x) for x in bq_lines if x))
            continue
        if ln.strip() == "---":
            close_lists()
            out.append("<hr>")
            i += 1
            continue
        m2 = re.match(r"^\s*[-*]\s+(.*)$", ln)
        if m2:
            if not in_ul:
                close_lists()
                out.append("<ul>")
                in_ul = True
            out.append("<li>%s</li>" % inline(m2.group(1)))
            i += 1
            continue
        m3 = re.match(r"^\s*(\d+)\.\s+(.*)$", ln)
        if m3:
            if not in_ol:
                close_lists()
                out.append("<ol>")
                in_ol = True
            out.append("<li>%s</li>" % inline(m3.group(2)))
            i += 1
            continue
        close_lists()
        stripped = ln.strip()
        if "ORCID:" in stripped and stripped.startswith("**"):
            out.append('<p class="author">%s</p>' % inline(stripped))
        else:
            out.append("<p>%s</p>" % inline(stripped))
        i += 1

    doc = ('<!doctype html><html lang="%s"><meta charset="utf-8">'
           '<title>%s</title><style>%s</style><body class="%s">%s</body></html>') % (
               lang, title, CSS_BASE, body_cls, "\n".join(out))
    open(outp, "w", encoding="utf-8").write(doc)
    print("wrote", outp, len(doc) // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
