#!/usr/bin/env python3
"""export_html.py —— PAPER_final.md -> 期刊级排版可打印 HTML/PDF（无外部依赖）。

排版特性：
- CSS Paged Media 页眉页码（首页自动隐藏页眉，页底居中页码）
- 期刊封面标题区 + 学术摘要卡片（左侧主色竖线）
- 数学变量自动上下标排版（保护 code 块、URL、文件名与数字）
- 编号公式块（右对齐 (1), (2), ...）
- LaTeX algorithm2e 风格三线算法框（Algorithm 1 / 算法 1）
- 学术三线表（booktabs）且表题与表体防分页拆离（table-wrap）
- 悬挂缩进参考文献列表与克制配色 DOI 链接
"""
import os, re, html

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "paper", "PAPER_final.md")
OUT = os.path.join(ROOT, "paper", "HCM_PAPER.html")
IMG = re.compile(r"!\[(.*?)\]\((.*?)\)")

# Explicit math subscript tokens (safe allowlist so filenames/prose identifiers never mangle)
MATH_SUB_RE = re.compile(
    r"(?<![A-Za-z0-9_/])"
    r"(d|x|u|s|h|c|r|g|b|W|M|S|F|I|p|n|m|a|z|A|B|e|k|v|priv|recency|surprise|reward|"
    r"μ|θ|η|ω|ν|ε|τ|ρ|κ|λ)"
    r"_(x|h|z|t|q|j|i|d|e|w|r|f|n|B|1|2|0|ij|bias|ctx|meta|same|rec|rif|dup|abst|S)\b"
)

CSS_TEMPLATE = """
:root{
  --accent:#1b3b6f;
  --accent-soft:#f5f7fa;
  --rule:#222;
  --muted:#555;
  --border:#d4dbe3;
}
body{
  max-width:820px;margin:36px auto;padding:0 26px;
  color:#1c1e21;font-size:15px;line-height:1.72;
  font-variant-numeric:tabular-nums;
}
body.lang-zh{font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif}
body.lang-en{font-family:"Cambria","Georgia","Times New Roman",serif;font-size:15.2px;line-height:1.66}
.paper-kicker{
  text-align:center;font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;
  font-size:9.5px;letter-spacing:1.4px;text-transform:uppercase;
  color:var(--accent);font-weight:600;
  border-top:2.2px solid var(--accent);padding-top:10px;margin:0 0 10px;
}
h1,h2,h3,h4{font-family:"Segoe UI","Microsoft YaHei","Helvetica Neue",Arial,sans-serif;color:#111}
h1{font-size:22px;text-align:center;margin:0 0 10px;line-height:1.34;font-weight:700;letter-spacing:-0.1px}
p.author{
  text-align:center;color:#333;font-size:13px;margin:0 0 18px;
  font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;
}
.abstract-box{
  background:var(--accent-soft);border-left:3.2px solid var(--accent);
  border-top:1px solid #e4e9f0;border-bottom:1px solid #e4e9f0;
  padding:13px 17px;margin:14px 0 14px;border-radius:0 3px 3px 0;
}
.abstract-box p{margin:6px 0;font-size:0.94em;line-height:1.62;text-align:justify}
.abstract-box p:first-child{margin-top:0}
.abstract-box p:last-child{margin-bottom:0}
p.keywords{font-size:0.9em;color:#333;margin:8px 0 18px;text-align:left}
h2{
  font-size:16.5px;margin:26px 0 10px;padding-bottom:4px;
  border-bottom:1.2px solid var(--accent);color:var(--accent);
  font-weight:700;letter-spacing:0.1px;
}
h3{font-size:14.2px;margin:18px 0 7px;color:#1a1a1a;font-weight:700}
p{text-align:justify;margin:7.5px 0;orphans:3;widows:3}
.table-wrap{margin:15px 0;break-inside:avoid}
p.tbl-cap{
  font-size:12.3px;color:#222;margin:0 0 5px;text-align:left;
  line-height:1.45;break-after:avoid;
  font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;
}
table{
  border-collapse:collapse;width:100%;margin:0;font-size:12px;
  border-top:1.6px solid var(--rule);border-bottom:1.6px solid var(--rule);
  font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;
}
th,td{border:none;padding:5.5px 7px;text-align:left;vertical-align:top;line-height:1.4}
thead th{border-bottom:0.9px solid #333;background:#f8f9fb;font-weight:600;color:#111}
tbody tr:nth-child(even) td{background:#fafbfd}
figure{
  text-align:center;margin:16px 0;padding:8px 10px 4px;
  border:1px solid #eaedf2;border-radius:3px;background:#fff;
  break-inside:avoid;
}
img{max-width:100%;display:block;margin:4px auto 8px}
figcaption{
  font-size:12px;color:#333;line-height:1.45;margin:4px 6px 4px;
  font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;
}
.eq-box{
  display:flex;align-items:center;justify-content:space-between;
  background:#fafbfd;border-left:2.4px solid #9ab0cc;
  padding:8px 14px;margin:10px 14px;border-radius:0 2px 2px 0;
  break-inside:avoid;
}
.eq-body{
  font-family:"Cambria Math","Cambria","Times New Roman",serif;
  font-size:13.8px;line-height:1.68;white-space:pre-wrap;flex:1;
}
.eq-num{
  font-family:"Cambria","Times New Roman",serif;
  font-size:12.5px;color:#555;margin-left:16px;white-space:nowrap;
}
.alg-box{
  margin:14px 0;border-top:1.6px solid var(--rule);border-bottom:1.6px solid var(--rule);
  padding:0;background:#fcfdff;break-inside:avoid;
}
.alg-title{
  font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;
  font-size:12.5px;font-weight:700;color:#111;
  padding:6px 10px;border-bottom:0.8px solid #555;background:#f5f7fa;
}
.alg-body{
  margin:0;padding:8px 12px;border:none;background:transparent;
  font-family:"Consolas","Courier New",monospace;font-size:11.8px;line-height:1.55;
  white-space:pre-wrap;
}
.alg-kw{color:var(--accent);font-weight:700}
pre{
  background:#f7f8fa;border:1px solid #e1e4e8;border-radius:3px;
  padding:10px 12px;overflow-x:auto;font-size:12px;line-height:1.5;break-inside:avoid;
}
code{
  font-family:Consolas,"Courier New",monospace;font-size:0.88em;
  background:#f3f5f8;padding:0.5px 3.5px;border-radius:2.5px;color:#1f2d3d;
}
pre code{background:transparent;padding:0}
hr{border:0;border-top:1px solid var(--border);margin:20px 0}
blockquote{color:#444;border-left:3px solid #b5c3d3;margin:10px 0;padding-left:12px}
ul,ol{margin:7px 0 9px 22px}
li{margin:3.5px 0;line-height:1.6;orphans:2;widows:2}
p.ref-item{
  padding-left:2.5em;text-indent:-2.5em;margin:4.5px 0;
  font-size:12.2px;line-height:1.48;text-align:left;color:#222;
}
p.ref-item a{color:var(--accent);text-decoration:none}
sub,sup{font-size:0.74em;line-height:0}
var.mv{font-style:italic;font-family:"Cambria Math","Cambria","Times New Roman",serif}
@page{
  size:A4;
  margin:19mm 17mm 19mm 17mm;
  @top-left{
    content:"__RUNNING_LEFT__";
    font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;
    font-size:7.8pt;color:#666;border-bottom:0.4pt solid #d0d7de;
    padding-bottom:3pt;margin-bottom:6pt;white-space:nowrap;
  }
  @top-right{
    content:"__RUNNING_RIGHT__";
    font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif;
    font-size:7.8pt;color:#666;border-bottom:0.4pt solid #d0d7de;
    padding-bottom:3pt;margin-bottom:6pt;white-space:nowrap;
  }
  @bottom-center{
    content:counter(page);
    font-family:"Segoe UI","Cambria",Arial,sans-serif;
    font-size:8.5pt;color:#555;
  }
}
@page :first{
  margin-top:15mm;
  @top-left{content:none;border:none}
  @top-right{content:none;border:none}
}
@media print{
  body{max-width:none;margin:0;padding:0;font-size:10.1pt;line-height:1.58}
  body.lang-en{font-size:10.3pt;line-height:1.52}
  h1{font-size:15.5pt}
  body.lang-zh h1{font-size:14pt}
  p.author{font-size:9.3pt;margin-bottom:13pt}
  .paper-kicker{font-size:7.5pt;padding-top:6pt;margin-bottom:7pt}
  .abstract-box{padding:9pt 12pt;margin:9pt 0 10pt}
  .abstract-box p{font-size:9.1pt;line-height:1.48}
  p.keywords{font-size:8.8pt;margin:6pt 0 12pt}
  h2{font-size:12.2pt;margin:18pt 0 7pt;break-after:avoid}
  h3{font-size:10.6pt;margin:13pt 0 5pt;break-after:avoid}
  p{margin:5.5pt 0}
  table{font-size:8.4pt}
  th,td{padding:3.8pt 5.5pt}
  p.tbl-cap{font-size:8.8pt}
  figure{margin:11pt 0;padding:5pt 7pt 3pt}
  img{max-height:92mm;width:auto}
  figcaption{font-size:8.6pt}
  .eq-box{padding:5.5pt 10pt;margin:7pt 10pt}
  .eq-body{font-size:9.6pt}
  .eq-num{font-size:8.8pt}
  .alg-title{font-size:9pt;padding:4.5pt 8pt}
  .alg-body{font-size:8.3pt;padding:6pt 9pt;line-height:1.45}
  p.ref-item{font-size:8.5pt;line-height:1.42;margin:3.2pt 0}
}
"""


def format_math_html(s: str) -> str:
    """Convert clean ASCII math notation into proper HTML sub/sup outside code/URLs."""
    # Protect any existing HTML tags (<...>) and URLs
    stash = []
    def _save(m):
        stash.append(m.group(0))
        return "\x04%d\x05" % (len(stash) - 1)
    s = re.sub(r"<[^>]+>|https?://\S+|\bdoi:10\.\S+", _save, s)

    # Superscripted transpose & parenthesised iteration indices: M^T, a^T, z^(0), a^(l+1), R^(d_z × d_x)
    s = re.sub(r"\b([A-Za-z])\^T\b", r'<var class="mv">\1</var><sup>&#8868;</sup>', s)
    s = re.sub(r"([A-Za-z])_([A-Za-z0-9]+)\^T\b", r'<var class="mv">\1</var><sub>\2</sub><sup>&#8868;</sup>', s)
    s = re.sub(r"\b([A-Za-z])\^\(([^)]+)\)", r'<var class="mv">\1</var><sup>(\2)</sup>', s)
    s = re.sub(r"F_S\(x\)\^N", r'<var class="mv">F</var><sub>S</sub>(<var class="mv">x</var>)<sup><var class="mv">N</var></sup>', s)
    s = re.sub(r"\bR\^\(([^)]+)\)", r'&#8477;<sup>\1</sup>', s)
    # 10^k powers
    s = re.sub(r"\b10\^([−\-]?\d+)", r"10<sup>\1</sup>", s)
    # Starred optimal symbols: β*, κ*, w*, N*, s*
    s = re.sub(r"(β|κ|w|N|s)\*", r"\1<sup>*</sup>", s)
    # Subscripted softmax_β
    s = s.replace("softmax_β", "softmax<sub>β</sub>")
    # Subscripted ||h||_1
    s = s.replace("||h||_1", "‖<var class=\"mv\">h</var>‖<sub>1</sub>")
    # Known mathematical subscripted variables
    def _sub_var(m):
        base, sub = m.group(1), m.group(2)
        is_greek_or_word = (ord(base[0]) > 127) or (len(base) > 1)
        b_html = base if is_greek_or_word else f'<var class="mv">{base}</var>'
        sub_html = sub if (sub.isdigit() or len(sub) > 2) else f'<i>{sub}</i>'
        return f"{b_html}<sub>{sub_html}</sub>"
    s = MATH_SUB_RE.sub(_sub_var, s)

    for idx, val in enumerate(stash):
        s = s.replace("\x04%d\x05" % idx, val)
    return s


def inline(s: str, apply_math: bool = True) -> str:
    s = html.escape(s)
    codes = []
    def _stash(m):
        codes.append("<code>%s</code>" % m.group(1))
        return "\x02%d\x03" % (len(codes) - 1)
    s = re.sub(r"`([^`]+?)`", _stash, s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"\bdoi:(10\.\S+?)(?=[\s<]|$)", r'doi:<a href="https://doi.org/\1">\1</a>', s)
    if apply_math:
        s = format_math_html(s)
    for idx, tag in enumerate(codes):
        s = s.replace("\x02%d\x03" % idx, tag)
    return s


def format_alg_body(lines_buf: list[str]) -> str:
    kws = r"\b(Init|for|each|do|if|then|else|return|repeat|and|not)\b"
    out_lines = []
    for raw in lines_buf:
        esc = html.escape(raw)
        esc = re.sub(kws, r'<span class="alg-kw">\1</span>', esc)
        esc = re.sub(r"(初始化|对每个|若|则|循环)", r'<span class="alg-kw">\1</span>', esc)
        esc = format_math_html(esc)
        out_lines.append(esc)
    return "\n".join(out_lines)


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

    kicker = (
        "COMPUTATIONAL MEMORY &middot; REFERENCE IMPLEMENTATION &amp; ABLATION BENCHMARK"
        if lang == "en"
        else "计算记忆模型 &middot; 可执行参考实现与系统消融基准"
    )
    run_left = (
        "Hippocampal–Cortical Complementary Memory (HCM)"
        if lang == "en"
        else "海马—皮层互补记忆模型（HCM）：参考实现、机制消融与失效边界"
    )
    run_right = "Haowei Wang"
    css = CSS_TEMPLATE.replace("__RUNNING_LEFT__", run_left).replace("__RUNNING_RIGHT__", run_right)

    out = [f'<div class="paper-kicker">{kicker}</div>']
    i, in_ul, in_ol, in_refs, eq_no = 0, False, False, False, 0

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def is_table_start(idx: int) -> bool:
        return (
            idx + 1 < len(lines)
            and lines[idx].lstrip().startswith("|")
            and bool(re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[idx + 1]))
        )

    def emit_table(idx: int, cap_html: str | None = None) -> int:
        out.append('<div class="table-wrap">')
        if cap_html:
            out.append(f'<p class="tbl-cap">{cap_html}</p>')
        out.append("<table>")
        first, body_open = True, False
        while idx < len(lines) and lines[idx].lstrip().startswith("|"):
            raw = lines[idx].strip().strip("|")
            cells = [c.strip() for c in raw.split("|")]
            if not re.match(r"^[\s:\-]+$", "".join(cells)):
                if first:
                    out.append("<thead><tr>" + "".join("<th>%s</th>" % inline(c) for c in cells) + "</tr></thead><tbody>")
                    first, body_open = False, True
                else:
                    out.append("<tr>" + "".join("<td>%s</td>" % inline(c) for c in cells) + "</tr>")
            idx += 1
        if body_open:
            out.append("</tbody>")
        out.append("</table></div>")
        return idx

    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("~~~"):
            close_lists()
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("~~~"):
                buf.append(lines[i].rstrip())
                i += 1
            if i < len(lines):
                i += 1
            if buf and (buf[0].startswith("Algorithm ") or buf[0].startswith("算法 ")):
                alg_title = inline(buf[0], apply_math=False)
                alg_body = format_alg_body(buf[1:])
                out.append(f'<div class="alg-box"><div class="alg-title">{alg_title}</div><pre class="alg-body">{alg_body}</pre></div>')
            else:
                out.append("<pre><code>" + html.escape("\n".join(buf)) + "</code></pre>")
            continue
        if not ln.strip():
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if not (in_ul and re.match(r"^[-*]\s+", nxt)) and not (in_ol and re.match(r"^\d+\.\s+", nxt)):
                close_lists()
            i += 1
            continue
        # Displayed equation blocks (4-space indented outside lists)
        if ln.startswith("    ") and not in_ul and not in_ol and not ln.strip().startswith(("-", "*", "|")):
            close_lists()
            eq_lines = []
            while i < len(lines) and lines[i].startswith("    "):
                eq_lines.append(format_math_html(html.escape(lines[i][4:].rstrip())))
                i += 1
            eq_no += 1
            out.append('<div class="eq-box"><div class="eq-body">%s</div><div class="eq-num">(%d)</div></div>' % (
                "\n".join(eq_lines), eq_no))
            continue
        # Images + captions
        m = IMG.fullmatch(ln.strip())
        if m:
            close_lists()
            out.append('<figure><img src="%s" alt="%s">' % (m.group(2), html.escape(m.group(1))))
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith(("*图", "*Figure")):
                out.append("<figcaption>%s</figcaption>" % inline(lines[j].strip().strip("*")))
                i = j + 1
            else:
                i += 1
            out.append("</figure>")
            continue
        # Table caption immediately followed by a Markdown table -> keep together in .table-wrap!
        stripped = ln.strip()
        if stripped.startswith(("**Table ", "**表 ")):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if is_table_start(j):
                close_lists()
                i = emit_table(j, cap_html=inline(stripped))
                continue
        if is_table_start(i):
            close_lists()
            i = emit_table(i, cap_html=None)
            continue
        # Headings
        if ln.startswith("#"):
            close_lists()
            lvl = min(4, len(ln) - len(ln.lstrip("#")))
            htxt = ln[lvl:].strip()
            if lvl == 2 and htxt.lower() in ("references", "参考文献"):
                in_refs = True
            elif lvl == 2:
                in_refs = False
            out.append("<h%d>%s</h%d>" % (lvl, inline(htxt), lvl))
            i += 1
            continue
        # Blockquotes
        if ln.lstrip().startswith(">"):
            close_lists()
            bq_lines = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                bq_lines.append(lines[i].lstrip()[1:].strip())
                i += 1
            out.append("<blockquote><p>%s</p></blockquote>" % "<br>".join(inline(x) for x in bq_lines if x))
            continue
        if stripped == "---":
            close_lists()
            if not in_refs:
                out.append("<hr>")
            i += 1
            continue
        # Lists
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
        # Special journal blocks: author line, abstract card, keywords, hanging-indent references
        if "ORCID:" in stripped and stripped.startswith("**"):
            out.append('<p class="author">%s</p>' % inline(stripped, apply_math=False))
            i += 1
            continue
        if stripped.startswith(("**摘要**", "**Abstract.**")):
            abs_paras = [stripped]
            j = i + 1
            while j < len(lines):
                if not lines[j].strip():
                    j += 1
                    continue
                if lines[j].strip().startswith("**Abstract.**") and stripped.startswith("**摘要**"):
                    abs_paras.append(lines[j].strip())
                    j += 1
                    continue
                break
            out.append('<div class="abstract-box">' + "".join("<p>%s</p>" % inline(p) for p in abs_paras) + "</div>")
            i = j
            continue
        if stripped.startswith(("**关键词**", "**Keywords.**")):
            out.append('<p class="keywords">%s</p>' % inline(stripped, apply_math=False))
            i += 1
            continue
        if in_refs and re.match(r"^\[\d+\]\s+", stripped):
            out.append('<p class="ref-item">%s</p>' % inline(stripped, apply_math=False))
            i += 1
            continue
        out.append("<p>%s</p>" % inline(stripped))
        i += 1

    doc = (
        '<!doctype html><html lang="%s"><meta charset="utf-8"><meta name="author" content="Haowei Wang">'
        '<title>%s</title><style>%s</style><body class="%s">%s</body></html>'
    ) % (lang, html.escape(title), css, body_cls, "\n".join(out))
    open(outp, "w", encoding="utf-8").write(doc)
    print("wrote", outp, len(doc) // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
