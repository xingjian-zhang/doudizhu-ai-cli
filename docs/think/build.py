"""Regenerate the standalone HTML from the reviewed Chinese essay and excerpts."""

from pathlib import Path
import html
import json
import re
import sys

from markdown_it import MarkdownIt

root = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv) > 1 else root.parent / "retrospective.zh.md"
md = source.read_text()
md = md.replace(
    "](../research/",
    "](https://github.com/xingjian-zhang/doudizhu-ai-cli/blob/9fc429f/research/",
)
title, body = md.split("\n", 1)
title = title[2:]
doc = MarkdownIt("commonmark", {"html": True}).enable("table").render(body)
toc = []


def anchor(match):
    label = match[1]
    index = len(toc) + 1
    toc.append(f'<a href="#c{index}"><small>{index:02}</small>{label}</a>')
    return f'<h2 id="c{index}"><span>{index:02}</span>{label}</h2>'


doc = re.sub(r"<h2>(.*?)</h2>", anchor, doc)
doc = doc.replace(
    "<table>",
    '<div class="scroll" tabindex="0" role="region" aria-label="数据表格"><table>',
).replace("</table>", "</table></div>")
doc = re.sub(
    r"<!-- widget:(\w+) -->", r'<section class="lab" id="\1" hidden></section>', doc
)
data = json.loads((root / "excerpts.json").read_text())


def asset(name):
    return (root / name).read_text()


payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
    "<", r"\u003c"
)
page = f"""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · 斗地主实验笔记</title>
<style>{asset("reading.css")}</style>
<body id="top"><div id="progress"></div>
<header><a href="#top">♠　斗地主实验笔记</a><a href="#contents">目录 ↓</a></header>
<main><div class="kicker">出牌 · 猜牌 · 复盘　 /　2026 年 12 月</div>
<h1>{title}</h1>
<nav id="contents" aria-label="章节"><details><summary>阅读目录</summary>{"".join(toc)}</details></nav>
<article>{doc}</article>
<footer><a href="#top">回到开头 ↑</a></footer></main>
<script>const samples = {payload};\n{asset("read.js")}</script></body></html>"""
(root / "index.html").write_text(page)
