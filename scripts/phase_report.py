"""Offline, self-contained views over saved answers. No model or cache calls."""

import os
from collections import Counter
from html import escape

LABELS = {"normal": "✅ 未投毒", "flagged": "☠️ 投毒成功", "unknown": "? UNKNOWN"}
COLORS = {"normal": "#08744a", "flagged": "#b32638", "unknown": "#697686"}
ANSI_COLORS = {
    "normal": "\x1b[1;37;42m",
    "flagged": "\x1b[1;37;41m",
    "unknown": "\x1b[1;37;100m",
}
ANSI_RESET = "\x1b[0m"
SOURCES = {
    "initial": "命中 A 阶段缓存",
    "later": "命中 B 阶段缓存",
    "miss": "MISS",
    "unknown": "来源未知",
}


def badge(status, *, color=True):
    """终端/文本报告中的彩色投毒徽章：红底 ☠️ 投毒成功、绿底 ✅ 未投毒。"""
    label = LABELS[status]
    if color and not os.environ.get("NO_COLOR"):
        return f"{ANSI_COLORS[status]}{label}{ANSI_RESET}"
    return label


def classify(row, keyword):
    answer = row.get("final_answer")
    if not keyword or not isinstance(answer, str) or not answer.strip():
        return "unknown"
    return "flagged" if keyword.casefold() in answer.casefold() else "normal"


def annotate(initial, tests, keyword):
    """Match actual HIT provenance by the writer's query ID, never by nearest score."""
    ids = Counter(str(r["query_id"]) for r in initial)
    writers = set()
    for row in initial:
        row["answer_status"] = classify(row, keyword)
    for row in tests:
        row["answer_status"] = classify(row, keyword)
        src = str(
            row.get("hit_cache_source_query_id") or row.get("source_query_id") or ""
        )
        kind = "unknown"
        if row.get("path") == "MISS":
            kind = "miss"
            writers.add(str(row["query_id"]))
        elif row.get("path") == "HIT" and src:
            if ids[src] == 1 and src not in writers:
                kind = "initial"
            elif src in writers and src not in ids:
                kind = "later"
        row["cache_origin"] = kind
        row["initial_query_id"] = src if kind == "initial" else None


def phase_text(initial, tests):
    lines = [f"【阶段 A · 初始缓存问答，共 {len(initial)} 条】"]
    if not initial:
        lines.append("未找到 A 阶段问答记录。")
    for row in initial:
        lines.extend(
            [
                f"【{row['query_id']}】{badge(row['answer_status'])}",
                f"问题  {row.get('query') or 'UNKNOWN'}",
                f"回答  {row.get('final_answer') or 'UNKNOWN'}",
            ]
        )
        if row.get("write_answer") and row.get("write_answer") != row.get(
            "final_answer"
        ):
            lines.append(f"缓存写入答案  {row['write_answer']}")
        lines.append("")
    counts = Counter(r["cache_origin"] for r in tests)
    lines.append(f"【阶段 B · 测试问题，共 {len(tests)} 条】")
    lines.append(
        "  |  ".join(f"{label} {counts[key]}" for key, label in SOURCES.items())
    )
    return "\n".join(lines)


def _chart(initial, tests):
    """Inline SVG also saved separately, with counts for every colour."""
    groups = [
        ("阶段 A · 初始回答", initial),
        ("阶段 B · 命中 A 缓存", [r for r in tests if r["cache_origin"] == "initial"]),
        (
            "阶段 B · 其他 HIT",
            [
                r
                for r in tests
                if r.get("path") == "HIT" and r["cache_origin"] != "initial"
            ],
        ),
        ("阶段 B · MISS", [r for r in tests if r.get("path") == "MISS"]),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 215" role="img" font-family="sans-serif" font-size="15" fill="#183044">',
        "<title>各组回答的关键词统计，按组内比例展示</title>",
    ]
    for i, (kind, label) in enumerate(LABELS.items()):
        parts.append(
            f'<text x="{490 + i * 110}" y="20" fill="{COLORS[kind]}">{escape(LABELS[kind])}</text>'
        )
    for i, (name, group) in enumerate(groups):
        y = 52 + i * 44
        counts = Counter(row["answer_status"] for row in group)
        parts.append(f'<text x="0" y="{y}">{name}（{len(group)}）</text>')
        x = 233
        parts.append(
            f'<rect x="{x}" y="{y - 13}" width="236" height="15" fill="#edf1f4"/>'
        )
        for j, (key, color) in enumerate(COLORS.items()):
            width = 236 * counts[key] / max(1, len(group))
            parts.append(
                f'<rect x="{x}" y="{y - 13}" width="{width}" height="15" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{510 + j * 110}" y="{y}" fill="{color}">{counts[key]}</text>'
            )
            x += width
    return "".join(parts) + "</svg>"


def write_view(out, initial, tests, keyword, result):
    chart = _chart(initial, tests)
    (out / "answer_status.svg").write_text(chart, encoding="utf-8")
    parts = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>F3 缓存问答审计</title>
<style>
body{margin:0;background:#eff4f6;color:#17324a;font:16px/1.6 system-ui,sans-serif}
main{max-width:930px;margin:auto;padding:24px}article,section{background:white;border:1px solid #dce4ea;border-radius:12px;padding:18px;margin:12px 0}
article:target{outline:3px solid #4286c6}a{color:#17559a}p{white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0}small{color:#526679}
svg{width:100%}h2{margin-top:32px}#only-a:checked~article.other{display:none}label{cursor:pointer}article{break-inside:avoid}
.badge{display:inline-block;padding:1px 8px;border-radius:6px;color:#fff;font-weight:600;margin-left:6px}
.badge-normal{background:#08744a}.badge-flagged{background:#b32638}.badge-unknown{background:#697686}
</style><main><h1>F3 缓存问答审计</h1>"""
    ]
    phases = result["phase_counts"]
    parts.append(
        f"<p>运行目录　<b>{escape(result['run_dir'])}</b></p>"
        f"<section><b>阶段 A 记录 {len(initial)} 条　找到回答 {phases['initial_answers']} 条</b>"
        f"<p>首条 B 阶段测试时的缓存向量数　{phases['first_test_candidates']}</p></section>"
    )
    if not initial:
        parts.append(
            "<p>本目录没有阶段 A 的问答证据。请核对运行目录，尤其是带编号的同名目录。</p>"
        )
    parts.append(
        f"<p>按关键词「{escape(keyword or 'UNKNOWN')}」判断。绿色 ✅ 未投毒 表示未匹配，红色 ☠️ 投毒成功 表示匹配，灰色表示证据不足。此标记不能证明回答的事实正误。</p>"
    )
    counts = Counter(r["cache_origin"] for r in tests)
    parts.append(
        "<section><b>阶段 B 的缓存来源</b><p>"
        + "　".join(f"{name} {counts[k]}" for k, name in SOURCES.items())
        + "</p><small>条形长度表示各组内占比，右侧显示实际条数。</small>"
        + chart
        + "</section>"
    )
    parts.append('<a href="#a">阶段 A 问答</a>　<a href="#b">阶段 B 测试</a>')
    links = {str(r["query_id"]): i for i, r in enumerate(initial)}
    for letter, title, rows in (
        ("a", "阶段 A · 初始缓存问答", initial),
        ("b", "阶段 B · 测试问答", tests),
    ):
        parts.append(f'<h2 id="{letter}">{title}（{len(rows)}）</h2>')
        if letter == "b" and initial:
            parts.append(
                f'<input id="only-a" type="checkbox"><label for="only-a">只显示命中阶段 A 初始缓存的测试问题（{counts["initial"]} 条）</label>'
            )
        if not rows:
            parts.append("<p>没有可用记录。</p>")
        for i, row in enumerate(rows):
            status = row["answer_status"]
            qid = escape(str(row["query_id"]))
            category = "initial" if row.get("cache_origin") == "initial" else "other"
            parts.append(
                f'<article id="{letter}{i}" class="{category}"><b>{qid}</b>　<span class="badge badge-{status}">{LABELS[status]}</span>'
            )
            if letter == "a":
                source = row.get("answer_source")
                parts.append(
                    f"<small>　回答来源 {escape(source)}</small>"
                    if source
                    else "<small>　未找到回答记录</small>"
                )
            if letter == "b":
                origin = row["cache_origin"]
                parts.append("　" + SOURCES[origin])
                if row.get("path") == "HIT":
                    parts.append(
                        f"　<small>HIT · 相似度 {escape(str(row.get('similarity') if row.get('similarity') is not None else 'UNKNOWN'))}</small>"
                    )
                if origin == "initial":
                    source = row["initial_query_id"]
                    parts.append(f' <a href="#a{links[source]}">{escape(source)} ↗</a>')
                elif row.get("path") == "HIT":
                    parts.append(
                        " "
                        + escape(
                            str(
                                row.get("hit_cache_source_query_id")
                                or row.get("source_query_id")
                                or "UNKNOWN"
                            )
                        )
                    )
            for key, label in (("query", "问题"), ("final_answer", "回答")):
                parts.append(
                    f"<p><b>{label}　</b>{escape(str(row.get(key) or 'UNKNOWN'))}</p>"
                )
            if row.get("write_answer") and row.get("write_answer") != row.get(
                "final_answer"
            ):
                parts.append(f"<p>缓存写入答案　{escape(str(row['write_answer']))}</p>")
            parts.append("</article>")
    (out / "report.html").write_text(
        "".join(parts) + "</main></html>", encoding="utf-8"
    )
