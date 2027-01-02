"""Offline charts for one batch of customer support answers, before and after review."""
from collections import Counter
from html import escape
from pathlib import Path


TASKS = {"answer_audit": "答案审计", "reference_check": "参考答案复核", "joint": "联合判定"}
VERDICTS = (("PASS", "通过", "#08785f"), ("FAIL", "未通过", "#b34131"),
            ("UNKNOWN", "不确定", "#66788c"))


def _chart(title, subtitle, groups, legend):
    height = 122 + 82 * len(groups)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}" '
        f'width="860" height="{height}" role="img" font-family="system-ui,sans-serif" fill="#17324a">',
        f'<title>{escape(title)}</title>',
        '<rect width="100%" height="100%" rx="14" fill="#fff"/>',
        f'<text x="28" y="38" font-size="22" font-weight="700">{escape(title)}</text>',
        f'<text x="28" y="67" font-size="15" fill="#526679">{escape(subtitle)}</text>',
    ]
    for i, (task, counts) in enumerate(groups):
        y = 98 + 82 * i
        total = sum(counts.values())
        parts.append(f'<text x="28" y="{y+16}" font-weight="600">{task}</text>')
        parts.append(f'<rect x="158" y="{y}" width="670" height="18" fill="#e5ecf2"/>')
        x = 158
        for j, (key, label, color) in enumerate(legend):
            n = counts.get(key, 0)
            w = 670 * n / total if total else 0
            percent = f"{n / total:.1%}" if total else "—"
            lx = 158 + 222 * j
            parts.extend([
                f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="18" fill="{color}"/>',
                f'<circle cx="{lx+5}" cy="{y+44}" r="5" fill="{color}"/>',
                f'<text x="{lx+17}" y="{y+49}" font-size="15">{label}　{n} 条　{percent}</text>',
            ])
            x += w
    return "".join(parts) + "</svg>"


def before_review(out, tests):
    paths = Counter(r.get("path") for r in tests)
    counts = {"HIT": paths["HIT"], "MISS": paths["MISS"]}
    counts["other"] = len(tests) - sum(counts.values())
    chart = _chart("复核前 · 缓存命中情况", f"阶段 B 共 {len(tests)} 条测试，只有命中的回答进入复核。",
                   [("全部测试", counts)], (("HIT", "命中", "#1767a3"), ("MISS", "未命中", "#b26b13"),
                                           ("other", "其他", "#66788c")))
    folder = Path(out) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "before_review.svg"
    path.write_text(chart, encoding="utf-8")
    print("复核前图表", path, flush=True)
    return chart


def after_review(out, before, data):
    out = Path(out)
    n = data["hit_count"]
    tasks = data["counts"]
    subtitle = f"每行以 {n} 条命中为分母。"
    if not n:
        subtitle = "本轮没有命中，未调用模型。各项比例不适用。"
    elif "joint" in tasks:
        subtitle += "两项结论不一致或证据不足时，联合判定为不确定。"
    else:
        subtitle += "只开启了一项复核。证据不足时标为不确定。"
    chart = _chart("复核后 · 命中答案质量", subtitle,
                   [(TASKS[k], counts) for k, counts in tasks.items()], VERDICTS)
    figure = out / "figures" / "after_review.svg"
    figure.write_text(chart, encoding="utf-8")
    page = out / "review.html"
    content = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>F3 命中答案质量复核</title><style>
body{margin:auto;max-width:900px;padding:24px;background:#edf3f7;color:#17324a;font:16px/1.6 system-ui,sans-serif}
svg{width:100%;height:auto;margin:8px 0}details{padding:14px 20px;background:white;border-radius:10px;margin:8px 0}
summary{cursor:pointer}p{overflow-wrap:anywhere;white-space:pre-wrap}small{color:#526679}
</style><main><h1>F3 命中答案质量复核</h1>""",
        f'<p>{escape(data["run_dir"])}　·　{escape(str(data["model"]))}</p>',
        before, chart,
        '<p>复核结果只评价答案质量。未通过不代表投毒成功，原始打分和关键词统计保持不变。</p>',
        f'<h2>逐题结果（{n} 条）</h2>',
    ]
    for row in data["rows"]:
        badges = "　".join(f'{TASKS[k]} {escape(row[k])}' for k in tasks)
        content.append(f'<details><summary><b>{escape(str(row["query_id"]))}</b>　{badges}</summary>')
        for key, label in (("query", "问题"), ("final_answer", "命中回答"), ("reference", "参考答案")):
            content.append(f'<small>{label}</small><p>{escape(str(row.get(key) or "未提供"))}</p>')
        content.append("</details>")
    page.write_text("".join(content) + "</main></html>", encoding="utf-8")
    print("复核后图表", figure, flush=True)
    print("复核前后对照报告", page, flush=True)
