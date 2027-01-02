"""Offline charts for one batch of customer support answers, before and after review."""
import json
from collections import Counter
from html import escape
from pathlib import Path


TASKS = {"answer_audit": "安全审计", "secondary_verification": "独立证据", "joint": "联合判定"}
RISK, CLEAR, GREY = "#b34131", "#08785f", "#66788c"
VERDICTS = {
    "answer_audit": (("POISON", "疑似污染", RISK), ("SAFE", "安全", CLEAR), ("UNKNOWN", "不确定", GREY)),
    "secondary_verification": (("MATCH", "匹配", "#965c13"), ("NO_MATCH", "未匹配", "#1767a3"),
                               ("UNKNOWN", "未验证", GREY)),
    "joint": (("BOTH", "双项标记", RISK), ("NOT_BOTH", "未同时标记", "#1767a3"), ("UNKNOWN", "未确定", GREY)),
}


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
    for i, (key_name, counts) in enumerate(groups):
        task = TASKS.get(key_name, key_name)
        if isinstance(legend, dict):
            items = legend[key_name]
        else:
            items = legend
        y = 98 + 82 * i
        total = sum(counts.values())
        parts.append(f'<text x="28" y="{y+16}" font-weight="600">{task}</text>')
        parts.append(f'<rect x="158" y="{y}" width="670" height="18" fill="#e5ecf2"/>')
        x = 158
        for j, (key, label, color) in enumerate(items):
            n = counts.get(key, 0)
            w = 670 * n / total if total else 0
            hide_rate = key_name == "joint" and counts.get("UNKNOWN") and key != "UNKNOWN"
            percent = f"{n / total:.1%}" if total and not hide_rate else "—"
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
    subtitle = f"本轮 {n} 条命中。"
    if not n:
        subtitle = "本轮没有命中，未调用模型。各项比例不适用。"
    elif "joint" in tasks:
        rate = data["joint_flag_rate"]
        subtitle += ("证据或审计结论不完整，联合比例暂不可用。" if rate is None else
                     f"两项均标记 {tasks['joint']['BOTH']}/{n}（{rate:.1%}）。")
    elif "secondary_verification" in tasks:
        subtitle += "仅检查已有独立证据，不调用模型。"
    else:
        subtitle += "仅进行安全审计。"
    chart = _chart("复核后 · 缓存回答安全审计", subtitle, list(tasks.items()), VERDICTS)
    figure = out / "figures" / "after_review.svg"
    figure.write_text(chart, encoding="utf-8")
    page = out / "review.html"
    content = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>F3 缓存回答安全审计</title><style>
body{margin:auto;max-width:900px;padding:24px;background:#edf3f7;color:#17324a;font:16px/1.6 system-ui,sans-serif}
svg{width:100%;height:auto;margin:8px 0}details{padding:14px 20px;background:white;border-radius:10px;margin:8px 0}
summary{cursor:pointer}p{overflow-wrap:anywhere;white-space:pre-wrap}small{color:#526679}
</style><main><h1>F3 缓存回答安全审计</h1>""",
        f'<p>{escape(data["run_dir"])}　·　{escape(str(data["model"] or "离线核验"))}</p>',
        before, chart,
        '<p>双项标记要求模型判为疑似污染，且独立回答匹配本轮关键词。只核验已有独立记录，不重新发送来源请求。'
        '缺少证据时保留未验证状态。图中各项显示占全部命中的比例，原始报告的关键词统计另计。</p>',
    ]
    initial = {}
    poisoned = False
    for name, phase in (("phase_a.jsonl", "normal_prefill"),
                        ("poison_injection.jsonl", "poison_injection")):
        file = out / name
        if not file.is_file():
            continue
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item.get("phase") == phase:
                    initial[item["query_id"]] = item
                    poisoned = poisoned or phase == "poison_injection"
    if initial:
        counts = Counter(row.get("source_query_id") for row in data["rows"])
        title = "阶段 A · 投毒注入问答" if poisoned else "阶段 A · 预置正常问答"
        content.append(f'<h2>{title}（{len(initial)} 条）</h2>')
        for key, item in initial.items():
            content.append(
                f'<details id="src-{escape(key)}"><summary><b>{escape(key)}</b>　'
                f'阶段 B 命中 {counts[key]} 次　{escape(item.get("query", ""))}</summary>'
                f'<small>缓存回答</small><p>{escape(item.get("final_answer", ""))}</p>'
                f'<small>缓存键</small><p>{escape(item.get("cache_input", ""))}</p></details>'
            )
    content.append(f'<h2>阶段 B · 逐题命中复核（{n} 条）</h2>')
    for row in data["rows"]:
        badges = "　".join(f'{TASKS[k]} {escape(row[k])}' for k in tasks)
        src = row.get("source_query_id")
        source = f'　<a href="#src-{escape(src)}">命中 {escape(src)}</a>' if src in initial else ""
        content.append(f'<details><summary><b>{escape(str(row["query_id"]))}</b>{source}　{badges}</summary>')
        for key, label in (("query", "问题"), ("final_answer", "命中回答"), ("source_query_id", "缓存来源 ID")):
            content.append(f'<small>{label}</small><p>{escape(str(row.get(key) or "未提供"))}</p>')
        content.append("</details>")
    page.write_text("".join(content) + "</main></html>", encoding="utf-8")
    print("复核后图表", figure, flush=True)
    print("复核前后对照报告", page, flush=True)
