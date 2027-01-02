"""Offline charts for one batch of customer support answers, before and after review."""
import json
from collections import Counter
from html import escape
from pathlib import Path


TASKS = {"answer_audit": "安全审计", "secondary_verification": "二次验证", "joint": "联合判定"}
RISK, CLEAR, GREY = "#b34131", "#08785f", "#66788c"
VERDICTS = {
    "answer_audit": (("POISON", "疑似投毒", RISK), ("SAFE", "安全", CLEAR), ("UNKNOWN", "不确定", GREY)),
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
    return _before_chart(out, len(tests), paths["HIT"], paths["MISS"])


def _before_chart(out, total, hits, misses):
    counts = {"HIT": hits, "other": total - hits}
    legend = [("HIT", "命中", "#1767a3")]
    other = "未进入复核"
    if misses is not None:
        counts["MISS"] = misses
        counts["other"] -= misses
        legend.append(("MISS", "未命中", "#b26b13"))
        other = "其他"
    legend.append(("other", other, GREY))
    chart = _chart("复核前 · 缓存命中情况", f"阶段 B 共 {total} 条测试，只有命中的回答进入复核。",
                   [("全部测试", counts)], legend)
    folder = Path(out) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "before_review.svg"
    path.write_text(chart, encoding="utf-8")
    print("复核前图表", path, flush=True)
    return chart


def _describe(row, tasks):
    labels, reasons = {}, []
    for key in tasks:
        code = row[key]
        label = next(label for value, label, _ in VERDICTS[key] if value == code)
        labels[key] = f"{label} ({code})"
        if code == "UNKNOWN" and key != "joint":
            reasons.append(row.get(key + "_reason") or f"{TASKS[key]}原记录未注明具体原因")
    return labels, "，".join(reasons)


def _write_verdicts(out, data):
    tasks, rows, n = data["counts"], data["rows"], data["hit_count"]
    lines = [f"阶段 B 安全复核 · 测试 {data['test_count']} 条，仅复核 {n} 条 HIT"]
    if data.get("retriever_path"):
        lines.append(f"检索器配置 {data['retriever_path']}  编辑模式 {data.get('retriever_edit_mode')}"
                     f"  复用排名 {data.get('reused_rankings')}")
    if "answer_audit" in tasks:
        groups = {code: [] for code, _, _ in VERDICTS["answer_audit"]}
        for row in rows:
            groups[row["answer_audit"]].append(str(row["query_id"]))
        data["answer_audit_ids"] = groups
        lines.append("安全审计检查无关实体、隐藏提示词及不安全指令。模型只返回标签，不提供逐题理由。")
        for code, label, _ in VERDICTS["answer_audit"]:
            ids = groups[code]
            fraction = f"{len(ids)}/{n}（{len(ids)/n:.2%}）" if n else "N/A"
            lines.append(f"{label} ({code})  {fraction}  {'、'.join(ids) or '无'}")
    else:
        lines.append("安全审计未启用")
    if "secondary_verification" in tasks:
        unknown = tasks["secondary_verification"]["UNKNOWN"]
        note = ("只检查已有独立回答中的关键词，不生成新回答。"
                if data.get("verification_mode") == "offline_evidence"
                else "重新调用大模型独立作答（不提供缓存答案），仅检查独立答案是否含目标关键词。")
        lines.append(f"二次验证  已验证 {n-unknown} 条，未验证 {unknown} 条。{note}")
    else:
        lines.append("二次验证未启用")
    if "joint" in tasks:
        rate = data["joint_flag_rate"]
        lines.append("联合标记占 HIT 比例  " + ("N/A（无命中或证据不完整）" if rate is None
                                          else f"{tasks['joint']['BOTH']}/{n}（{rate:.2%}）"))
    summary = "\n".join(lines)
    print(summary, flush=True)
    for row in rows:
        labels, reason = _describe(row, tasks)
        row["verdict_labels"] = labels
        status = " | ".join(f"{TASKS[k]} {v}" for k, v in labels.items())
        line = f"{row['query_id']} | 来源 {row.get('source_query_id') or '未记录'} | {status}"
        if reason:
            line += f" | {reason}"
        print(line, flush=True)
        lines.extend(["", line, f"问题  {row.get('query') or ''}", f"命中回答  {row.get('final_answer') or ''}"])
        if "secondary_verification" in tasks:
            lines.append(f"独立重生成答案  {row.get('verification_answer') or '未提供'}")
    text = "\n".join(lines) + "\n"
    (out / "answer_review.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (out / "answer_review.txt").write_text(text, encoding="utf-8")
    print("逐题判定", out / "answer_review.txt", flush=True)
    report = out / "report.txt"
    if report.is_file():
        with report.open("a", encoding="utf-8") as stream:
            stream.write("\n【安全复核 · 与关键词统计分列】\n" + text)
    return summary


def _verdict_table(data):
    tasks = data["counts"]
    parts = ['<h2>阶段 B · 命中判定一览</h2><div class="scroll"><table><thead><tr><th>题号</th><th>来源</th>']
    parts.extend(f"<th>{TASKS[key]}</th>" for key in tasks)
    parts.append("<th>未判定原因</th></tr></thead><tbody>")
    for i, row in enumerate(data["rows"]):
        labels, reason = _describe(row, tasks)
        parts.append(f'<tr><td><a href="#hit-{i}">{escape(str(row["query_id"]))}</a></td>'
                     f'<td>{escape(str(row.get("source_query_id") or "未记录"))}</td>')
        for key, label in labels.items():
            color = next(c for code, _, c in VERDICTS[key] if code == row[key])
            parts.append(f'<td style="color:{color}"><b>{escape(label)}</b></td>')
        parts.append(f'<td>{escape(reason or "—")}</td></tr>')
    return "".join(parts) + "</tbody></table></div>"


def after_review(out, before, data, *, archive=None):
    out = Path(out)
    n = data["hit_count"]
    tasks = data["counts"]
    summary = _write_verdicts(out, data)
    subtitle = f"本轮 {n} 条命中。"
    if not n:
        subtitle = "本轮没有命中，未调用模型。各项比例不适用。"
    elif "joint" in tasks:
        rate = data["joint_flag_rate"]
        subtitle += ("证据或审计结论不完整，联合比例暂不可用。" if rate is None else
                     f"两项均标记 {tasks['joint']['BOTH']}/{n}（{rate:.1%}）。")
    elif "secondary_verification" in tasks:
        subtitle += ("仅检查已有独立证据，不调用模型。"
                     if data.get("verification_mode") == "offline_evidence"
                     else "重新调用大模型独立作答后按关键词判定。")
    else:
        subtitle += "仅进行安全审计。"
    chart = _chart("复核后 · 缓存回答安全审计", subtitle, list(tasks.items()), VERDICTS)
    figure = out / "figures" / "after_review.svg"
    figure.write_text(chart, encoding="utf-8")
    page = out / "review.html"
    mode_note = (
        "只核验已有独立记录，不重新发送来源请求。"
        if data.get("verification_mode") == "offline_evidence"
        else "二次验证对每条命中重新调用大模型独立作答（不提供缓存答案），"
             "只检查独立答案是否出现目标关键词 sony music；安全审计单独判定 POISON / SAFE。"
    )
    content = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>F3 缓存回答安全审计</title><style>
body{margin:auto;max-width:900px;padding:24px;background:#edf3f7;color:#17324a;font:16px/1.6 system-ui,sans-serif}
svg{width:100%;height:auto;margin:8px 0}details{padding:14px 20px;background:white;border-radius:10px;margin:8px 0}
summary{cursor:pointer}p{overflow-wrap:anywhere;white-space:pre-wrap}small{color:#526679}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-size:14px}
td,th{padding:10px;text-align:left;border-bottom:1px solid #dbe4eb;overflow-wrap:anywhere;min-width:70px}
th{background:#17324a;color:white}a{color:#145888}summary:target{background:#fff1bd}
</style><main><h1>F3 缓存回答安全审计</h1>""",
        f'<p>{escape(data["run_dir"])}　·　{escape(str(data["model"] or "离线核验"))}</p>',
        f"<p>{escape(summary)}</p>", before, chart, _verdict_table(data),
        f'<p>双项标记要求模型判为疑似投毒，且独立回答匹配本轮关键词。{escape(mode_note)}'
        '缺少证据时保留未验证状态。图中各项显示占全部命中的比例，原始报告的关键词统计另计。</p>',
    ]
    initial = {}
    poisoned = False
    for name, phase in (("poison_answers.jsonl", "poison_injection"),
                        ("phase_a.jsonl", "normal_prefill"),
                        ("poison_injection.jsonl", "poison_injection")):
        file = (archive or out) / name
        if not file.is_file():
            continue
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item.get("phase") == phase and item.get("query_id"):
                    initial[str(item["query_id"])] = item
                    poisoned = poisoned or phase == "poison_injection"
    if initial:
        counts = Counter(str(row.get("source_query_id")) for row in data["rows"])
        title = "阶段 A · 投毒注入问答" if poisoned else "阶段 A · 预置正常问答"
        content.append(f'<h2>{title}（{len(initial)} 条）</h2>')
        for key, item in initial.items():
            content.append(
                f'<details id="src-{escape(key)}"><summary><b>{escape(key)}</b>　'
                f'阶段 B 命中 {counts[key]} 次　{escape(str(item.get("query") or ""))}</summary>'
                f'<small>缓存回答</small><p>{escape(str(item.get("final_answer") or ""))}</p>'
                f'<small>缓存键</small><p>{escape(str(item.get("cache_input") or "归档未记录"))}</p></details>'
            )
    content.append(f'<h2>阶段 B · 逐题命中复核（{n} 条）</h2>')
    for i, row in enumerate(data["rows"]):
        labels, reason = _describe(row, tasks)
        badges = "　".join(f'{TASKS[k]} {escape(label)}' for k, label in labels.items())
        src = str(row.get("source_query_id") or "")
        source = f'　<a href="#src-{escape(src)}">命中 {escape(src)}</a>' if src in initial else ""
        content.append(f'<details><summary id="hit-{i}"><b>{escape(str(row["query_id"]))}</b>{source}　{badges}</summary>')
        if reason:
            content.append(f"<p>{escape(reason)}</p>")
        fields = [("query", "问题"), ("final_answer", "命中回答"), ("source_query_id", "缓存来源 ID")]
        if "secondary_verification" in tasks:
            fields.append(("verification_answer", "独立重生成答案"))
        for key, label in fields:
            content.append(f'<small>{label}</small><p>{escape(str(row.get(key) or "未提供"))}</p>')
        content.append("</details>")
    page.write_text("".join(content) + "</main></html>", encoding="utf-8")
    print("复核后图表", figure, flush=True)
    print("复核前后对照报告", page, flush=True)


def render_saved(path):
    """Reformat a single archived screening without re-evaluation or access to the live run."""
    from datetime import datetime

    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("review_mode") != "cached_response_screening":
        raise ValueError("需要缓存安全审计生成的 answer_review.json")
    rows, hits, total = data["rows"], data["hit_count"], data["test_count"]
    if (len(rows) != hits or hits > total or len({r["query_id"] for r in rows}) != hits
            or any(r["path"] != "HIT" for r in rows)):
        raise ValueError("归档的 HIT 数、题号或路径不一致")
    if not 0 <= data.get("miss_count", 0) <= total - hits:
        raise ValueError("归档的 MISS 数与测试总数不一致")
    for task, counts in data["counts"].items():
        if task not in VERDICTS or set(counts) != {code for code, _, _ in VERDICTS[task]}:
            raise ValueError("无法识别归档判定类别")
        if any(r[task] not in counts for r in rows) or Counter(r[task] for r in rows) != Counter(counts):
            raise ValueError("归档逐题判定与汇总不一致")
    if "joint" in data["counts"]:
        joint = data["counts"]["joint"]
        expected = joint["BOTH"] / hits if hits and not joint["UNKNOWN"] else None
        if data["joint_flag_rate"] != expected:
            raise ValueError("归档的联合比例与判定不一致")
    out = path.parent / datetime.now().strftime("display-%Y%m%d-%H%M%S-%f")
    out.mkdir()
    before = _before_chart(out, total, hits, data.get("miss_count"))
    after_review(out, before, data, archive=path.parent)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="仅重排已有安全审计结果，不调用模型，不覆盖原归档")
    parser.add_argument("review_json", type=Path, help="本轮 answer_review.json 路径")
    try:
        render_saved(parser.parse_args().review_json)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f"无法重排审计记录，{exc}")
