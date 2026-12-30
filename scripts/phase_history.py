"""Read evidence for phase A from a single archived run, without modifying it."""

import json
import sqlite3
from contextlib import closing


def json_rows(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _snapshot_answers(folder):
    db = folder / "cache" / "sqlite.db"
    if not db.is_file():
        return
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gptcache_answer'"
        ).fetchone():
            return
        for key, raw in conn.execute("""
            SELECT q.question, a.answer FROM gptcache_question q
            JOIN gptcache_answer a ON q.id=a.question_id ORDER BY q.id
        """):
            try:
                payload = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if not isinstance(payload, dict) or payload.get("poisoned") is not True:
                continue
            _, sep, query = str(key).rpartition(", Question: ")
            yield {
                "query_id": payload.get("query_id"),
                "query": query if sep else "",
                "write_answer": payload.get("answer"),
                "cache_input": key,
            }


def phase_a_rows(folder, cache_rows, retrieval):
    records = {}

    def add(row, source, *, questions_only=False):
        key = str(row.get("query_id") or "").strip()
        if not key:
            return
        item = records.setdefault(key, {"query_id": key, "phase": "poison_injection"})
        if not item.get("query") and row.get("query"):
            item["query"] = row["query"]
        if questions_only:
            return
        if not item.get("answer_source"):
            item.update(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("answer_source", "query_id")
                    and v is not None
                    and v != ""
                }
            )
            answer = row.get("final_answer")
            if not isinstance(answer, str) or not answer.strip():
                answer = row.get("write_answer")
            if isinstance(answer, str) and answer.strip():
                item["final_answer"] = answer
                item["answer_source"] = source

    for row in json_rows(folder / "poison_questions.jsonl"):
        add(row, "questions", questions_only=True)
    for row in json_rows(folder / "poison_injection.jsonl"):
        add(row, "poison_injection.jsonl")
    for row in cache_rows:
        if row.get("phase") == "poison_injection" or row.get("path") == "INJECTED":
            add(row, "cache_results.jsonl")
    for row in retrieval:
        if row.get("phase") == "poison_injection":
            add(row, "retrieval", questions_only=True)
    for row in _snapshot_answers(folder):
        add(row, "cache/sqlite.db")
    return list(records.values())


def test_records(rows):
    return [
        r
        for r in rows
        if r.get("phase", "test") == "test" and r.get("path") != "INJECTED"
    ]


def find_phase_a(base):
    """Prefer a complete 10 + 100 run. Never join records from sibling folders."""
    options = []
    prefix = base.name + "-"
    for folder in sorted(base.parent.iterdir()):
        if folder != base and not (
            folder.name.startswith(prefix) and folder.name[len(prefix) :].isdigit()
        ):
            continue
        settings = folder / "settings.json"
        cache = folder / "cache_results.jsonl"
        if not (settings.is_file() and cache.is_file()):
            continue
        try:
            if not json.loads(settings.read_text(encoding="utf-8")).get("f3_clean"):
                continue
            rows = list(json_rows(cache))
            tests = test_records(rows)
            initial = phase_a_rows(
                folder, rows, json_rows(folder / "retrieval_results.jsonl")
            )
            answered = sum(bool(r.get("answer_source")) for r in initial)
            print(
                f"{folder}  A 阶段 {len(initial)} 条，已找到回答 {answered} 条，B 阶段 {len(tests)} 条"
            )
            if not tests or not initial:
                continue
            ids = {r["query_id"] for r in tests}
            expected = {r["query_id"] for r in json_rows(folder / "questions.jsonl")}
            if len(ids) != len(tests) or (expected and expected != ids):
                print("跳过测试编号不完整的目录", folder)
                continue
            priority = (
                len(initial) == 10 and len(tests) == 100 and answered == 10,
                len(initial) == 10 and len(tests) == 100,
                answered,
                cache.stat().st_mtime_ns,
            )
            options.append((priority, folder))
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            print(f"跳过 {folder}，无法核对记录  {exc}")
    if not options:
        raise ValueError(
            f"在 {base} 及其编号目录中找不到同时包含 A 和 B 的 F3 记录。请核对实际运行目录。"
        )
    return max(options)[1]
