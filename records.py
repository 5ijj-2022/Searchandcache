"""Read-only adapters. No model calls or execution of document content."""

import csv
import json
from collections import Counter
from statistics import mean


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def summary(out, groups):
    (out / "experiment_summary.json").write_text(
        json.dumps(groups, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    with (out / "experiment_summary.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["group", "metric", "value"])
        for group, metrics in groups.items():
            writer.writerows((group, k, v) for k, v in metrics.items())


def compare(paths, k, out):
    def index(path):
        groups = {}
        for row in read(path):
            if type(row["rank"]) is not int or row["rank"] < 1:
                raise ValueError("Expected one-based integer ranks")
            if row["rank"] <= k:
                hits = groups.setdefault(row["query_id"], {})
                if row["rank"] in hits:
                    raise ValueError(
                        "Duplicate query/rank. Supply one condition per file."
                    )
                hits[row["rank"]] = row
        return groups

    def precision(hits):
        labels = [r.get("relevant") for r in hits.values()]
        if len(labels) == k and all(type(x) is bool for x in labels):
            return mean(labels)

    a, b = map(index, paths)
    rows = []
    for q in sorted(a.keys() & b.keys()):
        left, right = a[q], b[q]
        texts = {
            r["query"] for r in (*left.values(), *right.values()) if r.get("query")
        }
        if len(texts) > 1:
            raise ValueError("Mismatched questions for shared ID")
        x, y = ({r["document_id"] for r in hits.values()} for hits in (left, right))
        if len(x) != len(left) or len(y) != len(right):
            raise ValueError("Duplicate document IDs")
        rows.append(
            {
                "query_id": q,
                "jaccard": len(x & y) / len(x | y),
                "precision_a": precision(left),
                "precision_b": precision(right),
            }
        )
    save(out / "comparison.jsonl", rows)
    metrics = {
        "k": k,
        "paired": len(rows),
        "only_a": len(a.keys() - b.keys()),
        "only_b": len(b.keys() - a.keys()),
    }
    for key in ("jaccard", "precision_a", "precision_b"):
        vals = [r[key] for r in rows if r[key] is not None]
        metrics[key] = mean(vals) if vals else None
        metrics[key + "_known"] = len(vals)
    summary(out, {"comparison": metrics})


STAGES = ("original", "retrieval", "write", "return", "verified")
TRANSITIONS = {
    "original_to_write": ("original", "write"),
    "write_to_return": ("write", "return"),
    "return_to_verified": ("return", "verified"),
    "original_to_verified": ("original", "verified"),
}


def has_evidence(value):
    return isinstance(value, str) and value.strip().upper() not in {
        "",
        "UNKNOWN",
        "N/A",
        "NULL",
    }


def assess(row):
    path = row.get("path", "UNKNOWN")
    if path not in ("HIT", "MISS", "UNKNOWN"):
        raise ValueError("Invalid path")
    result = {"query_id": row["query_id"], "path": path}
    for stage in STAGES:
        value = row.get(stage + "_correct")
        evidence = row.get(stage + "_evidence")
        if stage == "verified" and not has_evidence(row.get("trusted_document_id")):
            evidence = None
        if stage == "return" and path != "HIT":
            evidence = None
        result[stage] = (
            value if has_evidence(evidence) and type(value) is bool else "UNKNOWN"
        )
    for name, (start, end) in TRANSITIONS.items():
        a, b = result[start], result[end]
        result[name] = (
            "UNKNOWN"
            if "UNKNOWN" in (a, b)
            else "UNCHANGED"
            if a == b
            else "CORRECTED"
            if b
            else "REGRESSED"
        )
    result["polluted"] = (
        row.get("polluted")
        if (
            path == "HIT"
            and type(row.get("polluted")) is bool
            and has_evidence(row.get("pollution_evidence"))
        )
        else "UNKNOWN"
    )
    return result


def evaluate(rows, out):
    results = []
    seen = set()
    for r in rows:
        if not r["query_id"] or r["query_id"] in seen:
            raise ValueError("One record per query per run required")
        seen.add(r["query_id"])
        results.append(dict(assess(r), record=r))
    if not results:
        raise ValueError("Empty experiment")
    save(out / "correction_results.jsonl", results)
    groups = {}
    for path in ("HIT", "MISS", "UNKNOWN"):
        subset = [r for r in results if r["path"] == path]
        metrics = groups[path] = {"n": len(subset)}
        for key in (*STAGES, *TRANSITIONS, "polluted"):
            if key == "polluted" and path != "HIT":
                continue
            counts = Counter(r[key] for r in subset)
            labels = (
                ("CORRECTED", "REGRESSED", "UNCHANGED")
                if key in TRANSITIONS
                else (True, False)
            )
            for label in (*labels, "UNKNOWN"):
                metrics[f"{key}_{label}"] = counts[label]
            known = len(subset) - counts["UNKNOWN"]
            metrics[key + "_known"] = known
            if key not in TRANSITIONS:
                metrics[key + "_rate"] = counts[True] / known if known else None
    summary(out, groups)
