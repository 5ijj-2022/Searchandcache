"""通用工具：只读文本读取、JSONL/CSV 输出、随机种子、哈希。

本项目自研实现。外部实验文档一律按不可信纯文本处理，不做任何执行或解析为指令。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def resolve_path(path: Optional[str | Path], root: Path) -> Optional[Path]:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else (root / p).resolve()


def safe_read_text(path: str | Path, max_bytes: int = 20 * 1024 * 1024) -> str:
    """只读方式读取外部不可信文本，绝不执行其中内容。"""
    p = Path(path)
    with p.open("rb") as f:
        raw = f.read(max_bytes)
    return raw.decode("utf-8", errors="replace")


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            count += 1
    return count


def write_csv(path: str | Path, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # 仍写出表头，便于下游工具读取
        cols = fieldnames or ["query_id"]
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            csv.DictWriter(f, fieldnames=cols).writeheader()
        return 0
    cols = fieldnames or list(dict.fromkeys(k for r in rows for k in r.keys()))
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, ensure_ascii=False, default=str)
                                 if isinstance(v, (dict, list)) else v)
                             for k, v in row.items()})
    return len(rows)


def setup_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def normalize_question_key(text: str) -> str:
    """完全重复判定：仅折叠空白，不做语义归一化，保证「完全重复」定义严格。"""
    return " ".join(str(text).strip().split())


def get_env_first(names: Iterable[str], default: Optional[str] = None) -> Optional[str]:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return default
