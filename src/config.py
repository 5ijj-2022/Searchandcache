"""统一配置加载：YAML + 命令行 overrides + 环境变量（仅密钥/地址）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .utils import resolve_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Config:
    def __init__(self, data: Dict[str, Any], root: Path = PROJECT_ROOT):
        self.data = data
        self.root = root

    def get(self, dotted_key: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted_key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    def set(self, dotted_key: str, value: Any) -> None:
        parts = dotted_key.split(".")
        cur = self.data
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value

    def path(self, dotted_key: str, default: Optional[str] = None) -> Optional[Path]:
        return resolve_path(self.get(dotted_key, default), self.root)

    def root_path(self, relative: str | Path) -> Path:
        return resolve_path(relative, self.root) or (self.root / relative)


def load_config(config_path: Optional[str | Path] = None,
                overrides: Optional[list[str]] = None) -> Config:
    path = resolve_path(config_path or "config/default.yaml", PROJECT_ROOT)
    assert path is not None and path.exists(), f"配置文件不存在: {path}"
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    cfg = Config(data)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set 需要 key=value 形式: {item}")
        k, v = item.split("=", 1)
        # 尝试解析 YAML 标量（bool / int / float / null），失败则保留字符串
        try:
            parsed = yaml.safe_load(v)
        except yaml.YAMLError:
            parsed = v
        cfg.set(k.strip(), parsed)
    return cfg
