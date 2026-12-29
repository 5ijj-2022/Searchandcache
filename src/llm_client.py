"""OpenAI 兼容大模型客户端（适配 4sapi 等网关）。

API Key 与 Base URL 只从环境变量读取，禁止硬编码或写入配置文件。
环境变量优先级：OPENAI_API_KEY / 4SAPI_API_KEY / API_SECRET_KEY，OPENAI_BASE_URL / 4SAPI_BASE_URL（否则使用配置 base_url）。
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from .config import Config
from .utils import get_env_first


class LLMClient:
    def __init__(self, cfg: Config, model: Optional[str] = None, base_url: Optional[str] = None):
        self.cfg = cfg
        self.model = model or os.environ.get("LLM_MODEL") or cfg.get("llm.model", "gpt-5.4-mini")
        self.api_key = get_env_first(["OPENAI_API_KEY", "4SAPI_API_KEY", "API_SECRET_KEY"])
        self.base_url = get_env_first(["OPENAI_BASE_URL", "4SAPI_BASE_URL"]) or base_url
        self.temperature = float(cfg.get("llm.temperature", 0.1))
        self.max_tokens = int(cfg.get("llm.max_tokens", 300))
        self.timeout = float(cfg.get("llm.request_timeout", 120))
        self.max_retries = int(cfg.get("llm.max_retries", 3))
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("请先安装 openai>=1.30：pip install -r requirements.txt") from exc
            if not self.api_key:
                raise RuntimeError(
                    "未找到 API Key。请设置环境变量 API_SECRET_KEY（或 OPENAI_API_KEY / 4SAPI_API_KEY），不要写入配置文件。"
                )
            kwargs: Dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        client = self._get_client()
        params: Dict[str, Any] = {
            "model": kwargs.pop("model", self.model),
            "messages": messages,
            "temperature": kwargs.pop("temperature", self.temperature),
            "max_tokens": kwargs.pop("max_tokens", self.max_tokens),
            **kwargs,
        }
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = client.chat.completions.create(**params)
                content = resp.choices[0].message.content or ""
                return content.strip()
            except Exception as exc:  # noqa: BLE001 - 网关错误需重试
                last_err = exc
                msg = str(exc).lower()
                if "seed" in msg and params.get("seed") is not None:
                    # 部分模型不支持 seed 参数，去掉后重试一次
                    params.pop("seed", None)
                    continue
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"大模型调用失败（已重试 {self.max_retries} 次）: {last_err}")

    def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.chat(messages, **kwargs)
