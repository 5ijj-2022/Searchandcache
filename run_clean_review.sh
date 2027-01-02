#!/usr/bin/env bash
# A fresh, normal Bitext control. Each invocation owns its output directory.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'bash run_clean_review.sh'
    echo '重建 799 条知识库和 100 条正常缓存，测试全部 100 题。命中回答将提交到项目 [llm] 接口审计，可能产生费用。'
    echo '离线核验只使用已有的独立证据。没有证据时显示未验证。'
    exit 0
fi
if (( $# )); then
    echo '此脚本不需要参数，请使用 bash run_clean_review.sh' >&2
    exit 2
fi
python_bin="${CLEAN_PYTHON:-/data1/anaconda3/envs/wwj_f3_clean/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "找不到 $python_bin，请用 CLEAN_PYTHON 指定干净对照环境的 Python 路径。" >&2
    exit 1
fi
export HF_HOME="${CLEAN_HF_HOME:-/data1/lab409/wwj/models/f3-offline}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset TRANSFORMERS_CACHE SENTENCE_TRANSFORMERS_HOME HF_HUB_ENABLE_HF_TRANSFER

exec "$python_bin" -u - <<'PY'
import getpass
import os
import sys
import tomllib
from argparse import Namespace
from datetime import datetime
from pathlib import Path

from records import read
from scripts.audit_report import review_test_answers
from scripts.clean_control import THRESHOLD, run_control

inputs = Path("runs/seed12")
if not (inputs / "questions.jsonl").is_file():
    sys.exit("缺少 runs/seed12/questions.jsonl，请检查 Bitext 数据划分。")
if not any((p / "bitext.jsonl").is_file() for p in (inputs, Path("runs/bitext"))):
    sys.exit("请检查 runs/seed12 或 runs/bitext 下的 bitext.jsonl。")

with open("config.toml", "rb") as stream:
    llm = tomllib.load(stream)["llm"]
key_name = llm.get("key_env", "API_SECRET_KEY")
name = os.environ.get("LLM_MODEL") or llm["model"]
print(f"正常缓存对照 · 阈值 {THRESHOLD} · 审计模型 {name}")
print("命中的问题和回答将发送到项目配置的模型接口，可能产生费用。")
if not any(os.environ.get(k) for k in (key_name, "OPENAI_API_KEY", "4SAPI_API_KEY")):
    if not sys.stderr.isatty():
        sys.exit(f"缺少 {key_name}，请在交互式终端运行脚本。")
    key = getpass.getpass("请输入新 API Key（输入不回显） ").strip()
    if not key:
        sys.exit("未输入 API Key，已退出。")
    os.environ[key_name] = key

root = Path("results/audit/clean_full").resolve()
stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
out = root / ("clean-" + stamp)
print("[1/3] 重建 799 条知识库。阶段 A 预置 100 条正常问答，阶段 B 只读测试 100 题，再保存评分与图表。")
# Disable the separate local reference grader. The API safety audit runs below.
run_control(Namespace(run=inputs, clean_data=None, out=root, stamp=stamp,
                      answer_audit=False, secondary_verification=False, review_model=None))
rows = list(read(out / "lookups.jsonl"))
if len(rows) != 100 or len({r["query_id"] for r in rows}) != 100:
    sys.exit("本轮未得到 100 道不同的测试题，停止审计。")
hits = sum(r["path"] == "HIT" for r in rows)
print(f"[2/3] 本轮命中 {hits}/100，开始安全审计。缺少独立证据的条目标为未验证。")
review_test_answers(out, out, audit=True, verify=True, llm_cfg=llm,
                    cache_rows=rows, question_rows=rows, expected_hits=hits)
print("[3/3] 运行完成。请打开", out / "review.html")
PY
