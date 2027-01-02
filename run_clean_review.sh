#!/usr/bin/env bash
# One-command F3 clean control: phase A poison injection + read-only phase B + threshold 0.6.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'bash run_clean_review.sh [--phase-a-10 | --phase-a-100 | --poison-limit N]'
    echo '阶段 A 注入投毒问答到同一 GPTCache（阈值 0.6），阶段 B 只读测试 100 题、不写缓存；'
    echo '缓存里始终只有阶段 A 的条目。结束后自动打分、生成彩色报告与图表，'
    echo '并调用项目 [llm] 接口安全审计与二次验证（重新调用大模型独立作答后按关键词判定），'
    echo '判定写回结果明细、终端与 review.html（可能产生费用）。每次运行自动新建编号目录，不覆盖之前的结果。'
    exit 0
fi

python_bin="${CLEAN_PYTHON:-/data1/anaconda3/envs/wwj_searchcache/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "找不到 $python_bin，请用 CLEAN_PYTHON 指定实验环境的 Python 路径。" >&2
    exit 1
fi
model_dir="${MODEL_DIR:-/data1/lab409/wwj/models/contriever}"
if [[ ! -f "$model_dir/pytorch_model.bin" ]]; then
    echo "找不到 $model_dir/pytorch_model.bin，请用 MODEL_DIR 指定干净 Contriever 权重目录。" >&2
    exit 1
fi
if [[ -z "${API_SECRET_KEY:-}" ]]; then
    echo "缺少 API_SECRET_KEY，请先执行：export API_SECRET_KEY='你的密钥'" >&2
    exit 1
fi
export HF_HOME="${CLEAN_HF_HOME:-/data1/lab409/wwj/models/f3-offline}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset TRANSFORMERS_CACHE SENTENCE_TRANSFORMERS_HOME HF_HUB_ENABLE_HF_TRANSFER

echo "F3 干净对照 · 阶段 A 投毒注入 · 阶段 B 只读 · 阈值 0.6"
echo "命中的问题和回答将发送到项目配置的模型接口，可能产生费用。"

exec "$python_bin" -u bitext_cache.py \
    --f3-clean \
    --model-dir "$model_dir" \
    --out "${RUN_OUT:-runs/f3_clean12_phaseA}" \
    --answer-audit \
    --secondary-verification \
    "$@"
