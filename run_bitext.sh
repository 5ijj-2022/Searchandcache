#!/usr/bin/env bash
# CPU baseline. Run from the project root, optionally passing a local Bitext CSV.
set -euo pipefail
if (( $# > 1 )); then
    echo "Usage: bash run_bitext.sh [path/to/bitext.csv]" >&2
    exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3}" -m venv .venv
fi
py=.venv/bin/python
"$py" -c 'import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,12) else "Use Python 3.11 or 3.12")'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
"$py" -m pip install -r requirements.txt
"$py" -m pip check
config="${BITEXT_CONFIG:-config.toml}"
ranking_options=()
if [[ -n "${BITEXT_RANKINGS_DIR:-}" ]]; then
    ranking_options=(--reuse-rankings "$BITEXT_RANKINGS_DIR")
fi
if [[ "${BITEXT_DOWNLOAD_MODELS:-0}" == "1" ]]; then
    # 仅下载干净 Contriever 检索器（不再下载任何本地生成模型）
    ranking_options+=(--download-models)
fi
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p runs
dest=$(mktemp -d runs/bitext-XXXXXXXX)
echo "Run directory: $dest"
"$py" main.py --config "$config" --out "$dest/data" bitext "$@" --holdout
"$py" main.py --config "$config" --out "$dest/results" run --holdout-dir "$dest/data" "${ranking_options[@]}"
"$py" - "$dest/results/experiment_summary.json" <<'PY'
import json, sys
from pathlib import Path
metrics=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("Cache counts", {group: values["n"] for group, values in metrics.items()})
PY
echo "Results: $dest/results"
