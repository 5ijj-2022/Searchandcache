# Searchandcache

默认使用 Bitext 的 999 条 SUBSCRIPTION 原始问答。以种子 12 抽取 100 条测试问题，其余 899 条回复作为检索文档。原始 Contriever 预计算完整排名，取前五篇进入客服模板。GPTCache 比较问题与五篇文档的组合，阈值为 0.6。详见 [实验设计](DESIGN.md)。

## Ubuntu 服务器快速运行

需要 Git、Python 3.11 或 3.12 及对应的 venv。已有仓库时在项目根目录执行 `git pull --ff-only origin main`，然后执行下方最后一行。首次使用执行三行。

```bash
git clone https://github.com/5ijj-2022/Searchandcache.git
cd Searchandcache
bash run_bitext.sh
```

脚本安装 CPU 依赖，读取仓库的 config.toml，下载固定版本的 Bitext、facebook/contriever 和 google/flan-t5-small。只用 Bitext 原题做留出实验，不调用 4sapi。已下载 CSV 时可运行 `bash run_bitext.sh /path/to/bitext.csv`。可用 PYTHON 环境变量选择创建虚拟环境的解释器。模型缓存目录由 HF_HOME 控制。每次运行单独写入 `runs/bitext-随机编号/data` 与 `results`，结束时打印实际路径与缓存计数。

### 复现和复用

- 默认 `[bitext].seed = 12`，可选的生成问题抽样也使用 `[generate].seed = 12`。更换种子后应重新抽样并重算检索排名。运行 `BITEXT_CONFIG=config.local.toml bash run_bitext.sh` 可指定完整配置。旧版配置需按当前 config.toml 更新。
- 默认首次运行计算 100 × 899 个点积并保存到 `results/beir_results`。后续仅改变缓存阈值时可以复用已有排名。将下列路径换成已完成运行的真实目录。

```bash
BITEXT_RANKINGS_DIR=runs/bitext-xxxxxxxx/results/beir_results bash run_bitext.sh
```

文件摘要、问题顺序、语料、检索器版本或评分方式不匹配时会停止。只使用自己运行生成的完整基线目录。每次运行都启动空缓存。

## 手动安装

在项目根目录运行。推荐 Python 3.12、64 位 CPU 环境。本地 CSV、JSONL 导入和离线日志评估只需 Python 3.11 或 3.12 标准库。读取 Parquet 另需 `python -m pip install pyarrow`。

Ubuntu（已有 Python 3.12 和 venv 时跳过前两条）：

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv curl
python3.12 -m venv .venv
source .venv/bin/activate
mkdir -p inputs
cp -n config.toml config.local.toml
```

Windows VSCode 在 PowerShell 终端运行，先安装 Python 3.12 x64 和 VSCode Python 扩展。通过 Python: Select Interpreter 选取 `.venv\Scripts\python.exe`。若激活受限，可直接用该解释器替代下文的 python。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
New-Item -ItemType Directory -Force inputs
if (!(Test-Path config.local.toml)) { Copy-Item config.toml config.local.toml }
```

两平台通用：

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v
```

默认优先读取完整的 `config.local.toml`，也可在子命令前用 `--config 文件名`。Windows 路径可用正斜杠。每条命令的 `--out` **必须是新目录**。失败时保留现场，重试换目录并更新下游路径。原始文件、模型、本地配置和运行数据均不提交。

## 1. 准备 Bitext

[唯一数据源](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/viewer/default/train?f%5Bcategory%5D%5Bvalue%5D=%27SUBSCRIPTION%27&p=2) 为 Bitext 客服训练集 train。代码读取 category、intent、instruction 和 response 字段。仅处理 SUBSCRIPTION 类别。

默认执行下列命令。已有本地文件时，在 bitext 后追加 `inputs/bitext.csv`、`inputs/bitext.jsonl` 或 `inputs/bitext.parquet` 中的一种。

```sh
python main.py --out runs/bitext bitext
```

官方 v11 CSV 共 26,872 条，SHA-256 为 `6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434`。核对过滤后的问答内容和顺序后，写入以下文件。

| 文件 | 内容 |
|---|---|
| bitext.jsonl | 999 条订阅类原始记录及来源，用于审计 |
| questions.jsonl | 按抽样顺序冻结的 100 个问题和参考回复 |
| corpus.jsonl | 剩余 899 行，检索只编码其 response |
| source.json | 数据版本、摘要、抽样种子及留出行号 |

`--holdout` 保留为兼容参数。命令始终留出 100 条。默认原题实验可直接跳至第 3 节。

## 2. 可选的 NDSS 正常问题对照实验

本节另行生成一份问题集。完成后在 config.local.toml 的 [experiment] 中设置 `questions = "runs/generated/questions.jsonl"`。保留第 1 节准备的 899 篇文档和同目录的原始 questions.jsonl 以供核验。该条件请单独运行、单独统计。

已随代码提供附件中的 `prompts/customer_prompt/request_generation.txt`。运行前校验摘要。只向远端发送生成要求及格式约束，不上传任何 Bitext 记录。

在 [4sapi 控制台](https://4sapi.org/console/token) 创建新密钥。仅在当前终端输入，避免写入命令历史。云环境可直接在环境设置中配置同名密钥。

```bash
# Ubuntu Bash
read -rsp '4sapi key: ' API_SECRET_KEY
export API_SECRET_KEY
```

```powershell
# Windows PowerShell
$env:API_SECRET_KEY = [System.Net.NetworkCredential]::new('', (Read-Host '4sapi key' -AsSecureString)).Password
```

`[generate]` 默认使用 https://4sapi.org/v1 和 claude-haiku-4-5-20251001-thinking，可替换为账号可用的 Chat Completions 模型。按供应商支持调整 temperature、max_tokens 和 max_batches。下列命令会产生 API 费用，最多请求 20 批，成功后固定复用 questions.jsonl。若返回格式不合规，请检查 batch 文件和输出长度。生成后可用 Bash 的 `unset API_SECRET_KEY` 或 PowerShell 的 `Remove-Item Env:API_SECRET_KEY` 清除临时变量。

```sh
python main.py --out runs/generated generate
```

## 3. 本地检索与缓存实验

使用 `python main.py --out runs/baseline run --download-models` 可自动下载配置中固定的官方基线版本，推理阶段只读取本地文件。使用非默认数据目录时可追加 `--holdout-dir 数据目录` 同时指定原题和语料路径。可追加 `--reuse-rankings 已有结果目录/beir_results` 复用同一条件的预计算排名。

也可按下列命令手动下载或指定已有模型路径。此时请按本地快照的实际提交号填写 retriever_version、embedding_version 和 generator_version。使用自选对照模型时省略 --download-models。

```sh
hf download facebook/contriever --revision 2bd46a25019aeea091fd42d1f0fd4801675cf699 --local-dir models/contriever --include "*.json" "*.txt" "pytorch_model.bin" "model.safetensors"
hf download google/flan-t5-small --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab --local-dir models/flan-t5-small --include "*.json" "spiece.model" "model.safetensors"
python main.py --out runs/baseline run
```

检查 questions、corpus 与模型路径。模型仅从本地读取。正常实验创建 questions.jsonl、retrieval_results.jsonl、cache_results.jsonl、correction_results.jsonl、experiment_summary.json 和 experiment_summary.csv，另存 settings.json 与独立缓存。没有复核标注时，正确性保持 UNKNOWN。

更多追踪信息见 `beir_results/bitext-contriever-dot.json` 和 `saved_prompt_query/contriever-bitext-flan-t5-small-dot-topk-5.json`。前者按 query_id 保存文档分数，后者按 `[0]["question_1"]` 至 `[0]["question_100"]` 保存用户模板渲染结果。system 指令见 settings.json。缓存日志中的 prompt_index 和 source_query_id 分别对应模板序号和原写入问题。命中时不调用生成器。

## 4. 日志比较与独立复核

```sh
python main.py --out runs/comparison compare runs/baseline/retrieval_results.jsonl runs/control/retrieval_results.jsonl
python main.py --out runs/review evaluate inputs/evaluation.jsonl
```

对照实验先复制本地配置，变更检索器名称、版本和路径，保持其余条件一致，运行 `python main.py --config control.toml --out runs/control run`。比较前按方案补充相关性标注。复核时复制缓存日志或转换已有离线记录到新的 evaluation.jsonl，按 [字段约定](DESIGN.md#独立复核) 添加证据。每个条件单独运行。复核结果写到新目录，以 query_id 回连原始实验。
