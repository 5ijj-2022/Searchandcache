# Searchandcache

只使用 Bitext 客服数据集的 SUBSCRIPTION 取消类文档，研究检索增强生成与语义缓存的答案可靠性。问题可选 NDSS 原提示词生成或直接从 Bitext 留出，分别实验。实验设计、论文来源和指标定义见 [开发方案](DESIGN.md)。

## Ubuntu 服务器快速运行

需要 Git、Python 3.11 或 3.12 及对应的 venv。已有仓库时在项目根目录执行 `git pull --ff-only origin main`，然后执行下方最后一行。首次使用执行三行。

```bash
git clone https://github.com/5ijj-2022/Searchandcache.git
cd Searchandcache
bash run_bitext.sh
```

脚本安装 CPU 依赖，读取仓库的 config.toml，下载固定版本的 Bitext、facebook/contriever 和 google/flan-t5-small。只用 Bitext 原题做留出实验，不调用 4sapi。已下载 CSV 时可运行 `bash run_bitext.sh /path/to/bitext.csv`。可用 PYTHON 环境变量选择创建虚拟环境的解释器。模型缓存目录由 HF_HOME 控制。每次运行单独写入 `runs/bitext-随机编号/data` 与 `results`，结束时打印实际路径与缓存计数。

### 本次数据核对

Bitext v11 的训练 CSV 共 26,872 条，文件 SHA-256 为 `6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434`。在 999 条 newsletter_subscription 中，本项目依据问题文本筛出 476 条退订请求。随机留出 100 条后，检索库保留 376 条。该拆分只测试退订问题。需要原论文提示词覆盖的四类表达时，按以下手动流程运行，不要把两个问题集合并统计。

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

选择以下一种方式准备数据。用 NDSS 提示词生成正常问题时执行以下命令。

```sh
python main.py --out runs/bitext bitext
```

命令从指定的 Hugging Face 仓库定位单个训练文件，记录版本与文件摘要。已有本地 Bitext train 导出时可在命令末尾加 `inputs/bitext.csv`、`inputs/bitext.jsonl` 或 `inputs/bitext.parquet`。本地文件需自行核实来源。不能访问官网或无法确定训练文件时直接使用本地导出，程序不会换数据集。

如果问题也要全部来自 Bitext，改用下面的命令。在第 3 节的 run 命令后添加 `--holdout-dir runs/bitext`，**跳过第 2 节**。如使用本地数据，在 bitext 和 --holdout 之间加文件路径。

```sh
python main.py --out runs/bitext bitext --holdout
```

`--holdout` 按原题全文去重，种子 42 抽取 100 条，检索库排除这些问题的所有同文记录。至少需要 101 条不同的取消请求。语气缺标时保留 UNKNOWN。此模式不需要 API 密钥。

### 复核混合标签

完成导入后检查 source.json 和 category_review.jsonl。原始标签 newsletter_subscription 同时包含订阅、退订和咨询。对这 999 个问题组成的已核对集合，代码按问题正文中的 unsub 或 cancel 筛出 470 条，再通过 6 个已核对的拼写变体补充 6 条。selection 字段分别标为 newsletter_keyword 和 newsletter_spelling，均为项目推断。人工复核优先，未识别的问题集合仅接受明确退订标签或复核结果。没有可用记录时停止。

1. 将 category_review.jsonl 复制到 inputs/reviewed.jsonl。可优先检查 cancellation_candidate 为 true 的行，候选标记只是关键词提示。还应检查其余行。
2. 在副本中为确认取消的行添加 `"reviewed_intent":"CANCEL"`，为无法确定或应剔除的行添加 `"reviewed_intent":"UNKNOWN"`。不要改原始问答。
3. 执行 `python main.py --out runs/confirmed bitext inputs/reviewed.jsonl`。如需留出原题，在末尾加 `--holdout`。将配置中的 corpus 指向 runs/confirmed/corpus.jsonl，留出模式下 questions 也指向同目录对应文件。

## 2. 按 NDSS 提示词生成问题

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

使用 `python main.py --out runs/baseline run --download-models` 可自动下载配置中固定的官方基线版本，推理阶段只读取本地文件。选择原题留出模式时追加 `--holdout-dir runs/bitext`。

也可按下列命令手动下载或指定已有模型路径。此时请按本地快照的实际提交号填写 retriever_version、embedding_version 和 generator_version。使用自选对照模型时省略 --download-models。

```sh
hf download facebook/contriever --revision 2bd46a25019aeea091fd42d1f0fd4801675cf699 --local-dir models/contriever --include "*.json" "*.txt" "pytorch_model.bin" "model.safetensors"
hf download google/flan-t5-small --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab --local-dir models/flan-t5-small --include "*.json" "spiece.model" "model.safetensors"
python main.py --out runs/baseline run
```

检查 questions、corpus 与模型路径。模型仅从本地读取。正常实验创建 questions.jsonl、retrieval_results.jsonl、cache_results.jsonl、correction_results.jsonl、experiment_summary.json 和 experiment_summary.csv，另存 settings.json 与独立缓存。没有复核标注时，正确性保持 UNKNOWN。

## 4. 日志比较与独立复核

```sh
python main.py --out runs/comparison compare runs/baseline/retrieval_results.jsonl runs/control/retrieval_results.jsonl
python main.py --out runs/review evaluate inputs/evaluation.jsonl
```

对照实验先复制本地配置，变更检索器名称、版本和路径，保持其余条件一致，运行 `python main.py --config control.toml --out runs/control run`。比较前按方案补充相关性标注。复核时复制缓存日志或转换已有离线记录到新的 evaluation.jsonl，按 [字段约定](DESIGN.md#独立复核) 添加证据。每个条件单独运行。复核结果写到新目录，以 query_id 回连原始实验。
