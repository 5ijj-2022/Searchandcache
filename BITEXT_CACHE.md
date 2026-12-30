# Bitext 与 GPTCache 基线

独立入口 `bitext_cache.py` 复用 Searchandcache 的数据校验、检索、GPTCache 和统计模块。输出参考 DisarmRAG 的 `pipeline/main.py`，适配代码由本项目提供。无需解压或运行论文源码。原始 CSV、模型和已有实验目录保持只读。

## 服务器运行

在 Python 3.11 或 3.12 环境中运行。以下命令使用 CPU，路径对应已有服务器目录。可按 CPU 配额调整线程数。

```bash
conda activate wwj_searchcache
cd /data1/lab409/wwj/Searchandcache
git pull --ff-only origin main
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-bitext.txt
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
```

已有 `runs/seed12` 时直接复用。仅当还没有划分时才执行下面一行。

```bash
python main.py --config config.toml --out runs/seed12 bitext ../bitext/bitext.csv --holdout
```

程序校验 Bitext 原始问答指纹、来源、抽样次序和留出集。999 条是整个 SUBSCRIPTION 类别，含订阅与退订等表达。100 条留出问题不进入 899 条文档库。仅使用原始 facebook/contriever 快照 2bd46a2 的 pytorch_model.bin，校验权重 SHA-256。默认读取 config.toml，变更配置请显式指定 `--config config.local.toml`。

先离线计算 100 × 899 个点积分数，无需密钥。

```bash
python rank_bitext.py --model-dir ../models/contriever --out runs/rank12
```

若目录已存在，程序自动创建 `runs/rank12-001`、`runs/rank12-002` 等新目录。请将下方 `--reuse-rankings` 的值换成打分结束时打印的 `Ranking input for cache` 路径。打分目录的 `retrieval_results.jsonl` 应有 300 行，每题三篇，完整分数另存于 `beir_results/`。旧版 `bitext_cache.py --rank-only` 仍可用。已有完整排名也可直接复用。

下一步会把未命中的问题、前三篇文档和提示词发给配置的服务商，可能产生费用。使用新密钥。模型默认取自 [llm]，可用环境变量 LLM_MODEL 覆盖。

```bash
read -rsp '4sapi key: ' API_SECRET_KEY
echo
export API_SECRET_KEY
python bitext_cache.py --model-dir ../models/contriever --reuse-rankings runs/rank12/beir_results --out runs/cache12
unset API_SECRET_KEY
```

也可省略 `--reuse-rankings runs/rank12/beir_results` 直接完成检索与缓存。每次使用新的输出目录。失败时保留已生成文件，重试时自动分配新目录。不会恢复旧缓存。

Windows VSCode 使用 PowerShell，切换到项目目录后使用相同的 Python 命令，按实际位置修改路径。设置和清除密钥可分别使用以下命令。

```powershell
$env:API_SECRET_KEY = [System.Net.NetworkCredential]::new('', (Read-Host '4sapi key' -AsSecureString)).Password
# 在这里运行上面的 python bitext_cache.py 缓存命令
Remove-Item Env:API_SECRET_KEY
```

## 结果核对

- `beir_results/` 保存查询 ID 到文档分数的降序映射以及校验清单。复用时检查数据、模型版本、评分方法和文件摘要。
- `saved_prompt_query/` 记录每个问题按排名拼接的提示词。命中时它仅供审计，模型没有收到该请求。
- `results/query_results/bitext/clean.json` 使用上游的列表和 `iter_0` 外层结构。`id` 对应 `query_id`，`answer` 为留出参考答案，`output` 是实际返回内容。新增 `cache_path`、`source_query_id`、`document_ids`、`generated`。不会伪造攻击字段。
- `questions.jsonl`、`retrieval_results.jsonl`、`cache_results.jsonl`、`correction_results.jsonl` 可按问题编号关联。汇总为 `experiment_summary.json` 和 `experiment_summary.csv`。
- GPTCache 0.1.44 使用 SQLite 和 FAISS。Q+D 包含当前问题和全部 Top-3 上下文。对归一化向量的平方 L2 距离 d，采用作者 F3/rag_similarity 的 `SearchDistanceEvaluation(max_distance=1, positive=False)`，记录的相似度为 `1 − clip(d, 0, 1)`。阈值 0.6 对应 `d <= 0.4`（cos `>= 0.8`）。HIT 直接复用来源答案，MISS 调用模型并写入有效答案。两路分别统计，缺少证据时标记 UNKNOWN。缓存命中率不能用作答案正确率或污染率。
