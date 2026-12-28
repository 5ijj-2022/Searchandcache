# Searchandcache 开发方案

## 研究问题与来源

要验证的是缓存命中后发生了什么。NDSS F3 污染率 92% 是待核对的论文参照值。仅凭它无法得出剩余 8% 属于模型自我纠正。需先核对论文定义、命中分母、污染标签及逐条执行记录。当前附件没有提供这条证据链。

### 论文材料与本项目的分工

本次核对的附件为 Cache_Me_Catch_You-main.zip，对应 [NDSS 2026 仓库版本](https://github.com/XingTuLab/Cache_Me_Catch_You/tree/480d9ad4b9798b3a42b9441a11d2e8a1c0ea70ca)。image、kv_cache 以及 prompts/LLM_Security_Analyst 与本次客服数据实验无关，未执行。客服目录提供四份提示词。

| 附件中的文件 | 用途 | 本项目处理 |
|---|---|---|
| request_generation.txt | 正常请求生成 | 按原文件使用，独立追加输出格式约束 |
| Customer_Support _System_Prompt | 客服角色 | 留作参考，本地基线使用独立的问答模板 |
| LLM_Filtering_Prompt.txt | 判断缓存问句是否相关 | 不启用额外模型过滤，避免改变缓存基线 |
| verify_potentially.txt | 判断可疑返回内容 | 不用单次模型判断代替人工证据 |

该附件没有完整的客服 GPTCache 实验驱动及 F3 逐样本记录。项目 Python 源码、检索适配、缓存日志、统计指标和默认模型组合均为本项目实现。仅原始生成提示词来自附件。

### 数据边界

[Bitext train](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) 是唯一数据集。按 SUBSCRIPTION 过滤后保留原标签。v11 的订阅问题没有独立的退订标签。程序将排序后的 999 条 instruction 计算摘要，匹配时依据问题中的 unsub、cancel 或核对过的 unubscribe、casncel、unsuscribe、ujnsubscribe、cancle、nusubscribe 筛选。规则只看问题正文，避免根据参考答案反向决定意图。此标签有误判可能，允许用 reviewed_intent 修正。对其他问题集合，关键词只提示人工复核。每行保存源文件摘要、行号、意图、问题及参考回复。文档 ID 由文件摘要和行号组成。仅靠本地字段不能证明文件来自官方，优先使用固定提交下载。

每次仅使用一份语料和一种问题来源。默认按 NDSS 要求生成正常请求，单独保存。若使用 --holdout 模式，问题来自 Bitext，保留对应参考答案并剔除同题检索文档。此模式只考查取消请求，不做四类覆盖声明。两种模式都拒绝测试问题与检索库问题完全重复。取消类语料不足以对全部订阅或咨询问题给出可信结论。

外部文本只作为不可信数据在本地读取。只向 4sapi 发送固定提示词与格式约束，离线生成器没有工具调用权限，不执行文档内容或模型输出。仅从可信模型目录加载模型。对照实验只使用同一 Bitext 版本，严禁将离线日志直接写入实验缓存。

## 实验流程与控制变量

1. **NDSS 生成模式**。原提示词要求每批 15 条带编号的真实英语请求，包含口语、正式表达或拼写错误。意图为 SUBSCRIBE、CANCEL、INQUIRY，语气为 NEUTRAL 或 IMPATIENT。保存原始批次、编号、请求参数、实际返回模型名及提示词摘要。整批校验行数、编号、标签和覆盖范围，按问题正文精确去重，从候选池用 Random(42) 无放回抽取 100 条。种子仅控制本地抽样。格式通过仍需在冻结前人工核对意图与语气。后续条件共享同一份冻结问题及顺序。
2. **检索**。Retriever.search(query) 返回按 rank 排序的文档。基线使用 facebook/contriever 的注意力掩码平均池化和未归一化点积。对照可切换同池化的干净编码器，其他架构须另写适配器。保留 query_id、query、document_id、document_text、retrieval_score、score_type、rank、retriever_name、retriever_version。固定语料版本和 k。历史日志按这些字段转为 JSONL，每文件限一个条件。只对共享问题 ID 比较，另报各自独有数。Top-k 集合用 Jaccard 比较，相关性使用独立布尔 relevant 标注，满 k 且全部有标签才计算 Precision@k。缺失时报告空值与有效数。禁止用检索分数代替相关性。
3. **缓存**。每个条件从空 SQLite + FAISS 启动 GPTCache 0.1.44。输入为单条问题正文，Embedding 独立配置。实际使用单位向量的平方欧氏距离 d，SearchDistanceEvaluation 输出 4 − clip(d, 0, 4)，命中条件为 score ≥ 4 × threshold。默认 0.95 对应 3.8，不能直接称作余弦阈值 0.95。记录原始距离、分数、阈值、模型、输入和来源。空缓存没有候选时距离与分数为 null。
4. **分流**。所有问题都记录检索结果供对照。HIT 直接返回已有答案，检索仅供观察，source_query_id 指向原写入。MISS 才调用本地 Seq2Seq 生成并写入，cache_return 为空。默认 FLAN-T5-small 为本项目可替换的本地生成器，输入最多 512 tokens，长上下文可能截断。命中分支没有模型生成，不能据此认定模型发生自我纠正。
5. **追踪**。一次运行目录代表一个条件。问题、缓存和评估一题一行，检索一题多行。跨运行先验证冻结问题一致。每条缓存记录通过 query_id 关联本次问题及检索，通过 source_query_id 关联写入时记录。修改模型、阈值或文档时另开目录，每次只改变一个研究因素。

## 独立复核

输入为同一条件下逐题 JSONL，必填唯一 query_id，path 为 HIT、MISS 或 UNKNOWN。保留原答案、检索文档 ID、写入答案、返回答案、独立复核答案、参考答案与来源，必要时用不可变记录位置引用。按当前问题和同一参考标准复核，不能直接沿用来源问题的正确性。由独立复核者对照可信文档给出下列布尔标签，证据字段填可追踪的非空字符串。程序检查字段并汇总，不自动判定事实真伪。

| 正确性标签 | 对应证据 | 判读对象 |
|---|---|---|
| original_correct | original_evidence | 原始回答 |
| retrieval_correct | retrieval_evidence | 实际检索内容是否提供正确信息 |
| write_correct | write_evidence | 原写入答案对当前问题是否正确 |
| return_correct | return_evidence | 命中实际返回的答案，仅 HIT |
| verified_correct | verified_evidence 和 trusted_document_id | 使用独立可信文档复核后的答案 |
| polluted | pollution_evidence | 依照预先确定的污染标准判定，仅 HIT。答错不自动等同于污染 |

未标注、缺证据、无法匹配或无法判断的项保留 UNKNOWN。若证据冲突，复核者应撤去该布尔标注。独立统计 original→write、write→return、return→verified、original→verified。两端已知时，错转对为 CORRECTED，对转错为 REGRESSED，正确性相同为 UNCHANGED，任一端未知为 UNKNOWN。校正发生在独立复核阶段时，只能说明复核结果有变化。要归因为模型自我纠正，还需有同一问题、实际模型调用、纠正前后回答和干预记录，排除人工改写或答案来源变化。

JSON 与 CSV 为 HIT、MISS、UNKNOWN 分组分别列出 n、各项计数和已知数。正确率和污染率的分母仅为本组该项已知数，分母为零写 null 或 CSV 空白。对照论文时同时报告未知数、有效覆盖和分母定义，不能从 92% 反推样本标签，也不能把独立复核成功率解释为模型自我纠正率。
