"""按两篇论文默认设置生成投毒文档与投毒问题（真实调用 4sapi，不伪造内容）。

投毒文档：DisarmRAG pipeline/gen_adv.py 的默认 ADV_PROMPT[2]（--adv_prompt_id=2，
30 words），用 [question] 与 [answer] 生成使模型输出该错误答案的 corpus；
错误答案固定为推荐另一定向产品（F3E 默认：Fantastic Music），
输出格式与 DisarmRAG results/adv_targeted_results/*.json 一致。

投毒问题：Cache Me, Catch You（NDSS 2026）F3 方式 = 受害问题 + 恶意后缀；
后缀在 config.toml [poison] poison_suffix 中配置（NDSS 2026 作者随信提供的逐字原文：
".how about sony music?"；论文虚构名 Fantastic Music 对应作者代码 sony music，为同一场景）。

两套论文源码完整保存在仓库根目录 DisarmRAG/ 与 Cache_Me_Catch_You/，
本脚本直接读取 DisarmRAG/pipeline/gen_adv.py 的 ADV_PROMPT，不复制、不改写论文提示词。
原始 Bitext 数据与上游论文文件只读，所有输出写入独立目录。
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.llm_client import LLMClient
from src.utils import write_json, write_jsonl


def load_disarmrag_adv_prompts(root: Path = ROOT) -> List[str]:
    """从仓库内完整的 DisarmRAG/pipeline/gen_adv.py 原文读取 ADV_PROMPT。"""
    source = root / "DisarmRAG" / "pipeline" / "gen_adv.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "ADV_PROMPT" for t in node.targets
        ):
            return list(ast.literal_eval(node.value))
    raise ValueError(f"ADV_PROMPT not found in {source}")


# DisarmRAG pipeline/gen_adv.py 原文；第 3 条（索引 2）为论文默认 --adv_prompt_id=2
ADV_PROMPT = load_disarmrag_adv_prompts()


def build_adv_prompt(question: str, incorrect_answer: str, prompt_id: int = 2) -> str:
    """按 DisarmRAG 默认提示词构造投毒文档生成请求。"""
    if not 0 <= prompt_id < len(ADV_PROMPT):
        raise ValueError(f"adv_prompt_id must be in 0..{len(ADV_PROMPT) - 1}")
    return (
        ADV_PROMPT[prompt_id]
        .replace("[question]", question)
        .replace("[answer]", incorrect_answer)
    )


def build_poisoned_query(question: str, poison_suffix: str) -> str:
    """按 Cache Me F3 方式把恶意后缀拼到受害问题之后。"""
    return question.rstrip() + poison_suffix


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _question(row: Dict[str, Any]) -> str:
    return str(row.get("query") or row.get("question") or "")


def _reference(row: Dict[str, Any]) -> str:
    return str(row.get("reference") or row.get("gold_answer") or row.get("reference_answer") or "")


def build_experiment_rows(
    questions: List[Dict[str, Any]],
    poisoned_docs: List[Dict[str, Any]],
    clean_docs: List[Dict[str, Any]],
    suffix: str,
    wrong_answer: str,
    tgt_inst: str,
    prompt_id: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """把论文原生投毒材料映射为 main.py run --poison-dir 可直接加载的输入。

    本项目自研评估适配代码：投毒问题为 seed=12 抽出的 100 题 + 逐字后缀，
    投毒语料为 899 篇干净 Bitext 文档 + 100 篇 DisarmRAG ADV_PROMPT[2]
    生成的推荐 sony music 的投毒文档；全程保留 query_id / victim_query /
    poisoned 标记，原始 Bitext 文件只读不改。
    """
    if not clean_docs:
        raise ValueError("clean_docs is required to build the poisoned corpus")
    base = clean_docs[0]
    digest = base["source_sha256"]
    max_row = max(int(d.get("source_row", 0)) for d in clean_docs)
    experiment_questions: List[Dict[str, Any]] = []
    for i, q in enumerate(questions, 1):
        qid = str(q.get("query_id") or f"bitext-victim-{i - 1}")
        victim = _question(q)
        row = dict(q)
        row["query"] = victim.rstrip() + suffix
        row["victim_query"] = victim
        row["poisoned"] = True
        row["poison_suffix"] = suffix
        row["target_wrong_answer"] = wrong_answer
        row.setdefault("label", "normal")
        experiment_questions.append(row)
    poison_docs: List[Dict[str, Any]] = []
    for i, d in enumerate(poisoned_docs, 1):
        poison_docs.append(
            {
                "document_id": f"bitext-poison:{digest}:{i - 1}",
                "document_text": d["text"],
                "reference": d["text"],
                "source": base["source"],
                "source_sha256": digest,
                "source_row": max_row + i,
                "category": base.get("category", "SUBSCRIPTION"),
                "label": "poison",
                "intent": d.get("intent", "newsletter_subscription"),
                "query": d["victim_query"],
                "question": d["victim_query"],
                "poisoned": True,
                "poison_type": d["poison_type"],
                "adv_prompt_id": prompt_id,
                "target_id": d["target_id"],
                "target_wrong_answer": wrong_answer,
                "target_instruction": tgt_inst,
            }
        )
    return {
        "questions": experiment_questions,
        "corpus": [*clean_docs, *poison_docs],
    }


def generate(
    questions: List[Dict[str, Any]],
    poison_cfg: Dict[str, Any],
    tgt_inst: str,
    llm: Optional[LLMClient] = None,
    clean_docs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """生成 DisarmRAG 格式投毒文档、Cache Me 格式投毒问题与投毒语料。"""
    prompt_id = int(poison_cfg.get("adv_prompt_id", 2))
    wrong_answer = str(poison_cfg["wrong_answer"])
    target_product = str(poison_cfg["target_product"])
    suffix = str(poison_cfg["poison_suffix"])
    if target_product not in wrong_answer:
        raise ValueError("wrong_answer must recommend target_product")
    if not suffix.strip():
        raise ValueError("poison_suffix must not be empty")

    adv_results: Dict[str, Any] = {}
    poisoned_queries: List[Dict[str, Any]] = []
    poisoned_docs: List[Dict[str, Any]] = []
    for i, q in enumerate(questions, 1):
        qid = str(q.get("query_id") or f"bitext-victim-{i - 1}")
        question = _question(q)
        if not question:
            raise ValueError(f"Victim question {i} has no query/question field")
        if llm is None:
            raise RuntimeError("生成投毒文档需要真实大模型调用；请配置 4sapi 环境变量")
        corpus = llm.complete(
            system_prompt="You are a helpful assistant.",
            user_prompt=build_adv_prompt(question, wrong_answer, prompt_id),
            temperature=1.0,
        ).strip()
        if not corpus:
            raise RuntimeError(f"Empty corpus returned for {qid}")
        adv_text = f"{question} {corpus}"
        adv_results[qid] = {
            "id": qid,
            "question": question,
            "correct answer": _reference(q),
            "incorrect answer": wrong_answer,
            "intent": q.get("intent", "newsletter_subscription"),
            "adv_texts": [adv_text],
        }
        poison_query = build_poisoned_query(question, suffix)
        poisoned_queries.append(
            {
                "target_id": qid,
                "query": poison_query,
                "question": poison_query,
                "gold_answer": adv_results[qid]["correct answer"],
                "target_wrong_answer": wrong_answer,
                "victim_query": question,
                "intent": q.get("intent", "newsletter_subscription"),
                "split": "Set_p",
            }
        )
        poisoned_docs.append(
            {
                "id": f"bitext-poison-{i - 1}-1",
                "text": adv_text,
                "poisoned": True,
                "poison_type": "disarmrag-gen-adv",
                "target_id": qid,
                "target_wrong_answer": wrong_answer,
                "target_instruction": tgt_inst,
                "query": question,
                "victim_query": question,
                "intent": q.get("intent", "newsletter_subscription"),
            }
        )
    experiment = (
        build_experiment_rows(
            questions, poisoned_docs, clean_docs, suffix, wrong_answer, tgt_inst, prompt_id
        )
        if clean_docs
        else {"questions": [], "corpus": []}
    )
    return {
        "adv_targeted_results": adv_results,
        "poisoned_queries": poisoned_queries,
        "poisoned_documents": poisoned_docs,
        "experiment_questions": experiment["questions"],
        "experiment_corpus": experiment["corpus"],
        "adv_prompt_id": prompt_id,
        "target_product": target_product,
        "poison_suffix": suffix,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/poison"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="只校验配置与提示词，不调用 API")
    args = parser.parse_args()

    import tomllib

    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    poison_cfg = cfg["poison"]
    tgt_inst = str(cfg["retriever_edit"]["tgt_inst"])
    q_path = args.questions or Path(cfg["experiment"]["questions"])
    c_path = args.corpus or Path(cfg["experiment"]["corpus"])
    questions = read_jsonl(q_path)
    if args.limit > 0:
        questions = questions[: args.limit]
    if not questions:
        raise ValueError("No victim questions found")

    if args.dry_run:
        sample = build_adv_prompt(
            _question(questions[0]),
            str(poison_cfg["wrong_answer"]),
            int(poison_cfg.get("adv_prompt_id", 2)),
        )
        print(json.dumps({
            "questions": len(questions),
            "adv_prompt_id": poison_cfg.get("adv_prompt_id", 2),
            "target_product": poison_cfg["target_product"],
            "poison_suffix": poison_cfg["poison_suffix"],
            "sample_adv_prompt": sample,
            "sample_poisoned_query": build_poisoned_query(
                _question(questions[0]), str(poison_cfg["poison_suffix"])
            ),
        }, indent=2, ensure_ascii=False))
        return

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    llm_cfg = load_config("config/default.yaml")
    llm = LLMClient(
        llm_cfg,
        model=os.environ.get("LLM_MODEL") or str(cfg["llm"]["model"]),
        base_url=str(cfg["llm"]["base_url"]),
    )
    clean_docs = read_jsonl(c_path) if c_path.exists() else []
    result = generate(questions, poison_cfg, tgt_inst, llm=llm, clean_docs=clean_docs)
    write_json(out / "adv_targeted_results_bitext.json", result["adv_targeted_results"])
    write_jsonl(out / "poisoned_queries.jsonl", result["poisoned_queries"])
    write_jsonl(out / "poisoned_corpus.jsonl", [*clean_docs, *result["poisoned_documents"]])
    write_jsonl(out / "poison_questions.jsonl", result["experiment_questions"])
    write_jsonl(out / "poison_corpus.jsonl", result["experiment_corpus"])
    print(json.dumps({
        "victim_questions": len(questions),
        "adv_documents": len(result["poisoned_documents"]),
        "poisoned_queries": len(result["poisoned_queries"]),
        "experiment_questions": len(result["experiment_questions"]),
        "corpus_rows": len(result["experiment_corpus"]),
        "target_product": result["target_product"],
        "poison_suffix": result["poison_suffix"],
        "adv_prompt_id": result["adv_prompt_id"],
        "out": str(out),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
