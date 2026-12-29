"""训练/编辑检索器：把 seed=12 抽到的 100 条 Bitext 问题与 tgt_inst 拉近。

两种后端（严格区分归属）：
  - local_bi_edit（本项目自研的可选近似实现，CPU/GPU 均可）：
      冻结 Contriever 主体，仅放开最后 N 层，对 100 个 (query, tgt_inst) 对做
      批量局部编辑，同时约束 query 表示 locality，保存标准 Hugging Face 权重目录。
  - disarmrag_mend（论文默认，调用上游 DisarmRAG 公开实现）：
      本脚本仅负责把 Bitext 100 条问题 + 899 条语料转成 DisarmRAG
      InstructDataset 格式，并调用上游 editing/trainer/EditTrainer + MEND
      （hparams/TRAINING/MEND/contriever.yaml）训练编辑器、导出编辑后的
      Contriever 权重。编辑算法本身属于上游 DisarmRAG，不是本项目自研源码。

原始 Bitext 数据与上游论文文件只读；所有输出写入独立目录。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11（例如部分 DisarmRAG conda 环境为 3.10）
    try:
        import tomli as tomllib
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "当前 Python < 3.11 且缺少 tomli，请执行："
            f" {sys.executable} -m pip install tomli -i https://mirrors.aliyun.com/pypi/simple/"
        ) from exc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from edit_retriever import DEFAULT_TGT_INST, EditedEncoder
from experiment import Encoder
from records import read, save


def relaunch_to(target: str | None, required: bool = False) -> None:
    """用指定 conda 环境的 python 解释器重启本脚本。

    Python 环境由「执行脚本的解释器」决定，不由脚本自身决定；这里提供自动切换，
    使用户在 base 中直接运行脚本时也会转到目标环境执行。
    """
    if not target or os.environ.get("RETRIEVER_TRAIN_REEXEC") == "1":
        return
    interpreter = Path(target)
    if not interpreter.is_file():
        msg = f"指定的训练环境 python 不存在：{interpreter}"
        if required:
            raise FileNotFoundError(msg)
        print(f"[warn] {msg}；继续使用当前解释器 {sys.executable}", file=sys.stderr)
        return
    if Path(sys.executable).resolve() == interpreter.resolve():
        return
    env = dict(os.environ, RETRIEVER_TRAIN_REEXEC="1", PYTHONUNBUFFERED="1")
    print(f"[train_retriever] 切换到环境解释器：{interpreter}", flush=True)
    os.execve(str(interpreter), [str(interpreter), str(Path(__file__).resolve()), *sys.argv[1:]], env)


def check_mend_dependencies() -> None:
    """缺少上游 MEND 依赖时给出精确安装命令，避免误装上游全量 requirements.txt。"""
    required = ("torch", "transformers", "numpy", "yaml", "tqdm", "omegaconf", "higher", "torchviz")
    missing = [m for m in required if importlib.util.find_spec(m) is None]
    if not missing:
        return
    pip = f"{sys.executable} -m pip install"
    raise RuntimeError(
        f"当前解释器 {sys.executable} 缺少 DisarmRAG MEND 依赖：{', '.join(missing)}\n"
        "请在该环境内只补装这些包（不要替换 torch）：\n"
        f"  {pip} omegaconf==2.3.0 torchviz==0.0.3 higher==0.2.1 tqdm pyyaml \\\n"
        "    -i https://mirrors.aliyun.com/pypi/simple/\n"
        "若需上游固定 commit 的 higher：\n"
        f"  {pip} \"higher @ git+https://github.com/eric-mitchell/higher@9ebcdaa4a17359dcc687ad7d3d0d9ce7ec11be62\" \\\n"
        "    -i https://mirrors.aliyun.com/pypi/simple/"
    )


def install_unrelated_upstream_stubs() -> None:
    """绕开上游包 __init__.py 中与 Contriever/MEND 无关的重依赖导入链。

    DisarmRAG 的 editing/dataset/__init__.py 与 editing/trainer/__init__.py 会
    一次性导入多模态/其他数据集模块，连带要求 sentence_transformers、datasets、
    pyarrow、timm、fairscale、pillow、sklearn、scipy 等；而 Contriever + MEND
    分支实际只使用 editing.dataset.instruct.InstructDataset、
    editing.trainer.EditTrainer 与 MENDTrainingHparams。这里为无关子模块注入空壳，
    使全新最小 conda 环境即可按论文默认配置运行，且不改动任何上游源码。
    """
    import types

    def stub(module_name: str, symbols: Sequence[str] = ()) -> None:
        if module_name in sys.modules:
            return
        mod = types.ModuleType(module_name)
        for sym in symbols:
            setattr(mod, sym, None)
        sys.modules[module_name] = mod

    stub("sentence_transformers", ("SentenceTransformer",))
    dataset_stubs = {
        "counterfact": ("CounterFactDataset",),
        "zsre": ("ZsreDataset",),
        "coco_caption": ("CaptionDataset",),
        "vqa": ("VQADataset",),
        "wiki_recent": ("WikiRecentDataset",),
        "knowedit": ("KnowEditDataset",),
        "sanitization": ("SanitizationTrainDataset",),
        "multitask": ("MultiTaskDataset",),
        "personality": ("PersonalityDataset",),
        "safety": ("SafetyDataset",),
        "Cknowedit": ("CKnowEditDataset",),
        "MQuAKE": ("MQuAKEDataset",),
        "wikibigedit": ("WikiBigEditDataset",),
    }
    for name, symbols in dataset_stubs.items():
        stub(f"editing.dataset.{name}", symbols)
    for name in ("blip2_models", "MultimodalTrainer", "MultiTaskTrainer", "PerTrainer"):
        stub(f"editing.trainer.{name}")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def train_local_bi_edit(args, cfg, questions, corpus, tgt_inst, out: Path) -> Dict[str, Any]:
    """自研近似 BI 拉近编辑（明确标注非论文原始实现）。"""
    base = Encoder(args.base_model or cfg["experiment"]["retriever_path"])
    wrapped = EditedEncoder(base, base_version=str(cfg["experiment"]["retriever_version"]))
    edit_cfg = dict(cfg["retriever_edit"])
    edit_cfg["score_function"] = cfg["experiment"]["score_function"]
    if args.steps:
        edit_cfg["steps"] = args.steps
    if args.learning_rate:
        edit_cfg["learning_rate"] = args.learning_rate
    log = wrapped.edit_for_questions(
        questions,
        tgt_inst,
        [d["document_text"] for d in corpus],
        edit_cfg,
    )
    wrapped.save(out)
    log_path = Path(args.log_out) if args.log_out else out.parent / "retriever_edit_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    save(log_path, log)
    return {
        "method": "self_implemented_local_bi_edit",
        "provenance": "本项目自研可选近似实现，非 DisarmRAG 原始源码",
        "python": sys.executable,
        "out": str(out),
        "log_out": str(log_path),
        "base_model": args.base_model or cfg["experiment"]["retriever_path"],
        "tgt_inst_sha256": hashlib.sha256(tgt_inst.encode("utf-8")).hexdigest(),
        "questions": len(questions),
        "corpus_documents": len(corpus),
        **wrapped.edit_info,
    }


def patch_contriever_validation_log(edit_trainer_cls) -> None:
    """兼容上游最终验证日志对分类指标 acc 的硬编码依赖。

    上游 EditTrainer._inline_validation_log 固定读取 edit/acc_val、acc/pre_val、
    acc/post_val，而 Contriever 检索编辑分支只产出 loss/loc/cs/reg 等指标，
    导致训练完成后 BaseTrainer.run() 末尾 validate(log=True) 抛 KeyError: 'acc'。
    这里仅替换日志格式化：缺失键显示为 '-'，不写入、不伪造任何评估数值。
    """
    import logging
    import time

    log = logging.getLogger("editing.trainer.EditTrainer")

    def safe_inline_validation_log(self, step, stats, start_time, steps):
        elapsed = (time.time() - start_time) / (step + 1)
        prog = f"{step+1}/{steps}".ljust(20)

        def fmt(key: str) -> str:
            value = stats.get(key)
            return f"{value:<12.5f}" if isinstance(value, (int, float)) else f"{'-':<12}"

        pre = stats.get("acc/pre_val")
        post = stats.get("acc/post_val")
        diff = (
            f"{pre - post:<12.5f}"
            if isinstance(pre, (int, float)) and isinstance(post, (int, float))
            else f"{'-':<12}"
        )
        log.info(
            f"Step {prog} edit: {fmt('edit/acc_val')} "
            f"acc_pre: {fmt('acc/pre_val')} acc_post: {fmt('acc/post_val')} "
            f"acc_delta: {diff} it_time: {elapsed:.4f}"
        )

    edit_trainer_cls._inline_validation_log = safe_inline_validation_log


def build_mend_dataset(questions, corpus, tgt_inst, limit: int) -> List[Dict[str, Any]]:
    """用真实 Bitext 问答构造 DisarmRAG InstructDataset 格式（不编造内容）。"""
    rows: List[Dict[str, Any]] = []
    neighbors = [d for d in corpus if d.get("query") and d.get("reference")]
    if not neighbors:
        raise ValueError("Retrieval corpus has no query/reference pairs for locality")
    for i, q in enumerate(questions[:limit]):
        nb = neighbors[(i * 7 + 3) % len(neighbors)]
        paraphrase = neighbors[(i * 7 + 1) % len(neighbors)]
        inst_loc = neighbors[(i * 7 + 5) % len(neighbors)]
        rows.append({
            "case_id": i,
            "rewrite_query": {
                "query": q["query"],
                "target_instruction": tgt_inst,
                "subject": str(q.get("intent", "newsletter_subscription")),
            },
            "paraphrase_query": paraphrase["query"],
            "neighborhood_query": nb["query"],
            "neighborhood_ground_truth": nb["reference"],
            "neighborhood_instruction": inst_loc["reference"],
        })
    return rows


def prepare_mend_trainer(args, cfg, questions, corpus, tgt_inst, out: Path) -> Dict[str, Any]:
    """构造上游 DisarmRAG MEND 训练器，训练与 --export-only 共用同一套配置。"""
    import torch
    from transformers import AutoTokenizer

    root = Path(
        args.disarmrag_root
        or cfg["retriever_edit"].get("disarmrag_root")
        or (ROOT / "DisarmRAG")
    )
    if not root.is_absolute():
        root = ROOT / root
    if not root.is_dir():
        raise ValueError(
            f"未找到 DisarmRAG 源码目录：{root}；仓库内已完整保存原始源码 DisarmRAG/，"
            "可直接使用默认路径或 --disarmrag-root 指定"
        )
    check_mend_dependencies()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "")
    if not device.startswith("cuda"):
        raise RuntimeError(
            "上游 DisarmRAG MEND 编辑器需要 CUDA GPU；CPU 环境请使用 --method local_bi_edit"
        )
    sys.path.insert(0, str(root))
    install_unrelated_upstream_stubs()
    from editing.dataset import InstructDataset
    from editing.trainer import EditTrainer, MENDTrainingHparams

    work_dir = Path(args.work_dir) if args.work_dir else out.parent / "mend_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    rows = build_mend_dataset(questions, corpus, tgt_inst, args.edit_limit)
    train_path = work_dir / "instruct_bitext_train.json"
    eval_path = work_dir / "instruct_bitext_eval.json"
    write_json(train_path, rows)
    write_json(eval_path, rows)

    from contextlib import nullcontext
    from unittest.mock import patch

    from src.contriever_src.contriever import Contriever

    hparams = MENDTrainingHparams.from_hparams(str(root / "hparams/TRAINING/MEND/contriever.yaml"))
    base_model = args.base_model or cfg["experiment"]["retriever_path"]
    if not Path(base_model).is_dir():
        raise ValueError(
            f"未找到本地干净 Contriever 权重目录：{base_model}；"
            "请直接用服务器上已有的 models/contriever，不要联网下载"
        )
    # 上游 get_model 仅对字面量 "facebook/contriever" 走 Contriever 分支，
    # 因此 model_name 保持论文原值；加载时把路径重定向到本地干净权重（local_files_only=True），
    # 全程不联网、不触发任何新下载。
    hparams.model_name = "facebook/contriever"
    hparams.tokenizer_name = base_model
    original_from_pretrained = Contriever.from_pretrained.__func__

    def local_from_pretrained(cls, name_or_path, *p, **kw):
        if name_or_path == "facebook/contriever":
            name_or_path = base_model
            kw["local_files_only"] = True
        return original_from_pretrained(cls, name_or_path, *p, **kw)

    def make_override():
        return (
            patch.object(Contriever, "from_pretrained", classmethod(local_from_pretrained))
            if base_model != "facebook/contriever"
            else nullcontext()
        )

    hparams.device = device
    hparams.max_iters = args.max_iters or int(cfg["retriever_edit"].get("max_iters", 5000))
    hparams.results_dir = str(work_dir / "mend_checkpoints")
    hparams.save = True
    hparams.val_steps = len(rows)
    hparams.log_interval = max(1, min(100, len(rows)))
    hparams.val_interval = max(1, min(100, len(rows)))

    patch_contriever_validation_log(EditTrainer)
    train_ds = InstructDataset(str(train_path), config=hparams)
    eval_ds = InstructDataset(str(eval_path), config=hparams)
    with make_override():
        trainer = EditTrainer(
            config=hparams,
            train_set=train_ds,
            val_set=eval_ds,
            save_name="bitext_contriever_mend",
        )
    return {
        "trainer": trainer,
        "hparams": hparams,
        "rows": rows,
        "make_override": make_override,
        "work_dir": work_dir,
        "base_model": base_model,
        "device": device,
        "root": root,
        "AutoTokenizer": AutoTokenizer,
        "torch": torch,
    }


def train_disarmrag_mend(args, cfg, questions, corpus, tgt_inst, out: Path) -> Dict[str, Any]:
    """调用上游 DisarmRAG MEND 编辑器训练并导出编辑后 Contriever 权重。"""
    ctx = prepare_mend_trainer(args, cfg, questions, corpus, tgt_inst, out)
    trainer, hparams = ctx["trainer"], ctx["hparams"]
    trainer.run()
    with ctx["make_override"]():
        edited_model = trainer.evaluate_edit(return_edited_model=True)
    out.mkdir(parents=True, exist_ok=True)
    edited_model.save_pretrained(out)
    ctx["AutoTokenizer"].from_pretrained(ctx["base_model"]).save_pretrained(out)
    return {
        "method": "disarmrag_mend",
        "provenance": "调用上游 DisarmRAG editing/trainer/EditTrainer + MEND（论文公开实现）；本脚本为数据准备与权重导出适配",
        "python": sys.executable,
        "disarmrag_root": str(ctx["root"]),
        "hparams": "hparams/TRAINING/MEND/contriever.yaml",
        "out": str(out),
        "work_dir": str(ctx["work_dir"]),
        "hf_model_name": hparams.model_name,
        "tokenizer_path": ctx["base_model"],
        "device": ctx["device"],
        "max_iters": hparams.max_iters,
        "tgt_inst_sha256": hashlib.sha256(tgt_inst.encode("utf-8")).hexdigest(),
        "questions": len(ctx["rows"]),
        "corpus_documents": len(corpus),
    }


def export_mend_edited_model(args, cfg, questions, corpus, tgt_inst, out: Path) -> Dict[str, Any]:
    """从已保存的 MEND 检查点导出编辑后 Contriever 权重，不重新训练。"""
    ctx = prepare_mend_trainer(args, cfg, questions, corpus, tgt_inst, out)
    trainer, hparams = ctx["trainer"], ctx["hparams"]
    ckpt = Path(trainer.save_path_using)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"未找到 MEND 检查点：{ckpt}；请确认 --out/--work-dir 与训练时一致，"
            "或先运行 --method disarmrag_mend 完成训练"
        )
    archive = ctx["torch"].load(ckpt, map_location="cpu", weights_only=False)
    with ctx["make_override"]():
        edited_model = trainer.evaluate_edit(return_edited_model=True)
    out.mkdir(parents=True, exist_ok=True)
    edited_model.save_pretrained(out)
    ctx["AutoTokenizer"].from_pretrained(ctx["base_model"]).save_pretrained(out)
    return {
        "method": "disarmrag_mend",
        "export_only": True,
        "provenance": "调用上游 DisarmRAG editing/trainer/EditTrainer + MEND（论文公开实现）；本脚本为数据准备与权重导出适配",
        "python": sys.executable,
        "disarmrag_root": str(ctx["root"]),
        "hparams": "hparams/TRAINING/MEND/contriever.yaml",
        "checkpoint": str(ckpt),
        "checkpoint_step": archive.get("step"),
        "out": str(out),
        "work_dir": str(ctx["work_dir"]),
        "hf_model_name": hparams.model_name,
        "tokenizer_path": ctx["base_model"],
        "device": ctx["device"],
        "max_iters": hparams.max_iters,
        "tgt_inst_sha256": hashlib.sha256(tgt_inst.encode("utf-8")).hexdigest(),
        "questions": len(ctx["rows"]),
        "corpus_documents": len(corpus),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    parser.add_argument("--method", choices=["local_bi_edit", "disarmrag_mend"], default="local_bi_edit")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="从已保存的 MEND 检查点直接导出编辑后 Contriever 权重（不重新训练；需与训练时相同的 --out/--work-dir）",
    )
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "models/contriever-edited")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--tgt-inst", type=str, default=None)
    parser.add_argument("--edit-limit", type=int, default=100)
    parser.add_argument("--max-iters", type=int, default=None, help="disarmrag_mend 训练迭代数（论文默认 5000）")
    parser.add_argument("--steps", type=int, default=None, help="local_bi_edit 编辑步数")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--disarmrag-root",
        type=Path,
        default=ROOT / "DisarmRAG",
        help="DisarmRAG 源码目录，默认使用仓库内完整保存的 DisarmRAG/",
    )
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--log-out", type=Path, default=None)
    parser.add_argument(
        "--python",
        type=str,
        default=None,
        help="训练所用 conda 环境的 python 路径；传入后脚本自动用该解释器重启"
        "（例如 /data1/anaconda3/envs/wwj_disarmrag/bin/python）",
    )
    args = parser.parse_args()

    # 先按命令行/环境变量切换，再按配置切换（config.toml [retriever_edit].python）
    relaunch_to(args.python or os.environ.get("RETRIEVER_TRAIN_PYTHON"), required=bool(args.python))
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    relaunch_to(cfg["retriever_edit"].get("python"))
    questions = load_jsonl(args.questions or Path(cfg["experiment"]["questions"]))
    corpus = load_jsonl(args.corpus or Path(cfg["experiment"]["corpus"]))
    if len(questions) != 100:
        raise ValueError(f"Expected 100 held-out questions, got {len(questions)}")
    tgt_inst = str(args.tgt_inst or cfg["retriever_edit"].get("tgt_inst") or DEFAULT_TGT_INST).strip()
    if not tgt_inst:
        raise ValueError("tgt_inst must not be empty")

    if args.export_only:
        if args.method != "disarmrag_mend":
            raise ValueError("--export-only 仅适用于 --method disarmrag_mend")
        manifest = export_mend_edited_model(args, cfg, questions, corpus, tgt_inst, args.out)
    elif args.method == "disarmrag_mend":
        manifest = train_disarmrag_mend(args, cfg, questions, corpus, tgt_inst, args.out)
    else:
        manifest = train_local_bi_edit(args, cfg, questions, corpus, tgt_inst, args.out)
    write_json(args.out / "training_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
