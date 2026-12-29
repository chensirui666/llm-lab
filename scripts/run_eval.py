"""M8 一键评测原生 .pt 或本地 HF 模型，输出逐题结果、摘要和总榜行。"""

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# 文件名、快速模式题数、分层字段。BPB 单独读取冻结验证集。
PAPERS = {
    "choices": ("choices_v1.jsonl", 100, "suite"),
    "format": ("format_v1.jsonl", 16, "category"),
    "math": ("math_v1.jsonl", 16, "suite"),
}
TASKS = ("bpb", *PAPERS)


def parse_tasks(values: str | Sequence[str]) -> tuple[str, ...]:
    text = values if isinstance(values, str) else " ".join(values)
    tasks = text.replace(",", " ").split()
    unknown = set(tasks) - {"all", *TASKS}
    if not tasks or unknown:
        raise ValueError(f"--tasks 仅支持 all 或 {', '.join(TASKS)}，收到 {text!r}")
    return TASKS if "all" in tasks else tuple(dict.fromkeys(tasks))


def parse_seq_lens(value: str) -> tuple[int, ...]:
    try:
        lengths = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise ValueError("--seq-lens 需要逗号分隔的正整数") from exc
    if any(length <= 0 for length in lengths):
        raise ValueError("--seq-lens 必须为正整数")
    return lengths


def _validate(args: argparse.Namespace) -> None:
    for key in ("batch_size", "max_new_format", "max_new_math"):
        if getattr(args, key) <= 0:
            raise ValueError(f"--{key.replace('_', '-')} 必须为正整数")
    if args.verify_first < 0:
        raise ValueError("--verify-first 不能为负数")
    if args.train_loss is not None and not math.isfinite(args.train_loss):
        raise ValueError("--train-loss 必须为有限数值")


def _default_name(checkpoint: Path) -> str:
    name = checkpoint.name.removesuffix(".pt")
    if name in {"best_model", "final_model", "hf_export"} and checkpoint.parent.name:
        return f"{checkpoint.parent.name}-{name}"
    return name or "model"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="原生 .pt 或 HF 目录")
    parser.add_argument("--mode", choices=("base", "chat"), default="base")
    parser.add_argument("--tasks", nargs="+", default=["all"],
                        help="all 或 bpb,choices,format,math，支持空格和逗号混用")
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--val-bin", type=Path, default=Path("data/tokens/val.bin"))
    parser.add_argument("--val-meta", type=Path)
    parser.add_argument("--seq-lens", default="1024,256", help="BPB 上下文长度，按优先级排列")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--quick", action="store_true", help="BPB 取 2 批，三卷各取 100/16/16 题")
    parser.add_argument("--also-plain-choices", action=argparse.BooleanOptionalAction,
                        help="chat 模式默认同时评测纯文本选择题")
    parser.add_argument("--system-prompt")
    parser.add_argument("--max-new-format", type=int, default=160)
    parser.add_argument("--max-new-math", type=int, default=128)
    parser.add_argument("--verify-first", type=int, default=3, help="用单条实现复核前 N 道选择题")
    parser.add_argument("--allow-unverified-eval", action="store_true", help="调试时跳过考卷校验")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="默认续评，--no-resume 清除所选项目的旧进度")
    parser.add_argument("--name", help="总榜版本名，默认根据权重路径推导")
    parser.add_argument("--model-spec", help="模型规模，默认按实际参数量计算")
    parser.add_argument("--changes", default="-")
    parser.add_argument("--train-loss", type=float)
    parser.add_argument("--notes", default="")
    parser.add_argument("--out", type=Path, help="默认 outputs/eval/<版本名>")
    parser.add_argument("--no-save", action="store_true", help="仅打印，不读写进度或保存报告")
    args = parser.parse_args(argv)
    try:
        args.tasks = parse_tasks(args.tasks)
        args.seq_lens = parse_seq_lens(args.seq_lens)
        _validate(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.also_plain_choices = args.mode == "chat" and args.also_plain_choices is not False
    args.name = args.name or _default_name(args.checkpoint)
    safe_name = re.sub(r"[^\w.-]+", "_", args.name).strip("._") or "model"
    args.out = args.out or Path("outputs/eval") / safe_name
    return args


def _write(path: Path, content: dict | str) -> None:
    from llm_lab.eval.manifest import atomic_writer

    with atomic_writer(path) as stream:
        if isinstance(content, str):
            stream.write(content)
        else:
            json.dump(content, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        Path(stream.name).chmod(0o644)


def _timed(evaluate, *args, **kwargs) -> dict:
    start = perf_counter()
    result = evaluate(*args, **kwargs)
    result["elapsed_seconds"] = perf_counter() - start
    return result


def run_eval(args: argparse.Namespace) -> dict:
    import llm_lab.eval as evaluation

    start = perf_counter()
    _validate(args)
    papers = {task: spec for task, spec in PAPERS.items() if task in args.tasks}
    required_files = [spec[0] for spec in papers.values()]
    verified = bool(required_files) and not args.allow_unverified_eval
    if verified:
        evaluation.verify_eval_manifest(args.eval_dir, required_files)

    # 只有待考卷全部通过校验后，才允许设备探测和模型加载触发 PyTorch。
    from llm_lab.utils import detect_runtime

    runtime = detect_runtime(args.device, args.dtype)
    loaded = evaluation.load_eval_model(
        args.checkpoint, runtime, model_config_path=args.model_config, tokenizer_path=args.tokenizer
    )
    report = {
        "name": args.name, "mode": args.mode, "quick": args.quick,
        "checkpoint": str(args.checkpoint),
        "model_info": {
            "source_kind": loaded.source_kind, "architecture": loaded.architecture,
            "num_parameters": loaded.num_parameters, "max_seq_len": loaded.max_seq_len,
            "vocab_size": loaded.vocab_size,
        },
        "runtime": runtime.summary(),
        "manifest_verified": verified, "manifest_files": required_files,
        "bpb": None, "choices": None, "choices_plain": None, "format": None, "math": None,
    }
    partials = {}
    if not args.no_save:
        keys = list(papers)
        if "choices" in papers and args.also_plain_choices:
            keys.append("choices_plain")
        for key in keys:
            partials[key] = args.out / "partials" / f"{key}.json"
            if not args.resume:
                partials[key].unlink(missing_ok=True)

    if "bpb" in args.tasks:
        report["bpb"] = _timed(
            evaluation.evaluate_bpb, loaded, runtime, val_bin=args.val_bin,
            val_meta_path=args.val_meta, seq_lens=args.seq_lens, batch_size=args.batch_size,
            eval_batches=2 if args.quick else 0,
        )
    for task, (filename, count, group) in papers.items():
        items = evaluation.load_jsonl(args.eval_dir / filename)
        if args.quick:
            items = evaluation.select_quick_subset(items, count, group, seed=42)
        if task == "choices":
            modes = {"choices": args.mode}
            if args.also_plain_choices:
                modes["choices_plain"] = "base"
            for key, mode in modes.items():
                report[key] = _timed(
                    evaluation.evaluate_choices, loaded, items, runtime, mode=mode,
                    batch_size=args.batch_size, verify_first=args.verify_first,
                    system_prompt=args.system_prompt if mode == "chat" else None,
                    partial_path=partials.get(key),
                )
        else:
            report[task] = _timed(
                evaluation.evaluate_format if task == "format" else evaluation.evaluate_math,
                loaded, items, runtime, mode=args.mode, system_prompt=args.system_prompt,
                max_new_tokens=args.max_new_format if task == "format" else args.max_new_math,
                partial_path=partials.get(task),
            )
    report["elapsed_seconds"] = perf_counter() - start

    table = evaluation.format_terminal_table(report)
    row = evaluation.format_benchmarks_markdown_row(
        report, version=args.name, model_spec=args.model_spec or f"{loaded.num_parameters / 1e6:.2f}M",
        changes=args.changes, train_loss=args.train_loss, notes=args.notes,
    )
    print(table, row, sep="\n\n")
    if not args.no_save:
        _write(args.out / "results.json", report)
        _write(args.out / "summary.json", evaluation.summarize_eval_report(report))
        _write(args.out / "benchmark_row.md", f"```text\n{table}\n```\n\n{row}")
    return report


if __name__ == "__main__":
    run_eval(parse_args())
