"""离线等权或加权合并多份 ModernLLM 权重，可同时导出 Hugging Face Qwen3。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="按权重顺序指定源文件")
    parser.add_argument("--inputs", nargs="+", help="也可用此参数统一指定源文件")
    parser.add_argument("--output", required=True, help="合并后的轻量 .pt 文件")
    parser.add_argument("--weights", nargs="+", type=float, help="逐文件系数，默认等权")
    parser.add_argument("--save-dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--export-hf", metavar="DIR", help="可选的 HF 模型导出目录")
    parser.add_argument("--tokenizer", help="随 HF 模型复制的 tokenizer.json 文件或目录")
    args = parser.parse_args(argv)
    if bool(args.paths) == bool(args.inputs):
        parser.error("请通过位置参数或 --inputs 二选一指定源文件")
    args.inputs = args.inputs or args.paths
    if args.tokenizer and not args.export_hf:
        parser.error("--tokenizer 需与 --export-hf 一起使用")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    from llm_lab.train import merge_model_weights

    result = merge_model_weights(
        args.inputs,
        args.output,
        weights=args.weights,
        save_dtype=args.save_dtype,
        export_hf_dir=args.export_hf,
        tokenizer_path=args.tokenizer,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
