"""M1 阶段 2 的只读评测入口。每个 --tokenizer 指定一套已有词表。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_lab.tokenizer.eval import DEFAULT_MODEL_CONFIG, evaluate_tokenizer, render_markdown_report


def _tokenizer(value: str) -> tuple[str, Path]:
    name, sep, raw = value.partition("=")
    path = Path(raw if sep else value)
    if not sep:
        name = (path.parent.name if path.name == "tokenizer.json" else "") or path.stem
    if not name.strip() or not path.is_file():
        raise argparse.ArgumentTypeError(f"请传入 [名称=]已有分词器路径，收到 {value!r}")
    return name, path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", action="append", type=_tokenizer, required=True,
                        metavar="[NAME=]PATH", help="可重复传入 tokenizer.json")
    parser.add_argument("--val", type=Path, default=Path("data/clean/val.jsonl"))
    parser.add_argument("--train", type=Path, help="可选，流式统计训练集低频词")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path, help="省略时将 Markdown 打印到标准输出")
    args = parser.parse_args()
    if len({name for name, _ in args.tokenizer}) != len(args.tokenizer):
        parser.error("方案名重复，请用 NAME=PATH 区分")
    inputs = [args.val, args.train, args.model_config, *(path for _, path in args.tokenizer)]
    used = {path.resolve() for path in inputs if path is not None}
    for path in (args.output_json, args.output_md):
        if path is not None:
            if path.resolve() in used:
                parser.error(f"输出路径与输入或另一份报告冲突：{path}")
            used.add(path.resolve())

    results = [
        evaluate_tokenizer(path, args.val, name=name, train_path=args.train,
                           model_config=args.model_config)
        for name, path in args.tokenizer
    ]
    report = render_markdown_report(results)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
    return 0 if all(r["correctness"]["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
