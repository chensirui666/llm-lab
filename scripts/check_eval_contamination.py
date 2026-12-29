"""扫描预训练或对话 JSONL；每个子卷对同一行最多计一次。"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_lab.eval.contamination import EvalContaminationIndex, scan_jsonl_files
from llm_lab.eval.manifest import atomic_writer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--write-clean-dir", type=Path)
    parser.add_argument("--ngram-size", type=int, default=13)
    args = parser.parse_args()
    if args.out:
        protected = {path.resolve() for path in args.input}
        if args.write_clean_dir:
            protected.update((args.write_clean_dir / path.name).resolve() for path in args.input)
        if args.out.resolve() in protected:
            parser.error("报告不能覆盖输入或清洗结果")
    index = EvalContaminationIndex.from_eval_dir(args.eval_dir, args.ngram_size)
    report = scan_jsonl_files(args.input, index, args.write_clean_dir)
    if args.out:
        with atomic_writer(args.out) as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    print("子卷\t扫描条数\t命中条数\t污染率")
    for name, stats in {"总计": report, **report["by_suite"]}.items():
        print(f"{name}\t{stats['total']}\t{stats['hits']}\t{stats['hit_rate']:.2%}")


if __name__ == "__main__":
    main()
