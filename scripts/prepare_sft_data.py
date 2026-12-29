"""按配方构建 SFT 训练集和验证集，默认强制校验并隔离 M8 冻结考卷。"""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_lab.data.sft import build_sft_dataset, load_sft_recipe


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/sft_v1_mix.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("outputs/tokenizer"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--no-eval-filter", action="store_true", help="仅限无考卷的离线调试")
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft_v1"))
    parser.add_argument("--resume", action="store_true", help="复用与本次配置匹配的已完成桶")
    parser.add_argument("--target-total", type=int, help="覆盖样本总数，按比例缩放自我认知配额")
    parser.add_argument("--local-only-smoke", action="store_true", help="仅用内置中英文样本")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    meta = build_sft_dataset(
        load_sft_recipe(args.config),
        tokenizer=args.tokenizer,
        eval_dir=None if args.no_eval_filter else args.eval_dir,
        out_dir=args.out_dir,
        resume=args.resume,
        target_total=args.target_total,
        local_only_smoke=args.local_only_smoke,
    )
    scan = meta["contamination_scan"]
    result = f"命中 {scan['hits']} 条" if scan else "已显式关闭"
    print(f"{args.out_dir} 训练 {meta['train']} 条，验证 {meta['val']} 条，M8 复检{result}")


if __name__ == "__main__":
    main()
