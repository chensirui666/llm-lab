"""M7 单卡对话微调与独立评测。只覆写显式传入的字段。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_pretrain import resolve_eval_weights
else:
    from .run_pretrain import resolve_eval_weights

from llm_lab.model import ModelConfig
from llm_lab.train import SFTConfig


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train/sft_v1_64m.yaml")
    parser.add_argument("--eval-only", action="store_true", help="仅做全量验证")
    parser.add_argument("--weights", help="评测权重，默认依次查找最佳、最终权重和最新断点")
    parser.add_argument("--eval-samples", action="store_true", help="独立评测时同时运行固定探针")
    parser.add_argument("--resume", help="auto 自动续训，或指定完整 SFT 断点路径")
    parser.add_argument("--init-from", help="非续训时加载的底座权重")
    parser.add_argument("--betas", nargs=2, type=float)
    for field in fields(SFTConfig):
        name = field.name
        if name in {"resume", "init_from", "betas"}:
            continue
        option = "--" + name.removeprefix("use_").replace("_", "-")
        kind = type(field.default)
        if kind is bool:
            parser.add_argument(option, dest=name, action=argparse.BooleanOptionalAction)
        else:
            parser.add_argument(option, type=kind if kind in (int, float) else str)
    args = parser.parse_args(argv)
    if not args.eval_only and (args.weights is not None or args.eval_samples):
        parser.error("--weights 和 --eval-samples 仅可与 --eval-only 一起使用")
    return args


def load_configs_from_args(args: argparse.Namespace) -> tuple[SFTConfig, ModelConfig]:
    overrides = {field.name: getattr(args, field.name) for field in fields(SFTConfig)}
    cfg = SFTConfig.from_yaml(args.config, overrides)
    model_cfg = ModelConfig.from_yaml(cfg.model_config)
    if not args.eval_only:
        cfg.validate(model_cfg.max_seq_len)
    return cfg, model_cfg


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg, model_cfg = load_configs_from_args(args)
    if args.eval_only:
        weights = resolve_eval_weights(cfg.output_dir, args.weights)
        from llm_lab.train import run_sft_eval_only

        result = run_sft_eval_only(cfg, model_cfg, weights, eval_samples=args.eval_samples)
    else:
        from llm_lab.train import run_sft

        result = run_sft(cfg, model_cfg)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
