"""M6 / M9 单卡预训练与独立评测。命令行仅覆写明确传入的配方字段。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_lab.model import ModelConfig
from llm_lab.train import PretrainConfig


def _parse_decay_steps(value: str) -> int | str:
    if value == "all":
        return value
    if not value.isdecimal():
        raise argparse.ArgumentTypeError("退火步数必须是非负整数或 all")
    return int(value)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train/pretrain_v1_64m.yaml")
    parser.add_argument("--eval-only", action="store_true", help="仅做全量双口径验证")
    parser.add_argument("--weights", help="评测权重，默认依次查找最佳、最终权重和最新断点")
    parser.add_argument("--eval-samples", action="store_true", help="独立评测时同时生成续写")
    parser.add_argument("--resume", help="auto 自动续训，或指定完整断点路径")
    parser.add_argument("--wsd-decay-steps", type=_parse_decay_steps)
    parser.add_argument("--grad-accum-schedule", nargs="+", type=int)
    for name in (
        "model_config", "train_bin", "val_bin", "val_meta", "tokenizer", "output_dir",
        "run_name", "device", "dtype", "save_weights_dtype", "swanlab_project", "swanlab_mode",
        "lr_schedule", "wsd_decay_style", "doc_mask_backend", "init_from", "swa_save_dtype",
        "diag_val_bin", "diag_val_meta",
    ):
        parser.add_argument("--" + name.replace("_", "-"))
    for name in (
        "seq_len", "micro_batch_size", "grad_accum_steps", "epochs", "max_steps",
        "warmup_steps", "seed", "num_workers", "log_interval", "eval_interval", "eval_batches",
        "reference_eval_seq_len", "save_interval", "keep_last_checkpoints", "sample_interval",
        "sample_tokens", "batch_warmup_steps", "milestone_tokens", "swa_save_count",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("lr", "min_lr", "weight_decay", "grad_clip", "z_loss_weight", "swa_start_fraction"):
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    for name in (
        "compile", "fused_adamw", "export_hf", "use_swanlab", "use_wandb",
        "document_masking", "mask_cross_doc_targets", "init_optimizer",
    ):
        option = name.removeprefix("use_").replace("_", "-")
        parser.add_argument("--" + option, dest=name, action=argparse.BooleanOptionalAction)
    args = parser.parse_args(argv)
    if not args.eval_only and (args.weights is not None or args.eval_samples):
        parser.error("--weights 和 --eval-samples 仅可与 --eval-only 一起使用")
    return args


def load_configs_from_args(args: argparse.Namespace) -> tuple[PretrainConfig, ModelConfig]:
    overrides = {field.name: getattr(args, field.name, None) for field in fields(PretrainConfig)}
    cfg = PretrainConfig.from_yaml(args.config, overrides)
    model_cfg = ModelConfig.from_yaml(cfg.model_config)
    # 独立评测优先采用权重自带的模型配置，由 run_eval_only 读取后校验窗口上限。
    if not args.eval_only:
        cfg.validate(model_cfg.max_seq_len)
    return cfg, model_cfg


def resolve_eval_weights(output_dir: str | Path, weights: str | Path | None = None) -> Path:
    if weights is not None:
        path = Path(weights).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"找不到指定的评测权重：{path}")
        return path

    output = Path(output_dir)
    for name in ("best_model.pt", "final_model.pt"):
        if (output / name).is_file():
            return output / name
    checkpoints = (
        path
        for path in (output / "checkpoints").glob("step_*.pt")
        if path.stem[5:].isdecimal() and path.is_file()
    )
    latest = max(checkpoints, key=lambda path: int(path.stem[5:]), default=None)
    if latest is None:
        raise FileNotFoundError(f"{output} 下找不到评测权重或断点，请用 --weights 指定文件")
    return latest


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg, model_cfg = load_configs_from_args(args)
    if args.eval_only:
        weights = resolve_eval_weights(cfg.output_dir, args.weights)
        from llm_lab.train.pretrain import run_eval_only

        result = run_eval_only(cfg, model_cfg, weights, eval_samples=args.eval_samples)
    else:
        from llm_lab.train.pretrain import run_pretrain

        result = run_pretrain(cfg, model_cfg)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
