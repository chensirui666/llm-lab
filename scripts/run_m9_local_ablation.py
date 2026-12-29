"""tiny_15m 等原始 Token、同样本流的整套配方对照，不做单机制归因。"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from llm_lab.train import PretrainConfig, compute_swa_save_steps


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/m9_local_ablation"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--total-tokens", type=int, default=1_048_576, help="至少 32,768，4096 的倍数"
    )
    budget.add_argument("--quick", action="store_true", help="每组 65,536 原始 Token")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.quick:
        args.total_tokens = 65_536
    return args


def build_configs(args: argparse.Namespace) -> tuple[PretrainConfig, PretrainConfig]:
    """基线用单档调度，让两组跨 epoch 时也走同一个连续样本游标。"""
    smoke = PretrainConfig.from_yaml("configs/train/pretrain_v2_smoke_15m.yaml")
    if args.total_tokens < 8 * smoke.tokens_per_step or args.total_tokens % smoke.tokens_per_step:
        raise ValueError("原始 Token 预算须至少为 32768 且是 4096 的整数倍")
    common = replace(smoke, seed=args.seed, device=args.device)
    baseline = replace(
        common,
        output_dir=args.output_dir / "m6",
        run_name="m6_cosine",
        grad_accum_schedule=[common.grad_accum_steps],
        batch_warmup_steps=0,
        lr_schedule="cosine",
        min_lr=0.1 * common.lr,
        wsd_decay_steps=0,
        document_masking=False,
        mask_cross_doc_targets=False,
        z_loss_weight=0.0,
        swa_save_count=0,
    )
    full = replace(
        common,
        output_dir=args.output_dir / "m9",
        run_name="m9_full",
        batch_warmup_steps=8,
        swa_save_count=5,
    )

    def fit_budget(cfg: PretrainConfig) -> PretrainConfig:
        schedule = cfg.build_batch_schedule()
        steps = schedule.total_steps_for_samples(args.total_tokens // cfg.seq_len)
        if schedule.tokens_before_step(steps + 1) != args.total_tokens:
            raise ValueError("调度不能精确消费指定的 Token 预算")
        decay = 0
        if cfg.lr_schedule == "wsd":
            first = compute_swa_save_steps(steps, cfg.swa_save_count, cfg.swa_start_fraction)[0]
            decay = max(steps // 3, steps - first + 1)
        return replace(
            cfg,
            max_steps=steps,
            wsd_decay_steps=decay,
            eval_interval=steps,
            save_interval=steps,
            sample_interval=steps,
        )

    return fit_budget(baseline), fit_budget(full)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    from scripts.prepare_v2_data import _check_directories

    baseline, full = build_configs(args)
    _check_directories(args.output_dir, Path(baseline.output_dir), Path(full.output_dir))
    for cfg in (baseline, full):
        directory = Path(cfg.output_dir)
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"{directory} 非空，请用 --output-dir 指定新的实验目录")

    import torch

    from llm_lab.model import ModelConfig
    from llm_lab.train.pretrain import run_eval_only, run_pretrain
    from llm_lab.train.swa import merge_model_weights

    model = ModelConfig.from_yaml(full.model_config)
    results = {}
    for key, cfg in (("m6_cosine", baseline), ("m9_raw", full)):
        report = run_pretrain(cfg, model)
        if report["raw_tokens_seen"] != args.total_tokens:
            raise RuntimeError(f"{key} 实际原始 Token 与预算不符")
        results[key] = {
            **{
                field: report[field]
                for field in (
                    "total_steps",
                    "raw_tokens_seen",
                    "valid_targets_seen",
                    "val_targets",
                    "resolved_doc_mask_backend",
                )
            },
            "val_loss": report["final_val_loss"],
            "val_bpb": report["final_val_bpb"],
        }
    snapshots = report["swa_checkpoints"]
    if len(snapshots) != 5 or len(set(snapshots)) != 5:
        raise RuntimeError("需要恰好 5 个不同的 SWA 快照")
    weights = args.output_dir / "swa_model.pt"
    merge_model_weights(snapshots, weights, save_dtype="fp32")
    swa = run_eval_only(replace(full, output_dir=args.output_dir), model, weights)
    metrics = ("val_loss", "val_bpb")
    results["m9_swa"] = {
        **results["m9_raw"],
        **{name: swa[name] for name in metrics},
        "val_targets": swa["val_targets"],
    }
    if not swa["full"] or any(row["val_targets"] != 723_605 for row in results.values()):
        raise RuntimeError("三组都必须覆盖冻结 M1 的 723,605 个验证目标")
    deltas = {
        f"{left}_minus_{right}": {
            name: results[left][name] - results[right][name] for name in metrics
        }
        for left, right in (("m9_raw", "m6_cosine"), ("m9_swa", "m6_cosine"), ("m9_swa", "m9_raw"))
    }
    summary = {
        "experiment": __doc__,
        "seed": args.seed,
        "total_tokens": args.total_tokens,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "runtime": swa["runtime"],
        },
        "configs": [baseline.to_dict(), full.to_dict()],
        "swa_checkpoints": snapshots,
        "results": results,
        "deltas": deltas,
    }
    (args.output_dir / "ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\n{__doc__} M1 全量验证 @256，SWA 沿用 raw 训练账本。")
    print("| 配方 | 步数 | 原始 Token | 有效目标 | Val Loss | Val BPB | ΔBPB vs M6 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label, row in zip(
        ("M6 Cosine", "M9 raw 末步", "M9 5 点 SWA"), results.values(), strict=True
    ):
        print(
            f"| {label} | {row['total_steps']} | {row['raw_tokens_seen']:,} | "
            f"{row['valid_targets_seen']:,} | {row['val_loss']:.6f} | {row['val_bpb']:.6f} | "
            f"{row['val_bpb'] - results['m6_cosine']['val_bpb']:+.6f} |"
        )
    print(f"\nSWA − raw：ΔBPB = {deltas['m9_swa_minus_m9_raw']['val_bpb']:+.6f}")


if __name__ == "__main__":
    main()
