"""M4 经典 GPT 真实语料基线。运行 python scripts/run_m4_baseline.py [--swanlab]。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_m2_minimal_lm import (
    PROMPTS,
    _checked_loss,
    _compare_samples,
    _evaluate,
    _load_codec,
    compute_bpb,
    get_bytes_per_token,
    render_ascii_curve,
    select_eval_indices,
)


def compute_lr(
    step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int
) -> float:
    """从第 1 步开始线性预热，之后从峰值余弦衰减至最后一步的 min_lr。"""
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps 必须是正整数")
    if type(step) is not int or not 1 <= step <= total_steps:
        raise ValueError("step 必须是 [1, total_steps] 内的整数")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps 必须是非负整数")
    if type(max_lr) not in (float, int) or not math.isfinite(max_lr) or max_lr <= 0:
        raise ValueError("--lr 必须是有限正数")
    if type(min_lr) not in (float, int) or not math.isfinite(min_lr) or not 0 <= min_lr <= max_lr:
        raise ValueError("--min-lr 必须是 [0, --lr] 内的有限数")

    if step <= warmup_steps:
        return max_lr * (step / warmup_steps)
    if step == total_steps:
        return min_lr
    # 无预热时第 1 步即为峰值；总共只有 1 步时以上面的末步规则为准。
    peak = max(1, warmup_steps)
    if step == peak:
        return max_lr
    progress = (step - peak) / (total_steps - peak)
    return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default="configs/model/tiny_15m_classic.yaml")
    parser.add_argument("--train-bin", default="data/tokens/train.bin")
    parser.add_argument("--val-bin", default="data/tokens/val.bin")
    parser.add_argument("--val-meta", default="data/tokens/val.meta.json")
    parser.add_argument("--tokenizer", default="outputs/tokenizer/tokenizer.json")
    parser.add_argument("--output-dir", default="outputs/m4_baseline")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=0,
        help="中途验证批数，0 表示全量（默认），正数表示均匀抽样。第 0 步和最终步始终全量。",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--sample-tokens", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--swanlab-project", default="llm-lab")
    parser.add_argument("--swanlab-mode")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run-name", default="m4_classic_tiny15m")
    args = parser.parse_args(argv)
    for key in ("seq_len", "batch_size", "train_steps", "eval_interval", "sample_tokens"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} 必须是正整数")
    for key in ("eval_batches", "warmup_steps"):
        if getattr(args, key) < 0:
            parser.error(f"--{key.replace('_', '-')} 不能为负")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 必须在 [0, 2**32 - 1] 内")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay 必须是有限非负数")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        parser.error("--grad-clip 必须是有限正数")
    try:
        compute_lr(1, args.train_steps, args.lr, args.min_lr, args.warmup_steps)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def build_param_groups(model, weight_decay: float) -> list[dict]:
    """共享权重只更新一次，仅矩阵及更高维参数参与权重衰减。"""
    seen = set()
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        group = decay if param.ndim >= 2 else no_decay
        group.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _new_model(cfg, runtime):
    from llm_lab.model import GPTClassic

    model = GPTClassic(cfg).to(runtime.device)
    # 设备迁移可能替换 Parameter，在创建优化器前恢复共享。
    if cfg.tie_word_embeddings and model.lm_head.weight is not model.embed_tokens.weight:
        model.lm_head.weight = model.embed_tokens.weight
    return model


def _update(model, loss, optimizer, scaler, grad_clip) -> float:
    """先还原真实梯度再裁剪，返回裁剪前的全局范数。"""
    import torch

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
    if not math.isfinite(grad_norm):
        raise FloatingPointError(f"梯度范数非有限值：{grad_norm}")
    scaler.step(optimizer)
    scaler.update()
    return grad_norm


def _sample(model, codec, runtime, args):
    import torch

    from llm_lab.utils import seed_everything

    seed_everything(args.seed)
    model.eval()
    samples = {}
    for prompt in PROMPTS:
        ids = codec.encode(prompt, add_special_tokens=False).ids
        x = torch.tensor([ids], dtype=torch.long, device=runtime.device)
        for temperature, top_k in ((0.8, 50), (0.0, None)):
            output = model.generate(
                x, max_new_tokens=args.sample_tokens, temperature=temperature, top_k=top_k
            )
            continuation = codec.decode(output[0, len(ids) :].tolist(), skip_special_tokens=False)
            samples[prompt, temperature] = prompt + continuation
    return samples


def _train(model, runtime, train_loader, val_loader, logger, args, bpt, init_loss):
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, Subset

    intermediate_loader = val_loader
    count = args.eval_batches * args.batch_size
    if 0 < count < len(val_loader.dataset):
        indices = select_eval_indices(len(val_loader.dataset), count)
        intermediate_loader = DataLoader(
            Subset(val_loader.dataset, indices), batch_size=args.batch_size
        )
    groups = build_param_groups(model, args.weight_decay)
    optimizer = AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    scaler = runtime.create_grad_scaler()
    train_curve, val_curve = [], [(0, init_loss)]
    batches = iter(train_loader)
    tokens_seen = 0
    for step in range(1, args.train_steps + 1):
        start = time.perf_counter()
        try:
            x, y = next(batches)
        except StopIteration:
            batches = iter(train_loader)
            x, y = next(batches)
        lr = compute_lr(step, args.train_steps, args.lr, args.min_lr, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with runtime.autocast():
            loss = model(x.to(runtime.device), y.to(runtime.device)).loss
        value = _checked_loss(loss)
        grad_norm = _update(model, loss, optimizer, scaler, args.grad_clip)
        speed = y.numel() / (time.perf_counter() - start)
        tokens_seen += y.numel()
        train_curve.append((step, value))
        metrics = {
            "train/loss": value,
            "train/lr": lr,
            "train/grad_norm": grad_norm,
            "train/tok_per_sec": speed,
            "train/tokens_seen": tokens_seen,
        }
        final = step == args.train_steps
        if final or step % args.eval_interval == 0:
            loader = val_loader if final else intermediate_loader
            full = loader is val_loader
            val_loss = _evaluate(model, runtime, loader, full=full)
            val_curve.append((step, val_loss))
            metrics.update({"val/loss": val_loss, "val/bpb": compute_bpb(val_loss, bpt)})
            scope = "全量" if full else f"均匀 {args.eval_batches} 批"
            print(
                f"{step}/{args.train_steps}  train={value:.4f}  lr={lr:.3g}  "
                f"grad_norm={grad_norm:.3f}  {speed:,.0f} tok/s  "
                f"val ({scope})={val_loss:.4f}  BPB={metrics['val/bpb']:.4f}",
                flush=True,
            )
        logger.log(step, metrics)
    return train_curve, val_curve, tokens_seen


def main() -> None:
    args = parse_args()
    import torch
    from torch.utils.data import DataLoader

    from llm_lab.data.memmap import MemmapTokenDataset
    from llm_lab.model import ModelConfig
    from llm_lab.utils import MetricLogger, detect_runtime, save_config_snapshot, seed_everything

    cfg = ModelConfig.from_yaml(args.model_config)
    if args.seq_len > cfg.max_seq_len:
        raise ValueError(f"--seq-len 不能超过模型的 max_seq_len={cfg.max_seq_len}")
    runtime = detect_runtime(args.device, args.dtype)
    seed_everything(args.seed)
    print(f"{cfg.name}  {runtime.summary()}", flush=True)
    codec, vocab_size = _load_codec(args.tokenizer)
    meta = json.loads(Path(args.val_meta).read_text(encoding="utf-8"))
    if not cfg.vocab_size == meta["vocab_size"] == vocab_size:
        raise ValueError("模型、val.meta.json 和 tokenizer 的 vocab_size 必须一致")
    train = MemmapTokenDataset(args.train_bin, args.seq_len)
    val = MemmapTokenDataset(args.val_bin, args.seq_len)
    if val.data.total_tokens != meta["total_tokens"]:
        raise ValueError("val.bin 的 Token 数与 val.meta.json 不一致")
    bpt = get_bytes_per_token(meta)
    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    if len(train_loader) == 0:
        raise ValueError("训练集不足一个完整 batch，请减小 --batch-size 或 --seq-len")
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, drop_last=False)
    model = _new_model(cfg, runtime)
    theory = math.log(cfg.vocab_size)
    output = Path(args.output_dir)
    config = {
        "args": vars(args),
        "model": cfg.to_dict(),
        "runtime": runtime.summary(),
        "num_parameters": model.num_parameters(),
        "bytes_per_token": bpt,
    }
    save_config_snapshot(config, output)
    logger = MetricLogger(
        output_dir=output,
        run_name=args.run_name,
        config=config,
        use_swanlab=args.swanlab,
        swanlab_project=args.swanlab_project,
        swanlab_mode=args.swanlab_mode,
        use_wandb=args.wandb,
    )
    try:
        start = time.perf_counter()
        init_loss = _evaluate(model, runtime, val_loader)
        init_bpb = compute_bpb(init_loss, bpt)
        logger.log(0, {"val/loss": init_loss, "val/bpb": init_bpb})
        print(f"ln(V)={theory:.4f}  全量 val={init_loss:.4f}  BPB={init_bpb:.4f}", flush=True)
        calibrated = 9.30 <= init_loss <= 9.55 if cfg.vocab_size == 12288 else None
        if calibrated is False:
            print("警告：初始 val_loss 超出 M4 验收区间 [9.30, 9.55]", flush=True)
        before = _sample(model, codec, runtime, args)
        # 让训练时的 dropout 与演示续写长度无关。
        seed_everything(args.seed)
        train_curve, val_curve, tokens_seen = _train(
            model, runtime, train_loader, val_loader, logger, args, bpt, init_loss
        )
        after = _sample(model, codec, runtime, args)
        elapsed = time.perf_counter() - start
        samples = _compare_samples(before, after)
        print(f"续写对照（每条 {args.sample_tokens} 个 Token）")
        print(samples)
        (output / "samples.txt").write_text(samples, encoding="utf-8")
        logger.log_text("samples", samples, step=args.train_steps)
        curves = {"train": train_curve, "val": val_curve}
        print(render_ascii_curve(curves, "Train / validation loss", ref_line=theory))
        final_loss = val_curve[-1][1]
        best_step, best_loss = min(val_curve, key=lambda point: point[1])
        summary = {
            "run_name": args.run_name,
            "num_parameters": model.num_parameters(),
            "theoretical_loss": theory,
            "init_val_loss": init_loss,
            "init_val_bpb": init_bpb,
            "init_val_loss_in_range": calibrated,
            "train_steps": args.train_steps,
            "tokens_seen": tokens_seen,
            "val_targets": val.data.total_tokens - 1,
            "bytes_per_token": bpt,
            "final_val_loss": final_loss,
            "final_val_bpb": compute_bpb(final_loss, bpt),
            "best_val_step": best_step,
            "best_val_loss": best_loss,
            "best_val_bpb": compute_bpb(best_loss, bpt),
            "elapsed_sec": elapsed,
            "swanlab_url": logger.swanlab_url,
        }
        report = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
        (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    finally:
        logger.close()
    print(report)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    main()
