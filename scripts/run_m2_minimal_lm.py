"""M2 真实语料基线。运行 python scripts/run_m2_minimal_lm.py [--swanlab]。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path

PROMPTS = (
    "人工智能是计算机科学的一个重要分支，",
    "地球是太阳系中",
    "def fibonacci(n):\n    ",
)
Curve = Sequence[tuple[int, float]] | Sequence[float]


def compute_bpb(loss: float, bytes_per_token: float) -> float:
    """将每个 Token 的平均交叉熵（nat）换算成每字节的比特数。"""
    if not math.isfinite(bytes_per_token) or bytes_per_token <= 0:
        raise ValueError("bytes_per_token 必须是有限正数")
    return loss / (math.log(2) * bytes_per_token)


def get_bytes_per_token(meta: Mapping) -> float:
    """兼容只保存了字节数和 Token 数的 M1 元数据。"""
    value = meta.get("bytes_per_token")
    if value is None:
        if meta["total_tokens"] <= 0:
            raise ValueError("total_tokens 必须为正")
        value = meta["utf8_bytes"] / meta["total_tokens"]
    if not math.isfinite(value) or value <= 0:
        raise ValueError("bytes_per_token 必须是有限正数")
    return value


def render_ascii_curve(
    points: Curve | Mapping[str, Curve],
    title: str,
    width: int = 60,
    height: int = 12,
    ref_line: float | None = None,
) -> str:
    """按真实步号缩放横轴，允许不同采样频率的训练、验证曲线共用坐标。"""
    if width < 2 or height < 2:
        raise ValueError("图的宽高至少为 2")
    curves = points if isinstance(points, Mapping) else {"loss": points}
    series = {
        name: [(i, p) if isinstance(p, (float, int)) else p for i, p in enumerate(curve)]
        for name, curve in curves.items()
    }
    data = [point for curve in series.values() for point in curve]
    if not data:
        return f"{title}\n(no data)"
    steps, values = zip(*data)
    if ref_line is not None:
        values += (ref_line,)
    left, right = min(steps), max(steps)
    low, high = min(values), max(values)
    if low == high:
        low, high = low - 0.5, high + 0.5

    def row(value):
        return round((high - value) / (high - low) * (height - 1))

    grid = [[" "] * width for _ in range(height)]
    legend = []
    if ref_line is not None:
        grid[row(ref_line)] = ["-"] * width
        legend.append(f"--- ln(V)={ref_line:.3f}")
    for i, (name, curve) in enumerate(series.items()):
        marker = "*o+x"[i % 4]
        legend.append(f"{marker} {name}")
        previous = None
        for step, loss in curve:
            x = round((step - left) / max(1, right - left) * (width - 1))
            y = row(loss)
            if previous is not None:
                x0, y0 = previous
                for col in range(x0 + 1, x):
                    grid[round(y0 + (y - y0) * (col - x0) / (x - x0))][col] = marker
            grid[y][x] = marker
            previous = x, y

    lines = [title, "  ".join(legend)]
    for i, cells in enumerate(grid):
        tick = high - (high - low) * i / (height - 1)
        lines.append(f"{tick:8.3f} |{''.join(cells)}")
    lines.append("         +" + "-" * width)
    labels = str(left) if left == right else str(left) + str(right).rjust(width - len(str(left)))
    lines.append(f"     step {labels}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default="configs/model/base_64m.yaml")
    parser.add_argument("--train-bin", default="data/tokens/train.bin")
    parser.add_argument("--val-bin", default="data/tokens/val.bin")
    parser.add_argument("--val-meta", default="data/tokens/val.meta.json")
    parser.add_argument("--tokenizer", default="outputs/tokenizer/tokenizer.json")
    parser.add_argument("--output-dir", default="outputs/m2_minimal_lm")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overfit-steps", type=int, default=50)
    parser.add_argument("--overfit-lr", type=float, default=1e-2)
    parser.add_argument("--train-steps", type=int, default=500)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=0,
        help="中途验证批数，0 表示全量（默认），正数表示均匀抽样。第 0 步和最终步始终全量。",
    )
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--swanlab-project", default="llm-lab")
    parser.add_argument("--swanlab-mode")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run-name", default="m2_minimal_lm_base64m")
    args = parser.parse_args(argv)
    for key in ("seq_len", "batch_size", "train_steps", "eval_interval"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} 必须是正整数")
    if args.eval_batches < 0:
        parser.error("--eval-batches 不能为负")
    if args.overfit_steps < 0:
        parser.error("--overfit-steps 不能为负")
    return args


def select_eval_indices(total_items: int, count: int) -> list[int]:
    """从完整窗口中等距取样，单点取中间，多点覆盖首尾。"""
    if total_items < 0 or count < 0:
        raise ValueError("total_items 和 count 不能为负")
    if count == 0:
        return []
    if count >= total_items:
        return list(range(total_items))
    if count == 1:
        return [total_items // 2]
    return [i * (total_items - 1) // (count - 1) for i in range(count)]


def _checked_loss(loss) -> float:
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f"Loss 非有限值：{value}")
    return value


def _validation_batches(loader, full):
    """完整评测还要补回 MemmapTokenDataset 跳过的末尾短窗口。"""
    import torch

    yield from loader
    if full:
        data = loader.dataset.data
        tail = data.tokens[len(data) * data.seq_len :]
        if len(tail) > 1:
            ids = torch.from_numpy(tail.astype("int64")).unsqueeze(0)
            yield ids[:, :-1], ids[:, 1:]


def _evaluate(model, runtime, loader, *, full=True) -> float:
    import torch

    model.eval()
    total_loss = 0.0
    targets = 0
    with torch.inference_mode():
        for x, y in _validation_batches(loader, full):
            with runtime.autocast():
                loss = model(x.to(runtime.device), y.to(runtime.device)).loss
            total_loss += _checked_loss(loss) * y.numel()
            targets += y.numel()
    if full and targets != loader.dataset.data.total_tokens - 1:
        raise RuntimeError(f"全量验证目标数量不符，实际为 {targets}")
    return total_loss / targets


def _load_codec(path: str | Path):
    from llm_lab.tokenizer import load_tokenizer

    tok = load_tokenizer(path)
    codec = tok.compile() if hasattr(tok, "compile") else tok
    return codec, len(codec.get_vocab())


def _sample(model, codec, runtime, seed):
    import torch

    from llm_lab.utils import seed_everything

    seed_everything(seed)
    model.eval()
    samples = {}
    for prompt in PROMPTS:
        ids = codec.encode(prompt, add_special_tokens=False).ids
        x = torch.tensor([ids], dtype=torch.long, device=runtime.device)
        for temperature, top_k in ((0.8, 50), (0.0, None)):
            output = model.generate(x, max_new_tokens=30, temperature=temperature, top_k=top_k)
            continuation = codec.decode(output[0, len(ids) :].tolist(), skip_special_tokens=False)
            samples[prompt, temperature] = prompt + continuation
    return samples


def _compare_samples(before, after) -> str:
    lines = []
    for (prompt, temperature), text in before.items():
        mode = "temperature=0.8, top_k=50" if temperature else "temperature=0.0, greedy"
        lines.append(f"前缀 {prompt!r}  ({mode})")
        lines.extend((f"训练前：{text}", f"训练后：{after[prompt, temperature]}", ""))
    return "\n".join(lines)


def _new_model(cfg, runtime):
    from llm_lab.model import MinimalLM

    model = MinimalLM(cfg).to(runtime.device)
    # 某些设备迁移会替换 Parameter。创建优化器前确保两层仍引用同一个对象。
    if cfg.tie_word_embeddings and model.lm_head.weight is not model.embed_tokens.weight:
        model.lm_head.weight = model.embed_tokens.weight
    return model


def _update(loss, optimizer, scaler):
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def _overfit(cfg, dataset, runtime, args):
    from torch.optim import AdamW
    from torch.utils.data import DataLoader

    probe = _new_model(cfg, runtime)
    optimizer = AdamW(probe.parameters(), lr=args.overfit_lr, weight_decay=args.weight_decay)
    scaler = runtime.create_grad_scaler()
    batch = next(iter(DataLoader(dataset, batch_size=min(8, args.batch_size))))
    x, y = (t.to(runtime.device) for t in batch)
    losses = []
    # 每次更新后的结果同时是下一次更新前的损失，只需做 steps + 1 次前向。
    for step in range(args.overfit_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with runtime.autocast():
            loss = probe(x, y).loss
        losses.append(_checked_loss(loss))
        if step < args.overfit_steps:
            _update(loss, optimizer, scaler)
    print(f"[B] 单 batch {args.overfit_steps} 步：{losses[0]:.4f} → {losses[-1]:.4f}")
    print(render_ascii_curve(losses, "Overfit loss"))
    return losses


def _train(model, runtime, train_loader, val_loader, logger, args, bpt, overfit, init_loss):
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, Subset

    intermediate_loader = val_loader
    count = args.eval_batches * args.batch_size
    if 0 < count < len(val_loader.dataset):
        indices = select_eval_indices(len(val_loader.dataset), count)
        intermediate_loader = DataLoader(
            Subset(val_loader.dataset, indices), batch_size=args.batch_size
        )
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with runtime.autocast():
            loss = model(x.to(runtime.device), y.to(runtime.device)).loss
        _update(loss, optimizer, scaler)
        value = _checked_loss(loss)
        speed = y.numel() / (time.perf_counter() - start)
        tokens_seen += y.numel()
        train_curve.append((step, value))
        metrics = {
            "train/loss": value,
            "train/tok_per_sec": speed,
            "train/tokens_seen": tokens_seen,
        }
        # 与主训练同步发送，避免 WandB 的全局步号从 overfit_steps 倒退到 1。
        if step < len(overfit):
            metrics["overfit/loss"] = overfit[step]
        final = step == args.train_steps
        if final or step % args.eval_interval == 0:
            loader = val_loader if final else intermediate_loader
            full = loader is val_loader
            val_loss = _evaluate(model, runtime, loader, full=full)
            val_curve.append((step, val_loss))
            metrics.update({"val/loss": val_loss, "val/bpb": compute_bpb(val_loss, bpt)})
            scope = "全量" if full else f"均匀 {args.eval_batches} 批"
            print(
                f"[C] {step}/{args.train_steps}  train={value:.4f}  {speed:,.0f} tok/s  "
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
    runtime = detect_runtime(args.device, args.dtype)
    seed_everything(args.seed)
    print(f"[A] {cfg.name}  {runtime.summary()}", flush=True)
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
        init_loss = _evaluate(model, runtime, val_loader)
        init_bpb = compute_bpb(init_loss, bpt)
        logger.log(0, {"val/loss": init_loss, "val/bpb": init_bpb})
        print(f"[A] ln(V)={theory:.4f}  全量 val={init_loss:.4f}  BPB={init_bpb:.4f}", flush=True)
        calibrated = 9.30 <= init_loss <= 9.55 if cfg.vocab_size == 12288 else None
        if calibrated is False:
            print("[A] 警告：初始 val_loss 超出 M2 验收区间 [9.30, 9.55]", flush=True)
        before = _sample(model, codec, runtime, args.seed)
        overfit = _overfit(cfg, train, runtime, args)
        train_curve, val_curve, tokens_seen = _train(
            model, runtime, train_loader, val_loader, logger, args, bpt, overfit, init_loss
        )
        after = _sample(model, codec, runtime, args.seed)
        samples = _compare_samples(before, after)
        print("[D] 续写对照（每条 30 个 Token）")
        print(samples)
        (output / "samples.txt").write_text(samples, encoding="utf-8")
        logger.log_text("samples", samples, step=args.train_steps)
        curves = {"train": train_curve, "val": val_curve}
        print(render_ascii_curve(curves, "Train / validation loss", ref_line=theory))
        final_loss = val_curve[-1][1]
        summary = {
            "run_name": args.run_name,
            "num_parameters": model.num_parameters(),
            "theoretical_loss": theory,
            "init_val_loss": init_loss,
            "init_val_bpb": init_bpb,
            "init_val_loss_in_range": calibrated,
            "overfit_losses": overfit,
            "overfit_loss_drop": overfit[0] - overfit[-1],
            "overfit_monotonic": all(a >= b for a, b in pairwise(overfit)),
            "train_steps": args.train_steps,
            "tokens_seen": tokens_seen,
            "val_targets": val.data.total_tokens - 1,
            "bytes_per_token": bpt,
            "final_val_loss": final_loss,
            "final_val_bpb": compute_bpb(final_loss, bpt),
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
