"""M5 现代模型、四项单变量消融与 QK-Norm 压测。默认依次跑完七条实验。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from statistics import fmean

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_m2_minimal_lm import (
    _checked_loss,
    _compare_samples,
    _evaluate,
    _load_codec,
    compute_bpb,
    get_bytes_per_token,
    render_ascii_curve,
)
from scripts.run_m4_baseline import (
    _sample,
    _train,
    _update,
    build_param_groups,
    compute_lr,
)
from scripts.run_m4_baseline import parse_args as parse_m4_args

ARENA = {
    "m4_classic": "M4-classic",
    "modern": "M5-modern",
    "ablation_no_rope": "A -RoPE",
    "ablation_gelu": "B -SwiGLU (GELU)",
    "ablation_mha": "C -GQA (MHA)",
    "ablation_dropout": "D +Dropout 0.1",
}
STRESS = {"stress_qk_norm_on": "开 (on)", "stress_qk_norm_off": "关 (off)"}
RUNS = [run for run in ARENA if run != "m4_classic"] + list(STRESS)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog=(
            "共用选项沿用 M4 的默认值和校验：--train-bin --val-bin --val-meta --tokenizer "
            "--seq-len --batch-size --train-steps --eval-interval --eval-batches --lr --min-lr "
            "--warmup-steps --weight-decay --grad-clip --sample-tokens --seed --device --dtype "
            "--swanlab --swanlab-project --swanlab-mode --wandb。"
        ),
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        choices=["all", "stress_qk_norm", *RUNS],
        default=["all"],
        help="可组合多条，stress_qk_norm 同时跑开、关两组",
    )
    parser.add_argument("--model-config", default="configs/model/tiny_15m.yaml")
    parser.add_argument("--output-dir", default="outputs/m5_arena")
    parser.add_argument("--m4-summary", default="outputs/m4_baseline/summary.json")
    parser.add_argument("--run-name", default="m5_modern_tiny15m", help="主擂台实验名")
    parser.add_argument("--swanlab-scope", choices=("modern", "all"), default="modern")
    parser.add_argument("--stress-steps", type=int, default=200)
    parser.add_argument("--stress-warmup-steps", type=int, default=20)
    parser.add_argument("--stress-lr", type=float, default=8e-3)
    parser.add_argument("--stress-probe-interval", type=int, default=10)
    arena, common = parser.parse_known_args(argv)
    args = parse_m4_args(common)
    vars(args).update(vars(arena))
    if "all" in args.runs and len(args.runs) > 1:
        parser.error("all 必须单独使用")
    aliases = {"all": RUNS, "stress_qk_norm": list(STRESS)}
    args.runs = list(dict.fromkeys(run for key in args.runs for run in aliases.get(key, [key])))
    if args.stress_steps < 1 or args.stress_probe_interval < 1:
        parser.error("--stress-steps 和 --stress-probe-interval 必须是正整数")
    if args.stress_warmup_steps < 0:
        parser.error("--stress-warmup-steps 不能为负")
    if not math.isfinite(args.stress_lr) or args.stress_lr <= 0:
        parser.error("--stress-lr 必须是有限正数")
    return args


def build_arena_report(m4_summary: dict | None, run_summaries: dict) -> dict:
    """仅比较已完成实验，缺少主擂台时不计算差值。"""
    summaries = dict(run_summaries)
    if m4_summary:
        summaries["m4_classic"] = m4_summary
    baseline = summaries.get("modern", {}).get("final_val_bpb")
    arena, stress = [], []
    for run in ARENA:
        if run in summaries:
            bpb = summaries[run].get("final_val_bpb")
            delta = None if baseline is None or bpb is None else bpb - baseline
            arena.append({**summaries[run], "run_id": run, "delta_val_bpb": delta})
    for run in STRESS:
        if run in summaries:
            stress.append({**summaries[run], "run_id": run})
    return {"arena": arena, "stress": stress}


def format_arena_markdown(report: dict) -> str:
    def fmt(value, spec=".4f"):
        return "—" if value is None else format(value, spec)

    lines = [
        "# M5 擂台与消融",
        "",
        "Δ Val BPB = 本行 Val BPB − M5-modern Val BPB。吞吐量取每步 tok/s 的算术平均。",
        "",
        "| 实验 | 参数量 | Train Loss | Val Loss | Val BPB | Δ Val BPB | tok/s | 耗时 (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["arena"]:
        lines.append(
            f"| {ARENA[row['run_id']]} | {fmt(row.get('num_parameters'), ',d')} "
            f"| {fmt(row.get('final_train_loss'))} | {fmt(row.get('final_val_loss'))} "
            f"| {fmt(row.get('final_val_bpb'))} | {fmt(row['delta_val_bpb'], '+.4f')} "
            f"| {fmt(row.get('avg_tok_per_sec'), ',.0f')} | {fmt(row.get('elapsed_sec'), '.1f')} |"
        )
    lines.extend(
        [
            "",
            "## 压测 E · QK-Norm 稳定性",
            "",
            (
                "| QK-Norm | 发散 | 发散步 | Max Train Loss | Max Grad Norm | Max Attn Logit "
                "| Final Train Loss | Val Loss | Val BPB | 耗时 (s) |"
            ),
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["stress"]:
        lines.append(
            f"| {STRESS[row['run_id']]} | {'是' if row.get('diverged') else '否'} "
            f"| {fmt(row.get('diverged_step'), 'd')} | {fmt(row.get('max_train_loss'))} "
            f"| {fmt(row.get('max_grad_norm'))} | {fmt(row.get('max_attn_logit'))} "
            f"| {fmt(row.get('final_train_loss'))} | {fmt(row.get('final_val_loss'))} "
            f"| {fmt(row.get('final_val_bpb'))} | {fmt(row.get('elapsed_sec'), '.1f')} |"
        )
    return "\n".join(lines) + "\n"


def _training_stats(path: Path, train_steps: int | None) -> dict:
    """M4 的 JSONL 可能包含多次追加的训练，末轮未跑完时不并入旧摘要。"""
    speeds, last_loss, last_step = [], None, None
    with path.open(encoding="utf-8") as records:
        for line in records:
            record = json.loads(line)
            if record.get("step") == 0:
                speeds, last_loss, last_step = [], None, None
            if "train/loss" in record:
                last_loss = record["train/loss"]
                last_step = record["step"]
            if "train/tok_per_sec" in record:
                speeds.append(record["train/tok_per_sec"])
    if train_steps is not None and last_step != train_steps:
        return {}
    return {"final_train_loss": last_loss, "avg_tok_per_sec": fmean(speeds) if speeds else None}


def _write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _refresh_report(args) -> str:
    root, m4_path = Path(args.output_dir), Path(args.m4_summary)
    m4 = None
    if m4_path.is_file():
        m4 = json.loads(m4_path.read_text(encoding="utf-8"))
        metrics = m4_path.with_name("metrics.jsonl")
        if metrics.is_file():
            for key, value in _training_stats(metrics, m4.get("train_steps")).items():
                m4.setdefault(key, value)
    completed = {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in root.glob("*/summary.json")
        if path.parent.name in RUNS
    }
    report = build_arena_report(m4, completed)
    _write_json(root / "arena_summary.json", report)
    markdown = format_arena_markdown(report)
    (root / "arena_summary.md").write_text(markdown, encoding="utf-8")
    return markdown


def _new_model(run, cfg, runtime):
    import torch
    from torch import nn

    from llm_lab.model.gpt_classic import ClassicFFN
    from llm_lab.model.llm_modern import ModernLLM

    class ModernLLMNoRoPE(ModernLLM):
        def __init__(self, config):
            super().__init__(config)
            self.freqs_cos.fill_(1)
            self.freqs_sin.zero_()
            self.embed_positions = nn.Embedding(config.max_seq_len, config.hidden_size)
            nn.init.normal_(self.embed_positions.weight, std=config.initializer_range)
            self.embed_tokens.register_forward_hook(self._add_positions)

        def _add_positions(self, module, inputs, embeddings):
            positions = torch.arange(embeddings.size(1), device=embeddings.device)
            return embeddings + self.embed_positions(positions)

    if run == "ablation_mha":
        cfg = replace(cfg, num_key_value_heads=cfg.num_attention_heads)
    elif run == "ablation_dropout":
        cfg = replace(cfg, dropout=0.1)
    elif run in STRESS:
        cfg = replace(cfg, use_qk_norm=run == "stress_qk_norm_on")
    model = ModernLLMNoRoPE(cfg) if run == "ablation_no_rope" else ModernLLM(cfg)
    if run == "ablation_gelu":
        # 两矩阵替换三矩阵，tiny_15m 的中间维度从 1024 变为 1536。
        model.config = replace(cfg, intermediate_size=1536, mlp_bias=False)
        resid_std = cfg.initializer_range / math.sqrt(2 * cfg.num_hidden_layers)
        for layer in model.layers:
            layer.mlp = ClassicFFN(model.config)
            nn.init.normal_(layer.mlp.up_proj.weight, std=cfg.initializer_range)
            nn.init.normal_(layer.mlp.down_proj.weight, std=resid_std)
    model.to(runtime.device)
    if cfg.tie_word_embeddings and model.lm_head.weight is not model.embed_tokens.weight:
        model.lm_head.weight = model.embed_tokens.weight
    return model


def _stress_forward(model, runtime, x, y, probe):
    """只在采样步挂钩，取本次前向的真实 Q/K，避免无梯度重算投影影响 AMP 缓存。"""
    import torch

    from llm_lab.model.llm_modern import apply_rotary_pos_emb, repeat_kv

    captured, peaks = {}, []

    def capture(module, inputs, output):
        captured[module] = output.detach()

    @torch.no_grad()
    def measure(attn, inputs, output):
        hidden, (cos, sin) = inputs
        batch, length, _ = hidden.shape
        shape = (batch, length, -1, attn.head_dim)
        q = captured.pop(attn.q_norm or attn.q_proj).reshape(shape).transpose(1, 2)
        k = captured.pop(attn.k_norm or attn.k_proj).reshape(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, attn.num_key_value_groups)
        with torch.amp.autocast(device_type=runtime.device_type, enabled=False):
            scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(attn.head_dim)
            scores.masked_fill_(~attn.causal_mask[:length, :length], -math.inf)
            peaks.append(scores.amax())

    with ExitStack() as hooks:
        if probe:
            for layer in model.layers:
                attn = layer.self_attn
                for module in (attn.q_norm or attn.q_proj, attn.k_norm or attn.k_proj):
                    hooks.enter_context(module.register_forward_hook(capture))
                hooks.enter_context(attn.register_forward_hook(measure))
        with runtime.autocast():
            loss = model(x.to(runtime.device), y.to(runtime.device)).loss
    return loss, torch.stack(peaks).amax().item() if probe else None


def _stress(model, runtime, train_loader, val_loader, logger, args, bpt):
    from torch.optim import AdamW

    groups = build_param_groups(model, args.weight_decay)
    optimizer = AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    scaler = runtime.create_grad_scaler()
    batches = iter(train_loader)
    losses, norms, peaks = [], [], []
    diverged_step = val_loss = val_bpb = None
    model.train()
    for step in range(1, args.train_steps + 1):
        try:
            x, y = next(batches)
        except StopIteration:
            batches = iter(train_loader)
            x, y = next(batches)
        lr = compute_lr(step, args.train_steps, args.lr, args.min_lr, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        final = step == args.train_steps
        probe = step == 1 or final or step % args.stress_probe_interval == 0
        loss, peak = _stress_forward(model, runtime, x, y, probe)
        metrics = {"train/lr": lr}
        if peak is not None and math.isfinite(peak):
            metrics["train/max_attn_logit"] = peak
            peaks.append(peak)
        try:
            metrics["train/loss"] = _checked_loss(loss)
            losses.append(metrics["train/loss"])
            metrics["train/grad_norm"] = _update(model, loss, optimizer, scaler, args.grad_clip)
            norms.append(metrics["train/grad_norm"])
            if final:
                value = _evaluate(model, runtime, val_loader)
                bpb = compute_bpb(value, bpt)
                if not math.isfinite(value) or not math.isfinite(bpb):
                    raise FloatingPointError("最终验证指标非有限值")
                val_loss, val_bpb = value, bpb
                metrics.update({"val/loss": val_loss, "val/bpb": val_bpb})
        except FloatingPointError as exc:
            # 无效标量不送入 JSONL 或在线日志；只结束本条实验。
            diverged_step = step
            metrics["train/diverged"] = 1
            print(f"压测第 {step} 步发散，{exc}", flush=True)
        logger.log(step, metrics)
        if diverged_step is not None:
            break
        if probe:
            print(
                f"{step}/{args.train_steps}  loss={losses[-1]:.4f}  "
                f"grad_norm={norms[-1]:.3f}  max_attn_logit={peak:.4f}",
                flush=True,
            )
    return {
        "diverged": diverged_step is not None,
        "diverged_step": diverged_step,
        "max_train_loss": max(losses, default=None),
        "final_train_loss": losses[-1] if losses else None,
        "max_grad_norm": max(norms, default=None),
        "max_attn_logit": max(peaks, default=None),
        "final_val_loss": val_loss,
        "final_val_bpb": val_bpb,
    }


def _regular(model, runtime, train_loader, val_loader, logger, args, bpt, codec):
    from llm_lab.utils import seed_everything

    theory = math.log(model.config.vocab_size)
    init_loss = _evaluate(model, runtime, val_loader)
    init_bpb = compute_bpb(init_loss, bpt)
    logger.log(0, {"val/loss": init_loss, "val/bpb": init_bpb})
    print(f"ln(V)={theory:.4f}  全量 val={init_loss:.4f}  BPB={init_bpb:.4f}", flush=True)
    before = _sample(model, codec, runtime, args) if args.run_id == "modern" else None
    seed_everything(args.seed)
    train, val, tokens_seen = _train(
        model, runtime, train_loader, val_loader, logger, args, bpt, init_loss
    )
    if before is not None:
        samples = _compare_samples(before, _sample(model, codec, runtime, args))
        (logger.output_dir / "samples.txt").write_text(samples, encoding="utf-8")
        logger.log_text("samples", samples, step=args.train_steps)
        print(samples)
        print(
            render_ascii_curve(
                {"train": train, "val": val}, "Train / validation loss", ref_line=theory
            )
        )
    best_step, best_loss = min(val, key=lambda point: point[1])
    return {
        "theoretical_loss": theory,
        "init_val_loss": init_loss,
        "init_val_bpb": init_bpb,
        "init_val_loss_in_range": 9.30 <= init_loss <= 9.55
        if model.config.vocab_size == 12288
        else None,
        "tokens_seen": tokens_seen,
        **_training_stats(logger.metrics_path, args.train_steps),
        "final_val_loss": val[-1][1],
        "final_val_bpb": compute_bpb(val[-1][1], bpt),
        "best_val_step": best_step,
        "best_val_loss": best_loss,
        "best_val_bpb": compute_bpb(best_loss, bpt),
    }


def _run_one(run, options, cfg, runtime, train, val_loader, bpt, codec):
    import torch
    from torch.utils.data import DataLoader

    from llm_lab.utils import MetricLogger, save_config_snapshot, seed_everything

    args = argparse.Namespace(**vars(options), run_id=run)
    output = Path(options.output_dir) / run
    args.output_dir = str(output)
    if run != "modern":
        args.run_name = f"m5_{run}_{cfg.name}"
        args.swanlab = args.swanlab and args.swanlab_scope == "all"
    if run in STRESS:
        args.train_steps, args.warmup_steps = args.stress_steps, args.stress_warmup_steps
        args.lr, args.min_lr = args.stress_lr, args.stress_lr * 0.1

    seed_everything(args.seed)
    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    if not len(train_loader):
        raise ValueError("训练集不足一个完整 batch，请减小 --batch-size 或 --seq-len")
    model = _new_model(run, cfg, runtime)
    common = {
        "run_id": run,
        "run_name": args.run_name,
        "num_parameters": model.num_parameters(),
        "train_steps": args.train_steps,
        "bytes_per_token": bpt,
        "val_targets": val_loader.dataset.data.total_tokens - 1,
    }
    print(f"\n[{run}] {common['num_parameters']:,} 参数  {runtime.summary()}", flush=True)
    config = {
        **common,
        "args": vars(args),
        "model": model.config.to_dict(),
        "runtime": runtime.summary(),
    }
    save_config_snapshot(config, output)
    # MetricLogger 总是追加。重跑时仅重置本条的日志和完成标记。
    (output / "summary.json").unlink(missing_ok=True)
    (output / "metrics.jsonl").write_text("", encoding="utf-8")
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
        if run in STRESS:
            result = _stress(model, runtime, train_loader, val_loader, logger, args, bpt)
        else:
            result = _regular(model, runtime, train_loader, val_loader, logger, args, bpt, codec)
        summary = {
            **common,
            **result,
            "elapsed_sec": time.perf_counter() - start,
            "swanlab_url": logger.swanlab_url,
        }
        _write_json(output / "summary.json", summary)
    finally:
        logger.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main() -> None:
    args = parse_args()
    from torch.utils.data import DataLoader

    from llm_lab.data.memmap import MemmapTokenDataset
    from llm_lab.model import ModelConfig
    from llm_lab.utils import detect_runtime

    cfg = ModelConfig.from_yaml(args.model_config)
    if args.seq_len > cfg.max_seq_len:
        raise ValueError(f"--seq-len 不能超过模型的 max_seq_len={cfg.max_seq_len}")
    runtime = detect_runtime(args.device, args.dtype)
    codec, vocab_size = _load_codec(args.tokenizer)
    meta = json.loads(Path(args.val_meta).read_text(encoding="utf-8"))
    if not cfg.vocab_size == meta["vocab_size"] == vocab_size:
        raise ValueError("模型、val.meta.json 和 tokenizer 的 vocab_size 必须一致")
    train = MemmapTokenDataset(args.train_bin, args.seq_len)
    val = MemmapTokenDataset(args.val_bin, args.seq_len)
    if val.data.total_tokens != meta["total_tokens"]:
        raise ValueError("val.bin 的 Token 数与 val.meta.json 不一致")
    val_loader = DataLoader(val, batch_size=args.batch_size)
    bpt = get_bytes_per_token(meta)
    for run in args.runs:
        _run_one(run, args, cfg, runtime, train, val_loader, bpt, codec)
        markdown = _refresh_report(args)
    print(markdown)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    main()
