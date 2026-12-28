"""单卡 ModernLLM 预训练。全局步号同时决定学习率和数据位置。"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.utils.data import DataLoader

from llm_lab.data import MemmapTokenDataset, TokenMemmap
from llm_lab.model import ModelConfig, ModernLLM
from llm_lab.utils import (
    MetricLogger,
    RuntimeEnv,
    detect_runtime,
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
    save_config_snapshot,
    save_model_weights,
    seed_everything,
)

from .config import PretrainConfig
from .eval import (
    DEFAULT_PRETRAIN_PROMPTS,
    compute_bpb,
    evaluate_val_loss,
    generate_samples,
    get_bytes_per_token,
)
from .schedule import DeterministicWindowSampler, LossSpikeTracker, compute_cosine_lr


def build_adamw_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    device_type: str,
    use_fused: bool = True,
) -> torch.optim.AdamW:
    """parameters() 默认按对象去重，绑定的词表矩阵只参与一次更新。"""
    decay, no_decay = [], []
    for param in model.parameters():
        if param.requires_grad:
            (decay if param.ndim >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    options = {"lr": lr, "betas": tuple(betas), "eps": eps}
    if device_type == "cuda" and use_fused:
        try:
            return torch.optim.AdamW(groups, fused=True, **options)
        except (TypeError, RuntimeError, ValueError):
            # 某些版本在构造失败之前已经给参数组写入了 fused 默认值。
            for group in groups:
                group.pop("fused", None)
    return torch.optim.AdamW(groups, **options)


def _restore_optimizer_backend(optimizer: torch.optim.AdamW, state: dict) -> None:
    # fused 决定 step 张量所处设备与 GradScaler 协议，应沿用当前设备的构造结果。
    for group in state["param_groups"]:
        group["fused"] = optimizer.defaults.get("fused")


def resolve_resume_checkpoint(resume: str | None, checkpoint_dir: Path) -> Path | None:
    value = str(resume).strip() if resume is not None else ""
    if value.lower() in ("", "none"):
        return None
    if value.lower() == "auto":
        return find_latest_checkpoint(checkpoint_dir)
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"找不到续训断点：{path}")
    return path


def _load_validation(cfg: PretrainConfig, model_cfg: ModelConfig):
    from llm_lab.tokenizer import load_tokenizer

    path = Path(cfg.tokenizer)
    if path.is_dir():
        path /= "tokenizer.json"
    tokenizer = load_tokenizer(path)
    codec = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
    meta = json.loads(Path(cfg.val_meta).read_text(encoding="utf-8"))
    if not model_cfg.vocab_size == meta.get("vocab_size") == len(codec.get_vocab()):
        raise ValueError("模型、val.meta.json 和 tokenizer 的 vocab_size 必须一致")
    if (
        "tokenizer_sha256" in meta
        and hashlib.sha256(path.read_bytes()).hexdigest() != meta["tokenizer_sha256"]
    ):
        raise ValueError("tokenizer_sha256 与 val.meta.json 不一致")
    val = TokenMemmap(cfg.val_bin, max(cfg.seq_len, cfg.reference_eval_seq_len))
    if val.total_tokens != meta.get("total_tokens"):
        raise ValueError("val.bin 的 Token 数与 val.meta.json 不一致")
    return codec, path, get_bytes_per_token(meta)


def _init_model(cfg: PretrainConfig, model_cfg: ModelConfig) -> tuple[ModernLLM, RuntimeEnv]:
    runtime = detect_runtime(cfg.device, cfg.dtype)
    # 部分 PyTorch 版本把 BF16 软件模拟也算作支持。T4 等卡应使用 FP16 + GradScaler。
    if (
        cfg.dtype == "auto"
        and runtime.device_type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] < 8
    ):
        runtime = detect_runtime("cuda", "fp16")
    seed_everything(cfg.seed)
    model = ModernLLM(model_cfg).to(runtime.device, dtype=torch.float32)
    if model_cfg.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    return model, runtime


def _evaluate(
    model: ModernLLM,
    runtime: RuntimeEnv,
    cfg: PretrainConfig,
    bpt: float,
    length: int,
    batches: int = 0,
) -> dict[str, float | int]:
    result = evaluate_val_loss(model, runtime, cfg.val_bin, length, cfg.micro_batch_size, batches)
    result["val_bpb"] = compute_bpb(result["val_loss"], bpt)
    return result


def run_eval_only(
    cfg: PretrainConfig, model_cfg: ModelConfig, weights: Path, *, eval_samples: bool = False
) -> dict[str, Any]:
    """仅读取推理权重或完整断点中的模型，在两个窗口上全量评测。"""
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    if "model_config" in payload:
        # RoPE 基频等信息无法从张量形状推断，优先使用权重自带配置。
        model_cfg = replace(model_cfg, **payload["model_config"])
    cfg.validate(model_cfg.max_seq_len)
    codec, _, bpt = _load_validation(cfg, model_cfg)
    model, runtime = _init_model(cfg, model_cfg)
    step = payload.get("step", payload.get("extra", {}).get("step"))
    consume_prefix_in_state_dict_if_present(payload["model"], "_orig_mod.")
    # 默认按值复制到 FP32 参数，保留模型初始化时绑定的共享词表。
    model.load_state_dict(payload["model"])
    del payload
    model.eval()

    val = _evaluate(model, runtime, cfg, bpt, cfg.seq_len)
    reference = (
        val
        if cfg.reference_eval_seq_len == cfg.seq_len
        else _evaluate(model, runtime, cfg, bpt, cfg.reference_eval_seq_len)
    )
    report = {
        "weights": str(weights),
        "step": step,
        "runtime": runtime.summary(),
        "num_parameters": model.num_parameters(),
        "bytes_per_token": bpt,
        **val,
        "reference_eval_seq_len": cfg.reference_eval_seq_len,
        "reference_val_loss": reference["val_loss"],
        "reference_val_bpb": reference["val_bpb"],
        "reference_val_targets": reference["val_targets"],
    }
    if eval_samples:
        report["samples"] = generate_samples(
            model, codec, runtime, DEFAULT_PRETRAIN_PROMPTS, cfg.sample_tokens, cfg.seed
        )
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (output / "eval_report.json").write_text(text + "\n", encoding="utf-8")
    return report


def _rng_state(device_type: str) -> dict[str, Any]:
    # NumPy 数组转成内置类型，完整断点仍可用 weights_only=True 回读。
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
    }
    if device_type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    elif device_type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state: dict[str, Any], device_type: str) -> None:
    random.setstate(state["python"])
    algorithm, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    # 新设备没有对应的旧状态时，沿用初始化时设定的种子。
    if device_type == "cuda" and "cuda" in state:
        for i, rng in enumerate(state["cuda"][: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(rng.cpu(), i)
    elif device_type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"].cpu())


def _training_batches(
    dataset: MemmapTokenDataset,
    sampler: DeterministicWindowSampler,
    cfg: PretrainConfig,
    start_step: int,
    total_steps: int,
) -> Iterator:
    indices = (
        sampler.micro_batch_indices(step, micro)
        for step in range(start_step + 1, total_steps + 1)
        for micro in range(cfg.grad_accum_steps)
    )
    # DataLoader 在创建迭代器时会为 worker 抽种子，不能消费 dropout 的随机数流。
    return iter(
        DataLoader(
            dataset,
            batch_sampler=indices,
            num_workers=cfg.num_workers,
            generator=torch.Generator().manual_seed(cfg.seed),
        )
    )


def _train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    scaler: torch.amp.GradScaler,
    runtime: RuntimeEnv,
    batches: Iterator,
    cfg: PretrainConfig,
    lr: float,
) -> dict[str, float | int]:
    start = time.perf_counter()
    for group in optimizer.param_groups:
        group["lr"] = lr
    model.train()
    loss_sum = 0.0
    for _ in range(cfg.grad_accum_steps):
        x, y = next(batches)
        with runtime.autocast():
            loss = model(x.to(runtime.device), y.to(runtime.device)).loss
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"train_loss 非有限值：{value}")
        loss_sum += value
        scaler.scale(loss / cfg.grad_accum_steps).backward()

    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
    if not scaler.is_enabled() and not math.isfinite(norm):
        raise FloatingPointError(f"grad_norm 非有限值：{norm}")
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scale = scaler.get_scale()
    metrics = {
        "train/loss": loss_sum / cfg.grad_accum_steps,
        "train/lr": lr,
        "train/tok_per_sec": cfg.tokens_per_step / (time.perf_counter() - start),
        "train/scaler_scale": scale,
        "train/scaler_skipped": int(scaler.is_enabled() and scale < previous_scale),
    }
    # 溢出退避可能伴随无限范数，JSONL 只写有限数。
    if math.isfinite(norm):
        metrics["train/grad_norm"] = norm
    return metrics


def _export_hf(model: ModernLLM, tokenizer_path: Path, target: Path) -> None:
    from llm_lab.model import export_to_hf_qwen3

    export_to_hf_qwen3(model.eval()).save_pretrained(target)
    shutil.copyfile(tokenizer_path, target / "tokenizer.json")
    for name in ("tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        source = tokenizer_path.with_name(name)
        if source.is_file():
            shutil.copyfile(source, target / name)


def _last_logged_step(path: Path) -> int:
    """意外断线可能发生在两次保存之间。重算这些步，但不重复追加日志。"""
    if not path.is_file():
        return -1
    with path.open(encoding="utf-8") as stream:
        last = None
        for line in stream:
            if line.strip():
                last = line
    return json.loads(last)["step"] if last else -1


def _print_progress(
    step: int, total_steps: int, metrics: dict[str, float | int], eta_seconds: float
) -> None:
    line = f"step {step}/{total_steps}"
    if step:
        grad = metrics.get("train/grad_norm")
        norm = "n/a" if grad is None else f"{grad:.3f}"
        line += (
            f"  loss={metrics['train/loss']:.4f}  lr={metrics['train/lr']:.3g}"
            f"  grad_norm={norm}  tok/s={metrics['train/tok_per_sec']:,.0f}"
            f"  eta={timedelta(seconds=round(eta_seconds))}"
        )
        if metrics["train/scaler_skipped"]:
            line += "  GradScaler 跳过更新"
        if metrics["train/loss_spike"]:
            line += "  Loss Spike"
    if "val/loss" in metrics:
        scope = "全量" if metrics["val/full"] else "抽样"
        line += f"  {scope} val_loss={metrics['val/loss']:.4f}  val_bpb={metrics['val/bpb']:.4f}"
    print(line, flush=True)


def run_pretrain(train_cfg: PretrainConfig, model_cfg: ModelConfig) -> dict[str, Any]:
    """运行到 max_steps 或完整的 epochs，断点中的 step 是已消费的全局批次数。"""
    cfg = train_cfg
    cfg.validate(model_cfg.max_seq_len)
    codec, tokenizer_path, bpt = _load_validation(cfg, model_cfg)
    dataset = MemmapTokenDataset(cfg.train_bin, cfg.seq_len)
    sampler = DeterministicWindowSampler(
        len(dataset), cfg.global_batch_size, cfg.micro_batch_size, cfg.seed
    )
    total_steps = cfg.max_steps or sampler.total_steps_for_epochs(cfg.epochs)
    output = Path(cfg.output_dir)
    checkpoint_dir = output / "checkpoints"
    resume = resolve_resume_checkpoint(cfg.resume, checkpoint_dir)

    raw_model, runtime = _init_model(cfg, model_cfg)
    optimizer = build_adamw_optimizer(
        raw_model,
        cfg.lr,
        cfg.weight_decay,
        cfg.betas,
        cfg.eps,
        runtime.device_type,
        cfg.fused_adamw,
    )
    scaler = runtime.create_grad_scaler()
    tracker = LossSpikeTracker(
        window=cfg.spike_window,
        delta=cfg.spike_delta,
        std_mult=cfg.spike_std_mult,
        warmup_steps=cfg.warmup_steps,
    )
    start_step = tokens_seen = 0
    extra: dict[str, Any] = {}
    if resume is not None:
        # 先在 CPU 反序列化，优化器自动把动量迁至参数所在设备，CPU RNG 保持在 CPU。
        with optimizer.register_load_state_dict_pre_hook(_restore_optimizer_backend):
            restored = load_checkpoint(resume, raw_model, optimizer, scaler=scaler)
        start_step, tokens_seen, extra = (
            restored["step"],
            restored["tokens_seen"],
            restored["extra"],
        )
        if not 0 <= start_step <= total_steps:
            raise ValueError(f"断点 step={start_step} 不在 [0, {total_steps}] 内")
        if "spike_tracker" in extra:
            tracker.load_state_dict(extra["spike_tracker"])

    best_bpb = extra.get("best_val_bpb", math.inf)
    best_step = extra.get("best_val_step", 0)
    train_loss = extra.get("train_loss")
    consecutive_skips = extra.get("consecutive_scaler_skips", 0) if scaler.is_enabled() else 0
    scaler_skips = extra.get("scaler_skips", 0)
    model = torch.compile(raw_model) if cfg.compile else raw_model
    weights_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[cfg.save_weights_dtype]
    snapshot = {
        "train": cfg.to_dict(),
        "model": model_cfg.to_dict(),
        "runtime": runtime.summary(),
        "num_parameters": raw_model.num_parameters(),
        "bytes_per_token": bpt,
        "steps_per_epoch": sampler.steps_per_epoch,
        "total_steps": total_steps,
    }
    mode = f"从 step={start_step} 续训（{resume}）" if resume is not None else "从头训练"
    print(
        f"{model_cfg.name}  参数量={snapshot['num_parameters']:,}  {snapshot['runtime']}\n"
        f"{mode}  total_steps={total_steps}  global_batch_size × seq_len="
        f"{cfg.global_batch_size} × {cfg.seq_len} = {cfg.tokens_per_step:,} tok/step",
        flush=True,
    )
    metrics_path = output / "metrics.jsonl"
    if start_step == 0:
        save_config_snapshot(snapshot, output)
        metrics_path.write_text("", encoding="utf-8")
    last_logged = _last_logged_step(metrics_path)
    logger = MetricLogger(
        output,
        cfg.run_name,
        config=snapshot,
        use_swanlab=cfg.use_swanlab,
        swanlab_project=cfg.swanlab_project,
        swanlab_mode=cfg.swanlab_mode,
        swanlab_run_id=extra.get("swanlab_run_id"),
        use_wandb=cfg.use_wandb,
        wandb_project=cfg.wandb_project,
        wandb_run_id=extra.get("wandb_run_id"),
    )

    try:
        run_ids = {
            "swanlab_run_id": logger.swanlab_run_id or extra.get("swanlab_run_id"),
            "wandb_run_id": logger.wandb_run_id or extra.get("wandb_run_id"),
        }
        batches = _training_batches(dataset, sampler, cfg, start_step, total_steps)
        if "rng_state" in extra:
            _restore_rng(extra["rng_state"], runtime.device_type)
        optimizer.zero_grad(set_to_none=True)
        final_val = None
        train_seconds = 0.0
        for step in range(start_step + 1 if start_step else 0, total_steps + 1):
            final = step == total_steps
            metrics = {}
            if step:
                lr = compute_cosine_lr(step, total_steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
                metrics = _train_step(model, optimizer, scaler, runtime, batches, cfg, lr)
                train_seconds += cfg.tokens_per_step / metrics["train/tok_per_sec"]
                train_loss = metrics["train/loss"]
                tokens_seen += cfg.tokens_per_step
                skipped = metrics["train/scaler_skipped"]
                consecutive_skips = consecutive_skips + 1 if skipped else 0
                scaler_skips += skipped
                scale = metrics["train/scaler_scale"]
                if scaler.is_enabled() and (
                    consecutive_skips > cfg.max_consecutive_scaler_skips
                    or scale < cfg.min_scaler_scale
                ):
                    raise FloatingPointError(
                        f"GradScaler 退避超限，step={step}，连续跳过 {consecutive_skips} 步，scale={scale}"
                    )
                spike = tracker.update(step, train_loss)
                metrics.update(
                    {
                        "train/tokens_seen": tokens_seen,
                        "train/consecutive_scaler_skips": consecutive_skips,
                        "train/loss_spike": int(spike),
                        "train/spike_count": tracker.spike_count,
                    }
                )

            improved = False
            if step % cfg.eval_interval == 0 or final:
                eval_batches = 0 if step == 0 or final else cfg.eval_batches
                val = _evaluate(raw_model, runtime, cfg, bpt, cfg.seq_len, eval_batches)
                metrics.update(
                    {
                        "val/loss": val["val_loss"],
                        "val/bpb": val["val_bpb"],
                        "val/targets": val["val_targets"],
                        "val/full": int(val["full"]),
                    }
                )
                if val["val_bpb"] < best_bpb:
                    improved = True
                    best_bpb, best_step = val["val_bpb"], step
                    save_model_weights(
                        output / "best_model.pt",
                        raw_model,
                        model_cfg.to_dict(),
                        weights_dtype,
                        extra={"step": step, **val},
                    )
                if final:
                    final_val = val

            if (
                step % cfg.log_interval == 0
                or "val/loss" in metrics
                or metrics.get("train/loss_spike")
            ):
                # 只按本次启动后的平均训练步耗时估算，排除第 0 步全量验证和续写。
                eta = train_seconds / (step - start_step) * (total_steps - step) if step else 0
                _print_progress(step, total_steps, metrics, eta)
            if improved:
                print(f"已更新 best_model.pt（step={step}）", flush=True)
            if step > last_logged:
                logger.log(step, metrics)
            if step == 0:
                continue
            if step % cfg.sample_interval == 0 or final:
                text = generate_samples(
                    raw_model, codec, runtime, DEFAULT_PRETRAIN_PROMPTS, cfg.sample_tokens, cfg.seed
                )
                samples = output / "samples"
                samples.mkdir(exist_ok=True)
                (samples / f"step_{step}.txt").write_text(text, encoding="utf-8")
                if step > last_logged:
                    logger.log_text("samples", text, step=step)
            if step % cfg.save_interval == 0 or final:
                checkpoint = save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    model=raw_model,
                    optimizer=optimizer,
                    scaler=scaler,
                    tokens_seen=tokens_seen,
                    keep_last=cfg.keep_last_checkpoints,
                    extra={
                        "train_loss": train_loss,
                        "best_val_bpb": best_bpb,
                        "best_val_step": best_step,
                        "spike_tracker": tracker.state_dict(),
                        "rng_state": _rng_state(runtime.device_type),
                        "consecutive_scaler_skips": consecutive_skips,
                        "scaler_skips": scaler_skips,
                        **run_ids,
                    },
                )
                print(f"已保存断点 {checkpoint}", flush=True)

        # 从末步断点恢复时，允许重试导出，既不训练也不重复写指标。
        if final_val is None:
            final_val = _evaluate(raw_model, runtime, cfg, bpt, cfg.seq_len)
        save_model_weights(
            output / "final_model.pt",
            raw_model,
            model_cfg.to_dict(),
            weights_dtype,
            extra={"step": total_steps, **final_val},
        )
        reference = (
            final_val
            if cfg.reference_eval_seq_len == cfg.seq_len
            else _evaluate(raw_model, runtime, cfg, bpt, cfg.reference_eval_seq_len)
        )
        if cfg.export_hf:
            _export_hf(raw_model, tokenizer_path, output / "hf_export")
        summary = {
            "run_name": cfg.run_name,
            "num_parameters": raw_model.num_parameters(),
            "total_steps": total_steps,
            "tokens_seen": tokens_seen,
            "train_loss": train_loss,
            "best_val_bpb": best_bpb,
            "best_val_step": best_step,
            "bytes_per_token": bpt,
            "seq_len": cfg.seq_len,
            "val_targets": final_val["val_targets"],
            "final_val_loss": final_val["val_loss"],
            "final_val_bpb": final_val["val_bpb"],
            "reference_eval_seq_len": cfg.reference_eval_seq_len,
            "reference_val_loss": reference["val_loss"],
            "reference_val_bpb": reference["val_bpb"],
            "reference_val_targets": reference["val_targets"],
            "spike_count": tracker.spike_count,
            "spikes": tracker.spikes,
            "scaler_skips": scaler_skips,
            "swanlab_url": logger.swanlab_url,
            **run_ids,
        }
        report = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
        (output / "summary.json").write_text(report + "\n", encoding="utf-8")
        return summary
    finally:
        logger.close()
