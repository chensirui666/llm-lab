"""单卡 ChatML 微调。按优化步内的有效助手目标总数归一化。"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from llm_lab.chat.generate import GenerationConfig, stream_generate
from llm_lab.chat.template import IM_END_TOKEN_ID, ChatFormatter, write_hf_chat_files
from llm_lab.eval.manifest import atomic_writer, sha256_file
from llm_lab.model import ModelConfig, ModernLLM
from llm_lab.tokenizer import load_tokenizer
from llm_lab.utils import (
    MetricLogger,
    RuntimeEnv,
    detect_runtime,
    load_checkpoint,
    save_checkpoint,
    save_config_snapshot,
    save_model_weights,
    seed_everything,
    unwrap_model,
)

from .eval import compute_bpb, evaluate_val_loss, get_bytes_per_token
from .pretrain import (
    _last_logged_step,
    _restore_optimizer_backend,
    _restore_rng,
    _rng_state,
    build_adamw_optimizer,
    resolve_resume_checkpoint,
)
from .schedule import LossSpikeTracker, compute_cosine_lr
from .sft_config import SFTConfig
from .sft_data import DeterministicSFTSampler, SFTDatasetCache, collate_dynamic_pad

DEFAULT_SFT_PROBES = (
    "你是谁？",
    "Who are you?",
    "你好，请用一句话介绍你的能力。",
    "天空为什么是蓝色的？",
    "把“今天天气很好”翻译成英文。",
    "小明有 12 个苹果，平均分给 3 个朋友，每人几个？",
    "写一个 Python 函数，判断整数是否为偶数。",
    "Explain gravity in one sentence.",
    (
        {"role": "user", "content": "帮我写一句话约朋友周六去看电影。"},
        {"role": "assistant", "content": "周六一起去看电影，好吗？"},
        {"role": "user", "content": "改成周日。"},
    ),
    (
        {"role": "user", "content": "请记住我叫小雨。"},
        {"role": "assistant", "content": "好的，小雨。"},
        {"role": "user", "content": "我叫什么名字？"},
    ),
)


def _apply_weights(model: ModernLLM, payload: dict[str, Any]) -> dict[str, Any]:
    model = unwrap_model(model)
    state = payload["model"]
    while state:
        prefix = next(iter(state)).partition(".")[0] + "."
        if prefix not in ("module.", "_orig_mod.") or not all(k.startswith(prefix) for k in state):
            break
        consume_prefix_in_state_dict_if_present(state, prefix)
    # 先转换目标参数，防止向低精度模型复制 FP32 断点时丢失精度。
    model.float()
    model.load_state_dict(state, strict=True)
    if any(p.dtype != torch.float32 for p in model.parameters() if p.is_floating_point()):
        raise RuntimeError("加载后主权重必须为 FP32")
    if model.config.tie_word_embeddings and model.lm_head.weight is not model.embed_tokens.weight:
        raise RuntimeError("lm_head 与 embed_tokens 未共享权重")
    extra = payload.get("extra", {})
    return {
        "step": payload.get("step", extra.get("step", 0)),
        "model_config": payload.get("model_config", extra.get("model_config")),
        "extra": extra,
    }


def load_init_weights(
    model: ModernLLM, init_from: str | Path, device: torch.device | str = "cpu"
) -> dict[str, Any]:
    """仅按值复制底座参数，忽略完整断点内的优化器、采样位置和随机状态。"""
    return _apply_weights(model, torch.load(init_from, map_location=device, weights_only=True))


def load_model_for_inference(
    weights_path: str | Path, model_cfg: ModelConfig | str | Path | None, device: torch.device | str
) -> tuple[ModernLLM, dict[str, Any]]:
    """聊天与独立评测共用一次磁盘读取，优先采用权重自身的 RoPE 等配置。"""
    payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    saved_cfg = payload.get("model_config") or payload.get("extra", {}).get("model_config")
    if saved_cfg:
        model_cfg = ModelConfig(**saved_cfg)
    elif not isinstance(model_cfg, ModelConfig):
        model_cfg = ModelConfig.from_yaml(model_cfg or "configs/model/base_64m.yaml")
    model = ModernLLM(model_cfg).to(device)
    if model_cfg.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    return model.eval(), _apply_weights(model, payload)


def _loss_sum(model, runtime: RuntimeEnv, x: np.ndarray, y: np.ndarray) -> torch.Tensor:
    inputs = torch.from_numpy(x).to(runtime.device)
    targets = torch.from_numpy(y).to(runtime.device)
    with runtime.autocast():
        logits = model(inputs).logits
        return F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )


@torch.inference_mode()
def evaluate_sft_loss(
    model: torch.nn.Module,
    runtime: RuntimeEnv,
    dataset: SFTDatasetCache,
    *,
    batch_size: int,
    pad_multiple: int,
    seq_len: int,
) -> dict[str, float | int]:
    """全量验证，末尾不满一批的样本同样逐目标计分。"""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size 必须是正整数")
    training = model.training
    total_loss, valid = 0.0, 0
    model.eval()
    try:
        for start in range(0, len(dataset), batch_size):
            samples = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            x, y = collate_dynamic_pad(samples, pad_multiple=pad_multiple, max_seq_len=seq_len)
            total_loss += _loss_sum(model, runtime, x, y).item()
            valid += int((y != -100).sum())
    finally:
        model.train(training)
    if not valid:
        raise ValueError("验证集没有有效 assistant 目标")
    if not math.isfinite(total_loss):
        raise FloatingPointError("SFT val_loss 非有限值")
    return {"val_loss": total_loss / valid, "val_assistant_tokens": valid}


def run_sft_probes(
    model: ModernLLM,
    runtime: RuntimeEnv,
    formatter: ChatFormatter,
    probes: Sequence[str | Sequence[dict[str, str]]],
    *,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        repetition_penalty=1.1,
        seed=seed,
    )
    results = []
    for probe in probes:
        messages = [{"role": "user", "content": probe}] if isinstance(probe, str) else list(probe)
        with runtime.autocast():
            chunks = list(
                stream_generate(
                    model,
                    formatter.tokenizer,
                    formatter.format_prompt(messages),
                    config=config,
                    device=runtime.device,
                )
            )
        last = chunks[-1]
        results.append(
            {
                "messages": messages,
                "answer": "".join(chunk.text for chunk in chunks),
                "generated_tokens": last.step,
                "stop_token_id": last.token_id if last.is_stop else None,
                "natural_stop": last.is_stop and last.token_id == IM_END_TOKEN_ID,
            }
        )
    if not results:
        raise ValueError("探针集不能为空")
    return {
        "results": results,
        "natural_stop_rate": sum(r["natural_stop"] for r in results) / len(results),
    }


def _formatter(cfg: SFTConfig, model_cfg: ModelConfig) -> tuple[ChatFormatter, Path]:
    path = Path(cfg.tokenizer)
    if path.is_dir():
        path /= "tokenizer.json"
    formatter = ChatFormatter(load_tokenizer(path))
    if len(formatter.tokenizer.get_vocab()) != model_cfg.vocab_size:
        raise ValueError("模型与 tokenizer 的 vocab_size 不一致")
    return formatter, path


def _frozen_bpb(
    model: ModernLLM,
    runtime: RuntimeEnv,
    cfg: SFTConfig,
    tokenizer_path: Path,
) -> dict[str, float]:
    """两个窗口均使用 M6 的全量验证口径。若窗口相同则只跑一次。"""
    if cfg.pretrain_val_bin is None or not Path(cfg.pretrain_val_bin).is_file():
        return {}
    path = Path(cfg.pretrain_val_bin)
    meta_path = (
        Path(cfg.pretrain_val_meta) if cfg.pretrain_val_meta else path.with_suffix(".meta.json")
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "vocab_size" in meta and meta["vocab_size"] != model.config.vocab_size:
        raise ValueError("val.meta.json 的 vocab_size 与模型不一致")
    if "total_tokens" in meta and meta["total_tokens"] * 2 != path.stat().st_size:
        raise ValueError("val.bin 的 Token 数与 val.meta.json 不一致")
    if "tokenizer_sha256" in meta and meta["tokenizer_sha256"] != sha256_file(tokenizer_path):
        raise ValueError("tokenizer_sha256 与 val.meta.json 不一致")
    bpt = get_bytes_per_token(meta)
    values = {}
    for length in dict.fromkeys((cfg.seq_len, cfg.reference_eval_seq_len)):
        val = evaluate_val_loss(model, runtime, path, length, cfg.eval_batch_size)
        values[length] = compute_bpb(val["val_loss"], bpt)
    return {"bpb": values[cfg.seq_len], "reference_bpb": values[cfg.reference_eval_seq_len]}


def _validate(model, runtime, dataset, cfg: SFTConfig) -> dict[str, float | int]:
    return evaluate_sft_loss(
        model,
        runtime,
        dataset,
        batch_size=cfg.eval_batch_size,
        pad_multiple=cfg.pad_multiple,
        seq_len=cfg.seq_len,
    )


def _write_report(path: Path, report: dict[str, Any]) -> None:
    with atomic_writer(path) as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def run_sft_eval_only(
    cfg: SFTConfig,
    model_cfg: ModelConfig,
    weights_path: str | Path,
    *,
    eval_samples: bool = False,
) -> dict[str, Any]:
    """独立评测无需训练集或优化器，也不改写训练摘要。"""
    runtime = _runtime(cfg)
    model, info = load_model_for_inference(weights_path, model_cfg, runtime.device)
    cfg.validate(model.config.max_seq_len)
    formatter, path = _formatter(cfg, model.config)
    val = SFTDatasetCache(cfg.val_jsonl, formatter, cfg.seq_len, cfg.cache_dir, tokenizer_path=path)
    report = {
        "weights": str(weights_path),
        "step": info["step"],
        "runtime": runtime.summary(),
        "seq_len": cfg.seq_len,
        "reference_eval_seq_len": cfg.reference_eval_seq_len,
        **_validate(model, runtime, val, cfg),
        **_frozen_bpb(model, runtime, cfg, path),
    }
    if eval_samples:
        report.update(
            run_sft_probes(
                model,
                runtime,
                formatter,
                DEFAULT_SFT_PROBES,
                max_new_tokens=cfg.sample_tokens,
                seed=cfg.seed,
            )
        )
    _write_report(Path(cfg.output_dir) / "eval_report.json", report)
    return report


def _train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    scaler: torch.amp.GradScaler,
    runtime: RuntimeEnv,
    dataset: SFTDatasetCache,
    sampler: DeterministicSFTSampler,
    cfg: SFTConfig,
    step: int,
    lr: float,
) -> dict[str, float | int]:
    start = time.perf_counter()
    for group in optimizer.param_groups:
        group["lr"] = lr
    model.train()
    # 先在 CPU 取齐整步。输入计数排除 padding，监督计数还要排除角色头等上下文。
    micro_batches = []
    tokens = 0
    for micro in range(cfg.grad_accum_steps):
        samples = [dataset[i] for i in sampler.micro_batch_indices(step, micro)]
        tokens += sum(len(x) for x, _ in samples)
        micro_batches.append(
            collate_dynamic_pad(samples, pad_multiple=cfg.pad_multiple, max_seq_len=cfg.seq_len)
        )
    step_valid_tokens = sum(int((y != -100).sum()) for _, y in micro_batches)
    if not step_valid_tokens:
        raise ValueError(f"step={step} 没有有效 assistant 目标")

    total_loss_sum = 0.0
    for x, y in micro_batches:
        mb_loss_sum = _loss_sum(model, runtime, x, y)
        value = mb_loss_sum.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"step={step} train_loss 非有限值：{value}")
        total_loss_sum += value
        scaler.scale(mb_loss_sum / step_valid_tokens).backward()

    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
    if not math.isfinite(norm) and not scaler.is_enabled():
        raise FloatingPointError(f"step={step} grad_norm 非有限值：{norm}")
    previous = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scale = scaler.get_scale()
    skipped = scaler.is_enabled() and scale < previous
    if not math.isfinite(norm) and not skipped:
        raise FloatingPointError(f"step={step} grad_norm 非有限且更新未跳过")
    metrics = {
        "train/loss": total_loss_sum / step_valid_tokens,
        "train/lr": lr,
        "train/tokens": tokens,
        "train/assistant_tokens": step_valid_tokens,
        "train/tok_per_sec": tokens / (time.perf_counter() - start),
        "train/scaler_scale": scale,
        "train/scaler_skipped": int(skipped),
    }
    if math.isfinite(norm):
        metrics["train/grad_norm"] = norm
    return metrics


def _runtime(cfg: SFTConfig) -> RuntimeEnv:
    runtime = detect_runtime(cfg.device, cfg.dtype)
    # 与 M6 相同，旧 CUDA 卡不使用模拟 BF16。
    if (
        cfg.dtype == "auto"
        and runtime.device_type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] < 8
    ):
        return detect_runtime("cuda", "fp16")
    return runtime


def _print_progress(step: int, total_steps: int, metrics: dict[str, float | int]) -> None:
    keys = (
        "train/loss",
        "train/lr",
        "train/tok_per_sec",
        "eval/sft_val_loss",
        "eval/bpb",
        "eval/natural_stop_rate",
    )
    line = "  ".join(f"{k}={metrics[k]:.5g}" for k in keys if k in metrics)
    if metrics.get("train/scaler_skipped"):
        line += "  GradScaler 跳过更新"
    if metrics.get("train/loss_spike"):
        line += "  Loss Spike"
    print(f"step {step}/{total_steps}  {line}", flush=True)


def run_sft(cfg: SFTConfig, model_cfg: ModelConfig) -> dict[str, Any]:
    """完整断点从下一步取样。只有新实验才读取 init_from 和计算第 0 步基线。"""
    cfg.validate(model_cfg.max_seq_len)
    formatter, tokenizer_path = _formatter(cfg, model_cfg)
    train, val = (
        SFTDatasetCache(path, formatter, cfg.seq_len, cfg.cache_dir, tokenizer_path=tokenizer_path)
        for path in (cfg.train_jsonl, cfg.val_jsonl)
    )
    sampler = DeterministicSFTSampler(
        len(train), cfg.global_batch_size, cfg.micro_batch_size, cfg.seed
    )
    total_steps = cfg.max_steps or sampler.total_steps_for_epochs(cfg.epochs)
    warmup = cfg.resolve_warmup_steps(total_steps)
    output = Path(cfg.output_dir)
    checkpoint_dir = output / "checkpoints"
    resume = resolve_resume_checkpoint(cfg.resume, checkpoint_dir)

    runtime = _runtime(cfg)
    seed_everything(cfg.seed)
    raw_model = ModernLLM(model_cfg).to(runtime.device, dtype=torch.float32)
    if model_cfg.tie_word_embeddings:
        raw_model.lm_head.weight = raw_model.embed_tokens.weight
    if resume is None and cfg.init_from is not None:
        load_init_weights(raw_model, cfg.init_from)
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
    tracker = LossSpikeTracker(cfg.spike_window, cfg.spike_delta, cfg.spike_std_mult, warmup)
    start_step = tokens_seen = 0
    extra: dict[str, Any] = {}
    if resume is not None:
        with optimizer.register_load_state_dict_pre_hook(_restore_optimizer_backend):
            restored = load_checkpoint(resume, raw_model, optimizer, scaler=scaler)
        start_step, tokens_seen, extra = (
            restored["step"],
            restored["tokens_seen"],
            restored["extra"],
        )
        # 若开头所有更新都因溢出而跳过，Adam 尚未按需创建动量，仍是有效断点。
        if "assistant_tokens_seen" not in extra or (
            not optimizer.state and extra.get("scaler_skips") != start_step
        ):
            raise ValueError("续训需要完整 SFT 断点，底座权重请用 --init-from")
        if not 0 < start_step <= total_steps:
            raise ValueError(f"断点 step={start_step} 不在 [1, {total_steps}] 内")
        tracker.load_state_dict(extra["spike_tracker"])

    assistant_seen = extra.get("assistant_tokens_seen", 0)
    best_loss, best_step = extra.get("best_val_loss", math.inf), extra.get("best_val_step", 0)
    train_loss = extra.get("train_loss")
    consecutive = extra.get("consecutive_scaler_skips", 0) if scaler.is_enabled() else 0
    skips = extra.get("scaler_skips", 0)
    baseline = extra.get("baseline", {})
    after = extra.get("after", {})
    stop_rate = extra.get("natural_stop_rate")
    last_val = extra.get("last_val")
    model = torch.compile(raw_model) if cfg.compile else raw_model
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[cfg.save_weights_dtype]
    snapshot = {
        "train": cfg.to_dict(),
        "model": model_cfg.to_dict(),
        "runtime": runtime.summary(),
        "num_parameters": raw_model.num_parameters(),
        "steps_per_epoch": sampler.steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup,
    }
    print(
        f"{model_cfg.name}  {runtime.summary()}  step={start_step}/{total_steps}  "
        f"global_batch_size={cfg.global_batch_size}  warmup={warmup}",
        flush=True,
    )
    metrics_path = output / "metrics.jsonl"
    if resume is None:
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
        if resume is not None:
            _restore_rng(extra["rng_state"], runtime.device_type)
        optimizer.zero_grad(set_to_none=True)
        for step in range(start_step + 1 if resume else 0, total_steps + 1):
            final = step == total_steps
            metrics = {}
            if step:
                lr = compute_cosine_lr(step, total_steps, cfg.lr, cfg.min_lr, warmup)
                metrics = _train_step(
                    model, optimizer, scaler, runtime, train, sampler, cfg, step, lr
                )
                train_loss = metrics["train/loss"]
                tokens_seen += metrics["train/tokens"]
                assistant_seen += metrics["train/assistant_tokens"]
                skipped = metrics["train/scaler_skipped"]
                skips += skipped
                consecutive = consecutive + 1 if skipped else 0
                scale = metrics["train/scaler_scale"]
                if scaler.is_enabled() and (
                    consecutive > cfg.max_consecutive_scaler_skips
                    or scale < cfg.min_scaler_scale
                    or not math.isfinite(scale)
                ):
                    raise FloatingPointError(
                        f"GradScaler 退避超限，step={step}，连续跳过 {consecutive} 步，scale={scale}"
                    )
                metrics.update(
                    {
                        "train/tokens_seen": tokens_seen,
                        "train/assistant_tokens_seen": assistant_seen,
                        "train/consecutive_scaler_skips": consecutive,
                        "train/loss_spike": int(tracker.update(step, train_loss)),
                        "train/spike_count": tracker.spike_count,
                    }
                )

            if step == 0 or final:
                frozen = _frozen_bpb(raw_model, runtime, cfg, tokenizer_path)
                if final:
                    after = frozen
                else:
                    baseline = frozen
                metrics.update({f"eval/{k}": v for k, v in frozen.items()})
            if step % cfg.eval_interval == 0 or final:
                last_val = _validate(raw_model, runtime, val, cfg)
                metrics.update(
                    {
                        "eval/sft_val_loss": last_val["val_loss"],
                        "eval/val_assistant_tokens": last_val["val_assistant_tokens"],
                    }
                )
                if last_val["val_loss"] < best_loss:
                    best_loss, best_step = last_val["val_loss"], step
                    save_model_weights(
                        output / "best_model.pt",
                        raw_model,
                        model_cfg,
                        dtype,
                        extra={"step": step, **last_val},
                    )

            if step and (step % cfg.sample_interval == 0 or final):
                probes = run_sft_probes(
                    raw_model,
                    runtime,
                    formatter,
                    DEFAULT_SFT_PROBES,
                    max_new_tokens=cfg.sample_tokens,
                    seed=cfg.seed,
                )
                stop_rate = metrics["eval/natural_stop_rate"] = probes["natural_stop_rate"]
                text = json.dumps(probes, ensure_ascii=False, indent=2)
                with atomic_writer(output / "samples" / f"step_{step}.txt") as stream:
                    stream.write(text + "\n")
                if step > last_logged:
                    logger.log_text("samples", text, step=step)
            if (
                step % cfg.log_interval == 0
                or "eval/sft_val_loss" in metrics
                or metrics.get("train/scaler_skipped")
                or metrics.get("train/loss_spike")
            ):
                _print_progress(step, total_steps, metrics)
            if step > last_logged:
                logger.log(step, metrics)
            if step and (step % cfg.save_interval == 0 or final):
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    model=raw_model,
                    optimizer=optimizer,
                    scaler=scaler,
                    tokens_seen=tokens_seen,
                    keep_last=cfg.keep_last_checkpoints,
                    extra={
                        "model_config": model_cfg.to_dict(),
                        "assistant_tokens_seen": assistant_seen,
                        "train_loss": train_loss,
                        "best_val_loss": best_loss,
                        "best_val_step": best_step,
                        "last_val": last_val,
                        "baseline": baseline,
                        "after": after,
                        "natural_stop_rate": stop_rate,
                        "spike_tracker": tracker.state_dict(),
                        "rng_state": _rng_state(runtime.device_type),
                        "consecutive_scaler_skips": consecutive,
                        "scaler_skips": skips,
                        **run_ids,
                    },
                )

        # 末步断点已保存验证结果，导出失败后可以直接重试。
        save_model_weights(
            output / "final_model.pt",
            raw_model,
            model_cfg,
            dtype,
            extra={"step": total_steps, **last_val},
        )
        summary = {
            "run_name": cfg.run_name,
            "num_parameters": raw_model.num_parameters(),
            "total_steps": total_steps,
            "tokens_seen": tokens_seen,
            "assistant_tokens_seen": assistant_seen,
            "train_loss": train_loss,
            "best_val_loss": best_loss,
            "best_val_step": best_step,
            "final_val_loss": last_val["val_loss"],
            "val_assistant_tokens": last_val["val_assistant_tokens"],
            "natural_stop_rate": stop_rate,
            "seq_len": cfg.seq_len,
            "reference_eval_seq_len": cfg.reference_eval_seq_len,
            "spike_count": tracker.spike_count,
            "spikes": tracker.spikes,
            "scaler_skips": skips,
            "swanlab_url": logger.swanlab_url,
            **run_ids,
        }
        for key in ("bpb", "reference_bpb"):
            summary[f"{key}_before"] = baseline.get(key)
            summary[f"{key}_after"] = after.get(key)
            summary[f"{key}_delta"] = (
                after[key] - baseline[key] if key in after and key in baseline else None
            )
        if cfg.export_hf:
            from llm_lab.model.hf_export import export_to_hf_qwen3

            target = output / "hf_export"
            export_to_hf_qwen3(raw_model.eval()).save_pretrained(target)
            write_hf_chat_files(
                target,
                tokenizer_path,
                is_sft=True,
                model_name=cfg.hf_model_name,
                base_model=cfg.hf_base_model,
                num_parameters=raw_model.num_parameters(),
                summary={
                    k: summary[k]
                    for k in ("total_steps", "final_val_loss", "natural_stop_rate", "bpb_delta")
                },
            )
        _write_report(output / "summary.json", summary)
        return summary
    finally:
        logger.close()
