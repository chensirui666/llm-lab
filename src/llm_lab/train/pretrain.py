"""单卡 ModernLLM 预训练。全局步号同时决定学习率和数据位置。"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import time
import uuid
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
from llm_lab.model import (
    ModelConfig,
    ModernLLM,
    compute_document_ids_and_positions,
    mask_cross_document_targets,
    probe_flex_attention_support,
)
from llm_lab.utils import (
    MetricLogger,
    RuntimeEnv,
    detect_runtime,
    find_latest_checkpoint,
    load_checkpoint,
    load_yaml,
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
from .schedule import (
    BatchSizeSchedule,
    DeterministicSampleCursor,
    DeterministicWindowSampler,
    LossSpikeTracker,
    compute_cosine_lr,
    compute_swa_save_steps,
    compute_wsd_lr,
    resolve_wsd_decay_steps,
)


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
    offset = 0
    for group in state["param_groups"]:
        count = len(group["params"])
        if "param_names" in optimizer.param_groups[0] and group["params"] != list(
            range(offset, offset + count)
        ):
            raise ValueError("optimizer 参数组或参数顺序不一致")
        offset += count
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


def _load_diag_validation(cfg: PretrainConfig, model_cfg: ModelConfig, tokenizer_sha: str):
    if cfg.diag_val_bin is None:
        return None
    meta = json.loads(Path(cfg.diag_val_meta).read_text(encoding="utf-8"))
    if meta.get("vocab_size") != model_cfg.vocab_size:
        raise ValueError("diag_val 的 vocab_size 与模型不一致")
    if meta.get("tokenizer_sha256") != tokenizer_sha:
        raise ValueError("diag_val 的 tokenizer_sha256 与分词器不一致")
    if TokenMemmap(cfg.diag_val_bin, cfg.seq_len).total_tokens != meta.get("total_tokens"):
        raise ValueError("diag_val 的 total_tokens 与 bin 不一致")
    return replace(cfg, val_bin=cfg.diag_val_bin, val_meta=cfg.diag_val_meta), get_bytes_per_token(
        meta
    )


def _resolve_doc_mask_backend(cfg: PretrainConfig, model: ModernLLM, runtime: RuntimeEnv) -> str:
    if not cfg.document_masking:
        return "auto"
    backend = cfg.doc_mask_backend
    reason = "显式指定"
    if backend == "auto" and runtime.device_type != "cuda":
        backend, reason = "sdpa_4d", "非 CUDA 设备"
    elif backend in ("auto", "flex"):
        supported, reason = probe_flex_attention_support(
            model,
            cfg.micro_batch_size,
            cfg.seq_len,
            runtime.device,
            runtime.amp_dtype if runtime.use_amp else torch.float32,
        )
        if not supported and backend == "flex":
            raise RuntimeError(f"FlexAttention 探针未通过：{reason}")
        backend = "flex" if supported else "sdpa_4d"
    print(f"Document Masking 后端锁定为 {backend}（{reason}）", flush=True)
    return backend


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
    sampler: DeterministicWindowSampler | DeterministicSampleCursor,
    schedule: BatchSizeSchedule,
    cfg: PretrainConfig,
    start_step: int,
    total_steps: int,
) -> Iterator:
    indices = (
        sampler.micro_batch_indices(step, micro)
        for step in range(start_step + 1, total_steps + 1)
        for micro in range(schedule.grad_accum_for_step(step))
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
    *,
    step: int,
    batch_schedule: BatchSizeSchedule,
    resolved_backend: str,
    eos_token_id: int,
) -> dict[str, float | int]:
    start = time.perf_counter()
    accum = batch_schedule.grad_accum_for_step(step)
    tokens = batch_schedule.tokens_at_step(step)
    for group in optimizer.param_groups:
        group["lr"] = lr
    model.train()
    stats = cfg.document_masking or cfg.z_loss_weight > 0
    prepared = []
    valid = tokens
    if stats:
        # 只在 CPU 暂存整数窗口。分母必须在第一次反传之前就已确定。
        valid = 0
        for _ in range(accum):
            x, y = next(batches)
            if cfg.document_masking and cfg.mask_cross_doc_targets:
                y = mask_cross_document_targets(x, y, eos_token_id=eos_token_id)
            valid += int((y != -100).sum().item())
            prepared.append((x, y))
        if not valid:
            raise ValueError("当前优化步有效训练目标数为 0，禁止执行参数更新")

    ce_sum = z_sum = max_logit = 0.0
    for micro in range(accum):
        x, y = prepared[micro] if stats else next(batches)
        x_dev, y_dev = x.to(runtime.device), y.to(runtime.device)
        if stats:
            doc_ids = position_ids = None
            if cfg.document_masking:
                doc_ids, position_ids = compute_document_ids_and_positions(x_dev, eos_token_id)
            with runtime.autocast():
                out = model(
                    x_dev,
                    y_dev,
                    doc_ids=doc_ids,
                    position_ids=position_ids,
                    doc_mask_backend=resolved_backend,
                    z_loss_weight=cfg.z_loss_weight,
                    loss_reduction="sum",
                    return_loss_stats=True,
                )
            loss = out.loss
            ce_sum += out.ce_loss.item()
            if cfg.z_loss_weight:
                z_sum += out.z_loss_raw.item()
            max_logit = max(max_logit, out.max_logit)
            del out
        else:
            with runtime.autocast():
                loss = model(x_dev, y_dev).loss
        value = loss.item()
        if not stats:
            ce_sum += value
        if not math.isfinite(value):
            raise FloatingPointError(f"train_loss 非有限值：{value}")
        scaler.scale(loss / (valid if stats else accum)).backward()

    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
    if not scaler.is_enabled() and not math.isfinite(norm):
        raise FloatingPointError(f"grad_norm 非有限值：{norm}")
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scale = scaler.get_scale()
    ce_loss = ce_sum / (valid if stats else accum)
    z_loss = cfg.z_loss_weight * z_sum / valid
    metrics = {
        "train/loss": ce_loss + z_loss,
        "train/ce_loss": ce_loss,
        "train/z_loss": z_loss,
        "train/valid_targets_this_step": valid,
        "train/tokens_this_step": tokens,
        "train/grad_accum_steps": accum,
        "train/global_batch_size": batch_schedule.global_batch_at_step(step),
        "train/lr": lr,
        "train/tok_per_sec": tokens / (time.perf_counter() - start),
        "train/scaler_scale": scale,
        "train/scaler_skipped": int(scaler.is_enabled() and scale < previous_scale),
    }
    if stats:
        metrics["train/max_logit"] = max_logit
    if cfg.z_loss_weight:
        metrics["train/logit_z_rms"] = math.sqrt(z_sum / valid)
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


def _truncate_metrics_to_step(metrics_path: Path, start_step: int) -> dict[int, dict]:
    """按字节读取，断线截在 UTF-8 字符中间时仍可恢复完整行。"""
    ahead = {}
    if not metrics_path.exists():
        return ahead
    tmp = metrics_path.with_suffix(".jsonl.tmp")
    try:
        with metrics_path.open("rb") as src, tmp.open("wb") as dst:
            for line in src:
                try:
                    row = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(row, dict) or type(row.get("step")) is not int:
                    continue
                if row["step"] <= start_step:
                    dst.write(line.rstrip(b"\r\n") + b"\n")
                else:
                    ahead[row["step"]] = row
        tmp.replace(metrics_path)
    finally:
        tmp.unlink(missing_ok=True)
    return ahead


def _stage_identity(cfg: PretrainConfig, model_cfg: ModelConfig, sha: str, total_steps: int):
    path = Path(cfg.train_bin)
    size = path.stat().st_size
    block = 1 << 20
    with path.open("rb") as stream:
        digest = hashlib.sha256(stream.read(block))
        stream.seek(max(0, size - block))
        digest.update(stream.read(block))
    recipe = cfg.to_dict()
    keys = (
        "seed",
        "seq_len",
        "micro_batch_size",
        "grad_accum_steps",
        "batch_warmup_steps",
        "grad_accum_schedule",
        "lr_schedule",
        "lr",
        "min_lr",
        "warmup_steps",
        "wsd_decay_steps",
        "wsd_decay_style",
        "document_masking",
        "mask_cross_doc_targets",
        "z_loss_weight",
        "betas",
        "eps",
        "weight_decay",
        "grad_clip",
        "milestone_tokens",
        "swa_save_count",
        "swa_start_fraction",
        "swa_save_dtype",
    )
    return {
        "model_config": model_cfg.to_dict(),
        "tokenizer_sha256": sha,
        "train_bin_size": size,
        "train_bin_sha256_head_tail": digest.hexdigest(),
        "total_steps": total_steps,
        **{key: recipe[key] for key in keys},
    }


def _check_resume_identity(
    path: Path, saved: dict | None, expected: dict, cfg: PretrainConfig
) -> None:
    if saved is None:
        # M6 原生快照为 YAML，也接受随断点迁移的 JSON 快照。
        root = path.parent.parent if path.parent.name == "checkpoints" else path.parent
        candidates = [
            d / f"config_snapshot.{ext}" for d in (path.parent, root) for ext in ("json", "yaml")
        ]
        snapshot = next((p for p in candidates if p.is_file()), None)
        if snapshot is None:
            raise ValueError("旧断点缺少身份与 config_snapshot，无法验证续训配置")
        data = (
            json.loads(snapshot.read_text(encoding="utf-8"))
            if snapshot.suffix == ".json"
            else load_yaml(snapshot)
        )
        saved = data.get("identity")
        if saved is None:
            train = data.get("train", data)
            for key in ("train_bin", "tokenizer"):
                if (
                    key not in train
                    or Path(train[key]).resolve() != Path(getattr(cfg, key)).resolve()
                ):
                    raise ValueError(f"旧断点身份不一致：{key}")
            defaults = PretrainConfig().to_dict()
            legacy = ("seed", "seq_len", "micro_batch_size", "grad_accum_steps", "warmup_steps")
            if not all(key in train for key in legacy):
                raise ValueError("旧断点身份缺少采样或调度字段")
            saved = {key: train.get(key, defaults.get(key)) for key in expected}
            saved["model_config"] = data.get("model", train.get("model_config"))
            saved["total_steps"] = data.get("total_steps", train.get("max_steps"))
            # 旧配方只记录路径，没有历史文件摘要。
            for key in ("tokenizer_sha256", "train_bin_size", "train_bin_sha256_head_tail"):
                saved[key] = data.get(key, expected[key])
    changed = sorted(key for key in expected if key not in saved or saved[key] != expected[key])
    if changed:
        raise ValueError(f"resume 断点身份不一致：{', '.join(changed)}")


def _check_swa_snapshots(directory: Path, steps: list[int], run_id: str) -> None:
    for path in directory.glob("*.pt"):
        # map_location=meta 避免同时保留多份 CPU 权重。
        payload = torch.load(path, map_location="meta", weights_only=True)
        extra = payload.get("extra", {})
        step = extra.get("step")
        if (
            extra.get("swa_run_identity") != run_id
            or type(step) is not int
            or step not in steps
            or path.name != f"swa_step_{step:07d}.pt"
        ):
            raise ValueError(f"SWA 快照身份或步点不一致：{path}")


def _restore_training_state(
    path: Path,
    model: ModernLLM,
    optimizer: torch.optim.AdamW,
    scaler,
    *,
    inherit: bool,
    resume: bool,
    cfg: PretrainConfig,
) -> dict:
    # 按参数名核对顺序，防止形状相同的 Q/K 等矩阵被错配。M6 只有参数编号。
    layout = [group["param_names"] for group in optimizer.param_groups]
    with optimizer.register_load_state_dict_pre_hook(_restore_optimizer_backend):
        restored = load_checkpoint(
            path,
            model,
            optimizer=optimizer if inherit else None,
            scaler=scaler if resume else None,
            require_optimizer=inherit,
        )
    source_cfg = restored["model_config"]
    tied = model.config.tie_word_embeddings
    if (model.embed_tokens.weight is model.lm_head.weight) != tied or (
        source_cfg and source_cfg.get("tie_word_embeddings", tied) != tied
    ):
        raise ValueError("断点 tie_word_embeddings 与模型绑定不一致")
    if not inherit:
        return restored
    groups = optimizer.param_groups
    if len(groups) != len(layout):
        raise ValueError("optimizer 参数组数量不一致")
    for i, (group, expected) in enumerate(zip(groups, layout, strict=True)):
        if group.get("param_names", expected) != expected:
            raise ValueError("optimizer 参数顺序不一致")
        group["param_names"] = expected
        for param in group["params"]:
            state = optimizer.state.get(param, {})
            if (
                not state
                and restored["extra"].get("scaler_skips", 0) == restored["step"]
                and resume
            ):
                continue
            if "step" not in state or any(
                key not in state or state[key].shape != param.shape
                for key in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("optimizer 动量缺失或参数形状不一致")
        if not resume:
            group.update(
                weight_decay=cfg.weight_decay if i == 0 else 0.0, betas=cfg.betas, eps=cfg.eps
            )
    return restored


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
    from llm_lab.tokenizer import EOS_TOKEN_ID

    cfg = train_cfg
    cfg.validate(model_cfg.max_seq_len)
    codec, tokenizer_path, bpt = _load_validation(cfg, model_cfg)
    tokenizer_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    diagnostic = _load_diag_validation(cfg, model_cfg, tokenizer_sha)
    dataset = MemmapTokenDataset(cfg.train_bin, cfg.seq_len)
    schedule = cfg.build_batch_schedule()
    total_steps = cfg.max_steps or schedule.total_steps_for_samples(len(dataset) * cfg.epochs)
    total_tokens = schedule.tokens_before_step(total_steps + 1)
    if cfg.lr_schedule == "wsd":
        decay_steps = resolve_wsd_decay_steps(cfg.wsd_decay_steps, total_steps, cfg.warmup_steps)
    # M6 每轮丢掉不足一批的余数；V2 则衔接下一轮置换。
    legacy = (
        cfg.grad_accum_schedule is None
        and not cfg.document_masking
        and not cfg.z_loss_weight
        and cfg.lr_schedule == "cosine"
        and len(dataset) >= cfg.global_batch_size
    )
    if legacy:
        sampler = DeterministicWindowSampler(
            len(dataset), cfg.global_batch_size, cfg.micro_batch_size, cfg.seed
        )
    else:
        sampler = DeterministicSampleCursor(len(dataset), schedule, cfg.seed)
    output = Path(cfg.output_dir)
    checkpoint_dir = output / "checkpoints"
    resume = resolve_resume_checkpoint(cfg.resume, checkpoint_dir)
    init_from = Path(cfg.init_from).expanduser() if cfg.init_from and resume is None else None
    if init_from is not None and init_from.resolve().is_relative_to(output.resolve()):
        raise ValueError("init_from 不能位于 output_dir 内，新阶段必须使用独立输出目录")
    identity = _stage_identity(cfg, model_cfg, tokenizer_sha, total_steps)
    swa_steps = compute_swa_save_steps(total_steps, cfg.swa_save_count, cfg.swa_start_fraction)
    swa_dir = output / "swa_ckpts"
    swa_paths = {step: swa_dir / f"swa_step_{step:07d}.pt" for step in swa_steps}
    milestone_path = output / "milestone_1b.pt"

    raw_model, runtime = _init_model(cfg, model_cfg)
    backend = _resolve_doc_mask_backend(cfg, raw_model, runtime)
    optimizer = build_adamw_optimizer(
        raw_model,
        cfg.lr,
        cfg.weight_decay,
        cfg.betas,
        cfg.eps,
        runtime.device_type,
        cfg.fused_adamw,
    )
    names = {id(param): name for name, param in raw_model.named_parameters()}
    for group in optimizer.param_groups:
        group["param_names"] = [names[id(p)] for p in group["params"]]
    scaler = runtime.create_grad_scaler()
    tracker = LossSpikeTracker(
        window=cfg.spike_window,
        delta=cfg.spike_delta,
        std_mult=cfg.spike_std_mult,
        warmup_steps=cfg.warmup_steps,
    )
    start_step = raw_tokens_seen = valid_targets_seen = cumulative_tokens_seen = 0
    extra: dict[str, Any] = {}
    if resume is not None:
        restored = _restore_training_state(
            resume, raw_model, optimizer, scaler, inherit=True, resume=True, cfg=cfg
        )
        _check_resume_identity(resume, restored["identity"], identity, cfg)
        start_step, extra = restored["step"], restored["extra"]
        if not 0 < start_step <= total_steps:
            raise ValueError(f"断点 step={start_step} 不在 [1, {total_steps}] 内")
        raw_tokens_seen = extra.get("raw_tokens_seen", restored["tokens_seen"])
        valid_targets_seen = extra.get("valid_targets_seen", raw_tokens_seen)
        cumulative_tokens_seen = extra.get("cumulative_tokens_seen", raw_tokens_seen)
        if raw_tokens_seen != schedule.tokens_before_step(start_step + 1):
            raise ValueError("断点 raw_tokens_seen 与采样进度不一致")
        if "spike_tracker" in extra:
            tracker.load_state_dict(extra["spike_tracker"])
    elif init_from is not None:
        source = _restore_training_state(
            init_from,
            raw_model,
            optimizer,
            scaler,
            inherit=cfg.init_optimizer,
            resume=False,
            cfg=cfg,
        )
        cumulative_tokens_seen = source["extra"].get(
            "cumulative_tokens_seen", source["tokens_seen"]
        )
    initial_tokens = raw_tokens_seen
    swa_run_id = extra.get("swa_run_identity") or uuid.uuid4().hex
    if resume is not None or swa_steps:
        _check_swa_snapshots(swa_dir, swa_steps, swa_run_id)
        if any(step <= start_step and not path.is_file() for step, path in swa_paths.items()):
            raise ValueError("SWA 缺少断点之前应已保存的快照")
    milestone_saved = extra.get("milestone_saved", False)
    if cfg.milestone_tokens and milestone_path.exists():
        # 里程碑可能先于最近一次滚动断点落盘，重演时不可覆盖。
        prior = torch.load(milestone_path, map_location="meta", weights_only=True)
        if prior.get("extra", {}).get("swa_run_identity") != swa_run_id:
            raise ValueError("里程碑断点身份不一致，请使用独立输出目录")
        milestone_saved = True
    checkpoint = resume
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
        "steps_per_epoch": sampler.steps_per_epoch if legacy else None,
        "identity": identity,
        "resolved_doc_mask_backend": backend,
        "total_steps": total_steps,
    }
    mode = f"从 step={start_step} 续训（{resume}）" if resume is not None else "从头训练"
    if init_from is not None:
        mode = f"从 {init_from} 开始新阶段"
    print(
        f"{model_cfg.name}  参数量={snapshot['num_parameters']:,}  {snapshot['runtime']}\n"
        f"{mode}  total_steps={total_steps}  峰值 global_batch_size × seq_len="
        f"{cfg.global_batch_size} × {cfg.seq_len} = {cfg.tokens_per_step:,} tok/step",
        flush=True,
    )
    metrics_path = output / "metrics.jsonl"
    replay = {}
    if resume is None:
        save_config_snapshot(snapshot, output)
        (output / "config_snapshot.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        metrics_path.write_text("", encoding="utf-8")
    else:
        ahead = _truncate_metrics_to_step(metrics_path, start_step)
        if legacy:
            replay = ahead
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
        batches = _training_batches(dataset, sampler, schedule, cfg, start_step, total_steps)
        if "rng_state" in extra:
            _restore_rng(extra["rng_state"], runtime.device_type)
        elif init_from is not None:
            seed_everything(cfg.seed)
        optimizer.zero_grad(set_to_none=True)
        final_val = final_diag = None
        train_seconds = 0.0
        for step in range(start_step + 1 if start_step else 0, total_steps + 1):
            final = step == total_steps
            metrics = {}
            if step:
                lr_args = (step, total_steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
                if cfg.lr_schedule == "wsd":
                    lr = compute_wsd_lr(*lr_args, decay_steps, cfg.wsd_decay_style)
                else:
                    lr = compute_cosine_lr(*lr_args)
                metrics = _train_step(
                    model,
                    optimizer,
                    scaler,
                    runtime,
                    batches,
                    cfg,
                    lr,
                    step=step,
                    batch_schedule=schedule,
                    resolved_backend=backend,
                    eos_token_id=EOS_TOKEN_ID,
                )
                tokens = metrics["train/tokens_this_step"]
                train_seconds += tokens / metrics["train/tok_per_sec"]
                train_loss = metrics["train/loss"]
                raw_tokens_seen += tokens
                valid_targets_seen += metrics["train/valid_targets_this_step"]
                cumulative_tokens_seen += tokens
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
                spike = tracker.update(step, metrics["train/ce_loss"])
                metrics.update(
                    {
                        "train/tokens_seen": raw_tokens_seen,
                        "train/raw_tokens_seen": raw_tokens_seen,
                        "train/valid_targets_seen": valid_targets_seen,
                        "train/cumulative_tokens_seen": cumulative_tokens_seen,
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
                if diagnostic:
                    diag_cfg, diag_bpt = diagnostic
                    final_diag = _evaluate(
                        raw_model, runtime, diag_cfg, diag_bpt, cfg.seq_len, eval_batches
                    )
                    metrics.update(
                        {
                            "diag_val/loss": final_diag["val_loss"],
                            "diag_val/bpb": final_diag["val_bpb"],
                            "diag_val/targets": final_diag["val_targets"],
                            "diag_val/full": int(final_diag["full"]),
                        }
                    )
                if val["full"] and val["val_bpb"] < best_bpb:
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
                consumed = raw_tokens_seen - initial_tokens
                eta = (total_tokens - raw_tokens_seen) * train_seconds / consumed if consumed else 0
                _print_progress(step, total_steps, metrics, eta)
            if improved:
                print(f"已更新 best_model.pt（step={step}）", flush=True)
            # M6 已上报的步仅在重算后所有非计时指标完全相同时保留首次计时，避免远端重复。
            prior_row = replay.get(step)
            repeated = (
                prior_row is not None
                and prior_row.keys() == metrics.keys() | {"step", "elapsed_sec"}
                and all(prior_row[k] == v for k, v in metrics.items() if k != "train/tok_per_sec")
            )
            if repeated:
                with metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(prior_row, ensure_ascii=False) + "\n")
            else:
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
                if not repeated:
                    logger.log_text("samples", text, step=step)
            if step in swa_paths:
                save_model_weights(
                    swa_paths[step],
                    raw_model,
                    model_cfg,
                    torch.float32 if cfg.swa_save_dtype == "fp32" else torch.bfloat16,
                    extra={"step": step, "swa_run_identity": swa_run_id},
                )
            hit = not milestone_saved and 0 < cfg.milestone_tokens <= raw_tokens_seen
            regular = step % cfg.save_interval == 0 or final
            if hit or regular:
                milestone_saved = milestone_saved or hit
                state = {
                    "step": step,
                    "model": raw_model,
                    "model_config": model_cfg,
                    "identity": identity,
                    "optimizer": optimizer,
                    "scaler": scaler,
                    "tokens_seen": raw_tokens_seen,
                    "extra": {
                        "raw_tokens_seen": raw_tokens_seen,
                        "valid_targets_seen": valid_targets_seen,
                        "cumulative_tokens_seen": cumulative_tokens_seen,
                        "swa_run_identity": swa_run_id,
                        "milestone_saved": milestone_saved,
                        "train_loss": train_loss,
                        "best_val_bpb": best_bpb,
                        "best_val_step": best_step,
                        "spike_tracker": tracker.state_dict(),
                        "rng_state": _rng_state(runtime.device_type),
                        "consecutive_scaler_skips": consecutive_skips,
                        "scaler_skips": scaler_skips,
                        **run_ids,
                    },
                }
                if hit:
                    save_checkpoint(checkpoint_dir=output, filename=milestone_path.name, **state)
                if regular:
                    checkpoint = save_checkpoint(
                        checkpoint_dir=checkpoint_dir, keep_last=cfg.keep_last_checkpoints, **state
                    )
                    print(f"已保存断点 {checkpoint}", flush=True)

        # 从末步断点恢复时，允许重试导出，既不训练也不重复写指标。
        if final_val is None:
            final_val = _evaluate(raw_model, runtime, cfg, bpt, cfg.seq_len)
            if diagnostic:
                final_diag = _evaluate(raw_model, runtime, *diagnostic, cfg.seq_len)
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
            "tokens_seen": raw_tokens_seen,
            "raw_tokens_seen": raw_tokens_seen,
            "valid_targets_seen": valid_targets_seen,
            "cumulative_tokens_seen": cumulative_tokens_seen,
            "resolved_doc_mask_backend": backend,
            "final_checkpoint_path": str(checkpoint),
            "swa_checkpoints": [str(path) for path in swa_paths.values()],
            "milestone_checkpoint": str(milestone_path) if milestone_saved else None,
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
        if final_diag is not None:
            summary["final_diag_val_loss"] = final_diag["val_loss"]
            summary["final_diag_val_bpb"] = final_diag["val_bpb"]
        report = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
        (output / "summary.json").write_text(report + "\n", encoding="utf-8")
        return summary
    finally:
        logger.close()
