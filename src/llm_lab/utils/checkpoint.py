"""支持 Colab 断线续训的 Checkpoint 保存、恢复与磁盘空间清理工具。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

if TYPE_CHECKING:
    from llm_lab.model.config import ModelConfig


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """逐层取出 torch.compile 和数据并行包装中的原始模型。"""
    while True:
        inner = getattr(model, "_orig_mod", None)
        if not isinstance(inner, torch.nn.Module):
            inner = getattr(model, "module", None)
        if not isinstance(inner, torch.nn.Module) or inner is model:
            return model
        model = inner


def _atomic_save(payload: dict[str, Any], target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def save_model_weights(
    path: str | Path,
    model: torch.nn.Module,
    model_config: dict[str, Any] | ModelConfig | None = None,
    dtype: torch.dtype | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """仅保存 CPU 推理权重与可选元数据，默认保留原精度。"""
    # keep_vars 保留共享参数的对象身份，转设备或精度时只复制一次。
    state = unwrap_model(model).state_dict(keep_vars=True)
    converted: dict[int, torch.Tensor] = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        if id(value) not in converted:
            target_dtype = dtype if value.is_floating_point() else value.dtype
            converted[id(value)] = value.detach().to(device="cpu", dtype=target_dtype)
        state[name] = converted[id(value)]

    payload: dict[str, Any] = {"model": state}
    if model_config is not None:
        payload["model_config"] = (
            model_config if isinstance(model_config, dict) else model_config.to_dict()
        )
    if extra is not None:
        payload["extra"] = extra
    return _atomic_save(payload, Path(path))


def save_checkpoint(
    checkpoint_dir: str | Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: torch.amp.GradScaler | None = None,
    tokens_seen: int = 0,
    extra: dict[str, Any] | None = None,
    keep_last: int = 3,
    model_config: dict[str, Any] | ModelConfig | None = None,
    identity: dict[str, Any] | None = None,
    *,
    filename: str | None = None,
) -> Path:
    """原子化保存断点，并自动清理过期旧断点防止撑爆 Google Drive。"""
    ckpt_dir = Path(checkpoint_dir)

    payload: dict[str, Any] = {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "model": unwrap_model(model).state_dict(),
        "extra": extra or {},
    }
    if model_config is not None:
        payload["model_config"] = (
            model_config if isinstance(model_config, dict) else model_config.to_dict()
        )
    if identity is not None:
        payload["identity"] = identity
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()

    # 独立命名的里程碑不参与滚动断点的保留策略。
    if filename is not None:
        if not filename or Path(filename).name != filename or filename.startswith("step_"):
            raise ValueError("独立断点文件名非法")
        return _atomic_save(payload, ckpt_dir / filename)
    target = _atomic_save(payload, ckpt_dir / f"step_{step:07d}.pt")

    # 清理超出 keep_last 数量的旧断点
    if keep_last > 0:
        all_ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        for old_ckpt in all_ckpts[:-keep_last]:
            old_ckpt.unlink(missing_ok=True)

    return target


def find_latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """查找目录下步数最大的 Checkpoint 文件，用于一键自动续训。"""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None
    all_ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    return all_ckpts[-1] if all_ckpts else None


def load_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
    require_optimizer: bool = False,
) -> dict[str, Any]:
    """恢复模型与训练器状态，返回包含 step / tokens_seen / extra 的元数据。"""
    payload = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    if require_optimizer and payload.get("optimizer") is None:
        raise ValueError("断点缺少 optimizer 状态，无法继承优化器动量")
    model = unwrap_model(model)
    state = payload["model"]
    # 旧断点可能由多层包装直接保存，同时去掉 state_dict 元数据中的前缀。
    while state:
        prefix = next(iter(state)).partition(".")[0] + "."
        if prefix not in ("_orig_mod.", "module.") or not all(k.startswith(prefix) for k in state):
            break
        consume_prefix_in_state_dict_if_present(state, prefix)
    if (
        getattr(getattr(model, "config", None), "tie_word_embeddings", False)
        and "embed_tokens.weight" in state
        and "lm_head.weight" in state
        and not torch.equal(state["embed_tokens.weight"], state["lm_head.weight"])
    ):
        raise ValueError("断点共享词表权重不一致")
    model.load_state_dict(state)
    if getattr(getattr(model, "config", None), "tie_word_embeddings", False):
        embedding = getattr(model, "embed_tokens", None)
        head = getattr(model, "lm_head", None)
        if hasattr(embedding, "weight") and hasattr(head, "weight"):
            head.weight = embedding.weight
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and "scheduler" in payload and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") and scaler.is_enabled():
        scaler.load_state_dict(payload["scaler"])

    return {
        "step": int(payload.get("step", 0)),
        "tokens_seen": int(payload.get("tokens_seen", 0)),
        "extra": payload.get("extra", {}),
        "model_config": payload.get("model_config"),
        "identity": payload.get("identity"),
    }
