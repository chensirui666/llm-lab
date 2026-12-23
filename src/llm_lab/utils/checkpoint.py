"""支持 Colab 断线续训的 Checkpoint 保存、恢复与磁盘空间清理工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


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
) -> Path:
    """原子化保存断点，并自动清理过期旧断点防止撑爆 Google Drive。"""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "model": model.state_dict(),
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()

    target = ckpt_dir / f"step_{step:07d}.pt"
    tmp_target = ckpt_dir / f"step_{step:07d}.pt.tmp"
    torch.save(payload, tmp_target)
    tmp_target.replace(target)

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
) -> dict[str, Any]:
    """恢复模型与训练器状态，返回包含 step / tokens_seen / extra 的元数据。"""
    payload = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and "scheduler" in payload and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and "scaler" in payload:
        scaler.load_state_dict(payload["scaler"])

    return {
        "step": int(payload.get("step", 0)),
        "tokens_seen": int(payload.get("tokens_seen", 0)),
        "extra": payload.get("extra", {}),
    }
