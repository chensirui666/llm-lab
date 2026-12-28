"""预训练公开接口。按需加载各模块，配置、调度和采样无需 PyTorch。"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import PretrainConfig
    from .eval import (
        DEFAULT_PRETRAIN_PROMPTS,
        compute_bpb,
        evaluate_val_loss,
        generate_samples,
        get_bytes_per_token,
        select_eval_indices,
    )
    from .pretrain import build_adamw_optimizer, resolve_resume_checkpoint, run_pretrain
    from .schedule import DeterministicWindowSampler, LossSpikeTracker, compute_cosine_lr

__all__ = [
    "DEFAULT_PRETRAIN_PROMPTS",
    "DeterministicWindowSampler",
    "LossSpikeTracker",
    "PretrainConfig",
    "build_adamw_optimizer",
    "compute_bpb",
    "compute_cosine_lr",
    "evaluate_val_loss",
    "generate_samples",
    "get_bytes_per_token",
    "resolve_resume_checkpoint",
    "run_pretrain",
    "select_eval_indices",
]


def __getattr__(name: str) -> Any:
    if name == "PretrainConfig":
        from .config import PretrainConfig

        return PretrainConfig
    if name in {"DeterministicWindowSampler", "LossSpikeTracker", "compute_cosine_lr"}:
        from . import schedule

        return getattr(schedule, name)
    if name in {
        "DEFAULT_PRETRAIN_PROMPTS",
        "compute_bpb",
        "evaluate_val_loss",
        "generate_samples",
        "get_bytes_per_token",
        "select_eval_indices",
    }:
        from . import eval

        return getattr(eval, name)
    if name in {"build_adamw_optimizer", "resolve_resume_checkpoint", "run_pretrain"}:
        from . import pretrain

        return getattr(pretrain, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
