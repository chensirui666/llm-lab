"""预训练与对话微调公开接口。按需加载各模块，配置、调度和采样无需 PyTorch。"""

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
    from .sft import (
        DEFAULT_SFT_PROBES,
        evaluate_sft_loss,
        load_init_weights,
        run_sft,
        run_sft_eval_only,
    )
    from .sft_config import SFTConfig
    from .sft_data import DeterministicSFTSampler, SFTDatasetCache, collate_dynamic_pad
    from .swa import merge_model_weights

__all__ = [
    "DEFAULT_PRETRAIN_PROMPTS",
    "DEFAULT_SFT_PROBES",
    "BatchSizeSchedule",
    "DeterministicSFTSampler",
    "DeterministicSampleCursor",
    "DeterministicWindowSampler",
    "LossSpikeTracker",
    "PretrainConfig",
    "SFTConfig",
    "SFTDatasetCache",
    "build_adamw_optimizer",
    "collate_dynamic_pad",
    "compute_bpb",
    "compute_cosine_lr",
    "compute_swa_save_steps",
    "compute_wsd_lr",
    "evaluate_sft_loss",
    "evaluate_val_loss",
    "generate_samples",
    "get_bytes_per_token",
    "load_init_weights",
    "merge_model_weights",
    "resolve_resume_checkpoint",
    "resolve_wsd_decay_steps",
    "run_pretrain",
    "run_sft",
    "run_sft_eval_only",
    "select_eval_indices",
]


def __getattr__(name: str) -> Any:
    if name == "SFTConfig":
        from .sft_config import SFTConfig

        return SFTConfig
    if name in {"DeterministicSFTSampler", "SFTDatasetCache", "collate_dynamic_pad"}:
        from . import sft_data

        return getattr(sft_data, name)
    if name in {
        "DEFAULT_SFT_PROBES",
        "evaluate_sft_loss",
        "load_init_weights",
        "run_sft",
        "run_sft_eval_only",
    }:
        from . import sft

        return getattr(sft, name)
    if name == "PretrainConfig":
        from .config import PretrainConfig

        return PretrainConfig
    if name == "merge_model_weights":
        from .swa import merge_model_weights

        return merge_model_weights
    if name in {
        "BatchSizeSchedule",
        "DeterministicSampleCursor",
        "DeterministicWindowSampler",
        "LossSpikeTracker",
        "compute_cosine_lr",
        "compute_swa_save_steps",
        "compute_wsd_lr",
        "resolve_wsd_decay_steps",
    }:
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
