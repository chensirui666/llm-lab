"""M7 对话微调配方。解析、覆写和校验不依赖 PyTorch。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from .schedule import _check_int, _check_positive


@dataclass
class SFTConfig:
    model_config: str | Path = "configs/model/base_64m.yaml"
    init_from: str | Path | None = None
    train_jsonl: str | Path = "data/sft_v1/sft_train.jsonl"
    val_jsonl: str | Path = "data/sft_v1/sft_val.jsonl"
    cache_dir: str | Path | None = None
    pretrain_val_bin: str | Path | None = "data/tokens/val.bin"
    pretrain_val_meta: str | Path | None = "data/tokens/val.meta.json"
    tokenizer: str | Path = "outputs/tokenizer/tokenizer.json"
    output_dir: str | Path = "outputs/v1_m7_sft"
    run_name: str = "v1_m7_sft"
    resume: str | Path | None = None

    seq_len: int = 1024
    pad_multiple: int = 64
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    epochs: int = 2
    max_steps: int = 0
    seed: int = 42
    device: str = "auto"
    dtype: str = "auto"
    compile: bool = False
    fused_adamw: bool = True

    lr: float = 5e-5
    min_lr: float = 5e-6
    warmup_steps: int = 0
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    max_consecutive_scaler_skips: int = 10
    min_scaler_scale: float = 1.0
    spike_window: int = 50
    spike_delta: float = 0.5
    spike_std_mult: float = 5.0

    log_interval: int = 20
    eval_interval: int = 200
    eval_batch_size: int = 16
    reference_eval_seq_len: int = 256
    save_interval: int = 500
    keep_last_checkpoints: int = 2
    save_weights_dtype: str = "bf16"
    sample_interval: int = 200
    sample_tokens: int = 128
    export_hf: bool = True
    hf_model_name: str = "llm-lab-64m-sft"
    hf_base_model: str | None = None
    use_swanlab: bool = False
    use_wandb: bool = False
    swanlab_mode: str | None = None
    swanlab_project: str = "llm-lab"
    wandb_project: str = "llm-lab"

    def __post_init__(self) -> None:
        self.validate()
        self.betas = (float(self.betas[0]), float(self.betas[1]))

    @property
    def global_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps

    def resolve_warmup_steps(self, total_steps: int) -> int:
        _check_int("total_steps", total_steps)
        if self.warmup_steps:
            return min(self.warmup_steps, total_steps)
        return round(total_steps * self.warmup_ratio)

    def validate(self, model_max_seq_len: int | None = None) -> None:
        for key in (
            "seq_len",
            "pad_multiple",
            "micro_batch_size",
            "grad_accum_steps",
            "epochs",
            "spike_window",
            "log_interval",
            "eval_interval",
            "eval_batch_size",
            "reference_eval_seq_len",
            "save_interval",
            "keep_last_checkpoints",
            "sample_interval",
            "sample_tokens",
        ):
            _check_int(key, getattr(self, key))
        for key in ("max_steps", "seed", "warmup_steps", "max_consecutive_scaler_skips"):
            _check_int(key, getattr(self, key), 0)
        if self.seed >= 2**32:
            raise ValueError("seed 必须小于 2**32")
        if model_max_seq_len is not None:
            _check_int("model_max_seq_len", model_max_seq_len)
            if self.seq_len > model_max_seq_len:
                raise ValueError(f"seq_len 不能超过模型 max_seq_len={model_max_seq_len}")
            if self.pretrain_val_bin and self.reference_eval_seq_len > model_max_seq_len:
                raise ValueError(
                    f"reference_eval_seq_len 不能超过模型 max_seq_len={model_max_seq_len}"
                )

        for key in ("lr", "eps", "grad_clip", "min_scaler_scale", "spike_delta", "spike_std_mult"):
            _check_positive(key, getattr(self, key))
        for key in ("min_lr", "weight_decay", "warmup_ratio"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{key} 必须是有限非负数")
        if self.warmup_ratio > 1:
            raise ValueError("warmup_ratio 不能超过 1")
        if self.min_lr > self.lr:
            raise ValueError("min_lr 不能超过 lr")
        if (
            not isinstance(self.betas, (list, tuple))
            or len(self.betas) != 2
            or any(type(b) not in (int, float) or not 0 <= b < 1 for b in self.betas)
        ):
            raise ValueError("betas 必须包含两个 [0, 1) 内的数")

        for key in ("compile", "fused_adamw", "export_hf", "use_swanlab", "use_wandb"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} 必须是布尔值")
        for key, choices in (
            ("device", ("auto", "cuda", "mps", "cpu")),
            ("dtype", ("auto", "fp32", "fp16", "bf16")),
            ("save_weights_dtype", ("bf16", "fp32")),
            ("swanlab_mode", (None, "cloud", "online", "local", "offline", "disabled")),
        ):
            if getattr(self, key) not in choices:
                raise ValueError(f"{key} 必须取自 {choices}")
        for key in (
            "run_name",
            "hf_model_name",
            "hf_base_model",
            "swanlab_project",
            "wandb_project",
        ):
            value = getattr(self, key)
            if key == "hf_base_model" and value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} 必须是非空字符串")
        optional = ("init_from", "resume", "cache_dir", "pretrain_val_bin", "pretrain_val_meta")
        for key in (
            "model_config",
            "train_jsonl",
            "val_jsonl",
            "tokenizer",
            "output_dir",
            *optional,
        ):
            value = getattr(self, key)
            if key in optional and value is None:
                continue
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{key} 必须是非空路径")

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: Mapping[str, Any] | None = None) -> SFTConfig:
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"SFT 配置 YAML 解析失败：{path}") from exc
        if not isinstance(data, dict):
            raise ValueError("SFT 配置必须是键值映射")  # noqa: TRY004 - 配方错误统一为 ValueError
        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise ValueError("overrides 必须是键值映射")
            data.update({k: v for k, v in overrides.items() if v is not None})
        unknown = data.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"未知 SFT 配置字段：{', '.join(sorted(map(str, unknown)))}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["betas"] = list(self.betas)
        return {k: str(v) if isinstance(v, Path) else v for k, v in data.items()}
