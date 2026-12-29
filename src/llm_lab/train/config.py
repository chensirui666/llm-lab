"""单卡预训练配方。加载、覆写和校验均不依赖 PyTorch。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from .schedule import BatchSizeSchedule, resolve_wsd_decay_steps


@dataclass
class PretrainConfig:
    """默认采用 V1 的模型、批量和学习率，编译、实验平台与 HF 导出按需开启。"""

    model_config: str | Path = "configs/model/base_64m.yaml"
    train_bin: str | Path = "data/tokens/train.bin"
    val_bin: str | Path = "data/tokens/val.bin"
    val_meta: str | Path = "data/tokens/val.meta.json"
    tokenizer: str | Path = "outputs/tokenizer/tokenizer.json"
    output_dir: str | Path = "outputs/v1_m6_base"
    run_name: str = "v1_m6_base"
    resume: str | Path | None = None

    seq_len: int = 1024
    micro_batch_size: int = 64
    grad_accum_steps: int = 2
    epochs: int = 1
    max_steps: int = 0
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    dtype: str = "auto"
    compile: bool = False
    fused_adamw: bool = True

    lr: float = 8e-4
    min_lr: float = 8e-5
    warmup_steps: int = 300
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    max_consecutive_scaler_skips: int = 10
    min_scaler_scale: float = 1.0
    spike_window: int = 50
    spike_delta: float = 0.5
    spike_std_mult: float = 5.0

    eval_interval: int = 500
    eval_batches: int = 0
    reference_eval_seq_len: int = 256
    save_interval: int = 1000
    keep_last_checkpoints: int = 3
    save_weights_dtype: str = "bf16"
    sample_interval: int = 500
    sample_tokens: int = 120
    export_hf: bool = False
    use_swanlab: bool = False
    use_wandb: bool = False
    swanlab_mode: str | None = None
    swanlab_project: str = "llm-lab"
    wandb_project: str = "llm-lab"
    log_interval: int = 50

    lr_schedule: str = "cosine"
    wsd_decay_steps: int | str = 0
    wsd_decay_style: str = "1-sqrt"
    document_masking: bool = False
    mask_cross_doc_targets: bool = True
    doc_mask_backend: str = "auto"
    z_loss_weight: float = 0.0
    batch_warmup_steps: int = 0
    grad_accum_schedule: list[int] | None = None
    init_from: str | Path | None = None
    init_optimizer: bool = True
    milestone_tokens: int = 0
    swa_save_count: int = 0
    swa_start_fraction: float = 0.7
    swa_save_dtype: str = "fp32"
    diag_val_bin: str | Path | None = None
    diag_val_meta: str | Path | None = None

    def __post_init__(self) -> None:
        self.validate()
        self.betas = (float(self.betas[0]), float(self.betas[1]))

    @property
    def global_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps

    @property
    def tokens_per_step(self) -> int:
        return self.global_batch_size * self.seq_len

    def build_batch_schedule(self) -> BatchSizeSchedule:
        """峰值属性保留原语义，预热期的实际批量由调度表查询。"""
        return BatchSizeSchedule(
            self.micro_batch_size,
            self.grad_accum_steps,
            self.seq_len,
            self.batch_warmup_steps,
            self.grad_accum_schedule,
        )

    def validate(self, model_max_seq_len: int | None = None) -> None:
        for key in (
            "seq_len",
            "micro_batch_size",
            "grad_accum_steps",
            "epochs",
            "spike_window",
            "log_interval",
            "eval_interval",
            "reference_eval_seq_len",
            "save_interval",
            "keep_last_checkpoints",
            "sample_interval",
            "sample_tokens",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} 必须是正整数")
        for key in (
            "max_steps",
            "num_workers",
            "warmup_steps",
            "eval_batches",
            "seed",
            "max_consecutive_scaler_skips",
            "milestone_tokens",
            "swa_save_count",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} 必须是非负整数")
        if self.seed >= 2**32:
            raise ValueError("seed 必须小于 2**32")
        self.build_batch_schedule()
        if self.wsd_decay_steps != "all" and (
            type(self.wsd_decay_steps) is not int or self.wsd_decay_steps < 0
        ):
            raise ValueError("wsd_decay_steps 必须是非负整数或 all")
        if self.lr_schedule == "wsd" and self.max_steps:
            resolve_wsd_decay_steps(self.wsd_decay_steps, self.max_steps, self.warmup_steps)
        if (
            type(self.swa_start_fraction) not in (int, float)
            or not 0 < self.swa_start_fraction <= 1
        ):
            raise ValueError("swa_start_fraction 必须在 (0, 1] 内")
        if (self.diag_val_bin is None) != (self.diag_val_meta is None):
            raise ValueError("diag_val_bin 与 diag_val_meta 必须成对配置")
        if model_max_seq_len is not None:
            if type(model_max_seq_len) is not int or model_max_seq_len < 1:
                raise ValueError("model_max_seq_len 必须是正整数")
            for key in ("seq_len", "reference_eval_seq_len"):
                if getattr(self, key) > model_max_seq_len:
                    raise ValueError(f"{key} 不能超过模型 max_seq_len={model_max_seq_len}")

        for key in ("lr", "eps", "grad_clip", "min_scaler_scale", "spike_delta", "spike_std_mult"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{key} 必须是有限正数")
        for key in ("weight_decay", "min_lr", "z_loss_weight"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{key} 必须是有限非负数")
        if self.min_lr > self.lr:
            raise ValueError("min_lr 不能超过 lr")
        if (
            not isinstance(self.betas, (list, tuple))
            or len(self.betas) != 2
            or any(type(b) not in (int, float) or not 0 <= b < 1 for b in self.betas)
        ):
            raise ValueError("betas 必须包含两个 [0, 1) 内的数")

        for key in (
            "compile",
            "fused_adamw",
            "export_hf",
            "use_swanlab",
            "use_wandb",
            "document_masking",
            "mask_cross_doc_targets",
            "init_optimizer",
        ):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} 必须是布尔值")
        for key, choices in (
            ("device", ("auto", "cuda", "mps", "cpu")),
            ("dtype", ("auto", "fp32", "fp16", "bf16")),
            ("save_weights_dtype", ("bf16", "fp32")),
            ("lr_schedule", ("cosine", "wsd")),
            ("wsd_decay_style", ("1-sqrt", "linear", "cosine")),
            ("doc_mask_backend", ("auto", "flex", "sdpa_4d", "manual")),
            ("swa_save_dtype", ("fp32", "bf16")),
            ("swanlab_mode", (None, "cloud", "online", "local", "offline", "disabled")),
        ):
            if getattr(self, key) not in choices:
                raise ValueError(f"{key} 必须取自 {choices}")
        for key in ("run_name", "swanlab_project", "wandb_project"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} 必须是非空字符串")
        for key in (
            "model_config",
            "train_bin",
            "val_bin",
            "val_meta",
            "tokenizer",
            "output_dir",
            "resume",
            "init_from",
            "diag_val_bin",
            "diag_val_meta",
        ):
            value = getattr(self, key)
            if key == "resume" and value in (None, ""):
                continue
            if key in ("init_from", "diag_val_bin", "diag_val_meta") and value is None:
                continue
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{key} 必须是非空路径")

    @classmethod
    def from_yaml(
        cls, path: str | Path, overrides: Mapping[str, Any] | None = None
    ) -> PretrainConfig:
        """非 None 的命令行参数覆盖同名配方字段，合并后统一校验。"""
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"预训练配置 YAML 解析失败：{path}") from exc
        if not isinstance(data, dict):
            raise ValueError("预训练配置必须是键值映射")  # noqa: TRY004 - 统一报告配方错误
        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise ValueError("overrides 必须是键值映射")
            data.update({key: value for key, value in overrides.items() if value is not None})
        unknown = data.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"未知预训练配置字段：{', '.join(sorted(map(str, unknown)))}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """只保存配方字段，避免派生量与覆写后的批量冲突。"""
        data = asdict(self)
        data["betas"] = list(self.betas)
        return {k: str(v) if isinstance(v, Path) else v for k, v in data.items()}
