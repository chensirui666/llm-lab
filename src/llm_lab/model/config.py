"""M2～M5 共用的模型超参数。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import isfinite
from pathlib import Path
from runpy import run_path
from typing import Any


@dataclass
class ModelConfig:
    """默认值对应本地 tiny_15m 配置。"""

    name: str = "tiny_15m"
    vocab_size: int = 12288
    hidden_size: int = 384
    num_hidden_layers: int = 6
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    intermediate_size: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    use_qk_norm: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        for key in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "max_seq_len",
        ):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} 必须是正整数，收到 {value!r}")

        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size 必须能被 num_attention_heads 整除")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads 必须能被 num_key_value_heads 整除")

        for key in ("rope_theta", "rms_norm_eps", "initializer_range"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{key} 必须是有限正数，收到 {value!r}")
        if type(self.dropout) not in (int, float) or not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout 必须在 [0, 1) 内，收到 {self.dropout!r}")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        # utils/__init__.py 会引入 torch，单独加载配置工具以保持纯 Python 入口。
        config_file = Path(__file__).resolve().parents[1] / "utils" / "config.py"
        load_yaml = run_path(str(config_file))["load_yaml"]
        data = load_yaml(path)
        if not isinstance(data, dict):
            raise TypeError(f"{path} 的模型配置必须是键值映射")
        unknown = data.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"未知模型配置字段：{', '.join(sorted(map(str, unknown)))}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
