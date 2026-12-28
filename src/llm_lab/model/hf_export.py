"""将 ModernLLM 的配置和权重导出为 Hugging Face Qwen3。"""

import inspect

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from .config import ModelConfig
from .llm_modern import ModernLLM

__all__ = ["export_to_hf_qwen3", "to_hf_qwen3_config", "to_hf_qwen3_state_dict"]


def _validate_qwen3_config(config: ModelConfig) -> None:
    if not config.use_qk_norm:
        raise ValueError("Qwen3 要求逐头 QK-Norm，必须设置 use_qk_norm=True")
    if config.mlp_bias:
        raise ValueError("Qwen3 的 MLP 不支持偏置，必须设置 mlp_bias=False")
    if config.head_dim % 2:
        raise ValueError(f"Qwen3 的 RoPE 要求 head_dim 为偶数，收到 {config.head_dim}")


def to_hf_qwen3_config(config: ModelConfig) -> Qwen3Config:
    """按当前 transformers 版本的 RoPE 参数格式构造 Qwen3 配置。"""
    _validate_qwen3_config(config)
    theta = float(config.rope_theta)
    if "rope_parameters" in inspect.signature(Qwen3Config.__init__).parameters:
        rope_kwargs = {"rope_parameters": {"rope_type": "default", "rope_theta": theta}}
    else:
        rope_kwargs = {"rope_theta": theta}

    return Qwen3Config(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        hidden_act="silu",
        max_position_embeddings=config.max_seq_len,
        initializer_range=config.initializer_range,
        rms_norm_eps=config.rms_norm_eps,
        tie_word_embeddings=config.tie_word_embeddings,
        attention_bias=config.attention_bias,
        attention_dropout=float(config.dropout),
        use_sliding_window=False,
        use_cache=False,
        **rope_kwargs,
    )


def to_hf_qwen3_state_dict(model: ModernLLM) -> dict[str, torch.Tensor]:
    """复制权重并映射 HF 键名，仅在导出副本内部保留词表共享关系。"""
    _validate_qwen3_config(model.config)
    state = {}
    for name, tensor in model.state_dict().items():
        key = name if name.startswith("lm_head.") else f"model.{name}"
        state[key] = tensor.detach().clone()
    if model.config.tie_word_embeddings:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    return state


def export_to_hf_qwen3(model: ModernLLM) -> Qwen3ForCausalLM:
    """严格加载到独立的 Qwen3 模型，沿用源模型的设备、精度和训练模式。"""
    hf_config = to_hf_qwen3_config(model.config)
    hf_model = Qwen3ForCausalLM(hf_config)
    weight = model.embed_tokens.weight
    hf_model.to(device=weight.device, dtype=weight.dtype)
    hf_model.load_state_dict(to_hf_qwen3_state_dict(model), strict=True)
    if model.config.tie_word_embeddings:
        hf_model.tie_weights()
        if hf_model.lm_head.weight is not hf_model.model.embed_tokens.weight:
            raise RuntimeError("Qwen3 未能绑定 lm_head 与 embed_tokens 的共享权重")
    return hf_model.train(model.training)
