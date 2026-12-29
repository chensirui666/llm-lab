"""语言模型配置、最小语言模型、注意力、经典 GPT 与现代稠密模型。"""

from typing import TYPE_CHECKING, Any

from .config import ModelConfig

if TYPE_CHECKING:
    from .attention import CausalSelfAttention, scaled_dot_product_attention_manual
    from .gpt_classic import ClassicFFN, GPTClassic, GPTClassicBlock
    from .hf_export import export_to_hf_qwen3, to_hf_qwen3_config, to_hf_qwen3_state_dict
    from .llm_modern import (
        ModernAttention,
        ModernBlock,
        ModernLLM,
        RMSNorm,
        SwiGLU,
        apply_rotary_pos_emb,
        build_document_causal_mask,
        compute_document_ids_and_positions,
        compute_z_loss,
        mask_cross_document_targets,
        precompute_rope_freqs,
        probe_flex_attention_support,
        repeat_kv,
        rotate_half,
    )
    from .minimal_lm import LMOutput, MinimalLM, init_lm_weights

__all__ = [
    "CausalSelfAttention",
    "ClassicFFN",
    "GPTClassic",
    "GPTClassicBlock",
    "LMOutput",
    "MinimalLM",
    "ModelConfig",
    "ModernAttention",
    "ModernBlock",
    "ModernLLM",
    "RMSNorm",
    "SwiGLU",
    "apply_rotary_pos_emb",
    "build_document_causal_mask",
    "compute_document_ids_and_positions",
    "compute_z_loss",
    "export_to_hf_qwen3",
    "init_lm_weights",
    "mask_cross_document_targets",
    "precompute_rope_freqs",
    "probe_flex_attention_support",
    "repeat_kv",
    "rotate_half",
    "scaled_dot_product_attention_manual",
    "to_hf_qwen3_config",
    "to_hf_qwen3_state_dict",
]


def __getattr__(name: str) -> Any:
    """按需加载模型实现及 Hugging Face 导出依赖。"""
    if name in {"CausalSelfAttention", "scaled_dot_product_attention_manual"}:
        from . import attention

        return getattr(attention, name)
    if name in {"ClassicFFN", "GPTClassic", "GPTClassicBlock"}:
        from . import gpt_classic

        return getattr(gpt_classic, name)
    if name in {"export_to_hf_qwen3", "to_hf_qwen3_config", "to_hf_qwen3_state_dict"}:
        from . import hf_export

        return getattr(hf_export, name)
    if name in {
        "ModernAttention",
        "ModernBlock",
        "ModernLLM",
        "RMSNorm",
        "SwiGLU",
        "apply_rotary_pos_emb",
        "build_document_causal_mask",
        "compute_document_ids_and_positions",
        "compute_z_loss",
        "mask_cross_document_targets",
        "precompute_rope_freqs",
        "probe_flex_attention_support",
        "repeat_kv",
        "rotate_half",
    }:
        from . import llm_modern

        return getattr(llm_modern, name)
    if name in {"LMOutput", "MinimalLM", "init_lm_weights"}:
        from . import minimal_lm

        return getattr(minimal_lm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
