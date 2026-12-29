"""ChatML 协议与按需加载的 PyTorch 生成接口。"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .generate import (
        GenerationConfig,
        StreamChunk,
        apply_repetition_penalty,
        sample_next_token,
        stream_generate,
    )
    from .template import (
        CHAT_TEMPLATE_JINJA,
        IM_END_TOKEN,
        IM_END_TOKEN_ID,
        IM_START_TOKEN,
        IM_START_TOKEN_ID,
        SUPPORTED_ROLES,
        ChatFormatter,
        contains_control_token,
        render_hf_model_card,
        write_hf_chat_files,
    )

__all__ = [
    "CHAT_TEMPLATE_JINJA",
    "IM_END_TOKEN",
    "IM_END_TOKEN_ID",
    "IM_START_TOKEN",
    "IM_START_TOKEN_ID",
    "SUPPORTED_ROLES",
    "ChatFormatter",
    "GenerationConfig",
    "StreamChunk",
    "apply_repetition_penalty",
    "contains_control_token",
    "render_hf_model_card",
    "sample_next_token",
    "stream_generate",
    "write_hf_chat_files",
]


def __getattr__(name: str) -> Any:
    if name in {
        "GenerationConfig",
        "StreamChunk",
        "apply_repetition_penalty",
        "sample_next_token",
        "stream_generate",
    }:
        from . import generate

        return getattr(generate, name)
    if name in __all__:
        from . import template

        return getattr(template, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
