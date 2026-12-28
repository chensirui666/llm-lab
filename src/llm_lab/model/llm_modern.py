"""现代稠密语言模型：Pre-RMSNorm、RoPE、分组查询注意力与 SwiGLU。"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .attention import scaled_dot_product_attention_manual
from .config import ModelConfig
from .minimal_lm import LMOutput, init_lm_weights


class RMSNorm(nn.Module):
    """沿最后一维用均方根归一化，再逐通道缩放。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        normalized = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return normalized.to(dtype=hidden_states.dtype) * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    rope_theta: float = 1_000_000.0,
    rope_scaling: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """预计算各层共享的 RoPE 余弦表和正弦表 [max_seq_len, head_dim]。"""
    if rope_scaling is not None:
        raise NotImplementedError("rope_scaling 暂不支持，YaRN 缩放将在 M16 实现")
    if type(head_dim) is not int or head_dim <= 0 or head_dim % 2:
        raise ValueError(f"head_dim 必须是正偶数，收到 {head_dim!r}")
    if type(max_seq_len) is not int or max_seq_len <= 0:
        raise ValueError(f"max_seq_len 必须是正整数，收到 {max_seq_len!r}")
    if type(rope_theta) not in (int, float) or not math.isfinite(rope_theta) or rope_theta <= 0:
        raise ValueError(f"rope_theta 必须是有限正数，收到 {rope_theta!r}")

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """前半与后半的对应通道配对，每对 (a, b) 旋转为 (-b, a)。"""
    if x.size(-1) % 2:
        raise ValueError("head_dim 必须是偶数")
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将 [T, d_h] 或 [B, T, d_h] 的位置表广播到 Q、K 的各个头。"""
    if cos.ndim not in (2, 3) or cos.shape != sin.shape:
        raise ValueError("cos、sin 应为形状一致的 [T, head_dim] 或 [B, T, head_dim] 张量")
    if cos.ndim == 3:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    cos, sin = cos.to(dtype=q.dtype), sin.to(dtype=q.dtype)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """让相邻的 n_rep 个查询头共用一个 KV 头。"""
    if type(n_rep) is not int or n_rep <= 0:
        raise ValueError(f"n_rep 必须是正整数，收到 {n_rep!r}")
    if n_rep == 1:
        return hidden_states
    batch, kv_heads, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states.unsqueeze(2).expand(batch, kv_heads, n_rep, seq_len, head_dim)
    return expanded.reshape(batch, kv_heads * n_rep, seq_len, head_dim)


class SwiGLU(nn.Module):
    """用 SiLU 门控逐位置调节上投影的输出。"""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=config.mlp_bias
        )
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=config.mlp_bias
        )
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        return self.resid_dropout(self.down_proj(gated))


class ModernAttention(nn.Module):
    """带逐头 QK-Norm 和 RoPE 的因果分组查询注意力。"""

    def __init__(self, config: ModelConfig, use_sdpa: bool = True) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.max_seq_len = config.max_seq_len
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = config.head_dim
        if self.head_dim % 2:
            raise ValueError(f"head_dim 必须是正偶数，收到 {self.head_dim}")
        self.use_sdpa = use_sdpa

        q_size = self.num_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(self.hidden_size, q_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, kv_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, kv_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_size, self.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.use_qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.use_qk_norm else None
        self.attn_dropout_p = float(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(self.max_seq_len, self.max_seq_len, dtype=torch.bool)),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        use_sdpa: bool | None = None,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """返回 [B, T, D] 的输出，可选同时返回 dropout 前的权重 [B, H, T, T]。"""
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states 应为形状 [batch, seq_len, hidden_size] 的三维张量")
        batch, seq_len, hidden_size = hidden_states.shape
        if not 1 <= seq_len <= self.max_seq_len:
            raise ValueError(f"seq_len 必须在 [1, {self.max_seq_len}] 内，收到 {seq_len}")
        if hidden_size != self.hidden_size:
            raise ValueError(f"hidden_size 应为 {self.hidden_size}，收到 {hidden_size}")
        if not isinstance(position_embeddings, tuple) or len(position_embeddings) != 2:
            raise ValueError("position_embeddings 应为 (cos, sin) 张量对")
        cos, sin = position_embeddings
        if (
            not isinstance(cos, torch.Tensor)
            or not isinstance(sin, torch.Tensor)
            or cos.shape != sin.shape
            or cos.shape[-2:] != (seq_len, self.head_dim)
            or not (cos.ndim == 2 or (cos.ndim == 3 and cos.size(0) in (1, batch)))
        ):
            raise ValueError(
                "position_embeddings 的 cos、sin 应为形状一致的 [seq_len, head_dim] "
                "或 [batch, seq_len, head_dim] 张量"
            )

        # 每个头沿 d_h 归一化后再旋转，KV 头在旋转完成后才展开。
        q = self.q_proj(hidden_states).view(batch, seq_len, self.num_heads, self.head_dim)
        kv_shape = (batch, seq_len, self.num_key_value_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(kv_shape)
        v = self.v_proj(hidden_states).view(kv_shape)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v.transpose(1, 2), self.num_key_value_groups)

        if (use_sdpa if use_sdpa is not None else self.use_sdpa) and not return_attn_weights:
            context = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_dropout_p if self.training else 0.0,
                is_causal=True,
            )
        else:
            context, attn_weights = scaled_dot_product_attention_manual(
                q,
                k,
                v,
                causal_mask=self.causal_mask[:seq_len, :seq_len],
                dropout_p=self.attn_dropout_p,
                training=self.training,
            )
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, hidden_size)
        output = self.resid_dropout(self.o_proj(context))
        if return_attn_weights:
            return output, attn_weights
        return output


class ModernBlock(nn.Module):
    """注意力与前馈分支各自在入口做 RMSNorm。"""

    def __init__(self, config: ModelConfig, use_sdpa: bool = True) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = ModernAttention(config, use_sdpa=use_sdpa)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        use_sdpa: bool | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, use_sdpa=use_sdpa
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class ModernLLM(nn.Module):
    """用多层现代稠密解码器预测下一个 token。"""

    def __init__(self, config: ModelConfig, use_sdpa: bool = True) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [ModernBlock(config, use_sdpa=use_sdpa) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        cos, sin = precompute_rope_freqs(config.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("freqs_cos", cos, persistent=False)
        self.register_buffer("freqs_sin", sin, persistent=False)

        # 全网初始化保留 RMSNorm 的全 1 权重，再缩小每层两条残差分支的输出投影。
        self.apply(partial(init_lm_weights, std=config.initializer_range))
        resid_std = config.initializer_range / math.sqrt(2 * config.num_hidden_layers)
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=resid_std)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def num_parameters(self, trainable_only: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen or (trainable_only and not p.requires_grad):
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
        use_sdpa: bool | None = None,
    ) -> LMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids 应为形状 [batch, seq_len] 的二维张量")
        seq_len = input_ids.size(1)
        if not 1 <= seq_len <= self.config.max_seq_len:
            raise ValueError(f"seq_len 必须在 [1, {self.config.max_seq_len}] 内，收到 {seq_len}")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets 的形状必须与 input_ids 一致")

        position_embeddings = self.freqs_cos[:seq_len], self.freqs_sin[:seq_len]
        hidden = self.emb_dropout(self.embed_tokens(input_ids))
        for layer in self.layers:
            hidden = layer(hidden, position_embeddings, use_sdpa=use_sdpa)
        logits = self.lm_head(self.norm(hidden))
        loss = None
        if targets is not None:
            # 数据加载器已将目标错开一位。
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        return LMOutput(logits=logits, loss=loss)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """只用最近一个窗口预测，返回含原始前缀的完整序列。"""
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids 应为形状 [batch, seq_len] 且序列长度大于 0 的二维张量")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens 必须是非负整数")
        if (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature 必须是非负有限数")
        if top_k is not None and (type(top_k) is not int or top_k <= 0):
            raise ValueError("top_k 必须是正整数或 None")
        if eos_token_id is not None and (
            type(eos_token_id) is not int or not 0 <= eos_token_id < self.config.vocab_size
        ):
            raise ValueError("eos_token_id 必须是词表内的整数 ID 或 None")

        generated = input_ids.clone()
        if max_new_tokens == 0:
            return generated

        if eos_token_id is not None:
            finished = torch.zeros(
                (input_ids.size(0), 1), dtype=torch.bool, device=input_ids.device
            )
        for _ in range(max_new_tokens):
            cond = generated[:, -self.config.max_seq_len :]
            logits = self(cond).logits[:, -1, :].float()
            if temperature == 0.0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    logits, indices = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
                if top_k is not None:
                    # 采样得到的是候选集下标，需映射回原词表。
                    next_token = indices.gather(-1, next_token)

            if eos_token_id is not None:
                next_token = next_token.masked_fill(finished, eos_token_id)
                finished |= next_token.eq(eos_token_id)
            generated = torch.cat((generated, next_token), dim=1)
            if eos_token_id is not None and finished.all():
                break
        return generated
