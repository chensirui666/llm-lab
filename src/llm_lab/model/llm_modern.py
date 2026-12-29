"""现代稠密语言模型：Pre-RMSNorm、RoPE、分组查询注意力与 SwiGLU。"""

from __future__ import annotations

import math
from functools import cache, partial
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .attention import scaled_dot_product_attention_manual
from .config import ModelConfig
from .minimal_lm import LMOutput, init_lm_weights


def compute_document_ids_and_positions(
    input_ids: torch.Tensor, eos_token_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """EOS 仍在本篇，下一位才递增篇号并重置篇内位置。"""
    if input_ids.ndim != 2 or input_ids.numel() == 0:
        raise ValueError("input_ids 必须是非空的 [batch, seq_len] 张量")
    starts = F.pad(input_ids[:, :-1] == eos_token_id, (1, 0), value=False)
    positions = torch.arange(input_ids.size(1), device=input_ids.device)
    offsets = torch.where(starts, positions, 0).cummax(dim=1).values
    return starts.cumsum(dim=1), positions - offsets


def mask_cross_document_targets(
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    eos_token_id: int = 0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """仅屏蔽从 EOS 预测下一篇首字的目标，保留正文对 EOS 的预测。"""
    if targets.shape != input_ids.shape:
        raise ValueError("targets 的形状必须与 input_ids 一致")
    return targets.masked_fill(input_ids == eos_token_id, ignore_index)


def build_document_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """返回 [B, 1, T, T]，True 表示同篇且不晚于查询位置。"""
    if doc_ids.ndim != 2 or doc_ids.numel() == 0:
        raise ValueError("doc_ids 必须是非空的 [batch, seq_len] 张量")
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    return same_doc.tril_().unsqueeze(1)


def compute_z_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> tuple[torch.Tensor, int]:
    """只对有效目标在 FP32 下计算未加权的 log(Z)²。"""
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction 必须是 mean 或 sum")
    if logits.shape[:-1] != targets.shape:
        raise ValueError("targets 的形状必须与 logits 的非词表维度一致")
    valid = targets != ignore_index
    count = int(valid.sum().item())
    if not count:
        return logits.float().sum() * 0.0, 0
    scores = logits if count == targets.numel() else logits[valid]
    squared = torch.logsumexp(scores.float(), dim=-1).pow(2)
    return (squared.mean() if reduction == "mean" else squared.sum()), count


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


def _validate_backend(backend: str) -> None:
    if backend not in ("auto", "flex", "sdpa_4d", "manual"):
        raise ValueError(f"未知 doc_mask_backend：{backend!r}")


def _check_flex(device: torch.device, seq_len: int, dropout: float) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("FlexAttention 需要 CUDA")
    if dropout != 0.0:
        raise RuntimeError("FlexAttention 要求 attention dropout 为 0")
    # 旧版内核可能在尾块越界，不能靠捕获异常恢复 CUDA 上下文。
    major, minor = torch.__version__.split(".")[:2]
    if (int(major), int(minor)) < (2, 6) and seq_len % 128:
        raise RuntimeError("旧版 FlexAttention 要求 seq_len 是 128 的倍数")


def _document_block_mask(doc_ids: torch.Tensor) -> Any:
    batch, length = doc_ids.shape

    def allowed(b, h, i, j):
        return (j <= i) & (doc_ids[b, i] == doc_ids[b, j])

    try:
        from torch.nn.attention.flex_attention import create_block_mask

        return create_block_mask(
            allowed, B=batch, H=None, Q_LEN=length, KV_LEN=length, device=doc_ids.device
        )
    except Exception as exc:
        raise RuntimeError(f"FlexAttention 构建 BlockMask 失败：{exc}") from exc


@cache
def _compiled_flex() -> Any:
    """仅缓存编译入口，掩码始终由当前 batch 提供。"""
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, fullgraph=True)


def _flex_attention(q, k, v, block_mask):
    try:
        if torch.compiler.is_compiling():
            from torch.nn.attention.flex_attention import flex_attention

            return flex_attention(q, k, v, block_mask=block_mask)
        return _compiled_flex()(q, k, v, block_mask=block_mask)
    except Exception as exc:
        raise RuntimeError(f"FlexAttention 不支持当前环境或形状：{exc}") from exc


def probe_flex_attention_support(
    model: ModernLLM,
    batch_size: int,
    seq_len: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[bool, str]:
    """用独立 Q/K/V 探测真实 GQA 形状的编译前后向，不读写模型梯度。"""
    try:
        device = torch.device(device)
        attn = model.layers[0].self_attn
        _check_flex(device, seq_len, attn.attn_dropout_p)
        if batch_size < 1 or not 1 <= seq_len <= attn.max_seq_len:
            return False, "batch_size 或 seq_len 超出模型范围"
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return False, f"不支持的 FlexAttention dtype：{dtype}"

        generator = torch.Generator(device=device).manual_seed(0)

        def sample(heads):
            return torch.randn(
                batch_size, seq_len, heads, attn.head_dim,
                dtype=dtype, device=device, generator=generator,
            ).transpose(1, 2)

        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autocast("cuda", enabled=False),
        ):
            q = sample(attn.num_heads).requires_grad_()
            k = sample(attn.num_key_value_heads).requires_grad_()
            v = sample(attn.num_key_value_heads).requires_grad_()
            upstream = sample(attn.num_heads)
            rows = torch.arange(batch_size, device=device)[:, None]
            cols = torch.arange(seq_len, device=device)
            docs = (cols + rows) // max(1, seq_len // 3)
            mask = build_document_causal_mask(docs)
            block = _document_block_mask(docs)

            def run(flex):
                keys = repeat_kv(k, attn.num_key_value_groups)
                values = repeat_kv(v, attn.num_key_value_groups)
                if flex:
                    out = _flex_attention(q, keys, values, block)
                else:
                    out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
                return out.detach(), *torch.autograd.grad(out, (q, k, v), upstream)

            reference = run(False)
            actual = run(True)
            tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 4e-2}[dtype]
            for result, expected in zip(actual, reference, strict=True):
                if not torch.isfinite(result).all():
                    return False, "FlexAttention 输出或梯度非有限"
                torch.testing.assert_close(result, expected, atol=tol, rtol=tol)
        return True, "FlexAttention 编译前向与反向均通过 SDPA 数值核验"
    except Exception as exc:  # noqa: BLE001 - 编译器及设备后端可能抛出各自的异常类型
        return False, f"FlexAttention 探针失败：{type(exc).__name__}: {exc}"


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
        *,
        attention_mask: torch.Tensor | None = None,
        block_mask: Any = None,
        doc_mask_backend: str = "auto",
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

        use_sdpa = self.use_sdpa if use_sdpa is None else use_sdpa
        if doc_mask_backend != "auto":
            _validate_backend(doc_mask_backend)
        if attention_mask is not None:
            if (
                attention_mask.shape != (batch, 1, seq_len, seq_len)
                or attention_mask.dtype != torch.bool
            ):
                raise ValueError("attention_mask 必须是 [B, 1, T, T] 布尔张量")
            use_sdpa = doc_mask_backend != "manual"
        if block_mask is not None or doc_mask_backend == "flex":
            _check_flex(q.device, seq_len, self.attn_dropout_p)
            if return_attn_weights:
                raise RuntimeError("FlexAttention 不支持返回注意力权重")
            if getattr(block_mask, "shape", ()) != (batch, 1, seq_len, seq_len):
                raise RuntimeError("FlexAttention 需要当前 batch 的 [B, 1, T, T] BlockMask")
            if attention_mask is not None or doc_mask_backend not in ("auto", "flex"):
                raise ValueError("block_mask 与稠密注意力掩码或后端冲突")
            # autocast 下 QK-Norm 的 FP32 权重可能提升 Q/K 精度，Flex 要求三者一致。
            context = _flex_attention(q.to(v.dtype), k.to(v.dtype), v, block_mask)
        elif use_sdpa and not return_attn_weights:
            context = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_mask,
                dropout_p=self.attn_dropout_p if self.training else 0.0,
                is_causal=attention_mask is None,
            )
        else:
            context, attn_weights = scaled_dot_product_attention_manual(
                q,
                k,
                v,
                causal_mask=(
                    self.causal_mask[:seq_len, :seq_len]
                    if attention_mask is None
                    else attention_mask
                ),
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
        *,
        attention_mask: torch.Tensor | None = None,
        block_mask: Any = None,
        doc_mask_backend: str = "auto",
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            use_sdpa=use_sdpa,
            attention_mask=attention_mask,
            block_mask=block_mask,
            doc_mask_backend=doc_mask_backend,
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
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        block_mask: Any = None,
        doc_mask_backend: str = "auto",
        z_loss_weight: float = 0.0,
        loss_reduction: str = "mean",
        return_loss_stats: bool = False,
    ) -> LMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids 应为形状 [batch, seq_len] 的二维张量")
        seq_len = input_ids.size(1)
        if not 1 <= seq_len <= self.config.max_seq_len:
            raise ValueError(f"seq_len 必须在 [1, {self.config.max_seq_len}] 内，收到 {seq_len}")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets 的形状必须与 input_ids 一致")

        if (
            type(z_loss_weight) not in (int, float)
            or not math.isfinite(z_loss_weight)
            or z_loss_weight < 0
        ):
            raise ValueError("z_loss_weight 必须是有限非负数")
        if loss_reduction not in ("mean", "sum"):
            raise ValueError("loss_reduction 必须是 mean 或 sum")
        _validate_backend(doc_mask_backend)
        if doc_ids is not None and doc_ids.shape != input_ids.shape:
            raise ValueError("doc_ids 的形状必须与 input_ids 一致")
        if position_ids is None:
            position_embeddings = self.freqs_cos[:seq_len], self.freqs_sin[:seq_len]
        else:
            if position_ids.shape != input_ids.shape or position_ids.dtype not in (
                torch.int32, torch.int64
            ):
                raise ValueError("position_ids 必须是与 input_ids 形状一致的整数索引")
            if ((position_ids < 0) | (position_ids >= self.config.max_seq_len)).any():
                raise ValueError("position_ids 必须在 [0, max_seq_len) 内")
            position_embeddings = self.freqs_cos[position_ids], self.freqs_sin[position_ids]

        attention_mask = None
        if block_mask is not None and doc_mask_backend not in ("auto", "flex"):
            raise ValueError("block_mask 仅适用于 auto 或 flex")
        if doc_mask_backend == "flex" or block_mask is not None:
            _check_flex(input_ids.device, seq_len, self.layers[0].self_attn.attn_dropout_p)
            if block_mask is None:
                if doc_ids is None:
                    raise RuntimeError("FlexAttention 需要 doc_ids 或 block_mask")
                block_mask = _document_block_mask(doc_ids)
        elif doc_ids is not None:
            attention_mask = build_document_causal_mask(doc_ids)

        hidden = self.emb_dropout(self.embed_tokens(input_ids))
        for layer in self.layers:
            hidden = layer(
                hidden,
                position_embeddings,
                use_sdpa=use_sdpa,
                attention_mask=attention_mask,
                block_mask=block_mask,
                doc_mask_backend=doc_mask_backend,
            )
        logits = self.lm_head(self.norm(hidden))
        if targets is None:
            return LMOutput(logits=logits)

        if z_loss_weight == 0.0 and loss_reduction == "mean" and not return_loss_stats:
            # 默认路径不把计数拉回 CPU，避免 .item() 同步设备或中断编译。
            # 仅在整批忽略时给 CE 一个合法类别，随后将标量和梯度一并置零。
            empty = (targets != ignore_index).sum() == 0
            if self.config.vocab_size == 1 and ignore_index == 0:
                # 唯一合法类别也被忽略，sum 在空集上直接给出可反传的零。
                loss = F.cross_entropy(
                    logits.float().reshape(-1, 1), targets.reshape(-1),
                    ignore_index=ignore_index, reduction="sum",
                )
                return LMOutput(logits=logits, loss=loss)
            safe_targets = targets.masked_fill(empty, 0 if ignore_index != 0 else 1)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                safe_targets.reshape(-1),
                ignore_index=ignore_index,
            )
            return LMOutput(logits=logits, loss=loss.masked_fill(empty, 0.0))

        z_loss_raw = None
        if z_loss_weight > 0:
            z_loss_raw, valid_tokens = compute_z_loss(logits, targets, ignore_index, loss_reduction)
        else:
            valid_tokens = int((targets != ignore_index).sum().item())
        if valid_tokens == 0:
            ce_loss = z_loss_raw if z_loss_raw is not None else logits.float().sum() * 0.0
        else:
            # 数据加载器已将目标错开一位。
            ce_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
                reduction=loss_reduction,
            )
        loss = ce_loss if z_loss_raw is None else ce_loss + z_loss_weight * z_loss_raw
        return LMOutput(
            logits=logits,
            loss=loss,
            ce_loss=ce_loss,
            z_loss_raw=z_loss_raw,
            valid_tokens=valid_tokens,
            max_logit=logits.detach().abs().max().item(),
        )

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
