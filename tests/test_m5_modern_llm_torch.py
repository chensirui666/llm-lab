"""M5 停靠点 1：现代模型的零件数值、双路径、整网因果性与可学习性。"""

import math
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_lab.model import (
    ClassicFFN,
    LMOutput,
    ModelConfig,
    ModernAttention,
    ModernBlock,
    ModernLLM,
    RMSNorm,
    SwiGLU,
    apply_rotary_pos_emb,
    precompute_rope_freqs,
    repeat_kv,
    rotate_half,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs/model"


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


@pytest.fixture
def small_config():
    return ModelConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=80,
        max_seq_len=8,
    )


@pytest.fixture(params=["tiny_15m", "base_64m"])
def config(request):
    return ModelConfig.from_yaml(CONFIG_DIR / f"{request.param}.yaml")


@torch.no_grad()
def test_rms_norm_scales_without_centering_or_bias():
    norm = RMSNorm(2, eps=0.5)
    assert list(dict(norm.named_parameters())) == ["weight"]
    assert torch.equal(norm.weight, torch.ones(2))
    norm.weight.copy_(torch.tensor([2.0, 0.5]))
    x = torch.tensor([[3.0, -4.0], [0.0, 0.0]])
    expected = torch.tensor([[6.0, -2.0], [0.0, 0.0]]) / math.sqrt(13)
    torch.testing.assert_close(norm(x), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_uses_float32_before_squaring(dtype):
    norm = RMSNorm(4).to(dtype)
    x = torch.tensor([[60000, -5000, 333, 1], [1, 2, 3, 4]], dtype=dtype)
    expected = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    actual = norm(x)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected.to(dtype))


def test_rope_pairs_first_and_second_halves_and_preserves_relative_positions():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert rotate_half(x).tolist() == [-3.0, -4.0, 1.0, 2.0]
    cos, sin = precompute_rope_freqs(4, 12, rope_theta=1_000_000.0)
    assert cos.shape == sin.shape == (12, 4)
    assert cos.dtype == sin.dtype == torch.float32
    angles = torch.arange(12)[:, None] * torch.tensor([1.0, 0.001, 1.0, 0.001])
    torch.testing.assert_close(cos, angles.cos())
    torch.testing.assert_close(sin, angles.sin())

    q = (x / 4).expand(1, 1, 12, 4)
    k = (x.flip(0) / 4).expand_as(q)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
    torch.testing.assert_close(q_rot, q * cos + rotate_half(q) * sin)
    torch.testing.assert_close(k_rot, k * cos + rotate_half(k) * sin)
    scores = (q_rot @ k_rot.transpose(-1, -2))[0, 0]
    m, n, shift = 5, 2, 6
    assert abs((scores[m, n] - scores[m + shift, n + shift]).item()) < 1e-6
    assert abs((scores[m, n] - scores[m, m]).item()) > 1e-3


def test_rope_rejects_invalid_dimensions_and_unsupported_scaling(small_config):
    for dim, length, theta in [(3, 8, 10), (0, 8, 10), (4, 0, 10), (4, 8, 0), (4, 8, math.inf)]:
        with pytest.raises(ValueError):
            precompute_rope_freqs(dim, length, rope_theta=theta)
    with pytest.raises(ValueError):
        rotate_half(torch.ones(2, 3))
    with pytest.raises(ValueError):
        ModernLLM(replace(small_config, hidden_size=12))
    with pytest.raises(NotImplementedError):
        precompute_rope_freqs(4, 8, rope_scaling={})


def test_repeat_kv_keeps_each_group_contiguous():
    x = torch.arange(48).view(2, 2, 3, 4)
    assert repeat_kv(x, 1) is x
    for copies in (2, 3):
        assert torch.equal(repeat_kv(x, copies), x.repeat_interleave(copies, dim=1))
    with pytest.raises(ValueError):
        repeat_kv(x, 0)


@torch.no_grad()
def test_swiglu_gate_and_equal_parameter_budget():
    config = ModelConfig.from_yaml(CONFIG_DIR / "tiny_15m.yaml")
    mlp = SwiGLU(config)
    classic = ClassicFFN(replace(config, intermediate_size=1536))
    for layer in (mlp, classic):
        assert sum(p.numel() for p in layer.parameters()) == 1_179_648
        assert all(p.ndim == 2 for p in layer.parameters())
    x = torch.randn(2, 5, config.hidden_size)
    expected = mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    torch.testing.assert_close(mlp(x), expected)


@pytest.mark.parametrize("use_qk_norm", [True, False])
@torch.no_grad()
def test_gqa_sdpa_matches_manual_and_returns_causal_weights(config, use_qk_norm):
    attn = ModernAttention(replace(config, use_qk_norm=use_qk_norm)).eval()
    width = config.hidden_size
    kv_width = config.num_key_value_heads * config.head_dim
    assert attn.q_proj.weight.shape == attn.o_proj.weight.shape == (width, width)
    assert attn.k_proj.weight.shape == attn.v_proj.weight.shape == (kv_width, width)
    assert sum(isinstance(m, RMSNorm) for m in attn.modules()) == (2 if use_qk_norm else 0)
    mask = dict(attn.named_buffers())["causal_mask"]
    assert mask.shape == (config.max_seq_len, config.max_seq_len)
    assert mask.dtype == torch.bool and torch.equal(mask, torch.ones_like(mask).tril())
    assert "causal_mask" not in attn.state_dict()

    x = torch.randn(2, 13, width)
    pos = precompute_rope_freqs(config.head_dim, x.size(1), rope_theta=config.rope_theta)
    # 同时确认实际调用了两条路径，防止拿同一个实现与自身比较。
    with patch.object(
        F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
    ) as sdpa:
        fused = attn(x, pos)
        sdpa.assert_called_once()
        manual = attn(x, pos, use_sdpa=False)
        observed, weights = attn(x, pos, return_attn_weights=True)
        sdpa.assert_called_once()
    assert fused.shape == manual.shape == x.shape
    assert (fused - manual).abs().max().item() < 1e-5
    torch.testing.assert_close(observed, manual)
    assert weights.shape == (2, config.num_attention_heads, 13, 13)
    assert weights.triu(1).count_nonzero() == 0
    assert (weights.sum(-1) - 1).abs().max().item() < 1e-6


@torch.no_grad()
def test_per_head_qk_norm_precedes_rope_and_values_are_unrotated(small_config):
    attn = ModernAttention(small_config).eval()
    d = small_config.head_dim
    # 初始全 1 权重几乎与旋转可交换，改为各维不同才能检出顺序颠倒。
    attn.q_norm.weight.copy_(torch.linspace(0.2, 1.8, d))
    attn.k_norm.weight.copy_(torch.linspace(1.5, 0.5, d))
    x = torch.randn(2, 5, small_config.hidden_size)
    cos, sin = precompute_rope_freqs(d, 5)
    pos = (torch.stack([cos, cos.flip(0)]), torch.stack([sin, sin.flip(0)]))
    actual, weights = attn(x, pos, return_attn_weights=True)

    q = attn.q_norm(attn.q_proj(x).view(2, 5, 4, d)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(x).view(2, 5, 2, d)).transpose(1, 2)
    v = attn.v_proj(x).view(2, 5, 2, d).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *pos)
    scores = q @ k.repeat_interleave(2, dim=1).transpose(-1, -2) / math.sqrt(d)
    future = torch.ones(5, 5, dtype=torch.bool).triu(1)
    expected = scores.masked_fill(future, -math.inf).softmax(-1)
    torch.testing.assert_close(weights, expected)
    context = expected @ v.repeat_interleave(2, dim=1)
    torch.testing.assert_close(actual, attn.o_proj(context.transpose(1, 2).reshape_as(x)))


@torch.no_grad()
def test_pre_norm_block_respects_bias_and_dropout(small_config):
    config = replace(small_config, attention_bias=True, mlp_bias=True, dropout=0.25)
    block = ModernBlock(config).eval()
    assert block.self_attn.resid_dropout.p == block.mlp.resid_dropout.p == config.dropout
    assert all(m.bias is not None for m in block.modules() if isinstance(m, nn.Linear))
    x = torch.randn(2, 5, config.hidden_size)
    pos = precompute_rope_freqs(config.head_dim, x.size(1))
    residual = x + block.self_attn(block.input_layernorm(x), pos)
    expected = residual + block.mlp(block.post_attention_layernorm(residual))
    torch.testing.assert_close(block(x, pos), expected)


@torch.no_grad()
def test_changing_any_suffix_cannot_affect_prefix_logits(config):
    model = ModernLLM(config).eval()
    x = torch.randint(config.vocab_size, (2, 7))
    original = model(x)
    assert isinstance(original, LMOutput)
    assert original.loss is None
    assert original.logits.shape == (*x.shape, config.vocab_size)
    for k in range(1, x.size(1)):
        changed = x.clone()
        changed[:, k:] = (x[:, k:] + 1) % config.vocab_size
        diff = model(changed).logits - original.logits
        assert diff[:, :k].abs().max().item() == 0.0
        assert diff[:, k:].count_nonzero() > 0


def test_prefix_loss_has_no_gradient_on_future_embeddings_or_layers(config):
    model = ModernLLM(config).eval()
    tokens = torch.randint(config.vocab_size, (2, 8))
    k = 3
    # 共享权重也接收输出端梯度，按位置检查要保留嵌入输出和每层残差流。
    activations = []

    def retain_output(module, inputs, output):
        output.retain_grad()
        activations.append(output)

    with ExitStack() as hooks:
        for module in (model.embed_tokens, *model.layers):
            hooks.enter_context(module.register_forward_hook(retain_output))
        logits = model(tokens[:, :-1]).logits
    loss = F.cross_entropy(logits[:, : k + 1].transpose(1, 2), tokens[:, 1 : k + 2])
    loss.backward()
    assert len(activations) == config.num_hidden_layers + 1
    for i, hidden in enumerate(activations):
        grad = hidden.grad
        assert grad is not None and torch.isfinite(grad).all(), i
        assert (grad[:, : k + 1].abs().sum(-1) > 0).all(), i
        assert grad[:, k + 1 :].abs().max().item() == 0.0, i
    for name, param in model.layers.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.count_nonzero() > 0, name


@pytest.mark.parametrize("tie", [True, False])
def test_exact_parameter_count_and_weight_sharing(config, tie):
    model = ModernLLM(replace(config, tie_word_embeddings=tie))
    expected = {"tiny_15m": 14_161_536, "base_64m": 61_356_288}[config.name]
    table_size = config.vocab_size * config.hidden_size
    if not tie:
        expected += table_size
    assert (model.lm_head.weight is model.embed_tokens.weight) == tie
    assert model.num_parameters() == sum(p.numel() for p in model.parameters()) == expected
    model.embed_tokens.weight.requires_grad_(False)
    assert model.num_parameters(trainable_only=True) == expected - table_size


@torch.no_grad()
def test_tiny_initialization_rope_buffers_and_initial_loss():
    config = ModelConfig.from_yaml(CONFIG_DIR / "tiny_15m.yaml")
    model = ModernLLM(config).eval()
    buffers = dict(model.named_buffers())
    for name in ("freqs_cos", "freqs_sin"):
        assert buffers[name].shape == (config.max_seq_len, config.head_dim)
        assert name not in model.state_dict()

    residuals = {
        projection
        for layer in model.layers
        for projection in (layer.self_attn.o_proj, layer.mlp.down_proj)
    }
    resid_std = config.initializer_range / math.sqrt(2 * config.num_hidden_layers)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = resid_std if module in residuals else config.initializer_range
            assert module.weight.std().item() == pytest.approx(std, rel=0.03), name
        if isinstance(module, nn.Linear):
            assert module.bias is None, name
        if isinstance(module, RMSNorm):
            assert module.eps == config.rms_norm_eps
            assert (module.weight == 1).all(), name

    tokens = torch.randint(config.vocab_size, (8, 65))
    loss = model(tokens[:, :-1], tokens[:, 1:]).loss
    assert loss.item() == pytest.approx(math.log(12_288), abs=0.15)


@torch.no_grad()
def test_loss_uses_pre_shifted_targets_and_ignores_masked_positions(small_config):
    model = ModernLLM(small_config, use_sdpa=False).eval()
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    targets = torch.tensor([[2, -100, 4], [-100, 6, 7]])
    output = model(x, targets)
    valid = targets != -100
    expected = F.cross_entropy(output.logits[valid], targets[valid])
    torch.testing.assert_close(output.loss, expected, rtol=0, atol=1e-6)
    custom = model(x, targets.masked_fill(~valid, -1), ignore_index=-1, use_sdpa=True)
    torch.testing.assert_close(custom.loss, expected, rtol=0, atol=1e-6)


def test_forward_rejects_invalid_shapes(small_config):
    model = ModernLLM(small_config)
    x = torch.zeros(2, small_config.max_seq_len + 1, dtype=torch.long)
    with pytest.raises(ValueError, match="input_ids"):
        model(x[0])
    with pytest.raises(ValueError, match="seq_len"):
        model(x[:, :0])
    with pytest.raises(ValueError, match="seq_len"):
        model(x)
    with pytest.raises(ValueError, match="targets"):
        model(x[:, :3], x[:, :2])
    with pytest.raises(ValueError, match="position_embeddings"):
        model.layers[0].self_attn(model.embed_tokens(x[:, :3]), (model.freqs_cos, model.freqs_sin))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_sdpa", [True, False])
@torch.no_grad()
def test_half_precision_forward_is_finite(small_config, dtype, use_sdpa):
    model = ModernLLM(small_config).to(dtype).eval()
    tokens = torch.randint(small_config.vocab_size, (2, 9))
    output = model(tokens[:, :-1], tokens[:, 1:], use_sdpa=use_sdpa)
    assert output.logits.dtype == dtype
    assert output.loss.dtype == torch.float32
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.loss)


@pytest.fixture
def transition_model(small_config):
    config = replace(
        small_config,
        vocab_size=4,
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=False,
    )
    model = ModernLLM(config).eval()
    # 只保留残差直通路径，令每个 token 的前两名候选固定为 +1、+2。
    with torch.no_grad():
        model.layers[0].self_attn.o_proj.weight.zero_()
        model.layers[0].mlp.down_proj.weight.zero_()
        model.embed_tokens.weight.copy_(torch.eye(4))
        scores = torch.tensor([[0, 3, 2, 1], [1, 0, 3, 2], [2, 1, 0, 3], [3, 2, 1, 0]])
        model.lm_head.weight.copy_(scores.T)
    return model


def test_generate_greedy_and_batched_eos(transition_model):
    prompt = torch.tensor([[0, 2], [1, 0]])
    original = prompt.clone()
    assert torch.equal(transition_model.generate(prompt, 0), original)
    result = transition_model.generate(prompt, 5, temperature=0, eos_token_id=3)
    assert result.tolist() == [[0, 2, 3, 3, 3], [1, 0, 1, 2, 3]]
    assert torch.equal(prompt, original)


def test_generate_top_k_maps_candidates_back_to_token_ids(transition_model):
    prompt = torch.zeros((32, 1), dtype=torch.long)
    result = transition_model.generate(prompt, 4, temperature=2.0, top_k=2)
    assert set(result.diff(dim=1).remainder(4).flatten().tolist()) == {1, 2}
    assert transition_model.generate(prompt, 1, top_k=5).shape == (32, 2)


@pytest.mark.parametrize("prompt_len", [6, 10])
def test_generate_slides_over_the_most_recent_window(small_config, prompt_len):
    model = ModernLLM(small_config).eval()
    prompt = torch.arange(prompt_len).unsqueeze(0)
    windows = []

    def record_window(module, inputs):
        windows.append(inputs[0].clone())

    with model.register_forward_pre_hook(record_window):
        result = model.generate(prompt, 5, temperature=0.0)
    assert result.shape == (1, prompt_len + 5)
    assert torch.equal(result[:, :prompt_len], prompt)
    assert len(windows) == 5
    for end, window in enumerate(windows, start=prompt_len):
        start = max(0, end - small_config.max_seq_len)
        assert torch.equal(window, result[:, start:end])


@pytest.mark.parametrize(
    ("name", "value"),
    [("max_new_tokens", -1), ("temperature", math.nan), ("top_k", 0), ("eos_token_id", 32)],
)
def test_generate_rejects_invalid_arguments(small_config, name, value):
    model = ModernLLM(small_config)
    with pytest.raises(ValueError, match=name):
        model.generate(torch.tensor([[1]]), **{"max_new_tokens": 1, name: value})


def test_overfit_one_batch_in_25_steps(small_config):
    model = ModernLLM(small_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    tokens = torch.arange(1, 19).view(2, 9)
    x, y = tokens[:, :-1], tokens[:, 1:]
    for step in range(25):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x, y).loss
        assert torch.isfinite(loss)
        loss.backward()
        if step == 0:
            initial_loss = loss.item()
            for name, param in model.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
                assert param.grad.count_nonzero() > 0, name
        optimizer.step()
    with torch.no_grad():
        final_loss = model(x, y).loss.item()
    assert final_loss < 0.3 * initial_loss
