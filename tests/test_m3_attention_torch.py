"""M3 停靠点 1：验证手写注意力的因果性、数值与可学习性。"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_lab.model import CausalSelfAttention, ModelConfig, scaled_dot_product_attention_manual


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


@pytest.fixture(params=["tiny_15m", "base_64m"])
def config(request):
    return ModelConfig.from_yaml(
        Path(__file__).parents[1] / "configs/model" / f"{request.param}.yaml"
    )


@pytest.fixture
def small_config():
    return ModelConfig(hidden_size=16, num_attention_heads=2, max_seq_len=8)


@torch.no_grad()
def test_changing_any_suffix_cannot_affect_the_prefix(config):
    layer = CausalSelfAttention(config).eval()
    x = torch.randn(2, 7, config.hidden_size)
    original = layer(x)
    for start in range(1, x.size(1)):
        changed = x.clone()
        changed[:, start:] += 1e4
        assert (layer(changed)[:, :start] - original[:, :start]).abs().max().item() == 0.0


def test_prefix_loss_has_no_gradient_on_future_tokens(config):
    layer = CausalSelfAttention(config)
    x = torch.randn(2, 7, config.hidden_size, requires_grad=True)
    layer(x)[:, :4].square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[:, :4].count_nonzero() > 0
    assert x.grad[:, 4:].count_nonzero() == 0


@torch.no_grad()
def test_manual_attention_and_full_layer_match_causal_sdpa(config):
    layer = CausalSelfAttention(config).eval()
    for length in (1, 5, 13):
        x = torch.randn(2, length, config.hidden_size, dtype=torch.float32)
        shape = (2, length, config.num_attention_heads, config.head_dim)
        q, k, v = (
            proj(x).reshape(shape).transpose(1, 2)
            for proj in (layer.q_proj, layer.k_proj, layer.v_proj)
        )
        reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        manual, _ = scaled_dot_product_attention_manual(
            q, k, v, layer.causal_mask[:length, :length]
        )
        assert (manual - reference).abs().max().item() < 1e-5

        expected = layer.o_proj(reference.transpose(1, 2).reshape_as(x))
        output, weights = layer(x, return_attn_weights=True)
        assert output.shape == x.shape
        assert torch.equal(output, layer(x))
        assert (output - expected).abs().max().item() < 1e-5
        assert weights.shape == (2, config.num_attention_heads, length, length)
        assert weights.triu(1).count_nonzero() == 0
        assert (weights.sum(dim=-1) - 1).abs().max().item() < 1e-6
        assert (weights[:, :, 0, 0] == 1).all()


@pytest.mark.parametrize("causal", [False, True])
def test_manual_attention_with_different_query_and_key_lengths(causal):
    q = torch.randn(2, 3, 4, 8)
    k, v = torch.randn(2, 2, 3, 7, 8)
    mask = torch.ones(4, 7, dtype=torch.bool).tril() if causal else None
    output, weights = scaled_dot_product_attention_manual(q, k, v, mask)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert weights.shape == (2, 3, 4, 7)
    assert (output - expected).abs().max().item() < 1e-5


def test_manual_attention_rejects_invalid_inputs():
    q, k, v = torch.randn(3, 2, 3, 4, 8)
    for inputs in (
        (q[0], k, v),
        (q, k[:1], v),
        (q, k, v[:, :1]),
        (q, k[..., :-1], v),
        (q[..., :0], k[..., :0], v[..., :0]),
        (q, k, v[:, :, :-1]),
        (q[:, :, :0], k, v),
        (q, k[:, :, :0], v[:, :, :0]),
        (q, k, v, torch.ones(4, 4)),
    ):
        with pytest.raises(ValueError):
            scaled_dot_product_attention_manual(*inputs)


@pytest.mark.parametrize("bias", [False, True])
def test_projections_initialization_and_nonpersistent_mask(config, bias):
    layer = CausalSelfAttention(replace(config, attention_bias=bias, initializer_range=0.07))
    width = config.hidden_size
    assert sum(p.numel() for p in layer.parameters()) == 4 * (width**2 + (width if bias else 0))
    for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj):
        assert isinstance(proj, nn.Linear)
        assert proj.weight.shape == (width, width)
        assert proj.weight.std().item() == pytest.approx(0.07, rel=0.03)
        if bias:
            assert proj.bias.count_nonzero() == 0
        else:
            assert proj.bias is None
    mask = dict(layer.named_buffers())["causal_mask"]
    assert mask.dtype == torch.bool
    assert mask.shape == (config.max_seq_len, config.max_seq_len)
    assert torch.equal(mask, torch.ones_like(mask).tril())
    assert "causal_mask" not in layer.state_dict()


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((2, 16), "hidden_states"),
        ((2, 0, 16), "seq_len"),
        ((2, 9, 16), "seq_len"),
        ((2, 4, 15), "hidden_size"),
    ],
)
def test_invalid_hidden_states(small_config, shape, message):
    with pytest.raises(ValueError, match=message):
        CausalSelfAttention(small_config)(torch.randn(shape))


@torch.no_grad()
def test_zero_dropout_matches_between_train_and_eval(small_config):
    layer = CausalSelfAttention(replace(small_config, dropout=0.0))
    x = torch.randn(2, 8, small_config.hidden_size)
    train_output, train_weights = layer.train()(x, return_attn_weights=True)
    eval_output, eval_weights = layer.eval()(x, return_attn_weights=True)
    assert torch.equal(train_output, eval_output)
    assert torch.equal(train_weights, eval_weights)


@torch.no_grad()
def test_dropout_on_attention_and_output_preserves_clean_weights(small_config):
    config = replace(small_config, dropout=0.5, num_attention_heads=1, num_key_value_heads=1)
    layer = CausalSelfAttention(config).eval()
    x = torch.randn(4, 8, config.hidden_size)
    clean, probabilities = layer(x, return_attn_weights=True)
    assert torch.equal(clean, layer(x))
    assert torch.equal(clean, layer.o_proj(probabilities[:, 0] @ layer.v_proj(x)))

    # 恢复同一随机状态，按顺序重放权重丢弃和输出丢弃。
    with torch.random.fork_rng(devices=[]):
        output, weights = layer.train()(x, return_attn_weights=True)
    dropped = F.dropout(probabilities, p=config.dropout)
    expected = F.dropout(layer.o_proj(dropped[:, 0] @ layer.v_proj(x)), p=config.dropout)
    assert torch.equal(output, expected)
    assert torch.equal(weights, probabilities)
    assert not torch.equal(output, clean)


@torch.no_grad()
def test_bfloat16_forward_is_finite(small_config):
    layer = CausalSelfAttention(small_config).bfloat16().eval()
    x = torch.randn(2, 8, small_config.hidden_size, dtype=torch.bfloat16)
    output, weights = layer(x, return_attn_weights=True)
    for tensor in (output, weights):
        assert tensor.dtype == x.dtype
        assert torch.isfinite(tensor).all()


def test_learn_prefix_means_in_50_steps(small_config):
    layer = CausalSelfAttention(small_config)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.03)
    x = torch.randn(4, 8, small_config.hidden_size)
    target = x.cumsum(dim=1) / torch.arange(1, 9).view(1, 8, 1)
    for step in range(50):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(layer(x), target)
        loss.backward()
        if step == 0:
            initial_loss = loss.item()
            for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj):
                grad = proj.weight.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.count_nonzero() > 0
        optimizer.step()
    with torch.no_grad():
        final_loss = F.mse_loss(layer(x), target).item()
    assert final_loss < 0.2 * initial_loss
