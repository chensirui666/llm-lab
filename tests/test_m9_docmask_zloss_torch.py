"""M9 停靠点 1：文档隔离、有效目标归一化、Z-Loss 与 M5/M6 兼容性。"""

import math
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from llm_lab.model import (
    LMOutput,
    ModelConfig,
    ModernLLM,
    build_document_causal_mask,
    compute_document_ids_and_positions,
    compute_z_loss,
    export_to_hf_qwen3,
    mask_cross_document_targets,
    probe_flex_attention_support,
)


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        config = ModelConfig(
            vocab_size=32,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            intermediate_size=64,
            max_seq_len=32,
            dropout=0.0,
        )
        yield ModernLLM(config).eval()


def test_document_boundaries_positions_and_causal_mask():
    x = torch.tensor([[1, 2, 0, 0, 3, 4], [0, 2, 3, 0, 4, 0], [1, 2, 3, 4, 5, 6]])
    docs, positions = compute_document_ids_and_positions(x)
    assert docs.tolist() == [[0, 0, 0, 1, 2, 2], [0, 1, 1, 1, 2, 2], [0, 0, 0, 0, 0, 0]]
    assert positions.tolist() == [[0, 1, 2, 0, 0, 1], [0, 0, 1, 2, 0, 1], [0, 1, 2, 3, 4, 5]]
    mask = build_document_causal_mask(docs)
    assert mask.shape == (3, 1, 6, 6) and mask.dtype == torch.bool
    for b, row in enumerate(docs.tolist()):
        expected = [[j <= i and row[i] == row[j] for j in range(6)] for i in range(6)]
        assert mask[b, 0].tolist() == expected
    for result in compute_document_ids_and_positions(torch.tensor([[0]])):
        assert result.tolist() == [[0]]
    docs, positions = compute_document_ids_and_positions(torch.tensor([[1, 7, 2]]), 7)
    assert docs.tolist() == [[0, 0, 1]] and positions.tolist() == [[0, 1, 0]]


@pytest.mark.parametrize("shape", [(3,), (2, 3, 1), (0, 3), (2, 0)])
def test_invalid_document_input(shape):
    with pytest.raises(ValueError, match="input_ids"):
        compute_document_ids_and_positions(torch.empty(shape, dtype=torch.long))


def test_mask_targets_keeps_eos_prediction_and_existing_ignore():
    x = torch.tensor([[1, 2, 0, 0, 3, 4, 0]])
    y = torch.tensor([[-100, 0, 0, 3, 4, 0, 9]])
    original = y.clone()
    masked = mask_cross_document_targets(x, y)
    assert masked.data_ptr() != y.data_ptr() and torch.equal(y, original)
    assert masked.tolist() == [[-100, 0, -100, -100, 4, 0, -100]]
    assert mask_cross_document_targets(x, y, 2, -1).tolist() == [[-100, -1, 0, 3, 4, 0, 9]]


@pytest.mark.parametrize("backend", ["manual", "sdpa_4d", "auto"])
def test_no_cross_document_signal_in_either_direction(model, backend):
    x = torch.tensor([[1, 2, 0, 3, 4, 5, 0]])
    docs, pos = compute_document_ids_and_positions(x)
    kwargs = {"doc_ids": docs, "position_ids": pos, "doc_mask_backend": backend}
    embeddings = []

    def capture(module, args, output):
        embeddings.append(output)

    # 共享词表也参与输出投影，隔离性必须在各位置的输入向量上检验。
    with model.embed_tokens.register_forward_hook(capture):
        logits = model(x, **kwargs).logits
    (grad,) = torch.autograd.grad(logits[:, 3:].square().sum(), embeddings[0])
    assert grad[:, :3].abs().max().item() == 0.0
    assert grad[:, 3:].abs().max().item() > 0.0
    changed = x.clone()
    changed[:, :2] += 10
    other = model(changed, **kwargs).logits
    assert (logits[:, 3:] - other[:, 3:]).abs().max().item() == 0.0
    assert not torch.equal(logits[:, :2], other[:, :2])


def test_batched_rope_lookup(model):
    x = torch.tensor([[1, 2, 3], [1, 2, 3]])
    pos = torch.tensor([[0, 1, 2], [0, 5, 31]])
    hidden = model.embed_tokens(x)
    for layer in model.layers:
        hidden = layer(hidden, (model.freqs_cos[pos], model.freqs_sin[pos]))
    expected = model.lm_head(model.norm(hidden))
    assert not torch.equal(expected[0], expected[1])
    assert torch.equal(model(x, position_ids=pos).logits, expected)


def _forward_backward(model, x, y, **kwargs):
    model.zero_grad(set_to_none=True)
    out = model(x, y, **kwargs)
    out.loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    return {
        "logits": out.logits.detach(),
        "loss": out.loss.detach(),
        **{name: p.grad.detach().clone() for name, p in model.named_parameters()},
    }


def _check_max_error(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        error = (actual[key] - expected[key]).abs().max().item()
        assert error < 1e-5, (key, error)


def test_gqa_manual_sdpa_and_auto(model):
    x = torch.tensor([[1, 2, 0, 0, 3, 4], [0, 5, 6, 7, 0, 8]])
    docs, pos = compute_document_ids_and_positions(x)
    y = mask_cross_document_targets(x, x.roll(-1, dims=1))
    kwargs = {"doc_ids": docs, "position_ids": pos, "z_loss_weight": 1e-4}
    with patch.object(
        F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
    ) as sdpa:
        manual = _forward_backward(model, x, y, doc_mask_backend="manual", **kwargs)
        sdpa.assert_not_called()
        for backend in ("sdpa_4d", "auto"):
            sdpa.reset_mock()
            result = _forward_backward(
                model, x, y, use_sdpa=False, doc_mask_backend=backend, **kwargs
            )
            assert sdpa.call_count == len(model.layers)
            mask = sdpa.call_args.kwargs["attn_mask"]
            assert torch.equal(mask, build_document_causal_mask(docs))
            for call in sdpa.call_args_list:
                assert call.kwargs["attn_mask"] is mask and not call.kwargs["is_causal"]
            _check_max_error(result, manual)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("weight", [0.0, 1e-4])
@pytest.mark.parametrize("all_eos", [True, False])
def test_empty_microbatch_has_finite_zero_gradients(model, reduction, weight, all_eos):
    x = torch.full((2, 5), 0 if all_eos else 1, dtype=torch.long)
    y = mask_cross_document_targets(x, x) if all_eos else torch.full_like(x, -100)
    docs, pos = compute_document_ids_and_positions(x)
    out = model(
        x, y, doc_ids=docs, position_ids=pos, z_loss_weight=weight,
        loss_reduction=reduction, return_loss_stats=True,
    )
    assert out.valid_tokens == 0
    assert (out.z_loss_raw is None) == (weight == 0.0)
    for value in (out.loss, out.ce_loss, out.z_loss_raw):
        if value is not None:
            assert value.dtype == torch.float32 and value.shape == () and value.requires_grad
            assert value.item() == 0.0
    out.loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.count_nonzero().item() == 0


@pytest.mark.parametrize("ignore", [-100, 0])
def test_default_empty_mean_backward(model, ignore):
    x = torch.tensor([[1, 2, 3]])
    loss = model(x, torch.full_like(x, ignore), ignore).loss
    assert loss.item() == 0.0 and loss.dtype == torch.float32
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and p.grad.count_nonzero().item() == 0


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_z_loss_matches_analytic_value_and_gradient(reduction):
    logits = torch.tensor(
        [[[2.0, 1.0, 0.0], [1002.0, 1001.0, 1000.0], [2000.0, 0.0, 0.0]]], requires_grad=True
    )
    targets = torch.tensor([[1, 2, -100]])
    weight = 1e-4
    raw, count = compute_z_loss(logits, targets, reduction=reduction)
    assert count == 2 and raw.dtype == torch.float32
    normalizer = math.exp(2) + math.exp(1) + 1
    log_z = torch.tensor([math.log(normalizer), 1000 + math.log(normalizer)], dtype=torch.float64)
    divisor = count if reduction == "mean" else 1
    assert raw.item() == pytest.approx(log_z.square().sum().item() / divisor, rel=2e-7)
    (weight * raw).backward()
    probs = torch.tensor([math.exp(2), math.exp(1), 1], dtype=torch.float64) / normalizer
    expected = 2 * weight * log_z[:, None] * probs / divisor
    # 1000 附近的 FP32 log Z 舍入误差会随 exp(logit - log Z) 进入反向。
    torch.testing.assert_close(logits.grad[0, :2].double(), expected, atol=1e-10, rtol=4e-5)
    assert logits.grad[0, 2].count_nonzero().item() == 0


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_loss_stats_and_custom_ignore(model, reduction):
    x = torch.tensor([[1, 2, 3, 4]])
    y = torch.tensor([[2, -1, 4, 5]])
    out = model(x, y, -1, z_loss_weight=0.01, loss_reduction=reduction)
    valid = y != -1
    ce = F.cross_entropy(out.logits[valid], y[valid], reduction=reduction)
    z = out.logits[valid].logsumexp(dim=-1).square()
    z = z.sum() if reduction == "sum" else z.mean()
    torch.testing.assert_close(out.ce_loss, ce)
    torch.testing.assert_close(out.z_loss_raw, z)
    torch.testing.assert_close(out.loss, ce + 0.01 * z)
    assert out.valid_tokens == 3
    assert isinstance(out.max_logit, float)
    assert out.max_logit == out.logits.detach().abs().max().item()
    half = out.logits.detach().half().requires_grad_()
    raw, count = compute_z_loss(half, y, -1, reduction)
    assert raw.dtype == torch.float32 and count == 3
    torch.testing.assert_close(raw, compute_z_loss(half.float(), y, -1, reduction)[0])


@pytest.mark.parametrize("weight", [0.0, 1e-4])
def test_step_normalization_matches_one_large_batch(model, weight):
    x = torch.randint(1, 32, (2, 30))
    y = torch.randint(0, 32, (2, 30))
    y[0, 10:] = -100
    total = (y != -100).sum().item()
    assert total == 40
    reference = _forward_backward(model, x, y, z_loss_weight=weight)
    model.zero_grad(set_to_none=True)
    step_loss = 0.0
    for i, count in enumerate((10, 30)):
        out = model(x[i : i + 1], y[i : i + 1], z_loss_weight=weight, loss_reduction="sum")
        assert out.valid_tokens == count
        assert (out.z_loss_raw is None) == (weight == 0.0)
        (out.loss / total).backward()
        step_loss += out.loss.item() / total
    assert abs(step_loss - reference["loss"].item()) < 1e-5
    for name, p in model.named_parameters():
        assert (p.grad - reference[name]).abs().max().item() < 1e-5, name


@pytest.mark.parametrize("use_sdpa", [None, True, False])
def test_legacy_forward_and_disabled_z_are_bit_identical(model, use_sdpa):
    x = torch.tensor([[1, 2, 0, 3, 4], [0, 5, 6, 7, 8]])
    y = torch.tensor([[2, 0, 3, 4, 5], [5, -100, 7, 8, 9]])
    # 独立重放 M5/M6 的位置切片、逐层调用与已错位 CE。
    rope = model.freqs_cos[:5], model.freqs_sin[:5]
    hidden = model.emb_dropout(model.embed_tokens(x))
    for layer in model.layers:
        hidden = layer(hidden, rope, use_sdpa=use_sdpa)
    logits = model.lm_head(model.norm(hidden))
    loss = F.cross_entropy(logits.float().reshape(-1, 32), y.reshape(-1), ignore_index=-100)
    with patch.object(torch, "logsumexp", side_effect=AssertionError("Z-Loss 未关闭")):
        default = model(x, y) if use_sdpa is None else model(x, y, -100, use_sdpa)
        disabled = model(x, y, -100, use_sdpa, z_loss_weight=0.0)
        stats = model(x, y, -100, use_sdpa, return_loss_stats=True)
    for out in (LMOutput(logits, loss), default, disabled):
        assert torch.equal(out.logits, logits) and torch.equal(out.loss, loss)
        assert out.ce_loss is out.z_loss_raw is out.valid_tokens is out.max_logit is None
    assert torch.equal(stats.loss, loss) and torch.equal(stats.ce_loss, loss)
    assert stats.z_loss_raw is None and stats.valid_tokens == 9
    assert stats.max_logit == logits.detach().abs().max().item()
    assert model(x).loss is None


@pytest.mark.parametrize("tie", [True, False])
@torch.no_grad()
def test_legacy_weight_layout_and_qwen3_export(model, tie):
    model = ModernLLM(replace(model.config, tie_word_embeddings=tie)).eval()
    shapes = {"embed_tokens": (32, 32), "lm_head": (32, 32), "norm": (32,)}
    layer_shapes = {
        "input_layernorm": (32,), "post_attention_layernorm": (32,),
        "self_attn.q_proj": (32, 32), "self_attn.o_proj": (32, 32),
        "self_attn.k_proj": (16, 32), "self_attn.v_proj": (16, 32),
        "self_attn.q_norm": (8,), "self_attn.k_norm": (8,),
        "mlp.gate_proj": (64, 32), "mlp.up_proj": (64, 32), "mlp.down_proj": (32, 64),
    }
    for i in range(2):
        shapes.update({f"layers.{i}.{k}": v for k, v in layer_shapes.items()})
    x = torch.tensor([[1, 2, 0, 3, 4], [0, 5, 6, 7, 8]])
    docs, pos = compute_document_ids_and_positions(x)
    model(x, x, doc_ids=docs, position_ids=pos, z_loss_weight=0.01)
    assert {k: tuple(v.shape) for k, v in model.state_dict().items()} == {
        f"{name}.weight": shape for name, shape in shapes.items()
    }
    assert model.num_parameters() == (19_648 if tie else 20_672)
    assert (model.embed_tokens.weight is model.lm_head.weight) == tie
    hf = export_to_hf_qwen3(model)
    expected = hf(input_ids=x, use_cache=False).logits
    assert (expected - model(x).logits).abs().max().item() < 1e-5


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("z_loss_weight", -0.1), ("z_loss_weight", float("nan")),
        ("z_loss_weight", float("inf")), ("z_loss_weight", "0"),
        ("doc_mask_backend", "unknown"), ("loss_reduction", "none"),
        ("doc_ids", torch.zeros(2, 3)), ("position_ids", torch.zeros(1, 2, dtype=torch.long)),
        ("position_ids", torch.tensor([[0, -1, 2]])), ("position_ids", torch.tensor([[0, 1, 32]])),
        ("position_ids", torch.tensor([[0., 1., 2.]])),
    ],
)
def test_reject_invalid_forward_arguments(model, key, value):
    with pytest.raises(ValueError, match=key):
        model(torch.tensor([[1, 2, 3]]), **{key: value})


def test_z_rejects_invalid_reduction():
    with pytest.raises(ValueError, match="reduction"):
        compute_z_loss(torch.ones(1, 3), torch.tensor([-100]), reduction="none")


def _check_probe_preserves_model(model, batch_size, length, device):
    model.train()
    model.norm.weight.grad = torch.ones_like(model.norm.weight)
    weights = [p.detach().clone() for p in model.parameters()]
    grads = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
    supported, reason = probe_flex_attention_support(
        model, batch_size, length, device, torch.float32
    )
    assert model.training
    for p, weight, grad in zip(model.parameters(), weights, grads, strict=True):
        assert torch.equal(weight, p)
        if grad is None:
            assert p.grad is None
        else:
            assert torch.equal(grad, p.grad)
    return supported, reason


def test_cpu_probe_and_explicit_flex_failure(model):
    supported, reason = _check_probe_preserves_model(model, 1, 4, "cpu")
    assert not supported and "CUDA" in reason
    x = torch.tensor([[1, 0, 2, 3]])
    docs, _ = compute_document_ids_and_positions(x)
    with pytest.raises(RuntimeError, match="CUDA"):
        model(x, doc_ids=docs, doc_mask_backend="flex")
    with pytest.raises(RuntimeError, match="CUDA"):
        model(x, block_mask=object())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention 编译与梯度核验需要 CUDA")
def test_cuda_flex_matches_sdpa_and_shares_one_batch_mask(model):
    # 使用 base_64m 的真实头形状，保留小词表和两层以限制测试显存。
    config = replace(
        model.config, hidden_size=768, num_attention_heads=8,
        num_key_value_heads=4, max_seq_len=128,
    )
    model = ModernLLM(config).cuda()
    supported, reason = _check_probe_preserves_model(model, 2, 128, "cuda")
    if not supported:
        pytest.skip(reason)
    x = (torch.arange(256, device="cuda").reshape(2, 128) % 31) + 1
    x[0, 30::40] = 0
    x[1, 20::35] = 0
    y = mask_cross_document_targets(x, x.roll(-1, dims=1))
    docs, pos = compute_document_ids_and_positions(x)
    reference = _forward_backward(
        model, x, y, doc_ids=docs, position_ids=pos, doc_mask_backend="sdpa_4d"
    )
    blocks = []

    def capture(module, args, kwargs):
        blocks.append(kwargs["block_mask"])

    with (
        model.layers[0].register_forward_pre_hook(capture, with_kwargs=True),
        model.layers[1].register_forward_pre_hook(capture, with_kwargs=True),
    ):
        flex = _forward_backward(
            model, x, y, doc_ids=docs, position_ids=pos, doc_mask_backend="flex"
        )
        assert blocks[0] is blocks[1] and blocks[0].shape == (2, 1, 128, 128)
        external = _forward_backward(model, x, y, position_ids=pos, block_mask=blocks[0])
        assert blocks[2] is blocks[3] is blocks[0]
        model(x.flip(0), doc_ids=docs.flip(0), doc_mask_backend="flex")
        assert blocks[4] is blocks[5] and blocks[4] is not blocks[0]
    for result in (flex, external):
        for key in reference:
            torch.testing.assert_close(result[key], reference[key], rtol=1e-4, atol=1e-4)
