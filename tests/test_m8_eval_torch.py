"""M8 停靠点 2。仅用临时词表、合成验证集与微型随机权重，在沙盒外运行。"""

import json
import math
import shutil
from dataclasses import replace
from string import ascii_letters, digits
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import Qwen3ForCausalLM

from llm_lab.eval import (
    choice_item_metrics,
    evaluate_bpb,
    evaluate_choices,
    evaluate_format,
    evaluate_math,
    forward_logits,
    greedy_generate_one,
    load_eval_model,
    score_choices_batched,
    score_choices_single,
)
from llm_lab.model import GPTClassic, MinimalLM, ModelConfig, ModernLLM, export_to_hf_qwen3
from llm_lab.tokenizer import SPECIAL_TOKENS
from llm_lab.utils import detect_runtime, save_checkpoint, save_model_weights

SYMBOLS = [*SPECIAL_TOKENS, "<unk>", *ascii_letters, *digits, *" \n?:+啥问题：回答案猫鱼鸟云天空蓝色"]
VOCAB = {symbol: i for i, symbol in enumerate(SYMBOLS)}
CONFIG = ModelConfig(
    vocab_size=len(VOCAB), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, intermediate_size=128, max_seq_len=128,
)
CHOICES = [
    {
        "id": "a", "suite": "ceval", "lang": "zh", "category": "science",
        "prompt": "问题：天空啥色?\n答案：", "question_raw": "天空啥色?",
        "choices": ["蓝色", "鱼", "猫鸟", "abc"], "gold": 0,
    },
    {
        "id": "b", "suite": "arc_easy", "lang": "en", "category": "science",
        "prompt": "Question: 1+1?\nAnswer:", "question_raw": "1+1?",
        "choices": ["1", "2", "three", "four"], "gold": 1,
    },
]
FORMAT = [
    {"id": "f1", "category": "short", "prompt": "猫", "checks": [{"type": "single_line"}]},
    {"id": "f2", "category": "json", "prompt": "鱼", "checks": [{"type": "json_object"}]},
]
MATH = [
    {"id": "m1", "suite": "arithmetic_v1", "subtask": "add_sub", "prompt": "1+1?", "answer": "2"},
    {"id": "m2", "suite": "cmath", "subtask": "grade_1", "prompt": "3+5?", "answer": "8"},
]


@pytest.fixture(scope="module")
def runtime():
    return detect_runtime("cpu", "fp32")


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory):
    # 分词器采用 M1 的控制符 ID。无合并 BPE 使每个普通字符都恰好对应一个 token。
    added = [
        {
            "id": i, "content": token, "special": True, "normalized": False,
            "single_word": False, "lstrip": False, "rstrip": False,
        }
        for i, token in enumerate(SPECIAL_TOKENS)
    ]
    bpe = {"type": "BPE", "vocab": VOCAB, "unk_token": "<unk>", "merges": []}
    path = tmp_path_factory.mktemp("codec") / "tokenizer.json"
    path.write_text(json.dumps({"version": "1.0", "added_tokens": added, "model": bpe}))
    return path


@pytest.fixture(scope="module")
def native(tmp_path_factory, tokenizer_path, runtime):
    path = tmp_path_factory.mktemp("native") / "best_model.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        save_model_weights(path, ModernLLM(CONFIG), CONFIG)
        return load_eval_model(path, runtime, tokenizer_path=tokenizer_path)


@pytest.fixture(scope="module")
def hf(tmp_path_factory, native, tokenizer_path, runtime):
    directory = tmp_path_factory.mktemp("hf")
    export_to_hf_qwen3(native.model).save_pretrained(directory)
    shutil.copyfile(tokenizer_path, directory / "tokenizer.json")
    return load_eval_model(directory, runtime)


def test_model_loading_and_forward(native, hf, runtime, tmp_path, tokenizer_path):
    assert native.source_kind == "native_pt" and isinstance(native.model, ModernLLM)
    assert hf.source_kind == "hf_dir" and isinstance(hf.model, Qwen3ForCausalLM)
    assert native.tokenizer.get_vocab() == hf.tokenizer.get_vocab() == VOCAB
    assert native.max_seq_len == hf.max_seq_len == CONFIG.max_seq_len
    assert native.num_parameters == hf.num_parameters
    assert native.model.lm_head.weight is native.model.embed_tokens.weight
    assert hf.model.lm_head.weight is hf.model.get_input_embeddings().weight
    inputs = torch.tensor([[13, 14, 15]])
    expected = forward_logits(native, inputs)
    assert (expected - forward_logits(hf, inputs)).abs().max().item() < 1e-5

    # M6 保存模型配置快照，老版本完整断点还带有 torch.compile 前缀。
    snapshot = tmp_path / "config_snapshot.yaml"
    snapshot.write_text(json.dumps({"model": CONFIG.to_dict()}))
    path = save_checkpoint(
        tmp_path / "checkpoints", 17, native.model,
        optimizer=torch.optim.AdamW(native.model.parameters()), tokens_seen=8192,
    )
    payload = torch.load(path, weights_only=True)
    payload["model"] = {f"_orig_mod.{k}": v for k, v in payload["model"].items()}
    torch.save(payload, path)
    restored = load_eval_model(path, runtime, tokenizer_path=tokenizer_path)
    assert restored.metadata["step"] == 17 and restored.metadata["tokens_seen"] == 8192
    assert torch.equal(expected, forward_logits(restored, inputs))

    classic = GPTClassic(CONFIG).eval()
    path = save_model_weights(tmp_path / "classic.pt", classic, CONFIG)
    loaded = load_eval_model(path, runtime, tokenizer_path=tokenizer_path)
    assert isinstance(loaded.model, GPTClassic)
    assert torch.equal(classic(inputs).logits, forward_logits(loaded, inputs))
    for model in (native, hf, restored, loaded):
        assert not model.model.training
        assert all(p.dtype == torch.float32 and not p.requires_grad for p in model.model.parameters())


def test_checkpoint_with_numpy_rng_and_yml_config(tmp_path, tokenizer_path, runtime):
    path = save_checkpoint(tmp_path, 7, MinimalLM(CONFIG), extra={"rng": np.random.get_state()})
    config_path = tmp_path / "model.yml"
    config_path.write_text(
        f"vocab_size: {len(VOCAB)}\nhidden_size: 64\nnum_attention_heads: 4\n"
        "rope_theta: 1e6\nrms_norm_eps: 1e-06\ninitializer_range: '0.02'\ndropout: '0.0'\n"
    )
    with patch("torch.load", wraps=torch.load) as load:
        loaded = load_eval_model(
            path, runtime, model_config_path=config_path, tokenizer_path=tokenizer_path
        )
    assert [call.kwargs["weights_only"] for call in load.call_args_list] == [True, False]
    for key in ("rope_theta", "rms_norm_eps", "initializer_range", "dropout"):
        value = getattr(loaded.model.config, key)
        assert isinstance(value, float) and value == getattr(CONFIG, key)

    config_path.write_text("rms_norm_eps: invalid\n")
    with pytest.raises(ValueError, match="rms_norm_eps.*invalid"):
        load_eval_model(path, runtime, model_config_path=config_path, tokenizer_path=tokenizer_path)


def test_minimal_checkpoint_with_embedded_config_and_module_prefix(tmp_path, tokenizer_path, runtime):
    model = MinimalLM(CONFIG).eval()
    path = save_checkpoint(tmp_path, 9, model, extra={"model_config": CONFIG.to_dict()})
    payload = torch.load(path, weights_only=True)
    payload["model"] = {f"module.{k}": v for k, v in payload["model"].items()}
    torch.save(payload, path)
    loaded = load_eval_model(path, runtime, tokenizer_path=tokenizer_path)
    assert isinstance(loaded.model, MinimalLM)
    assert loaded.model.config == CONFIG
    inputs = torch.tensor([[16, 17, 18]])
    assert torch.equal(model(inputs).logits, forward_logits(loaded, inputs))


def test_single_and_batched_log_likelihood_fp32(native, runtime):
    groups = [
        ([13], [[21], [22, 23, 24], [20, 17]]),
        ([15, 16, 17, 18, 19], [[22, 23], [20], [33, 32, 31, 30, 29]]),
    ]
    requests, reference = [], []
    for context, choices in groups:
        scores, truncated = score_choices_single(native, context, choices, runtime)
        assert truncated == 0
        reference.extend(scores)
        for choice, score in zip(choices, scores, strict=True):
            requests.append((context, choice))
            # 每次只看前缀并预测一个 token，独立校验首尾位置和求和范围。
            expected = 0.0
            for index, token in enumerate(choice):
                inputs = torch.tensor([context + choice[:index]])
                logits = native.model(inputs).logits[0, -1]
                expected += logits.log_softmax(-1)[token].item()
            assert abs(expected - score) < 1e-5
    batched, truncated = score_choices_batched(native, requests, runtime, batch_size=4)
    assert truncated == 0
    assert max(abs(a - b) for a, b in zip(reference, batched, strict=True)) < 1e-5


def test_left_truncation_preserves_every_choice_token(native, runtime):
    loaded = replace(native, max_seq_len=6)
    context = [13, 14, 15, 16, 17]
    choices = [[18], [18, 19, 20], [18, 19, 20, 21, 22]]
    expected = [
        score_choices_single(loaded, suffix, [choice], runtime)[0][0]
        for suffix, choice in zip([context, context[-3:], context[-1:]], choices, strict=True)
    ]
    requests = [(context, choice) for choice in choices]
    for scores, count in (
        score_choices_single(loaded, context, choices, runtime),
        score_choices_batched(loaded, requests, runtime, batch_size=2),
    ):
        assert count == 2
        assert scores == pytest.approx(expected, rel=0, abs=1e-5)
    for length in (6, 7):
        with pytest.raises(ValueError, match="max_seq_len"):
            score_choices_single(loaded, context, [[13] * length], runtime)
        with pytest.raises(ValueError, match="max_seq_len"):
            score_choices_batched(loaded, [(context, [13] * length)], runtime)


def test_overlong_context_forward_keeps_suffix_and_entire_answer(native, runtime):
    loaded = replace(native, max_seq_len=6)
    context = [13, 14, 15, 16, 17, 18, 19, 20]
    choices = [[21], [22, 23, 24]]
    expected = [[16, 17, 18, 19, 20, 21], [18, 19, 20, 22, 23, 24]]
    batches = []

    def capture(module, args):
        batches.append(args[0].tolist())

    with loaded.model.register_forward_pre_hook(capture):
        _, single_count = score_choices_single(loaded, context, choices, runtime)
        _, batch_count = score_choices_batched(loaded, [(context, c) for c in choices], runtime)
    assert single_count == batch_count == 2
    assert batches == [[expected[0]], [expected[1]], expected]


def test_choice_metrics_use_bytes_and_raw_softmax():
    raw = [-2.0, -3.0, -6.0, -9.0]
    scores = choice_item_metrics(raw, ["A", "猫", "ab", "蓝色"], gold=1)
    assert scores["byte_lengths"] == [1, 3, 2, 6]
    assert scores["norm_scores"] == [-2.0, -1.0, -3.0, -1.5]
    assert scores["pred_norm"] == 1 and scores["pred_raw"] == 0
    assert scores["correct_norm"] and not scores["correct_raw"]
    assert scores["margin"] == 0.5
    probability = math.exp(raw[1]) / sum(math.exp(x) for x in raw)
    assert scores["gold_prob"] == pytest.approx(probability, abs=1e-12)


def test_bpb_includes_tail_and_matches_hf(native, hf, runtime, tmp_path):
    path = tmp_path / "val.bin"
    tokens = np.random.default_rng(3).integers(len(VOCAB), size=100, dtype="<u2")
    tokens.tofile(path)
    meta = {"total_tokens": 100, "utf8_bytes": 250, "vocab_size": len(VOCAB)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta))
    reports = [
        evaluate_bpb(model, runtime, path, seq_lens=(1024, 32, 16), batch_size=2)
        for model in (native, hf)
    ]
    for result in reports:
        assert result["skipped_seq_lens"] == [1024] and result["primary_seq_len"] == 32
        assert set(result["by_seq_len"]) == {"32", "16"}
        assert result["primary_val_bpb"] == result["by_seq_len"]["32"]["val_bpb"]
        for row in result["by_seq_len"].values():
            assert row["full"] and row["val_targets"] == 99
            assert row["val_bpb"] == pytest.approx(row["val_loss"] / (math.log(2) * 2.5))
    a, b = (result["by_seq_len"] for result in reports)
    assert max(abs(a[n][key] - b[n][key]) for n in a for key in ("val_loss", "val_bpb")) < 1e-4


@pytest.mark.parametrize("mode", ["base", "chat"])
def test_all_choice_likelihoods_match_hf(native, hf, runtime, mode):
    reports = [
        evaluate_choices(model, CHOICES, runtime, mode=mode, batch_size=3)
        for model in (native, hf)
    ]
    for report in reports:
        rows = report["rows"]
        assert [r["id"] for r in rows] == ["a", "b"]
        assert all(len(r["raw_lls"]) == 4 for r in rows)
        assert max(v["max_abs_error"] for v in report["verification"]) < 1e-5
        overall = report["summary"]["overall"]
        for key in ("margin", "gold_prob"):
            assert overall[f"mean_{key}"] == pytest.approx(sum(r[key] for r in rows) / 2)
    a, b = (np.array([r["raw_lls"] for r in report["rows"]]) for report in reports)
    assert np.max(np.abs(a - b)) < 1e-4


@pytest.mark.parametrize(("evaluate", "items"), [(evaluate_format, FORMAT), (evaluate_math, MATH)])
@pytest.mark.parametrize("mode", ["base", "chat"])
def test_generation_is_deterministic_and_resumes(native, hf, runtime, tmp_path, evaluate, items, mode):
    def run(model, path=None):
        return evaluate(model, items, runtime, mode=mode, partial_path=path, max_new_tokens=4)

    expected = run(native)
    assert len(expected["rows"]) == 2
    assert expected == run(native)
    exported = run(hf)
    for a, b in zip(expected["rows"], exported["rows"], strict=True):
        assert a["text"] == b["text"] and a["token_ids"] == b["token_ids"]
    assert expected["summary"] == exported["summary"]

    partial = tmp_path / "partial.json"
    target = "llm_lab.eval.generate_eval.greedy_generate_one"
    def interrupt_second(*args, **kwargs):
        if generate.call_count == 2:
            raise InterruptedError
        return greedy_generate_one(*args, **kwargs)

    with patch(target, side_effect=interrupt_second) as generate:
        with pytest.raises(InterruptedError):
            run(native, partial)
        second_prompt = generate.call_args.args[1]
    assert partial.is_file()
    with patch(target, wraps=greedy_generate_one) as generate:
        assert run(native, partial) == expected
        generate.assert_called_once()
        assert generate.call_args.args[1] == second_prompt


@pytest.mark.parametrize("stop", [0, 2, "string", "limit"])
def test_greedy_stop_and_sliding_window(native, runtime, stop):
    prompt = [13, 14, 15, 16]
    ids = [VOCAB[c] for c in "abc"]
    sequence = ids + [stop] if isinstance(stop, int) else ids
    windows = []

    def scripted(inputs):
        assert not torch.is_grad_enabled()
        token = sequence[len(windows)]
        windows.append(inputs[0].tolist())
        logits = torch.zeros(*inputs.shape, len(VOCAB))
        logits[0, -1, token] = 1.0
        return SimpleNamespace(logits=logits)

    loaded = replace(native, max_seq_len=3, model=scripted)
    decoded = native.tokenizer.decode(ids)
    boundary = decoded[decoded.index("b"):]
    result = greedy_generate_one(
        loaded, prompt, runtime, max_new_tokens=3 if stop == "limit" else 5,
        stop_token_ids=(2, 0), text_stop_strings=(boundary,) if stop == "string" else (),
    )
    reason = {"limit": "max_new_tokens", "string": "stop_string"}.get(stop, "stop_token")
    assert result["stop_reason"] == reason
    assert result["natural_stop"] == (stop != "limit")
    assert result["token_ids"] == ids
    assert result["text"] == (decoded.removesuffix(boundary) if stop == "string" else decoded)
    assert windows == [(prompt + ids[:i])[-3:] for i in range(len(sequence))]
