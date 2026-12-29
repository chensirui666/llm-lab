"""M7 微调配置、预编码、采样和命令行均可在无 PyTorch 的进程内使用。"""

import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import numpy as np
import pytest

from llm_lab.chat import ChatFormatter
from llm_lab.tokenizer import load_tokenizer
from llm_lab.train import (
    DeterministicSFTSampler,
    SFTConfig,
    SFTDatasetCache,
    collate_dynamic_pad,
)

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "outputs/tokenizer/tokenizer.json"
RUN = run_path(str(ROOT / "scripts/run_sft.py"))
SMOKE = "configs/train/sft_smoke_15m.yaml"
USER = {"role": "user", "content": "你好"}
REPLY = {"role": "assistant", "content": "你好，有什么我可以帮忙的吗？"}


@pytest.fixture
def formatter():
    return ChatFormatter(load_tokenizer(TOKENIZER))


def test_pure_imports():
    code = """
import sys, runpy
sys.path.insert(0, "src")
from llm_lab.train import (
    PretrainConfig, SFTConfig, DeterministicSFTSampler, SFTDatasetCache, collate_dynamic_pad,
    compute_cosine_lr, LossSpikeTracker, DeterministicWindowSampler,
)
for path in ("scripts/run_sft.py", "scripts/chat.py"):
    runpy.run_path(path)["parse_args"]([])
assert "torch" not in sys.modules
assert "llm_lab.train.sft" not in sys.modules
assert "llm_lab.train.pretrain" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, check=True)


def _config(*args):
    return RUN["load_configs_from_args"](RUN["parse_args"](args))


def test_train_cli_and_recipes():
    cfg, model = _config()
    assert cfg == SFTConfig.from_yaml("configs/train/sft_v1_64m.yaml")
    assert model.name == "base_64m"
    assert cfg.init_from == "/content/drive/MyDrive/llm-lab/runs/v1_m6_base/best_model.pt"
    assert (cfg.seq_len, cfg.pad_multiple, cfg.global_batch_size, cfg.epochs) == (1024, 64, 64, 2)
    assert (cfg.lr, cfg.min_lr, cfg.warmup_ratio, cfg.weight_decay) == (5e-5, 5e-6, 0.05, 0.01)
    assert cfg.resolve_warmup_steps(2750) == 138
    assert cfg.use_swanlab and cfg.fused_adamw and not cfg.compile
    smoke, model = _config("--config", SMOKE)
    assert model.name == "tiny_15m" and not smoke.use_swanlab and smoke.export_hf
    assert (smoke.seq_len, smoke.pad_multiple, smoke.global_batch_size) == (256, 32, 8)
    assert (smoke.max_steps, smoke.eval_interval, smoke.save_interval, smoke.sample_interval) == (
        30,
        15,
        15,
        15,
    )
    assert smoke.resolve_warmup_steps(30) == 3 and smoke.resolve_warmup_steps(2) == 2
    assert smoke.pretrain_val_bin == "data/tokens/val.bin"
    custom, _ = _config(
        "--config",
        SMOKE,
        "--init-from",
        "base.pt",
        "--resume",
        "auto",
        "--micro-batch-size",
        "3",
        "--warmup-steps",
        "0",
        "--warmup-ratio",
        "0.4",
        "--no-export-hf",
        "--swanlab",
        "--no-fused-adamw",
        "--betas",
        "0.8",
        "0.9",
    )
    assert (custom.init_from, custom.resume, custom.global_batch_size) == ("base.pt", "auto", 6)
    assert custom.betas == (0.8, 0.9) and custom.resolve_warmup_steps(30) == 12
    assert custom.use_swanlab and not custom.export_hf and not custom.fused_adamw
    args = RUN["parse_args"](["--eval-only", "--weights", "model.pt", "--eval-samples"])
    assert args.eval_only and args.eval_samples and args.weights == "model.pt"
    with pytest.raises(SystemExit):
        RUN["parse_args"](["--weights", "model.pt"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seq_len", 0),
        ("micro_batch_size", True),
        ("pad_multiple", 0),
        ("grad_accum_steps", -1),
        ("eval_batch_size", 1.5),
        ("warmup_ratio", -0.1),
        ("warmup_ratio", 1.1),
        ("warmup_steps", -1),
        ("min_lr", 1),
        ("lr", float("inf")),
        ("betas", [0.8, 1]),
        ("eps", float("nan")),
        ("seed", 2**32),
        ("device", "gpu"),
        ("compile", 1),
        ("save_weights_dtype", "fp16"),
        ("cache_dir", ""),
        ("train_jsonl", None),
        ("max_consecutive_scaler_skips", -1),
        ("min_scaler_scale", 0),
    ],
)
def test_invalid_config(field, value):
    with pytest.raises(ValueError, match=field):
        SFTConfig(**{field: value})


def test_yaml_validation_and_snapshot(tmp_path):
    with pytest.raises(ValueError, match="max_seq_len"):
        _config("--config", SMOKE, "--seq-len", "513")
    path = tmp_path / "recipe.yaml"
    for invalid in ("unknown: 1", "[1, 2]", "lr: ["):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            SFTConfig.from_yaml(path)
    cfg = SFTConfig.from_yaml(SMOKE, {"cache_dir": tmp_path, "lr": None})
    assert cfg.lr == 3e-4 and cfg.min_lr == 3e-5
    snapshot = json.loads(json.dumps(cfg.to_dict()))
    assert snapshot["cache_dir"] == str(tmp_path)
    assert SFTConfig(**snapshot).to_dict() == cfg.to_dict()


def _write(path, *rows):
    path.write_text("".join(json.dumps({"messages": row}) + "\n" for row in rows), encoding="utf-8")


def test_cache_invalidation_and_validation(tmp_path, formatter, monkeypatch):
    path = tmp_path / "train.jsonl"
    cache_dir = tmp_path / "cache"
    vocab = tmp_path / "tokenizer.json"
    vocab.write_bytes(TOKENIZER.read_bytes())
    rows = [[USER, REPLY], [USER, REPLY, USER, {**REPLY, "content": "好的。"}]]
    _write(path, *rows)
    expected = [formatter.encode_for_sft(row) for row in rows]
    encode = Mock(wraps=formatter.encode_for_sft)
    monkeypatch.setattr(formatter, "encode_for_sft", encode)

    def load(length=256):
        return SFTDatasetCache(path, formatter, length, cache_dir, tokenizer_path=vocab)

    data = load()
    assert len(data) == 2 and encode.call_count == 2
    assert all(a.dtype == np.int32 for a in (data.flat_x, data.flat_y, data.offsets))
    assert data.total_tokens == sum(len(x) for x, _ in expected)
    assert data.total_assistant_tokens == sum(t != -100 for _, y in expected for t in y)
    for i, (x, y) in enumerate(expected):
        np.testing.assert_array_equal(data[i][0], x)
        np.testing.assert_array_equal(data[i][1], y)
    assert len(list(cache_dir.glob("*.npz"))) == 1
    np.testing.assert_array_equal(load().flat_y, data.flat_y)
    assert encode.call_count == 2
    _write(path, rows[0])
    assert len(load()) == 1 and encode.call_count == 3
    # 改动词表文件的内容，不能只依赖文件名或 Token 数。
    vocab.write_bytes(vocab.read_bytes() + b"\n")
    assert len(load()) == 1 and encode.call_count == 4
    assert len(load(128)) == 1 and encode.call_count == 5
    with pytest.raises(ValueError, match="seq_len"):
        load(len(expected[0][0]) - 1)
    assert len(load(128)) == 1 and encode.call_count == 6
    _write(path, [USER])
    with pytest.raises(ValueError, match="assistant"):
        load()


def test_dynamic_padding():
    samples = [(np.arange(n), np.arange(n) + 1) for n in (2, 5)]
    x, targets = collate_dynamic_pad(samples, pad_multiple=4)
    assert x.dtype == targets.dtype == np.int64 and x.shape == targets.shape == (2, 8)
    assert x[0].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]
    assert targets[1].tolist() == [1, 2, 3, 4, 5, -100, -100, -100]
    x, y = collate_dynamic_pad(samples, pad_id=9, ignore_index=-1, pad_multiple=4, max_seq_len=6)
    assert x.shape == y.shape == (2, 6) and x[1, -1] == 9 and y[1, -1] == -1
    with pytest.raises(ValueError, match="max_seq_len"):
        collate_dynamic_pad(samples, max_seq_len=4)
    with pytest.raises(ValueError):
        collate_dynamic_pad([])


def test_sampler_random_access_across_epochs():
    sampler = DeterministicSFTSampler(17, 8, 2, seed=42)
    assert sampler.steps_per_epoch == 2
    for step in (1, 2, 3, 9, 2, 4):
        epoch, offset = divmod(step - 1, 2)
        expected = np.random.default_rng(42 + epoch).permutation(17)[8 * offset : 8 * offset + 8]
        parts = [sampler.micro_batch_indices(step, i) for i in range(4)]
        assert all(not p.flags.writeable for p in parts)
        np.testing.assert_array_equal(np.concatenate(parts), expected)


def test_chat_cli_and_sliding_window(formatter):
    chat = run_path(str(ROOT / "scripts/chat.py"))
    parse = chat["parse_args"]
    defaults = parse([])
    assert str(defaults.model) == "outputs/v1_m7_sft/best_model.pt"
    assert (defaults.temperature, defaults.top_p, defaults.top_k) == (0.7, 0.9, 50)
    assert defaults.repetition_penalty == 1.15 and defaults.max_new_tokens == 256
    args = parse(
        [
            "--device",
            "cpu",
            "--temperature",
            "0",
            "--system",
            "简洁",
            "--seed",
            "7",
            "--eval-prompts",
            "in.jsonl",
            "--out",
            "out.json",
        ]
    )
    assert args.device == "cpu" and args.seed == 7 and args.temperature == 0
    assert str(args.eval_prompts) == "in.jsonl" and str(args.out) == "out.json"
    trim = chat["trim_conversation_history"]
    system = {"role": "system", "content": "简洁回答"}
    latest = {**USER, "content": "再说一次。"}
    messages = [system, USER, REPLY, {**USER, "content": "早上好"}, REPLY, latest]
    for expected in (messages.copy(), [system, *messages[3:]], [system, latest]):
        limit = len(formatter.format_prompt(expected))
        assert trim(formatter, messages, limit) == expected
        assert len(messages) == 6
    assert trim(formatter, messages[1:], len(formatter.format_prompt([latest]))) == [latest]
    with pytest.raises(ValueError):
        trim(formatter, messages, 1)
