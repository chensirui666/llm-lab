"""M6 预训练配方、调度和逐步寻址。此文件可在不加载 PyTorch 的环境运行。"""

import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import yaml

from llm_lab import train
from llm_lab.train import (
    DeterministicWindowSampler,
    LossSpikeTracker,
    PretrainConfig,
    compute_cosine_lr,
)

ROOT = Path(__file__).resolve().parents[1]


def test_train_exports_are_lazy(tmp_path):
    assert {
        "PretrainConfig",
        "compute_cosine_lr",
        "DeterministicWindowSampler",
        "LossSpikeTracker",
        "DEFAULT_PRETRAIN_PROMPTS",
        "compute_bpb",
        "evaluate_val_loss",
        "generate_samples",
        "get_bytes_per_token",
        "select_eval_indices",
        "build_adamw_optimizer",
        "resolve_resume_checkpoint",
        "run_pretrain",
    } <= set(train.__all__)
    with pytest.raises(AttributeError):
        _ = train.unknown_symbol
    recipe = tmp_path / "train.yaml"
    recipe.write_text("seq_len: 256\n")
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from llm_lab import train
assert 'llm_lab.train.config' not in sys.modules
assert 'llm_lab.train.schedule' not in sys.modules
from llm_lab.train import (
    PretrainConfig, DeterministicWindowSampler, LossSpikeTracker, compute_cosine_lr,
)
assert 'llm_lab.train.eval' not in sys.modules
assert 'llm_lab.train.pretrain' not in sys.modules
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
assert PretrainConfig.from_yaml(sys.argv[2]).seq_len == 256
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(ROOT / "src"), str(recipe)], check=True)


def test_yaml_overrides_derived_sizes_and_snapshot(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text("micro_batch_size: 32\ngrad_accum_steps: 4\nbetas: [0, 0.95]\ncompile: true\n")
    cfg = PretrainConfig.from_yaml(
        path, {"micro_batch_size": 16, "compile": False, "seed": None, "output_dir": tmp_path}
    )
    assert cfg.seed == 42 and not cfg.compile
    assert cfg.betas == (0.0, 0.95) and type(cfg.betas[0]) is float
    assert cfg.global_batch_size == 64
    assert cfg.tokens_per_step == 64 * 1024
    assert cfg.to_dict()["output_dir"] == str(tmp_path)
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    assert PretrainConfig.from_yaml(path).to_dict() == cfg.to_dict()
    cfg.validate(model_max_seq_len=1024)
    with pytest.raises(ValueError, match="seq_len"):
        cfg.validate(model_max_seq_len=512)
    with pytest.raises(ValueError, match="reference_eval_seq_len"):
        PretrainConfig(seq_len=4).validate(model_max_seq_len=8)
    assert PretrainConfig(resume="", swanlab_mode="online").resume == ""


@pytest.mark.parametrize("content", ["[1, 2]", "foo: 5", "lr: [", "lr: .nan"])
def test_bad_yaml(tmp_path, content):
    path = tmp_path / "recipe.yaml"
    path.write_text(content)
    with pytest.raises(ValueError):
        PretrainConfig.from_yaml(path)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("seq_len", True),
        ("micro_batch_size", 0),
        ("grad_accum_steps", 0),
        ("epochs", -1),
        ("max_steps", -1),
        ("seed", 2**32),
        ("num_workers", -1),
        ("warmup_steps", -1),
        ("weight_decay", -1),
        ("lr", float("inf")),
        ("min_lr", 0.1),
        ("eps", 0),
        ("betas", [0.9]),
        ("betas", (False, 1.0)),
        ("betas", (0.9, float("nan"))),
        ("grad_clip", 0),
        ("eval_interval", 0),
        ("save_interval", 0),
        ("eval_batches", -1),
        ("reference_eval_seq_len", 0),
        ("keep_last_checkpoints", 0),
        ("sample_interval", 0),
        ("sample_tokens", 0),
        ("device", "xpu"),
        ("dtype", "fp64"),
        ("compile", "false"),
        ("fused_adamw", 1),
        ("export_hf", "yes"),
        ("save_weights_dtype", "fp16"),
        ("use_swanlab", 0),
        ("use_wandb", "yes"),
        ("swanlab_mode", "bad"),
        ("swanlab_project", ""),
        ("wandb_project", None),
        ("run_name", " "),
        ("resume", False),
        ("output_dir", ""),
        ("val_bin", 42),
        ("val_meta", ""),
        ("train_bin", None),
        ("model_config", ""),
        ("tokenizer", []),
        ("max_consecutive_scaler_skips", -1),
        ("min_scaler_scale", 0),
        ("spike_window", 0),
        ("spike_delta", -1),
        ("spike_std_mult", float("nan")),
    ],
)
def test_invalid_pretrain_config(key, bad):
    with pytest.raises(ValueError, match=key):
        PretrainConfig(**{key: bad})


def test_cosine_lr_warmup_decay_and_endpoints():
    rates = [compute_cosine_lr(i, 12, 1.0, 0.2, 4) for i in range(1, 13)]
    assert rates[:4] == [0.25, 0.5, 0.75, 1.0]
    assert rates[7] == pytest.approx(0.6)
    assert rates[-1] == 0.2
    assert all(a > b for a, b in pairwise(rates[3:]))
    assert compute_cosine_lr(1, 3, 1.0, 0.2, 0) == 1.0
    assert compute_cosine_lr(1, 1, 1.0, 0.2, 0) == 0.2
    assert compute_cosine_lr(2, 2, 1.0, 0.2, 4) == 0.5


@pytest.mark.parametrize(
    "args",
    [
        (0, 1, 1, 0, 0),
        (2, 1, 1, 0, 0),
        (1, 0, 1, 0, 0),
        (1, 2, 1, 0, -1),
        (1, 2, 0, 0, 0),
        (1, 2, 1, 2, 0),
        (1, 2, 1, float("nan"), 0),
    ],
)
def test_cosine_lr_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        compute_cosine_lr(*args)


def test_sampler_epoch_tail_and_exact_random_access():
    sampler = DeterministicWindowSampler(27, 8, 2, seed=37)
    assert sampler.steps_per_epoch == 3
    assert sampler.total_steps_for_epochs(3) == 9
    assert sampler.step_position(3) == (0, 2)
    assert sampler.step_position(4) == (1, 0)
    expected = np.stack([np.random.default_rng(37 + i).permutation(27)[:24] for i in range(3)])
    batches = [
        sampler.micro_batch_indices(step, micro) for step in range(1, 10) for micro in range(4)
    ]
    assert all(isinstance(batch, np.ndarray) and batch.shape == (2,) for batch in batches)
    np.testing.assert_array_equal(np.stack(batches).reshape(3, 24), expected)
    resumed = DeterministicWindowSampler(27, 8, 2, seed=37)
    for step in (6, 7, 8, 9, 1, 5):
        for micro in range(4):
            np.testing.assert_array_equal(
                resumed.micro_batch_indices(step, micro), batches[(step - 1) * 4 + micro]
            )


def test_sampler_requires_complete_batches_and_valid_indices():
    with pytest.raises(ValueError, match="global_batch_size"):
        DeterministicWindowSampler(7, 8, 2, 42)
    with pytest.raises(ValueError, match="micro_batch_size"):
        DeterministicWindowSampler(8, 8, 3, 42)
    sampler = DeterministicWindowSampler(8, 8, 2, 42)
    for step, micro in ((0, 1), (1, -1), (1, 4), (True, 0)):
        with pytest.raises(ValueError):
            sampler.micro_batch_indices(step, micro)
    with pytest.raises(ValueError):
        sampler.total_steps_for_epochs(0)


def test_spike_warmup_short_window_and_zero_variance():
    tracker = LossSpikeTracker(window=3, delta=0.5, warmup_steps=2)
    for step, value in enumerate([20.0, 30.0, 2.0, 2.0, 2.0], start=1):
        assert not tracker.update(step, value)
    assert tracker.update(6, 2.6)
    assert tracker.spikes == [{"step": 6, "loss": 2.6, "rolling_mean": 2.0, "rolling_std": 0.0}]
    assert tracker.spike_count == 1
    with pytest.raises(ValueError, match="loss"):
        tracker.update(7, float("inf"))


def test_spike_std_threshold_and_exact_resume():
    tracker = LossSpikeTracker(window=12, delta=2.0, std_mult=4.0)
    for step in range(1, 11):
        assert not tracker.update(step, 4.0 + (step % 2) * 0.02)
    assert tracker.update(11, 4.1)
    assert tracker.spikes[0]["rolling_std"] == pytest.approx(0.01)
    snapshot = tracker.state_dict()
    resumed = LossSpikeTracker()
    resumed.load_state_dict(snapshot)
    assert resumed.state_dict() == snapshot
    for step, value in enumerate([4.0, 4.01] * 8 + [8.0], start=12):
        assert tracker.update(step, value) == resumed.update(step, value)
        assert tracker.state_dict() == resumed.state_dict()
    assert tracker.spike_count == 2
    assert len(snapshot["spikes"]) == 1
