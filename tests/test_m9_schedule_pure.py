"""M9 纯调度、训练配方与 CLI 验收，无需加载训练引擎。"""

import math
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import yaml

from llm_lab.train import (
    BatchSizeSchedule,
    DeterministicSampleCursor,
    PretrainConfig,
    compute_swa_save_steps,
    compute_wsd_lr,
    resolve_wsd_decay_steps,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("style", ["1-sqrt", "linear", "cosine"])
def test_wsd_three_phases_and_endpoints(style):
    rates = [compute_wsd_lr(i, 13, 1.0, 0.03, 4, 8, style) for i in range(1, 14)]
    assert rates[:5] == [0.25, 0.5, 0.75, 1.0, 1.0]
    assert all(a > b for a, b in pairwise(rates[4:]))
    quarter = {"1-sqrt": 0.5, "linear": 0.75, "cosine": (1 + math.cos(math.pi / 4)) / 2}
    assert rates[6] == pytest.approx(0.03 + 0.97 * quarter[style])
    assert rates[-1] == 0.03
    # 无平台期、无预热、无退火、单步退火以及预热占满全部步数。
    assert compute_wsd_lr(3, 8, 1.0, 0.03, 3, 5, style) == 1.0
    assert compute_wsd_lr(1, 8, 1.0, 0.03, 0, 5, style) == 1.0
    assert compute_wsd_lr(8, 8, 1.0, 0.03, 3, 0, style) == 1.0
    assert compute_wsd_lr(8, 8, 1.0, 0.03, 0, 1, style) == 0.03
    assert compute_wsd_lr(8, 8, 1.0, 0.03, 8, "all", style) == 1.0
    assert compute_wsd_lr(1, 4, 1.0, 0.03, 0, "all", style) == pytest.approx(
        0.03 + 0.97 * quarter[style]
    )


def test_wsd_all_and_invalid_inputs():
    assert resolve_wsd_decay_steps("all", 8, 3) == 5
    assert resolve_wsd_decay_steps(2, 8, 3) == 2
    assert compute_wsd_lr(1, 2290, 8e-4, 1e-5, 0, 2290) == pytest.approx(
        1e-5 + 7.9e-4 * (1 - math.sqrt(1 / 2290))
    )
    for step, warmup, decay in [
        (0, 1, 0),
        (9, 1, 1),
        (1, 4, 5),
        (1, 9, "all"),
        (1, 0, True),
        (1, 0, -1),
    ]:
        with pytest.raises(ValueError):
            compute_wsd_lr(step, 8, 1.0, 0.0, warmup, decay)
    with pytest.raises(ValueError, match="decay_style"):
        compute_wsd_lr(1, 8, 1.0, 0.0, 1, 3, "bad")


def test_batch_schedule_inverts_every_prefix_and_allocates_remainder_first():
    schedule = BatchSizeSchedule(3, 8, 7, 8, [1, 2, 4, 8])
    samples = 0
    for step, accum in enumerate([1, 1, 1, 2, 2, 2, 4, 4, 8, 8], start=1):
        assert schedule.grad_accum_for_step(step) == accum
        assert schedule.global_batch_at_step(step) == 3 * accum
        assert schedule.tokens_at_step(step) == 21 * accum
        assert schedule.samples_before_step(step) == samples
        assert schedule.tokens_before_step(step) == 7 * samples
        samples += 3 * accum
        assert schedule.total_steps_for_samples(samples) == step
        if step > 1:
            assert schedule.total_steps_for_samples(samples - 1) == step - 1
    for n in (0, 2, True):
        with pytest.raises(ValueError):
            schedule.total_steps_for_samples(n)
    with pytest.raises(ValueError):
        schedule.samples_before_step(0)
    assert BatchSizeSchedule(3, 2, 7).total_steps_for_samples(19) == 3


def test_stage_1_budget_and_equal_token_continuation():
    cfg = PretrainConfig(
        micro_batch_size=16,
        grad_accum_steps=8,
        seq_len=1024,
        batch_warmup_steps=1600,
        grad_accum_schedule=[2, 4, 8],
    )
    schedule = cfg.build_batch_schedule()
    assert (cfg.global_batch_size, cfg.tokens_per_step) == (128, 131072)
    assert schedule.tokens_before_step(801) == 26_214_400
    assert schedule.tokens_before_step(1601) == 78_643_200
    for step in (1600, 1601, 9087, 9088, 12444):
        assert schedule.tokens_before_step(step + 1) == (step - 1000) * 131072
    assert schedule.total_steps_for_samples(1_500_000_000 // 1024) == 12_444
    assert schedule.tokens_before_step(12_445) == 1_499_987_968
    assert schedule.tokens_before_step(9088) < 1_060_000_000
    milestone = schedule.tokens_before_step(9089)
    assert milestone == 1_060_110_336
    assert 9330 * 131072 - milestone == 1242 * 131072 == 162_791_424


@pytest.mark.parametrize(("num_samples", "micro"), [(7, 3), (2, 7), (1, 3)])
def test_cursor_matches_concatenated_epochs_and_random_access(num_samples, micro):
    schedule = BatchSizeSchedule(micro, 3, 16, 3, [1, 2, 3])
    cursor = DeterministicSampleCursor(num_samples, schedule, seed=11)
    size = schedule.samples_before_step(7)
    stream = np.concatenate(
        [
            np.random.default_rng(11 + i).permutation(num_samples)
            for i in range(math.ceil(size / num_samples))
        ]
    )
    blocks = []
    for step in range(1, 7):
        for k in range(schedule.grad_accum_for_step(step)):
            blocks.append(cursor.micro_batch_indices(step, k))
    actual = np.concatenate(blocks)
    np.testing.assert_array_equal(actual, stream[:size])
    for start in range(0, size - num_samples + 1, num_samples):
        assert len(set(actual[start : start + num_samples])) == num_samples
    if num_samples == 1:
        assert actual.tolist() == [0] * size
    for step in (5, 2, 6, 1, 3):
        start = schedule.samples_before_step(step)
        np.testing.assert_array_equal(
            cursor.micro_batch_indices(step, 0), actual[start : start + micro]
        )
    for step, k in ((0, 0), (1, 1), (3, -1)):
        with pytest.raises(ValueError):
            cursor.micro_batch_indices(step, k)


def test_swa_steps():
    assert compute_swa_save_steps(10, 0, 1.0) == []
    assert compute_swa_save_steps(10, 1, 0.1) == [10]
    assert compute_swa_save_steps(20, 5, 0.6) == [12, 14, 16, 18, 20]
    assert compute_swa_save_steps(3, 3, 0.01) == [1, 2, 3]
    assert compute_swa_save_steps(10, 2, 0.76) == [8, 10]
    for args in [(10, 5, 0.7), (10, 2, 1.0), (0, 1, 0.7), (3, -1, 0.2), (2, 1, math.nan)]:
        with pytest.raises(ValueError):
            compute_swa_save_steps(*args)


@pytest.mark.parametrize(
    ("name", "invalid"),
    [
        ("lr_schedule", "linear"),
        ("wsd_decay_style", "quadratic"),
        ("wsd_decay_steps", "3"),
        ("wsd_decay_steps", -1),
        ("wsd_decay_steps", True),
        ("document_masking", 1),
        ("mask_cross_doc_targets", "yes"),
        ("doc_mask_backend", "cuda"),
        ("z_loss_weight", math.inf),
        ("z_loss_weight", math.nan),
        ("z_loss_weight", True),
        ("z_loss_weight", -0.01),
        ("batch_warmup_steps", -1),
        ("batch_warmup_steps", True),
        ("batch_warmup_steps", 1),
        ("grad_accum_schedule", []),
        ("grad_accum_schedule", (2,)),
        ("grad_accum_schedule", [1, 2]),
        ("init_from", ""),
        ("init_optimizer", 1),
        ("milestone_tokens", -1),
        ("milestone_tokens", False),
        ("swa_save_count", -1),
        ("swa_save_count", 0.1),
        ("swa_start_fraction", 0.0),
        ("swa_start_fraction", 1.01),
        ("swa_start_fraction", math.nan),
        ("swa_start_fraction", math.inf),
        ("swa_start_fraction", True),
        ("swa_save_dtype", "fp16"),
        ("diag_val_bin", "val.bin"),
        ("diag_val_meta", "val.meta.json"),
    ],
)
def test_bad_config_fields(name, invalid):
    with pytest.raises(ValueError, match=name):
        PretrainConfig(**{name: invalid})


@pytest.mark.parametrize("levels", [[2], [0, 2], [True, 2], [1.5, 2], [3, 2], [1, 3], [1, 1, 2]])
def test_bad_accum_levels(levels):
    with pytest.raises(ValueError, match="grad_accum_schedule"):
        PretrainConfig(batch_warmup_steps=1, grad_accum_schedule=levels)


def test_config_roundtrip_and_known_wsd_horizon(tmp_path):
    cfg = PretrainConfig(
        lr_schedule="wsd",
        warmup_steps=1,
        max_steps=6,
        wsd_decay_steps="all",
        batch_warmup_steps=2,
        grad_accum_schedule=[1, 1, 2],
        init_from=tmp_path / "source.pt",
        diag_val_bin=tmp_path / "v.bin",
        diag_val_meta=tmp_path / "v.meta.json",
    )
    snapshot = cfg.to_dict()
    for key in ("init_from", "diag_val_bin", "diag_val_meta"):
        assert snapshot[key] == str(getattr(cfg, key))
    assert snapshot["grad_accum_schedule"] == [1, 1, 2]
    assert snapshot["grad_accum_schedule"] is not cfg.grad_accum_schedule
    assert PretrainConfig().to_dict()["grad_accum_schedule"] is None
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(snapshot))
    assert PretrainConfig.from_yaml(path).to_dict() == snapshot
    with pytest.raises(ValueError):
        PretrainConfig.from_yaml(path, {"wsd_decay_steps": 6})
    with pytest.raises(ValueError, match="diag_val_meta"):
        PretrainConfig(diag_val_bin="v.bin", diag_val_meta=" ")


def test_cli_v2_fields():
    parse = run_path(str(ROOT / "scripts/run_pretrain.py"))["parse_args"]
    args = parse(
        [
            "--lr-schedule",
            "wsd",
            "--wsd-decay-steps",
            "all",
            "--wsd-decay-style",
            "linear",
            "--document-masking",
            "--no-mask-cross-doc-targets",
            "--doc-mask-backend",
            "manual",
            "--z-loss-weight",
            "1e-4",
            "--batch-warmup-steps",
            "10",
            "--grad-accum-schedule",
            "1",
            "2",
            "--init-from",
            "parent.pt",
            "--no-init-optimizer",
            "--milestone-tokens",
            "123",
            "--swa-save-count",
            "5",
            "--swa-start-fraction",
            "0.5",
            "--swa-save-dtype",
            "bf16",
            "--diag-val-bin",
            "v.bin",
            "--diag-val-meta",
            "v.meta.json",
        ]
    )
    assert (args.lr_schedule, args.wsd_decay_steps, args.wsd_decay_style) == (
        "wsd",
        "all",
        "linear",
    )
    assert args.document_masking and not args.mask_cross_doc_targets
    assert (args.doc_mask_backend, args.z_loss_weight) == ("manual", 1e-4)
    assert (args.batch_warmup_steps, args.grad_accum_schedule) == (10, [1, 2])
    assert (args.init_from, args.init_optimizer, args.milestone_tokens) == ("parent.pt", False, 123)
    assert (args.swa_save_count, args.swa_start_fraction, args.swa_save_dtype) == (5, 0.5, "bf16")
    assert (args.diag_val_bin, args.diag_val_meta) == ("v.bin", "v.meta.json")
    assert parse(["--wsd-decay-steps", "42"]).wsd_decay_steps == 42
    with pytest.raises(SystemExit):
        parse(["--wsd-decay-steps", "none"])


def test_v2_lazy_exports_and_cli_in_clean_interpreter():
    code = """
import sys, runpy
sys.path.insert(0, "src")
from llm_lab import train
assert "llm_lab.train.schedule" not in sys.modules
assert "merge_model_weights" in train.__all__
from llm_lab.train import (
    BatchSizeSchedule, DeterministicSampleCursor, PretrainConfig,
    compute_wsd_lr, resolve_wsd_decay_steps, compute_swa_save_steps,
)
runner = runpy.run_path("scripts/run_pretrain.py")
runner["parse_args"](["--document-masking", "--wsd-decay-steps", "all"])
assert "llm_lab.train.swa" not in sys.modules
assert "llm_lab.train.pretrain" not in sys.modules
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, check=True)
