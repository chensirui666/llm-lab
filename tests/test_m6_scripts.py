"""M6 入口、真实配方和评测权重选择，纯 Python 离线验证。"""

import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_lab.train import PretrainConfig

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_pretrain.py"
SMOKE = "configs/train/pretrain_smoke_15m.yaml"
runner = run_path(str(SCRIPT))
parse_args = runner["parse_args"]
load_configs_from_args = runner["load_configs_from_args"]
resolve_eval_weights = runner["resolve_eval_weights"]


def test_v1_recipe_and_cli_defaults():
    args = parse_args([])
    assert args.config == "configs/train/pretrain_v1_64m.yaml"
    assert not args.eval_only and not args.eval_samples and args.weights is None
    assert args.compile is args.fused_adamw is args.export_hf is None
    assert args.use_swanlab is args.use_wandb is None
    for key, value in vars(args).items():
        if key not in ("config", "eval_only", "eval_samples"):
            assert value is None, key
    cfg, model = load_configs_from_args(args)
    assert cfg == PretrainConfig.from_yaml(args.config)
    cfg.validate(model.max_seq_len)
    assert model.name == "base_64m"
    assert cfg.train_bin == "data/tokens_v1/train.bin"
    assert cfg.val_bin == "data/tokens/val.bin"
    assert (cfg.output_dir, cfg.run_name) == ("outputs/v1_m6_base", "v1_m6_base")
    assert cfg.num_workers == 2
    assert (cfg.seq_len, cfg.micro_batch_size, cfg.grad_accum_steps) == (1024, 64, 2)
    assert (cfg.global_batch_size, cfg.tokens_per_step) == (128, 131072)
    assert (cfg.epochs, cfg.max_steps) == (1, 0)
    assert (cfg.lr, cfg.min_lr, cfg.warmup_steps) == (8e-4, 8e-5, 300)
    assert (cfg.weight_decay, cfg.betas, cfg.grad_clip) == (0.1, (0.9, 0.95), 1.0)
    assert cfg.compile and cfg.fused_adamw and cfg.dtype == "auto"
    assert cfg.export_hf and cfg.use_swanlab and not cfg.use_wandb
    assert cfg.log_interval == 50
    assert (cfg.eval_interval, cfg.eval_batches, cfg.reference_eval_seq_len) == (500, 0, 256)
    assert (cfg.save_interval, cfg.keep_last_checkpoints) == (1000, 3)
    assert (cfg.sample_interval, cfg.sample_tokens) == (500, 120)


def test_smoke_recipe_and_model_validation():
    cfg, model = load_configs_from_args(parse_args(["--config", SMOKE]))
    assert cfg == PretrainConfig.from_yaml(SMOKE)
    cfg.validate(model.max_seq_len)
    assert model.name == "tiny_15m"
    assert (cfg.output_dir, cfg.run_name) == ("outputs/m6_smoke_15m", "m6_smoke_15m")
    assert not cfg.compile and not cfg.fused_adamw and cfg.num_workers == 0
    assert cfg.export_hf and not cfg.use_swanlab and not cfg.use_wandb
    assert cfg.log_interval == 5
    assert (cfg.seq_len, cfg.micro_batch_size, cfg.grad_accum_steps) == (256, 4, 2)
    assert (cfg.max_steps, cfg.eval_interval, cfg.save_interval) == (20, 10, 10)
    assert (cfg.eval_batches, cfg.reference_eval_seq_len) == (16, 256)
    assert (cfg.sample_interval, cfg.sample_tokens) == (10, 40)
    assert cfg.train_bin == "data/tokens/train.bin"
    assert cfg.val_bin == "data/tokens/val.bin"
    argv = ["--config", SMOKE, "--seq-len", "513"]
    with pytest.raises(ValueError, match="max_seq_len"):
        load_configs_from_args(parse_args(argv))
    eval_cfg, fallback = load_configs_from_args(parse_args([*argv, "--eval-only"]))
    assert eval_cfg.seq_len == 513 and fallback.max_seq_len == 512
    with pytest.raises(ValueError, match="seq_len"):
        load_configs_from_args(parse_args(["--config", SMOKE, "--eval-only", "--seq-len", "0"]))


def test_cli_overrides_and_preserves_unspecified_fields():
    args = parse_args([
        "--no-compile", "--resume", "auto", "--max-steps", "5", "--micro-batch-size", "32",
        "--log-interval", "2", "--lr", "0.001", "--weight-decay", "0", "--seed", "0",
    ])
    cfg, _ = load_configs_from_args(args)
    assert not cfg.compile and cfg.resume == "auto"
    assert (cfg.max_steps, cfg.micro_batch_size, cfg.log_interval) == (5, 32, 2)
    assert (cfg.lr, cfg.weight_decay, cfg.seed) == (0.001, 0.0, 0)
    assert cfg.grad_accum_steps == 2 and cfg.global_batch_size == 64
    assert cfg.fused_adamw and cfg.warmup_steps == 300


@pytest.mark.parametrize("enabled", [True, False])
def test_boolean_overrides(enabled):
    options = ("compile", "fused-adamw", "export-hf", "swanlab", "wandb")
    prefix = "--" if enabled else "--no-"
    cfg, _ = load_configs_from_args(parse_args([prefix + name for name in options]))
    for value in (cfg.compile, cfg.fused_adamw, cfg.export_hf, cfg.use_swanlab, cfg.use_wandb):
        assert value is enabled


def test_log_interval_positive_integer():
    assert PretrainConfig().log_interval == 50
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="log_interval"):
            PretrainConfig(log_interval=invalid)
    with pytest.raises(ValueError, match="log_interval"):
        load_configs_from_args(parse_args(["--log-interval", "0"]))


@pytest.mark.parametrize("argv", [["--weights", "model.pt"], ["--eval-samples"]])
def test_eval_flags_require_eval_only(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(argv)
    assert exc.value.code == 2
    assert "--eval-only" in capsys.readouterr().err


def test_eval_weight_priority_and_errors(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "step_bad.pt").touch()
    (checkpoints / "step_99.pt.tmp").touch()
    (checkpoints / "step_999.pt").mkdir()
    with pytest.raises(FileNotFoundError, match="--weights"):
        resolve_eval_weights(tmp_path)
    (checkpoints / "step_9.pt").touch()
    latest = checkpoints / "step_0000010.pt"
    latest.touch()
    assert resolve_eval_weights(tmp_path) == latest
    final = tmp_path / "final_model.pt"
    final.touch()
    assert resolve_eval_weights(tmp_path) == final
    best = tmp_path / "best_model.pt"
    best.touch()
    assert resolve_eval_weights(tmp_path) == best
    assert resolve_eval_weights(tmp_path, str(latest)) == latest
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        resolve_eval_weights(tmp_path, tmp_path / "missing.pt")


def test_main_dispatch_and_json(monkeypatch, tmp_path, capsys):
    train = Mock(return_value={"训练": 20})
    evaluate = Mock(return_value={"验证": 10})
    engine = SimpleNamespace(run_pretrain=train, run_eval_only=evaluate)
    monkeypatch.setitem(sys.modules, "llm_lab.train.pretrain", engine)
    argv = ["--config", SMOKE, "--output-dir", str(tmp_path)]
    cfg, model = load_configs_from_args(parse_args(argv))
    runner["main"](argv)
    train.assert_called_once_with(cfg, model)
    evaluate.assert_not_called()
    assert json.loads(capsys.readouterr().out) == {"训练": 20}
    weights = tmp_path / "step_10.pt"
    weights.touch()
    runner["main"]([*argv, "--eval-only", "--weights", str(weights), "--eval-samples"])
    evaluate.assert_called_once_with(cfg, model, weights, eval_samples=True)
    train.assert_called_once()
    assert json.loads(capsys.readouterr().out) == {"验证": 10}


def test_parse_and_load_without_torch():
    code = """
import runpy
import sys

class BlockTorch:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "torch":
            raise AssertionError(f"unexpected import: {fullname}")

sys.meta_path.insert(0, BlockTorch())
runner = runpy.run_path("scripts/run_pretrain.py")
args = runner["parse_args"](["--eval-only", "--no-compile"])
cfg, model = runner["load_configs_from_args"](args)
assert model.name == "base_64m" and not cfg.compile
assert "llm_lab.train.pretrain" not in sys.modules
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, check=True)
