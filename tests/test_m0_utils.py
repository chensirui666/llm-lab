"""装配阶段底座单测：验证设备适配、种子可复现、配置快照、日志落盘与断点续训。"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from llm_lab.utils import (
    MetricLogger,
    detect_runtime,
    find_latest_checkpoint,
    load_checkpoint,
    load_yaml,
    save_checkpoint,
    save_config_snapshot,
    seed_everything,
)


def test_detect_runtime_cpu_and_auto() -> None:
    cpu_env = detect_runtime(preferred_device="cpu")
    assert cpu_env.device_type == "cpu"
    assert cpu_env.use_grad_scaler is False

    auto_env = detect_runtime(preferred_device="auto")
    assert auto_env.device_type in {"cuda", "mps", "cpu"}
    with auto_env.autocast():
        t = torch.ones(4, 4, device=auto_env.device)
        assert (t @ t).shape == (4, 4)


def test_seed_everything_reproducible() -> None:
    seed_everything(123)
    a = torch.randn(5)
    seed_everything(123)
    b = torch.randn(5)
    assert torch.allclose(a, b)


def test_config_load_and_snapshot(tmp_path: Path) -> None:
    cfg = load_yaml("configs/model/base_64m.yaml")
    assert cfg["hidden_size"] == 768
    assert cfg["num_hidden_layers"] == 8
    assert cfg["use_qk_norm"] is True

    snap = save_config_snapshot(cfg, tmp_path)
    loaded = load_yaml(snap)
    assert loaded["hidden_size"] == 768
    assert "git_commit" in loaded["_meta"]


def test_metric_logger_jsonl(tmp_path: Path) -> None:
    logger = MetricLogger(output_dir=tmp_path, run_name="smoke", use_wandb=False)
    logger.log(step=1, metrics={"loss": 4.2, "lr": 1e-3})
    logger.log(step=2, metrics={"loss": 3.8, "lr": 9e-4})
    logger.close()

    lines = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["step"] == 1
    assert first["loss"] == 4.2


def test_checkpoint_save_resume_and_cleanup(tmp_path: Path) -> None:
    model = torch.nn.Linear(8, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    for step in (10, 20, 30, 40):
        save_checkpoint(
            checkpoint_dir=tmp_path,
            step=step,
            model=model,
            optimizer=opt,
            tokens_seen=step * 100,
            keep_last=2,
        )

    # 仅保留最新的 2 个断点（30 和 40）
    remaining = sorted(p.name for p in tmp_path.glob("step_*.pt"))
    assert remaining == ["step_0000030.pt", "step_0000040.pt"]

    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None and latest.name == "step_0000040.pt"

    restored_model = torch.nn.Linear(8, 4)
    restored_opt = torch.optim.AdamW(restored_model.parameters(), lr=1e-2)
    meta = load_checkpoint(latest, restored_model, restored_opt)
    assert meta["step"] == 40
    assert meta["tokens_seen"] == 4000
    assert torch.allclose(model.weight, restored_model.weight)
