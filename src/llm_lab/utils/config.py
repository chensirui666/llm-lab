"""YAML 配置读取、合并与实验快照保存。"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取单个 YAML 配置文件。"""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def get_git_commit() -> str:
    """获取当前 Git Commit 短哈希；非 Git 目录时返回 'unknown'。"""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return "unknown"


def save_config_snapshot(
    config: dict[str, Any],
    output_dir: str | Path,
    filename: str = "config_snapshot.yaml",
) -> Path:
    """将本次实验的完整配置连同 Git Commit 和时间戳一起归档，确保实验可追溯。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "_meta": {
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit(),
        },
        **config,
    }
    target = out_dir / filename
    with target.open("w", encoding="utf-8") as f:
        yaml.safe_dump(snapshot, f, allow_unicode=True, sort_keys=False)
    return target
