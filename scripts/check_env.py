"""一键检查当前运行环境（本地 Apple M5 或 Google Colab GPU）。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from llm_lab.utils import detect_runtime, get_git_commit, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="检查 llm-lab 运行环境与模型配置")
    parser.add_argument(
        "--model-config",
        type=str,
        default="configs/model/base_64m.yaml",
        help="要校验的模型配置文件路径",
    )
    args = parser.parse_args()

    env = detect_runtime()
    print("=== llm-lab 环境自检 ===")
    print(f"PyTorch 版本 : {torch.__version__}")
    print(f"Git Commit   : {get_git_commit()}")
    print(f"运行时配置   : {env.summary()}")

    # 做一次极简张量矩阵乘验证设备真正可用
    x = torch.randn(32, 32, device=env.device)
    with env.autocast():
        y = x @ x.T
    print(f"设备冒烟矩阵乘: OK (output shape={tuple(y.shape)}, dtype={y.dtype})")

    cfg_path = Path(args.model_config)
    if cfg_path.exists():
        cfg = load_yaml(cfg_path)
        print(f"已加载配置   : {cfg_path} -> name={cfg.get('name')}, "
              f"layers={cfg.get('num_hidden_layers')}, hidden={cfg.get('hidden_size')}, "
              f"vocab={cfg.get('vocab_size')}")


if __name__ == "__main__":
    main()
