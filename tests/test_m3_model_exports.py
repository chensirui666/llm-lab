"""模型包的公开接口与纯 Python 配置入口。"""

import subprocess
import sys
from pathlib import Path

from llm_lab import model


def test_model_exports():
    assert {
        "ModelConfig",
        "MinimalLM",
        "LMOutput",
        "init_lm_weights",
        "CausalSelfAttention",
        "scaled_dot_product_attention_manual",
    } <= set(model.__all__)


def test_importing_config_does_not_load_torch():
    # pytest 收集其他测试时可能已加载 torch，必须在新解释器里检查。
    src = Path(__file__).resolve().parents[1] / "src"
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from llm_lab.model import ModelConfig
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(src)], check=True)
