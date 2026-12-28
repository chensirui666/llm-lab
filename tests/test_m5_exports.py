"""M5 现代模型的公开接口与纯 Python 配置入口。"""

import subprocess
import sys
from pathlib import Path

from llm_lab import model

ROOT = Path(__file__).resolve().parents[1]


def test_modern_exports():
    assert {
        "ModernAttention",
        "ModernBlock",
        "ModernLLM",
        "RMSNorm",
        "SwiGLU",
        "apply_rotary_pos_emb",
        "export_to_hf_qwen3",
        "precompute_rope_freqs",
        "repeat_kv",
        "rotate_half",
        "to_hf_qwen3_config",
        "to_hf_qwen3_state_dict",
    } <= set(model.__all__)


def test_loading_modern_configs_does_not_load_torch_or_transformers():
    code = """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from llm_lab.model import ModelConfig
assert 'llm_lab.model.hf_export' not in sys.modules
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
for name in ('tiny_15m', 'base_64m'):
    config = ModelConfig.from_yaml(Path(sys.argv[2]) / f'{name}.yaml')
    assert config.name == name
    assert 'torch' not in sys.modules
    assert 'transformers' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code, str(ROOT / "src"), str(ROOT / "configs/model")],
        check=True,
    )
