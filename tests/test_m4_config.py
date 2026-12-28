"""M4 经典配置与模型包的惰性导出。"""

import subprocess
import sys
from pathlib import Path

from llm_lab import model

ROOT = Path(__file__).resolve().parents[1]


def test_tiny_classic_config():
    config = model.ModelConfig.from_yaml(ROOT / "configs/model/tiny_15m_classic.yaml")
    assert config.head_dim == 64
    assert config.to_dict() == {
        "name": "tiny_15m_classic",
        "vocab_size": 12288,
        "hidden_size": 384,
        "num_hidden_layers": 6,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "intermediate_size": 1536,
        "max_seq_len": 512,
        "rope_theta": 1_000_000.0,
        "rms_norm_eps": 1e-6,
        "use_qk_norm": True,
        "attention_bias": True,
        "mlp_bias": True,
        "dropout": 0.1,
        "tie_word_embeddings": True,
        "initializer_range": 0.02,
    }


def test_classic_exports():
    assert {"ClassicFFN", "GPTClassicBlock", "GPTClassic"} <= set(model.__all__)


def test_loading_classic_config_does_not_load_torch():
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from llm_lab.model import ModelConfig
assert 'torch' not in sys.modules
ModelConfig.from_yaml(sys.argv[2])
assert 'torch' not in sys.modules
"""
    config = ROOT / "configs/model/tiny_15m_classic.yaml"
    subprocess.run([sys.executable, "-I", "-c", code, str(ROOT / "src"), str(config)], check=True)
