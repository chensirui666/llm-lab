"""纯 Python 模型配置加载与校验。"""

from pathlib import Path

import pytest

from llm_lab.model import ModelConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "model"


def test_tiny_config_matches_defaults() -> None:
    config = ModelConfig.from_yaml(CONFIG_DIR / "tiny_15m.yaml")
    assert config == ModelConfig()
    assert config.head_dim == 64
    assert config.to_dict() == {
        "name": "tiny_15m",
        "vocab_size": 12288,
        "hidden_size": 384,
        "num_hidden_layers": 6,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "intermediate_size": 1024,
        "max_seq_len": 512,
        "rope_theta": 1_000_000.0,
        "rms_norm_eps": 1e-6,
        "use_qk_norm": True,
        "attention_bias": False,
        "mlp_bias": False,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "initializer_range": 0.02,
    }


def test_base_config() -> None:
    config = ModelConfig.from_yaml(str(CONFIG_DIR / "base_64m.yaml"))
    assert config == ModelConfig(
        name="base_64m",
        hidden_size=768,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=4,
        intermediate_size=2048,
        max_seq_len=2048,
    )
    assert config.head_dim == 96
    assert ModelConfig(**config.to_dict()) == config


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("vocab_size", 0),
        ("hidden_size", -1),
        ("num_hidden_layers", 1.5),
        ("num_attention_heads", 0),
        ("num_key_value_heads", 0),
        ("intermediate_size", True),
        ("max_seq_len", -1),
        ("hidden_size", 385),
        ("num_key_value_heads", 4),
        ("rope_theta", 0),
        ("rms_norm_eps", -1e-6),
        ("initializer_range", 0.0),
        ("initializer_range", float("inf")),
        ("dropout", -0.01),
        ("dropout", 1.0),
        ("dropout", float("nan")),
    ],
)
def test_invalid_config(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        ModelConfig(**{key: value})


def test_unknown_yaml_key(tmp_path: Path) -> None:
    path = tmp_path / "model.yaml"
    path.write_text("hidden_szie: 384\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hidden_szie"):
        ModelConfig.from_yaml(path)
