"""训练 M1 的 ByteLevel BPE，保留可跨版本加载的 Hugging Face JSON。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from .special_tokens import EOS_TOKEN, SPECIAL_TOKEN_TO_ID, SPECIAL_TOKENS

# 数字没有量词，其他分支均排除数字。用 Unicode 字符集交集分开汉字和外文，
# 让换行与下一行的缩进也各自独立学习合并。
PRETOKENIZE_PATTERN = (
    r"\p{N}|(?i:['’](?:s|t|re|ve|m|ll|d))"
    r"|[\p{L}&&\p{Han}]+|[\p{L}&&\P{Han}]+"
    r"|[^\s\p{L}\p{N}]+|[\r\n]+|[^\S\r\n]+"
)


@dataclass(frozen=True)
class TrainedBPE:
    """本机可评测的分词器和训练器原始 JSON。1.0 重新序列化会改写 ByteLevel。"""

    tokenizer: Tokenizer
    tokenizer_json: str
    trainer_version: str


def _train(texts: Iterable[str], vocab_size: int) -> str:
    from tokenizers.trainers import BpeTrainer

    tok = Tokenizer(models.BPE())
    tok.normalizer = None
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(tokenizers.Regex(PRETOKENIZE_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=list(SPECIAL_TOKENS),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok.to_str(pretty=True)


def _train_isolated(texts: Iterable[str], vocab_size: int) -> tuple[str, str]:
    """1.0 只提供推理接口。单独加载带 trainer 的 0.x，避免混用两版 Rust 扩展。"""
    root = Path(sys.prefix) / "bpe-trainer"
    if not (root / "tokenizers").is_dir():
        raise RuntimeError(
            "当前 tokenizers 没有 BpeTrainer，请在当前虚拟环境中安装独立训练依赖："
            f"uv pip install --no-deps --target {root} tokenizers==0.23.2"
        )
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONPATH": os.pathsep.join([str(root), str(Path(__file__).parents[2])]),
    }
    # 每行一个 JSON 字符串，保留正文内的换行、空白及文档边界。输出只暂存词表。
    worker = (
        "import json, sys, tokenizers\n"
        "from llm_lab.tokenizer.bpe import _train\n"
        "print(tokenizers.__version__)\n"
        "print(_train(map(json.loads, sys.stdin.buffer), int(sys.argv[1])))"
    )
    with TemporaryFile() as output:
        with subprocess.Popen(
            [sys.executable, "-c", worker, str(vocab_size)],
            stdin=subprocess.PIPE, stdout=output, env=env,
        ) as proc:
            with proc.stdin as stream:
                for text in texts:
                    stream.write((json.dumps(text, ensure_ascii=False) + "\n").encode("utf-8"))
            if proc.wait():
                raise RuntimeError(f"BPE 训练进程失败，退出码 {proc.returncode}")
        output.seek(0)
        version = output.readline().decode().strip()
        return output.read().decode("utf-8").strip(), version


def train_bpe_tokenizer(texts: Iterable[str], vocab_size: int) -> TrainedBPE:
    """按篇消费一次输入，并用本机运行时校验实际词表和控制符协议。"""
    if vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError("词表至少需容纳 256 个字节和 12 个控制符")
    if hasattr(Tokenizer, "train_from_iterator"):
        raw, version = _train(texts, vocab_size), tokenizers.__version__
    else:
        raw, version = _train_isolated(texts, vocab_size)
    tok = Tokenizer.from_str(raw)
    codec = tok.compile() if hasattr(tok, "compile") else tok
    vocab = codec.get_vocab()
    if len(vocab) != vocab_size:
        raise ValueError(f"实际词表大小 {len(vocab)}，目标 {vocab_size}，请检查训练语料")
    registered = {
        item["content"]: item["id"] for item in json.loads(raw)["added_tokens"] if item["special"]
    }
    if registered != SPECIAL_TOKEN_TO_ID or any(
        vocab.get(token) != i or codec.encode(token, add_special_tokens=False).ids != [i]
        for token, i in SPECIAL_TOKEN_TO_ID.items()
    ):
        raise ValueError("控制符注册或 ID 与固定协议不符")
    return TrainedBPE(tok, raw, version)


def save_tokenizer(trained: TrainedBPE, output_dir: str | Path) -> None:
    """写出原始两段式预切分配置和 PreTrainedTokenizerFast 的配套配置。"""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    added = json.loads(trained.tokenizer_json)["added_tokens"]
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": EOS_TOKEN,
        "pad_token": EOS_TOKEN,
        "bos_token": None,
        "unk_token": None,
        "additional_special_tokens": list(SPECIAL_TOKENS[1:]),
        "added_tokens_decoder": {
            str(item["id"]): {k: v for k, v in item.items() if k != "id"} for item in added
        },
        "clean_up_tokenization_spaces": False,
    }
    (directory / "tokenizer.json").write_text(trained.tokenizer_json + "\n", encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_tokenizer(path: str | Path) -> Tokenizer:
    """从目录或 tokenizer.json 加载本机 Tokenizer，供阶段 2 直接评测。"""
    path = Path(path)
    return Tokenizer.from_file(str(path / "tokenizer.json" if path.is_dir() else path))
