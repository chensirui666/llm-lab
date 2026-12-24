"""M1 定稿词表与小端 uint16 语料打包。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from llm_lab.tokenizer import EOS_TOKEN, EOS_TOKEN_ID, SPECIAL_TOKEN_TO_ID, SPECIAL_TOKENS
from llm_lab.tokenizer.eval import TokenizerAdapter


def _read_tokenizer(path: Path) -> tuple[TokenizerAdapter, str]:
    # 从同一份字节加载并取指纹，保证元数据标识的就是实际编码所用的词表。
    raw = path.read_bytes()
    tok = TokenizerAdapter(Tokenizer.from_str(raw.decode("utf-8")))
    size = len(tok.vocab)
    if not 0 < size <= 65535:
        raise ValueError(f"uint16 打包要求 0 < vocab_size <= 65535，实际为 {size}")
    if set(tok.vocab.values()) != set(range(size)):
        raise ValueError("词表 ID 必须从 0 开始连续排列")
    return tok, hashlib.sha256(raw).hexdigest()


def _validate_frozen(directory: Path) -> dict:
    path = directory / "tokenizer.json"
    tok, digest = _read_tokenizer(path)
    spec = json.loads(path.read_bytes())
    config = json.loads((directory / "tokenizer_config.json").read_bytes())
    size = len(tok.vocab)
    meta_path = directory / "train_meta.json"
    meta = json.loads(meta_path.read_bytes()) if meta_path.exists() else {}
    for record in (config, meta):
        if record.get("vocab_size", size) != size:
            raise ValueError(f"vocab_size 与实际词表大小 {size} 不符")
        if record.get("tokenizer_sha256", digest) != digest:
            raise ValueError("tokenizer.json 的 SHA-256 与记录不符")

    added = [item for item in spec["added_tokens"] if item["special"]]
    expected_decoder = {
        str(item["id"]): {k: v for k, v in item.items() if k != "id"} for item in added
    }
    if (
        len(added) != len(SPECIAL_TOKENS)
        or {item["content"]: item["id"] for item in added} != SPECIAL_TOKEN_TO_ID
        or config.get("eos_token") != EOS_TOKEN
        or config.get("pad_token") != EOS_TOKEN
        or config.get("additional_special_tokens") != list(SPECIAL_TOKENS[1:])
        or config.get("added_tokens_decoder") != expected_decoder
        or any(tok.vocab.get(s) != i or tok.encode(s) != [i]
               for s, i in SPECIAL_TOKEN_TO_ID.items())
    ):
        raise ValueError("控制符或 ID 与 SPECIAL_TOKENS 协议不符")
    return {"vocab_size": size, "tokenizer_sha256": digest, "eos_token_id": EOS_TOKEN_ID}


def freeze_tokenizer(src_dir: Path, dst_dir: Path = Path("outputs/tokenizer")) -> dict:
    """在同一文件系统校验后整目录原子发布。重复冻结同一版本时保持原文件。"""
    names = ["tokenizer.json", "tokenizer_config.json"]
    if (src_dir / "train_meta.json").is_file():
        names.append("train_meta.json")
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst_dir.parent) as tmp:
        stage = Path(tmp) / "tokenizer"
        stage.mkdir()
        for name in names:
            raw = (src_dir / name).read_bytes()
            target = stage / name
            target.write_bytes(raw)
            if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(raw).digest():
                raise ValueError(f"{name} 复制后 SHA-256 不一致")
        info = _validate_frozen(stage)
        if dst_dir.is_dir() and any(dst_dir.iterdir()):
            # 非空目录无法用 POSIX rename 原子覆盖，防止新旧词表混用。
            if (dst_dir / "train_meta.json").exists() != ("train_meta.json" in names) or any(
                not (dst_dir / name).is_file()
                or (dst_dir / name).read_bytes() != (stage / name).read_bytes()
                for name in names
            ):
                raise FileExistsError(f"{dst_dir} 已有不同的冻结版本，请指定新的冻结目录")
        else:
            stage.replace(dst_dir)
    return info


def pack_jsonl_to_bin(
    jsonl_path: Path,
    tokenizer_path: Path,
    output_bin: Path,
    eos_token_id: int = EOS_TOKEN_ID,
) -> dict:
    """按文档顺序写入正文和一个 EOS。总数、领域 Token 数与 bytes_per_token 均含 EOS。"""
    if tokenizer_path.is_dir():
        tokenizer_path = tokenizer_path / "tokenizer.json"
    tok, digest = _read_tokenizer(tokenizer_path)
    if not 0 <= eos_token_id < len(tok.vocab):
        raise ValueError("eos_token_id 超出词表范围")

    output_bin.parent.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256()
    by_category = {}
    with TemporaryDirectory(dir=output_bin.parent) as tmp:
        staged = Path(tmp) / output_bin.name
        with jsonl_path.open("rb") as source, staged.open("wb") as dest:
            for line_no, line in enumerate(source, 1):
                source_hash.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise TypeError(f"{jsonl_path}:{line_no} 缺少字符串 text")
                category = row.get("category", row.get("domain", "unknown"))
                if not isinstance(category, str) or not category:
                    raise ValueError(f"{jsonl_path}:{line_no} 无效的 category")
                text = row["text"]
                ids = tok.encode(text)
                if eos_token_id in ids:
                    raise ValueError(f"{jsonl_path}:{line_no} 正文含 EOS，无法区分文档边界")
                ids.append(eos_token_id)
                dest.write(np.asarray(ids, dtype="<u2").tobytes())
                bucket = by_category.setdefault(category, {"docs": 0, "utf8_bytes": 0, "tokens": 0})
                bucket["docs"] += 1
                bucket["utf8_bytes"] += len(text.encode("utf-8"))
                bucket["tokens"] += len(ids)

        if not by_category:
            raise ValueError(f"{jsonl_path} 没有文档")
        total_tokens = sum(b["tokens"] for b in by_category.values())
        utf8_bytes = sum(b["utf8_bytes"] for b in by_category.values())
        meta = {
            "dtype": "uint16",
            "byte_order": "little",
            "vocab_size": len(tok.vocab),
            "eos_token_id": eos_token_id,
            "tokenizer_sha256": digest,
            "source_jsonl": str(jsonl_path),
            "source_sha256": source_hash.hexdigest(),
            "docs": sum(b["docs"] for b in by_category.values()),
            "total_tokens": total_tokens,
            "utf8_bytes": utf8_bytes,
            "bytes_per_token": utf8_bytes / total_tokens,
            "bytes_per_token_includes_eos": True,
            "by_category": by_category,
        }
        staged_meta = staged.with_suffix(".meta.json")
        staged_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(output_bin)
        staged_meta.replace(output_bin.with_suffix(".meta.json"))
    return meta
