"""冻结 M1 词表，流式打包小端 uint16 语料并抽样回读。"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator, Sequence
from itertools import islice, zip_longest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic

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
    batch_size: int = 2048,
    *,
    forbid_all_special_tokens: bool = False,
) -> dict:
    """按文档顺序写入正文和一个 EOS。总数、领域 Token 数与 bytes_per_token 均含 EOS。"""
    return _pack([jsonl_path], tokenizer_path, output_bin, eos_token_id, batch_size,
                 legacy=True, forbid_all_special_tokens=forbid_all_special_tokens)


def pack_jsonl_files_to_bin(
    jsonl_paths: Sequence[Path],
    tokenizer_path: Path,
    output_bin: Path,
    eos_token_id: int = EOS_TOKEN_ID,
    batch_size: int = 2048,
    *,
    forbid_all_special_tokens: bool = False,
) -> dict:
    """按传入顺序打包多个文件，source_sha256 覆盖顺序拼接的原始字节。"""
    return _pack(jsonl_paths, tokenizer_path, output_bin, eos_token_id, batch_size,
                 legacy=False, forbid_all_special_tokens=forbid_all_special_tokens)


def _documents(
    paths: Sequence[Path], source_hash=None,
) -> Iterator[tuple[Path, int, str, str]]:
    for path in paths:
        with path.open("rb") as source:
            for line_no, line in enumerate(source, 1):
                if source_hash is not None:
                    source_hash.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise TypeError(f"{path}:{line_no} 缺少字符串 text")
                category = row.get("category", row.get("domain", "unknown"))
                if not isinstance(category, str) or not category:
                    raise ValueError(f"{path}:{line_no} 无效的 category")
                yield path, line_no, category, row["text"]


def _load_codec(tokenizer_path: Path, eos_token_id: int) -> tuple[TokenizerAdapter, str]:
    if tokenizer_path.is_dir():
        tokenizer_path = tokenizer_path / "tokenizer.json"
    tok, digest = _read_tokenizer(tokenizer_path)
    if not 0 <= eos_token_id < len(tok.vocab):
        raise ValueError("eos_token_id 超出词表范围")
    return tok, digest


def _pack(
    paths: Sequence[Path],
    tokenizer_path: Path,
    output_bin: Path,
    eos_token_id: int,
    batch_size: int,
    *,
    legacy: bool,
    forbid_all_special_tokens: bool,
) -> dict:
    if not paths:
        raise ValueError("至少需要一个 JSONL 文件")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    tok, digest = _load_codec(tokenizer_path, eos_token_id)
    output_bin.parent.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256()
    bin_hash = hashlib.sha256()
    by_category = {}
    started = last_log = monotonic()
    documents = _documents(paths, source_hash)
    forbidden = set(SPECIAL_TOKEN_TO_ID.values())
    with TemporaryDirectory(dir=output_bin.parent) as tmp:
        staged = Path(tmp) / "tokens.bin"
        with staged.open("wb") as dest:
            while batch := list(islice(documents, batch_size)):
                texts = [text for _, _, _, text in batch]
                for row, ids in zip(batch, tok.encode_batch(texts), strict=True):
                    path, line_no, category, text = row
                    if forbid_all_special_tokens and not forbidden.isdisjoint(ids):
                        raise ValueError(f"{path}:{line_no} 正文含保留控制符 (special_token)")
                    if eos_token_id in ids:
                        raise ValueError(f"{path}:{line_no} 正文含 EOS，无法区分文档边界")
                    ids.append(eos_token_id)
                    data = np.asarray(ids, dtype="<u2")
                    dest.write(data)
                    if not legacy:
                        bin_hash.update(data)
                    bucket = by_category.setdefault(
                        category, {"docs": 0, "utf8_bytes": 0, "tokens": 0}
                    )
                    bucket["docs"] += 1
                    bucket["utf8_bytes"] += len(text.encode("utf-8"))
                    bucket["tokens"] += len(ids)
                now = monotonic()
                if not legacy and (last_log == started or now - last_log >= 10):
                    docs = sum(b["docs"] for b in by_category.values())
                    tokens = dest.tell() // 2
                    rate = tokens / max(now - started, 1e-9)
                    print(f"已打包 {docs:,} 篇，{tokens:,} Token，{rate:,.0f} Token/s", flush=True)
                    last_log = now

        if not by_category:
            raise ValueError(f"{paths[0] if legacy else paths} 没有文档")
        total_tokens = sum(b["tokens"] for b in by_category.values())
        utf8_bytes = sum(b["utf8_bytes"] for b in by_category.values())
        meta = {
            "dtype": "uint16",
            "byte_order": "little",
            "vocab_size": len(tok.vocab),
            "eos_token_id": eos_token_id,
            "tokenizer_sha256": digest,
            "source_jsonl": str(paths[0]) if legacy else [str(p) for p in paths],
            "source_sha256": source_hash.hexdigest(),
            "docs": sum(b["docs"] for b in by_category.values()),
            "total_tokens": total_tokens,
            "utf8_bytes": utf8_bytes,
            "bytes_per_token": utf8_bytes / total_tokens,
            "bytes_per_token_includes_eos": True,
            "by_category": by_category,
        }
        if not legacy:
            meta["bin_sha256"] = bin_hash.hexdigest()
        staged_meta = staged.with_suffix(".meta.json")
        staged_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish_pair(staged, staged_meta, output_bin, output_bin.with_suffix(".meta.json"))
    return meta


def publish_pair(staged: Path, staged_meta: Path, output: Path, output_meta: Path) -> None:
    """在同一文件系统分别原子替换元数据与正文，正文替换失败时回滚元数据。"""
    # 只备份小文件，避免复制数 GB 的旧语料或要求 Drive 支持硬链接。
    with TemporaryDirectory(dir=output_meta.parent) as tmp:
        backup = Path(tmp) / "previous.meta.json"
        if output_meta.exists():
            copyfile(output_meta, backup)
        staged_meta.replace(output_meta)
        try:
            staged.replace(output)
        except OSError:
            if backup.exists():
                backup.replace(output_meta)
            else:
                output_meta.unlink()
            raise


def _eos_positions(tokens: np.memmap, eos_token_id: int, vocab_size: int) -> Iterator[int]:
    # 限制每次比较的布尔数组大小，避免为十亿个 Token 一次性分配掩码。
    block_size = 4 * 1024**2
    for offset in range(0, len(tokens), block_size):
        block = tokens[offset : offset + block_size]
        if int(block.max()) >= vocab_size:
            raise ValueError(f"从偏移 {offset} 开始的块中存在超出词表范围的 Token ID")
        for pos in np.flatnonzero(block == eos_token_id):
            yield offset + int(pos)


def verify_packed_bin_samples(
    bin_path: Path,
    jsonl_paths: Sequence[Path],
    tokenizer_path: Path,
    num_samples: int = 64,
    eos_token_id: int = EOS_TOKEN_ID,
    seed: int = 42,
) -> dict:
    """独立于 meta，核对篇数和尾部 EOS，并均匀抽篇比对原文与解码字节。"""
    if not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError("num_samples 必须为正整数")
    size = bin_path.stat().st_size
    if not size or size % 2:
        raise ValueError(f"{bin_path} 为空或不是完整的 uint16 文件")
    tok, _ = _load_codec(tokenizer_path, eos_token_id)
    tokens = np.memmap(bin_path, dtype="<u2", mode="r")
    if tokens[-1] != eos_token_id:
        raise ValueError(f"{bin_path} 末尾缺少 EOS")

    # 两个流逐篇对齐，通过蓄水池抽样只保留选中的原文和区间，最后再解码。
    rng = random.Random(seed)
    samples = []
    start = 0
    ends = _eos_positions(tokens, eos_token_id, len(tok.vocab))
    try:
        for n, (row, end) in enumerate(zip_longest(_documents(jsonl_paths), ends), 1):
            if row is None or end is None:
                raise ValueError(f"{bin_path} 的 EOS 数与 JSONL 文档数不符，首次差异在第 {n} 篇")
            slot = n - 1 if n <= num_samples else rng.randrange(n)
            if slot < num_samples:
                if slot == len(samples):
                    samples.append((row, start, end))
                else:
                    samples[slot] = (row, start, end)
            start = end + 1
    except TypeError as exc:
        raise ValueError(str(exc)) from exc

    for (path, line_no, _, text), start, end in samples:
        decoded = tok.decode(tokens[start:end].tolist())
        if decoded.encode("utf-8") != text.encode("utf-8"):
            raise ValueError(f"{path}:{line_no} 原文与 {bin_path} 回读解码的 UTF-8 字节不符")
    return {"checked": len(samples), "passed": True}
