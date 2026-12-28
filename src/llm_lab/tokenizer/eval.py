"""M1 只读分词器评测。除 embedding_ratio（百分数）外，所有 rate 均为 0～1。"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from copy import copy
from pathlib import Path

import yaml
from tokenizers import Tokenizer

from .special_tokens import EOS_TOKEN, SPECIAL_TOKEN_TO_ID, SPECIAL_TOKENS

DOMAINS = ("zh_general", "zh_wiki", "code", "en_general", "math")
ZH_DOMAINS = ("zh_general", "zh_wiki")
DEFAULT_MODEL_CONFIG = Path("configs/model/base_64m.yaml")
HANZI_PATH = Path(__file__).with_name("common_hanzi_3500.txt")

_START, _END, _THINK, _THOUGHT, _CALL, _CALLED, _RESP, _RESPONDED = SPECIAL_TOKENS[1:9]
_SPECIAL_PATTERN = re.compile("|".join(map(re.escape, SPECIAL_TOKENS)))

# 每条均做无损往返。数字与控制符还要核对分词边界及 ID。
BOUNDARY_CASES = (
    ("生僻字与繁体", "龘靐爨鬱"),
    ("生僻字与繁体", "𠮷野家与𠀀"),
    ("生僻字与繁体", "臺灣的軟體與網路"),
    ("生僻字与繁体", "香港嘅街坊喺邊度？"),
    ("生僻字与繁体", "龍龙、發发、髮发"),
    ("Emoji 与数学符号", "🚀👨‍👩‍👧‍👦✨"),
    ("Emoji 与数学符号", "👩🏽‍💻👍🏻"),
    ("Emoji 与数学符号", "🇨🇳🏳️‍🌈"),
    ("Emoji 与数学符号", "∑∫≠≤π"),
    ("Emoji 与数学符号", "∀x∈ℝ，√(x²)=|x|"),
    ("数字与算术", "2026"),
    ("数字与算术", "20261223"),
    ("数字与算术", "3.1415926"),
    ("数字与算术", "-0042 × 17 ÷ 2"),
    ("数字与算术", "1234 + 5678 = 6912"),
    ("代码缩进与转义", "def f(x):\n    if x:\n        return x\n\n    return 0\n"),
    ("代码缩进与转义", "if ok:\n\tprint('yes')\n"),
    ("代码缩进与转义", r'pattern = r"^\d+\s+\w+$"'),
    ("代码缩进与转义", r'print("a\tb\n\"c\"")'),
    ("代码缩进与转义", r'{"a":[1,{"b":"x\ny"}],"ok":true}'),
    ("Special Tokens", "".join(SPECIAL_TOKENS)),
    (
        "Special Tokens",
        (
            f"{_START}user\n你好{_END}\n{_START}assistant\n"
            f"{_THINK}查一下{_THOUGHT}{_CALL}{{}}{_CALLED}{_RESP}好{_RESPONDED}{_END}{EOS_TOKEN}"
        ),
    ),
    ("Special Tokens", f"{_THINK}{_CALL}搜索{_CALLED}{_THOUGHT}"),
    ("Special Tokens", f"甲{EOS_TOKEN}{EOS_TOKEN}乙"),
    ("Special Tokens", "前" + "中".join(SPECIAL_TOKENS[9:]) + "后"),
    ("极端空白与边界", ""),
    ("极端空白与边界", "    "),
    ("极端空白与边界", "\n\n\n"),
    ("极端空白与边界", "\t \r\n\u00a0\u3000\t "),
    ("极端空白与边界", " ＡA，,０0！!　"),
)

INSPECTION_SAMPLES = {
    "现代中文": "地球绕着太阳公转，一周大约需要一年。",
    "Python": "def square(x):\n    return x * x\n",
    "数学": r"若 $x=2026$，求 $\frac{x+1234}{25}$ 的值。",
    "工具对话": f"🤔{_THINK}查天气{_THOUGHT}{_CALL}" + '{"city":"北京"}' + _CALLED,
}


def _is_hanzi(ch: str) -> bool:
    return unicodedata.name(ch, "").startswith(
        ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
    )


def load_common_hanzi(path: str | Path = HANZI_PATH) -> str:
    """按原序读取，不以去重或截断掩盖字表损坏。"""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    chars = "".join("".join(line.split()) for line in lines if not line.lstrip().startswith("#"))
    if len(chars) != 3500 or len(set(chars)) != 3500 or not all(map(_is_hanzi, chars)):
        raise ValueError("一级字表必须恰含 3500 个互不重复的 CJK 汉字")
    return chars


def estimate_dense_model_params(model_config: dict, vocab_size: int) -> dict:
    """无偏置 GQA + SwiGLU，Q/K 各自的归一化权重跨头共享。"""
    cfg = model_config
    h, heads, kv = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    if cfg.get("attention_bias") or cfg.get("mlp_bias"):
        raise ValueError("只支持无 bias 的 M5 稠密模型")
    if min(h, heads, kv, vocab_size) <= 0 or h % heads or heads % kv:
        raise ValueError("词表与维度须为正，hidden_size、注意力头数、KV 头数须依次整除")
    d = h // heads
    attention = 2 * h * h + 2 * h * kv * d  # Q、O 全宽，K、V 仅 kv 个头
    swiglu = 3 * h * cfg["intermediate_size"]
    norms = 2 * h + (2 * d if cfg["use_qk_norm"] else 0)
    transformer = cfg["num_hidden_layers"] * (attention + swiglu + norms) + h
    embedding = vocab_size * h
    lm_head = 0 if cfg["tie_word_embeddings"] else embedding
    total = transformer + embedding + lm_head
    return {
        "embedding_params": embedding,
        "lm_head_params": lm_head,
        "transformer_params": transformer,
        "total_params": total,
        "embedding_ratio": 100 * embedding / total,
    }


def _byte_alphabet() -> dict[str, int]:
    """逆转 GPT-2 ByteLevel 映射。单独 decode 非 ASCII 字节会得到 U+FFFD。"""
    visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
    hidden = sorted(set(range(256)) - visible)
    return {chr(b): b for b in visible} | {chr(256 + i): b for i, b in enumerate(hidden)}


_BYTE_VALUES = _byte_alphabet()


class TokenizerAdapter:
    """隔离 HF 0.x / 1.x 差异。固定关闭截断、补齐和自动插入的控制符。"""

    def __init__(self, source: str | Path | Tokenizer):
        tok = Tokenizer.from_file(str(source)) if isinstance(source, (str, Path)) else source
        if tok.padding is not None or tok.truncation is not None:
            tok = copy(tok)
            if hasattr(tok, "compile"):
                tok.padding = tok.truncation = None
            else:
                tok.no_padding()
                tok.no_truncation()
        self.codec = tok.compile() if hasattr(tok, "compile") else tok
        self.vocab = self.codec.get_vocab()
        spec = json.loads(tok.to_str())
        self.specials = {t["content"] for t in spec.get("added_tokens", []) if t["special"]}
        decoder = spec.get("decoder") or {}
        types = {d["type"] for d in decoder.get("decoders", [decoder]) if d}
        self.byte_level = "ByteLevel" in types
        self.byte_fallback = "ByteFallback" in types

    def encode(self, text: str) -> list[int]:
        return self.codec.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """由 Rust 批量分词，保留输入顺序，文档边界交给打包器处理。"""
        return [item.ids for item in self.codec.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: list[int]) -> str:
        return self.codec.decode(ids, skip_special_tokens=False)

    def piece_bytes(self, token_id: int) -> bytes:
        """保留不完整的 UTF-8 片段。其他解码器按单 ID 解码后的 UTF-8 计。"""
        token = self.codec.id_to_token(token_id)
        if self.byte_level and all(c in _BYTE_VALUES for c in token):
            return bytes(_BYTE_VALUES[c] for c in token)
        if self.byte_fallback and re.fullmatch(r"<0x[0-9a-fA-F]{2}>", token):
            return bytes.fromhex(token[3:5])
        return self.decode([token_id]).encode("utf-8")


def _documents(path: str | Path, *, require_category: bool) -> Iterator[tuple[int, str | None, str]]:
    """逐行读取阶段 1 的 clean JSONL，只编码正文，保留其全部空白。"""
    seen = False
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise TypeError(f"{path}:{line_no} 缺少字符串 text")
            category = row.get("category", row.get("domain"))
            if require_category and category not in DOMAINS:
                raise ValueError(f"{path}:{line_no} 未知领域 {category!r}")
            seen = True
            yield line_no, category, row["text"]
    if not seen:
        raise ValueError(f"{path} 没有文档")


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _special_ids_match(text: str, ids: list[int]) -> bool:
    expected = [SPECIAL_TOKEN_TO_ID[s] for s in _SPECIAL_PATTERN.findall(text)]
    return [i for i in ids if i < len(SPECIAL_TOKENS)] == expected


def _validation(tok: TokenizerAdapter, path: str | Path) -> tuple[dict, Counter, dict]:
    buckets = {key: {"docs": 0, "utf8_bytes": 0, "tokens": 0} for key in (*DOMAINS, "overall")}
    for key in ZH_DOMAINS:
        buckets[key]["hanzi_chars"] = 0
    counts = Counter()
    failures = special_failures = 0
    first = None
    for line, category, text in _documents(path, require_category=True):
        ids = tok.encode(text)
        counts.update(ids)
        if not _special_ids_match(text, ids):
            special_failures += 1
        size = len(text.encode("utf-8"))
        for bucket in (buckets[category], buckets["overall"]):
            bucket["docs"] += 1
            bucket["utf8_bytes"] += size
            bucket["tokens"] += len(ids)
        if category in ZH_DOMAINS:
            buckets[category]["hanzi_chars"] += sum(map(_is_hanzi, text))
        decoded = tok.decode(ids)
        if decoded != text:
            failures += 1
            if first is None:
                first = {"line": line, "category": category, "text": text, "decoded": decoded}

    for key, bucket in buckets.items():
        bucket["bytes_per_token"] = _ratio(bucket["utf8_bytes"], bucket["tokens"])
        if key in ZH_DOMAINS:
            bucket["hanzi_per_token"] = _ratio(bucket["hanzi_chars"], bucket["tokens"])
    # 每个命中 ID 只需查一次。预留控制符本身含数字，不参与逐位检查。
    merged_digits = []
    for token_id in counts:
        if tok.codec.id_to_token(token_id) in SPECIAL_TOKEN_TO_ID:
            continue
        piece = tok.piece_bytes(token_id)
        if len(piece) > 1 and re.search(rb"[0-9]", piece):
            merged_digits.append(token_id)
    return buckets, counts, {
        "val_roundtrip_failures": failures,
        "first_val_failure": first,
        "val_merged_digit_ids": merged_digits,
        "val_special_failure_docs": special_failures,
    }


def _coverage(tok: TokenizerAdapter, counts: Counter) -> dict:
    chars = load_common_hanzi()
    dist = dict.fromkeys(("1", "2", "3", ">=4"), 0)
    examples = []
    dropped = 0
    for ch in chars:
        n = len(tok.encode(ch))
        if n == 0:  # 部分非 ByteLevel 模型会静默丢字，不得算入 >=4。
            dropped += 1
            continue
        dist[str(n) if n < 4 else ">=4"] += 1
        if n > 1 and len(examples) < 10:
            examples.append({"char": ch, "tokens": n})

    raw = non_ascii = 0
    for token_id, count in counts.items():
        piece = tok.piece_bytes(token_id)
        if len(piece) == 1:
            raw += count
            if piece[0] >= 128:
                non_ascii += count
    total = counts.total()
    return {
        "hanzi_3500_single_token_count": dist["1"],
        "hanzi_3500_single_token_rate": dist["1"] / len(chars),
        "hanzi_3500_split_distribution": dist,
        "hanzi_3500_split_examples": examples,
        "hanzi_3500_zero_token_count": dropped,
        "raw_byte_token_count": raw,
        "raw_byte_token_rate": _ratio(raw, total),
        "non_ascii_fallback_byte_count": non_ascii,
        "non_ascii_fallback_byte_rate": _ratio(non_ascii, total),
    }


def _utilization(tok: TokenizerAdapter, counts: Counter, train_path: str | Path | None) -> dict:
    vocab_ids = set(tok.vocab.values())
    result = {
        "val_vocab_hit_count": len(counts),
        "val_vocab_hit_rate": _ratio(len(counts), len(vocab_ids)),
        "train_vocab_size": None,
        "train_zero_count": None,
        "train_zero_rate": None,
        "train_lt5_count": None,
        "undertrained_lt5_rate": None,
    }
    if train_path is not None:
        freq = Counter()
        for _, _, text in _documents(train_path, require_category=False):
            freq.update(tok.encode(text))
        ordinary = vocab_ids - {tok.vocab[s] for s in SPECIAL_TOKENS if s in tok.vocab}
        zero = sum(freq[i] == 0 for i in ordinary)
        lt5 = sum(freq[i] < 5 for i in ordinary)
        result.update(
            train_vocab_size=len(ordinary),
            train_zero_count=zero,
            train_zero_rate=_ratio(zero, len(ordinary)),
            train_lt5_count=lt5,
            undertrained_lt5_rate=_ratio(lt5, len(ordinary)),
        )
    return result


def _boundary_checks(tok: TokenizerAdapter) -> dict:
    special_errors = []
    for symbol, expected in SPECIAL_TOKEN_TO_ID.items():
        ids = tok.encode(symbol)
        registered = symbol in tok.specials
        if not registered or tok.vocab.get(symbol) != expected or ids != [expected]:
            special_errors.append(
                {"token": symbol, "expected_id": expected, "ids": ids, "registered": registered}
            )

    failures = []
    for category, text in BOUNDARY_CASES:
        ids = tok.encode(text)
        decoded = tok.decode(ids)
        errors = []
        if decoded != text:
            errors.append("往返不一致")
        if category == "数字与算术":
            pieces = [tok.decode([i]) for i in ids]
            digits = [p for p in pieces if re.search("[0-9]", p)]
            if digits != re.findall("[0-9]", text) or (text.isdigit() and len(ids) != len(text)):
                errors.append("数字未逐位切分")
        if category == "Special Tokens" and not _special_ids_match(text, ids):
            errors.append("控制符拆分或 ID 不符")
        if errors:
            failures.append({
                "category": category, "text": text, "decoded": decoded, "ids": ids, "errors": errors,
            })
    return {
        "boundary_total": len(BOUNDARY_CASES),
        "boundary_failures": failures,
        "special_token_failures": special_errors,
    }


def _inspect(tok: TokenizerAdapter, text: str) -> str:
    # 半个字不能独立渲染，用 \xNN 保留原字节，避免一排不可区分的替换字符。
    pieces = [tok.piece_bytes(i).decode("utf-8", errors="backslashreplace") for i in tok.encode(text)]
    whitespace = str.maketrans({" ": "·", "\n": "↵", "\t": "⇥"})
    return " | ".join(p.translate(whitespace) for p in pieces)


def evaluate_tokenizer(
    tokenizer: Tokenizer | str | Path,
    val_path: str | Path = "data/clean/val.jsonl",
    *,
    name: str | None = None,
    train_path: str | Path | None = None,
    model_config: dict | str | Path = DEFAULT_MODEL_CONFIG,
) -> dict:
    """一次扫描 val，可选再扫描 train。返回可直接序列化的单套评测结果。"""
    tok = TokenizerAdapter(tokenizer)
    if not isinstance(model_config, dict):
        model_config = yaml.safe_load(Path(model_config).read_text(encoding="utf-8"))
    if name is None:
        name = Path(tokenizer).stem if isinstance(tokenizer, (str, Path)) else "tokenizer"
    compression, counts, checks = _validation(tok, val_path)
    checks.update(_boundary_checks(tok))
    checks["passed"] = not (
        checks["val_roundtrip_failures"]
        or checks["val_merged_digit_ids"]
        or checks["val_special_failure_docs"]
        or checks["boundary_failures"]
        or checks["special_token_failures"]
    )
    size = len(tok.vocab)
    return {
        "name": name,
        "vocab_size": size,
        "compression": compression,
        "coverage": _coverage(tok, counts),
        "model": estimate_dense_model_params(model_config, size),
        "utilization": _utilization(tok, counts, train_path),
        "correctness": checks,
        "inspection": {key: _inspect(tok, text) for key, text in INSPECTION_SAMPLES.items()},
    }


def _fmt(value: float | None, spec: str = ".2%") -> str:
    return "—" if value is None else format(value, spec)


def _table(headers: list[str], rows: list[list]) -> str:
    def row(cells):
        return "| " + " | ".join(str(v).replace("|", r"\|") for v in cells) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *map(row, rows)])


def render_markdown_report(results: list[dict]) -> str:
    """将同一验证集上的多套结果排成可直接审阅的对照表。"""
    if not results:
        raise ValueError("至少需要一套评测结果")
    summary, domains, coverage, usage, checks, details = [], [], [], [], [], []
    for result in results:
        name = result["name"]
        comp, cov = result["compression"], result["coverage"]
        model, util, check = result["model"], result["utilization"], result["correctness"]
        status = "通过" if check["passed"] else "**失败**"
        summary.append([
            name, result["vocab_size"], _fmt(comp["overall"]["bytes_per_token"], ".3f"),
            _fmt(cov["hanzi_3500_single_token_rate"]), _fmt(util["val_vocab_hit_rate"]),
            _fmt(model["embedding_params"] / 1e6, ".3f"), f'{model["embedding_ratio"]:.2f}%',
            f'{model["total_params"]:,}', status,
        ])
        for key, bucket in comp.items():
            domains.append([
                name, key, bucket["docs"], bucket["utf8_bytes"], bucket["tokens"],
                _fmt(bucket["bytes_per_token"], ".3f"), bucket.get("hanzi_chars", "—"),
                _fmt(bucket.get("hanzi_per_token"), ".3f"),
            ])
        dist = cov["hanzi_3500_split_distribution"]
        coverage.append([
            name, dist["1"], dist["2"], dist["3"], dist[">=4"], cov["hanzi_3500_zero_token_count"],
            _fmt(cov["raw_byte_token_rate"]), _fmt(cov["non_ascii_fallback_byte_rate"]),
            "、".join(f'{x["char"]}({x["tokens"]})' for x in cov["hanzi_3500_split_examples"]) or "—",
        ])
        usage.append([
            name, util["val_vocab_hit_count"], _fmt(util["val_vocab_hit_rate"]),
            _fmt(util["train_vocab_size"], "d"), _fmt(util["train_zero_count"], "d"),
            _fmt(util["train_zero_rate"]), _fmt(util["train_lt5_count"], "d"),
            _fmt(util["undertrained_lt5_rate"]),
        ])
        failures = check["boundary_failures"]
        special = check["special_token_failures"]
        checks.append([
            name, f'{check["val_roundtrip_failures"]}/{comp["overall"]["docs"]}',
            f'{len(failures)}/{check["boundary_total"]}', f"{len(special)}/{len(SPECIAL_TOKENS)}",
            status,
        ])
        if first := check["first_val_failure"]:
            details.append(f'- {name} 首次往返失败在 val 第 {first["line"]} 行（{first["category"]}），原文与解码见 JSON。')
        if merged := check["val_merged_digit_ids"]:
            details.append(f"- {name} · val 中数字未逐位切分，涉及 {len(merged)} 个词表项，ID 见 JSON。")
        if affected := check["val_special_failure_docs"]:
            details.append(f"- {name} · val 中有 {affected} 篇文档的控制符拆分或 ID 不符。")
        for case in failures:
            sample = json.dumps(case["text"], ensure_ascii=False)
            details.append(f'- {name} · {case["category"]} · {"、".join(case["errors"])} `{sample}`')
        for item in special:
            details.append(f'- {name} · `{item["token"]}` 应为 ID {item["expected_id"]}，实际编码 `{item["ids"]}`，已注册为特殊符号 {item["registered"]}。')

    sections = [
        "# M1 分词器评测对比",
        "## 核心总表",
        _table(["方案", "词表", "B/Token ↑", "单字完整率 ↑", "val 命中率 ↑", "Embedding (M)",
                "Embedding 占比", "总参数", "硬红线"], summary),
        ("Embedding 占比为输入嵌入参数除以总参数。未共享时，独立 LM Head 另计入总参数。"
        "“—”表示未提供数据、不适用或分母为零。"),
        "## 分领域压缩效率",
        _table(["方案", "领域", "文档", "UTF-8 字节", "Token", "B/Token ↑", "汉字", "汉字/Token ↑"], domains),
        ("仅编码正文，不追加 EOS。B/Token 为总 UTF-8 字节数除以总 Token 数，overall 汇总后再相除。"
        "中文两桶的汉字/Token 为 CJK 汉字总数除以该桶全部 Token 数，分母含标点和外文。"),
        "## 常用汉字覆盖与字节退化",
        _table(["方案", "1 个", "2 个", "3 个", "≥4 个", "丢字", "单字节 ↓", "非 ASCII 单字节 ↓",
                "拆分样例（Token 数）"], coverage),
        ("《通用规范汉字表》一级 3,500 字逐字编码，恰好 1 个 Token 计为完整，0 个单列。"
        "两项字节率均以 val 全部 Token 为分母，分别计原始长度为 1 字节的 Token 和其中字节值 ≥128 的 Token。"
        "前者包括正常 ASCII，后者也包括 Emoji 等多字节字符的碎片。"),
        "## 词表利用率与死词风险",
        _table(["方案", "val 命中", "命中率 ↑", "train 普通词表", "零次", "零次占比 ↓", "<5 次", "<5 次占比 ↓"], usage),
        ("val 命中率以完整词表为分母。train 统计排除协议中的 12 个控制符，"
        "两项占比均以剩余词表为分母，<5 次包含零次。"),
        "## 正确性硬红线",
        _table(["方案", "val 往返失败/篇", "边界失败/条", "控制符失败/个", "结论"], checks),
        ("全量 val 和六类边界串必须无损往返。数字逐位切分，缩进与空白保真，"
        "控制符单独及嵌套编码均须匹配固定 ID。任一失败即不合格。"),
        *details,
        "## 肉眼切词抽检",
        r"用 ` | ` 分隔 Token，空格显示为 `·`，换行显示为 `↵`，Tab 显示为 `⇥`，不完整的 UTF-8 字节显示为 `\xNN`。",
    ]
    for title, text in INSPECTION_SAMPLES.items():
        samples = [f'{r["name"]}  {r["inspection"][title]}' for r in results]
        sections.extend([f"### {title}", "\n".join(["```text", text, "", *samples, "```"])])
    return "\n\n".join(sections) + "\n"
