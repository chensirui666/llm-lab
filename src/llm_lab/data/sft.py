"""M7 纯对话 SFT 数据清洗、自我认知生成与跨源去重。"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import re
import unicodedata
import zlib
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from http.client import HTTPException
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal
from urllib.parse import quote

import yaml
from tokenizers import Tokenizer

from llm_lab.chat.template import SUPPORTED_ROLES, ChatFormatter, contains_control_token
from llm_lab.eval.contamination import EvalContaminationIndex, extract_record_text, scan_jsonl_files
from llm_lab.eval.manifest import atomic_writer, iter_jsonl, sha256_file

from .clean import _CONTROL, _T2S, assign_split
from .download import (
    _HUB,
    PARQUET_BATCH_SIZE,
    PARQUET_BUFFER_SIZE,
    _get,
    _json_lines,
    _RangeFile,
)

_DIALOG_KEYS = ("messages", "conversations", "conversation", "dialog", "dialogue")
_QUESTION_KEYS = ("instruction", "question", "prompt", "problem", "query")
_ANSWER_KEYS = ("output", "answer", "response", "solution", "completion")
_ROLES = {"human": "user", "gpt": "assistant"}
_DEFAULT_NAME = "llm-lab assistant"


def _unsupported_fields(row: Mapping) -> str | None:
    # Parquet 的可空列会在普通对话上产生 None；显式工具字段不能降格为纯文本。
    if row.get("tool_calls") is not None or row.get("function_call") is not None:
        return "unsupported_role"
    for key in ("reasoning", "reasoning_content", "thinking"):
        value = row.get(key)
        if value and (not isinstance(value, str) or value.strip()):
            return "has_think_chain"
    return None


def _parse_messages(row: Mapping) -> tuple[list[dict[str, str]] | None, str | None]:
    if not isinstance(row, Mapping):
        return None, "invalid_schema"
    if reason := _unsupported_fields(row):
        return None, reason
    messages = []
    system = row.get("system")
    if isinstance(system, str) and system.strip():
        messages.append({"role": "system", "content": system})
    raw = next((row[k] for k in _DIALOG_KEYS if row.get(k) is not None), None)
    if raw is None:
        question = next((row[k] for k in _QUESTION_KEYS if isinstance(row.get(k), str)), None)
        answer = next((row[k] for k in _ANSWER_KEYS if isinstance(row.get(k), str)), None)
        if question is None or answer is None:
            return None, "invalid_schema"
        context = row.get("input")
        if isinstance(row.get("instruction"), str) and isinstance(context, str) and context.strip():
            question += "\n" + context
        return messages + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ], None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None, "invalid_schema"
    if not isinstance(raw, list) or not raw:
        return None, "invalid_schema"
    for item in raw:
        if not isinstance(item, Mapping):
            return None, "invalid_schema"
        if reason := _unsupported_fields(item):
            return None, reason
        role = item.get("role", item.get("from"))
        if not isinstance(role, str):
            return None, "invalid_schema"
        role = role.strip().lower()
        role = _ROLES.get(role, role)
        if role not in SUPPORTED_ROLES:
            return None, "unsupported_role"
        content = item.get("content", item.get("value", item.get("text")))
        if not isinstance(content, str):
            return None, "invalid_schema"
        messages.append({"role": role, "content": content})
    return messages, None


def parse_raw_messages(row: Mapping[str, Any]) -> list[dict[str, str]] | None:
    """只统一字段，不修改原始样本。角色顺序和正文质量由清洗阶段检查。"""
    return _parse_messages(row)[0]


def first_user_fingerprint(messages: Sequence[Mapping[str, str]]) -> str:
    for message in messages:
        if message["role"] == "user":
            text = unicodedata.normalize("NFKC", message["content"]).strip()
            return hashlib.sha256(_T2S.convert(text).lower().encode("utf-8")).hexdigest()
    raise ValueError("对话缺少 user 首问")


def assign_sft_split(fingerprint: str, val_ratio: float = 0.02) -> Literal["train", "val"]:
    return assign_split(fingerprint, val_ratio)


_MODEL = (
    r"(?:Chat\s*GPT|GPT[ -]?[345]|Claude|通义千问|千问|Qwen|DeepSeek|深度求索|"
    r"文心一言|Kimi|豆包|Gemini|Llama|Bard)"
)
_VENDOR = (
    r"(?:OpenAI|Anthropic|阿里巴巴|阿里云|百度|月之暗面|字节跳动|深度求索|谷歌|"
    r"Google|Meta|Alibaba|Baidu|Moonshot|ByteDance|DeepSeek)"
)
# 限定自称语境，保留「ChatGPT 是由 OpenAI 开发的」一类客观介绍。
_OTHER_IDENTITY = re.compile(
    rf"(?:我是|我叫|我就是|我的名字是|我的名称是|你可以叫我|作为|身为)"
    rf"\s*(?:一个|一款|一名)?\s*(?:名为|叫做|叫|基于|人工智能助手|AI助手)?\s*"
    rf"(?:{_VENDOR}\s*(?:的|旗下的?)?\s*)?{_MODEL}"
    rf"|(?:^|我|(?:我是|作为|身为)[^。！？；\n]{{0,24}}?)\s*由\s*{_VENDOR}"
    rf"\s*(?:公司|团队)?\s*(?:开发|训练|创建|打造|研发|设计)"
    rf"|\b(?:I am|I['’]m|my name is|call me|(?<!such )as)\s+(?:an?\s+)?"
    rf"(?:{_VENDOR}['’]s\s+)?{_MODEL}"
    rf"|\b(?:I am|I['’]m|I was|as an?)\s+[^.,!?;\n]{{0,70}}?"
    rf"(?:developed|created|trained|built|made|designed)\s+by\s+{_VENDOR}"
    rf"|\b(?:I am|I['’]m)\s+[^.,!?;\n]{{0,40}}?(?:based on|powered by|built on)\s+"
    rf"(?:the\s+)?(?:{_VENDOR}|{_MODEL})",
    re.IGNORECASE,
)
_EMPTY_THINK = re.compile(r"<think>\s*</think>", re.IGNORECASE)
_SYSTEM_IDENTITY = re.compile(
    rf"(?:你是|你叫|你的名字是|you are|your name is)\s*(?:{_MODEL}|"
    rf"(?:一个|一款)?由\s*{_VENDOR}|(?:an? )?[^.\n]{{0,45}}?\b"
    rf"(?:trained|built|created|developed) by {_VENDOR})",
    re.IGNORECASE,
)
_THINK_CHAIN = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_SHORT_ANSWERS = {"是", "否", "对", "错", "yes", "no", "true", "false"}
_SYSTEM_PROMPTS = {
    "zh": (
        "你是 {name}，一个简洁、诚实的中文 AI 助手。",
        "你是 {name}。请用清晰自然的中文回答，遇到不确定的地方请说明。",
        "你是 {name}。先理解用户的问题，再给出准确、简明的回答。",
    ),
    "en": (
        "You are {name}, a helpful and concise AI assistant.",
        "You are {name}. Answer clearly and acknowledge uncertainty.",
        "You are {name}. Give accurate, direct answers in plain English.",
    ),
}


def _low_entropy(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 8 and len(set(lines)) < 0.25 * len(lines):
        return True
    raw = text.encode("utf-8")
    return len(raw) >= 80 and len(zlib.compress(raw, level=1)) < 0.12 * len(raw)


def _clean_messages(messages: list[dict[str, str]], lang: str) -> str | None:
    start = int(messages[0]["role"] == "system")
    if len(messages) < start + 2:
        return "invalid_turns"
    for i, message in enumerate(messages):
        role = message["role"]
        if i >= start and role != ("user", "assistant")[(i - start) % 2]:
            return "invalid_turns"
        text = message["content"].replace("\r\n", "\n").replace("\r", "\n")
        text = _EMPTY_THINK.sub("", _CONTROL.sub("", text))
        if _THINK_CHAIN.search(text):
            return "has_think_chain"
        if contains_control_token(text):
            return "control_token"
        text = re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", text).strip()
        if not text:
            return "empty"
        if lang == "zh":
            text = _T2S.convert(text)
        if role in ("system", "assistant"):
            normalized = unicodedata.normalize("NFKC", text)
            if _OTHER_IDENTITY.search(normalized) or (
                role == "system" and _SYSTEM_IDENTITY.search(normalized)
            ):
                return "other_model_identity"
        if role == "assistant":
            compact = "".join(text.split())
            if len(compact) < 4 and not compact.isdigit() and compact.lower() not in _SHORT_ANSWERS:
                return "too_short"
        if _low_entropy(text):
            return "low_entropy"
        message["content"] = text
    # 先检查所有轮次，避免悬空尾问中的控制符绕过拦截。
    if messages[-1]["role"] == "user":
        messages.pop()
    return None


def clean_sft_record(
    row: Mapping,
    formatter: ChatFormatter,
    *,
    source: str = "local",
    category: str = "zh_chat_multi",
    lang: str = "zh",
    seed: int = 42,
    system_prompt_ratio: float = 0.25,
    assistant_name: str = _DEFAULT_NAME,
    max_seq_len: int = 1024,
    min_assistant_tokens: int = 2,
    contamination_index: EvalContaminationIndex | None = None,
    contamination_by_suite: Counter[str] | None = None,
    seen_fingerprints: set[str] | None = None,
) -> tuple[dict | None, str | None]:
    """仅成功保留后才登记指纹。M8 命中按样本、子卷各计一次。"""
    messages, reason = _parse_messages(row)
    if messages is None:
        return None, reason
    if reason := _clean_messages(messages, lang):
        return None, reason

    fingerprint = first_user_fingerprint(messages)
    if messages[0]["role"] != "system" and system_prompt_ratio:
        digest = hashlib.sha256(f"{seed}:{fingerprint}".encode("ascii")).digest()
        if int.from_bytes(digest[:8], "big") < system_prompt_ratio * 2**64:
            prompts = _SYSTEM_PROMPTS[lang]
            prompt = prompts[digest[8] % len(prompts)].format(name=assistant_name)
            if contains_control_token(prompt):
                return None, "control_token"
            messages.insert(0, {"role": "system", "content": prompt})

    full_ids, full_mask = formatter.encode_conversation(
        messages, require_assistant=True, reject_control_tokens=True
    )
    if len(full_ids) > max_seq_len + 1:
        return None, "too_long"
    assistant_tokens = sum(full_mask)
    if assistant_tokens < min_assistant_tokens:
        return None, "too_few_assistant_tokens"
    if contamination_index is not None:
        text = extract_record_text({"messages": messages})
        contaminated, hits = contamination_index.is_contaminated(text)
        if contaminated:
            if contamination_by_suite is not None:
                contamination_by_suite.update({contamination_index.suites[key] for key in hits})
            return None, "eval_contamination"
    if seen_fingerprints is not None and category != "self_identity":
        if fingerprint in seen_fingerprints:
            return None, "duplicate"
        seen_fingerprints.add(fingerprint)
    return {
        "messages": messages,
        "source": source,
        "category": category,
        "num_turns": sum(m["role"] == "assistant" for m in messages),
        "num_tokens": len(full_ids),
        "assistant_tokens": assistant_tokens,
    }, None


# 每个主题轮换问法和回答，最后两个主题包含能力追问。
_IDENTITY_DIALOGS = (
    (
        ("你是谁？", "可以介绍一下自己吗？", "你是什么模型？"),
        ("我是 {name}，一个从零训练的中文语言模型。", "我是 {name}，可以用中文和英文与你对话。"),
    ),
    (
        ("你叫什么名字？", "怎么称呼你？", "你有名字吗？"),
        ("我叫 {name}，你可以直接这样称呼我。", "我的名字是 {name}。"),
    ),
    (
        ("谁训练了你？", "你是谁训练的？", "你是怎么训练出来的？"),
        (
            "我是 {name}，由 llm-lab 项目从零训练，先学习预测下一个词元，再学习对话。",
            "我叫 {name}。llm-lab 项目先用文本训练我的语言能力，再用对话样本教我回答问题。",
        ),
    ),
    (
        ("你是 ChatGPT 吗？", "你是不是 ChatGPT？", "我在和 ChatGPT 对话吗？"),
        ("不是。我是 {name}，由 llm-lab 项目独立训练。", "不是，你正在和 {name} 对话。"),
    ),
    (
        ("你是通义千问吗？", "你是不是千问？", "你是 Qwen 吗？"),
        (
            "不是，我是 {name}，一个独立训练的语言模型。",
            "不是。我的名字是 {name}，来自 llm-lab 项目。",
        ),
    ),
    (
        ("你能做什么？", "你有哪些能力？", "你能帮我什么忙？"),
        (
            "我是 {name}，可以回答问题、修改文字、翻译短文，也能解释简单的代码。",
            "我是 {name}。你可以发来一段文字，我能帮你提炼要点，也可以按你的要求改写。",
        ),
    ),
    (
        ("你会出错吗？", "你会犯错吗？", "你的回答都可靠吗？"),
        (
            "我是 {name}，我也会答错，尤其是复杂推理和不熟悉的问题。重要信息请再核实。",
            "我是 {name}，有时会把事实记错，也可能算错。重要结论最好用可靠的资料核对。",
        ),
    ),
    (
        ("你有意识吗？", "你有自我意识吗？", "你有真实的感受吗？"),
        (
            "没有。我是 {name}，根据上下文生成文字，没有主观体验。",
            "我是 {name}。我可以描述情绪，但不会像人一样感受到这些情绪。",
        ),
    ),
    (
        ("Who are you?", "What is your name?", "Please introduce yourself."),
        (
            "I am {name}, a language model trained from scratch by the llm-lab project.",
            "My name is {name}. I can help you with questions, writing and translation.",
        ),
    ),
    (
        ("你好，你是谁？", "你叫什么？", "请先介绍一下你自己。"),
        ("你好，我是 {name}，一个中文 AI 助手。", "我是 {name}，很高兴认识你。"),
        "那你能做什么？",
        "我是 {name}，可以帮你解释概念、总结文章或修改文字。你想先试哪一种？",
    ),
    (
        ("Hi, who are you?", "What should I call you?", "Could you introduce yourself?"),
        (
            "I am {name}, an AI assistant trained by the llm-lab project.",
            "You can call me {name}. I am a language model from the llm-lab project.",
        ),
        "What can you help me with?",
        "I am {name}. I can explain ideas, summarize text and help you revise a draft.",
    ),
)


def generate_self_identity_samples(
    formatter: ChatFormatter,
    *,
    count: int = 250,
    assistant_name: str = _DEFAULT_NAME,
    seed: int = 42,
    max_seq_len: int = 1024,
    contamination_index: EvalContaminationIndex | None = None,
) -> list[dict[str, Any]]:
    """按主题轮换，复用外部对话的全部质量门槛，不静默缩减身份配额。"""
    if count < 0 or not assistant_name.strip():
        raise ValueError("身份样本数不能为负，助手名不能为空")
    samples = []
    for i in range(count):
        cycle, topic = divmod(i, len(_IDENTITY_DIALOGS))
        questions, answers, *follow_up = _IDENTITY_DIALOGS[topic]
        answer = answers[(cycle // len(questions)) % len(answers)]
        question = questions[cycle % len(questions)]
        messages = [{"role": "user", "content": question}]
        for j, text in enumerate((answer, *follow_up)):
            role = "assistant" if j % 2 == 0 else "user"
            messages.append({"role": role, "content": text.format(name=assistant_name)})
        record, reason = clean_sft_record(
            {"messages": messages},
            formatter,
            source="self_identity",
            category="self_identity",
            lang="en" if question.isascii() else "zh",
            seed=seed + cycle,
            system_prompt_ratio=1.0 if (i + seed) % 4 == 0 else 0.0,
            assistant_name=assistant_name,
            max_seq_len=max_seq_len,
            contamination_index=contamination_index,
        )
        if record is None:
            raise ValueError(f"自我认知样本 {i} 未通过清洗：{reason}")
        samples.append(record)
    return samples


# 原始记录流。Parquet 保留整行，包含嵌套消息和独立 reasoning 字段。
_JSON_SUFFIXES = (".json", ".jsonl", ".json.gz", ".jsonl.gz")


def _parquet_rows(stream) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    with pq.ParquetFile(stream, buffer_size=PARQUET_BUFFER_SIZE, pre_buffer=False) as reader:
        for batch in reader.iter_batches(batch_size=PARQUET_BATCH_SIZE, use_threads=False):
            yield from batch.to_pylist()


def iter_local_records(path: Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    if path.suffix == ".parquet":
        yield from _parquet_rows(path)
    elif path.name.endswith(_JSON_SUFFIXES):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    else:
        raise ValueError(f"不支持的数据文件 {path}")


def _hf_shards(source: Mapping[str, Any], seed: int) -> Iterator[tuple[str, int]]:
    repo, path = source["repo"], source["path"].strip("/")
    url = f"{_HUB}/api/datasets/{repo}/tree/main"
    url += (f"/{quote(path)}" if path else "") + "?limit=100"
    files = source.get("files")
    prefix = source.get("include_prefix", "")
    rng = random.Random(seed)
    while url:
        body, link = _get(url)
        page = []
        for item in json.loads(body):
            name = item["path"]
            if not name.endswith(".parquet") or not name.startswith(prefix):
                continue
            if files is not None and name not in files and Path(name).name not in files:
                continue
            page.append((name, item["size"]))
        rng.shuffle(page)
        yield from page
        next_page = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = next_page[1] if next_page else ""


def iter_hf_records(source: Mapping[str, Any], seed: int) -> Iterator[dict[str, Any]]:
    base = f"{_HUB}/datasets/{source['repo']}/resolve/main"
    path = source["path"]
    url = f"{base}/{quote(path)}"
    if path.endswith(_JSON_SUFFIXES):
        yield from _json_lines(url)
        return
    if path.endswith(".parquet"):
        _, size = _get(url, 0, 1)
        shards = [(path, int(size))]
    else:
        shards = _hf_shards(source, seed)
    for name, size in shards:
        with _RangeFile(f"{base}/{quote(name)}", size) as stream:
            yield from _parquet_rows(stream)


def _validate_recipe(recipe: dict) -> None:
    if not isinstance(recipe, dict):
        raise TypeError("SFT 配方必须是映射")
    for key in (
        "target_total_samples",
        "max_seq_len",
        "min_assistant_tokens",
        "shuffle_buffer_size",
    ):
        if type(recipe.get(key)) is not int or recipe[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if type(recipe.get("seed")) is not int:
        raise ValueError("seed 必须为整数")
    identity = recipe.get("self_identity_count")
    if type(identity) is not int or not 0 <= identity <= recipe["target_total_samples"]:
        raise ValueError("self_identity_count 必须为不超过总样本数的非负整数")
    for key in ("val_ratio", "system_prompt_ratio"):
        value = recipe.get(key)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{key} 必须在 [0, 1] 内")
    assistant = recipe.get("assistant_name")
    if not isinstance(assistant, str) or not assistant.strip() or contains_control_token(assistant):
        raise ValueError("无效的 assistant_name")
    categories = recipe.get("categories")
    if not isinstance(categories, dict) or not categories:
        raise ValueError("缺少 categories")
    for name, spec in categories.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[\w-]+", name)
            or name == "self_identity"
            or not isinstance(spec, dict)
            or spec.get("lang") not in ("zh", "en")
            or type(spec.get("ratio")) not in (int, float)
            or not 0 < spec["ratio"] <= 1
            or not isinstance(spec.get("sources"), list)
            or not spec["sources"]
        ):
            raise ValueError(f"无效的桶配置 {name}")
        for src in spec["sources"]:
            if (
                not isinstance(src, dict)
                or not isinstance(src.get("repo"), str)
                or not src["repo"].strip()
                or not isinstance(src.get("path"), str)
                or not isinstance(src.get("include_prefix", ""), str)
            ):
                raise ValueError(f"{name} 数据源配置不合法")
            if "files" in src and (
                not isinstance(src["files"], list)
                or not src["files"]
                or not all(isinstance(f, str) and f.endswith(".parquet") for f in src["files"])
            ):
                raise ValueError(f"{name} files 必须是非空 Parquet 文件列表")
    if not math.isclose(sum(spec["ratio"] for spec in categories.values()), 1):
        raise ValueError("外部桶 ratio 之和必须为 1")


def load_sft_recipe(path: str | Path) -> dict:
    recipe = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _validate_recipe(recipe)
    return recipe


def _targets(recipe: dict, target_total: int | None, smoke: bool) -> dict[str, int]:
    total, identity = recipe["target_total_samples"], recipe["self_identity_count"]
    if smoke:
        total = min(total, identity + 128)
    if target_total is not None:
        if type(target_total) is not int or target_total < 1:
            raise ValueError("target_total 必须为正整数")
        if identity:
            identity = max(1, round(identity * target_total / total))
        total = target_total
    quotas = {k: (total - identity) * v["ratio"] for k, v in recipe["categories"].items()}
    targets = {k: int(q) for k, q in quotas.items()}
    remaining = total - identity - sum(targets.values())
    for k in sorted(quotas, key=lambda k: targets[k] - quotas[k])[:remaining]:
        targets[k] += 1
    return {**targets, "self_identity": identity}


def _check_directories(out_dir: Path, tokenizer: Path, eval_dir: Path | None) -> None:
    frozen = {tokenizer.resolve()}
    if eval_dir is not None:
        frozen.add(eval_dir.resolve())
    for root in (Path.cwd(), Path(__file__).resolve().parents[3]):
        for rel in ("data/tokens", "data/clean", "data/eval", "outputs/tokenizer"):
            frozen.add((root / rel).resolve())
    for path in (out_dir, out_dir / "buckets"):
        if any(path.resolve().is_relative_to(base) for base in frozen):
            raise ValueError(f"禁止写入冻结目录 {path}")


def _smoke_rows(name: str, lang: str) -> Iterator[dict]:
    """简短的双轮对话，第二轮沿用第一轮的数量。"""
    for n in range(2, 10002):
        if lang == "en":
            turns = (
                f"I have {n} apples. How many pairs can I make?",
                f"You can make {n // 2} pairs, with {n % 2} left over.",
                "What if I eat one first?",
                f"Then you can make {(n - 1) // 2} pairs.",
            )
        elif name == "zh_chat_multi":
            turns = (
                f"帮我写一句邀请，约朋友周六去看第{n}场演出。",
                f"周六一起去看第{n}场演出，好吗？",
                "改成周日。",
                f"周日一起去看第{n}场演出，好吗？",
            )
        elif name == "zh_qa_instruct":
            turns = (
                f"把“我读了{n}页书”翻译成英文。",
                f"I read {n} pages.",
                "改为一般将来时。",
                f"I will read {n} pages.",
            )
        else:
            turns = (
                f"每盒装{n}支笔，三盒共多少支？",
                f"一共是{n * 3}支。",
                "再拿走一支呢？",
                f"还剩{n * 3 - 1}支。",
            )
        yield {
            "messages": [
                {"role": role, "content": text}
                for role, text in zip(("user", "assistant") * 2, turns, strict=True)
            ]
        }


def _read_source(src: dict, seed: int, status: dict) -> Iterator[dict]:
    # 只捕获源读取失败，清洗、考卷检查和写盘错误必须直接向上传播。
    try:
        if src["repo"] == "local":
            yield from iter_local_records(Path(src["path"]))
        else:
            yield from iter_hf_records(src, seed)
    except (
        OSError,
        HTTPException,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        zlib.error,
    ) as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        print(f"{src['repo']} 读取失败：{exc}", flush=True)


def _source_rows(
    recipe: dict, name: str, smoke: bool, attempts: list
) -> Iterator[tuple[str, dict]]:
    spec = recipe["categories"][name]
    if smoke:
        for row in _smoke_rows(name, spec["lang"]):
            yield "builtin/smoke", row
        return
    seed, size = recipe["seed"], recipe["shuffle_buffer_size"]
    for src in spec["sources"]:
        status = {"repo": src["repo"], "path": src["path"], "read": 0}
        attempts.append(status)
        print(f"{name} 读取 {src['repo']}/{src['path']}", flush=True)
        rng = random.Random(seed)
        rows = _read_source(src, seed, status)
        # 每次仅缓存一块；流中途失败仍消费已成功读取的记录，再切到下一源。
        while block := list(islice(rows, size)):
            rng.shuffle(block)
            for row in block:
                status["read"] += 1
                yield src["repo"], row


def _pull_bucket(
    path: Path,
    target: int,
    recipe: dict,
    formatter: ChatFormatter,
    index: EvalContaminationIndex | None,
    seen: set[str],
    smoke: bool,
) -> dict:
    name = path.stem
    kept, rejected, suites = Counter(), Counter(), Counter()
    attempts = []
    options = {key: recipe[key] for key in ("seed", "max_seq_len", "assistant_name")}
    with atomic_writer(path) as out:
        if name == "self_identity" and target:
            for row in generate_self_identity_samples(
                formatter, count=target, contamination_index=index, **options
            ):
                if row["assistant_tokens"] < recipe["min_assistant_tokens"]:
                    raise ValueError("自我认知样本未达到 min_assistant_tokens")
                kept[row["source"]] += 1
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        elif target:
            for repo, raw in _source_rows(recipe, name, smoke, attempts):
                record, reason = clean_sft_record(
                    raw,
                    formatter,
                    source=repo,
                    category=name,
                    lang=recipe["categories"][name]["lang"],
                    system_prompt_ratio=recipe["system_prompt_ratio"],
                    min_assistant_tokens=recipe["min_assistant_tokens"],
                    contamination_index=index,
                    contamination_by_suite=suites,
                    seen_fingerprints=seen,
                    **options,
                )
                if record is None:
                    rejected[reason] += 1
                    continue
                kept[repo] += 1
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                if kept.total() == target:
                    break
        if kept.total() != target:
            raise RuntimeError(
                f"{name} 数据源不足，保留 {kept.total()}/{target}，"
                f"拒收 {dict(rejected)}，来源 {attempts}"
            )
    return {
        "category": name,
        "target": target,
        "sha256": sha256_file(path),
        "kept_by_source": kept,
        "rejected": rejected,
        "contamination_by_suite": suites,
        "attempts": attempts,
    }


def _restore_bucket(path: Path, signature: str, target: int, seen: set[str]) -> dict:
    meta = json.loads(path.with_suffix(".meta.json").read_bytes())
    if (
        meta["signature"] != signature
        or meta["category"] != path.stem
        or meta["target"] != target
        or meta["sha256"] != sha256_file(path)
    ):
        raise ValueError("配方、前序桶或文件校验不符")
    local, counts = set(), Counter()
    for _, row in iter_jsonl(path):
        if row["category"] != path.stem:
            raise ValueError("桶类别不符")
        counts[row["source"]] += 1
        if path.stem != "self_identity":
            fp = first_user_fingerprint(row["messages"])
            if fp in seen or fp in local:
                raise ValueError("桶内或跨桶重复")
            local.add(fp)
    if counts.total() != target or counts != meta["kept_by_source"]:
        raise ValueError("桶样本计数不符")
    for key in ("rejected", "contamination_by_suite"):
        if not isinstance(meta[key], dict) or any(
            type(n) is not int or n < 0 for n in meta[key].values()
        ):
            raise ValueError(f"无效的桶统计 {key}")
    seen.update(local)
    return meta


def _merge(buckets: Path, targets: dict, val_ratio: float, stage: Path) -> dict:
    # 自我认知变体不去重，首问相同的外部样本也必须留在 train。
    identity = {
        first_user_fingerprint(row["messages"])
        for _, row in iter_jsonl(buckets / "self_identity.jsonl")
    }
    lengths = []
    assistant_tokens = single = val_count = 0
    with (
        (stage / "sft_train.jsonl").open("w", encoding="utf-8") as train,
        (stage / "sft_val.jsonl").open("w", encoding="utf-8") as val,
    ):
        for name in targets:
            for _, row in iter_jsonl(buckets / f"{name}.jsonl"):
                fp = first_user_fingerprint(row["messages"])
                is_val = fp not in identity and assign_sft_split(fp, val_ratio) == "val"
                (val if is_val else train).write(json.dumps(row, ensure_ascii=False) + "\n")
                val_count += is_val
                single += row["num_turns"] == 1
                assistant_tokens += row["assistant_tokens"]
                lengths.append(row["num_tokens"])
    total = len(lengths)
    if total != sum(targets.values()):
        raise ValueError("合并样本数与目标不符")
    lengths.sort()
    return {
        "total": total,
        "train": total - val_count,
        "val": val_count,
        "assistant_tokens": assistant_tokens,
        "single_turn_ratio": single / total,
        "multi_turn_ratio": (total - single) / total,
        "length_percentiles": {
            f"p{p}": lengths[math.ceil(total * p / 100) - 1] for p in (50, 90, 99)
        },
    }


def _write_json(path: Path, data: dict) -> None:
    with atomic_writer(path) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def build_sft_dataset(
    recipe: dict,
    *,
    out_dir: Path = Path("data/sft_v1"),
    tokenizer: Path = Path("outputs/tokenizer"),
    eval_dir: Path | None = Path("data/eval"),
    resume: bool = False,
    target_total: int | None = None,
    local_only_smoke: bool = False,
) -> dict:
    """构建完整桶后合并。只有显式传入 eval_dir=None 才关闭两道考卷检查。"""
    _validate_recipe(recipe)
    out_dir, tokenizer = Path(out_dir), Path(tokenizer)
    eval_dir = Path(eval_dir) if eval_dir is not None else None
    _check_directories(out_dir, tokenizer, eval_dir)
    targets = _targets(recipe, target_total, local_only_smoke)
    # from_eval_dir 在构造索引前调用 verify_eval_manifest。
    index = EvalContaminationIndex.from_eval_dir(eval_dir) if eval_dir is not None else None
    raw = (tokenizer / "tokenizer.json" if tokenizer.is_dir() else tokenizer).read_bytes()
    formatter = ChatFormatter(Tokenizer.from_str(raw.decode()))
    meta = {
        "tokenizer_sha256": hashlib.sha256(raw).hexdigest(),
        "eval_manifest_sha256": sha256_file(eval_dir / "manifest.json") if eval_dir else None,
        "targets": targets,
        "recipe": recipe,
        "local_only_smoke": local_only_smoke,
    }
    # 前序桶决定全局去重集合，顺序或内容变化时后续桶必须重新清洗。
    signature = hashlib.sha256(json.dumps(meta, ensure_ascii=False).encode())
    buckets, seen = out_dir / "buckets", set()
    stats = {}
    for name, target in targets.items():
        path = buckets / f"{name}.jsonl"
        marker = path.with_suffix(".meta.json")
        if resume and path.is_file() and marker.is_file():
            try:
                stats[name] = _restore_bucket(path, signature.hexdigest(), target, seen)
            except (ValueError, KeyError, TypeError) as exc:
                print(f"{name} 断点失效，重新构建：{exc}", flush=True)
        if name not in stats:
            info = _pull_bucket(path, target, recipe, formatter, index, seen, local_only_smoke)
            info["signature"] = signature.hexdigest()
            _write_json(marker, info)
            stats[name] = info
        signature.update(stats[name]["sha256"].encode())
    meta["buckets"] = stats
    for key in ("rejected", "kept_by_source", "contamination_by_suite"):
        counts = Counter()
        for info in stats.values():
            counts.update(info[key])
        meta[key] = dict(counts)

    with TemporaryDirectory(dir=out_dir) as tmp:
        stage = Path(tmp)
        meta.update(_merge(buckets, targets, recipe["val_ratio"], stage))
        files = [stage / f"sft_{split}.jsonl" for split in ("train", "val")]
        report = scan_jsonl_files(files, index) if index is not None else None
        if report is not None:
            if report["hits"] or report["total"] != meta["total"]:
                raise ValueError(f"M8 复检失败：命中 {report['hits']} 条，禁止发布")
            report["files"] = {str(out_dir / Path(k).name): v for k, v in report["files"].items()}
        meta["contamination_scan"] = report
        meta["sha256"] = {path.name: sha256_file(path) for path in files}
        _write_json(stage / "sft_meta.json", meta)
        for path in [*files, stage / "sft_meta.json"]:
            path.replace(out_dir / path.name)
    return meta
