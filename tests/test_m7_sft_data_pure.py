"""M7 停靠点 2：用冻结词表、真实 M8 考卷和离线模拟源验收 SFT 数据。"""

import json
import random
from pathlib import Path
from runpy import run_path

import pytest
from opencc import OpenCC

from llm_lab.chat import IM_END_TOKEN_ID, ChatFormatter, contains_control_token
from llm_lab.data import download, sft
from llm_lab.eval import EvalContaminationIndex, load_jsonl, scan_jsonl_files
from llm_lab.eval.manifest import sha256_file
from llm_lab.tokenizer import SPECIAL_TOKENS, load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/data/sft_v1_mix.yaml"
TOKENIZER = ROOT / "outputs/tokenizer"
EVAL = ROOT / "data/eval"
QUESTION = "怎样整理书架？"
ANSWER = "可以先按主题分类，再按书名排序。"


@pytest.fixture(scope="module")
def formatter():
    return ChatFormatter(load_tokenizer(TOKENIZER))


@pytest.fixture(scope="module")
def index():
    return EvalContaminationIndex.from_eval_dir(EVAL)


def pair(question=QUESTION, answer=ANSWER):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def clean(formatter, messages, **kwargs):
    return sft.clean_sft_record({"messages": messages}, formatter, system_prompt_ratio=0, **kwargs)


def test_recipe():
    recipe = sft.load_sft_recipe(RECIPE)
    assert recipe["target_total_samples"] == 90_000
    assert recipe["self_identity_count"] == 250
    assert recipe["assistant_name"] == "llm-lab assistant"
    assert (recipe["system_prompt_ratio"], recipe["val_ratio"]) == (0.25, 0.02)
    assert (recipe["max_seq_len"], recipe["min_assistant_tokens"]) == (1024, 2)
    categories = recipe["categories"]
    assert {key: (item["lang"], item["ratio"]) for key, item in categories.items()} == {
        "zh_chat_multi": ("zh", 0.45),
        "zh_qa_instruct": ("zh", 0.35),
        "zh_code_math_lite": ("zh", 0.12),
        "en_chat_lite": ("en", 0.08),
    }
    for item in categories.values():
        assert item["sources"] and all(source["repo"] for source in item["sources"])


@pytest.mark.parametrize(
    ("field", "value"),
    [("val_ratio", -0.1), ("self_identity_count", 90001), ("shuffle_buffer_size", 0)],
)
def test_invalid_recipe(tmp_path, field, value):
    recipe = sft.load_sft_recipe(RECIPE)
    recipe[field] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match=field):
        sft.load_sft_recipe(path)


@pytest.mark.parametrize(
    "row",
    [
        {"messages": pair()},
        {"conversations": [{"from": "human", "value": QUESTION}, {"from": "gpt", "value": ANSWER}]},
        {"instruction": "请回答", "input": QUESTION, "output": ANSWER},
        {"question": QUESTION, "answer": ANSWER},
        {"dialogue": json.dumps(pair())},
        {"problem": QUESTION, "solution": ANSWER},
        {"query": QUESTION, "completion": ANSWER},
        {"prompt": QUESTION, "response": ANSWER},
    ],
)
def test_schema(row):
    assert sft.parse_raw_messages(row) == pair(
        "请回答\n" + QUESTION if "input" in row else QUESTION
    )


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ({"unrelated": "data"}, "invalid_schema"),
        ({"messages": [*pair(), {"role": "tool", "content": "42"}]}, "unsupported_role"),
        ({"conversations": [{"from": "tool", "value": "ok"}]}, "unsupported_role"),
        ({"messages": pair(), "tool_calls": [{"name": "search"}]}, "unsupported_role"),
        ({"messages": [pair()[0], {**pair()[1], "tool_calls": []}]}, "unsupported_role"),
        ({"messages": pair(), "thinking": "需推导"}, "has_think_chain"),
        (
            {"messages": [pair()[0], {**pair()[1], "reasoning_content": "需推导"}]},
            "has_think_chain",
        ),
        ({"messages": pair(), "system": "You are ChatGPT."}, "other_model_identity"),
        ({"messages": pair()[:1]}, "invalid_turns"),
        ({"messages": pair()[1:]}, "invalid_turns"),
        ({"messages": [pair()[0], *pair()]}, "invalid_turns"),
        ({"messages": [*pair(), pair()[1]]}, "invalid_turns"),
        (
            {"messages": [*pair(), {"role": "system", "content": "回答。"}, *pair()]},
            "invalid_turns",
        ),
        ({"messages": [{"role": "system", "content": "回答。"}] * 2 + pair()}, "invalid_turns"),
        (
            {"messages": pair(answer="<think>先拆成两步。\n再推演。</think>" + ANSWER)},
            "has_think_chain",
        ),
        ({"messages": pair(answer=" \n ")}, "empty"),
        ({"messages": pair(answer="嗯嗯。")}, "too_short"),
        ({"messages": pair(answer="重复一遍。" * 80)}, "low_entropy"),
    ],
)
def test_rejection_reason(formatter, row, reason):
    assert sft.clean_sft_record(row, formatter) == (None, reason)


@pytest.mark.parametrize("token", SPECIAL_TOKENS)
def test_control_injection(formatter, token):
    record, reason = clean(formatter, pair(question=QUESTION + token))
    assert record is None and reason == "control_token"


def test_normalization_and_trailing_user(formatter):
    system = {"role": "system", "content": "用一句话回答。"}
    messages = [
        system,
        *pair("如何學習？\u200b", "<think>\n \n</think>先讀書。\n\n\n\n再練習。"),
        *pair(),
        {"role": "user", "content": "还有呢？"},
    ]
    record, reason = sft.clean_sft_record({"messages": messages}, formatter, system_prompt_ratio=1)
    assert reason is None and record["num_turns"] == 2
    assert record["messages"] == [system, *pair("如何学习？", "先读书。\n\n再练习。"), *pair()]


@pytest.mark.parametrize(
    "answer",
    [
        "我是 ChatGPT，可以回答你的问题。",
        "我是GPT-4。",
        "I'm Claude, an AI assistant.",
        "作为通义千问，我可以回答问题。",
        "I am Qwen.",
        "我是 DeepSeek。",
        "我是文心一言。",
        "我的名字是 Kimi。",
        "我是豆包。",
        "I am Gemini.",
        "I am Llama.",
        "I’m Bard, a conversational AI.",
        "I was trained by Anthropic.",
        "我是一个名为 GPT-5 的助手。",
        "我是基于 GPT-3.5 的对话助手。",
        "我是由阿里云开发的人工智能助手。",
        "我是由深度求索开发的语言模型。",
        "As an AI language model developed by OpenAI, I can help.",
    ],
)
def test_other_model_identity(formatter, answer):
    messages = [*pair(), *pair("你是谁？", answer)]
    assert clean(formatter, messages) == (None, "other_model_identity")


@pytest.mark.parametrize(
    "answer",
    [
        "ChatGPT 和 Claude 都是对话助手。",
        "GPT-4 是 OpenAI 发布的模型。",
        "ChatGPT 是由 OpenAI 开发的语言模型。",
        "You can use models such as ChatGPT for summarization.",
        "42",
        "是",
        "对",
        "错",
    ],
)
def test_normal_mentions_and_short_conclusions(formatter, answer):
    record, reason = clean(formatter, pair("你了解 ChatGPT 吗？", answer))
    assert reason is None and record["messages"][-1]["content"] == answer


def test_length_boundary_and_supervision(formatter):
    # M1 每个数字恰占 1 token，用不重复的随机序列填满上下文。
    base = pair(answer="7")
    ids, _ = formatter.encode_conversation(base)
    digits = "".join(random.Random(42).choices("0123456789", k=1025 - len(ids)))
    messages = pair(answer="7" + digits)
    record, reason = clean(formatter, messages)
    assert reason is None and record["messages"] == messages
    inputs, targets = formatter.encode_for_sft(record["messages"])
    assert record["num_tokens"] == len(inputs) + 1 == 1025
    supervised = [token for token in targets if token != -100]
    assert record["assistant_tokens"] == len(supervised) == len(digits) + 2
    assert supervised[-1] == IM_END_TOKEN_ID
    assert clean(formatter, pair(answer="7" + digits + "0")) == (None, "too_long")
    short = pair(answer="7")
    assert clean(formatter, short)[0]["assistant_tokens"] == 2
    assert clean(formatter, short, min_assistant_tokens=3) == (None, "too_few_assistant_tokens")


def test_system_injection_is_order_independent(formatter):
    def systems(order):
        result = {}
        for i in order:
            row, reason = sft.clean_sft_record(
                {"messages": pair(f"请整理第{i}个书架。")}, formatter
            )
            assert reason is None
            first = row["messages"][0]
            if first["role"] == "system":
                result[i] = first["content"]
        return result

    prompts = systems(range(1000))
    assert prompts == systems(reversed(range(1000)))
    assert 200 <= len(prompts) <= 300 and len(set(prompts.values())) > 1
    row, _ = sft.clean_sft_record(
        {"messages": pair("Where is my book?", "It is on the shelf.")},
        formatter,
        lang="en",
        category="en_chat_lite",
        system_prompt_ratio=1,
    )
    assert row["messages"][0]["role"] == "system"
    assert row["messages"][0]["content"].isascii()


def test_identity_generation(formatter, index):
    rows = list(sft.generate_self_identity_samples(formatter, contamination_index=index))
    assert len(rows) == 250
    variants = set()
    for row in rows:
        messages = row["messages"]
        assert row["category"] == "self_identity"
        assert row["num_tokens"] == len(formatter.encode_conversation(messages)[0]) <= 1025
        user = next(m["content"] for m in messages if m["role"] == "user")
        variants.add((user.isascii(), row["num_turns"] > 1))
        answers = [m["content"] for m in messages if m["role"] == "assistant"]
        assert len(answers) == row["num_turns"]
        assert all("llm-lab assistant" in answer for answer in answers)
        text = "\n".join(m["content"] for m in messages)
        assert not contains_control_token(text) and not index.check_text(text)
    assert variants == {(False, False), (False, True), (True, False), (True, True)}
    assert {row["messages"][0]["role"] for row in rows} == {"system", "user"}


def small_recipe(*buckets, total=4):
    recipe = sft.load_sft_recipe(RECIPE)
    recipe.update(target_total_samples=total, self_identity_count=0, shuffle_buffer_size=1)
    recipe["categories"] = {
        key: {
            "ratio": 1 / len(buckets),
            "lang": "zh",
            "sources": [{"repo": repo, "path": ""} for repo in repos],
        }
        for key, repos in buckets
    }
    return recipe


def example(i):
    return {"question": f"第{i}号书架应该怎么整理？", "answer": ANSWER}


def outputs(directory):
    return [directory / f"sft_{split}.jsonl" for split in ("train", "val")]


def test_real_eval_rejection_refill_and_rescan(tmp_path, monkeypatch, index):
    assert index.n == 13
    suites = ("ceval", "cmmlu", "arc_easy", "cmath")
    papers = load_jsonl(EVAL / "choices_v1.jsonl") + load_jsonl(EVAL / "math_v1.jsonl")
    traditional = OpenCC("s2t")
    dirty = []
    for suite in suites:
        stem = next(row["question_raw"] for row in papers if row["suite"] == suite)
        dirty.append({"messages": pair(stem)})
        variant = (
            stem.upper().replace(" ", ", ")
            if suite == "arc_easy"
            else "，".join(traditional.convert(stem))
        )
        dirty.append({"messages": [*pair(f"请检查例句 {suite}。"), *pair("例句呢？", variant)]})

    good = [example(i) for i in range(4)]
    monkeypatch.setattr(sft, "iter_hf_records", lambda source, seed: iter(dirty + good))
    recipe = small_recipe(("zh_chat_multi", ["mock/chat"]))
    meta = sft.build_sft_dataset(recipe, out_dir=tmp_path, tokenizer=TOKENIZER, eval_dir=EVAL)
    assert meta["rejected"]["eval_contamination"] == len(dirty)
    assert {suite: meta["contamination_by_suite"][suite] for suite in suites} == dict.fromkeys(
        suites, 2
    )
    assert meta["kept_by_source"]["mock/chat"] == len(good)
    assert meta["contamination_scan"]["hits"] == 0
    assert json.loads((tmp_path / "sft_meta.json").read_text())["rejected"] == meta["rejected"]
    paths = outputs(tmp_path)
    scan = scan_jsonl_files(paths, index)
    assert scan["total"] == len(good) and scan["hits"] == 0
    assert {row["messages"][-2]["content"] for p in paths for row in load_jsonl(p)} == {
        row["question"] for row in good
    }


def test_fallback_after_error_and_exhaustion(tmp_path, monkeypatch):
    def records(source, seed):
        if source["repo"] == "mock/broken":
            yield example(0)
            raise OSError("断流")
        if source["repo"] == "mock/short":
            yield example(1)
            return
        yield from map(example, range(2, 4))

    monkeypatch.setattr(sft, "iter_hf_records", records)
    recipe = small_recipe(("zh_chat_multi", ["mock/broken", "mock/short", "mock/backup"]))
    meta = sft.build_sft_dataset(recipe, out_dir=tmp_path, tokenizer=TOKENIZER, eval_dir=None)
    assert meta["kept_by_source"] == {"mock/broken": 1, "mock/short": 1, "mock/backup": 2}


def test_cross_source_dedup_split_and_resume(tmp_path, monkeypatch):
    assert sft.first_user_fingerprint(pair("  ＡＢＣ學習 ")) == sft.first_user_fingerprint(
        pair("abc学习")
    )
    recipe = small_recipe(("zh_chat_multi", ["mock/a"]), ("zh_qa_instruct", ["mock/b"]), total=500)
    calls = []

    def records(source, seed):
        repo = source["repo"]
        calls.append(repo)
        if repo == "mock/a":
            yield from map(example, range(250))
        elif calls.count(repo) > 1:
            yield {"question": "  " + example(0)["question"] + " ", "answer": "换个答案也一样。"}
            yield from map(example, range(250, 500))

    monkeypatch.setattr(sft, "iter_hf_records", records)
    with pytest.raises(RuntimeError):
        sft.build_sft_dataset(recipe, out_dir=tmp_path, tokenizer=TOKENIZER, eval_dir=None)
    meta = sft.build_sft_dataset(
        recipe, out_dir=tmp_path, tokenizer=TOKENIZER, eval_dir=None, resume=True
    )
    assert calls == ["mock/a", "mock/b", "mock/b"]
    assert meta["rejected"]["duplicate"] == 1
    fingerprints = {}
    for split, path in zip(("train", "val"), outputs(tmp_path), strict=True):
        rows = load_jsonl(path)
        ids = {sft.first_user_fingerprint(row["messages"]) for row in rows}
        assert len(ids) == len(rows)
        assert all(len(fp) == 64 and sft.assign_sft_split(fp) == split for fp in ids)
        fingerprints[split] = ids
    train, val = fingerprints.values()
    assert train.isdisjoint(val) and len(train | val) == 500 and 1 <= len(val) <= 25


@pytest.mark.parametrize(
    "directory", ["data/clean", "data/tokens", "data/eval", "outputs/tokenizer"]
)
def test_protect_frozen_directories(tmp_path, monkeypatch, directory):
    monkeypatch.chdir(tmp_path)
    frozen = tmp_path / directory
    frozen.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(frozen, target_is_directory=True)
    for path in (frozen, alias / "subdir"):
        with pytest.raises(ValueError, match="冻结目录"):
            sft.build_sft_dataset(
                sft.load_sft_recipe(RECIPE),
                out_dir=path,
                tokenizer=TOKENIZER,
                eval_dir=None,
                local_only_smoke=True,
                target_total=8,
            )
        assert not list(frozen.iterdir())


def test_cli_defaults_require_eval_and_explicit_opt_out(tmp_path, monkeypatch):
    cli = run_path(str(ROOT / "scripts/prepare_sft_data.py"))
    args = cli["parse_args"]([])
    assert args.config == RECIPE.relative_to(ROOT) and args.tokenizer == TOKENIZER.relative_to(ROOT)
    assert args.eval_dir == Path("data/eval") and not args.no_eval_filter
    assert args.out_dir == Path("data/sft_v1") and not args.resume
    monkeypatch.chdir(tmp_path)
    argv = [
        "--config",
        str(RECIPE),
        "--tokenizer",
        str(TOKENIZER),
        "--out-dir",
        "build",
        "--local-only-smoke",
        "--target-total",
        "24",
    ]
    with pytest.raises(ValueError, match="manifest|考卷"):
        cli["main"](argv)
    cli["main"]([*argv, "--no-eval-filter", "--resume"])
    meta = json.loads((tmp_path / "build/sft_meta.json").read_text())
    assert not meta["contamination_scan"] and meta["train"] + meta["val"] == 24


def test_parquet_ranges_and_shard_selection(tmp_path, monkeypatch):
    """用真实嵌套 Parquet 字节模拟 HF，验证根目录、文件白名单、训练前缀与单文件。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    row = {"messages": [{"role": "user", "content": "测试"}], "extra": 7}
    local = tmp_path / "nested.parquet"
    pq.write_table(pa.Table.from_pylist([row]), local)
    assert list(sft.iter_local_records(local)) == [row]
    raw = local.read_bytes()
    requests = []

    def get(url, start=0, length=0):
        requests.append(url)
        if length:
            return raw[start : start + length], str(len(raw))
        if url.endswith("/tree/main?limit=100"):
            names = ["skip.parquet", "nested.parquet"]
        else:
            assert url.endswith("/tree/main/data?limit=100")
            names = ["data/test-0.parquet", "data/train-0.parquet"]
        return json.dumps([{"path": name, "size": len(raw)} for name in names]).encode(), ""

    monkeypatch.setattr(download, "_get", get)
    monkeypatch.setattr(sft, "_get", get)
    for spec in (
        {"path": "", "files": [local.name]},
        {"path": "data", "include_prefix": "data/train-"},
        {"path": local.name},
    ):
        assert list(sft.iter_hf_records({"repo": "fixture", **spec}, 42)) == [row]
    assert not any("skip" in url or "test-" in url for url in requests)


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".json.gz", ".jsonl.gz"])
def test_json_record_streams(tmp_path, monkeypatch, suffix):
    import gzip

    path = tmp_path / ("rows" + suffix)
    rows = [{"question": "一"}, {"question": "二"}]
    raw = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode()
    if suffix.endswith(".gz"):
        raw = gzip.compress(raw)
    path.write_bytes(raw)
    assert list(sft.iter_local_records(path)) == rows
    monkeypatch.setattr(
        download, "_get", lambda url, offset, length: (raw[offset : offset + 7], str(len(raw)))
    )
    assert list(sft.iter_hf_records({"repo": "fixture", "path": path.name}, 42)) == rows


def test_local_smoke_and_metadata(tmp_path, formatter):
    recipe = sft.load_sft_recipe(RECIPE)
    meta = sft.build_sft_dataset(
        recipe, out_dir=tmp_path, tokenizer=TOKENIZER, eval_dir=EVAL, local_only_smoke=True
    )
    assert meta["tokenizer_sha256"] == sha256_file(TOKENIZER / "tokenizer.json")
    assert meta["eval_manifest_sha256"] == sha256_file(EVAL / "manifest.json")
    train, val = map(load_jsonl, outputs(tmp_path))
    assert len(train) == meta["train"] and len(val) == meta["val"] > 0
    assert sum(row["category"] == "self_identity" for row in train) == 250
    assert all(row["category"] != "self_identity" for row in val)
    assert meta["contamination_scan"]["hits"] == 0
    assert meta["assistant_tokens"] == sum(row["assistant_tokens"] for row in train + val)
    for row in train + val:
        assert set(row) == {
            "messages",
            "source",
            "category",
            "num_turns",
            "num_tokens",
            "assistant_tokens",
        }
        ids, mask = formatter.encode_conversation(row["messages"])
        assert row["num_tokens"] == len(ids) <= 1025
        assert row["assistant_tokens"] == sum(mask) >= 2
        assert [t for t, supervised in zip(ids, mask, strict=True) if supervised][
            -1
        ] == IM_END_TOKEN_ID


def test_restore_rechecks_filter_and_file_hash(tmp_path):
    src = tmp_path / "sample.jsonl"
    stem = load_jsonl(EVAL / "choices_v1.jsonl")[0]["question_raw"]
    src.write_text(
        "\n".join(json.dumps(row) for row in [{"question": stem, "answer": ANSWER}, example(1)])
    )
    recipe = small_recipe(("zh_chat_multi", ["local"]), total=1)
    recipe["categories"]["zh_chat_multi"]["sources"][0]["path"] = str(src)
    out = tmp_path / "out"
    sft.build_sft_dataset(recipe, out_dir=out, tokenizer=TOKENIZER, eval_dir=None)
    for _ in range(2):
        meta = sft.build_sft_dataset(
            recipe, out_dir=out, tokenizer=TOKENIZER, eval_dir=EVAL, resume=True
        )
        assert meta["rejected"] == {"eval_contamination": 1}
        assert meta["contamination_scan"]["hits"] == 0
        bucket = out / "buckets/zh_chat_multi.jsonl"
        assert load_jsonl(bucket)[0]["messages"][-2]["content"] == example(1)["question"]
        bucket.write_text("broken")


def test_failed_rescan_keeps_published_data(tmp_path, monkeypatch):
    recipe = sft.load_sft_recipe(RECIPE)
    for path in [*outputs(tmp_path), tmp_path / "sft_meta.json"]:
        path.write_text("previous")
    monkeypatch.setattr(sft, "scan_jsonl_files", lambda paths, index: {"hits": 1, "total": 10})
    with pytest.raises(ValueError, match="复检"):
        sft.build_sft_dataset(
            recipe,
            out_dir=tmp_path,
            tokenizer=TOKENIZER,
            eval_dir=EVAL,
            local_only_smoke=True,
            target_total=10,
        )
    assert all(
        path.read_text() == "previous" for path in [*outputs(tmp_path), tmp_path / "sft_meta.json"]
    )


def test_bad_manifest_fails_before_reading_sources(tmp_path):
    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "manifest.json").write_bytes((EVAL / "manifest.json").read_bytes())
    (paper / "choices_v1.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="SHA-256"):
        sft.build_sft_dataset(
            sft.load_sft_recipe(RECIPE),
            out_dir=tmp_path / "unused",
            tokenizer=TOKENIZER,
            eval_dir=paper,
        )
