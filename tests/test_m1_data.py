"""阶段 1 离线验收，所有远端响应均由内存数据或本地文件提供。"""

from __future__ import annotations

import hashlib
import io
import json
import random
import runpy
from pathlib import Path

import pytest
import yaml

from llm_lab.data import download
from llm_lab.data.clean import assign_split, clean_document, clean_unique

RECIPE = Path("configs/data/pretrain_mix.yaml")
CLI = Path("scripts/prepare_data.py")
ZH = "".join(f"第{i}组实验证明，温度与材料的导电性存在关联。" for i in range(7))
EN = " ".join(f"Trial {i} produced measurements under controlled conditions." for i in range(5))


@pytest.mark.parametrize(
    "heading", ["参考文献", "外部链接", "参见", "分类", "參考文獻", "外部連結"]
)
def test_wiki_and_web_shell(heading):
    text = (
        f"上一篇：旧文章\r\n点击查看详情\n版权声明：禁止转载\n扫码关注本站\n"
        f"<p>{ZH}&amp;测试</p>\n\n\n作者认为参考文献可靠。\n== {heading} ==\n尾注"
    )
    assert clean_document(text, "zh", "wikimedia/wikipedia") == (
        f"{ZH}&测试\n\n作者认为参考文献可靠。",
        "ok",
    )
    assert "尾注" in clean_document(text, "zh", "web")[0]


def test_wiki_keeps_taxonomy_section():
    text = f"{ZH}\n分類\n本亚科与竹亚科互为姐妹群。\n不同分类系统的差异如下。"
    assert clean_document(text + "\n参考文献\n条目", "zh", "wiki") == (
        text.replace("分類", "分类"),
        "ok",
    )


def test_zh_t2s_before_cross_source_dedup():
    wiki = "<p>《&#x5922;境》是法國後印象派畫家亨利·盧梭的油畫作品。\u200b" + ZH + "</p>"
    simplified = "《梦境》是法国后印象派画家亨利·卢梭的油画作品。" + ZH
    assert clean_document(wiki, "zh", "wikimedia/wikipedia") == (simplified, "ok")
    seen = set()
    fingerprint = hashlib.sha256(simplified.encode()).hexdigest()
    assert clean_unique(simplified, "zh", "wiki", seen) == (simplified, fingerprint)
    assert clean_unique(wiki, "zh", "web", seen) == (None, "duplicate")


def test_wiki_t2s_keeps_previously_accepted_prose():
    text = "球會與贊助球衣廣告的網上賭場提前結束合作關係。" + ZH
    assert clean_document(text, "zh", "wikimedia/wikipedia") == (
        "球会与赞助球衣广告的网上赌场提前结束合作关系。" + ZH,
        "ok",
    )


@pytest.mark.parametrize("kind", ["code", "math", "en"])
def test_non_zh_preserves_traditional_text(kind):
    text = "# 《夢境》是法國後印象派畫家亨利·盧梭的油畫作品。\n" + EN
    assert clean_document(text, kind) == (text, "ok")


def test_english_and_control_chars():
    text = f"<div>One&nbsp;   &amp;\t two\x00\u200b\ufffd\ufeff</div>\r\n\n\n<b>{EN}</b>"
    assert clean_document(text, "en") == ("One & two\n\n" + EN, "ok")
    assert clean_document("\x00\t\r\n\ufffd\u200e", "code") == (None, "empty")


@pytest.mark.parametrize("kind,minimum", [("zh", 100), ("en", 200), ("code", 80), ("math", 120)])
def test_lengths(kind, minimum):
    text = (ZH + EN)[:minimum]
    assert clean_document(text[:-1], kind) == (None, "too_short")
    assert clean_document(text, kind) == (text, "ok")


def test_code_and_math_preserve_whitespace_and_symbols():
    code = (
        "    def build(value=2026):\n        if value < 31415:\n"
        "\t\treturn  {'tag': '<i>', 'n': value * 2}  \n\n"
    )
    math = (
        r"  Given $x < y$, compute  $\frac{2026}{3.14159} + \sqrt{42}$."
        "\n\n\n"
        r"Use \begin{aligned}a &= 12 \\ b &= 34\end{aligned} and $\sum_{i=0}^{n} i$.  "
    )
    for kind, text in [("code", code), ("math", math)]:
        assert clean_document(text.replace("\n", "\r\n"), kind) == (text, "ok")
    line = "".join(random.Random(42).choices("abcdefghijklmnopqrstuvwxyz", k=1000))
    assert clean_document(line, "code") == (line, "ok")
    assert clean_document(code + line + "x", "code") == (None, "minified_code")


def test_repetition_and_spam():
    assert clean_document(ZH + "在线博彩平台", "zh") == (None, "spam")
    assert clean_document("重复句子没有新增信息。\n" * 10, "zh") == (None, "low_entropy")
    assert clean_document("abcdefghij" * 500, "en") == (None, "low_entropy")


def test_global_dedup_after_cleaning():
    seen = set()
    assert clean_unique(f"<p>{ZH}</p>", "zh", "one", seen) == (
        ZH,
        hashlib.sha256(ZH.encode()).hexdigest(),
    )
    assert clean_unique(ZH + "\u200b", "zh", "two", seen) == (None, "duplicate")
    assert clean_unique(ZH + "。", "zh", "two", seen)[0] is not None
    assert len(seen) == 2


def test_split_is_stable_and_disjoint():
    keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(3000)]
    buckets = {k: assign_split(k) for k in keys}
    assert buckets == {k: assign_split(k) for k in reversed(keys)}
    val = {k for k in keys if int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 100 < 5}
    train = {k for k in keys if buckets[k] == "train"}
    assert {k for k in keys if buckets[k] == "val"} == val
    assert train and val and train.isdisjoint(val)
    assert assign_split(keys[0], 0) == "train"
    assert assign_split(keys[0], 1) == "val"


def test_recipe():
    cfg = runpy.run_path(str(CLI))["load_recipe"](RECIPE)
    assert (
        cfg["target_total_mb"],
        cfg["val_ratio"],
        cfg["raw_oversample_factor"],
        cfg["seed"],
        cfg["shuffle_buffer_size"],
    ) == (50, 0.05, 1.4, 42, 2000)
    assert {k: (v["kind"], v["ratio"]) for k, v in cfg["categories"].items()} == {
        "zh_general": ("zh", 0.50),
        "zh_wiki": ("zh", 0.20),
        "code": ("code", 0.12),
        "en_general": ("en", 0.10),
        "math": ("math", 0.08),
    }
    assert cfg["categories"]["zh_general"]["sources"][0]["path"] == "4_5"
    assert all(len(v["sources"]) >= 2 for v in cfg["categories"].values())


def test_bounded_shuffle():
    rows = [f"行{i}" for i in range(10)]
    a = list(download.sample_stream(iter(rows), 42, 3, 20))
    assert a == list(download.sample_stream(iter(rows), 42, 3, 20))
    assert a != rows[:5] and sorted(a) == rows[:5]


def test_probe_fallback_and_offline_replay(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cfg = yaml.safe_load(RECIPE.read_text())
    cfg["categories"] = {"zh_general": cfg["categories"]["zh_general"]}
    cfg["categories"]["zh_general"]["ratio"] = 1
    cfg["target_total_mb"] = 0.00165
    cfg["shuffle_buffer_size"] = 2
    raw = io.BytesIO()
    pq.write_table(pa.table({"content": [ZH, ZH, "短文", ZH + "！", ZH + "？", ZH + "；"]}), raw)
    payload = raw.getvalue()

    def get(url, start=0, length=0):
        if "V2.2" in url:
            raise OSError("404")
        if length:
            return payload[start : start + length], str(len(payload))
        return json.dumps([{"path": "4_5/part.parquet", "size": len(payload)}]).encode(), ""

    monkeypatch.setattr(download, "_get", get)
    prepare = runpy.run_path(str(CLI))["prepare"]
    probes = prepare(cfg, tmp_path, probe_only=True)
    assert [p["status"] for p in probes["zh_general"]] == ["failed", "ok"]
    assert not list(tmp_path.iterdir())
    report = prepare(cfg, tmp_path)
    assert report["probes"]["zh_general"][1]["field"] == "content"
    stats = report["categories"]["zh_general"]
    assert stats["raw"]["bytes"] <= 2310
    assert stats["kept"]["bytes"] >= 1650
    assert stats["rejected"] == {"too_short": 1, "duplicate": 1}
    assert len(stats["samples"]) == 2
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(download, "_get", lambda *args: pytest.fail("离线重跑访问了网络"))
    prepare(cfg, tmp_path, skip_download=True)
    assert all(p.read_bytes() == content for p, content in before.items())


def test_partial_failure_keeps_previous_buckets(tmp_path):
    cfg = yaml.safe_load(RECIPE.read_text())
    raw = tmp_path / "raw"
    raw.mkdir()
    clean = tmp_path / "clean"
    clean.mkdir()
    previous = clean / "val.jsonl"
    previous.write_text("previous\n")
    row = {"text": ZH, "category": "zh_general", "kind": "zh", "source": "web"}
    (raw / "zh_general.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(FileNotFoundError, match="zh_wiki"):
        runpy.run_path(str(CLI))["prepare"](cfg, tmp_path, skip_download=True)
    assert previous.read_text() == "previous\n"
    assert not (clean / "train.jsonl").exists()


def test_stops_reading_once_budget_is_filled(tmp_path, monkeypatch):
    cfg = yaml.safe_load(RECIPE.read_text())
    cfg["categories"] = {"zh_general": cfg["categories"]["zh_general"]}
    cfg["categories"]["zh_general"]["ratio"] = 1
    cfg["target_total_mb"] = 0.001
    cfg["shuffle_buffer_size"] = 1
    cfg["raw_oversample_factor"] = 2.5

    def texts(info, seed):
        info["field"] = "text"
        for i in range(4):
            yield ZH + str(i)
        pytest.fail("已达到预算后仍在读取")

    monkeypatch.setattr(download, "_texts", texts)
    result = runpy.run_path(str(CLI))["prepare"](cfg, tmp_path)
    assert result["totals"]["raw"]["docs"] == 3
    assert result["totals"]["kept"]["bytes"] == 3 * len((ZH + "0").encode())
