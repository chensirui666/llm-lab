"""按文档类型清洗，按清洗后的完整正文去重、切分。"""

from __future__ import annotations

import hashlib
import html
import re
import zlib

from opencc import OpenCC

from llm_lab.tokenizer.special_tokens import SPECIAL_TOKENS

MIN_CHARS = {"zh": 100, "en": 200, "math": 120, "code": 80, "qa": 40}
_T2S = OpenCC("t2s")
_CONTROL = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u061c\u200b-\u200f"
    r"\u202a-\u202e\u2060-\u206f\ufeff\ufffd]"
)
_TAG = re.compile(r"</?([a-z][\w:-]*)\b[^<>]*>|<!--.*?-->", re.IGNORECASE | re.DOTALL)
_SHELL = re.compile(
    r"^(?:上一篇|上一页|下一篇|下一页|点击(?:查看|阅读|下载)|版权声明|版权所有|扫码关注|"
    r"扫一扫|关注公众号|相关推荐|相关阅读|返回首页|免责声明|责任编辑[:：]|来源[:：]|"
    r"(?:首页|登录|注册|收藏|打印|关闭|分享|阅读全文)$)"
)
_WIKI_END = re.compile(
    r"^(?:参考文献|參考文獻|参考资料|參考資料|外部[链連鏈]接|外部連結|参见|參見)[:：]?$"
)
_SPAM = re.compile(
    r"博彩平台|在线博彩|网上赌场|澳门赌场|澳门威尼斯人|真人娱乐|娱乐城|六合彩|"
    r"时时彩|bet365|代开发票|贷款秒批|加微信|添加微信|加QQ|免费咨询热线|点击领取红包",
    re.IGNORECASE,
)


def _prose(text: str, kind: str, source: str) -> str:
    def strip_tag(match: re.Match) -> str:
        tag = (match[1] or "").lower()
        return "\n" if tag in {"br", "p", "div", "li", "tr", "hr"} else ""

    text = _TAG.sub(strip_tag, text)
    wiki = "wiki" in source.lower()
    lines = []
    source_lines = text.split("\n")
    for i, line in enumerate(source_lines):
        line = line.strip()
        if kind == "zh":
            if wiki:
                heading = line.strip("= #")
                if _WIKI_END.fullmatch(heading):
                    break
                # “分类”也可能是生物学正文。仅截断文末短标签列表。
                if heading in {"分类", "分類", "分类：", "分類："}:
                    tail = "\n".join(source_lines[i + 1 :])
                    if len(tail) <= 200 and not re.search(r"[。！？]|[^\n]{40}", tail):
                        break
            if len(line) <= 40 and _SHELL.match(line):
                continue
        else:
            line = re.sub(r"[ \t\xa0]+", " ", line)
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def contains_special_token(text: str) -> bool:
    return any(token in text for token in SPECIAL_TOKENS)


def clean_document(
    text: str, kind: str, source: str = "", *, min_chars: int | None = None,
    reject_special_tokens: bool = False,
) -> tuple[str | None, str]:
    """单篇清洗不持有语料状态。代码和数学连首尾空白也保留。"""
    if kind not in MIN_CHARS:
        raise ValueError(f"未知语料类型 {kind!r}")
    if min_chars is not None and (type(min_chars) is not int or min_chars <= 0):
        raise ValueError("min_chars 必须为正整数")
    minimum = min_chars or MIN_CHARS[kind]
    if reject_special_tokens and contains_special_token(text):
        return None, "special_token"
    if kind == "qa":
        kind = "zh"
    if kind in {"zh", "en"}:
        text = html.unescape(text)
    text = _CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    if reject_special_tokens and contains_special_token(text):
        return None, "special_token"
    if kind in {"zh", "en"}:
        text = _prose(text, kind, source)
        if reject_special_tokens and contains_special_token(text):
            return None, "special_token"
    if not text.strip():
        return None, "empty"
    if kind == "zh" and _SPAM.search(text):
        return None, "spam"
    if len(text) < minimum:
        return None, "too_short"
    lines = [line for line in text.split("\n") if line.strip()]
    if kind == "code" and any(len(line) > 1000 for line in text.split("\n")):
        return None, "minified_code"
    if len(lines) >= 8 and len(set(lines)) < 0.25 * len(lines):
        return None, "low_entropy"
    raw = text.encode("utf-8")
    if len(zlib.compress(raw, level=1)) < 0.08 * len(raw):
        return None, "low_entropy"
    # 保持原文过滤口径，按转换后的简体正文去重和切分。
    if kind == "zh":
        text = _T2S.convert(text)
        if reject_special_tokens and contains_special_token(text):
            return None, "special_token"
    return text, "ok"


def clean_unique(text: str, kind: str, source: str, seen: set[str]) -> tuple[str | None, str]:
    """在本次运行的所有领域共用 seen。保留时第二项是指纹，否则是原因码。"""
    cleaned, reason = clean_document(text, kind, source)
    if cleaned is None:
        return None, reason
    fingerprint = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    if fingerprint in seen:
        return None, "duplicate"
    seen.add(fingerprint)
    return cleaned, fingerprint


def assign_split(fingerprint: str, val_ratio: float = 0.05) -> str:
    """按方案对十六进制指纹再哈希一次，独立于领域、顺序和采样种子。"""
    if not 0 <= val_ratio <= 1:
        raise ValueError("val_ratio 必须在 [0, 1] 内")
    digest = hashlib.sha256(fingerprint.encode("ascii")).hexdigest()
    return "val" if int(digest[:8], 16) % 100 < val_ratio * 100 else "train"
