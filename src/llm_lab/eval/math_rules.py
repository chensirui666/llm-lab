"""只判最终数值；百分数保留百分号前的数值，并在判分时核对单位。"""

import math
import random
import re

_DECIMAL = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
_NUMBER = rf"{_DECIMAL}(?:/{_DECIMAL}|[%％])?"
_START = r"(?=[+-]?(?:\d|\.\d))"
_END = r"(?![\d/%％]|[.,]\d|[eE][+-]?\d|[ \t]*(?:[/=]|[+*×÷-][ \t]*\d))"
_BOX = re.compile(r"\\boxed\{([^{}]*)\}")
_MARK = re.compile(r"(?:(?:最终答案|答案|结果)[是为：:\s]*|答[：:\s]+)" + _START)
_EQUAL = re.compile(r"=\s*" + _START)
_PLAIN = re.compile(r"(?<![\d./+%-])(?<!\d,)" + _NUMBER + _END)
_LIST_PREFIX = re.compile(r"^[^\S\r\n]*\d+[.、)][^\S\r\n]+(?=[^\s\d])", re.MULTILINE)


def parse_numeric_value(raw: str) -> float | None:
    raw = raw.strip()
    if not re.fullmatch(_NUMBER, raw):
        return None
    numerator, _, denominator = raw.rstrip("%％").replace(",", "").partition("/")
    value = float(numerator)
    if denominator:
        divisor = float(denominator)
        if not divisor or not math.isfinite(divisor):
            return None
        value /= divisor
    return value if math.isfinite(value) else None


def extract_final_number(text: str) -> tuple[str | None, float | None]:
    for raw in reversed(_BOX.findall(text)):
        value = parse_numeric_value(raw)
        if value is not None:
            return raw.strip(), value
    for pattern in (_MARK, _EQUAL):
        anchors = list(pattern.finditer(text))
        if anchors:
            match = _PLAIN.match(text, anchors[-1].end())
            raw = match.group() if match else None
            break
    else:
        text = _LIST_PREFIX.sub("", text)
        tail = text.strip().splitlines()
        last_line = tail[-1] if tail else ""
        numbers = _PLAIN.findall(last_line if re.search(r"\d", last_line) else text)
        raw = numbers[-1] if numbers else None
    value = parse_numeric_value(raw) if raw else None
    return (raw, value) if value is not None else (None, None)


def is_math_equivalent(pred: float | None, gold: float, tol: float = 1e-6) -> bool:
    return pred is not None and abs(pred - gold) <= tol


def verify_math_item(response: str, item: dict) -> dict:
    raw, value = extract_final_number(response)
    answer = str(item.get("answer", "")).strip()
    gold = item.get("answer_value")
    if gold is None:
        gold = parse_numeric_value(answer)
    if gold is None:
        raise ValueError("缺少有效的标准答案")
    same_unit = (raw or "").endswith(("%", "％")) == answer.endswith(("%", "％"))
    passed = same_unit and is_math_equivalent(value, gold)
    if passed and raw and "/" in raw and "/" not in answer:
        # 小数只接受非复读的最简分数，不能把待计算的除法当作结果。
        question = "".join(str(item.get("question_raw", "")).split())
        try:
            numerator, denominator = map(int, raw.replace(",", "").split("/"))
        except ValueError:
            passed = False
        else:
            passed = (
                "." in answer and raw != question and abs(denominator) != 1
                and math.gcd(numerator, denominator) == 1
            )
    return {
        "passed": passed,
        "pred_raw": raw,
        "pred_value": value,
        "answer_value": gold,
    }


def _expression(rng: random.Random, index: int) -> tuple[str, str, int]:
    left, right = rng.randint(10, 99), rng.randint(10, 199)
    factor = rng.randint(2, 9)
    if index < 14:
        if index % 2:
            high, low = max(left, right), min(left, right)
            return "add_sub", f"{high} - {low}", high - low
        return "add_sub", f"{left} + {right}", left + right
    if index < 21:
        return "mul_div", f"{left} * {factor}", left * factor
    if index < 28:
        return "mul_div", f"{left * factor} / {factor}", left
    if index % 3 == 0:
        return "two_step", f"({left} + {right}) * {factor}", (left + right) * factor
    if index % 3 == 1:
        return "two_step", f"{right} + {left} * {factor}", right + left * factor
    return "two_step", f"{left * factor} / {factor} + {right}", left + right


def build_arithmetic_v1_items(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    items = []
    seen = set()
    while len(items) < 40:
        subtask, expr, answer = _expression(rng, len(items))
        if expr in seen or not answer:
            continue
        seen.add(expr)
        items.append({
            "id": f"arith_{len(items) + 1:04d}",
            "suite": "arithmetic_v1",
            "subtask": subtask,
            "category": "arithmetic",
            "lang": "zh",
            "prompt": f"请计算：{expr} = ? 请直接写出计算结果，并在最后一行写“答案：数字”。",
            "question_raw": expr,
            "answer": str(answer),
            "answer_value": float(answer),
            "source": "llm-lab:arithmetic_v1",
        })
    return items
