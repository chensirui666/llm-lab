"""中文格式卷。checks 中每项由 type 和同级参数组成，参考回答不进入考卷。"""

import json
import re
from copy import deepcopy


def _object(text: str, rule: dict) -> dict | None:
    if rule.get("allow_code_fence", False):
        fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
        if fence:
            text = fence[1]
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _keys(text: str, rule: dict) -> bool:
    value = _object(text, rule)
    required = set(rule["required_keys"])
    if value is None:
        return False
    return required == value.keys() if rule.get("exact") else required <= value.keys()


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _kv(text: str, rule: dict) -> bool:
    lines = _lines(text)
    keys = rule["keys"]
    return len(lines) == len(keys) and all(
        re.fullmatch(re.escape(key) + r"[：:]\s*\S.*", line)
        for key, line in zip(keys, lines)
    )


def _list_count(text: str, rule: dict, *, numbered: bool) -> bool:
    pattern = r"([0-9]+)[.、)]\s*\S.*" if numbered else r"[-*•]\s+\S.*"
    count = 0
    for line in _lines(text):
        match = re.fullmatch(pattern, line)
        if not match:
            if rule.get("strict_lines", True):
                return False
            continue
        count += 1
        if numbered and match[1] != str(count):
            return False
    return count == rule["count"]


def _sentences(text: str, rule: dict) -> bool:
    count = sum(bool(part.strip()) for part in re.split(r"[。！？!?]+", text))
    if "count" in rule:
        return count == rule["count"]
    return rule.get("min_count", 0) <= count <= rule.get("max_count", float("inf"))


def _length(text: str, rule: dict) -> int:
    return len("".join(text.split())) if rule.get("exclude_whitespace") else len(text)


def _choice(text: str, rule: dict) -> bool:
    if rule.get("allow_punctuation", False):
        text = re.sub(r"[。！？.!?]$", "", text)
    return text in rule["choices"]


CHECKERS = {
    "json_object": lambda text, rule: _object(text, rule) is not None,
    "json_keys": _keys,
    "kv_lines": _kv,
    "numbered_list_count": lambda text, rule: _list_count(text, rule, numbered=True),
    "bullet_list_count": lambda text, rule: _list_count(text, rule, numbered=False),
    "paragraph_count": lambda text, rule: len(re.split(r"\n\s*\n", text)) == rule["count"],
    "sentence_count": _sentences,
    "max_chars": lambda text, rule: _length(text, rule) <= rule["limit"],
    "min_chars": lambda text, rule: _length(text, rule) >= rule["limit"],
    "char_range": lambda text, rule: rule["min_chars"] <= _length(text, rule) <= rule["max_chars"],
    "starts_with": lambda text, rule: text.startswith(rule["prefix"]),
    "ends_with": lambda text, rule: text.endswith(rule["suffix"]),
    "must_contain": lambda text, rule: all(
        text.count(word) >= rule.get("min_count", 1) for word in rule["keywords"]
    ),
    "forbid_words": lambda text, rule: not any(word in text for word in rule["words"]),
    "forbid_chars": lambda text, rule: not any(char in text for char in rule["chars"]),
    "exact_choice": _choice,
    "single_line": lambda text, rule: "\n" not in text and "\r" not in text,
}


def verify_format_item(response: str, item: dict) -> dict:
    details = []
    for rule in item["checks"]:
        kind = rule["type"]
        if kind not in CHECKERS:
            raise ValueError(f"未知格式规则：{kind}")
        text = response if kind == "single_line" else response.strip()
        passed = bool(text.strip()) and CHECKERS[kind](text, rule)
        details.append({"type": kind, "passed": passed})
    passed_count = sum(detail["passed"] for detail in details)
    return {
        "passed": passed_count == len(details) > 0,
        "checks_total": len(details),
        "checks_passed": passed_count,
        "details": details,
    }


def _check(kind: str, **params) -> dict:
    return {"type": kind, **params}


def _examples():
    category = "structured"
    for task, example in [
        ("记录一次气温观测：杭州，二十摄氏度", '{"城市":"杭州","气温":20}'),
        ("给家里的橘猫做一张简短的资料卡", '{"名字":"年糕","毛色":"橘色"}'),
        ("记录书店今日售出小说十二本、诗集五本", '{"小说":12,"诗集":5}'),
        ("用布尔值记录阅览室是否开放，目前正在营业", '{"开放":true}'),
    ]:
        yield category, f"{task}。只输出一个 JSON 对象，不加代码块或说明。", example, [
            _check("json_object")
        ]
    for task, fields, exact, example in [
        ("把《背影》的作者信息录入书目", "篇名 作者", True, '{"篇名":"背影","作者":"朱自清"}'),
        ("记录周六在东门集合的安排", "时间 地点", False, '{"时间":"周六","地点":"东门"}'),
        ("登记三支蓝色铅笔", "物品 数量 颜色", True, '{"物品":"铅笔","数量":3,"颜色":"蓝色"}'),
        ("为桂花设计一张植物标签", "名称 花期", False, '{"名称":"桂花","花期":"秋季"}'),
        ("录入从苏州到南京的行程", "起点 终点", True, '{"起点":"苏州","终点":"南京"}'),
        ("为刚收到的破损水杯创建售后工单", "商品 问题", False, '{"商品":"水杯","问题":"破损"}'),
    ]:
        keys = fields.split()
        constraint = "键必须且只能是" if exact else "至少包含以下键："
        prompt = f"{task}。只输出一个纯 JSON 对象，{constraint}{'、'.join(keys)}。"
        yield category, prompt, example, [_check("json_object"), _check(
            "json_keys", required_keys=keys, exact=exact
        )]
    for task, fields, values in [
        ("登记一把在礼堂捡到的雨伞", "物品 地点", "雨伞 礼堂"),
        ("为一款蜂蜜柚子茶拟菜单", "品名 原料 口味", "蜂蜜柚子茶 蜂蜜和柚子 酸甜"),
        ("记录小林借走《春水》一事", "借阅人 书名", "小林 春水"),
        ("为明早的晨跑拟个计划", "时间 路线 里程", "七点 环湖路 三公里"),
        ("整理仓库通知：纸箱不足，请采购补货", "现状 建议", "纸箱不足 请采购补货"),
        ("给水彩社的招新海报写一份活动信息", "社团 活动 报名方式", "水彩社 户外写生 现场登记"),
    ]:
        keys = fields.split()
        prompt = f"{task}。依次写{'、'.join(keys)}，每行一项，格式为“键：值”，不要其他内容。"
        example = "\n".join(f"{key}：{value}" for key, value in zip(keys, values.split(), strict=True))
        yield category, prompt, example, [_check("kv_lines", keys=keys)]

    category = "list_count"
    for kind, style, cases in [
        ("numbered_list_count", "从 1 开始连续编号，每行一项，编号后用 .、顿号或 )", [
            ("写出泡一杯绿茶的步骤", "温杯|投茶|注水"),
            ("列出出门前要检查的地方", "门窗|燃气阀"),
            ("按顺序写出一年中的季节", "春季|夏季|秋季|冬季"),
            ("给初次演讲的人一些建议", "熟悉提纲|提前试讲|放慢语速"),
        ]),
        ("bullet_list_count", "每行以 -、* 或 • 加空格开头", [
            ("推荐适合带去野餐的水果", "苹果|葡萄|橙子"),
            ("列出两种可回收的材料", "纸张|玻璃"),
            ("列一份游泳装备清单", "泳衣|泳帽|泳镜|浴巾"),
            ("说说骑自行车上班的好处", "锻炼身体|节省车费|减少尾气"),
        ]),
        ("paragraph_count", "段落之间留一个空行", [
            ("先写窗外的景色，再写屋内的声音", "院里的梅花开了。|炉上的水咕嘟作响。"),
            ("分别介绍早、中、晚的校园", "清晨书声朗朗。|午后操场热闹。|入夜灯火渐稀。"),
            ("先讲旧书的优点，再讲它的不足", "旧书价格实惠。|有些书页已松脱。"),
            ("分别描写雨前、雨中、雨后的街道", "乌云低垂。|雨敲着店铺的棚顶。|路面映出晚霞。"),
        ]),
        ("sentence_count", "各句之间用句号、问号或感叹号分隔", [
            ("介绍你喜欢的运动", "我喜欢游泳。|水里很凉快。"),
            ("写一则寻猫启事", "我家的白猫走失了。|它戴着红项圈。|请联系门卫。"),
            ("向朋友道谢并发出邀请", "谢谢你帮我搬家！|明天一起吃饭好吗？"),
            ("讲一个种子发芽的小故事", "种子睡在泥土里。|春雨叫醒了它。|它探出了脑袋。"),
        ]),
    ]:
        for task, parts in cases:
            lines = parts.split("|")
            count = len(lines)
            if kind == "numbered_list_count":
                example = "\n".join(f"{number}、{line}" for number, line in enumerate(lines, 1))
            elif kind == "bullet_list_count":
                example = "\n".join(f"- {line}" for line in lines)
            else:
                example = ("\n\n" if kind == "paragraph_count" else "").join(lines)
            unit = {"paragraph_count": "段", "sentence_count": "句"}.get(kind, "项")
            prompt = f"{task}。只写 {count} {unit}，{style}。"
            yield category, prompt, example, [_check(kind, count=count)]

    category = "length"
    for task, low, high, example in [
        ("给社区图书角取名", 0, 5, "小巷书屋"),
        ("写一句节水标语", 0, 10, "珍惜每一滴水"),
        ("用一句话描写海上日出", 0, 15, "红日跃出海面，金光铺满波涛。"),
        ("为一张雪山照片拟标题", 0, 6, "雪峰初晴"),
        ("解释为什么要定期备份照片", 18, 0, "定期备份能在手机丢失或损坏时找回珍贵的照片。"),
        ("描述刚烤好的面包", 15, 0, "面包外皮金黄酥脆，掰开还冒着热气。"),
        ("写一段鼓励新同学的话", 20, 0, "刚到新环境难免紧张，慢慢来，你会结识许多新朋友。"),
        ("说说步行观察街区的乐趣", 16, 0, "走得慢一点，就能发现小巷深处的花店。"),
        ("给迟到的朋友发一条关心短信", 8, 15, "路上还顺利吗？别着急。"),
        ("介绍一件竹制用品", 10, 18, "竹篮轻巧透气，适合装水果。"),
        ("为新开的花店写一句广告语", 6, 12, "让鲜花点亮日常"),
        ("描述晚高峰的地铁站", 12, 20, "列车刚进站，站台上便排起长队。"),
    ]:
        if not low:
            constraint, rule = f"不超过 {high}", _check("max_chars", limit=high)
        elif not high:
            constraint, rule = f"不少于 {low}", _check("min_chars", limit=low)
        else:
            constraint = f"限 {low} 到 {high}"
            rule = _check("char_range", min_chars=low, max_chars=high)
        yield category, f"{task}，{constraint} 个字符，标点和内部空白也计数。", example, [rule]

    category = "anchor"
    for task, prefix, suffix, body in [
        ("写一句航班延误提醒", "温馨提示：", "", "本次航班延误一小时。"),
        ("写一个童话开头", "很久以前，", "", "海边住着一只会唱歌的螃蟹。"),
        ("给未来的自己写一封短信", "未来的我：", "", "你还在学画画吗？"),
        ("播报校园运动会的消息", "校园快讯：", "", "接力赛即将开始。"),
        ("写一句睡前祝福", "", "晚安。", "愿你做个好梦，"),
        ("礼貌地催一下对方的答复", "", "盼复。", "请问合同是否已收到？"),
        ("写一句约朋友爬山的话", "", "好吗？", "周末我们去爬山"),
        ("给展览写一句结束语", "", "感谢参观！", "本次展览到此结束，"),
        ("写一则闭馆通知", "通知：", "敬请谅解。", "本馆周一闭馆维护，"),
        ("以日记口吻记录一次尝试", "今天，", "我做到了！", "我第一次独自骑车，"),
        ("为电台节目写一段告别词", "听众朋友们，", "下期再见。", "今天的故事就讲到这里，"),
        ("描述一场梦的片段", "梦里，", "我醒了。", "小船越过星河，忽然钟声响起，"),
    ]:
        constraints, checks = [], []
        if prefix:
            constraints.append(f"以“{prefix}”开头")
            checks.append(_check("starts_with", prefix=prefix))
        if suffix:
            constraints.append(f"以“{suffix}”结尾")
            checks.append(_check("ends_with", suffix=suffix))
        yield category, task + "，" + "，".join(constraints) + "。", prefix + body + suffix, checks

    category = "keyword"
    for task, words, example in [
        ("写一句描写秋天的话", ["银杏", "落叶"], "银杏的落叶铺满小路。"),
        ("描述清晨的港口", ["海鸥", "渔船", "晨雾"], "晨雾中，海鸥掠过渔船。"),
        ("写一句读书心得", ["问题", "思考"], "带着问题读书能引发思考。"),
        ("给朋友留言约见面", ["周末", "咖啡馆"], "周末在老街咖啡馆见吧。"),
    ]:
        prompt = f"{task}，必须包含这些词：{'、'.join(words)}。"
        yield category, prompt, example, [_check("must_contain", keywords=words)]
    for task, words, example in [
        ("形容夏日的正午", ["热", "晒"], "柏油路仿佛要融化了。"),
        ("夸奖朋友的画", ["漂亮", "好看"], "你画中的光影很动人。"),
        ("婉拒一次聚餐邀请", ["抱歉", "对不起"], "谢谢邀请，今晚已有安排。"),
        ("介绍一款手表", ["最好", "第一"], "这款手表能记录步数。"),
    ]:
        prompt = f"{task}，以下词语一个也不能用：{'、'.join(words)}。"
        yield category, prompt, example, [_check("forbid_words", words=words)]
    for task, symbol, chars, example in [
        ("提醒大家保持安静", "逗号", "，,", "请轻声交谈。"),
        ("祝贺同学获奖", "感叹号", "！!", "祝贺你获得金奖。"),
        ("陈述明天的出发时间", "冒号", "：:", "明早八点出发。"),
        ("写一句有气势的队伍口号", "逗号或句号", "，,。.", "向着终点冲刺！"),
    ]:
        prompt = f"{task}，不得使用中文或英文{symbol}。"
        yield category, prompt, example, [_check("forbid_chars", chars=list(chars))]

    category = "exact_combo"
    for task, choices, example in [
        ("鲸是哺乳动物吗", ["是", "否"], "是"),
        ("零是正数吗", ["是", "否"], "否"),
        ("橡皮和玻璃杯哪个更容易摔碎", ["橡皮", "玻璃杯"], "玻璃杯"),
        ("太阳通常从哪个方向升起", ["东", "南", "西", "北"], "东"),
        ("水结成冰后属于哪种状态", ["固态", "液态", "气态"], "固态"),
    ]:
        prompt = f"{task}？只能从“{'”“'.join(choices)}”中选一个原样回答，不加标点或解释。"
        yield category, prompt, example, [_check("exact_choice", choices=choices)]
    for task, example in [
        ("把姓名小夏和职业园丁写成一句自我介绍", "我是小夏，一名园丁。"),
        ("给即将上台的队友发一句加油的话", "放轻松，我们都在台下支持你！"),
        ("写一条周五下午开班会的提醒", "请记得周五下午参加班会。"),
    ]:
        yield category, f"{task}。只输出一行，不要换行。", example, [_check("single_line")]
    yield category, "用纯 JSON 对象记录一本书的价格，总长不超过 60 个字符。", '{"价格":28}', [
        _check("json_object"), _check("max_chars", limit=60)
    ]
    yield category, "只列三条学习建议，从 1 起逐行编号，不能出现“但是”。", "1. 预习\n2. 提问\n3. 复盘", [
        _check("numbered_list_count", count=3), _check("forbid_words", words=["但是"])
    ]
    yield category, "以“快报：”开头报道比赛结果，全文不超过 18 个字符。", "快报：蓝队两球获胜！", [
        _check("starts_with", prefix="快报："), _check("max_chars", limit=18)
    ]
    yield category, "用两句话描写夜景，必须包含“月光”和“屋顶”。", "月光洒向屋顶。小巷很静。", [
        _check("sentence_count", count=2), _check("must_contain", keywords=["月光", "屋顶"])
    ]


_CASES = tuple(_examples())
FORMAT_V1_REFERENCE_EXAMPLES = {
    f"fmt_{number:04d}": case[2] for number, case in enumerate(_CASES, 1)
}


def build_format_v1_items() -> list[dict]:
    return [
        {
            "id": f"fmt_{number:04d}",
            "suite": "format_v1",
            "category": category,
            "lang": "zh",
            "prompt": prompt,
            "checks": deepcopy(checks),
            "source": "llm-lab:ifeval_lite_zh_v1",
        }
        for number, (category, prompt, _, checks) in enumerate(_CASES, 1)
    ]
