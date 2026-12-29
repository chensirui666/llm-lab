"""ChatML 分段编码、监督边界与 Hugging Face 对话文件导出。"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Iterator, Mapping
from itertools import takewhile
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from llm_lab.tokenizer.special_tokens import (
    EOS_TOKEN,
    EOS_TOKEN_ID,
    SPECIAL_TOKEN_TO_ID,
    SPECIAL_TOKENS,
)

IM_START_TOKEN = "<|im_start|>"
IM_START_TOKEN_ID = SPECIAL_TOKEN_TO_ID[IM_START_TOKEN]
IM_END_TOKEN = "<|im_end|>"
IM_END_TOKEN_ID = SPECIAL_TOKEN_TO_ID[IM_END_TOKEN]
SUPPORTED_ROLES = ("system", "user", "assistant")
CHAT_TEMPLATE_JINJA = (
    "{%- for message in messages -%}"
    r"{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' -}}"
    "{%- endfor -%}{%- if add_generation_prompt -%}"
    r"{{- '<|im_start|>assistant\n' -}}{%- endif -%}"
)
Messages = Iterable[Mapping[str, str]]


def contains_control_token(text: str) -> bool:
    return any(token in text for token in SPECIAL_TOKENS)


def _validated_messages(
    messages: Messages, reject_control_tokens: bool
) -> Iterator[tuple[str, str]]:
    try:
        iterator = iter(messages)
    except TypeError as exc:
        raise ValueError("messages 必须是非空消息序列") from exc
    count = 0
    for count, message in enumerate(iterator, start=1):
        match message:
            case {"role": str() as role, "content": str() as content}:
                if role not in SUPPORTED_ROLES:
                    raise ValueError(f"第 {count} 条消息的 role 非法：{role!r}")
                if reject_control_tokens and contains_control_token(content):
                    raise ValueError(f"第 {count} 条消息的 content 含有控制符")
                yield role, content
            case _:
                raise ValueError(f"第 {count} 条消息必须是含字符串 role 和 content 的映射")
    if not count:
        raise ValueError("messages 不能为空")


class ChatFormatter:
    """以 M1 冻结词表构造训练样本与推理前缀，不截断或改写正文。"""

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
        vocab = self.tokenizer.get_vocab()
        for token in (EOS_TOKEN, IM_START_TOKEN, IM_END_TOKEN):
            token_id = SPECIAL_TOKEN_TO_ID[token]
            if vocab.get(token) != token_id or self._encode(token) != [token_id]:
                raise ValueError(f"控制符 {token} 必须独立编码为 ID {token_id}")
        self.role_headers = {
            role: [IM_START_TOKEN_ID, *self._encode(f"{role}\n")] for role in SUPPORTED_ROLES
        }
        self.newline_ids = self._encode("\n")

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode_conversation(
        self,
        messages: Messages,
        *,
        require_assistant: bool = True,
        reject_control_tokens: bool = True,
    ) -> tuple[list[int], list[int]]:
        """先标记要预测的 token，角色头与段间换行永不参与监督。"""
        full_ids, full_mask = [], []
        for role, content in _validated_messages(messages, reject_control_tokens):
            header = self.role_headers[role]
            body = self._encode(content)
            full_ids.extend(header)
            full_ids.extend(body)
            full_ids.append(IM_END_TOKEN_ID)
            full_ids.extend(self.newline_ids)
            full_mask.extend([0] * len(header))
            full_mask.extend([int(role == "assistant")] * (len(body) + 1))
            full_mask.extend([0] * len(self.newline_ids))
        if require_assistant and not any(full_mask):
            raise ValueError("对话缺少 assistant 监督目标")
        return full_ids, full_mask

    def encode_for_sft(
        self,
        messages: Messages,
        *,
        ignore_index: int = -100,
        reject_control_tokens: bool = True,
    ) -> tuple[list[int], list[int]]:
        """ModernLLM 不在模型内移位，目标和掩码必须一起左移一位。"""
        full_ids, full_mask = self.encode_conversation(
            messages, require_assistant=True, reject_control_tokens=reject_control_tokens
        )
        targets = [
            token_id if supervised else ignore_index
            for token_id, supervised in zip(full_ids[1:], full_mask[1:], strict=True)
        ]
        return full_ids[:-1], targets

    def format_prompt_text(
        self,
        messages: Messages,
        *,
        add_generation_prompt: bool = True,
        reject_control_tokens: bool = True,
    ) -> str:
        history = "".join(
            f"{IM_START_TOKEN}{role}\n{content}{IM_END_TOKEN}\n"
            for role, content in _validated_messages(messages, reject_control_tokens)
        )
        return history + (f"{IM_START_TOKEN}assistant\n" if add_generation_prompt else "")

    def format_prompt(
        self,
        messages: Messages,
        *,
        add_generation_prompt: bool = True,
        reject_control_tokens: bool = True,
    ) -> list[int]:
        """按消息编码，允许 HF 在角色头与正文开头之间合并连续换行。"""
        prompt_ids = []
        for role, content in _validated_messages(messages, reject_control_tokens):
            prompt_ids.append(IM_START_TOKEN_ID)
            prompt_ids.extend(self._encode(f"{role}\n{content}"))
            prompt_ids.append(IM_END_TOKEN_ID)
            prompt_ids.extend(self.newline_ids)
        if add_generation_prompt:
            prompt_ids.extend(self.role_headers["assistant"])
        return prompt_ids

    def decode_reply(
        self,
        token_ids: Iterable[int],
        *,
        stop_token_ids: Iterable[int] = (IM_END_TOKEN_ID, EOS_TOKEN_ID),
    ) -> str:
        stops = set(stop_token_ids)
        reply = list(takewhile(lambda token_id: token_id not in stops, token_ids))
        return self.tokenizer.decode(reply, skip_special_tokens=False)


def render_hf_model_card(
    model_name: str = "llm-lab-64m-sft",
    *,
    base_model: str | None = None,
    num_parameters: int | None = None,
    summary: Mapping[str, Any] | None = None,
    is_sft: bool = True,
) -> str:
    """生成可从导出目录或 Hub 加载的模型说明与示例。"""
    metadata = "library_name: transformers\npipeline_tag: text-generation"
    if base_model:
        metadata += f"\nbase_model: {json.dumps(base_model, ensure_ascii=False)}"
    description = "llm-lab · Qwen3 架构 · " + ("ChatML 对话微调模型" if is_sft else "预训练底座")
    if num_parameters is not None:
        description += f"\n\n参数量：{num_parameters:,}"
    if summary:
        metrics = json.dumps(dict(summary), ensure_ascii=False, indent=2)
        description += f"\n\n## 训练摘要\n\n```json\n{metrics}\n```"
    if is_sft:
        prompt = """messages = [{"role": "user", "content": "天空为什么是蓝色的？"}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
)"""
    else:
        prompt = 'inputs = tokenizer("天空之所以是蓝色，是因为", return_tensors="pt")'
    return f"""---
{metadata}
---

# {model_name}

{description}

## 推理示例

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = {model_name!r}
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id).eval()
{prompt}
output = model.generate(
    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], max_new_tokens=128
)
reply = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(reply, skip_special_tokens=True))
```
"""


def write_hf_chat_files(
    target_dir: str | Path,
    tokenizer_source: str | Path,
    *,
    model_name: str = "llm-lab-64m-sft",
    base_model: str | None = None,
    num_parameters: int | None = None,
    summary: Mapping[str, Any] | None = None,
    generation_defaults: Mapping[str, Any] | None = None,
    is_sft: bool = True,
) -> None:
    """在 save_pretrained 产物旁补齐冻结词表、对话协议与采样默认值。"""
    target, source = Path(target_dir), Path(tokenizer_source)
    if source.is_dir():
        source = source / "tokenizer.json"
    target.mkdir(parents=True, exist_ok=True)
    destination = target / "tokenizer.json"
    if not destination.exists() or not destination.samefile(source):
        shutil.copyfile(source, destination)

    config_path = source.with_name("tokenizer_config.json")
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "additional_special_tokens": list(SPECIAL_TOKENS[1:]),
        "clean_up_tokenization_spaces": False,
    }
    if config_path.is_file():
        config.update(json.loads(config_path.read_text(encoding="utf-8")))
    config.update(
        chat_template=CHAT_TEMPLATE_JINJA,
        eos_token=IM_END_TOKEN if is_sft else EOS_TOKEN,
        pad_token=EOS_TOKEN,
    )
    generation = {
        "eos_token_id": [IM_END_TOKEN_ID, EOS_TOKEN_ID] if is_sft else EOS_TOKEN_ID,
        "pad_token_id": EOS_TOKEN_ID,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 50,
        "repetition_penalty": 1.15,
        **(generation_defaults or {}),
    }
    for name, data in (("tokenizer_config", config), ("generation_config", generation)):
        (target / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    card = render_hf_model_card(
        model_name,
        base_model=base_model,
        num_parameters=num_parameters,
        summary=summary,
        is_sft=is_sft,
    )
    (target / "README.md").write_text(card, encoding="utf-8")
