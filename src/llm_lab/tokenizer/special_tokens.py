"""M1 到 M18 的控制符协议。元组下标就是固定 ID，不可重排。"""

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
)
SPECIAL_TOKEN_TO_ID: dict[str, int] = {s: i for i, s in enumerate(SPECIAL_TOKENS)}
EOS_TOKEN = SPECIAL_TOKENS[0]
EOS_TOKEN_ID = SPECIAL_TOKEN_TO_ID[EOS_TOKEN]
