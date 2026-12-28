# M3 实施方案：手写因果多头自注意力机制（Causal Multi-Head Self-Attention）

> **文档定位**：M3 落代码与验机前的唯一方案蓝图。明确核心设计边界、防坑约束、硬核验收标尺与两个执行停靠点。
>
> **相关资料**：承接 M2 统一配置与初始化工具（[../M2-minimal-lm/README.md](../M2-minimal-lm/README.md)） · 交互动画见 [m3_self_attention_animation.html](./m3_self_attention_animation.html)

---

## 0. 执行节奏与两个停靠点（Execution Gates）

M3 分 **2 个停靠点** 推进，完成停靠点 1 后停下来独立验收并向用户汇报真实实测结果，经确认后再进停靠点 2：

```text
[M3-plan.md 确认]
   │
   ▼
【停靠点 1】纯 PyTorch 手写 CausalSelfAttention + 惰性导出 + 全套数值/因果单测
   │  验收：前向因果最大误差 == 0.0、反向未来梯度严格全 0、与官方 SDPA 误差 < 1e-5、
   │        覆盖 tiny_15m & base_64m、含 1 秒微型梯度学习自检、全量 pytest 100% 通过
   ▼
【停靠点 2】沉淀 docs/M3-attention/README.md（关联已有交互动画）+ 勾选 docs/ROADMAP.md
   │  验收：学习笔记准确记录原理要点、实测误差数据、一键复现命令与动画入口
```

---

## 1. 核心设计约束与防坑约定

1. **纯净经典多头自注意力（MHA），严格不越界到 M4 / M5**
   - 实现 `CausalSelfAttention(config: ModelConfig)`，复用 M2 的 [config.py](../../src/llm_lab/model/config.py)（使用 `hidden_size`、`num_attention_heads`、`max_seq_len`、`attention_bias`、`dropout`、`initializer_range`）和 [minimal_lm.py](../../src/llm_lab/model/minimal_lm.py) 的 `init_lm_weights`。
   - **不提前引入** M4 的位置编码 / LayerNorm / 残差 / FFN，也**不提前引入** M5 的 RoPE、GQA（M3 暂不使用 `num_key_value_heads`，全部按 `num_attention_heads` 构造标准 MHA）、QK-Norm 和融合 SDPA 算子。
   - **不在 M3 强行把裸注意力塞进 M2 跑语料预训练**：正式语料训练与 500 字背诵验收留给紧接着的 M4（完整 GPT-2），M3 在单测中通过 1 秒微型合成梯度下降任务验证权重可正常学习。

2. **四个独立线性投影层，语义透明且对齐现代命名**
   - 使用 `q_proj`、`k_proj`、`v_proj`、`o_proj` 四个独立的 `nn.Linear(D, D, bias=config.attention_bias)`，不把 QKV 揉成单个 `c_attn`；
   - `CausalSelfAttention.__init__` 显式应用 `init_lm_weights(..., std=config.initializer_range)`，保证独立使用时初始化口径与整网一致；
   - 总参数量（当 `attention_bias=False` 时）严格等于 $4 \times D^2$（`tiny_15m` 为 `589,824` ≈ 0.59M，`base_64m` 为 `2,359,296` ≈ 2.36M）。

3. **手写缩放点积 + 非持久化因果掩码 + fp32 Softmax**
   - 显式拆头与换轴：`(B, T, D) → view(B, T, H, d_h) → transpose(1, 2) → (B, H, T, d_h)`；
   - 缩放点积除以 $\sqrt{d_h}$（`head_dim`，绝非 `hidden_size`）；
   - 下三角布尔掩码注册为 `register_buffer("causal_mask", torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)), persistent=False)`，不写入 checkpoint `state_dict`；前向按实际长度 `T` 动态切片 `[:T, :T]`；当 `T > max_seq_len` 或输入非三维/末维不匹配 `hidden_size` 时抛出清晰的 `ValueError`；
   - 在 Softmax 之前将上三角未来位置填充为 `-inf`（`masked_fill(~mask, float("-inf"))`），显式转为 `float32` 计算 `F.softmax(..., dim=-1)` 后再转回输入 `dtype`，防止 fp16/bf16 下溢或精度漂移；
   - 对注意力权重应用 `attn_dropout`，输出投影后应用 `resid_dropout`（`dropout=0.0` 时严格为恒等映射，且 `eval()` 模式下完全确定）；
   - 拼回维度：`.transpose(1, 2).contiguous().view(B, T, D)` → `o_proj`。

4. **简洁兼容的前向接口与惰性包导出**
   - 提供独立纯函数 `scaled_dot_product_attention_manual(q, k, v, causal_mask=None, dropout_p=0.0, training=False)`，方便教学阅读与独立单测；
   - `CausalSelfAttention.forward(x, return_attn_weights=False)`：
     - 默认 `return_attn_weights=False` 时直接返回形状 `(B, T, D)` 的输出张量，供 M4 无缝串联；
     - `return_attn_weights=True` 时返回 `(output, attn_weights)`，其中 `attn_weights` 形状为 `(B, H, T, T)`（Softmax 后的注意力概率分布，未经过随机丢弃前或清楚约定为 Softmax 概率分布，便于单测检查行和为 1 且上三角严格为 0）；
   - `src/llm_lab/model/__init__.py` 沿用 `__getattr__` 惰性导入 `CausalSelfAttention` 与 `scaled_dot_product_attention_manual`，确保仅导入 `ModelConfig` 时不触发 `import torch`。

---

## 2. 硬核验收标尺（先定标尺，再写代码）

| 序号 | 验收项 | 量化过关门槛 |
| :---: | :--- | :--- |
| **1** | **前向因果铁律** | 固定输入 `(B, T, D)`，将最后一个 Token（乃至任意后缀 `t >= k`）篡改为极大干扰值（如 `+1e4`），前面 `0 .. k-1` 所有位置的输出**逐元素严格不变**（`max_abs_diff == 0.0`） |
| **2** | **反向梯度铁律** | 仅对位置 `0 .. k` 的输出计算标量 Loss 并反向传播，输入在未来位置 `k+1 .. T-1` 上的梯度**严格全为 `0.0`**，且过去位置 `0 .. k` 存在非零有效梯度 |
| **3** | **官方 SDPA 数值等价铁律** | `eval()` 模式下（关闭 dropout），手写 `CausalSelfAttention` / `scaled_dot_product_attention_manual` 与 PyTorch 官方 `F.scaled_dot_product_attention(q, k, v, is_causal=True)` 逐元素对齐，float32 最大绝对误差 **`< 1e-5`** |
| **4** | **注意力权重性质校验** | `return_attn_weights=True` 返回 `(B, H, T, T)`：上三角严格全为 `0.0`，每行权重和与 `1.0` 误差 `< 1e-6`，第 0 个位置对自身权重严格为 `1.0` |
| **5** | **双配置与边界健壮性** | 覆盖 `tiny_15m`（`D=384, H=6, d_h=64`）与 `base_64m`（`D=768, H=8, d_h=96`）；覆盖 `T=1`、变长 `T < max_seq_len`、`T > max_seq_len` 显式报错、非法维度/宽度报错、参数量精确等于 $4D^2$（无偏置）且 `causal_mask` 不出现在 `state_dict()` 中；半精度（`bfloat16`/`float16`）前向无 `NaN`/`Inf` |
| **6** | **1 秒微型梯度学习自检** | 在极简合成序列记忆任务上对 `CausalSelfAttention` 跑几十步梯度下降，`q/k/v/o` 全部参数均收到非零梯度且 Loss 显著下降（降幅 `> 80%`） |

---

## 3. 代码落点与产物清单

- **停靠点 1（核心代码与单测）**
  - `src/llm_lab/model/attention.py`：`scaled_dot_product_attention_manual` 与 `CausalSelfAttention`
  - `src/llm_lab/model/__init__.py`：惰性导出新增符号（不引入顶层 `torch` 依赖）
  - `tests/test_m3_attention_torch.py`：覆盖全部 6 项硬核验收标尺的单元测试
  - `tests/test_m2_config.py`（或新增极小纯 Python 导入测试 `tests/test_m3_model_exports.py`）：校验 `llm_lab.model` 仅导入 `ModelConfig` 时仍不触发 `torch` 加载
- **停靠点 2（学习沉淀与收口）**
  - `docs/M3-attention/README.md`：M3 学习笔记（核心原理、实测验机数据、复现命令，关联已有交互动画 [m3_self_attention_animation.html](./m3_self_attention_animation.html)）
  - `docs/ROADMAP.md`：勾选 M3 并链接学习笔记

---

## 4. 分工与本机沙盒纪律

- **Codex（`gpt-6.3-astra` / `high`）**：严格按单个停靠点实现对应代码/单测/HTML，严禁越界提前做下一停靠点；沙盒内运行 `ruff` 与纯 Python 非 `torch` 测试（避开含 `torch` 的测试）。
- **主 Agent**：负责方案撰写、派单及在沙盒外运行全量 `.venv/bin/pytest`（覆盖 M0～M3）独立验收并向用户汇报；对停靠点 2 的 HTML 做独立浏览器视觉检验。
- **版本管理**：未经用户明确确认，不执行 `git commit` 或 `git push`。
