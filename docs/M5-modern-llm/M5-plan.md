# M5 实施方案：逐件升级为「2026 现代稠密架构」（对齐 MiniMind-3 / Qwen3）

> **文档定位**：M5 落代码、做 HF 官方校验与跑满配擂台/消融实验前的唯一方案蓝图。明确 9 项现代升级的设计契约、防坑约束、硬核验收标尺与四个执行停靠点。
>
> **相关资料**：承接 M4 经典 GPT-2 基线（[../M4-gpt-classic/README.md](../M4-gpt-classic/README.md)） · 跨版本考场总表见 [../benchmarks.md](../benchmarks.md) · RoPE 交互式原理动画见 [m5_rope_animation.html](./m5_rope_animation.html)

---

## 0. 执行节奏与四个停靠点（Execution Gates）

M5 分 **4 个停靠点** 推进。每完成一个停靠点停下来由主 Agent 独立验收并向用户汇报真实实测结果，经确认后再推进下一停靠点：

```text
[M5-plan.md 确认]
   │
   ▼
【停靠点 1】定型核心现代模型 llm_modern.py + 惰性导出 + 全套底层数值/因果/SDPA 单测
   │  验收：整网前向因果误差 == 0.0、反向未来梯度 == 0.0、融合 SDPA 与手写路径误差 < 1e-5、
   │        RoPE 相对距离不变性通过、精确参数量 tiny_15m == 14,161,536 / base_64m == 61,356,288、
   │        残差输出投影缩放初始化与第 0 步理论 Loss 贴合 ln(12288)、半精度无 NaN、全量 pytest 全绿
   ▼
【停靠点 2】安装 transformers>=4.51.0 + HF Qwen3ForCausalLM 权重导出桥 hf_export.py + 官方对齐单测
   │  验收：tiny_15m（tie=True/False）与 base_64m 导出的 HF Qwen3ForCausalLM 同输入前向
   │        全量 logits 最大绝对误差 < 1e-5、交叉熵 Loss 误差 < 1e-5、全量 pytest 全绿
   ▼
【停靠点 3】M5 总擂台 + 1000 步满配 4 项单变量消融 + 200 步 QK-Norm 压测脚本与本地实跑
   │  验收：① 主擂台 M5-modern（14.16M, 1000 步）全程无 NaN/Spike，全量 Val BPB 显著击穿 M4 的 2.5550；
   │        ② 4 项 1000 步满配消融（-RoPE / -SwiGLU / -GQA / +Dropout 0.1）产出完整同口径对照表；
   │        ③ 200 步高学习率 QK-Norm 压测清晰记录注意力打分峰值、梯度范数与稳定性差异
   ▼
【停靠点 4】沉淀 docs/M5-modern-llm/README.md + 更新 docs/benchmarks.md + 勾选 docs/ROADMAP.md
   │  验收：学习笔记完整记录 9 项原理速查、RoPE 动画入口、HF 对齐误差、总擂台与 4+1 消融数据及复现命令
```

---

## 1. 核心设计约束与防坑约定

### 1.1 主干绝对干净，定型供 M6 ～ M15 长期复用
- `src/llm_lab/model/llm_modern.py` **严格只实现 2026 现代稠密架构**（对齐 MiniMind-3 / Qwen3 全部 9 处升级），直接复用 M2 的 [config.py](../../src/llm_lab/model/config.py)（`ModelConfig` 所有字段已齐备，无需破坏性改动）和 [minimal_lm.py](../../src/llm_lab/model/minimal_lm.py)（`LMOutput`、`init_lm_weights`）。
- **严禁污染主干**：不在 `llm_modern.py` 中塞入“绝对位置编码 / GELU 经典分支”等历史兼容开关；消融 A（`-RoPE`）和消融 B（`-SwiGLU`）仅在 M5 专属消融脚本中做极薄的局部模块替换。
- **严控里程碑边界**：M5 不提前实现 M9 的 Document Mask、M15 的 KV Cache 与 M16 的完整 YaRN 缩放逻辑，仅在 `precompute_rope_freqs(..., rope_scaling=None)` 预留签名钩子（M5 传入非 `None` 时抛出清晰 `NotImplementedError`）。

### 1.2 九处现代架构升级与逐件契约
1. **Pre-RMSNorm (`RMSNorm`)**：
   - 仅保留可学习一维权重 `weight`（初始化为全 `1.0`），无偏置 `bias`；
   - 前向按 Qwen3 / MiniMind-3 口径先升维到 `float32` 算均方根：`x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)`，再转回输入原 `dtype` 后乘以 `self.weight`；`eps = config.rms_norm_eps`（默认 `1e-6`）。
2. **RoPE 旋转位置编码 (`precompute_rope_freqs` / `rotate_half` / `apply_rotary_pos_emb`)**：
   - 逆频率按 `inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))` 计算，`rope_theta = 1_000_000.0`；
   - 预计算 `freqs_cos`、`freqs_sin`（形状 `[max_seq_len, head_dim]`，按 `torch.cat([freqs, freqs], dim=-1)` 拼接），注册为 `register_buffer(..., persistent=False)`，不落盘 checkpoint；
   - 采用与 Qwen3 / MiniMind-3 / HF 完全一致的**前后对半配对 `rotate_half`**（严禁写成奇偶交错），仅旋转 `Q` 和 `K`，不碰 `V`。
3. **SwiGLU 门控前馈网络 (`SwiGLU`)**：
   - 三矩阵线性层 `gate_proj: D → I`、`up_proj: D → I`、`down_proj: I → D`，均遵循 `bias=config.mlp_bias`（现代配置 `False`）；
   - 前向：`self.resid_dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))`。
4. **GQA 分组查询注意力 (`ModernAttention` + `repeat_kv`)**：
   - `q_proj: D → H * d_h`，`k_proj / v_proj: D → H_kv * d_h`，`o_proj: H * d_h → D`，均遵循 `bias=config.attention_bias`（现代配置 `False`）；
   - `num_key_value_groups = H // H_kv`（`tiny_15m` 为 `6:2 = 3` 组，`base_64m` 为 `8:4 = 2` 组）；通过 `repeat_kv` 在注意力计算前逻辑展开 KV 头对齐 Q 头。
5. **Per-Head QK-Norm**：
   - 当 `config.use_qk_norm=True` 时，构造 `q_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)` 与 `k_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)`；
   - **顺序铁律**：严格执行 `线性投影 → 拆头 (B, T, H/H_kv, d_h) → QK-Norm → 转置 (B, H/H_kv, T, d_h) → RoPE`，与 `Qwen3Attention` 逐行等价。
6. **去偏置与零 Dropout 默认配置**：
   - `tiny_15m.yaml` 与 `base_64m.yaml` 已锁定 `attention_bias: false`、`mlp_bias: false`、`dropout: 0.0`；代码中仍尊重配置值以支持消融 D（`dropout=0.1`）与后续 SFT 按需开启。
7. **词表权重共享与初始化顺序铁律**：
   - 初始化严格分三步：① 全网 `self.apply(partial(init_lm_weights, std=config.initializer_range))`（保留 `RMSNorm.weight = 1.0`）；② 每层残差输出投影 `layer.self_attn.o_proj.weight` 和 `layer.mlp.down_proj.weight` 按 $\mathcal{N}\!\left(0,\; (\text{initializer\_range} / \sqrt{2 \times \text{num\_hidden\_layers}})^2\right)$ 重新缩放初始化；③ 最后执行 `if config.tie_word_embeddings: self.lm_head.weight = self.embed_tokens.weight`。
8. **融合 SDPA + 手写对照双路径**：
   - `ModernAttention` 支持 `use_sdpa: bool = True`（默认走 `F.scaled_dot_product_attention(q, k, v, dropout_p=..., is_causal=True)`）；
   - 当 `use_sdpa=False` 或 `return_attn_weights=True`（以及压测 E 需要记录最大注意力打分峰值时）自动走 fp32 Softmax 手写路径，复用 M3 因果掩码逻辑，便于数值互验与可观测性。
9. **整网命名与 Hugging Face `Qwen3ForCausalLM` 1:1 对齐**：
   - `ModernLLM` 子模块命名直接对齐 Qwen3 / MiniMind-3：`embed_tokens`、`layers`（每层含 `input_layernorm`、`self_attn`、`post_attention_layernorm`、`mlp`）、`norm`、`lm_head`；
   - 前向契约完全兼容 M2/M4：`forward(input_ids, targets=None, ignore_index=-100) -> LMOutput`（不二次错位、fp32 算 `cross_entropy`），提供去重 `num_parameters(trainable_only=False)` 与超窗自动滑窗截断的 `generate(...)`；
   - `src/llm_lab/model/__init__.py` 保持 `__getattr__` 惰性导出，仅导入 `ModelConfig` 时绝不加载 `torch` 或 `transformers`。

### 1.3 HF `Qwen3ForCausalLM` 权重导出桥契约 (`src/llm_lab/model/hf_export.py`)
- 提供三个干净函数：`to_hf_qwen3_config(config: ModelConfig)`、`to_hf_qwen3_state_dict(model: ModernLLM)`、`export_to_hf_qwen3(model: ModernLLM)`；
- 校验前置条件：若 `not config.use_qk_norm` 或 `config.mlp_bias`（标准 `Qwen3ForCausalLM` 强制启用 QK-Norm 且 MLP 无偏置），抛出清晰的 `ValueError`；
- 准确映射 `tie_word_embeddings=True` 与 `False` 两种场景下的 `model.embed_tokens.weight` 与 `lm_head.weight`，并按原模型所在设备与 dtype 完成加载；
- 注意 `transformers>=4.51.0` 中 `Qwen3Config` 的 `rope_theta` / `rope_parameters` 兼容写法，确保在已安装的 `transformers` 版本上无 deprecation 或字段错位。

### 1.4 擂台赛与 1000 步满配消融配方（与 M4 100% 锁死同口径）
- **数据与验证**：M1 冻结 `data/tokens/train.bin`（14.82M tokens）与全量 `data/tokens/val.bin`（723,605 有效目标，`bytes_per_token = 3.236315`）。
- **主擂台 + 消融 A ～ D（全部 1000 步满配）**：
  - 统一超参：`batch_size = 16`，`seq_len = 256`（4,096 tokens/步，总计 **4.10M tokens**），`train_steps = 1000`，`AdamW(lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)`（1D 参数及 RMSNorm `weight_decay=0.0`，去重共享权重），`warmup_steps = 50`，Cosine 衰减至 `min_lr = 1e-4`，`grad_clip = 1.0`，`seed = 42`，第 `0` 步与每 `200` 步（及第 `1000` 步）跑全量 `val.bin`：
    1. **`modern`（主擂台选手）**：[configs/model/tiny_15m.yaml](../../configs/model/tiny_15m.yaml)（14,161,536 参数），正面挑战 `M4-classic`（15,562,752 参数，`Val Loss = 5.7315` / `Val BPB = 2.5550`）。
    2. **`ablation_no_rope`（消融 A）**：在 `modern` 基础上仅去掉 RoPE（用恒等旋转替换 `apply_rotary_pos_emb` 并在入口外挂可学习绝对位置表 `Embedding(512, 384)`，仅限消融脚本内薄包装）。
    3. **`ablation_gelu`（消融 B）**：在 `modern` 基础上仅把每层 `SwiGLU(384, 1024)` 替换为同参数量 `ClassicFFN(384, 1536, bias=False)`（FFN 参数量精确同为 `1,179,648`）。
    4. **`ablation_mha`（消融 C）**：直接修改 `ModelConfig` 的 `num_key_value_heads = 6`（从 6:2 GQA 退回 6:6 MHA）。
    5. **`ablation_dropout`（消融 D）**：直接修改 `ModelConfig` 的 `dropout = 0.1`（剥离单轮预训练关 Dropout 红利，验证纯现代架构净收益）。
- **压测 E（`stress_qk_norm`，200 步高学习率防爆实验）**：
  - 在 `tiny_15m` 上固定 `seed = 42`、`train_steps = 200`、`warmup_steps = 20`，调高学习率（默认 `lr = 8e-3`，Cosine 到 `8e-4`，支持 CLI 参数调整；若 `8e-3` 尚未拉开显著差异可记录并按实测调整压测档位），仅切换 `use_qk_norm = True` vs `False`；
  - 每步记录 `train_loss`、`grad_norm`，并定期/每步采样记录注意力未缩放或缩放后的**最大打分峰值 `max_attn_logit`**（利用手写路径或极轻采样 hook），直观展示 QK-Norm 的限压稳态效果。

---

## 2. 硬核验收标尺（先定标尺，再写代码）

| 序号 | 验收项 | 量化过关门槛 |
| :---: | :--- | :--- |
| **1** | **整网前向与反向因果铁律** | `eval()` 模式下篡改后缀 `t >= k`，位置 `0 .. k-1` 的 logits 最大绝对误差 **`== 0.0`**；仅对 `0 .. k` 算 Loss 反向传播，嵌入层后半段 `k+1 .. T-1` 的梯度**严格全为 `0.0`**（覆盖 `tiny_15m` 与 `base_64m`） |
| **2** | **零件与双路径数值等价** | ① RoPE 相对距离不变性：相同 `m - n` 平移后 `q_rot · k_rot` 误差 `< 1e-6`；② `ModernAttention` 融合 SDPA 与手写路径前向最大绝对误差 **`< 1e-5`**；③ 精确参数量：`tiny_15m == 14,161,536`、`base_64m == 61,356,288`；④ 残差输出投影方差贴合 $(0.02/\sqrt{2L})^2$；⑤ `freqs_cos`/`freqs_sin` 不落入 `state_dict()`；⑥ `generate()` 超窗滑窗截断不崩、半精度（`bf16`/`fp16`）无 `NaN`/`Inf`、惰性导入不加载 `torch` |
| **3** | **HF `Qwen3ForCausalLM` 官方对齐铁律** | `tiny_15m`（`tie=True` 与 `tie=False`）与 `base_64m` 导出的标准 HF `Qwen3ForCausalLM`，与自研 `ModernLLM` 同输入前向全量 logits 最大绝对误差 **`< 1e-5`**，带目标交叉熵 Loss 误差 **`< 1e-5`** |
| **4** | **主擂台：M5 全面胜出 M4** | `M5-modern`（14.16M，1000 步）第 0 步全量 `val_loss` 落在 **`[9.30, 9.55]`**；全程无 `NaN` / Loss Spike；最终全量 **`Val BPB` 显著击穿 `M4-classic` 的 `2.5550`**（`Val Loss < 5.7315`） |
| **5** | **4 项满配消融 + 1 项压测闭环** | 消融 A ～ D 全部跑完 1000 步并输出统一对比总表（含精确参数量、`Val Loss`、`Val BPB`、相对 `M5-modern` 差值与耗时）；压测 E 完整产出开/关 QK-Norm 的 Loss、梯度范数与注意力打分峰值对照记录 |
| **6** | **全量回归无退化** | 全量 `.venv/bin/pytest`（覆盖 M0 ～ M5）**100% 通过**，所有新增与修改文件 `ruff check` 0 告警 |

---

## 3. 代码落点与产物清单

- **停靠点 1（核心现代模型与底层单测）**
  - `src/llm_lab/model/llm_modern.py`：`RMSNorm`、`precompute_rope_freqs`、`rotate_half`、`apply_rotary_pos_emb`、`repeat_kv`、`SwiGLU`、`ModernAttention`、`ModernBlock`、`ModernLLM`
  - `src/llm_lab/model/__init__.py`：惰性导出 M5 核心符号
  - `tests/test_m5_exports.py`：纯 Python 惰性导出与配置兼容测试（不含 `torch`，Codex 沙盒内可跑）
  - `tests/test_m5_modern_llm_torch.py`：覆盖标尺 1～2 的完整零件、整网因果、SDPA 等价、参数量、初始化、超窗生成与半精度单测
- **停靠点 2（HF `Qwen3ForCausalLM` 导出桥与对齐单测）**
  - 环境增量：主 Agent 在 `.venv` 中安装纯 Python 包 `transformers>=4.51.0`（不动 PyTorch 2.16.0）
  - `src/llm_lab/model/hf_export.py`：`to_hf_qwen3_config`、`to_hf_qwen3_state_dict`、`export_to_hf_qwen3`
  - `src/llm_lab/model/__init__.py`：惰性导出 HF 导出函数
  - `tests/test_m5_hf_export_torch.py`：覆盖标尺 3 的 `tiny_15m`（tie 开/关）、`base_64m` 对齐与非法配置报错单测
- **停靠点 3（擂台赛、满配消融、压测脚本与实跑）**
  - `scripts/run_m5_arena.py`：统一执行主擂台 `modern`、1000 步满配消融 `ablation_no_rope` / `ablation_gelu` / `ablation_mha` / `ablation_dropout` 及 200 步压测 `stress_qk_norm`（产物落 `outputs/m5_arena/`，自动汇总对比表，支持 `--swanlab`）
  - `tests/test_m5_scripts.py`：纯 Python CLI 参数、任务筛选与汇总格式化单测（不含 `torch`）
- **停靠点 4（学习沉淀与收口）**
  - `docs/M5-modern-llm/README.md`：M5 学习笔记（9 项现代升级速查、关联 [m5_rope_animation.html](./m5_rope_animation.html)、HF 对齐实测、主擂台 & 4+1 消融总表、结论复盘与一键复现命令）
  - `docs/benchmarks.md`：填入 `M5-modern` 实测 `Train Loss`、`Val Loss`、`Val BPB` 与 SwanLab 链接
  - `docs/ROADMAP.md`：勾选 M5 并链接学习笔记

---

## 4. 分工与本机沙盒纪律

- **Codex（`gpt-6.3-astra` / `high`）**：严格按单个停靠点实现对应代码与单测，严禁越界提前做下一停靠点；沙盒内仅运行 `ruff` 与纯 Python 非 `torch` 测试（避开含 `torch` 的测试）。
- **主 Agent**：负责方案撰写、派单、安装 `transformers>=4.51.0`、在沙盒外运行全量 `.venv/bin/pytest` 以及 `scripts/run_m5_arena.py` 独立实跑验收，向用户汇报真实结果后再推进下一停靠点。
- **版本管理**：未经用户明确确认，不执行 `git commit` 或 `git push`。
