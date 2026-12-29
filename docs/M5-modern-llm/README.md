# M5 学习笔记：2026 现代稠密架构（对齐 MiniMind-3 / Qwen3）

> 🎬 **交互式手绘原理动画（两份）**：
> - **全景架构升级对照**：[m5_modern_architecture_animation.html](./m5_modern_architecture_animation.html) —— 左侧完整画出从 `input_ids` 到 `logits` 的 13 步真实计算流（8 个升级亮框可点、5 个沿用灰框不可点），右侧实时演示 M4→M5 对比、4 维微缩演算与本轮实测数据。
> - **RoPE 旋转位置编码专题**：[m5_rope_animation.html](./m5_rope_animation.html) —— 以“猫追鼠 / 昨天猫追鼠”真实例子贯穿 5 步，交互验证相对距离不变性、快慢指针与 `rotate_half` 逐格验算。
>
> 📈 **SwanLab 实测看板**：[m5_modern_tiny15m](https://swanlab.cn/@sirui_chen/llm-lab/runs/qbu9m4q2)（14.16M 现代稠密架构 · 1000 步全量验证曲线）
>
> 📋 **M5 工程实施方案与验收标尺**：见 [M5-plan.md](./M5-plan.md) · **跨版本考场总表**：见 [../benchmarks.md](../benchmarks.md)

---

## 一、M5 造出了什么

M5 在 [llm_modern.py](../../src/llm_lab/model/llm_modern.py) 中完成了从经典 GPT-2（M4）到 **2026 现代稠密架构 `ModernLLM`** 的全部 **9 处升级**，定型为仓库后续 M6 ～ M15（预训练、SFT、DPO、GRPO、Agent RL、蒸馏、KV Cache 推理）长期复用的主力骨架，并在 [hf_export.py](../../src/llm_lab/model/hf_export.py) 打通了与 Hugging Face 官方 `Qwen3ForCausalLM` 的无损权重导出与前向校验：

```text
input_ids [B, T]
   │
   ▼
词嵌入 embed_tokens [B, T, D]               # 去掉绝对位置表；预训练 dropout=0.0
   │
   ▼  × L 层 ModernBlock（Pre-RMSNorm，主干残差高速直通）：
   │    ├─ x = x + ModernAttention(input_layernorm(x), (freqs_cos, freqs_sin))
   │    │          └─ q/k/v_proj (GQA, 无 bias) → 拆头
   │    │             → 逐头 QK-Norm (只碰 Q,K；V 旁路直通)
   │    │             → RoPE rotate_half (只转 Q,K；V 旁路直通)
   │    │             → repeat_kv → 融合 SDPA / FlashAttention → o_proj (无 bias)
   │    └─ x = x + SwiGLU(post_attention_layernorm(x))
   │               └─ down_proj(silu(gate_proj(x)) * up_proj(x))   # 3 矩阵门控，无 bias
   │
   ▼
最终归一化 norm(x) (RMSNorm)
   │
   ▼
权重共享 lm_head [D → V]  ──▶  logits [B, T, V] / fp32 Cross-Entropy Loss
```

两档主力现代配置的精确参数拆解（权重共享严格去重，RoPE 缓存与因果掩码均为非持久化 buffer，不落盘 checkpoint）：

| 模块 | `tiny_15m`（本地擂台，`D=384, L=6, 6:2, I=1024`） | `base_64m`（V1 主力，`D=768, L=8, 8:4, I=2048`） |
| :--- | ---: | ---: |
| 词嵌入 `embed_tokens`（与 `lm_head` 共享） | `4,718,592` (33.3%) | `9,437,184` (15.4%) |
| `L` 层 × 双 `Pre-RMSNorm` + 终 `norm` | `4,992` (<0.1%) | `13,056` (<0.1%) |
| `L` 层 × `ModernAttention`（GQA + 逐头 QK-Norm，无 bias） | `2,360,064` (16.7%) | `14,157,312` (23.1%) |
| `L` 层 × `SwiGLU`（3 矩阵门控，无 bias） | `7,077,888` (50.0%) | `37,748,736` (61.5%) |
| **精确总参数量** | **`14,161,536`（14.16M）** | **`61,356,288`（61.36M）** |

> **公平对照账**：[tiny_15m.yaml](../../configs/model/tiny_15m.yaml) 的总参数（`14.16M`）比 M4 的 `tiny_15m_classic`（`15.56M`）还**少 140 万（`-9.0%`）**，其中 SwiGLU 3 矩阵（$3 \times 384 \times 1024 = 1,179,648$）与经典 GELU 2 矩阵（$2 \times 384 \times 1536 = 1,179,648$）参数量精确一分不差。

---

## 二、9 处现代架构升级速查与工程铁律

| # | 升级项 | 改了什么（M4 → M5） | 核心原理与必须守住的代码铁律 |
| :---: | :--- | :--- | :--- |
| **1** | **Pre-RMSNorm** | `LayerNorm` → `RMSNorm` | 砍掉减均值与偏置 $\beta$，只做均方根稳幅；算分母必须先转 `float32` 再转回原 `dtype`，`eps=1e-6`，一维 `weight` 全初始化为 `1.0` 且 AdamW 不做 `weight_decay` |
| **2** | **RoPE 旋转位置编码** | 绝对位置查表 → 旋转 `Q/K` | 零可学习参数；把每个头 $d_h$ 维两两配成 $d_h/2$ 根快慢指针（`rope_theta=1e6`），各自按绝对位置旋转，点积时自动抵消为相对距离 $(m-n)$ 且**完全兼容 KV Cache 零重算**；必须用前后对半 **`rotate_half`** 对齐 Qwen3，且**绝不旋转 `V`**；预留 `rope_scaling` 钩子给 M16 YaRN |
| **3** | **SwiGLU 门控 FFN** | `GELU` 2 矩阵 → `SwiGLU` 3 矩阵 | `down_proj(silu(gate_proj(x)) * up_proj(x))` 用动态阀门逐维过滤特征；中间维由 $4D$ 缩至 $\frac{8}{3}D$（对齐 64 倍数），精确锁死同参数量下表达力更强 |
| **4** | **GQA 分组查询注意力** | `MHA` → `GQA`（`6:2` / `8:4`） | 保留全部 `Q` 头视角，多组 `Q` 共享少量 `K/V` 头；`k_proj`/`v_proj` 变瘦且推理 **KV Cache 显存与带宽直接省 2～3 倍** |
| **5** | **逐头 QK-Norm** | 新增每头 `Q/K` RMSNorm | 防止训练中 `W_Q/W_K` 变大导致注意力点积爆炸、Softmax 坍缩成尖刺；**铁律：按 `head_dim` 独立归一化，且必须在 `拆头 → QK-Norm → RoPE` 顺序中排在 RoPE 之前** |
| **6** | **线性层全去偏置** | `bias=True` → `bias=False` | 全部投影与 FFN 线性层去掉 `+ b`，大规模训练更稳、算子更清爽 |
| **7** | **预训练去 Dropout** | `dropout=0.1` → `0.0`（留开关） | 海量单轮预训练主要矛盾是欠拟合而非过拟合，关掉 Dropout 释放 10% 容量并大幅提速；配置开关保留给后续 SFT 按需启用 |
| **8** | **词表权重共享** | `embed_tokens ≡ lm_head` | 入口与出口共用同一词表矩阵，15M 省 33% / 64M 省 15.4% 参数；严格按“全网初始化 → 残差输出投影 $1/\sqrt{2L}$ 缩放 → 最后绑定共享”顺序执行 |
| **9** | **融合 SDPA + HF 校验** | 手写注意力 → `F.scaled_dot_product_attention` + HF 导出 | 分块在片上高速缓存算完，显存从 $O(T^2)$ 降至 $O(T)$；保留手写开关用于数值互验；权重 1:1 映射导出给官方 `Qwen3ForCausalLM` 验明正身 |

---

## 三、M5 独立验收实测结果

### 1. 停靠点 1 ～ 2：底层铁律与 HF `Qwen3ForCausalLM` 官方零误差对齐

| 验收项 | 门槛 | 独立实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| **精确参数量** | `14,161,536` / `61,356,288` | `tiny_15m` = **`14,161,536`**，`base_64m` = **`61,356,288`** | ✅ |
| **整网前向 / 反向因果铁律** | 严格 `== 0.0` | 前向后缀篡改前缀误差 **`0.0`**；反向未来嵌入梯度 **`0.0`** | ✅ |
| **融合 SDPA vs 手写路径** | `< 1e-5` | `tiny_15m` = **`1.91e-6`**，`base_64m` = **`4.17e-6`** | ✅ |
| **HF `Qwen3ForCausalLM` 对齐** | Logits & Loss `< 1e-5` | `tiny_15m`（`tie=True/False`）与 `base_64m` 均达到 **`0.00e+00`**（`transformers 5.27.1`） | ✅ |
| **全量回归与代码规范** | 100% 通过 / 0 告警 | `.venv/bin/pytest` **346 passed**（M0 ～ M5）；`ruff check` 0 告警 | ✅ |

### 2. 停靠点 3A：主擂台收官曲线 —— `M5-modern`（14.16M）全面击穿 `M4-classic`（15.56M）

同配方：`batch_size=16, seq_len=256`（1000 步共 `4,096,000` tokens），`AdamW(lr=1e-3 → 1e-4 cosine, warmup=50, wd=0.1 on ndim>=2, grad_clip=1.0)`，`seed=42`，全量 `val.bin`（`723,605` 目标，`bytes_per_token=3.236315`）。

| 步数 | `M4-classic` Val Loss / BPB | `M5-modern` Val Loss / BPB | 同期 BPB 领先 |
| ---: | :---: | :---: | :---: |
| 0 | `9.5077` / `4.2384` | `9.4918` / `4.2313` | `-0.0071`（均落 `[9.30, 9.55]`） |
| 200 | `6.2002` / `2.7639` | `6.1297` / `2.7325` | `-0.0314` |
| 400 | `5.9965` / `2.6732` | `5.8152` / `2.5923` | `-0.0809` |
| 600 | `5.8539` / `2.6096` | **`5.5724` / `2.4841`** | **`-0.1255`**（600 步即已击穿 M4 的 1000 步终榜！） |
| 800 | `5.7735` / `2.5737` | `5.4446` / `2.4271` | `-0.1466` |
| **1000** | **`5.7315` / `2.5550`** | **`5.3834` / `2.3998`** | **`-0.1552`**（少 9% 参数、耗时 `352.5s < 360.9s`） |

### 3. 停靠点 3B：4 项 1000 步满配单变量消融（控制变量：相对 `M5-modern` 每次只退回 1 项）

| 实验 | 参数量 | Train Loss | Val Loss (↓) | Val BPB (↓) | Δ Val BPB | 吞吐 (tok/s) | 耗时 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M4-classic`（经典全套） | 15,562,752 | 5.0053 | 5.7315 | 2.5550 | +0.1552 | 15,715 | 360.9 |
| **`M5-modern`（现代全套）** | **14,161,536** | **4.5660** | **5.3834** | **2.3998** | **+0.0000** | **15,362** | **352.5** |
| `A -RoPE`（退回绝对位置表） | 14,358,144 | 4.9324 | 5.6585 | 2.5225 | **+0.1227** | 13,986 | 389.0 |
| `B -SwiGLU`（精确同参 GELU） | 14,161,536 | 4.6274 | 5.4252 | 2.4185 | **+0.0186** | 13,188 | 414.3 |
| `C -GQA`（退回 6:6 MHA） | 15,341,184 | 4.5399 | 5.3509 | 2.3853 | **-0.0145** | 12,825 | 419.4 |
| `D +Dropout 0.1`（对齐 M4） | 14,161,536 | 4.6305 | 5.4082 | 2.4109 | **+0.0110** | 11,713 | 446.5 |

**核心实证结论：**
1. **RoPE 是头号功臣**：仅去掉 RoPE 一项就倒退 **`+0.1227 BPB`**，独占 M5 领先 M4 总幅度的 **79%**。
2. **SwiGLU 同参稳赢**：参数量严格同为 `14,161,536` 时，门控三矩阵比 GELU 两矩阵稳赢 **`0.0186 BPB`**（`0.0418 Val Loss`）。
3. **GQA 性价比极高**：6:6 MHA 多 118 万参数、推理 KV Cache 暴涨 **3 倍**、训练吞吐慢 **16.5%**，仅换来 `0.0145 BPB`（0.6%）的微弱差异。
4. **纯架构红利占比超 93%**：即便打开 `dropout=0.1` 对齐 M4，`M5 + Dropout` 仍以 `2.4109` 领先 M4 **`-0.1441 BPB`**，且关闭 Dropout 顺带带来 **+31%** 训练吞吐提升。

### 4. 停靠点 3C：压测 E —— QK-Norm 高学习率防爆测试（`lr=8e-3 → 8e-4`, 200 步）

| QK-Norm | 发散 | Max Grad Norm | **Max Attn Logit（注意力打分峰值）** | Final Val Loss | Val BPB (↓) | 耗时 (s) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **开 (`on`)** | 否 | 13.0368 | **`9.36`**（全程锁死个位数） | **6.3710** | **2.8401** | 79.5 |
| **关 (`off`)** | 否（fp32+裁剪兜底） | 11.3810 | **`940.12`**（第 170 步，**飙升 100 倍！**） | 6.3934 | 2.8501 | 76.0 |

关闭 QK-Norm 后仅 20 步注意力打分峰值即飙至 `83.5`、40 步冲上 `415.5`、最高达 **`940.12`**；本地 MPS 以 `float32` + `grad_clip=1.0` 才未直接溢出 `NaN`，在 GPU 半精度长训中极易引爆 Softmax 尖刺与 Loss Spike。开启 QK-Norm 仅增 `768` 个参数，即将峰值稳压低 **100 倍**并取得更优验证 BPB。

---

## 四、一键复现与检验

```bash
# 1. 运行全量回归单测（含 M5 底层验机、HF Qwen3 对齐与脚本单测）
.venv/bin/pytest -v

# 2. 单独复现主擂台 M5-modern（1000 步 + 同步 SwanLab 看板）
.venv/bin/python scripts/run_m5_arena.py --runs modern --swanlab

# 3. 复现完整 7 路实验（主擂台 + 4 项 1000 步满配消融 + 200 步 QK-Norm 压测）
.venv/bin/python scripts/run_m5_arena.py --runs all --swanlab
```
