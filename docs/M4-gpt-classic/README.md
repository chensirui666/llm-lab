# M4 学习笔记：第一版经典 Transformer（GPT-2 风格）

> 🎬 **交互式手绘原理动画**：直接在浏览器打开 [m4_transformer_block_animation.html](./m4_transformer_block_animation.html)，左侧点击完整 Pre-LN Block 任意模块（`LN1 → Attention → Res1 → LN2 → FFN → Res2`），右侧实时查看 4 维具体词向量的数值变化，重点剖析 FFN 的升维探测、GELU 非线性开关对比与降维语义抽屉。
>
> 📈 **SwanLab 实测看板**：[m4_classic_tiny15m](https://swanlab.cn/@sirui_chen/llm-lab/runs/ipqsuh7q)（15.56M 经典 GPT-2 · 1000 步全量验证曲线）
>
> 📋 **M4 工程实施方案与验收标尺**：见 [M4-plan.md](./M4-plan.md) · **跨版本考场总表**：见 [../benchmarks.md](../benchmarks.md)

---

## 一、M4 造出了什么

M2 造出了首尾壳子（`Embedding → LM Head`），M3 单独锻造出了上下文零件（`CausalSelfAttention`）。M4 在 [gpt_classic.py](../../src/llm_lab/model/gpt_classic.py) 中补齐了剩余 4 块经典积木——**绝对位置编码、前馈网络 FFN、残差连接、LayerNorm**——堆叠多层拼出了仓库里第一台完整、可训练、能自回归续写的经典解码器大模型 **`GPTClassic`**（Pre-LN GPT-2 风格）：

```text
input_ids [B, T]
   │
   ▼
词嵌入 [B, T, D]  +  位置嵌入 [T, D]  ──▶  emb_dropout
   │
   ▼  × L 层 GPTClassicBlock（Pre-LN）：
   │    ├─ x = x + CausalSelfAttention(ln1(x))
   │    └─ x = x + ClassicFFN(ln2(x))          # D → 4D → GELU → D
   │
   ▼
最终层归一化 ln_f(x)
   │
   ▼
权重共享 LM Head [D → V]  ──▶  logits [B, T, V] / fp32 Cross-Entropy Loss
```

配套新增了本地代理小模型对标配置 [tiny_15m_classic.yaml](../../configs/model/tiny_15m_classic.yaml)（`V=12288, D=384, L=6, H=6, FFN=1536, max_seq_len=512, bias=True, dropout=0.1, tied=True`），精确总参数量 **`15,562,752`（15.56M）**：

| 模块 | 计算公式 | 精确参数量 | 占比 |
| :--- | :--- | ---: | ---: |
| 词嵌入 `embed_tokens`（与 `lm_head` 共享） | $12288 \times 384$ | `4,718,592` | 30.3% |
| 位置嵌入 `embed_positions` | $512 \times 384$ | `196,608` | 1.3% |
| 6 层 × `ln1` + `ln2` | $6 \times 2 \times (384 + 384)$ | `9,216` | 0.1% |
| 6 层 × `CausalSelfAttention`（MHA + bias） | $6 \times 4 \times (384^2 + 384)$ | `3,548,160` | 22.8% |
| 6 层 × `ClassicFFN`（`384→1536→384` + bias） | $6 \times (2 \times 384 \times 1536 + 1536 + 384)$ | `7,089,408` | **45.6%** |
| 最终 `ln_f` | $384 + 384$ | `768` | <0.1% |
| **总计** | | **`15,562,752`** | **100%** |

> **为什么特意设 `intermediate_size = 1536`（$4D$）？** 经典 GELU FFN 只有 **2 个矩阵**（$2 \times 384 \times 1536 = 1,179,648$），而下一关 M5 现代 SwiGLU 有 **3 个矩阵**（$3 \times 384 \times 1024 = 1,179,648$）——精确到个位数等参数；且 M5 升级 GQA + RoPE + 去 bias 后总参数反而降到 `14.16M`，保证 M4 vs M5 擂台赛完全公平。

---

## 二、5 个核心原理与工程防坑收获

1. **可学习绝对位置编码（为什么需要 & 硬伤在哪）**
   - 纯自注意力对前文 $V$ 做加权求和满足交换律，打乱前文词序对当前位置输出误差精确为 `0.0`（位置盲）。
   - GPT-2 建了一张 `[max_seq_len, D]` 的位置查表，第 $i$ 个位置取第 $i$ 行整条 $D$ 维向量与词嵌入逐元素相加，只在进第 1 层前加一次即可顺着残差流传遍全网。
   - **硬伤**：超过 `max_seq_len` 会越界（因此 `generate()` 必须做滑窗截断 `generated[:, -max_seq_len:]`）；且若训练切窗 `seq_len=256 < max_seq_len=512`，位置表后半段在训练期从未收到梯度——这是 M5 升级 RoPE、M16 做 YaRN 扩展的直接原因。

2. **FFN 不是“前向传播”，而是单点非线性加工 + 知识记忆库**
   - **Attention** 负责跨词横向搬运上下文线索（线性加权）；**FFN** 完全不跨词，对每个词独立做 `Linear(D → 4D) → GELU → Linear(4D → D)`，占主体参数整整 2/3。
   - 升维把特征摊开到 4 倍宽工作台，**GELU** 提供核心非线性开关（掐灭未命中神经元），降维相当于拉开命中的“答案抽屉”写回主干道。

3. **残差连接（ResNet 思想）与 GPT-2 残差缩放初始化**
   - 每个 Block 内做两次残差相加：`x = x + Δ_attn`、`x = x + Δ_ffn`。前向把主干变成“往底稿打补丁的残差流”；反向求导产生保底的 `1 + ∂F/∂x`，彻底解决深层梯度消失。
   - **$1/\sqrt{2L}$ 残差缩放初始化**：$L$ 层共累加 $2L$ 条随机分支，若不缩放到第 0 步主干方差会膨胀 $2L$ 倍。将每层 `attn.o_proj.weight` 和 `ffn.down_proj.weight` 初始化标准差缩为 $0.02 / \sqrt{2L}$，即可稳住任意深度的初始数值幅度与理论盲猜 Loss。
   - **初始化顺序铁律**：先全网 `init_lm_weights(0.02)` → 再缩放残差输出层 → 最后绑定 `lm_head.weight = embed_tokens.weight`，绝不重复覆写共享权重。

4. **LayerNorm 与 Pre-LN vs Post-LN**
   - `LayerNorm` 仅沿单个词自己的最后一维 $D$ 计算均值与方差，**词与词之间零交互，天然守住因果铁律**。
   - 2017 原版 Transformer 采用 **Post-LN**（`LN(x + Sublayer(x))`），LN 横插在主干上会干扰深层梯度直通；2019 **GPT-2 起改用 Pre-LN**（`x + Sublayer(LN(x))` + 末尾 `ln_f`），让主干成为无障碍纯加法通道，训练极度稳定并沿用至今（M5 仅将其中的 LayerNorm 替换为更轻量的 RMSNorm）。

5. **三道互补验收锁与代理小模型（Proxy Model）意义**
   - **单样本 500 字背诵**能一秒暴露断链、错位、位置盲和自回归滚雪球错误，但**抓不出“偷看未来”**——所以必须与**停靠点 1 因果铁律单测**、**真实语料全量 `val_bpb` 泛化基线**三道锁互补。
   - `base_64m`（61.36M）留给 M6～M15 上 Colab GPU 正式烧卡；本地 Mac 用 `15M` 代理小模型可在几分钟内完成可靠架构消融，验证完现代架构升级后再无缝放大到 64M 主力（架构定型后小/大模型底层代码完全一致，仅放大深度、宽度、头数、FFN 宽度与数据口粮）。

---

## 三、M4 独立验收实测结果

在本地 Apple Silicon（`.venv` 沙盒外）完成全部单测与两项实跑验收：

### 1. 停靠点 1：核心模型验机（256 项全量回归全绿）

| 验收项 | 过关门槛 | 独立实测结果 | 结果 |
| :--- | :--- | :--- | :---: |
| **全量单元测试（M0～M4）** | 100% 通过 | `.venv/bin/pytest -v` **256 / 256 passed**（`8.02s`）；M4 新增文件 `ruff` 0 告警 | ✅ |
| **整网前向因果铁律** | 后缀篡改前缀误差 `== 0.0` | `tiny_15m_classic` = **`0.0`**，`base_64m` = **`0.0`** | ✅ |
| **整网反向梯度铁律** | 未来嵌入梯度全 `0.0` | 未来位置非零梯度 = **`0`**，前缀与全部层均获有效梯度 | ✅ |
| **精确参数量** | `15,562,752` / `55,076,352` | `tiny_15m_classic` = **`15,562,752`**，`base_64m` = **`55,076,352`** | ✅ |
| **残差缩放初始化** | $0.02/\sqrt{2L}$ | `tiny_15m_classic`: `0.00577 / 0.00576`（理论 `0.00577`）；`base_64m`: `0.00500 / 0.00500`（理论 `0.00500`） | ✅ |
| **第 0 步全量 `val.bin` 校准** | `[9.30, 9.55]` | MPS 全量 `723,605` 目标实测 **`val_loss = 9.5077`**（理论 $\ln 12288 = 9.4164$） | ✅ |

### 2. 停靠点 2A：500 字中文一字不差背诵通关（[run_m4_memorize.py](../../scripts/run_m4_memorize.py)）

- 配置：`tiny_15m_classic`（`dropout=0.0`），内置 500 字符中文短文（M1 分词器编码为 **401 Token**，前 16 字 `'清晨我把一段中文交给语言模型时，'` = **12 Token**），Apple Silicon MPS（float32），`AdamW(lr=1e-3, wd=0.0, grad_clip=1.0)`。
- 结果：**仅 56 步 / 2.26 秒**，Loss 从 **`9.4728` → `0.00454`**（远低于 60 秒 / `0.01` 门槛）；闭卷贪婪续写（`temperature=0.0`，生成 389 Token 耗时 `4.43s`），**Token 准确率 `389/389 = 100%`**，**500 字符逐字 100% 完全一致**。

### 3. 停靠点 2B：`tiny_15m_classic` 1000 步真实语料擂台基线（[run_m4_baseline.py](../../scripts/run_m4_baseline.py)）

- 统一配方（M5 原样复用）：`batch_size=16, seq_len=256`（1000 步共 **4,096,000 Tokens**），`AdamW(lr=1e-3 → 1e-4 cosine, warmup=50, betas=(0.9, 0.95), wd=0.1 on ndim>=2, grad_clip=1.0)`，全量验证 `val.bin`（`723,605` 目标，`bytes_per_token = 3.2363`），总耗时 `360.9s`（~14.8k tok/s），全程零 Loss Spike，`grad_norm` 稳在 `0.62 ~ 0.79`。

| 步数 | `train_loss` | 全量 `val_loss` ↓ | 全量 `val_bpb` ↓ | 对比 |
| ---: | ---: | ---: | ---: | :--- |
| 0 | - | **9.5077** | **4.2384** | 初始随机盲猜基准 |
| 200 | 6.2060 | 6.2002 | 2.7639 | 200 步即大幅击穿 M2 裸骨架的 `3.0433` |
| 400 | 5.0819 | 5.9965 | 2.6732 | 稳定下降 |
| 600 | 5.2064 | 5.8539 | 2.6096 | 稳定下降 |
| 800 | 6.1087 | 5.7735 | 2.5737 | 稳定下降 |
| **1000** | **5.0053** | **5.7315** | **2.5550** | **M4 正式基线**（较 M2 暴降 `-1.0954` Loss / `-0.4883` BPB） |

- **续写进化观察（50 Token，`temperature=0.8, top_k=50`）**：
  - 中文技术前缀从 M2 的单字复读（`家家家...`）进化为围绕主题的中文短语与标点句读（`在设计，这些系统为结构。随着高、非化，通过实现数据的模型是需要将从多、信息性等，并将可用在信息，通过数据`）；
  - Python 代码前缀出现真实缩进结构与控制流关键字（`self.get_self.message.name, / if self. / try.self.`）；
  - 因仅训练了 410 万 Token（不到单轮 1/3）且开着经典 `dropout=0.1`，尚不足以写出通顺长文，但已为下一关 **M5 现代架构 9 项升级**立下干净清晰的擂台基线。

---

## 四、一键复现与检验

```bash
# 1. 运行全量回归单元测试（M0 ～ M4 共 256 项）
.venv/bin/pytest -v

# 2. 复现 500 字中文一字不差背诵通关（约 2～7 秒）
.venv/bin/python scripts/run_m4_memorize.py

# 3. 复现 tiny_15m_classic 1000 步真实语料擂台基线（自动同步 SwanLab 看板）
.venv/bin/python scripts/run_m4_baseline.py --swanlab
```
