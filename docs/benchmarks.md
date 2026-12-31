# `llm-lab` 跨版本考场总榜单

每次完成一个训练里程碑，使用同一套评测脚本跑完考卷并在此追加一行记录，确保每一次迭代都有客观量化依据。

| 版本 / 里程碑 | 模型规格 | 关键改动 | Train Loss (↓) | Val Loss (↓) | Val BPB (↓) | 常识/知识均分 (↑) | 格式遵循 (↑) | 算术/工具正确率 (↑) | 备注 / Run 目录 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `M2-minimal` | 9.44M (768 维裸骨架) | 无注意力/FFN 权重共享最小基线（500 步 / 2.05M tok） | 6.5296 | 6.8269 | **3.0433** | - | - | - | [SwanLab](https://swanlab.cn/@sirui_chen/llm-lab/runs/40rqgkyf) |
| `M4-classic` | 15.56M (本地) | 经典 GPT-2（Pre-LN + 绝对位置 + MHA + 4D GELU，1000 步 / 4.10M tok） | 5.0053 | 5.7315 | **2.5550** | - | - | - | [SwanLab](https://swanlab.cn/@sirui_chen/llm-lab/runs/ipqsuh7q) |
| `M5-modern` | 14.16M (本地) | 现代 9 项稠密架构（Pre-RMSNorm + RoPE + SwiGLU + GQA 6:2 + QK-Norm + SDPA，同配方 1000 步 / 4.10M tok） | 4.5660 | 5.3834 | **2.3998** | - | - | - | 击穿 M4 `-0.1552 BPB` · [M5 复盘](./M5-modern-llm/README.md) · [SwanLab](https://swanlab.cn/@sirui_chen/llm-lab/runs/qbu9m4q2) |
| `V1-M6-base` | 61.36M | 首轮基础预训练底座（L4 BF16 · 1.223B tok / 9,330 步 · 0 Spike） | 2.3483 | 2.7785 (256) / 2.5880 (1024) | **1.2386** (256) / **1.1537** (1024) | **33.0%** (`margin -0.1737`) | 15.0% (`stop 0.0%`) | 0.0% (算术) | [M8 复盘](./M8-eval/README.md) · [SwanLab](https://swanlab.cn/@sirui_chen/llm-lab/runs/c9u7uaps) |
| `V1-M7-sft` | 61.36M | 首轮中文 ChatML SFT（90K 干净对话 / M8 13-gram 0 泄露 · L4 BF16 2 Epoch / 2,756 步） | 2.1357 | 2.0274 (sft) | **1.2891** (256) / **1.1968** (1024) | **33.2%** (Chat) / **34.7%** (纯文本) | **16.2%** (`stop 75.0%`) | **1.2%** (算术 · `stop 85.0%`) | 停止率 90%@512 · [M8 复盘](./M8-eval/README.md) · [SwanLab](https://swanlab.cn/@sirui_chen/llm-lab/runs/dwv1i7v4) |
| `V2-M9-anneal` | 61.36M | 现代预训练五件套 + 三段式 2.64B 净语料 + WSD `1-sqrt` 退火（L4 BF16 · FlexAttention · 0 M8 污染 · RAW 主尺锁定） | 1.6153 | 2.8697 (256) / 2.6655 (1024) | **1.2793** (256) / **1.1882** (1024) *(Stage3 副尺 `0.8959`)* | **33.5%** (`margin -0.2092` · C3 `45.0%` / ARC `36.0%`) | **17.5%** (`stop 36.3%`) | **1.2%** (算术 · CMATH `2.5%` / 四则 `0.0%` · `stop 25.0%`) | [M9 复盘](./M9-pretrain-v2/README.md) · [Stage1](https://swanlab.cn/@sirui_chen/llm-lab/runs/il0qoeqe) / [Stage2](https://swanlab.cn/@sirui_chen/llm-lab/runs/glha3rax) / [Stage3](https://swanlab.cn/@sirui_chen/llm-lab/runs/l1l9dp9x) *(5点SWA BPB `1.1891` / 选 `33.4%` / 格 `15.0%`)* |
| `V2-M10-think` | 61.36M | 混合思考 + 工具格式冷启动 SFT | - | - | - | - | - | - | 待运行 |
| `V2-M11-dpo` | 61.36M | 手写 DPO 偏好对齐 | - | - | - | - | - | - | 待运行 |
| `V2-M12-grpo` | 61.36M | 单轮可验证强化学习 GRPO | - | - | - | - | - | - | 待运行 |
| `V2-M13-agent` | 61.36M | 多轮工具 Agent RL | - | - | - | - | - | - | 待运行 |
| `V2-M14-opd` | 61.36M | 在线策略蒸馏 OPD | - | - | - | - | - | - | 待运行 |
| `V3-M16-yarn` | 61.36M | YaRN 长上下文扩展（4K～32K） | - | - | - | - | - | - | 待运行 |
| `V3-M17-muonclip` | 61.36M | MuonClip（QK-Clip）+ Zero-Centered RMSNorm | - | - | - | - | - | - | 待运行 |
| `V3-M18-moe` | 0.34B-A64M | 细粒度 MoE（32 选 3 + 1 共享，Aux-Loss-Free + Grouped GEMM） | - | - | - | - | - | - | 待运行 |
| `V3-M19-hybrid` | ~61M | 3:1 混合注意力（Gated DeltaNet + Gated GQA） | - | - | - | - | - | - | 待运行 |
| `V3-M20-flagship-base` | 0.9B-A0.18B | V3 旗舰合体底座（32K 词表 + MTP + H100 30B～50B tok + WSD/SWA） | - | - | - | - | - | - | 待运行 |
| `V3-M20-flagship-final` | 0.9B-A0.18B | V3 旗舰完整后训练（SFT + GSPO RL + Agent + OPD） | - | - | - | - | - | - | 待运行 |

---

## 外部开源模型横向验收总榜（标准公开考卷）

> 统一使用 `lm-evaluation-harness` / `EvalScope` 在相同 Prompt 模板与评测口径下运行；Base 阶段选择题采用标准对数似然（Log-likelihood）打分，Instruct 阶段采用生成式解析。

| 对照分组 | 模型名称 | 规格（总参 / 激活） | 训练量 | C-Eval (↑) | CMMLU (↑) | 英文常识均分\* (↑) | GSM8K / MGSM (↑) | IFEval (↑) | BFCL-AST (↑) | NIAH 16K (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **自研纵线** | `llm-lab V2-M14` | 61.4M / 61.4M | ~几 B | - | - | - | - | - | - | - |
| **自研纵线** | `llm-lab V3-M18` | 0.34B / 61.4M | 同 M9/M18 | - | - | - | - | - | - | - |
| **自研旗舰** | `llm-lab V3-M20` | 0.9B / 0.18B | 30B～50B | - | - | - | - | - | - | - |
| **同量级透明标杆** | `MiniMind-3` | ~64M～104M | 公开配方 | - | - | - | - | - | - | - |
| **同 Token 公平对照** | `OLMo / Pythia (30B~50B ckpt)` | ~0.4B～1B | 30B～50B | - | - | - | - | - | - | - |
| **大厂同激活坐标** | `SmolLM2-360M` | 0.36B / 0.36B | 4T | - | - | - | - | - | - | - |
| **大厂同激活坐标** | `Qwen3-0.6B` | 0.6B / 0.6B | 36T | - | - | - | - | - | - | - |
| **大厂同总参坐标** | `Gemma-3-1B` / `Llama-3.2-1B` | ~1B / ~1B | 2T～9T | - | - | - | - | - | - | - |

*\*英文常识均分：HellaSwag / PIQA / ARC-Easy / WinoGrande 四项平均。*

---

## 推理性能与系统吞吐压测总榜（M15 / M21）

> 同一硬件（本地 Apple M5 与 Colab GPU 分别记录）与相同输入/输出长度下，实测“架构 → 算法 → 调度引擎 → 底层算子”四层加速阶梯，并与同总参 1B 稠密开源模型横向对比。

| 模型 | 推理引擎与优化层 | 硬件 | 精度 | TTFT (ms ↓) | 单路 TPOT (tok/s ↑) | 并发吞吐 B=16/32 (tok/s ↑) | 16K KV/State 显存 (MB ↓) | 考场掉点 (Δ) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2-64M` | 裸 PyTorch（无 KV Cache） | M5 / GPU | BF16 | - | - | - | - | 基准 |
| `V2-64M` | 手写 KV Cache + Prefill/Decode | M5 / GPU | BF16 | - | - | - | - | 0.0 |
| `V3-0.9B-A0.18B` | 裸 PyTorch + KV/State Cache | M5 / GPU | BF16 | - | - | - | - | 基准 |
| `V3-0.9B-A0.18B` | + `torch.compile` | GPU | BF16 | - | - | - | - | 0.0 |
| `V3-0.9B-A0.18B` | + 手写 INT8 / INT4 权重量化 | M5 / GPU | W4/W8 | - | - | - | - | - |
| `V3-0.9B-A0.18B` | + 原生 MTP 自投机解码（对比外部草稿） | M5 / GPU | BF16 | - | - | - | - | 0.0 |
| `V3-0.9B-A0.18B` | + 手写微型 Continuous Batching & Paged KV | GPU | BF16 | - | - | - | - | 0.0 |
| `V3-0.9B-A0.18B` | 导出 GGUF → `llama.cpp / Ollama` | M5 | Q4_K_M | - | - | - | - | - |
| `V3-0.9B-A0.18B` | 导出 HF → `vLLM / SGLang` | GPU | BF16/FP8 | - | - | - | - | - |
| `Llama-3.2-1B` / `Gemma-3-1B` | 同引擎对照（`llama.cpp` / `vLLM`） | M5 / GPU | 同上 | - | - | - | - | 对照基线 |

---

## 视觉多模态验收总榜（M22 VLM 选修）

> 统一使用 `VLMEvalKit` / `lmms-eval` 在相同 Prompt 下评测视觉理解、OCR 与图表解析能力。

| 对照分组 | 模型名称 | 视觉编码器 + 语言底座 | MMBench (↑) | OCRBench / TextVQA (↑) | ChartQA (↑) | 看图调工具成功率 (↑) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **自研冒烟** | `llm-lab V2-64M-VLM` | SigLIP-2 + 64M Dense | - | - | - | - |
| **自研旗舰** | `llm-lab V3-M22-VLM` | SigLIP-2 + 0.9B-A0.18B (M20) | - | - | - | - |
| **同量级透明标杆** | `MiniMind-V` | CLIP + MiniMind | - | - | - | - |
| **开源小 VLM 坐标** | `SmolVLM-256M / 500M` | SigLIP + SmolLM2 | - | - | - | - |

---

## 核心指标算法与统计口径说明

### 1. `Train Loss` 与 `Val Loss`（逐 Token 平均交叉熵，单位：nat）

模型在每个位置 $i$ 输出词表维度 $V$ 的未归一化分数（logits），经 Softmax 得到预测概率分布 $p_i$，取出真实下一个 Token $y_i$ 对应的概率 $p_i(y_i)$，计算负自然对数的平均值：

$$\text{Loss} = -\frac{1}{N} \sum_{i=1}^{N} \ln p_i(y_i)$$

- **直觉含义**：
  - $e^{\text{Loss}}$ 即困惑度（Perplexity），表示模型在每个位置平均相当于在多少个等概率候选词里做选择；
  - 刚初始化随机盲猜 `12,288` 词表时，理论基线为 $\ln(12288) \approx \mathbf{9.4164}$；完全背熟时 $p_i(y_i) \to 1$，$\text{Loss} \to 0$。
- **统计口径**：
  - **`Train Loss`**：训练最后一步当前 batch 的平均交叉熵（单 batch 存在采样抖动，主要用于对照 `Val Loss` 判断欠拟合或过拟合）；
  - **`Val Loss`**：评测模式下遍历全量 `data/tokens/val.bin`（含尾部不足一个窗口的残余切片，严格覆盖全部 `723,605` 个有效预测目标）按有效目标数精确加权平均，零抽样偏差；
  - **实现约定**：计算 `F.cross_entropy` 前将 `logits` 显式转为 `float32` 防混合精度溢出；数据加载器已提前将 `(x, y)` 错开 1 格，模型内不做二次切片；屏蔽位置使用 `ignore_index=-100` 排除在分母 $N$ 之外。

### 2. `Val BPB`（Bits Per Byte，每字节比特数，跨词表公平标尺）

- **为什么不能只看 `Val Loss`？**
  `Val Loss` 是按“每 Token”平均的。若换用不同大小的分词器，同一篇文本切出的 Token 总数不同，单 Token Loss 会随词表粒度漂移，无法跨词表直接比较。将 Loss 折算回**原始 UTF-8 文本每 1 个字节所需的平均编码比特数（BPB）**后，任何词表和架构都能在同一把尺子上公平对比。
- **精确换算公式**（对应 `compute_bpb`）：

$$\text{Val BPB} = \frac{\text{Val Loss}}{\ln 2 \times \text{bytes\_per\_token}} = \frac{\text{Val Loss}}{\ln 2} \times \frac{N_{\text{tokens}}}{N_{\text{bytes}}}$$

  1. **除以 $\ln 2 \approx 0.693147$**：把自然对数单位 `nat` 换算为二进制信息量单位 `bit`（$1\text{ nat} = 1/\ln 2 \approx 1.4427\text{ bit}$），得到“每 Token 需要多少 bit”；
  2. **除以 `bytes_per_token`**（即 $N_{\text{bytes}} / N_{\text{tokens}}$，取自冻结验证集元数据 `data/tokens/val.meta.json`，当前 M1 词表下为 `2,341,817 / 723,606 = 3.2363` 字节/Token）：把“每 Token 比特数”平摊为“每 UTF-8 字节比特数”。

- **实测验算示例（`M4-classic`）**：
  $$\text{Val BPB} = \frac{5.7315}{0.693147 \times 3.236315} \approx \mathbf{2.5550}$$
  原始 UTF-8 文本每字节占 `8 bit`，`2.5550 BPB` 意味着模型已经能把未见过的验证集文本无损压缩到平均每字节约 `2.56 bit`（越低说明预测越准）。

### 3. `常识/知识均分`（M8 冻结 1,000 题 Cloze 字节归一化似然打分）

- **冻结考卷构成（`data/eval/choices_v1.jsonl`，随机盲猜基线 `25.0%`）**：
  - 中文 800 题（80%）：`C-Eval`（`val` 300 题 / 52 科）+ `CMMLU`（`test` 300 题 / 67 科）+ `C3`（`validation` 200 题，对话 100 + 短文 100）；
  - 英文 200 题（20%）：`ARC-Easy`（`test` 100 题）+ `HellaSwag`（`validation` 100 题）；
  - 全卷通过 `data/eval/manifest.json` 锁定 SHA-256，并在 M7 起配合 **13-gram 污染审计器**保证训练语料零泄露。
- **为什么用「完整候选答案条件似然 ÷ UTF-8 字节数」而非 `A/B/C/D` 单字母？**
  百 M 级以下小模型难以涌现“知识 → 字母选项映射”，直接测 `P("A")..P("D")` 往往退化成 ~25% 噪声。M8 对每个候选完整文本计算 FP32 `log_softmax` + FP64 累加的条件对数似然 $\text{raw\_ll}_k$，再除以候选原文 UTF-8 字节数 $B_k$：
  $$\text{norm\_score}_k = \frac{\text{raw\_ll}_k}{B_k} \quad (\text{nat / UTF-8 byte})$$
  取最大者作为预测（主指标 **`acc_norm`**，1,000 题总分标准误约 `±1.5%`），同时报告对小模型极度灵敏的连续指标 **`mean_margin`**（正确选项每字节得分减去最强错误干扰项得分）。对 SFT/Chat 模型同时报告 ChatML 主口径与纯文本对照口径。

### 4. `格式遵循`（M8 原创中文 IFEval-Lite 80 题）

- **考卷与考法（`data/eval/format_v1.jsonl`）**：原创 80 题（天然 0 外部语料污染），覆盖结构化 JSON/KV、列表与段句数、字数区间、首尾锚点、必含/禁用词与组合约束 6 大类共 17 种纯 Python 确定性规则；统一 **`temperature=0.0` 贪婪解码**（`max_new_tokens=160`）。
- **判分口径**：单题所有子约束 **100% 全部通过**才记分（`prompt_strict_acc`），同步报告子规则通过率 `inst_strict_acc` 与主动停止率 `natural_stop_rate`（避免 Base 模型靠“未含禁用词”等负向规则偶中造成的误读）。

### 5. `算术/工具正确率`（M8 80 题严格最终数值判分，预留 M10/M13 工具槽位）

- **考卷与考法（`data/eval/math_v1.jsonl`）**：原创确定性四则算式 40 题（加减/乘除/两步混合）+ 公开中文小学应用题 `weitianwen/cmath` `validation` 40 题（1～3 年级 24 题 + 4～6 年级 16 题）；统一 **`temperature=0.0` 贪婪解码**（`max_new_tokens=128`）。
- **防放水判分**：按 4 级优先级（`\boxed{...}` → 显式 `答案：` 标记 → 末等号 `=` 右值 → 末行/全文末数字）只抽取**唯一最终数值**；显式拒绝复读除法算式（如 `132 / 6 = ?`）、未化简整除假分数与行首列表序号（如 `14. ...`），校验百分号单位一致且绝对误差 `<= 1e-6` 才判对。V1 阶段仅测纯心算（标注 `算术`），M10/M13 接入计算器与多轮工具调用后同表扩展。详情见 [M8 学习与复盘笔记](./M8-eval/README.md)。
