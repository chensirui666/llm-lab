# `llm-lab` 项目路线图（3 大阶段 · M1 ～ M22）

- **架构三代演进**：
  - **经典起点（M4）**：GPT-2 风格经典 Transformer（Pre-LN + 绝对位置编码 + MHA + GELU）
  - **V1 / V2 主线（M5 ～ M15）**：**标准现代稠密架构**（对标 **Qwen3 / MiniMind-3 ~64M**，本地 Apple M5 写代码、跑单测与 15M 冒烟；Google Colab GPU 快速打通预训练、WSD、SFT、DPO、RL、OPD 全流程）
  - **V3 旗舰升级（M16 ～ M22）**：**2026 下一代前沿混合架构**（对标 **Qwen3.5 / Qwen4-35B-A3B & DeepSeek-V3+ & Kimi K2**，在 M5 基础上逐项叠加 MuonClip、Aux-Loss-Free MoE、3:1 混合+门控注意力、MTP 等升级；先用 **`0.34B-A64M`** 做严格同激活算力验证，再上 Colab H100 冲 **`0.9B-A0.18B` / `1.0B-A0.2B`** 实用级毕业模型，并可选在 M22 扩展视觉多模态 VLM）
- **参考策略（一主多辅）**：
  - **主蓝本**：`MiniMind-3`（纯原生 PyTorch 全流程透明骨架）
  - **专项辅线**：`Qwen3 / Qwen4`（现代架构稳定性 / 混合思考 / Gated Attention / 3:1 混合注意力 + 细粒度 MoE / GSPO）、`DeepSeek-V3+`（Aux-Loss-Free MoE / MTP / Engram）、`Kimi K2`（MuonClip + QK-Clip）、`SmolLM2/3 & MiniCPM5`（三段式数据课程 / WSD 退火 / SWA / 在线策略蒸馏 OPD）、`TinyBrain`（中文分档数据 / Muon 优化器 / 前沿架构）

---

## 大阶段一：从零跑通「现代稠密模型 V1」（M1 ～ M8）
> 目标：吃透现代 Transformer 架构的每一行代码，亲手从 0 训出一个**能聊天、有客观考场分数**的现代稠密基础版模型（64M）。

- [x] **M1：定规格、备数据、造字典（分词器）**
  - **怎么做**：确认 V1 规格（64M）→ 准备小规模中文预训练语料（参考 TinyBrain 分档思路）→ 对比 6400 / 8192 / 12288 / 16384 四档 BPE 词表的压缩率与参数占比，[定稿 12288](./M1-tokenizer/README.md) → 预处理为 `.bin` 二进制 Token 文件。
  - **验收**：中英代码无损编解码单测通过；生成可高速读取的训练/验证二进制文件。

- [x] **M2：搭最小骨架（字进 → 概率出）**
  - **怎么做**：手写统一 `ModelConfig`、Embedding、权重共享 LM Head（显式 $\mathcal{N}(0, 0.02^2)$ 初始化）与 fp32 交叉熵 Loss，接入 SwanLab 看板并在主力 `base_64m`（768 维，9.44M 参数）上跑通 500 步真实语料基线，见 [M2 学习笔记](./M2-minimal-lm/README.md)。
  - **验收**：初始全量 `val_loss = 9.4156`（理论 $\ln(12288)=9.4164$），单 batch 50 步 `9.4153 → 2.5440`，500 步全量 `val_loss = 6.8269` / `val_bpb = 3.0433`，147 项单测全绿。

- [x] **M3：攻克核心零件 —— 手写自注意力机制（Self-Attention）**
  - **怎么做**：纯 PyTorch 手写 `scaled_dot_product_attention_manual` 与经典多头因果自注意力 `CausalSelfAttention`（`q/k/v/o` 四层独立投影、显式拆头换轴、非持久化下三角掩码与 fp32 Softmax），见 [M3 学习笔记](./M3-attention/README.md)。
  - **验收**：前向因果误差 `0.0`、反向未来梯度 `0.0`、与官方 PyTorch SDPA 最大误差 `7.45e-8`（`tiny_15m`）/ `3.58e-7`（`base_64m`）、微型 50 步梯度学习 Loss 降幅 `98.3%`，170 项单测全绿。

- [x] **M4：拼出第一版经典 Transformer（GPT-2 风格）**
  - **怎么做**：补齐可学习绝对位置编码、4D GELU 前馈网络、双残差连接（含 $1/\sqrt{2L}$ 残差缩放初始化）与 Pre-LayerNorm + `ln_f`，堆叠多层拼出 `gpt_classic.py` 与 `tiny_15m_classic.yaml`（15.56M），并跑通 500 字背诵与 1000 步真实语料擂台基线，见 [M4 学习笔记](./M4-gpt-classic/README.md)。
  - **验收**：500 字中文（401 Token）**56 步 / 2.26 秒** Loss `9.4728 → 0.00454`，前 16 字闭卷贪婪续写 **100% 一字不差还原**；1000 步全量 `val_loss = 5.7315` / `val_bpb = 2.5550`（击穿 M2 的 `3.0433`）；256 项单测全绿。

- [x] **M5：逐件升级为「2026 现代稠密架构」（对齐 MiniMind-3 / Qwen3，全部 9 处改动）**
  - **怎么做**：纯 PyTorch 定型主力现代骨架 [llm_modern.py](../src/llm_lab/model/llm_modern.py)（Pre-RMSNorm、RoPE `rotate_half` + `rope_theta=1e6` + YaRN 预留钩子、SwiGLU、GQA、逐头 QK-Norm、全线性层去 bias、预训练 `dropout=0`、词表权重共享与融合 SDPA / 手写双路径）+ [hf_export.py](../src/llm_lab/model/hf_export.py) 对接 HF `Qwen3ForCausalLM` + 本地 1000 步主擂台、4 项满配单变量消融与 200 步 QK-Norm 高学习率压测（[run_m5_arena.py](../scripts/run_m5_arena.py)），见 [M5 学习笔记](./M5-modern-llm/README.md)。
  - **验收**：① `tiny_15m`（`tie=True/False`）与 `base_64m` 导出为官方 HF `Qwen3ForCausalLM` 全量 logits 与 Loss 误差均为 **`0.00e+00`**，融合 SDPA vs 手写误差 `1.91e-6` / `4.17e-6`，因果误差 `0.0`，346 项单测全绿；② 本地 1000 步同配方擂台 `M5-modern`（14.16M，少 9% 参数）`Val Loss = 5.3834` / **`Val BPB = 2.3998`**，全面击穿 `M4-classic` 的 `2.5550`（`-0.1552 BPB`）；消融证实 RoPE 独占 79% 收益、SwiGLU 同参稳赢、GQA 省 3 倍 KV 几乎不掉分、QK-Norm 将高学习率注意力打分峰值压低 100 倍（`940.12 → 9.36`）。

- [x] **M6：基础预训练（产出 V1 底座模型）**
  - **怎么做**：沉淀可复用单卡预训练引擎（`src/llm_lab/train/` + `scripts/run_pretrain.py`，含梯度累积、BF16/FP16+GradScaler、Warmup+Cosine、按 `step` O(1) 确定性续训、Loss Spike 守护与 HF 自动导出）→ Colab CPU 拉取清洗并防泄露打包 1.223B Token V1 语料 → Colab L4 跑完 `base_64m`（61.36M）1 Epoch（9,330 步），配套本地流式试玩脚本 `scripts/play_base.py`，见 [M6 学习笔记](./M6-pretrain/README.md)。
  - **验收**：全程 `NaN=0`、`spike_count=0`；冻结 `val.bin`（723,605 目标）同窗 `seq_len=256` 全量 `Val BPB = 1.2386`（`seq_len=1024` 为 `1.1537`）；HF `Qwen3ForCausalLM` 导出误差 `0.000e+00`；本地 Apple M5 可 22～34 tok/s 流式续写通顺中文段落。

- [x] **M7：SFT 对话微调（产出 V1 对话模型）**
  - **怎么做**：实现标准 ChatML 逐段编解码与 1-Token 错位 **Assistant Loss Masking**（`src/llm_lab/chat/` + 流式 UTF-8 生成 + HF `chat_template` 导出）→ 构建 90K 中文优先 V1 SFT 数据集（10 条硬清洗规则 + 内嵌 M8 冻结考卷 13-gram 强拦截 + 250 条 `llm-lab assistant` 自我认知）→ Colab L4 上基于 `V1-M6-base` 跑完 2 Epoch（2,756 步，步内有效助手 Token 精确归一化 + Dynamic Padding）→ 配套本地多轮聊天脚本 `scripts/chat.py`，见 [M7 学习笔记](./M7-sft/README.md)。
  - **验收**：M8 考卷 13-gram 二次复检 `0/90,000`；`sft_val_loss` 从 `2.7380 → 2.0274` 单调收敛；冻结 `val.bin` 防遗忘 `ΔBPB = +0.0431`（`1.1968` @1024 / `1.2891` @256）；20 题多轮实测自然停止率 `90%@512`（0 例自顾自扮演 `user` 续写）；HF `Qwen3ForCausalLM` 导出误差 `0.000e+00`，本地 Apple M5 可 `~69 tok/s` 离线流畅多轮聊天。

- [x] **M8：搭建基础考场（产出 V1 成绩单）**
  - **怎么做**：构建并冻结 1,160 题中文优先基础考卷（`data/eval/`，含 1,000 道权威公开四选一 `C-Eval/CMMLU/C3/ARC-Easy/HellaSwag` + 80 道原创中文 IFEval-Lite 格式题 + 80 道原创四则/CMATH 小学数学题，`manifest.json` 锁 SHA-256）+ 轻量 **13-gram 污染审计器**（`scripts/check_eval_contamination.py`，已联动 M7 拦截 55 条污染样本）+ 纯 PyTorch 自研考场引擎与一键 CLI（`src/llm_lab/eval/` + `scripts/run_eval.py`，原生 `.pt` 与 HF 目录通吃、Cloze UTF-8 字节归一化似然与严格防放水批卷），见 [M8 学习笔记](./M8-eval/README.md)。
  - **验收**：原生 `.pt` vs HF 导出同考误差 `0.00e+00`、792 项全量回归通过；完成 `V1-M6-base`（BPB `1.1537` / 选择 `33.0%` / 格式 `15.0%` / 算术 `0.0%`）与 `V1-M7-sft`（BPB `1.1968` / 选择 `33.2%` Chat · `34.7%` 纯文本 · C3 `49.5%` / 格式 `16.2%` · 停止率 `75.0%` / 算术 `1.2%` · 停止率 `85.0%`）全量建榜并写入 [docs/benchmarks.md](./benchmarks.md)。

---

## 大阶段二：把模型练强成「高性能现代模型 V2」并落地可用（M9 ～ M15）
> 目标：**不改 M5 骨架**，叠加现代数据配方、后训练全套（含 Agent RL 与蒸馏）和推理工程化，把 64M 模型真正训聪明并能流畅使用。

- [x] **M9：升级预训练配方 —— 高质量配比 + WSD 分阶段退火（参考 SmolLM2/3 / OLMo 2 / MiniCPM5 / TinyBrain）**
  - **怎么做**：零改动 M5 骨架，落地流式 Document Masking（FlexAttention / 4D SDPA 双后端 + 篇内 RoPE 重置 + 跨篇目标屏蔽 + 步内有效目标归一化）、输出端 Z-Loss（`1e-4`）、动态 Batch Size 预热、WSD（`1 - sqrt(p)`）及 13 项跨阶段状态继承、离线 5 点 FP32→FP64 SWA，以及三段式 `2.637B` 净 Token 课程与 M8 13-gram 双重防污染管线，在 Colab L4 完成三阶段实训（`21,116` 步）并产出官方 V2 父基座 `V2-M9-anneal`，见 [M9 学习笔记](./M9-pretrain-v2/README.md)。
  - **验收**：① 本地 15M 同预算消融击穿 M6 Cosine `-0.0539 BPB`（`2.7886 → 2.7348`），L4 FlexAttention 较 4D SDPA 提速 `+15.6%`（`64.2K tok/s`）；② 三阶段 `2.637B` 数据全量二次防污染 `0` 命中、64 篇无损回读全通过；③ Stage 2/3 全程 `0` Spike，退火双尺骤降（M1 `1.2471 → 1.1882` / Stage 3 副尺 `1.0252 → 0.8959`），按 M1 主尺锁定 `RAW` 为官方基座（`1.1882` 优于 5 点 SWA `1.1891`）；④ 零 M8 污染下 M8 三项下游全面超越 `V1-M6-base`（常识 `33.5%` vs `33.0%`、格式 `17.5%` vs `15.0%` 且纯 Base 主动停止率从 `0.0%` 跃升至 `36.25%`、数学 `1.25%` vs `0.0%`），HF `Qwen3ForCausalLM` 导出误差 `0.000e+00`。

- [ ] **M10：进阶 SFT + 思考模式 + 离线蒸馏冷启动（参考 Qwen3 / MiniMind-3）**
  - **怎么做**：在对话模板加入 `<think>...</think>` 双模式（`/think` & `/no_think`）与工具调用基础格式，并用强教师模型生成的优质数据做冷启动微调。
  - **验收**：能稳定切换直接答 / 先想再答，并能按规定 JSON/标签格式输出工具调用。

- [ ] **M11：偏好对齐 DPO（参考 MiniMind-3 / SmolLM2）**
  - **怎么做**：准备成对偏好数据（chosen vs rejected），纯 PyTorch 手写 DPO 损失函数并监控 KL 散度与奖励差值。
  - **验收**：废话与复读减少，对话盲测胜率和格式遵循率高于 M10。

- [ ] **M12：单轮推理强化学习 GRPO（参考 MiniMind-3 / Qwen3 / DAPO / Dr. GRPO）**
  - **怎么做**：准备程序可自动判对错的题库（算术、简单逻辑、严格格式），纯手写 GRPO 在线组采样、组内相对优势计算与策略更新。
  - **升级**：叠加 **DAPO**（动态采样过滤零方差废题 + Clip-Higher）与 **Dr. GRPO**（消除长度与标准差偏置），并预留 **GSPO**（序列级重要性采样裁剪）开关供 M20 MoE 旗舰无缝复用。
  - **验收**：训练曲线上做题正确率稳步上升、废话膨胀受控，对应考场题型提分明显。

- [ ] **M13：多轮 Agent RL（参考 MiniMind-3 `train_agent.py`）**
  - **怎么做**：在 M12 上扩展多轮工具交互循环（配本地精确计算器、微型查表工具与模拟报错），实现 **Observation Masking**（遮罩外部工具返回不参与梯度计算）与端到端轨迹奖励。
  - **验收**：亲眼观察到模型从“心算答错”进化为“主动调用工具、读懂结果/报错并给出正确答案”。

- [ ] **M14：在线策略蒸馏 OPD（参考 Qwen3 / MiniCPM5）**
  - **怎么做**：学生模型在线生成轨迹，由强教师模型提供逐 Token 分布纠偏（KL 蒸馏），进一步拔高小模型能力密度。
  - **验收**：V2 最终考场成绩单显著超越未蒸馏版本。

- [ ] **M15：推理加速与本地打包上岗（参考 MiniMind-3 / MiniCPM5）**
  - **怎么做**：纯手写 **KV Cache**、Prefill/Decode 分离与采样控制（Temperature / Top-p）；导出标准 Hugging Face / GGUF 格式，在本地丝滑运行。
  - **验收**：开/关 KV Cache 逐 Token 数值等价单测通过且生成速度大幅提升；本地流畅聊天与调工具。

---

## 大阶段三：升级至「2026 下一代前沿混合架构 V3」、深度推理与多模态扩展（M16 ～ M22）
> 目标：在 M5「标准现代稠密架构」之上，每次锁定单个变量，逐项落地 2026 前沿优化器、超稀疏 MoE、门控混合注意力与多 Token 预测，验透收益后合体上 H100 冲出实用级 V3 旗舰模型，最终以系统级推理引擎优化收官。

- [ ] **M16：长上下文扩展（YaRN，参考 MiniMind-3 / Qwen3）** —— 频率缩放 + 长文档续训 + 大海捞针测试。
- [ ] **M17：新一代优化器实验（Muon + AdamW，参考 TinyBrain / Kimi K2 / Qwen3.5）**
  - **怎么做**：手写 Newton-Schulz 正交化动量 **Muon**（矩阵参数用 Muon、Embedding/Norm 用 AdamW），在同语料下正面对比纯 AdamW 的收敛速度。
  - **升级**：叠加 Kimi K2 的 **MuonClip（QK-Clip）**（防长程 Attention Logit 爆炸）与 Qwen3.5 的 **Zero-Centered RMSNorm**（配合 Weight Decay 防归一化权重漂移）。
  - **验收**：相比 AdamW 收敛步数显著减少，长程高学习率训练全程零 Loss Spike。
- [ ] **M18：稀疏混合专家 MoE（`0.34B-A64M` 同算力擂台，参考 DeepSeek-V3 / Qwen4 / MiniMind-3-MoE）**
  - **怎么做**：保持 M5 纯 GQA 注意力不变（锁定单变量），基于 `base_64m` 骨架（8 层 / `d=768`）将 SwiGLU 升级为细粒度 MoE（32 路由选 3 + 1 共享专家，单专家 `d_ff=512`，激活参数精确对齐 `61.4M`），在同语料、同激活算力下正面打擂台。
  - **升级**：负载均衡由传统 aux-loss 升级为 DeepSeek **Aux-Loss-Free 动态偏置**（不伤主 Loss），并用 **Grouped GEMM** 替换循环路由以吃满显卡算力。
  - **验收**：① Grouped GEMM 与朴素版数值等价且吞吐大幅提速；② 路由负载健康无坍塌；③ 同激活算力与同语料下考场分数显著超越 V1/V2 64M Dense。
- [ ] **M19：3:1 混合注意力架构（Gated DeltaNet + GQA，参考 Qwen3.5 / Qwen4）**
  - **怎么做**：锁定 FFN 不变（单变量隔离），纯手写线性注意力 **Gated DeltaNet** 层（同时实现训练期 Chunk-wise 并行算法与推理期 $O(1)$ 状态递推缓存），按 3:1 比例拼入 8 层骨架（6 层 Gated DeltaNet + 2 层 GQA 全注意力），与纯 GQA 基线做长短上下文对比消融。
  - **升级**：为剩余 25% 的全注意力 GQA 层叠加 Qwen3.5/4 的 **Gated Attention 输出门控**（消灭 Attention Sink、进一步稳住长程检索与训练动态）。
  - **验收**：① Chunk 训练态与单步递推推理态数值等价单测通过；② 相比纯 GQA，长序列推理 KV/State 显存下降约 75%，Attention Sink 显著减弱，短/长文本 BPB 与大海捞针表现不掉队。
- [ ] **M20：V3 旗舰模型合体与 H100 全流程冲分（`0.9B-A0.18B` ～ `1.0B-A0.2B`，H100 实战）**
  - **怎么做**：将已验证的核心模块合体——32K 新词表 + M16 YaRN + M17 Muon + M18 细粒度 MoE + M19 3:1 混合注意力，放大至 16～20 层 / `d=1024`；搭建 30B～50B 高质量分片异步预取管线（避免 Drive I/O 卡死），在 Colab H100 上完成预训练 + WSD 退火 + 后训练（SFT / RL / OPD）。
  - **升级**：引入 **MTP（Multi-Token Prediction，1～2 步预测头）**（提升训练密度并兼做 M21 原生自投机解码）、退火期叠加轻量蒸馏与 SWA、MoE 后训练 RL 切换 **GSPO**；可选做 **Engram（N-gram 条件记忆表）** 与 **Value Residual** 轻量消融。
  - **验收**：全程训练稳定无 Spike，产出的 V3 旗舰模型在 `docs/benchmarks.md` 创下全项目最高综合成绩单，中文对话、代码与工具调用达到日常可用水平。
- [ ] **M21：深度推理优化与引擎吞吐压测（收官专题）**
  - **怎么做**：在 M15（手写 KV Cache + Prefill/Decode + GGUF 基础闭环）之上，围绕 M20 旗舰模型与 64M 基线推进四层推理优化：① 手写权重量化（INT8 / INT4）并对比考场掉点；② 投机解码（用 64M/15M 小模型给 V3 旗舰模型打草稿）；③ 手写教学版 Continuous Batching 与 Paged KV Cache；④ 同权重横向压测裸 PyTorch、`torch.compile`、`llama.cpp / Ollama` 与 `vLLM / SGLang` 的延迟（TTFT / TPOT）与并发吞吐（tokens/s）。
  - **升级**：优先验证并对照 M20 原生 **MTP 自投机解码**（无需外部草稿模型），并实测 3:1 混合注意力 State Cache 在长上下文下的显存与吞吐红利。
  - **验收**：产出同模型、同硬件下的完整阶梯加速对比表与量化精度损失报告，彻底打通“架构 → 算法 → 调度引擎 → 底层算子”推理优化全链路。
- [ ] **M22：视觉多模态扩展 VLM（独立选修，参考 MiniMind-V / Qwen-VL / LLaVA）**
  - **怎么做**：复用 M20 训好的 V3 旗舰语言底座（亦可用 V2 64M 冒烟），挂载冻结的轻量开源视觉编码器（如 **SigLIP-2**），纯手写视觉投影器（2 层 MLP Projector）与图文占位符混排（`<|vision_start|><|image_pad|><|vision_end|>` + Assistant Loss Masking）；分两阶段在单卡 GPU 上完成 **Stage 1 图文特征对齐**（仅训 Projector）与 **Stage 2 视觉指令微调（VLM-SFT）**。
  - **升级**：引入 **Patch Merger / Pixel Shuffle（4× 视觉 Token 压缩）** 与 Qwen-VL 路线的 **动态分辨率 + M-RoPE（多维旋转位置编码）**，并打通“看截图/图表 → 调用本地工具”的多模态 Agent 闭环。
  - **验收**：图文对齐与指令微调稳定收敛；在 **MMBench、TextVQA / OCRBench、ChartQA** 产出客观分数记入 `docs/benchmarks.md`；本地可交互传图问答、读表与看图调工具。
