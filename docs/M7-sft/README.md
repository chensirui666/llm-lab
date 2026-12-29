# M7 学习笔记：SFT 对话微调（产出 V1 对话模型 `V1-M7-sft`）

> 📈 **SwanLab 完整训练看板**：[v1_m7_sft](https://swanlab.cn/@sirui_chen/llm-lab/runs/dwv1i7v4)（基于 `V1-M6-base` 61.36M 底座 · 2,756 步 / 2 Epoch · 53.90M 有效助手 Token 全量验证曲线）
>
> 📋 **M7 实施方案与验收标尺**：见 [M7-plan.md](./M7-plan.md) · **跨版本考场总表**：见 [../benchmarks.md](../benchmarks.md)

---

## 一、M7 造出了什么

M6 训出的 `V1-M6-base` 是一台纯文本续写机——你问它「你叫什么名字？」，它会顺手续写 `1、你的名字是谁？2、你的名字是谁？……`，不知道何时该停止。**M7 在不改 M5 架构的前提下，把它微调成了项目第一代能多轮对话、答完主动闭嘴的 64M 对话模型 `V1-M7-sft`**，落地了 4 项实体资产：

1. **ChatML 协议与流式生成模块**（`src/llm_lab/chat/`）：严格复用 M1 冻结控制符（`<|endoftext|>=0`、`<|im_start|>=1`、`<|im_end|>=2`），采用逐段编码 + 1-Token 错位精确监督（杜绝字符串子串反搜与边界偏移），支持字面控制符拦截、多 stop token 流式生成（带 UTF-8 多字节拆字缓冲防乱码）、以及带 Jinja2 `chat_template` / `generation_config.json` / Model Card 的标准 HF 导出；
2. **90,000 条干净中文优先 V1 SFT 数据集**（`configs/data/sft_v1_mix.yaml` + `src/llm_lab/data/sft.py` + `scripts/prepare_sft_data.py`）：从 4 桶公开开源源 + 250 条内置 **`llm-lab assistant`** 自我认知样本清洗而成，内嵌 **10 条硬清洗规则（含 M8 冻结考卷 13-gram 强拦截）**，经双重复检对全部 8 个 M8 考卷子卷命中 **`0 / 90,000（0.00%）`**，持久化于 Google Drive `llm-lab/data/sft_v1/`；
3. **从 `V1-M6-base` 训完的 `V1-M7-sft` 对话模型（61,356,288 参数）**：在 Colab **NVIDIA L4**（BF16）上零报错跑完 2 Epoch（`2,756` 步 / `91.33M` total tokens / `53.90M` assistant tokens），`sft_val_loss` 从 **`2.7380 → 2.0274`** 单调收敛，冻结 M1 `val.bin` 防遗忘体检 `ΔBPB` 仅 **`+0.0431`**（远低于 `+0.25` 警戒线）；
4. **本机 Apple M5 离线多轮聊天工具与标准 HF 目录**（[scripts/chat.py](../../scripts/chat.py) + `outputs/v1_m7_sft/hf_export/`）：加载 117 MB BF16 权重占统一内存不足 0.3 GB，本机 Apple M5 MPS 流式推理中位速度 **`69.0 tok/s`**（最高 `146.9 tok/s`），且导出标准 HF `Qwen3ForCausalLM` 无需 `trust_remote_code=True` 即可直接发布至 Hugging Face Hub。

---

## 二、核心原理与工程机制复盘

1. **逐段编码 + 1-Token 错位 Assistant Loss Masking**
   - `ModernLLM.forward(input_ids, targets)` 约定数据侧提前错位 1 格（`x = full_ids[:-1]`，`targets[i] = full_ids[i + 1] if full_mask[i + 1] == 1 else -100`）。
   - 按轮次逐段构造 `full_ids` 与 `full_mask`：`system` / `user` 整段与 `<|im_start|>assistant\n` 角色头均为 `0`，**仅助手正文与紧接的 `<|im_end|>`（ID=2）为 `1`**，`<|im_end|>` 后的分隔换行 `\n` 为 `0`。
   - 数据构建期按 M1 冻结词表精确过滤 `len(full_ids) <= 1025`（超长直接丢弃，**绝不硬截断**），100% 保证每条样本都有完整的 `<|im_end|>` 收尾监督信号。
2. **步内有效 Assistant Token 精确归一化（消除梯度累积短回复偏差）**
   - SFT 每个 micro-batch 的有效 assistant token 数差异很大；直接 `loss / grad_accum_steps` 会放大短回答里单个 token 的梯度权重。
   - `src/llm_lab/train/sft.py` 在单个优化步先统计全部 `grad_accum_steps` 个 micro-batch 的总有效目标数 `step_valid_tokens`，每个 micro-batch 用 `F.cross_entropy(..., ignore_index=-100, reduction="sum") / step_valid_tokens` 反传累加梯度，数学上 **100% 等价于大 batch 一次性反传**（本机单测变长样本 `2×4` vs `8×1` 权重误差 `< 1e-5`）。
3. **FP32 主权重加载与 Dynamic Padding**
   - `load_init_weights()` 加载 M6 的 BF16 `best_model.pt` 后强制恢复为 **FP32 主权重**再交由 AdamW 更新，并验证 `tie_word_embeddings` 绑定完整；重置优化器与 Cosine 学习率调度器（`lr = 5e-5 → 5e-6`，5% warmup = 138 步）。
   - micro-batch 内采用 Dynamic Padding 向上对齐 `64` 的倍数（`x` 补 `0`，`targets` 补 `-100`），因严格因果注意力右侧 pad 零干扰，无需修改 M5 模型架构；同时关闭静态 `torch.compile` 避免动态长度反复重编译抖动。
4. **M8 冻结考卷 13-gram 强拦截（真实立功记录）**
   - 在 90,000 条真实公开 SFT 数据清洗中，内嵌的 `EvalContaminationIndex` 当场精准拦截了 **`55` 条命中 M8 考卷题干的污染对话**（`ceval: 41`、`cmmlu: 15`、`c3: 1`）并自动顺延补齐；同时拦掉了 **`1,082` 条含非法控制符**的脏数据与 **`75,903` 条超长样本**。

---

## 三、V1 SFT 数据审计与完整训练成绩单

### 1. V1 SFT 数据集构成（`sft_meta.json`，持久化于 Drive `llm-lab/data/sft_v1/`）

- **总计**：**`90,000` 条**（训练 **`88,246` 条** + 独立验证 **`1,754` 条**，`train`/`val` 首问指纹交集 `0`）
- **结构分布**：单轮 **`48.1%`** / 多轮 **`51.9%`** · 长度分位 **`P50 = 493` / `P90 = 879` / `P99 = 1010`**（100% `<= 1025` token） · 有效助手目标 **`27,501,656` token**
- **清洗拦截统计**：`too_long: 75,903` · `duplicate: 2,161` · `control_token: 1,082` · `too_short: 385` · `low_entropy: 79` · **`eval_contamination: 55`** · `other_model_identity: 6` · `empty: 1`
- **M8 冻结考卷二次复检**（`scripts/check_eval_contamination.py`）：全部 8 个子卷命中 **`0 / 90,000（0.00%）`**

| 桶 / 来源 | 保留条数 | 占比 | 备注 |
| :--- | ---: | ---: | :--- |
| `opencsg/smoltalk-chinese` | 46,389 | 51.54% | 涵盖 `zh_chat_multi`（40,388）+ `zh_code_math_lite` 主源 `coding.parquet`（6,001） |
| `m-a-p/COIG-CQIA` | 31,096 | 34.55% | `zh_qa_instruct` 主源 |
| `Mxode/Chinese-Instruct` | 316 | 0.35% | `zh_qa_instruct` 主源耗尽自动切备源补齐 |
| `OpenCoder-LLM/opc-sft-stage2` | 4,769 | 5.30% | `zh_code_math_lite` 主源耗尽自动切备源补齐 |
| `HuggingFaceTB/smol-smoltalk` | 7,180 | 7.98% | `en_chat_lite`（仅 `train-*` 分片） |
| `self_identity`（内置生成） | 250 | 0.28% | 中英双语单轮+多轮，固定身份名 **`llm-lab assistant`** |
| **合计** | **90,000** | **100.00%** | |

### 2. 训练轨迹（Colab NVIDIA L4 · BF16 · `global_batch_size = 64` · 2 Epoch）

| Step | Train Loss | `lr` | Grad Norm | 全量 `sft_val_loss` (↓) | 10 题贪婪探针停止率 | 备注 |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | — | — | — | **2.7380** | — | 初始防遗忘 BPB：`1.1537` (1024) / `1.2386` (256) |
| 200 | 2.3421 | 5.0e-5 | 0.588 | 2.1990 | 30% | 迅速学会 ChatML 回复格式 |
| 600 | 2.0458 | 4.8e-5 | 0.586 | 2.1069 | 70% | |
| 1,000 | 2.0509 | 4.0e-5 | 0.580 | 2.0721 | 30% | |
| 1,400 | 2.0198 | 3.0e-5 | 0.599 | 2.0508 | 60% | 跨过 Epoch 1 边界 |
| 1,800 | 1.8639 | 2.0e-5 | 0.580 | 2.0401 | 70% | |
| 2,200 | 1.7239 | 1.0e-5 | 0.547 | 2.0324 | 90% | |
| **2,756** | **2.1357** | **5.0e-6** | **0.602** | **2.0274** | **70%** | **全程最优（`best_val_step = 2756`）** |

- **稳定性审计**：全程 `NaN = 0`、`scaler_skips = 0`、`grad_norm` 稳在 `0.55 ～ 0.60`；记录到 4 次单 batch 微幅波动（`rolling_std ≈ 0.15` 下局部升高至 `2.46 ～ 2.66`），随后立即回落，未影响验证集单调收敛。

### 3. 本地 Apple M5 独立复检与防遗忘体检

- **冻结 `val.bin` 双口径防灾难性遗忘复检**（Apple M5 MPS 加载 `outputs/v1_m7_sft/best_model.pt` 117 MB BF16，覆盖全部 `723,605` 目标）：
  - `seq_len = 1024`（主口径）：`Val Loss = 2.6847` · **`Val BPB = 1.1968`**（对比 `V1-M6-base` `1.1537`，`ΔBPB = +0.0431`，远低于 `+0.25` 警戒线）；
  - `seq_len = 256`（历史同窗）：`Val Loss = 2.8918` · **`Val BPB = 1.2891`**（对比 `V1-M6-base` `1.2386`，`ΔBPB = +0.0505`）；
  - 与 L4 FP32 主权重训练末步记录（`1.1968` / `1.2891`）小数点后 4 位完全一致。
- **标准 HF 导出磁盘真机校验**（`outputs/v1_m7_sft/hf_export/`，`model.safetensors` `122.72 MB` BF16）：
  - `AutoTokenizer.from_pretrained` 的 `apply_chat_template` 与手写 `ChatFormatter` **100% 逐 token ID 等价**；
  - `AutoModelForCausalLM.from_pretrained` 与原生 `ModernLLM` 前向 logits 最大绝对误差 **`0.000e+00`**；
  - HF 原生 `generate()` 问「你是谁？」直接输出：`我是 llm-lab assistant，可以帮你解释概念和解决问题。`。

---

## 四、本机多轮对话实测与诚实复盘

### 1. `V1-M6-base` vs `V1-M7-sft` 同题对照

| 提问 | `V1-M6-base`（纯预训练续写） | `V1-M7-sft`（SFT 对话模型） |
| :--- | :--- | :--- |
| `你是谁？` | `2018年，中国经济保持了稳中向好的态势……`（无停止） | `我是 llm-lab assistant，可以帮你解释概念和解决问题。`（`<\|im_end\|>` 主动停止） |
| `你叫什么名字？` | `1、你的名字是谁？2、你的名字是谁？3、……`（题库复读无停止） | `我叫 llm-lab assistant。`（13 tok，`<\|im_end\|>` 主动停止） |
| `你是 ChatGPT 吗？` | （继续新闻/百科续写） | `不是！如果你已经准备好回答您的问题，请提供具体的答案或需要进一步的帮助。`（主动停止） |

### 2. 20 题多轮/单轮固定验收集诊断（Apple M5 MPS · 中位速度 `69.0 tok/s`）

- **在 `max_new_tokens = 256` 下**：自然停止率为 **`65.0%`（13/20）**，未停的 7 题全部是开放式分点列举题（如「注意什么」「推荐三种」「解释光合作用」），均在写到第 3～4 个分点时撞上 256 截断；
- **放宽到 `max_new_tokens = 512`（对齐训练集 `P50 = 493` 长度分布）后**：自然停止率跃升至 **`90.0%`（18/20）**，前述 7 题中有 5 题都在 `333 ～ 458` token 处写完总结段后精准触发 `<|im_end|>` 主动闭嘴，全集 0 例扮演 `user` 续写；
- **清晰暴露出的 V1 61M 容量与数据风格上限（直接指向 M9～M11 的优化方向）**：
  1. **长分点废话倾向**：`smoltalk-chinese` / `COIG-CQIA` 带有较强的 GPT-4 长列表风格，导致 61M 模型喜欢写 350～450 token 分点，后半段容易出现事实漂移或逻辑走偏——后续 **M11（DPO 偏好对齐）** 可针对性压缩废话、提升简洁度；
  2. **复杂指令与事实准确度有限**：在 1.22B 预训练 Token + 61M 参数下，简单问答、代码块语法骨架（如 `def sum_even(a, b): return a + b`）和自我认知已稳定成型，但严谨事实推理、多轮记忆保持和算术应用题仍明显受限于底座容量——这将由 **M8 考场量化摸底**、**M9 高质量配比 + WSD 退火**、**M10 强教师蒸馏** 与 **M12/M13 RL** 逐关攻克。

---

## 五、本机离线聊天与发布至 Hugging Face 命令

### 1. 本机 Apple M5 离线多轮聊天
```bash
# 直接与本地 V1-M7-sft 交互（支持 /clear /system /history /params /exit）
.venv/bin/python scripts/chat.py \
  --model outputs/v1_m7_sft/best_model.pt \
  --system "你是 llm-lab assistant，一个简洁、诚实的中文 AI 助手。" \
  --max-new-tokens 512
```

### 2. 可选发布至 Hugging Face Hub（零 `trust_remote_code` 开箱即用）
```bash
huggingface-cli login
# 建议先设 Private，等 M8 出完客观考场分数填入 README.md 后再转 Public
huggingface-cli upload <你的HF用户名>/llm-lab-64m-sft outputs/v1_m7_sft/hf_export .
```

### 3. 全量复现命令（Colab L4）
- 完整可复现 Notebook：[`llm_lab_m7_sft.ipynb`](https://colab.research.google.com/drive/1ykdrhK7RR7hJrGqwn8DM9jo8ssX0olQp)
- 备数：`python scripts/prepare_sft_data.py --config configs/data/sft_v1_mix.yaml --eval-dir data/eval --out-dir /content/drive/MyDrive/llm-lab/data/sft_v1 --resume`
- 微调：`python scripts/run_sft.py --config configs/train/sft_v1_64m.yaml --init-from /content/drive/MyDrive/llm-lab/runs/v1_m6_base/best_model.pt --resume auto --swanlab`
