# M7 实施方案：SFT 对话微调（产出 V1 对话模型 `V1-M7-sft`）

> **文档定位**：M7 落代码、构建干净中文 SFT 对话数据集、在 Colab A100 上基于 `V1-M6-base` 完成首轮全参数对话微调，并将轻量权重拉回本机 Apple M5 运行离线多轮聊天的唯一方案蓝图。
>
> **前置与关联**：承接 M6 预训练引擎与 `V1-M6-base` 底座（[../M6-pretrain/M6-plan.md](../M6-pretrain/M6-plan.md)） · 控制符协议与冻结词表见 [../M1-tokenizer/README.md](../M1-tokenizer/README.md) · 跨版本考场总表见 [../benchmarks.md](../benchmarks.md)

---

## 0. 执行节奏与五个停靠点（Execution Gates）

M7 分 **5 个停靠点** 推进。每完成一个停靠点停下来由主 Agent 独立验收并向用户汇报真实实测结果，经确认后再推进下一停靠点（停靠点 1～3 仅依赖本地环境与 M6 引擎骨架；停靠点 4 在 `V1-M6-base` 训完后无缝接棒）：

```text
[M7-plan.md 确认]
   │
   ▼
【停靠点 1】ChatML 对话协议与流式生成模块 src/llm_lab/chat/ + HF chat_template 导出 + 精确掩码单测
   │  验收：① 逐段编码 + 1-token 错位后，仅 assistant 正文与 <|im_end|>(ID=2) 算 Loss，边界零错位；
   │        ② 手写 ChatFormatter 与导出 HF tokenizer.apply_chat_template 逐 token ID 100% 一致；
   │        ③ 流式生成支持 temperature / top_k / top_p / repetition_penalty 与多 stop token，UTF-8 中文零乱码
   ▼
【停靠点 2】SFT 多源清洗管线 src/llm_lab/data/sft.py + configs/data/sft_v1_mix.yaml + Colab 备数
   │  验收：① 10 条清洗规则（含 M8 冻结考卷 13-gram 强拦截）与 llm-lab assistant 自我认知生成器单测全绿；
   │        ② Colab 拉取并清洗出 ~8万~10万条干净对话（100% <= 1025 token 无截断、他家身份泄露 == 0、
   │          M8 考卷 13-gram 污染 == 0、train/val 首问指纹交集 == 0），落盘 sft_train.jsonl / sft_val.jsonl / sft_meta.json 并备份 Drive
   ▼
【停靠点 3】SFT 训练引擎 src/llm_lab/train/sft*.py + scripts/run_sft.py + scripts/chat.py + 本地 M5 冒烟
   │  验收：① 变长样本梯度累积按步内总有效 assistant token 归一化，与直算大 batch 权重误差 < 1e-5；
   │        ② 确定性续训（连续 20 步 vs 10 步中断 + --resume auto 续 10 步）末步 Loss 与权重误差 < 1e-6；
   │        ③ 本地 tiny_15m 跑通微调 → 断点续训 → 终端聊天主动 <|im_end|> 停止 → HF 导出前向误差 < 1e-5
   ▼
【停靠点 4】Colab A100 基于 V1-M6-base 跑完 V1-M7-sft（2 Epoch · ~2,750 步）
   │  验收：① 正确加载 M6 底座权重并重置优化器/LR 调度器；全程零 NaN/Inf，sft_val_loss 稳定下降；
   │        ② 定期 Probe 抽样可见模型从“续写模式”稳定切换为“回答完主动 <|im_end|> 停止”；
   │        ③ best_model.pt（~123 MB BF16）、final_model.pt 与完整 HF 目录落盘 Google Drive
   ▼
【停靠点 5】权重拉回本地 outputs/v1_m7_sft/ 独立验收 + 本机 Apple M5 多轮实聊 + 文档收口
   │  验收：① 本机脱网运行 scripts/chat.py 流畅多轮中文对话，20 题验收集自然停止率 >= 95%；
   │        ② 自我认知准确自称 llm-lab assistant；冻结 val.bin 防遗忘体检与 HF 前向误差 < 1e-5 通过；
   │        ③ 沉淀 docs/M7-sft/README.md、更新 docs/benchmarks.md 并勾选 docs/ROADMAP.md
```

---

## 1. 核心设计约束与防坑约定

### 1.1 严守里程碑边界（避免过度设计）
- **M7 负责落地**：标准 ChatML 多轮对话协议、逐段编码的精确 Assistant Loss Masking、多源中文 SFT 数据清洗与 `llm-lab assistant` 自我认知注入、复用 M6 底座的全参数 SFT 训练引擎（含 Dynamic Padding 与步内有效 Token 精确归一化）、本地流式终端多轮聊天工具、以及带 `chat_template` 的 HF 导出。
- **M7 明确不做（留给后续里程碑，保证消融干净）**：
  - 不做 SFT 序列打包与 **Document Masking**（留给 M9，M7 采用 Dynamic Padding，不改动 M5 `ModernLLM` 注意力实现）；
  - 不做 `<think>...</think>` 思考模式切换与 `<tool_call>` 工具调用（留给 M10 / M13，M7 保持 V1 纯对话干净容量）；
  - 不做 **KV Cache** 推理缓存与 GGUF 量化打包（留给 M15，61.36M 模型在 Apple M5 上无缓存短回复仅需数秒，足够本地交互）；
  - 不做 C-Eval / CMMLU 公开选择考场（留给 M8）。

### 1.2 五条核心原理与数值铁律（写代码前锁死）
1. **逐段编码 + 1-Token 错位对齐（杜绝子串反搜与边界偏移）**：
   - 复用 M1 冻结控制符 ID：`EOS_TOKEN_ID = 0`（`<|endoftext|>`）、`IM_START_ID = 1`（`<|im_start|>`）、`IM_END_ID = 2`（`<|im_end|>`）。
   - ChatML 文本协议（严格对齐 Qwen）：
     ```text
     <|im_start|>system\n{system}<|im_end|>\n
     <|im_start|>user\n{user}<|im_end|>\n
     <|im_start|>assistant\n{assistant}<|im_end|>\n
     ```
   - 绝不对拼好的整段字符串做子串查找来贴掩码。`ChatFormatter.encode_conversation(messages)` 按每轮角色逐段构造 `full_ids` 与等长 `full_mask`：
     - `system` / `user` 整段（含头、正文、`<|im_end|>`、`\n`）：`mask = 0`；
     - `assistant` 角色头 `[IM_START_ID] + encode("assistant\n")`：`mask = 0`；
     - `assistant` 正文 `encode(content)` + `[IM_END_ID]`：**`mask = 1`**（必须监督 `<|im_end|>`，否则模型永远学不会主动停止）；
     - `assistant` 末尾分隔符 `encode("\n")`：`mask = 0`（仅作下一轮分隔上下文，推理时吐出 `<|im_end|>` 即停）。
   - 对齐 `ModernLLM.forward(input_ids, targets)` 的数据侧错位契约（模型内不二次切片）：
     - `x = full_ids[:-1]`
     - `targets[i] = full_ids[i + 1] if full_mask[i + 1] == 1 else -100`
   - 边界核对：输入 `<|im_start|>assistant\n` 末尾的 `\n` 时，监督目标恰好是助手回答第 1 个 token；输入助手回答最后一个 token 时，监督目标恰好是 `<|im_end|>`（ID=2）。
2. **不硬截断，超长样本直接丢弃**：
   - 数据构建期用冻结 M1 分词器精确计算每条对话的 `len(full_ids)`，仅保留 **`<= seq_len + 1`（默认 `<= 1025`）** 且有效 assistant 目标 token `>= 2` 的样本。
   - 彻底避免硬截断把末尾 `<|im_end|>` 砍掉、误教模型“说到一半直接断掉”。
3. **梯度累积按“步内总有效 Assistant Token 数”精确归一化**：
   - SFT 每个 micro-batch 的有效 assistant token 数量差异很大；若直接 `loss / grad_accum_steps`，短回复 micro-batch 内单 token 梯度权重会被放大数倍。
   - 固定做法：每个优化步先取齐该步 `grad_accum_steps` 个 micro-batch，统计全步总有效目标数 `step_valid_tokens = sum((mb_targets != -100).sum().item())`；每个 micro-batch 计算 `out = model(x)`（不传 `targets`），再算：
     ```python
     mb_loss_sum = F.cross_entropy(
         out.logits.float().reshape(-1, vocab_size),
         mb_targets.reshape(-1),
         ignore_index=-100,
         reduction="sum",
     )
     scaled_loss = mb_loss_sum / step_valid_tokens
     ```
     逐个 micro-batch 反传累加梯度，末微步执行 `unscale → clip_grad_norm_ → step → update → zero_grad`。数学上 **100% 等价于把所有 micro-batch 拼成一个大 batch 一次性反传**，日志记录的 `train/loss` 即该步真实的逐有效 token 平均交叉熵。
4. **Dynamic Padding 与 `torch.compile` 取舍**：
   - 同一个 micro-batch 内按最长样本长度向上对齐到 `pad_multiple=64`（封顶 `seq_len=1024`），`x` 尾部补 `pad_id=EOS_TOKEN_ID (0)`，`targets` 尾部补 `-100`。
   - 因 `ModernLLM` 为严格因果注意力，前面的真实 token 看不到尾部 pad，且尾部 pad 在 `targets` 中为 `-100` 梯度为 0，**零改动复用 M5 架构**且省去 50%+ 无效计算。
   - 由于每个 micro-batch 的序列长度在 64 的倍数间动态变化，SFT 正式配方默认设 **`compile: false`**（避免静态图频繁重编译引发抖动；61.36M 模型在 A100 上跑完 2 Epoch 仅需 ~6～10 分钟）。
5. **底座权重加载铁律（`init_from` 必须保持 FP32 主权重）**：
   - M6 产出的 `best_model.pt` / `final_model.pt` 通常以 `bfloat16` 存盘节省体积；SFT 加载 `init_from` 时，必须将其加载到 **FP32 主权重**的 `ModernLLM` 中（绝不直接把 `bfloat16` 参数交给 AdamW 更新），加载后立即校验 `tie_word_embeddings` 绑定完整，并重置优化器、scaler、步数与学习率调度器；仅在 SFT 自身中断续训（`--resume auto`）时才恢复 SFT 优化器与采样位置。

---

## 2. 数据集构建配方与清洗规范（`data/sft_v1/`）

### 2.1 四桶 + 自我认知配比（目标总量：清洗后 ~90,000 条）
声明式配置存于 `configs/data/sft_v1_mix.yaml`，沿用 M1/M6 的匿名 HTTP 流式拉取 + 探活选源 + 主源耗尽/失败自动切换备源 + 分桶断点续拉机制：

| 桶名 | 占比 | 目标条数 | 核心定位 | 首选 / 备选公开源 |
| :--- | :---: | :---: | :--- | :--- |
| **`zh_chat_multi`** | **45%** | ~40,500 | 中文日常问答、多轮追问、写作与改写 | 主：`opencsg/smoltalk-chinese`<br>备：`BAAI/Infinity-Instruct`（中文对话子集） |
| **`zh_qa_instruct`** | **35%** | ~31,500 | 中文百科问答、总结、翻译、指令遵循 | 主：`m-a-p/COIG-CQIA`、`Mxode/Chinese-Instruct`<br>备：`Karasumikura/Ying-K1-SFT-Chinese-NonThink-102K` |
| **`zh_code_math_lite`** | **12%** | ~10,800 | 轻量 Python/代码解释与基础算术（防忘 M6 底座能力） | 主：`OpenCoder-LLM/opc-sft-stage2`（educational 短题）<br>备：`BAAI/Infinity-Instruct`（代码/数学短问答） |
| **`en_chat_lite`** | **7.7%** | ~7,000 | 轻量英文问答（呼应 M6 10% 英文预训练） | 主：`HuggingFaceTB/smol-smoltalk` |
| **`self_identity`** | **0.3%** | ~250 | 自制中英双语单轮+多轮自我认知对话，身份名固定为 **`llm-lab assistant`** | 仓库内置静态生成器（覆盖身份/训练来源/能力边界/拒绝冒充他家模型） |

### 2.2 十条硬清洗规则（每条拒收计入 `sft_meta.json` 的 `rejected` 统计）
1. **多格式统一解析**：兼容 `messages`、`conversations`（`human`/`gpt`）、`instruction`+`input`+`output`、`question`+`answer`；仅保留 `system` / `user` / `assistant`，含 `tool` 角色样本丢弃（留给 M10/M13）。
2. **严格角色交替**：`system` 最多 1 条且只能在首位；其后必须严格 `user → assistant` 交替并以 `assistant` 收尾（末尾悬空 `user` 裁掉；无 `user` 或无 `assistant` 丢弃）。
3. **控制符注入与思考链清理**：正文中若含任意字面控制符（`<|im_start|>`、`<|im_end|>`、`<|endoftext|>`、`<tool_call>` 等）直接整条丢弃；剥离空 `<think>\n\n</think>`；若含实质 `<think>...</think>` 长思考链则丢弃（保持 V1 纯直答风格）。
4. **简繁统一与净化**：中文桶统一用 `OpenCC("t2s")` 转简体，去除不可见控制字符并规整连续空行。
5. **拦截他家身份污染**：正则过滤助手自称 ChatGPT / GPT-4 / Claude / 通义千问 / Qwen / DeepSeek / 文心一言 / Kimi / 豆包 / Gemini / Llama 或“由 OpenAI / 阿里云 / 深度求索等公司开发”的样本。
6. **过滤空答与复读垃圾**：丢弃空内容、极短水答（有效字符 `< 4` 且非数字或简短结论）、以及低压缩率/严重复读样本。
7. **确定性 System Prompt 注入（25% 概率）**：对原本不含 `system` 的样本，按样本哈希确定性地以 **25%** 概率注入一条简短多样的中文（英文桶用英文）默认 system prompt（如 `You are llm-lab assistant, a helpful and concise AI assistant.` / `你是 llm-lab assistant，一个简洁、诚实的中文 AI 助手。`），其余 **75%** 保持无 system，确保推理时带或不带 system 都能稳健回答且续训 100% 可复现。
8. **冻结词表精确长度过滤（不截断）**：用冻结 M1 词表编码，只保留完整序列 **`<= 1025` token** 且有效 assistant 目标 `>= 2` token 的样本，超长直接丢弃。
9. **M8 冻结考卷 13-gram 强拦截（防考题泄露）**：复用 M8 [EvalContaminationIndex](../M8-eval/M8-plan.md)（`llm_lab.eval.contamination.EvalContaminationIndex.from_eval_dir(eval_dir)`），`prepare_sft_data.py` 默认强制指向 `data/eval`（必须存在且通过 `manifest.json` SHA-256 校验，绝不静默跳过；仅显式传 `--no-eval-filter` 才可为本地无考卷单测关闭）。在切分 `train`/`val` **之前**，将每条外部对话全部轮次正文拼接送入 `is_contaminated(text)`，只要命中任意 M8 考题的 13-gram 或短题干，立即丢弃并计入 `rejected["eval_contamination"]`（同时按子卷记录命中分布），并顺延拉取补齐目标条数。
10. **跨源去重 + 防泄露切分**：按首轮 `user` 规范化文本的 SHA-256 指纹跨源去重（`self_identity` 除外），并用同一指纹哈希确定性切出 **2%（~1,800 条）** 写入 `sft_val.jsonl`，98% 写入 `sft_train.jsonl`。落盘后需通过 `scripts/check_eval_contamination.py` 对 `sft_train.jsonl` 与 `sft_val.jsonl` 二次核验确认 **`hits == 0`**。

### 2.3 统一落盘格式（`sft_train.jsonl` / `sft_val.jsonl` / `sft_meta.json`）
每行一条标准 JSON 对象，人类可直接 `head` 抽检，同时预留 M10 兼容结构：
```json
{
  "messages": [
    {"role": "system", "content": "你是 llm-lab assistant，一个简洁、诚实的中文 AI 助手。"},
    {"role": "user", "content": "天空为什么是蓝色的？"},
    {"role": "assistant", "content": "太阳光包含多种颜色，其中波长较短的蓝光更容易被大气分子散射，因此白天我们看到的天空呈现蓝色。"}
  ],
  "source": "opencsg/smoltalk-chinese",
  "category": "zh_chat_multi",
  "num_turns": 1,
  "num_tokens": 88,
  "assistant_tokens": 47
}
```
训练启动时由 `SFTDatasetCache` 一次性预编码为紧凑 `(x, targets)` 内存/磁盘缓存（9 万条约 100 MB JSONL，预编码缓存仅需数秒），兼顾肉眼透明审计与零 I/O 瓶颈。

---

## 3. SFT 训练配方、Colab 落盘与本机离线推理闭环

### 3.1 训练配方
- **`configs/train/sft_v1_64m.yaml`（Colab A100 正式 V1 配方）**：
  - `model_config: configs/model/base_64m.yaml`（61,356,288 参数）
  - `init_from`: `/content/drive/MyDrive/llm-lab/runs/v1_m6_base/best_model.pt`（加载 M6 底座权重，重置优化器与 LR 调度器）
  - `train_jsonl` / `val_jsonl`: `/content/data/sft_v1/sft_{train,val}.jsonl`（训练前从 Drive 拷至 Colab 本地盘）
  - `seq_len: 1024`，`pad_multiple: 64`
  - `micro_batch_size: 16`，`grad_accum_steps: 4`（`global_batch_size = 64` 条对话/步）
  - `epochs: 2`（~88,000 条 ÷ 64 ≈ `1,375` 步/Epoch，共 **`~2,750` 步**；自动按 `sft_val_loss` 留存 `best_model.pt`，防过拟合）
  - `lr: 5.0e-5`，`min_lr: 5.0e-6`，`warmup_ratio: 0.05`（~138 步线性预热 + Cosine 衰减）
  - `weight_decay: 0.01`，`betas: [0.9, 0.95]`，`grad_clip: 1.0`
  - `dtype: auto`（A100 BF16）、`compile: false`、`fused_adamw: true`
  - `eval_interval: 200`（全量 `sft_val.jsonl` 精确 token 加权 `val_loss`）、`sample_interval: 200`（固定 10 题中文/多轮/自我认知探针生成 + 统计自然停止率）、`save_interval: 500`、`keep_last_checkpoints: 2`
  - `pretrain_val_bin`: 冻结 M1 `val.bin`（首尾各跑一次防遗忘 `Val BPB` 体检，主警戒口径采用 `seq_len=1024` 对齐 M6 训练窗口，同步记录 `seq_len=256` 供总榜历史线对照）
- **`configs/train/sft_smoke_15m.yaml`（本地 Apple M5 端到端冒烟配方）**：
  - `model_config: configs/model/tiny_15m.yaml`，`seq_len: 256`，`micro_batch_size: 4`，`grad_accum_steps: 2`，`max_steps: 30`，`eval_interval: 15`，`save_interval: 15`，`lr: 3.0e-4`（冒烟数据直接由内置 `self_identity` + 少量中英多轮短样例在本地毫秒级生成，无需联网下载，验证小模型能快速记住对话模板与 `<|im_end|>` 停止）。

### 3.2 权重拉回本机与 Apple M5 离线推理闭环
- **产物落盘与拉回**：
  - Colab 训练完成后，Google Drive `/content/drive/MyDrive/llm-lab/runs/v1_m7_sft/` 下保存轻量 `best_model.pt`（BF16 **~123 MB**）、`final_model.pt`（~123 MB）、标准 HF 目录 `hf_export/`（含 `model.safetensors` ~123 MB、`config.json`、`tokenizer.json`、`tokenizer_config.json`（含 `chat_template`）、`generation_config.json`（`eos_token_id=[2, 0]`）以及可直接发布至 Hugging Face 的精简 `README.md` Model Card）及 `metrics.jsonl` / `summary.json`。
  - 通过 `colab download` 拉回本机 `outputs/v1_m7_sft/`（`.gitignore` 忽略，不入 Git）；验收全绿后可直接通过 `huggingface-cli upload` 发布至 HF Hub（支持 `AutoModelForCausalLM` 零 `trust_remote_code` 加载）。
- **本机 Apple M5 交互聊天 (`scripts/chat.py`)**：
  - 自动选择设备（Apple M5 上自动用 `mps` / 支持 `--device cpu|mps|cuda`），加载 `outputs/v1_m7_sft/best_model.pt` 占用内存不足 0.3 GB；
  - 纯原生 PyTorch 流式逐 token 输出（内建 UTF-8 增量解码缓冲防止多字节中文拆字乱码），支持 `temperature`（默认 `0.7`）、`top_p`（默认 `0.9`）、`top_k`（默认 `50`）、`repetition_penalty`（默认 `1.15`）及双停止符 `[IM_END_ID=2, EOS_TOKEN_ID=0]`；
  - 支持交互命令：`/clear`、`/system <text>`、`/history`、`/params`、`/exit`；超长多轮历史自动保留 `system` 并滑窗丢弃最早的 `(user, assistant)` 对，永不越界 `max_seq_len`；
  - 支持 `--eval-prompts <jsonl>` 批量非交互评测模式，一键生成多轮验收对话记录并统计自然停止率。

---

## 4. 硬核验收标尺（先定标尺，再写代码）

| 序号 | 验收项 | 量化过关门槛 |
| :---: | :--- | :--- |
| **1** | **ChatML 掩码与 HF 模板逐 Token 等价** | 单元测试覆盖单轮/多轮/带或不带 `system`：错位后仅助手正文与 `<|im_end|>`(ID=2) 参与 Loss；正文字面控制符注入被清洗器 100% 拦截；手写 `ChatFormatter` 与导出 HF `tokenizer.apply_chat_template` 产出 ID 序列 **100% 一致** |
| **2** | **SFT 梯度累积与确定性续训铁律** | ① 变长对话下 `micro_bs=2, accum=4` vs `micro_bs=8, accum=1` 单步更新后权重最大绝对误差 **`< 1e-5`**；② 连续 20 步 vs 10 步强停后 `--resume auto` 续 10 步，末步 `train_loss` 与全部模型权重最大绝对误差 **`< 1e-6`** |
| **3** | **本地 Apple M5 端到端冒烟闭环** | `sft_smoke_15m.yaml` 在本地跑通 30 步（含 15 步中断续训）、流式生成中文不乱码且能主动在 `<|im_end|>` 停下、`scripts/chat.py` 交互/批测正常、导出 `hf_export/` 通过 `AutoTokenizer` + `AutoModelForCausalLM` 磁盘加载生成自检且前向误差 **`< 1e-5`** |
| **4** | **V1 SFT 数据集质量与防泄露** | `sft_train.jsonl` 总量落在 **`75,000 ～ 105,000` 条**；100% 样本 `<= 1025` token 无截断；`train` 与 `val` 首问指纹交集 **`== 0`**；经 `scripts/check_eval_contamination.py` 复检对 M8 冻结考卷 13-gram 命中 **`== 0`**；他家模型身份污染抽检 **`== 0`**；含 ~250 条 `llm-lab assistant` 自我认知数据 |
| **5** | **Colab A100 微调稳定性与收敛** | 基于 `V1-M6-base` 跑完 2 Epoch（~2,750 步）：全程 **`NaN == 0`**，`sft_val_loss` 相比第 0 步显著下降并收敛，SwanLab 曲线完整连续，`best_model.pt`（~123 MB）与 HF 目录安全落盘 Drive |
| **6** | **多轮对话与主动停止验收** | 拉回本地后在 20 题固定验收集（日常问答 + 知识解释 + 轻量代码/算术 + 3 轮以上多轮追问 + 自我认知）上实测：① 自然触发 `<|im_end|>` 停止率 **`>= 95%`**；② 自我认知稳定自称 **`llm-lab assistant`** 且不冒充他家模型；③ 多轮回答连贯、不自顾自扮演 `user` 续写 |
| **7** | **防灾难性遗忘与本地离线推理** | ① 冻结 M1 `val.bin` 全量 `Val BPB`（`seq_len=1024` 主口径，同步记 `256`）相比 `V1-M6-base` 退化幅度受控（警戒线 `ΔBPB <= +0.25`，完整记入报告）；② 本地 Apple M5 实测 `scripts/chat.py` 离线流式聊天流畅可用；③ 拉回的 `hf_export/` 含完整 Model Card (`README.md`)，通过 `AutoTokenizer` + `AutoModelForCausalLM` 磁盘真机加载生成自检，且与原生 `ModernLLM` 全量 logits 误差 **`< 1e-5`** |
| **8** | **全量回归无退化** | 全量 `.venv/bin/pytest`（覆盖 M0 ～ M7）**100% 通过**，所有新增与修改文件 `ruff check` 0 告警 |

---

## 5. 代码落点与产物清单

- **停靠点 1（ChatML 协议、流式生成与 HF 模板导出）**
  - `src/llm_lab/chat/__init__.py`：惰性导出（导入纯 Python 模板时不触发 `import torch`）
  - `src/llm_lab/chat/template.py`：纯 Python `ChatFormatter`（逐段编码、`encode_for_sft`、`format_prompt`、`decode_reply`）、`CHAT_TEMPLATE_JINJA`、`write_hf_chat_files`（写出 `tokenizer_config.json`、`generation_config.json` 与精简 HF Model Card `README.md`）
  - `src/llm_lab/chat/generate.py`：`GenerationConfig`、`sample_next_token`（temperature / top_k / top_p / repetition_penalty）、`stream_generate`（多 stop token + 增量 UTF-8 解码）
  - `tests/test_m7_chat_pure.py`：纯 Python ChatML 掩码、1-token 错位边界、HF `apply_chat_template` 逐 token 等价单测
  - `tests/test_m7_generate_torch.py`：流式生成、重复惩罚、top-p/top-k、多 stop token 停止与多字节中文解码单测
- **停靠点 2（SFT 数据清洗与多源构建管线）**
  - `configs/data/sft_v1_mix.yaml`：4 桶 + `self_identity` 声明式配方（含主备源与目标条数）
  - `src/llm_lab/data/sft.py`：复用 `download.py` 底层 HTTP/Range 工具并新增 `.jsonl`/`.jsonl.gz` 与整行 dict Parquet 迭代（不破坏 M1/M6 预训练下载接口）；实现多 schema 解析、10 条硬清洗规则（含接入 `llm_lab.eval.contamination.EvalContaminationIndex` 对 M8 冻结考卷强拦截）、`llm-lab assistant` 自我认知生成器、确定性 25% system prompt 注入、真实 M1 词表长度过滤、跨源去重与 2% 防泄露切分
  - `scripts/prepare_sft_data.py`：分桶断点续拉（默认强制 `--eval-dir data/eval`）+ 清洗打包 + 产出 `sft_train.jsonl` / `sft_val.jsonl` / `sft_meta.json`（含 `eval_contamination` 拒收明细与复检结果）
  - `tests/test_m7_sft_data_pure.py`：纯 Python 单测（4 种 schema 解析、控制符注入拦截、他家身份拦截、M8 考卷 13-gram 拦截与顺延补齐、长度不截断过滤、首问哈希防泄露切分、自我认知生成）
- **停靠点 3（SFT 训练引擎、CLI 入口、终端聊天与本地冒烟）**
  - `src/llm_lab/train/sft_config.py`：纯 Python `SFTConfig` 加载、合并与校验
  - `src/llm_lab/train/sft_data.py`：`SFTDatasetCache`、`DeterministicSFTSampler`、`collate_dynamic_pad`
  - `src/llm_lab/train/sft.py`：`run_sft`（加载底座权重、步内有效 token 精确归一化梯度累积、定期 `sft_val_loss` + 固定探针生成停止率审计 + 首尾 `val.bin` 防遗忘体检 + 断点续训 + 轻量权重与带 `chat_template` 的 HF 导出）
  - `configs/train/sft_smoke_15m.yaml` / `configs/train/sft_v1_64m.yaml`：本地冒烟与 Colab A100 正式 SFT 配方
  - `scripts/run_sft.py`：极薄 SFT 训练/评测 CLI 入口
  - `scripts/chat.py`：本地 Apple M5 / CUDA / CPU 离线多轮交互与批量验收聊天脚本
  - `tests/test_m7_sft_pure.py`：纯 Python 配置、动态 padding、确定性采样器、CLI 解析单测
  - `tests/test_m7_sft_torch.py`：覆盖标尺 2～3 的有效 token 归一化梯度累积等价、中断续训等价、`init_from` 权重加载与重置优化器、以及带 `chat_template` 的 HF 导出单测
- **停靠点 4（Colab A100 正式 SFT 实训）**
  - Colab 端加载 `V1-M6-base` 权重跑完 `V1-M7-sft`（2 Epoch），产物备份 Google Drive
- **停靠点 5（拉回本地验收与收口）**
  - 拉回 `outputs/v1_m7_sft/` 轻量权重与 HF 目录 → 本机 Apple M5 独立验收 20 题多轮对话、停止率、防遗忘 BPB 与 HF 误差
  - `docs/M7-sft/README.md`：M7 复盘与学习笔记（ChatML 掩码原理、步内有效 token 归一化、SFT 数据清洗审计、训练曲线与防遗忘对照、本地真实多轮对话实录与复现命令）
  - `docs/benchmarks.md`：填入 `V1-M7-sft` 实测分数（`Train Loss` / `Val Loss` 记 SFT 助手有效 token 交叉熵，`Val BPB` 记冻结 `val.bin` 防遗忘 BPB，备注注明自然停止率与 SwanLab 链接）
  - `docs/ROADMAP.md`：勾选 M7 并链接学习笔记

---

## 6. 分工与本机沙盒纪律

- **Codex（`gpt-6.3-astra` / `high`）**：严格按单个停靠点实现对应代码与单测，严禁越界提前做下一停靠点；沙盒内仅运行 `ruff` 与纯 Python 非 `torch` 测试（避开含 `torch` 的测试）。
- **主 Agent**：负责方案撰写、派单、在沙盒外运行全量 `.venv/bin/pytest` 与本地冒烟验收、协助组织 Colab 命令并独立验收拉回本机的权重与多轮对话效果，向用户汇报真实结果后再推进下一停靠点。
- **版本管理**：未经用户明确确认，不执行 `git commit` 或 `git push`。
