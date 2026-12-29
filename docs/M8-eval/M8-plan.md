# M8 实施方案：搭建基础考场（产出 V1 成绩单）

> **文档定位**：M8 冻结 1,160 题中文优先基础考卷、实现轻量 13-gram 污染审计器、打造可从 V1 一路复用至 V3 的纯 PyTorch 自研考场引擎，并为 `V1-M6-base` 与 `V1-M7-sft` 一键产出客观成绩单的唯一方案蓝图。
>
> **前置与关联**：复用 M1 冻结验证集 `val.bin`（[../M1-tokenizer/README.md](../M1-tokenizer/README.md)） · 衔接 M6 预训练底座（[../M6-pretrain/M6-plan.md](../M6-pretrain/M6-plan.md)）与 M7 对话模型（[../M7-sft/M7-plan.md](../M7-sft/M7-plan.md)） · 跨版本考场总表见 [../benchmarks.md](../benchmarks.md)

---

## 0. 执行节奏与五个停靠点（Execution Gates）

M8 分 **5 个停靠点** 推进。每完成一个停靠点停下来由主 Agent 独立验收并向用户汇报真实实测结果，经确认后再推进下一停靠点（停靠点 1～3 仅依赖本地环境与现有 M1～M6 代码，可立即落地；停靠点 4～5 在 `V1-M6-base` 与 `V1-M7-sft` 权重就绪后一键出分并收口）：

```text
[M8-plan.md 确认]
   │
   ▼
【停靠点 1】冻结考卷构建 + 13-gram 污染审计器 + 落盘 data/eval/（1,160 题）
   │  验收：① 成功从公开源确定性抽取并冻结 choices_v1.jsonl（1,000 题）与 math_v1.jsonl（80 题，含 40 题 CMATH），
   │          原创生成 format_v1.jsonl（80 题）；写出 manifest.json（SHA-256 锁定）与 data/eval/README.md；
   │        ② 纯 Python 规则与 13-gram 污染审计单测全绿；
   │        ③ 运行 scripts/check_eval_contamination.py 对本地冻结 data/clean/val.jsonl 完成首次体检（留档审计报告）
   ▼
【停靠点 2】纯 PyTorch 自研考场核心引擎 src/llm_lab/eval/ + 数值铁律单测
   │  验收：① 统一加载器同时支持原生 .pt（M4/M5/M6/M7 轻量权重与完整断点）与标准 HF 目录；
   │        ② 选择题单条参考实现 vs 动态填充批量实现最大绝对对数似然误差 < 1e-5（FP32）/ < 1e-4（BF16）；
   │        ③ 格式遵循 16 类规则判分器、严格算术抽取器与确定性贪婪解码单测 100% 通过；
   │        ④ src/llm_lab/eval/__init__.py 惰性导出不提前触发 import torch，全量 pytest 与 ruff 全绿
   ▼
【停靠点 3】一键考场入口 scripts/run_eval.py + 总榜报表生成器 + 本地 M5 端到端冒烟
   │  验收：① 支持 --quick 快速模式与全量模式、支持 base / chat 双模式与断点续评；
   │        ② 在本地 tiny_15m（含原生 .pt 与导出 HF 目录）实测端到端跑通，原生 .pt vs HF 选择题似然误差 < 1e-4；
   │        ③ 自动生成逐题 JSON 详单与可直接写入 docs/benchmarks.md 的 Markdown 汇总行，本地耗时可控；
   │        ④ 附带可选外部 lm-eval 横评命令清单（不引入重型必装依赖）
   ▼
【停靠点 4】V1 正式大考（V1-M6-base + V1-M7-sft）与 M7 SFT 语料污染联动审计
   │  验收：① 对 M7 sft_train.jsonl 运行 13-gram 污染审计/清洗，确保公开考题泄露率 == 0；
   │        ② 对 V1-M6-base（base 模式）与 V1-M7-sft（chat 模式 + 选择题纯文本对照）跑完 1,160 题 + 双口径 BPB；
   │        ③ 留存完整审计 JSON 与关键分项对照（明确呈现 M6 → M7 在格式遵循、停止率与知识保留上的量化变化）
   ▼
【停靠点 5】独立验收与 V1 阶段收口
   │  验收：① 更新 docs/benchmarks.md 填入 V1-M6-base 与 V1-M7-sft 全列成绩并补充 M8 指标口径说明；
   │        ② 沉淀 docs/M8-eval/README.md（考卷构成、字节归一化与 margin 原理、13-gram 去污染审计、V1 成绩拆解与复现命令）；
   │        ③ 勾选 docs/ROADMAP.md M8，完成大阶段一（V1）收官
```

---

## 1. 核心设计约束与五条铁律

### 1.1 严守里程碑边界（轻、准、可长期复用）
- **M8 负责落地**：
  - 冻结版 V1 扎实考卷（`data/eval/`，共 **1,160 题** + 复用冻结 `val.bin` 525 篇），直接入 Git，脱网秒跑；
  - 纯 PyTorch 自研四大评分器（跨词表 BPB、字节归一化多选题似然、贪婪生成格式遵循、贪婪生成基础算术）；
  - 轻量 **13-gram 污染审计器**（独立 CLI 体检 + Python 过滤接口，直接服务 M6/M7/M9+ 数据清洗）；
  - 一键出表 CLI（`scripts/run_eval.py`）与可选外部 `lm-eval` 横评命令清单（不塞重型框架进必装依赖）。
- **M8 明确不做（避免过度设计）**：
  - 不引入 `lm-evaluation-harness` / `EvalScope` 作为核心必装依赖（仅留 HF 目录无缝对接说明，供 V2/V3 外部大榜横评按需调用）；
  - 不引入 LLM-as-a-Judge 外部大模型裁判（V1 阶段保持 100% 本地离线、确定性、零 API 费用）；
  - 不手写 KV Cache 推理加速（留给 M15，M8 生成接口预留清晰抽象，未来接入 KV Cache 后直接提速）；
  - 不在 M8 考 `<think>` 与 `<tool_call>`（留给 M10 / M13，M8 先把「算术/工具正确率」的纯算术基线打通，并预留工具调用子项槽位）。

### 1.2 五条数值与工程铁律（写代码前锁死）

1. **考卷版本冻结与哈希强制校验**：
   - `data/eval/manifest.json` 记录每份考卷 JSONL 的文件名、SHA-256、总题数、子卷分布、构建种子与上游源信息。
   - `scripts/run_eval.py` 启动时默认核验全部待考文件的 SHA-256（仅调试显式传 `--allow-unverified-eval` 才可跳过），彻底杜绝考卷被意外修改导致历史总榜失真。
2. **选择题采用「完整候选答案条件似然 ÷ UTF-8 字节数」（单条 vs 批量等价）**：
   - 64M 小模型在 `A/B/C/D` 单字母打分上易退化为 25% 瞎猜。M8 统一采用 Cloze / 完整选项文本的条件对数似然：
     - 对每道题的题干 `context_ids` 与第 $k$ 个候选答案 `choice_ids[k]`，拼接 `full_ids = context_ids + choice_ids[k]`；
     - 若总长超出 `model.max_seq_len`，仅从 `context_ids` 左侧截断（绝不截断 `choice_ids[k]`），并统计 `truncated_count`；
     - 在 `float32` logits 下计算 `F.log_softmax`，用 `float64` 累加每个答案 token 的条件对数概率：
       $$\text{raw\_ll}_k = \sum_{j=1}^{L_k} \ln P(c_{k,j} \mid \text{context}, c_{k,<j})$$
     - **主指标（跨词表公平）**：除以候选答案原文的 UTF-8 字节数 $B_k = \text{len}(\text{choice\_text}_k.\text{encode}(\text{"utf-8"}))$：
       $$\text{norm\_score}_k = \frac{\text{raw\_ll}_k}{B_k} \quad (\text{单位：nat / UTF-8 byte})$$
     - **四项输出**：`acc_norm`（主指标）、`acc_raw`（未归一化副指标）、`mean_margin`（正确答案 `norm_score` 减去最强错误选项 `norm_score`，连续灵敏度指标）、`mean_gold_prob`（softmax 后正确选项在 4 个候选中的概率质量）。
   - **批量加速数值铁律**：支持将多条 `(context + choice)` 动态右填充组成 batch 一次前向（现代严格因果注意力下右侧 pad 零干扰左侧真实 token），单测必须验证 **批量实现与单条 Teacher-Forced 参考实现的最大绝对似然误差 `< 1e-5`（FP32）**。
3. **自由生成题 100% 确定性贪婪解码 + Base / Chat 双模式清晰分层**：
   - 格式遵循与基础算术统一采用 **`temperature=0.0`（贪婪解码）**，保证同权重重复跑 100% 可复现；
   - **`mode=chat`**（用于 M7+ SFT/RL 模型）：使用与 M7 完全一致的 ChatML 协议（若 `llm_lab.chat.template.ChatFormatter` 已存在直接复用，否则使用内置逐 Token 等价的轻量实现），停止符 `[IM_END_ID=2, EOS_TOKEN_ID=0]`，独立统计 `natural_stop_rate`；
   - **`mode=base`**（用于 M4/M5/M6 底座模型）：使用极简纯文本前缀模板（如 `问题：{question}\n回答：`），遇到 `<|endoftext|>` 或下一题边界（`\n\n问题：` / `\n\nQ:`）即停，客观暴露并量化 Base → SFT 的指令遵循与主动停止跃升；
   - 选择题在 `mode=chat` 下默认同时汇报 **ChatML 口径（主分）** 与可选的 **纯文本口径（`--also-plain-choices`，默认开启）**，一眼看清 SFT 有没有伤到底座知识。
4. **严格程序化批卷（绝不放水）**：
   - **格式遵循（IFEval-Lite 中文 80 题）**：每题携带结构化 `checks` 规则列表，支持 16 种纯 Python 确定性校验器；汇报 **题级严格通过率 `prompt_strict_acc`**（该题全部子约束均通过才得分，写入 `docs/benchmarks.md` 的 `格式遵循` 列）与 **子约束级通过率 `inst_strict_acc`**，以及 `<|im_end|>` 自然停止率。
   - **基础算术（80 题）**：严禁“文本里随便出现过正确数字就判对”。采用**严格最终答案抽取器**：优先匹配显式答案锚点（`答案[：:]`、`最终答案`、`结果为`、`=`、`\boxed{...}`），无锚点时仅取回答末尾最后一个有效数值，再做精确小数/整数容差对比（`abs(pred - gold) <= 1e-6`，兼容千分位逗号、正负号、中文句末标点与简单分数）。
5. **13-gram 轻量污染审计器（覆盖 M6 / M7 / M9+ 数据防泄露）**：
   - 纯 Python 实现 `EvalContaminationIndex`：对文本做统一规范化（繁体转简体、全角转半角、英文小写、去除冗余空白与纯装饰标点）；
   - 中文（含 CJK 文本）提取连续 **13 个有效字符** 的滑动窗口哈希，纯英文提取连续 **13 个词** 的滑动窗口哈希；对长度不足 13 个窗口单位但 `>= 8` 字符的短题干，回退为规范化子串精确匹配（单题题干自带长度护栏，避免短词误杀）；
   - 同时提供独立 CLI `scripts/check_eval_contamination.py`（输入任意 JSONL，输出按子卷/类别分组的污染命中率报告）与轻量化 Python 过滤 API `is_contaminated(text)`（供 M7 SFT 清洗管线直接调用，实现“SFT 对 M8 考卷 0 泄露”）。

---

## 2. 冻结考卷详细构成（`data/eval/`，扎实版 1,160 题 + 525 篇 BPB）

### 2.1 四大板块总览

| 板块 | 文件路径 | 题量 / 体量 | 对应 `benchmarks.md` 列 | 预计耗时（M5 / A100） |
| :--- | :--- | :---: | :--- | :---: |
| **1. 冻结验证集 BPB** | `data/tokens/val.bin`（M1 冻结） | 525 篇 / 723,606 tok | `Val Loss` / `Val BPB` | ~15s / ~1s |
| **2. 知识与常识选择题** | `data/eval/choices_v1.jsonl` | **1,000 题**（中 800 + 英 200） | `常识/知识均分` | ~60s / ~8s |
| **3. 中文格式遵循** | `data/eval/format_v1.jsonl` | **80 题**（6 大类 / 16 规则） | `格式遵循` | ~60s / ~8s |
| **4. 基础算术与小学数学** | `data/eval/math_v1.jsonl` | **80 题**（算式 40 + CMATH 40） | `算术/工具正确率` | ~50s / ~6s |
| **合计** | `data/eval/manifest.json` 锁 SHA-256 | **1,160 题 + 525 篇**（~450 KB） | 覆盖 V1 全列 | **~3.5 min / ~25s** |

> 同步提供 `--quick` 模式（抽取固定子集：选择题 100 题 + 格式 16 题 + 算术 16 题 + BPB 抽样，M5 本地 15 秒内跑完），用于日常开发调试；正式记录 `docs/benchmarks.md` 一律使用全量 1,160 题 + 全量 BPB。

### 2.2 选择题考卷明细（`data/eval/choices_v1.jsonl`，1,000 题）
由确定性构建脚本 `scripts/build_eval_suite.py`（固定 `seed=42`）从官方公开数据源拉取（支持 HF 匿名 Parquet 读取 + ModelScope/镜像兜底），执行统一清洗（繁转简仅用于中文源、去除空选项、过滤超过 384 token 的超长题、与冻结 `data/clean/val.jsonl` 做 13-gram 零重叠检查）并按学科/类别均衡分层抽取：

| 子卷 (`suite`) | 抽选题量 | 官方来源 & Split | 原库规模 | 原始许可 | 分层策略与格式 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`ceval`** | **300 题** | `ceval/ceval-exam` · **`val`** | 52 科 / 1,346 题 | CC-BY-NC-SA-4.0 | 按 STEM / 社科 / 人文 / 其他跨 52 科均衡抽取（每科 5～6 题），剔除含超长复杂表格/LaTeX 损坏题 |
| **`cmmlu`** | **300 题** | `haonan-li/cmmlu` · **`test`** | 67 科 / 11,528 题 | CC-BY-NC-4.0 | 按 STEM / 人文 / 社科 / 中国特色 / 其他跨 67 科均衡抽取（每科 4～5 题） |
| **`c3`** | **200 题** | `clue/clue` (`c3`) · **`validation`** | 3,816 题 | CC-BY-SA-4.0 | 对话（`c3-d`）与短文（`c3-m`）各约 100 题，仅保留严格 4 选 1 且正文 <= 300 字的短阅读题 |
| **`arc_easy`** | **100 题** | `allenai/ai2_arc` (`ARC-Easy`) · **`test`** | 2,376 题 | CC-BY-SA-4.0 | 保留标准 4 选 1 英文基础科学题 |
| **`hellaswag`** | **100 题** | `Rowan/hellaswag` · **`validation`** | 10,042 题 | MIT | 按 `activity_label` 多样性均衡抽取 4 选 1 英文日常语境补全题 |

- 统一落盘字段示例：
  ```json
  {
    "id": "ceval_0001",
    "suite": "ceval",
    "subtask": "computer_network",
    "category": "stem",
    "lang": "zh",
    "prompt": "问题：在 TCP/IP 协议族中，负责将 IP 地址解析为 MAC 地址的协议是？\n答案：",
    "question_raw": "在 TCP/IP 协议族中，负责将 IP 地址解析为 MAC 地址的协议是？",
    "choices": ["ARP", "RARP", "ICMP", "DNS"],
    "gold": 0,
    "source": "ceval/ceval-exam:val"
  }
  ```
- **汇总口径**：`常识/知识均分` 在总榜取 **5 个子卷按题量加权的总 `acc_norm`**（同时在详情 JSON 与分项表中同时展示 `zh_avg`、`en_avg`、各子卷 `acc_norm`、`acc_raw`、`mean_margin` 与 `mean_gold_prob`）。

### 2.3 格式遵循考卷明细（`data/eval/format_v1.jsonl`，80 题，原创中文 IFEval-Lite）
严格对齐 `google/IFEval` 程序可判约束思想，静态原创 80 题（100% 零外部语料污染、零版权问题），覆盖 6 大类 / 16 种原子规则：
1. **结构化数据格式（16 题）**：合法 JSON 对象（`json_object` + 必填键 `json_keys`）、无额外包裹文本的纯 JSON、指定 `键：值` 多行结构（`kv_lines`）；
2. **列表与段落/句数（16 题）**：恰好 N 条编号列表（`1. / 2. / ...`）、恰好 N 条无序短横线列表（`- ...`）、恰好 N 段（`paragraph_count`）、恰好 N 句（`sentence_count`）；
3. **长度边界控制（12 题）**：严格不超过 N 字（`max_chars`）、不少于 N 字（`min_chars`）、落在 `[min, max]` 字数区间（`char_range`，按去除首尾空白后的实际正文字符计）；
4. **首尾锚点（12 题）**：必须以指定短语开头（`starts_with`）、必须以指定短语/标点结尾（`ends_with`）、首尾双锚点；
5. **关键词必含与禁用（12 题）**：必须包含全部指定词（`must_contain`）、严禁出现任意禁用词或标点（`forbid_words` / `forbid_chars`，如禁止使用逗号/感叹号）；
6. **极简直答与双约束组合（12 题）**：严格限定二选一/多选一完整输出（`exact_choice`，如只回答“是”或“否”）、单行输出（`single_line`），以及 2 项规则组合（如“合法 JSON + 总字数 <= 60”或“3 条编号列表 + 禁用‘但是’”）。

### 2.4 基础算术与小学数学考卷明细（`data/eval/math_v1.jsonl`，80 题）
1. **档 A · 基础四则算式（40 题，确定性种子 `seed=42` 原创生成，零污染）**：
   - 两位数加减（14 题）、乘法与整除（14 题）、含括号的两步混合四则运算（12 题）；
   - 统一中文清晰提问（如 `请计算：37 + 48 = ? 请在最后写明“答案：数字”。`），每题标注 `subtask`（`add_sub` / `mul_div` / `two_step`）与精确 `answer`；
2. **档 B · 中文小学应用题（40 题，源自 `weitianwen/cmath` · `validation` split，`CC-BY-4.0`）**：
   - 从官方 600 题验证集中按年级均衡抽取：**小学 1～3 年级 24 题**（每级 8 题，贴合 64M 小模型入门区分度）+ **4～6 年级 16 题**（1～2 步推理为主，给 M9～M20 留足提分空间）；
   - 过滤超长题干与非纯数值答案，保留 `grade`、`reasoning_step` 与 `answer` 字段。

### 2.5 许可与透明声明（`data/eval/README.md`）
- 仓库 `data/eval/README.md` 明确列明全部 6 个公开数据源（C-Eval、CMMLU、C3、ARC-Easy、HellaSwag、CMATH）的原始链接、论文出处、Split 名称与原始许可证，显著标注 **`C-Eval (CC-BY-NC-SA-4.0)` 与 `CMMLU (CC-BY-NC-4.0)` 仅限非商业学术与学习评测使用**；原创的 `format_v1.jsonl` 与四则算式子集随仓库开放。

---

## 3. 架构设计、CLI 入口与外部横评桥接

### 3.1 代码模块布局（`src/llm_lab/eval/`）
遵循与 `model/`、`train/` 一致的 **`__getattr__` 惰性导出**（导入纯 Python 规则/审计模块时不触发 `import torch`）：
- `src/llm_lab/eval/__init__.py`：惰性导出核心接口；
- `src/llm_lab/eval/manifest.py`（纯 Python）：考卷加载、SHA-256 校验、`--quick` 确定性分层子集切分；
- `src/llm_lab/eval/contamination.py`（纯 Python）：`EvalContaminationIndex`（中英双语 13-gram + 短题干护栏精确匹配）、批量 JSONL 扫描与污染统计报表；
- `src/llm_lab/eval/format_rules.py`（纯 Python）：16 类确定性中文格式校验器、`verify_format_item` 与 80 题原创中文格式卷生成器；
- `src/llm_lab/eval/math_rules.py`（纯 Python）：严格最终数值抽取器 `extract_final_number`、`is_math_equivalent` 与 40 题四则算式生成器；
- `src/llm_lab/eval/report.py`（纯 Python）：将评测 JSON 汇总成终端对齐表格与直接匹配 [../benchmarks.md](../benchmarks.md) 列顺序的 Markdown 行；
- `src/llm_lab/eval/loader.py`（含 `torch`）：统一模型/分词器加载器，兼容：
  - 原生 `.pt`（M6/M7 的 `best_model.pt` / `final_model.pt`、完整 `step_*.pt`、以及 M4/M5 的 `GPTClassic` / `ModernLLM` 权重）；
  - 标准 HF 目录（`Qwen3ForCausalLM` + `tokenizer.json`，用于交叉核验原生与导出权重一致性及横向评外部 Qwen3/SmolLM2 模型）；
- `src/llm_lab/eval/bpb.py`（含 `torch`）：复用 `llm_lab.train.eval.evaluate_val_loss` 与 `compute_bpb`，一键跑 `seq_len=1024`（主口径）+ `seq_len=256`（历史线）双口径全量 BPB（若模型 `max_seq_len < 1024` 自动跳过 1024 口径并注明）；
- `src/llm_lab/eval/choices.py`（含 `torch`）：`score_choices_single`（参考实现）与 `score_choices_batched`（动态右填充批量前向）+ `evaluate_choices`（支持 `base` / `chat` 双协议、自动截断保护与连续 `margin` 统计）；
- `src/llm_lab/eval/generate_eval.py`（含 `torch`）：统一贪婪解码器（`T=0.0`，支持 `base` 纯文本截断与 `chat` ChatML 双停止符 `[2, 0]`）驱动 `evaluate_format` 与 `evaluate_math`，并支持增量保存防止长测中断丢失。

### 3.2 极薄 CLI 入口
- `scripts/build_eval_suite.py`：拉取并清洗公开数据源、生成原创格式卷与四则卷、与 `data/clean/val.jsonl` 交叉查重、冻结落盘 `data/eval/*.jsonl` + `manifest.json` + `README.md`；
- `scripts/check_eval_contamination.py`：对指定训练 JSONL（支持预训练 `{text}` 与 SFT `{messages}` 两种 schema）执行 13-gram 污染审计，输出命中率报表与可选 `--write-clean` 过滤导出；
- `scripts/run_eval.py`：一条命令开考总控：
  ```bash
  # 示例 1：测 V1-M6-base（原生 .pt，base 模式，全量 1,160 题 + 双口径 BPB）
  python scripts/run_eval.py \
    --checkpoint outputs/v1_m6_base/best_model.pt \
    --mode base --name V1-M6-base --out outputs/eval/v1_m6_base

  # 示例 2：测 V1-M7-sft（原生 .pt，chat 模式 + 顺带纯文本选择题对照）
  python scripts/run_eval.py \
    --checkpoint outputs/v1_m7_sft/best_model.pt \
    --mode chat --also-plain-choices --name V1-M7-sft --out outputs/eval/v1_m7_sft

  # 示例 3：本地快速冒烟（15 秒出表）
  python scripts/run_eval.py --checkpoint outputs/smoke/best_model.pt --mode base --quick
  ```
- **外部横评桥接（可选，不阻塞 V1）**：在 `docs/M8-eval/external_lmeval.md`（或收口 `README.md` 附录）提供现成的 `lm-evaluation-harness` 命令模板，指向 M5/M7 导出的 `hf_export/` 目录，供未来 V2/V3 与 `Qwen3-0.6B` / `SmolLM2-360M` 填外部横评总榜时即插即用。

---

## 4. 硬核验收标尺（先定标尺，再写代码）

| 序号 | 验收项 | 量化过关门槛 |
| :---: | :--- | :--- |
| **1** | **冻结考卷完整性与哈希锁定** | `data/eval/` 下精确落盘 **1,160 题**（`choices_v1.jsonl` 1,000 = 300+300+200+100+100；`format_v1.jsonl` 80；`math_v1.jsonl` 80 = 40+40）；全部题目无空项/格式错、选择题 100% 4 选项且远小于 `seq_len=1024`；`manifest.json` SHA-256 校验 100% 通过 |
| **2** | **13-gram 污染审计器准确性** | 单测覆盖中文连续 13 字、英文连续 13 词、短题干精确匹配、繁简与标点扰动识别、以及无关短文本防误报；实测完成本地 `data/clean/val.jsonl` 体检并留档报告 |
| **3** | **选择题似然打分数值铁律** | 单测验证：动态右填充批量打分 vs 单条 Teacher-Forced 参考打分，最大绝对对数似然误差 **`< 1e-5`（FP32）**；跨词表字节归一化、左截断保护、`mean_margin` 与 `mean_gold_prob` 计算精确无误 |
| **4** | **程序化格式与算术批卷零放水** | 16 类格式规则均含正例与对抗反例单测（100% 通过）；算术抽取器单测验证“正文顺带提到正确数字但最终答错”必须判 **`False`**，“格式正确但数值微小差异”按精确容差判分；贪婪解码重复两次输出 **100% 逐字符一致** |
| **5** | **原生 `.pt` vs HF 导出同考等价** | 在本地 `tiny_15m`（原生 `.pt` vs 导出 HF `Qwen3ForCausalLM` 目录）运行 `scripts/run_eval.py --quick`，全套选择题对数似然最大绝对误差 **`< 1e-4`**，生成结果与汇总分完全一致 |
| **6** | **本地 Apple M5 端到端冒烟与性能** | `--quick` 模式在本地 M5 **`< 30s`** 跑完；全量 1,160 题在本地 M5 流畅跑完不 OOM；自动落盘 `results.json`、`summary.json` 与对齐 `docs/benchmarks.md` 列的 Markdown 行 |
| **7** | **V1 正式出分与防污染闭环** | M7 SFT 训练集经 13-gram 过滤/体检确认考卷泄露 **`== 0`**；`V1-M6-base` 与 `V1-M7-sft` 全量 1,160 题 + 双口径 BPB 实测落盘，清晰量化 `M6 → M7` 的格式遵循与自然停止率跃升及防遗忘状态 |
| **8** | **全量回归无退化** | 全量 `.venv/bin/pytest`（覆盖 M0 ～ M8）**100% 通过**，所有新增与修改文件 `ruff check` 0 告警 |

---

## 5. 代码落点与产物清单

- **停靠点 1（冻结考卷构建、13-gram 污染审计器与 `data/eval/` 落盘）**
  - `src/llm_lab/eval/__init__.py`：惰性导出
  - `src/llm_lab/eval/manifest.py`：考卷加载、SHA-256 校验与 `--quick` 分层采样
  - `src/llm_lab/eval/contamination.py`：`EvalContaminationIndex`（13-gram + 短题干护栏）与 JSONL 扫描/过滤
  - `src/llm_lab/eval/format_rules.py`：16 类格式校验器 + 80 题原创中文格式卷静态构造
  - `src/llm_lab/eval/math_rules.py`：严格最终数值抽取/比对 + 40 题四则算式构造
  - `scripts/build_eval_suite.py`：公开源抽取 + 原创卷生成 + `val.jsonl` 防重叠检查 + 冻结写入 `data/eval/`
  - `scripts/check_eval_contamination.py`：独立 13-gram 污染体检与过滤 CLI
  - `data/eval/{choices_v1.jsonl,format_v1.jsonl,math_v1.jsonl,manifest.json,README.md}`：冻结 1,160 题考卷与许可声明
  - `tests/test_m8_eval_rules_pure.py`：纯 Python 单测（manifest 校验、16 类格式规则正反例、算术严格抽取、13-gram 污染识别与防误杀）
- **停靠点 2（PyTorch 考场核心评分引擎与数值单测）**
  - `src/llm_lab/eval/loader.py`：原生 `.pt`（M4/M5/M6/M7）与 HF 目录统一加载器
  - `src/llm_lab/eval/bpb.py`：双口径（`1024` / `256`）全量冻结 BPB 封装
  - `src/llm_lab/eval/choices.py`：单条参考 & 动态填充批量字节归一化似然打分器（支持 `base` / `chat`）
  - `src/llm_lab/eval/generate_eval.py`：确定性贪婪生成驱动格式遵循与基础算术评测（含自然停止率统计与增量存盘）
  - `src/llm_lab/eval/report.py`：终端摘要表与 `docs/benchmarks.md` Markdown 行生成器
  - `tests/test_m8_eval_torch.py`：覆盖标尺 3、5 的批量 vs 单条似然等价、左截断保护、贪婪解码确定性、原生 `.pt` vs HF 同考等价单测
- **停靠点 3（一键 CLI 总控、外部横评清单与本地 M5 冒烟）**
  - `scripts/run_eval.py`：极薄 CLI 入口（支持全量/`--quick`、`--tasks` 选考、`--mode base|chat`、`--also-plain-choices`、断点续评）
  - `tests/test_m8_scripts_pure.py`：CLI 参数解析与报表格式化纯 Python 单测
  - 本地 Apple M5 用 `tiny_15m`（含 HF 导出）跑通 `--quick` 与完整出表冒烟
- **停靠点 4（V1-M6-base 与 V1-M7-sft 正式开考）**
  - 联动 `scripts/check_eval_contamination.py` 审计/过滤 M7 SFT 训练集
  - 跑完 `V1-M6-base` 与 `V1-M7-sft` 全量 1,160 题 + 双口径 BPB，产物落盘 `outputs/eval/`
- **停靠点 5（文档沉淀与 V1 阶段收口）**
  - `docs/benchmarks.md`：填入 `V1-M6-base`、`V1-M7-sft` 完整成绩单并补充 M8 指标算法说明
  - `docs/M8-eval/README.md`：M8 学习与复盘笔记（考卷构成、Cloze 字节归一化与 `margin` 原理、13-gram 污染审计、V1 成绩拆解、复现命令与外部 `lm-eval` 横评命令附录）
  - `docs/ROADMAP.md`：勾选 M8 并链接学习笔记

---

## 6. 分工与本机沙盒纪律

- **Codex（`gpt-6.3-astra` / `high`）**：严格按单个停靠点实现对应代码与单测，严禁越界提前做下一停靠点；沙盒内仅运行 `ruff` 与纯 Python 非 `torch` 测试（避开含 `torch` 的测试）。
- **主 Agent**：负责方案撰写、派单、在沙盒外运行公开数据拉取冻结、全量 `.venv/bin/pytest`、本地 M5 端到端冒烟与 V1 正式出分独立验收，向用户汇报真实实测结果后再推进下一停靠点。
- **版本管理**：未经用户明确确认，不执行 `git commit` 或 `git push`。
