# M8 学习笔记：搭建自研基础考场与 V1 正式成绩单

> 📋 **M8 完整工程实施方案与五停靠点**：见 [M8-plan.md](./M8-plan.md) · **可选外部 `lm-eval` 横评命令清单**：见 [external_lmeval.md](./external_lmeval.md) · **跨版本考场总榜**：见 [../benchmarks.md](../benchmarks.md)

---

## 一、M8 的核心目标：造一把从 V1 量到 V3 的透明尺子

大阶段一（M1 ～ M8）的收官关，不是去追某一个榜单的数字，而是为整个仓库打造一座**轻量、确定性、零泄露、原生 `.pt` 与 HF 目录通吃的自动化考场**：

1. **为什么不直接把 `lm-evaluation-harness` / `EvalScope` 绑进主流程？**
   - 第三方评测框架依赖重、下载慢，且不能直接加载我们自研的 `.pt` 权重/断点；
   - 更致命的是：`lm-eval` 对 C-Eval / CMMLU 默认采用 **A/B/C/D 单字母打分**，64M 量级小模型尚未涌现“题干 → 选项字母映射”，结果几乎全退化成 25% 瞎猜（见第五节与 `minimind-3` 实测对照），完全看不出 M5 → M6 → M7 → M9 的真实演进。
2. **双层解耦设计**：
   - **主力自研考场（`src/llm_lab/eval/` + `scripts/run_eval.py`）**：纯 PyTorch 几百行代码，支持原生 `.pt`（M4/M5/M6/M7）与标准 HF `Qwen3ForCausalLM` 目录，本地 Apple M5 上 `--quick` 仅需 **16 秒**、全量 1,160 题 + 双口径 BPB 约 **4～6 分钟**（GPU 约 25 秒）；
   - **可选外部横评桥接（[external_lmeval.md](./external_lmeval.md)）**：零新增必装依赖，供 V2 / V3 需要与开源大模型在官方公开榜同台对比时直接指向 `hf_export/` 目录调用。

---

## 二、冻结考卷构成（1,160 题 + 525 篇冻结 BPB，SHA-256 锁死）

全部考卷由 [build_eval_suite.py](../../scripts/build_eval_suite.py)（固定 `seed=42`）一次性拉取/原创生成并冻结入库 [data/eval/](../../data/eval/README.md)，总计仅 **~725 KB**，本地与 Colab 永久脱网秒开；每次开考强制校验 [manifest.json](../../data/eval/manifest.json) 的 SHA-256，防止考卷意外改动污染跨版本总榜。

| 板块 | 落盘文件 | 体量 / 题量 | 来源与构成 | 对应总榜列 |
| :--- | :--- | :---: | :--- | :--- |
| **1. 冻结 BPB** | `data/tokens/val.bin` | 525 篇 / 723,606 tok | M1 冻结 5 领域验证集（`seq_len=1024` 主口径 + `256` 历史线） | `Val Loss` / `Val BPB` |
| **2. 知识与常识选择题** | `data/eval/choices_v1.jsonl` | **1,000 题**（中 800 + 英 200） | `C-Eval` (`val` 300 / 52 科)、`CMMLU` (`test` 300 / 67 科)、`C3` (`validation` 200：对话 100 + 短文 100)、`ARC-Easy` (`test` 100)、`HellaSwag` (`validation` 100) | `常识/知识均分` |
| **3. 中文格式遵循** | `data/eval/format_v1.jsonl` | **80 题** | 原创中文 IFEval-Lite（6 大类 / 17 种纯 Python 规则，天然 0 污染） | `格式遵循` |
| **4. 基础算术与小学数学** | `data/eval/math_v1.jsonl` | **80 题** | 原创确定性四则算式 40 题 + `weitianwen/cmath` `validation` 40 题（1～3 年级 24 + 4～6 年级 16） | `算术/工具正确率` |

> 各公开数据源原始许可与非商业评测声明完整记录于 [data/eval/README.md](../../data/eval/README.md)。

---

## 三、四大评分机制与踩坑实录

### 1. 双口径冻结 BPB（[bpb.py](../../src/llm_lab/eval/bpb.py)）
- 全量遍历 `val.bin` 全部 **723,605 个有效预测目标**（含尾部不足一窗的残片，零抽样偏差），FP32 算交叉熵后折算为每 UTF-8 字节比特数 $\text{BPB} = \text{Loss} / (\ln 2 \times 3.2363)$，以后 M20 换 32K 词表照样同台可比。
- **已规避的暗坑**：HF `AutoModelForCausalLM(input_ids=x, labels=y)` 会在模型内部二次 shift，而我们的 `TokenMemmap` 已经把 `(x, y)` 错开 1 格；`bpb.py` 对 HF 模型显式取 `forward_logits` 手算 `F.cross_entropy`，实测同一模型原生 `.pt` 与导出 HF 目录的 BPB 误差为 **`0.00e+00`**。

### 2. Cloze 完整候选似然 + UTF-8 字节归一化（[choices.py](../../src/llm_lab/eval/choices.py)）
- 将题干分别拼接 4 个完整候选答案文本做 Teacher-Forced 前向（超长仅从题干左侧截断，绝不截断候选答案），在 FP32 `log_softmax` + FP64 累加得到原始似然 $\text{raw\_ll}_k$，再除以候选原文的 UTF-8 字节数 $B_k$：
  $$\text{norm\_score}_k = \frac{\text{raw\_ll}_k}{B_k} \quad (\text{nat / UTF-8 byte})$$
- **主指标 `acc_norm`**（1,000 题总榜二项标准误仅 `±1.5%`）消除长短选项与词表粒度偏置；**连续放大镜 `mean_margin`**（正确选项 `norm_score` 减去最强错误选项 `norm_score`）与 `mean_gold_prob` 让早期小模型的微弱进步也清晰可见。
- **批量加速铁律**：动态右填充批量前向与单条参考前向在 `tiny_15m`（FP32）实测最大绝对误差 **`9.54e-07`**（远低于 `1e-5` 门槛）。

### 3. 中文 IFEval-Lite 格式遵循（[format_rules.py](../../src/llm_lab/eval/format_rules.py)）
- 统一 `temperature=0.0` 贪婪解码（`max_new_tokens=160`），100% 确定性复现。
- 支持 17 种纯 Python 规则（纯 JSON 对象、精确/必填键、逐行 `键：值`、连续编号/无序列表、段落数、句数、字数上下限/区间、首尾锚点、必含/禁用词与标点、严格二选一、单行输出）；全部 80 道原创题均配对真实中文参考正例通过单测自检。
- **严格 AND 判分**（一题内全部子规则全过才计入 `prompt_strict_acc`），同时汇报 `inst_strict_acc` 与主动停止率 `natural_stop_rate`——**防止 Base 模型靠“未含禁用词”等单条负向约束碰巧得分造成的假象**。

### 4. 基础算术防放水判分（[math_rules.py](../../src/llm_lab/eval/math_rules.py)）
- 统一 `temperature=0.0` 贪婪解码（`max_new_tokens=128`），按 4 级优先级（`\boxed{...}` → 显式 `答案：` 标记 → 末等号 `=` 右值 → 末行/全文末数字）抽取**唯一最终数值**，校验百分号单位一致且 `|pred - gold| <= 1e-6`。
- **实测抓出的 2 个真实假正例修复案例**（在停靠点 4 人工抽检真实模型答题日志时发现并立即修复）：
  1. **复读除法算式被替算**：面对 `请计算：132 / 6 = ?`，模型直接复读题干 `'132 / 6 = ? ...'`，初版分数正则把带空格的 `132 / 6` 替模型算成 `22.0` 判对（曾将 `V1-M7-sft` 算术分从真实 `1.2%` 虚抬至 `7.5%`）。修复后只认紧贴无空格真分数（如 `3/4`），拒绝 `=` 左侧表达式与未化简整除复读；
  2. **复读崩溃的列表序号撞中答案**：`V1-M6-base` 在 `cmath_0034`（答案 `14`）上崩溃复读 `1. ... 14. ...`，末行编号 `14.` 被误抽为答案。修复后回退抽数时自动跳过行首列表编号。

---

## 四、轻量 13-gram 污染审计与防泄露闭环

[contamination.py](../../src/llm_lab/eval/contamination.py) 与 [check_eval_contamination.py](../../scripts/check_eval_contamination.py) 实现中英双语 13-gram 滑动窗口（中文去空白标点后连续 13 字、英文连续 13 词，短题干加长度 `>= 8` 精确子串护栏，繁简统一）并暴露 `EvalContaminationIndex` 给数据管线直接复用：

| 审计对象 | 样本总数 | 13-gram 命中数 | 污染率 | 处置结果 |
| :--- | :---: | :---: | :---: | :--- |
| **M1 冻结验证集 `data/clean/val.jsonl`** | 525 篇 | **0** | **0.00%** | 建卷时自动排除 15 道重叠候选，验证集零重叠 |
| **M1 本地小训练集 `data/clean/train.jsonl`** | 10,420 篇 | 21 篇 | 0.20% | 均为 `ceval`(16) / `cmmlu`(5) 常见百科法条短语；原创卷全 0 |
| **M7 V1 SFT 训练集（`sft_meta.json` 实录）** | 90,000 条 | **拦截 55 条 → 落盘 0 条** | **0.00%** | `zh_qa_instruct` 拦 51 条、`zh_chat_multi` 拦 4 条，彻底杜绝 SFT 背考题 |

---

## 五、V1 正式大考成绩单与深度诊断

### 1. `V1-M6-base` vs `V1-M7-sft` 全量 1,160 题并排对照（Apple M5 实测）

| 维度 | `V1-M6-base`（Base） | `V1-M7-sft`（Chat） | `V1-M7-sft`（纯文本对照） | 关键变化 |
| :--- | :---: | :---: | :---: | :--- |
| **Val BPB (`1024` / `256`)** ↓ | **1.1537** / **1.2386** | **1.1968** / **1.2891** | 同左 | `ΔBPB = +0.0431`，几乎零遗忘 |
| **选择题总分（1,000 题，随机 25%）** ↑ | **33.0%** (`margin -0.1737`) | **33.2%** (`margin -0.1999`) | **34.7%** (`margin -0.1686`) | 同口径 **+1.7pp**，知识无损反升 |
| ├ C-Eval（300 题） | 28.0% | 27.7% | **29.3%** | +1.3pp |
| ├ CMMLU（300 题） | 29.3% | **31.7%** | 30.3% | ChatML 激活问答 +2.4pp |
| ├ C3 中文阅读常识（200 题） | 43.5% | 47.5%（短文 **55.0%**） | **49.5%** | **+6.0pp**，短文 `margin` 转正 (`+0.018`) |
| ├ ARC-Easy（100 题） | **36.0%** | 33.0% | 35.0% | 保持稳定 |
| └ HellaSwag（100 题） | **35.0%** | 26.0% | 34.0% | 续写题契合纯文本协议 |
| **格式遵循（80 题，`prompt_strict_acc`）** ↑ | 15.0% (`inst 14.9%`) | **16.2%** (`inst 18.1%`) | - | `exact_combo` `0.0% → 25.0%` |
| ├ `structured`（JSON / KV，16 题） | 0.0% | 0.0% | - | 留给 M10 / M11 专项拉升 |
| ├ `list_count`（列表/段句，16 题） | 0.0% | 0.0% | - | 留给 M10 / M11 专项拉升 |
| └ 格式题自然停止率 (`natural_stop_rate`) ↑ | **0.0%** | **75.0%** | - | **核心质变**（不再无限续写） |
| **基础算术（80 题，零放水严判）** ↑ | 0.0%（0/80） | **1.2%**（1/80） | - | 算术题停止率 **`0.0% → 85.0%`** |
| ├ 原创四则算式（40 题） | 0.0% | 0.0% | - | 64M 纯心算起跑线（留给 M12/M13） |
| └ CMATH 小学应用题（40 题） | 0.0% | **2.5%**（`cmath_0036`） | - | 真实算对 6 年级糖水配比 `15000` 克 |

### 2. 与同 64M 蓝本 `MiniMind-3` 的客观对标
- 对照 [references/minimind/README.md](../../references/minimind/README.md#L1628-L1638) 公布的 `minimind-3`（64M SFT）：
  - **同口径英文常识项（完整答案似然）**：`minimind-3` 在 ARC-Easy 为 `28.49%`、HellaSwag 为 `28.28%`；我们的 `V1-M6-base` / `V1-M7-sft`（纯文本）达到 **`35.0%~36.0%`** 与 **`34.0%~35.0%`**，整体稳步领先（注：我方为 100 题分层子集 ±5% 误差棒，参考趋势）；
  - **中文知识项（口径不同）**：`minimind-3` 走 `lm-eval` 单字母打分停在 `24.89% / 25.38%` 盲猜线；我们的 Cloze 字节归一化考场清晰量出了 `29.3% / 30.3%`（CMMLU ChatML `31.7%`）与 `C3 49.5%` 的真实中文底座实力。

### 3. 给大阶段二（V2：M9 ～ M14）的明确提分路线
1. **M9（高密度语料 + WSD 退火 + SWA）**：冲刺 `Val BPB` 与 C-Eval / CMMLU / STEM 知识均分；
2. **M10（进阶 SFT + `<think>` + 工具格式）& M11（DPO）**：击穿 `structured`（JSON/KV）与 `list_count` 的 `0%` 零蛋；
3. **M12（GRPO）& M13（多轮计算器 Agent RL）**：把基础算术从 V1 的 `1.2%` 心算基线拉升至调用计算器/思考链的高分区间。

---

## 六、数值验收与一键复现命令

- **数值等价铁律**：`tiny_15m` 实测批量 vs 单条似然误差 `9.54e-07`；CLI 级原生 `.pt` vs 导出 HF `Qwen3ForCausalLM` 在 `chat`/`plain` 选择题与 BPB 上误差 **`0.00e+00`**，自由生成逐 Token ID 100% 一致；全量回归测试 **`792 passed`**、`ruff check` 0 告警。

```bash
# 1) 本地快速冒烟（Apple M5 约 16 秒出表）
.venv/bin/python scripts/run_eval.py \
  --checkpoint outputs/m6_smoke_15m/best_model.pt --mode base --quick

# 2) 全量 1,160 题 + 双口径 BPB 正式开考（Base 模型）
.venv/bin/python scripts/run_eval.py \
  --checkpoint outputs/v1_m6_base/best_model.pt \
  --mode base --name V1-M6-base --out outputs/eval/v1_m6_base

# 3) 全量 1,160 题 + 双口径 BPB + 纯文本对照（Chat / SFT 模型）
.venv/bin/python scripts/run_eval.py \
  --checkpoint outputs/v1_m7_sft/best_model.pt \
  --mode chat --also-plain-choices --name V1-M7-sft --out outputs/eval/v1_m7_sft

# 4) 13-gram 语料污染体检（或 --write-clean-dir 过滤导出）
.venv/bin/python scripts/check_eval_contamination.py \
  --eval-dir data/eval --input data/clean/val.jsonl data/clean/train.jsonl
```
