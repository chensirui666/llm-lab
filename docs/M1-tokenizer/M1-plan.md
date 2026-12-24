# M1 工程实施方案：数据、分词器与二进制打包

> **文档定位**：本方案在编写任何 M1 业务代码或拉取数据前先定稿，明确每一步的**设计依据、技术口径、防坑约束**以及**三阶段运行停靠点**，确保 M1 产出的词表与数据地基能够平滑支撑后续 M2～M18 全流程。
>
> **相关资料**：原理笔记与实验记录见 [README.md](./README.md) · Byte-Level BPE 手绘交互动画见 [bpe_animation.html](./bpe_animation.html)

---

## 0. 协作机制与三阶段运行流程（Execution Gates）

整个 M1 的实际运行严格分为 **3 个停靠阶段**，每完成一个阶段**强制停下汇报，经确认后再推进下一阶段**（绝不跳步、绝不先射箭后画靶）：

```text
[文档定稿]
   │
   ▼
【运行阶段 1 · 停靠点 1】数据探活、拉取、清洗与两桶切分
   │  产出：5 源探活状态 + 清洗损耗统计表 + 各领域抽检原文 + train.jsonl / val.jsonl
   │  放行条件：确认数据源达标、清洗无误杀正文/无破坏代码缩进、配比与切分无泄露
   ▼
【运行阶段 2 · 停靠点 2】Eval 评测体系代码落地与标尺汇报（尚未训练词表）
   │  产出：完整 Eval 代码、常用 3500 汉字基准、30 条边界压力用例清单、64M 参数占比计算口径与报告模板
   │  放行条件：确认评测维度全面、指标口径客观、边界用例无遗漏
   ▼
【运行阶段 3 · 停靠点 3】三档词表受控训练 + 跑 Eval 最终汇报 → 拍板后冻结打包
   │  子步 A：训出 6400 / 8192 / 16384 三套词表 → 跑阶段 2 确认的 Eval → 交付最终对比报告与切词抽检
   │  放行条件：由决策者根据最终报告拍板正式 vocab_size
   │  子步 B：冻结定稿词表、更新模型 YAML、打包 uint16 train.bin / val.bin、全量单测通过并归档
   ▼
[M1 通关，进入 M2]
```

---

## Step 1：顶层目标与长期约束（先防未来的坑）

在碰任何数据前，先锁死 4 条贯穿 M1～M18 的硬性前提：

### 1.1 模型定位与领域配比
- **主力规格**：64M 稠密模型（[base_64m.yaml](../../configs/model/base_64m.yaml)，`hidden_size=768`，`tie_word_embeddings=true`）；本地开发与消融使用 15M（[tiny_15m.yaml](../../configs/model/tiny_15m.yaml)），**两档模型共用同一套词表**。
- **目标语言与领域配比**（中文 70% + 英/码/数 30%）：
  - 中文通用文章：**50%**
  - 中文百科：**20%**
  - 代码：**12%**
  - 英文通用：**10%**
  - 数学：**8%**
- **同分布铁律**：词表训练语料与未来 M6 正式预训练语料必须来自**同一套数据源、同一套配比、同一套清洗规则**，防止词表和真实训练分布脱节。

### 1.2 蒸馏路线与词表规模约束
- **M10 离线蒸馏（冷启动 SFT）**：由外部强模型生成纯文本，用我们自己的分词器重新编码，**不受词表一致性限制**。
- **M14 在线白盒蒸馏（OPD / Token-level KL）**：要求教师与学生共享同一词表。若为了强接 Qwen3（151,936 词表）而套用大词表，64M 模型仅 Embedding 一层就需要 `151,936 × 768 = 116.7M` 参数（比整个模型还大且大量外语词训不熟）。
- **结论**：M1 坚持自训紧凑小词表（对比 **`6400 / 8192 / 16384`** 三档）；M14 采用 **MiniMind 同款「同词表家族蒸馏」**（如 64M 满级模型蒸馏 15M/26M 学生，或同词表更大模型蒸馏 64M）。

### 1.3 预切分与无损底线
- **强制单数字切分（Digit Splitting）**：在预切分正则中强制将阿拉伯数字逐位切开（如 `2026` → `2, 0, 2, 6`），对齐 Qwen / TinyBrain，防止 BPE 把随机几位数字合成块，为后续 M12（GRPO 算术推理）与 M13（工具计算）打好数位对齐基础。
- **零破坏性归一化**：`normalizer = None`、`add_prefix_space = False`，严格保留大小写、全半角标点、连续空格与 Python 缩进，确保全量字符 100% 无损往返。

### 1.4 全周期 Special Tokens 协议（一次定死，ID `0 ~ 11`）

| Token ID | 符号 | 用途 | 启用里程碑 |
| :---: | :--- | :--- | :---: |
| `0` | `<|endoftext|>` | 文档分隔符 / EOS / PAD | M1 / M6 |
| `1` | `<|im_start|>` | ChatML 对话角色块起始 | M7 |
| `2` | `<|im_end|>` | ChatML 对话角色块结束（助手停止符） | M7 |
| `3` | `<think>` | 思考模式推理块起始 | M10 / M12 |
| `4` | `</think>` | 思考模式推理块结束 | M10 / M12 |
| `5` | `<tool_call>` | Agent 工具调用起始 | M10 / M13 |
| `6` | `</tool_call>` | Agent 工具调用结束 | M10 / M13 |
| `7` | `<tool_response>` | 外部工具返回观测起始（用于 Observation Masking） | M13 |
| `8` | `</tool_response>` | 外部工具返回观测结束 | M13 |
| `9` | `<|reserved_0|>` | 预留扩展位 0 | 备用 |
| `10` | `<|reserved_1|>` | 预留扩展位 1 | 备用 |
| `11` | `<|reserved_2|>` | 预留扩展位 2 | 备用 |

---

## Step 2：数据源选型与等比例微缩拉取方案

### 2.1 五大领域上游数据源清单

| 领域 | 配比 | 首选开源数据集 | 许可 | 选型理由 | 备用源（首选不通/鉴权受限时切换） |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **中文通用文章** | **50%** | `opencsg/Fineweb-Edu-Chinese-V2.2`（`4_5` 最高分档） | Apache-2.0 | 经教育质量筛选的高信息密度中文正文 | `HuggingFaceFW/fineweb-2`（`cmn_Hans`） |
| **中文百科** | **20%** | `wikimedia/wikipedia`（`20231101.zh`） | CC-BY-SA | 术语规范、覆盖面广，补足常用汉字与实体词 | `lars1234/baidu-baike-dataset` |
| **代码** | **12%** | `openbmb/UltraData-Code`（L2，Python 为主） | Apache-2.0 | 高可读性源码，兼顾缩进、关键字与 JSON 格式 | `HuggingFaceTB/smollm-corpus`（`python-edu`） |
| **英文通用** | **10%** | `openbmb/Ultra-FineWeb`（英文） | Apache-2.0 | 精选高质量英文网页，兼顾对话与技术表达 | `wikimedia/wikipedia`（`20231101.en`） |
| **数学** | **8%** | `HuggingFaceTB/finemath`（`finemath-4plus`） | ODC-By | SmolLM2 验证的高质量小模型数学推导语料 | `AI-MO/NuminaMath-1.5` |

### 2.2 M1 微缩预算与控制变量纪律
- **总净预算（清洗后）**：**50 MB**（本地约 2,000 万字/词量级）。
  - 中文通用文章：**25 MB**（`train` 23.75 MB / `val` 1.25 MB）
  - 中文百科：**10 MB**（`train` 9.50 MB / `val` 0.50 MB）
  - 代码：**6 MB**（`train` 5.70 MB / `val` 0.30 MB）
  - 英文通用：**5 MB**（`train` 4.75 MB / `val` 0.25 MB）
  - 数学：**4 MB**（`train` 3.80 MB / `val` 0.20 MB）
- **三档词表统一吃同一份 `train` 语料（~47.5 MB）**：不按词表大小给不同语料量。理由：① 严格控制变量，确保对比差异只来自 `vocab_size`；② 47.5 MB 对 `6400 / 8192 / 16384` 三档均已远超词频收敛门槛。
- **配方配置化（面向 M6 无缝放大）**：上述源与配比写入 `configs/data/pretrain_mix.yaml`；M6 上 Colab 正式预训练时只需调大总预算（如 `2 GB+`），上游源、配比、清洗逻辑保持零漂移。

### 2.3 拉取防坑机制
1. **先探活再拉取**：执行前对 5 个上游源做极轻量首行探活（测连通性、是否需鉴权、真实字段名如 `text`/`content`），不通即切备用源并记录原因。
2. **流式截断，绝不整库下载**：通过 `datasets(..., streaming=True)` 或单分片按需读取，读满目标净预算（按约 `1.3×` 留清洗余量）立即停止，落地到 `data/raw/<source>.jsonl`（被 `.gitignore` 忽略）。
3. **防排序偏科**：对流式数据统一做固定种子蓄水池打乱（`shuffle(seed=42, buffer_size=10_000)`）或跨分片均匀抽样，避免维基百科等按标题排序的数据集只抽到同一首字母词条。

---

## Step 3：分类型数据清洗与两桶防泄露切分

### 3.1 分类型差异化清洗规范
清洗函数抽离到 `src/llm_lab/data/clean.py`，M1 与 M6 严格共用同一套代码：

| 作用域 | 具体规则 | 设计目的 |
| :--- | :--- | :--- |
| **全局通用** | ① `\r\n → \n`<br>② 剔除零宽字符、不可见控制符、乱码替换符 ``<br>③ 过滤过短残片（中文 < 100 字 / 英文 < 200 字符 / 代码 < 80 字符）<br>④ 剔除极端复读文本（重复行占比过高或 `zlib` 压缩比异常低）<br>⑤ **文档级精确去重**（正文规范化后 SHA-256 指纹） | 去乱码、去空壳、去复读机与跨源重复，防止垃圾串霸占词表 |
| **中文通用 & 百科（`zh`）** | ① HTML 实体解码与残留标签剥离<br>② 剔除常见网页外壳短行（“上一篇/点击查看/版权声明/扫码关注”等）<br>③ 维基词条在文末“参考文献/外部链接/分类”处截断<br>④ 过滤明显广告/博彩关键词，连续 ≥ 3 空行压为 2 行<br>⑤ 过滤通过后使用 OpenCC `t2s` 统一繁转简，按简体正文计算去重指纹 | 清除网页模板噪声，减少简繁异体重复占用词表 |
| **英文通用（`en`）** | ① HTML 实体解码与标签剥离<br>② 规整段内异常多空格与多余空行 | 保持自然英文段落规范 |
| **数学（`math`）** | ① 仅执行通用去乱码、长度过滤与去重<br>② **原样保留 LaTeX 公式、反斜杠、数学符号与数字** | 保护数学表达式完整性 |
| **代码（`code`）** | ① **绝对保真**：绝不合并行首空格/Tab、绝不动标点与数字<br>② 剔除单行 > 1000 字符的压缩混淆代码（minified JS/JSON） | 保护 Python 缩进与结构；避开压缩丑化代码污染词表 |

### 3.2 两桶防泄露分层切分（`train` vs 永久 `val`）
- **为什么是两桶而不是三桶**：评测词表仅在留出集上做只读压缩率统计，不反传更新任何参数。`val` 集一桶两用（既做 M1 词表分领域 Eval，又做后续 M4/M5/M6/M8 的跨版本 BPB 验证集），口径最统一且零泄露。
- **确定性分层哈希切分**：在每个领域内部，对去重后的文档计算固定哈希值 `int(sha256(doc_fingerprint)[:8], 16) % 100`：
  - `< 5` → 落入 **`data/clean/val.jsonl`**（5%，~2.5 MB，**永久冻结，永不参与词表与模型训练**）
  - `>= 5` → 落入 **`data/clean/train.jsonl`**（95%，~47.5 MB）
  - **优点**：完全可复现，且未来 M6 扩容数据时，同一篇旧文档的哈希不变，绝不会从 `val` 串进 `train`。

### 3.3 停靠点 1 验收交付物
执行完 Step 2 + Step 3 后停下汇报：
1. 5 个上游源探活与实际采用源清单；
2. **清洗损耗统计表**（每源：原始条数/MB → 各类过滤原因剔除数 → 留存 `train`/`val` 条数与 MB）；
3. 五大领域各随机抽 1～2 条清洗后的实际片段，人工确认无误杀正文、代码缩进完好。

---

## Step 4：Eval 评测体系设计（停靠点 2 先审标尺，再训词表）

**核心纪律**：先完成全部 Eval 评测代码、基准字表与边界用例，并汇报确认**评测标尺本身客观公正**后，再去训练词表。

### 4.1 五大评测维度与计算口径

| 维度 | 具体指标 | 计算口径与判定方向 |
| :--- | :--- | :--- |
| **1. 分领域压缩效率** | `Bytes / Token`（5 领域各自单算 + 总体加权）<br>`汉字 / Token`（中文通用 & 中文百科单算） | `UTF-8 总字节数 / 总 Token 数`（↑ 越高越好，代表序列更短、吞吐更高） |
| **2. 汉字覆盖与退化率** | **常用 3,500 汉字单 Token 完整率**<br>**单字节退化率**（`val` 中落入原始字节区间的比例） | 统计现代汉语常用 3,500 汉字里 `len(encode(ch)) == 1` 的占比（↑ 越高越好）；单字节退化率 ↓ 越低越好 |
| **3. 64M 模型空间成本** | **Embedding 参数量（M）与总参数占比** | 按 `base_64m.yaml`（`hidden_size=768`, `tie_word_embeddings=True`）精确计算 $\frac{V \times 768}{\text{Total Params}}$，小模型建议落在 **8%～18%** 甜点区间 |
| **4. 词表利用率（死词风险）** | **`val` 集命中率 & `train` 长尾低频占比** | 统计 `val` 中被用到至少 1 次的 Token 占比，以及 `train` 中频次极低（< 5 次）的尾巴占比，防大词表“吃不饱” |
| **5. 正确性硬红线（全绿必过）** | ① **100% 无损往返**：`decode(encode(x)) == x`<br>② **数字单数位**：`encode("2026")` 严格 4 Token<br>③ **Special Token 零拆分**：每个控制符严格单一固定 ID<br>④ **代码缩进保真**：4/8 空格与 `\t` 无损往返 | 在全量 `val.jsonl` + **30 条固定边界压力用例**上 0 失败 |

### 4.2 固定边界压力用例分类（30 条，写入 `src/llm_lab/tokenizer/eval.py`）
- **生僻字与繁体**：如 `龘靐爨鬱`、港台繁体句子；
- **多字节 Emoji 与混合符号**：如 `🚀👨‍👩‍👧‍👦✨`、数学 Unicode `∑∫≠≤π`；
- **数字与算术**：长串数字 `20261223`、小数 `3.1415926`、负号与运算式 `1234 + 5678 = 6912`；
- **代码缩进与转义**：Python 多层 4 空格缩进、Tab、空行、正则字符串、JSON 嵌套；
- **Special Tokens 全套嵌套**：含 `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>...</think><tool_call>...</tool_call><tool_response>...</tool_response>...<|im_end|><|endoftext|>`；
- **极端空白**：空字符串 `""`、纯空格 `"    "`、纯换行 `"\n\n\n"`。

### 4.3 肉眼切词抽检（定性手感对照）
在最终报告中固定打印 4 条典型例句在三套词表下用 `|` 分隔的可视化切分结果：
1. 现代中文常识句；
2. Python 含 4 空格缩进函数片段；
3. 含 LaTeX 与多位数字的数学题；
4. 含 Emoji 与 `<think>` 标签的对话片段。

### 4.4 停靠点 2 验收交付物
完成 Eval 模块与单元测试框架编写后停下汇报：
- 展示 `eval.py` 的完整指标口径、常用 3,500 汉字来源、30 条边界用例清单以及报告输出格式模板；
- 确认标尺无盲区、无偏颇后，进入运行阶段 3。

---

## Step 5：三档词表受控训练（运行阶段 3 · 前半段）

### 5.1 统一分词器配置（`src/llm_lab/tokenizer/bpe.py`）
- **底层实现**：Hugging Face `tokenizers`（`models.BPE()`）
- **Normalizer**：`None`
- **Pre-tokenizer**：两段式 `Sequence`
  1. `Split(pattern=REGEX_PATTERN, behavior="isolated")`：隔离单数字 `\p{N}`、英文词与缩写、汉字/标点、空白与换行；
  2. `ByteLevel(add_prefix_space=False, use_regex=False)`
- **Decoder**：`decoders.ByteLevel()`
- **Trainer**：`BpeTrainer(vocab_size=V, initial_alphabet=ByteLevel.alphabet(), special_tokens=SPECIAL_TOKENS)`
- **受控实验**：严格复用同一份 `data/clean/train.jsonl`，训练：
  - `outputs/m1_tokenizers/bpe_6400/`
  - `outputs/m1_tokenizers/bpe_8192/`
  - `outputs/m1_tokenizers/bpe_16384/`

### 5.2 停靠点 3（前半段）最终决策汇报
三套词表训练完成并跑完 Step 4 的全套 Eval 后，向你提交**最终对比决策报告**（含 5 大维度汇总表 + 4 条肉眼切词抽检 + 综合权衡建议），**等你拍板最终选用的 `vocab_size`**。

---

## Step 6：定稿冻结、二进制 `.bin` 打包与 M1 通关（运行阶段 3 · 后半段）

待你拍板最终 `vocab_size` 后执行收尾：

1. **冻结正式词表与模型配置**：
   - 将中选词表固化到 `outputs/tokenizer/`（含 `tokenizer.json` 与 `tokenizer_config.json`）；
   - 更新 [configs/model/base_64m.yaml](../../configs/model/base_64m.yaml) 与 [configs/model/tiny_15m.yaml](../../configs/model/tiny_15m.yaml) 的 `vocab_size`，核验准确参数量。
2. **打包 `uint16` 二进制数据集**：
   - 编写 `src/llm_lab/data/pack.py` 与 `scripts/prepare_tokens.py`；
   - 每篇文档编码后末尾拼接 `<|endoftext|>`（ID `0`），以 `numpy.uint16` 连续写出：
     - `data/tokens/train.bin` + `data/tokens/train.meta.json`（总 Token 数、文档数、各领域统计、词表 SHA-256 指纹）
     - `data/tokens/val.bin` + `data/tokens/val.meta.json`
   - 编写 `src/llm_lab/data/memmap.py`（零拷贝 `numpy.memmap` 按 `seq_len` 切片读取，直接对接 M2 PyTorch `DataLoader`）。
3. **全量单测与文档归档**：
   - 编写并跑绿 `tests/test_m1_tokenizer.py`（覆盖无损往返、单数字切分、Special Token 保护、清洗规则、哈希防泄露、`uint16` 打包与 `memmap` 切片一致性）及原有 `pytest` 全量单测；
   - 将最终对比表格、拍板理由与 Special Tokens 清单归档回 [docs/M1-tokenizer/README.md](./README.md)，M1 正式通关。

---

## 附录：M1 预计代码与产物布局

```text
llm-lab/
├── configs/
│   ├── data/pretrain_mix.yaml          # [入 Git] 5 源地址、配比、M1/M6 预算配方
│   └── model/{tiny_15m,base_64m}.yaml  # [入 Git] Step 6 锁定最终 vocab_size
├── src/llm_lab/
│   ├── data/
│   │   ├── download.py                 # [入 Git] 探活 + 流式按配比拉取
│   │   ├── clean.py                    # [入 Git] 分类型清洗 + 精确去重 + 哈希切分
│   │   ├── pack.py                     # [入 Git] uint16 .bin 编码打包
│   │   └── memmap.py                   # [入 Git] 零拷贝二进制切片 Dataset
│   └── tokenizer/
│       ├── special_tokens.py           # [入 Git] ID 0~11 Special Tokens 单一真源
│       ├── bpe.py                      # [入 Git] 训练 / 保存 / 加载 / 编解码封装
│       └── eval.py                     # [入 Git] 五维评测 + 3500 字表 + 30 边界用例
├── scripts/
│   ├── prepare_data.py                 # [入 Git] 阶段 1 入口：探活 → 拉取 → 清洗 → 切分
│   ├── eval_tokenizers.py              # [入 Git] 阶段 2/3 入口：单套或多套词表评测报告
│   ├── train_tokenizers.py             # [入 Git] 阶段 3 入口：受控训练三档词表
│   └── prepare_tokens.py               # [入 Git] 阶段 3 收尾入口：冻结并打包 .bin
├── tests/
│   └── test_m1_tokenizer.py            # [入 Git] M1 全套自动化单测
├── data/                               # [不入 Git] raw/ · clean/ · tokens/
└── outputs/                            # [不入 Git] m1_tokenizers/ · tokenizer/
```
