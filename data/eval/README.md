# M8 · V1 冻结考卷（1,160 题）

**C-Eval 与 CMMLU 仅限非商业学术研究与学习评测；请保留署名并遵守各源许可。**
C3 请遵守[作者原始声明](https://github.com/nlpdata/c3/blob/master/license.txt)，仅限非商业研究。

| 子卷 | 数据源 | 配置 | Split | 题数 | 原始许可或声明 | 论文 |
|---|---|---|---|---:|---|---|
| C-Eval | [ceval/ceval-exam](https://huggingface.co/datasets/ceval/ceval-exam) | 全部 | val | 300 | CC-BY-NC-SA-4.0 | [论文](https://arxiv.org/abs/2305.08322) |
| CMMLU | [haonan-li/cmmlu](https://huggingface.co/datasets/haonan-li/cmmlu) | 全部 | test | 300 | CC-BY-NC-4.0 | [论文](https://arxiv.org/abs/2306.09212) |
| C3 | [clue/clue](https://huggingface.co/datasets/clue/clue) | c3 | validation | 200 | 仅限非商业研究 | [论文](https://arxiv.org/abs/1904.09679) |
| ARC-Easy | [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc) | ARC-Easy | test | 100 | CC-BY-SA-4.0 | [论文](https://arxiv.org/abs/1803.05457) |
| HellaSwag | [Rowan/hellaswag](https://huggingface.co/datasets/Rowan/hellaswag) | 全部 | validation | 100 | MIT（项目） | [论文](https://arxiv.org/abs/1905.07830) |
| CMATH | [weitianwen/cmath](https://huggingface.co/datasets/weitianwen/cmath) | 全部 | validation | 40 | CC-BY-4.0 | [论文](https://arxiv.org/abs/2306.16636) |

另含 llm-lab 原创中文格式题 80 道与四则算式 40 道，随仓库开放。
公开题经筛选、中文简化、模板化与分层抽样；CMMLU 重叠类别优先归入中国特色。
C3 无子集标记时按多行对话与单段正文区分。HellaSwag 项目许可不替代原始素材授权。

构建：`python scripts/build_eval_suite.py`，固定 seed=42；文件校验值与来源见 `manifest.json`。
离线可传 `--local-raw-dir DIR`，按 ceval、cmmlu、c3、arc_easy、hellaswag、cmath 命名。
支持各卷指定 split 的 JSON 数组、JSONL、Parquet 或分科目录，前两卷也支持官方 ZIP。
