# 用 lm-eval 横评 HF 导出模型

**V1 追踪训练进步用 M8 冻结卷，V2/V3 对照外部榜单用 lm-eval。** 两套成绩分开记录。横评时对齐榜单的任务版本、示例数和提示模板，保留输出目录中的评测配置。

## 按需安装

在独立虚拟环境安装 [lm-evaluation-harness](https://pypi.org/project/lm-eval/) 的 HF 后端和 IFEval 依赖，无需改仓库依赖。首次运行需联网下载数据集。

```bash
python -m pip install "lm_eval[hf,ifeval]==0.4.13"
```

## 从仓库根目录运行

把路径换成实际的 `hf_export/` 目录，里面应有 `Qwen3ForCausalLM` 权重、配置和分词器。Instruct 的分词器还需带 `chat_template`。以下[命令](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md)沿用各任务默认示例数，Mac 可将 `cuda` 改为 `mps`。

```bash
# Base
lm-eval run --model hf --model_args pretrained=outputs/v1_m6_base/hf_export/ \
  --tasks ceval-valid,cmmlu,hellaswag,piqa,arc_easy,winogrande,gsm8k \
  --device cuda --batch_size 4 --output_path outputs/lm_eval/base/

# Instruct
lm-eval run --model hf --model_args pretrained=outputs/v1_m7_sft/hf_export/ \
  --tasks ceval-valid,cmmlu,hellaswag,piqa,arc_easy,winogrande,gsm8k,ifeval \
  --apply_chat_template --device cuda --batch_size 4 --output_path outputs/lm_eval/instruct/
```

## 怎样读选择题分数

- **lm-eval** 按任务模板判分。[C-Eval](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/ceval/_default_ceval_yaml) 和 [CMMLU](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/cmmlu/_default_template_yaml) 把四个选项写进题干，比较续写 A、B、C、D 四个字母的条件概率。[HellaSwag](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/hellaswag.yaml) 则比较候选续文。
- **M8** 让每个完整选项分别接在题干后，累加其条件对数概率，再除以选项原文的 UTF-8 字节数，取最高分。这样能减轻短答案的优势，也能观察还不擅长选字母的小模型。即使指标都叫 `acc_norm`，也不能把两套分数直接相减。
