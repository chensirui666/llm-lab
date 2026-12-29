"""M7 停靠点 3：离线微型模型的梯度、续训、底座加载、导出和批量对话。"""

import json
import math
from dataclasses import replace
from pathlib import Path
from runpy import run_path
from string import ascii_lowercase, digits

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from llm_lab.chat import ChatFormatter
from llm_lab.model import ModelConfig, ModernLLM
from llm_lab.tokenizer import SPECIAL_TOKENS, load_tokenizer
from llm_lab.train import SFTConfig, load_init_weights, run_sft, run_sft_eval_only
from llm_lab.utils import save_checkpoint, save_model_weights

SYMBOLS = [*SPECIAL_TOKENS, "<unk>", *ascii_lowercase, *digits, *" \n?你好"]
MODEL = ModelConfig(
    vocab_size=len(SYMBOLS),
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=32,
    max_seq_len=128,
)


def _write_dialogues(path, split, answers):
    with path.open("w", encoding="utf-8") as stream:
        for i, answer in enumerate(answers):
            messages = [
                {"role": "user", "content": f"{split}{i}?"},
                {"role": "assistant", "content": answer},
            ]
            stream.write(json.dumps({"messages": messages}) + "\n")


@pytest.fixture
def cfg(tmp_path):
    # 不依赖磁盘上已有的 M1 产物。无合并 BPE 使每个正文字恰为一个 token。
    added = [
        {
            "id": i,
            "content": token,
            "special": True,
            "normalized": False,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
        }
        for i, token in enumerate(SPECIAL_TOKENS)
    ]
    vocab = {symbol: i for i, symbol in enumerate(SYMBOLS)}
    bpe = {"type": "BPE", "vocab": vocab, "unk_token": "<unk>", "merges": []}
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(json.dumps({"version": "1.0", "added_tokens": added, "model": bpe}))
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    _write_dialogues(train, "q", ["a", "b", "cd", "efg", "hijk", "l" * 7, "mn" * 8, "opqr" * 16])
    _write_dialogues(val, "v", ["hi", "你好", "abcd" * 10])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        base = save_model_weights(
            tmp_path / "best_model.pt",
            ModernLLM(MODEL),
            MODEL,
            dtype=torch.bfloat16,
            extra={"step": 999},
        )
    return SFTConfig(
        tokenizer=tokenizer,
        train_jsonl=train,
        val_jsonl=val,
        init_from=base,
        output_dir=tmp_path / "run",
        pretrain_val_bin=None,
        pretrain_val_meta=None,
        device="cpu",
        dtype="fp32",
        fused_adamw=False,
        save_weights_dtype="fp32",
        seq_len=96,
        pad_multiple=8,
        reference_eval_seq_len=32,
        micro_batch_size=2,
        grad_accum_steps=1,
        max_steps=2,
        log_interval=1,
        eval_interval=10,
        eval_batch_size=2,
        save_interval=10,
        sample_interval=100,
        sample_tokens=2,
        export_hf=False,
    )


def _checkpoint(cfg, step):
    return Path(cfg.output_dir) / "checkpoints" / f"step_{step:07d}.pt"


def _compare_updates(left, right, step, tolerance):
    a, b = (torch.load(_checkpoint(c, step), weights_only=True) for c in (left, right))
    assert a["step"] == b["step"] == step
    assert a["model"].keys() == b["model"].keys()
    for name, tensor in a["model"].items():
        other = b["model"][name]
        assert tensor.dtype == other.dtype == torch.float32
        assert (tensor - other).abs().max().item() < tolerance, name
    assert a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
    states, others = a["optimizer"]["state"], b["optimizer"]["state"]
    assert states.keys() == others.keys() and len(states) == len(a["model"]) - 1
    for index, state in states.items():
        assert state["step"].item() == others[index]["step"].item() == step
        for key in ("exp_avg", "exp_avg_sq"):
            error = (state[key] - others[index][key]).abs().max().item()
            assert error < tolerance, (index, key, error)


@torch.no_grad()
def _unbatched_loss(model, tokenizer, path):
    # 逐条前向，不走训练器的组批、padding、损失或加权代码。
    formatter = ChatFormatter(load_tokenizer(tokenizer))
    scores, labels = [], []
    for line in Path(path).read_text().splitlines():
        x, y = formatter.encode_for_sft(json.loads(line)["messages"])
        targets = torch.tensor(y)
        valid = targets != -100
        scores.append(model(torch.tensor([x])).logits[0, valid])
        labels.append(targets[valid])
    targets = torch.cat(labels)
    return F.cross_entropy(torch.cat(scores).double(), targets).item(), targets.numel()


def test_gradient_accumulation_matches_full_batch(cfg, tmp_path):
    # 单步余弦调度直接取 min_lr。确保更新量明显大于容差，减小 Adam 对近零梯度的放大。
    full = replace(
        cfg,
        max_steps=1,
        micro_batch_size=8,
        lr=3e-4,
        min_lr=3e-4,
        eps=1e-6,
    )
    micro = replace(full, output_dir=tmp_path / "micro", micro_batch_size=2, grad_accum_steps=4)
    initial = ModernLLM(MODEL).eval()
    initial.load_state_dict(torch.load(cfg.init_from, weights_only=True)["model"])
    expected, count = _unbatched_loss(initial, cfg.tokenizer, cfg.train_jsonl)
    assert count == 1 + 1 + 2 + 3 + 4 + 7 + 16 + 64 + 8  # 每条还有一个 im_end。
    results = []
    for recipe in (full, micro):
        summary = run_sft(recipe, MODEL)
        assert summary["assistant_tokens_seen"] == count
        log = json.loads((Path(recipe.output_dir) / "metrics.jsonl").read_text().splitlines()[-1])
        assert log["step"] == 1 and log["train/loss"] == summary["train_loss"]
        assert abs(log["train/loss"] - expected) < 1e-6
        results.append(summary["train_loss"])
    assert abs(results[0] - results[1]) < 1e-6
    _compare_updates(full, micro, 1, 1e-5)


def test_resume_auto_matches_uninterrupted_training(cfg, tmp_path, monkeypatch):
    # 每轮 4 步，第 10 步停在轮中。两次均保留完整的 20 步计划和 dropout。
    model_cfg = replace(MODEL, dropout=0.2)
    cfg = replace(cfg, max_steps=20, warmup_steps=3)
    reference = run_sft(cfg, model_cfg)
    split = replace(cfg, output_dir=tmp_path / "split")

    def interrupt_after_save(*args, **kwargs):
        path = save_checkpoint(*args, **kwargs)
        if path == _checkpoint(split, 10):
            raise InterruptedError("step 10")
        return path

    with monkeypatch.context() as patch:
        patch.setattr("llm_lab.train.sft.save_checkpoint", interrupt_after_save)
        with pytest.raises(InterruptedError, match="step 10"):
            run_sft(split, model_cfg)
    assert _checkpoint(split, 10).is_file()

    # 防止从头重跑也得出相同权重，统计恢复后真正执行的更新次数。
    updates = 0
    original_step = torch.optim.AdamW.step

    def count_updates(*args, **kwargs):
        nonlocal updates
        updates += 1
        return original_step(*args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", count_updates)
    resumed = run_sft(replace(split, resume="auto"), model_cfg)
    assert updates == 10
    assert reference["total_steps"] == resumed["total_steps"] == 20
    for key in ("tokens_seen", "assistant_tokens_seen"):
        assert reference[key] == resumed[key] > 0
    assert abs(reference["train_loss"] - resumed["train_loss"]) < 1e-6
    _compare_updates(cfg, split, 20, 1e-6)


@pytest.mark.parametrize("prefix", ["", "_orig_mod.", "module.", "module._orig_mod."])
def test_init_from_bf16_restores_fp32_tied_parameters(cfg, prefix):
    payload = torch.load(cfg.init_from, weights_only=True)
    weights = payload["model"]
    payload["model"] = {prefix + key: tensor for key, tensor in weights.items()}
    torch.save(payload, cfg.init_from)
    model = ModernLLM(MODEL).bfloat16()
    load_init_weights(model, cfg.init_from)
    assert model.lm_head.weight is model.embed_tokens.weight
    for name, tensor in model.state_dict().items():
        assert weights[name].dtype == torch.bfloat16 and tensor.dtype == torch.float32
        assert torch.equal(tensor, weights[name].float()), name


def test_init_from_ignores_pretrain_optimizer_and_position(cfg, tmp_path):
    base = ModernLLM(MODEL)
    optimizer = torch.optim.AdamW(base.parameters(), lr=0.01)
    sum(p.square().sum() for p in base.parameters()).backward()
    optimizer.step()
    checkpoint = save_checkpoint(tmp_path / "m6", 999, base, optimizer, tokens_seen=10**9)
    light = save_model_weights(tmp_path / "light.pt", base, MODEL)
    a = replace(cfg, init_from=checkpoint)
    b = replace(cfg, init_from=light, output_dir=tmp_path / "light")
    first, second = run_sft(a, MODEL), run_sft(b, MODEL)
    assert first["tokens_seen"] == second["tokens_seen"] < 10**9
    _compare_updates(a, b, cfg.max_steps, 1e-6)


def test_eval_only_without_train_data_includes_ragged_tail(cfg, tmp_path):
    model = ModernLLM(MODEL).eval()
    model.load_state_dict(torch.load(cfg.init_from, weights_only=True)["model"])
    expected, count = _unbatched_loss(model, cfg.tokenizer, cfg.val_jsonl)
    report = run_sft_eval_only(replace(cfg, train_jsonl=tmp_path / "missing"), MODEL, cfg.init_from)
    assert report["val_assistant_tokens"] == count == 47
    assert abs(report["val_loss"] - expected) < 1e-6
    assert json.loads((Path(cfg.output_dir) / "eval_report.json").read_text()) == report


def test_training_export_and_chat_round_trip(cfg, tmp_path, capsys):
    transformers = pytest.importorskip("transformers")
    frozen = tmp_path / "val.bin"
    ids = np.random.default_rng(42).integers(MODEL.vocab_size, size=203, dtype="<u2")
    ids.tofile(frozen)
    meta = tmp_path / "val.meta.json"
    meta.write_text(
        json.dumps(
            {
                "vocab_size": MODEL.vocab_size,
                "bytes_per_token": 2.0,
                "total_tokens": len(ids),
            }
        )
    )
    cfg = replace(cfg, export_hf=True, pretrain_val_bin=frozen, pretrain_val_meta=meta)
    summary = run_sft(cfg, MODEL)
    out = Path(cfg.output_dir)
    assert json.loads((out / "summary.json").read_text()) == summary
    assert summary["total_steps"] == 2
    assert summary["tokens_seen"] > summary["assistant_tokens_seen"] > 0
    assert summary["best_val_loss"] <= summary["final_val_loss"]
    best = torch.load(out / "best_model.pt", weights_only=True)
    assert best["extra"]["val_loss"] == summary["best_val_loss"]
    probes = json.loads((out / "samples/step_2.txt").read_text())
    assert len(probes["results"]) == 10
    assert (
        summary["natural_stop_rate"]
        == sum(row["stop_token_id"] == 2 for row in probes["results"]) / 10
    )
    for key in ("bpb", "reference_bpb"):
        before, after, delta = (
            summary[f"{key}_{suffix}"] for suffix in ("before", "after", "delta")
        )
        assert all(isinstance(v, float) and math.isfinite(v) for v in (before, after, delta))
        assert delta == pytest.approx(after - before)

    native = ModernLLM(MODEL).eval()
    native.load_state_dict(torch.load(out / "final_model.pt", weights_only=True)["model"])
    export = out / "hf_export"
    assert (export / "README.md").is_file()
    tokenizer = transformers.AutoTokenizer.from_pretrained(export, local_files_only=True)
    hf = transformers.AutoModelForCausalLM.from_pretrained(export, local_files_only=True).eval()
    assert hf.generation_config.eos_token_id == [2, 0]
    messages = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "q1?"},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    tokens = inputs["input_ids"]
    assert tokens.tolist() == [ChatFormatter(load_tokenizer(cfg.tokenizer)).format_prompt(messages)]
    with torch.no_grad():
        diff = native(tokens).logits - hf(input_ids=tokens, use_cache=False).logits
        assert diff.abs().max().item() < 1e-5
        generated = hf.generate(
            input_ids=tokens, attention_mask=inputs["attention_mask"], max_new_tokens=1
        )
        assert generated.shape == (1, tokens.size(1) + 1)

    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"prompt": "你好"}) + "\n" + json.dumps({"messages": messages}))
    report_path = tmp_path / "chat.json"
    main = run_path(str(Path(__file__).resolve().parents[1] / "scripts/chat.py"))["main"]
    capsys.readouterr()
    main(
        [
            "--model",
            str(out / "best_model.pt"),
            "--tokenizer",
            str(cfg.tokenizer),
            "--device",
            "cpu",
            "--eval-prompts",
            str(prompts),
            "--out",
            str(report_path),
            "--temperature",
            "0",
            "--max-new-tokens",
            "2",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(report_path.read_text())
    rows = report["results"]
    assert len(rows) == 2 and rows[1]["messages"][-3:] == messages
    assert all(isinstance(r["answer"], str) and 1 <= r["generated_tokens"] <= 2 for r in rows)
    assert report["natural_stop_rate"] == sum(r["stop_token_id"] == 2 for r in rows) / len(rows)


def test_nan_loss_preserves_previous_checkpoint(cfg, monkeypatch):
    cfg = replace(cfg, max_steps=3, save_interval=1, keep_last_checkpoints=1)
    forward = ModernLLM.forward
    calls = 0

    def inject_nan(model, *args, **kwargs):
        nonlocal calls
        output = forward(model, *args, **kwargs)
        if model.training:
            calls += 1
            if calls == 2:
                output.logits = output.logits * float("nan")
        return output

    monkeypatch.setattr(ModernLLM, "forward", inject_nan)
    with pytest.raises(FloatingPointError, match="train_loss"):
        run_sft(cfg, MODEL)
    healthy = _checkpoint(cfg, 1)
    assert list(healthy.parent.glob("*.pt")) == [healthy]
    assert torch.load(healthy, weights_only=True)["step"] == 1


def test_scaler_overflow_and_resume_before_first_update(cfg, monkeypatch):
    from llm_lab.utils import RuntimeEnv

    class FirstOverflow(torch.amp.GradScaler):
        def unscale_(self, optimizer):
            optimizer.param_groups[0]["params"][0].grad.fill_(float("inf"))
            return super().unscale_(optimizer)

    cfg = replace(cfg, max_steps=2, save_interval=1, max_consecutive_scaler_skips=1)
    with monkeypatch.context() as patch:
        patch.setattr(
            RuntimeEnv, "create_grad_scaler", lambda self: FirstOverflow("cpu", init_scale=128.0)
        )
        with pytest.raises(FloatingPointError, match="GradScaler"):
            run_sft(cfg, MODEL)
    path = _checkpoint(cfg, 1)
    assert list(path.parent.glob("*.pt")) == [path]
    state = torch.load(path, weights_only=True)
    assert state["scaler"]["scale"] == 64 and not state["optimizer"]["state"]
    monkeypatch.setattr(RuntimeEnv, "create_grad_scaler", lambda self: torch.amp.GradScaler("cpu"))
    result = run_sft(replace(cfg, resume="auto"), MODEL)
    assert result["scaler_skips"] == 1
    restored = torch.load(_checkpoint(cfg, 2), weights_only=True)
    assert restored["scaler"]["scale"] == 64
    assert {s["step"].item() for s in restored["optimizer"]["state"].values()} == {1}
