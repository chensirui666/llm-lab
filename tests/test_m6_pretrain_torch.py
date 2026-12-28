"""M6 离线小模型的训练、恢复、异常止损、导出与独立评测。"""

import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml
from torch.nn import functional as F

from llm_lab.data import MemmapTokenDataset
from llm_lab.model import ModelConfig, ModernLLM
from llm_lab.train import PretrainConfig, evaluate_val_loss, run_pretrain
from llm_lab.utils import (
    MetricLogger,
    RuntimeEnv,
    detect_runtime,
    load_checkpoint,
    save_checkpoint,
    save_model_weights,
    unwrap_model,
)

MODEL = ModelConfig(
    vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
    num_key_value_heads=1, intermediate_size=32, max_seq_len=32,
)


@pytest.fixture
def cfg(tmp_path):
    # 每轮 6 个完整 batch，20 步跨越多轮，验证集留出三个尾部目标。
    rng = np.random.default_rng(321)
    for split, length in (("train", 54 * 8 + 1), ("val", 3 * 8 + 1 + 3)):
        rng.integers(MODEL.vocab_size, size=length, dtype="<u2").tofile(tmp_path / f"{split}.bin")
    meta = {"vocab_size": MODEL.vocab_size, "total_tokens": 28, "bytes_per_token": 2.0}
    (tmp_path / "val.meta.json").write_text(json.dumps(meta))
    symbols = ["<unk>", *"人地清太", *(chr(65 + i) for i in range(MODEL.vocab_size - 5))]
    vocab = {symbol: i for i, symbol in enumerate(symbols)}
    bpe = {"type": "BPE", "vocab": vocab, "unk_token": "<unk>", "merges": []}
    (tmp_path / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": bpe}))
    return PretrainConfig(
        train_bin=str(tmp_path / "train.bin"), val_bin=str(tmp_path / "val.bin"),
        val_meta=str(tmp_path / "val.meta.json"), tokenizer=str(tmp_path / "tokenizer.json"),
        output_dir=str(tmp_path / "run"), device="cpu", dtype="fp32", compile=False,
        seq_len=8, reference_eval_seq_len=4, num_workers=0, micro_batch_size=8,
        grad_accum_steps=1, max_steps=2, warmup_steps=0, eval_interval=10,
        sample_interval=10, sample_tokens=1, save_interval=10, save_weights_dtype="fp32",
        use_swanlab=False, use_wandb=False, export_hf=False,
    )


def _metrics(cfg):
    lines = (Path(cfg.output_dir) / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def _checkpoint(cfg, step):
    return Path(cfg.output_dir) / "checkpoints" / f"step_{step:07d}.pt"


def _compare_states(left, right, tolerance):
    assert left["step"] == right["step"]
    assert left["model"].keys() == right["model"].keys()
    for name, tensor in left["model"].items():
        assert (tensor - right["model"][name]).abs().max().item() < tolerance, name
    a, b = left["optimizer"]["state"], right["optimizer"]["state"]
    assert a and a.keys() == b.keys()
    assert len(a) == len(left["model"]) - 1  # 共享词表只维护一份 Adam 状态。
    for index, state in a.items():
        assert state["step"].item() == b[index]["step"].item() == left["step"]
        for key in ("exp_avg", "exp_avg_sq"):
            assert (state[key] - b[index][key]).abs().max().item() < tolerance, (index, key)


def test_resume_auto_matches_uninterrupted_training(cfg, tmp_path, monkeypatch):
    model_cfg = replace(MODEL, dropout=0.2)
    cfg = replace(cfg, max_steps=20, warmup_steps=3)
    order = []
    get_item = MemmapTokenDataset.__getitem__

    def record(dataset, index):
        order.append(int(index))
        return get_item(dataset, index)

    monkeypatch.setattr(MemmapTokenDataset, "__getitem__", record)
    reference = run_pretrain(cfg, model_cfg)
    expected = order.copy()
    order.clear()
    swanlab, wandb = Mock(), Mock()
    for service, sdk in (("swanlab", swanlab), ("wandb", wandb)):
        sdk.init.return_value.id = f"{service}-42"
        monkeypatch.setitem(sys.modules, service, sdk)
    split = replace(cfg, output_dir=str(tmp_path / "split"), use_swanlab=True, use_wandb=True)

    def interrupt_after_save(*args, **kwargs):
        path = save_checkpoint(*args, **kwargs)
        if path == _checkpoint(split, 10):
            raise InterruptedError("step 10")
        return path

    # 两次都使用同一份 20 步计划，避免改变学习率曲线。
    with monkeypatch.context() as patch:
        patch.setattr("llm_lab.train.pretrain.save_checkpoint", interrupt_after_save)
        with pytest.raises(InterruptedError, match="step 10"):
            run_pretrain(split, model_cfg)
    assert _checkpoint(split, 10).is_file() and len(order) == 10 * cfg.global_batch_size
    snapshot = Path(split.output_dir) / "config_snapshot.yaml"
    original_snapshot = snapshot.read_bytes()
    # 模拟日志比最近的断点多写了一步。恢复后仍需重算第 11 步，不能重复上报。
    logged = _metrics(cfg)[11]
    with (Path(split.output_dir) / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(logged) + "\n")
    resumed = run_pretrain(replace(split, resume="auto"), model_cfg)
    assert snapshot.read_bytes() == original_snapshot
    assert order == expected and len(order) == 20 * cfg.global_batch_size
    for service, sdk in (("swanlab", swanlab), ("wandb", wandb)):
        assert sdk.init.call_count == 2
        assert sdk.init.call_args.kwargs["id"] == f"{service}-42"
        assert sdk.init.call_args.kwargs["resume"] == "allow"
    assert all(call.kwargs["step"] != 11 for call in swanlab.log.call_args_list)
    assert abs(reference["train_loss"] - resumed["train_loss"]) < 1e-6
    _compare_states(
        torch.load(_checkpoint(cfg, 20), weights_only=True),
        torch.load(_checkpoint(split, 20), weights_only=True),
        1e-6,
    )
    rows = _metrics(split)
    assert [row["step"] for row in rows] == list(range(21))
    assert rows[11] == logged
    assert rows[-1]["train/loss"] == resumed["train_loss"]
    for step, row in enumerate(rows[1:], start=1):
        assert row["train/tokens_seen"] == step * cfg.tokens_per_step


def test_gradient_accumulation_matches_full_batch(cfg, tmp_path):
    cfg = replace(cfg, max_steps=1)
    micro = replace(cfg, output_dir=str(tmp_path / "micro"), micro_batch_size=2, grad_accum_steps=4)
    full_result = run_pretrain(cfg, MODEL)
    micro_result = run_pretrain(micro, MODEL)
    assert abs(full_result["train_loss"] - micro_result["train_loss"]) < 1e-6
    _compare_states(
        torch.load(_checkpoint(cfg, 1), weights_only=True),
        torch.load(_checkpoint(micro, 1), weights_only=True),
        1e-5,
    )


def test_wrapped_checkpoint_and_legacy_prefix(tmp_path):
    model = ModernLLM(MODEL)
    wrapped = torch.nn.Module()
    wrapped.module = torch.nn.Module()
    wrapped.module._orig_mod = model
    assert unwrap_model(wrapped) is model
    path = save_checkpoint(tmp_path, 3, wrapped)
    payload = torch.load(path, weights_only=True)
    assert payload["model"].keys() == model.state_dict().keys()
    payload["model"] = wrapped.state_dict()
    torch.save(payload, path)
    restored = ModernLLM(MODEL)
    restored.lm_head.weight = torch.nn.Parameter(restored.lm_head.weight.detach().clone())
    scaler = torch.amp.GradScaler("cpu", init_scale=32.0)
    load_checkpoint(path, restored, scaler=scaler)
    assert scaler.get_scale() == 32.0  # 历史断点不含 scaler
    assert restored.lm_head.weight is restored.embed_tokens.weight
    for key, tensor in model.state_dict().items():
        assert torch.equal(restored.state_dict()[key], tensor)


def test_atomic_light_weights_preserve_ties_and_master_dtype(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    model = ModernLLM(MODEL)
    save_model_weights(path, model, MODEL.to_dict(), dtype=torch.bfloat16)
    payload = torch.load(path, weights_only=True)
    assert payload["model_config"] == MODEL.to_dict() and "optimizer" not in payload
    weights = payload["model"]
    assert weights["lm_head.weight"].data_ptr() == weights["embed_tokens.weight"].data_ptr()
    for name, tensor in model.state_dict().items():
        assert tensor.dtype == torch.float32 and weights[name].dtype == torch.bfloat16
        assert torch.equal(tensor.bfloat16(), weights[name])
    original = path.read_bytes()

    def partial_write(payload, target):
        Path(target).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", partial_write)
    with pytest.raises(OSError, match="disk full"):
        save_model_weights(path, model, MODEL)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(("source", "target"), [(True, False), (False, True), (True, True)])
def test_scaler_resume_between_fp16_and_bf16(tmp_path, source, target):
    model = ModernLLM(MODEL)
    old = torch.amp.GradScaler("cpu", enabled=source, init_scale=128.0)
    path = save_checkpoint(tmp_path, 1, model, scaler=old)
    new = torch.amp.GradScaler("cpu", enabled=target, init_scale=32.0)
    load_checkpoint(path, model, scaler=new)
    assert new.is_enabled() == target
    expected = 128 if source else 32
    assert new.get_scale() == (expected if target else 1)


def test_legacy_swanlab_retries_without_resume(tmp_path, monkeypatch):
    sdk = Mock()
    sdk.init.side_effect = [TypeError("unsupported resume"), SimpleNamespace(id="new")]
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    logger = MetricLogger(tmp_path, "test", use_swanlab=True, swanlab_run_id="previous")
    logger.log(1, {"loss": 1.5})
    logger.close()
    first, retry = sdk.init.call_args_list
    assert first.kwargs == {**retry.kwargs, "id": "previous", "resume": "allow"}
    assert "id" not in retry.kwargs and "resume" not in retry.kwargs
    assert logger.swanlab_run_id == "new"
    sdk.log.assert_called_once_with({"loss": 1.5}, step=1)


def test_nan_loss_stops_before_overwriting_healthy_checkpoint(cfg, monkeypatch):
    cfg = replace(cfg, save_interval=1, max_steps=3)
    forward = ModernLLM.forward
    healthy = _checkpoint(cfg, 1)
    train_calls = 0
    saved_bytes = None

    def inject_nan(model, *args, **kwargs):
        nonlocal train_calls, saved_bytes
        output = forward(model, *args, **kwargs)
        if model.training:
            train_calls += 1
            if train_calls == 2:
                saved_bytes = healthy.read_bytes()
                output.loss = output.loss * float("nan")
        return output

    monkeypatch.setattr(ModernLLM, "forward", inject_nan)
    with pytest.raises(FloatingPointError, match="train_loss"):
        run_pretrain(cfg, MODEL)
    assert train_calls == 2 and healthy.read_bytes() == saved_bytes
    assert list(healthy.parent.glob("*.pt")) == [healthy]
    assert [row["step"] for row in _metrics(cfg)] == [0, 1]


def _inject_overflows(monkeypatch, steps):
    class InjectedScaler(torch.amp.GradScaler):
        calls = 0

        def unscale_(self, optimizer):
            self.calls += 1
            if self.calls in steps:
                optimizer.param_groups[0]["params"][0].grad.fill_(float("inf"))
            return super().unscale_(optimizer)

    scaler = InjectedScaler("cpu", init_scale=128.0)
    monkeypatch.setattr(RuntimeEnv, "create_grad_scaler", lambda self: scaler)
    return scaler


def test_scaler_overflow_skips_one_update_and_recovers(cfg, monkeypatch):
    _inject_overflows(monkeypatch, {1})
    summary = run_pretrain(cfg, MODEL)
    _, skipped, recovered = _metrics(cfg)
    assert skipped["train/scaler_skipped"] == 1 and skipped["train/scaler_scale"] == 64
    assert recovered["train/scaler_skipped"] == 0 and summary["scaler_skips"] == 1
    state = torch.load(_checkpoint(cfg, 2), weights_only=True)["optimizer"]["state"]
    assert {entry["step"].item() for entry in state.values()} == {1}


@pytest.mark.parametrize(("min_scale", "stop_step"), [(100, 3), (1, 4)])
def test_scaler_limits_keep_healthy_checkpoint(cfg, monkeypatch, min_scale, stop_step):
    cfg = replace(
        cfg, max_steps=4, save_interval=2, min_scaler_scale=min_scale,
        max_consecutive_scaler_skips=1,
    )
    scaler = _inject_overflows(monkeypatch, {3, 4})
    with pytest.raises(FloatingPointError, match="GradScaler"):
        run_pretrain(cfg, MODEL)
    assert scaler.calls == stop_step
    healthy = _checkpoint(cfg, 2)
    assert list(healthy.parent.glob("*.pt")) == [healthy]
    state = torch.load(healthy, weights_only=True)
    assert state["step"] == 2 and state["scaler"]["scale"] == 128


@torch.no_grad()
def test_full_val_loss_includes_ragged_tail(cfg):
    model = ModernLLM(MODEL)
    result = evaluate_val_loss(model, detect_runtime("cpu"), cfg.val_bin, 8, 2, eval_batches=0)
    assert model.training and result["full"] and result["val_targets"] == 27
    ids = torch.tensor(np.fromfile(cfg.val_bin, dtype="<u2").astype(np.int64))
    logits = torch.cat([model(x[None]).logits[0] for x in ids[:-1].split(8)])
    expected = F.cross_entropy(logits.double(), ids[1:]).item()
    assert abs(result["val_loss"] - expected) < 1e-6

    # 三个完整窗口中均匀抽两个，只计首尾窗口，不计残余片段。
    sampled = evaluate_val_loss(model, detect_runtime("cpu"), cfg.val_bin, 8, 2, eval_batches=1)
    selected = [*range(8), *range(16, 24)]
    expected = F.cross_entropy(logits[selected].double(), ids[1:][selected]).item()
    assert not sampled["full"] and sampled["val_targets"] == 16
    assert abs(sampled["val_loss"] - expected) < 1e-6
    assert evaluate_val_loss(model, detect_runtime("cpu"), cfg.val_bin, 8, 2, 2) == result


def test_pretrain_export_round_trip(cfg):
    transformers = pytest.importorskip("transformers")
    summary = run_pretrain(replace(cfg, export_hf=True), MODEL)
    out = Path(cfg.output_dir)
    assert json.loads((out / "summary.json").read_text()) == summary
    assert summary["total_steps"] == 2 and summary["tokens_seen"] == 2 * cfg.tokens_per_step
    assert summary["val_targets"] == summary["reference_val_targets"] == 27
    assert math.isfinite(summary["final_val_bpb"]) and math.isfinite(summary["reference_val_bpb"])
    best = torch.load(out / "best_model.pt", weights_only=True)
    assert best["extra"]["step"] == summary["best_val_step"]
    assert best["extra"]["val_bpb"] == summary["best_val_bpb"]
    assert (out / "samples" / "step_2.txt").read_text().strip()
    native = ModernLLM(MODEL).eval()
    native.load_state_dict(torch.load(out / "final_model.pt", weights_only=True)["model"])
    export = out / "hf_export"
    assert (export / "tokenizer.json").read_bytes() == Path(cfg.tokenizer).read_bytes()
    hf = transformers.Qwen3ForCausalLM.from_pretrained(export, local_files_only=True).eval()
    tokens = torch.arange(16).reshape(2, 8)
    with torch.no_grad():
        diff = native(tokens).logits - hf(input_ids=tokens, use_cache=False).logits
    assert diff.abs().max().item() < 1e-5


def test_eval_only_cli_light_weights_and_full_checkpoint(cfg, tmp_path, capsys):
    main = run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_pretrain.py"))["main"]
    model_path = tmp_path / "model.yaml"
    config_path = tmp_path / "train.yaml"
    # 每次只抽一批会漏掉尾片。独立评测应无视这个训练选项并覆盖全部目标。
    cfg = replace(
        cfg, model_config=model_path, micro_batch_size=2, eval_batches=1, save_weights_dtype="bf16"
    )
    run_pretrain(cfg, MODEL)
    capsys.readouterr()
    eval_cfg = replace(cfg, train_bin=tmp_path / "absent.bin")
    config_path.write_text(yaml.safe_dump(eval_cfg.to_dict()))
    out = Path(cfg.output_dir)
    checkpoint = _checkpoint(cfg, cfg.max_steps)
    payload = torch.load(checkpoint, weights_only=True)
    payload["model"] = {f"_orig_mod.{k}": v for k, v in payload["model"].items()}
    torch.save(payload, checkpoint)

    ids = torch.tensor(np.fromfile(cfg.val_bin, dtype="<u2").astype(np.int64))
    argv = ["--config", str(config_path), "--eval-only"]
    for path in (out / "best_model.pt", checkpoint):
        light = path != checkpoint
        payload = torch.load(path, weights_only=True)
        if light:
            assert payload["model"]["lm_head.weight"].dtype == torch.bfloat16
            # 故意给出不同结构，检验轻量权重里的模型配置优先。
            external = replace(MODEL, hidden_size=32, max_seq_len=4)
            model_path.write_text(yaml.safe_dump(external.to_dict()))
            main([*argv, "--eval-samples"])
        else:
            model_path.write_text(yaml.safe_dump(MODEL.to_dict()))
            main([*argv, "--weights", str(path)])
        report = json.loads((out / "eval_report.json").read_text())
        assert json.loads(capsys.readouterr().out) == report
        assert report["weights"] == str(path)
        assert report["step"] == (payload["extra"]["step"] if light else cfg.max_steps)
        assert report["seq_len"] == 8 and report["reference_eval_seq_len"] == 4
        if light:
            assert "地球是太阳系中" in report["samples"] and "top_k=50" in report["samples"]
        else:
            assert "samples" not in report

        model = ModernLLM(MODEL).eval()
        state = {k.removeprefix("_orig_mod."): v for k, v in payload["model"].items()}
        model.load_state_dict(state)
        assert report["num_parameters"] == model.num_parameters()
        with torch.no_grad():
            for prefix, length in (("", 8), ("reference_", 4)):
                logits = torch.cat([model(x[None]).logits[0] for x in ids[:-1].split(length)])
                loss = F.cross_entropy(logits.double(), ids[1:]).item()
                assert report[prefix + "val_targets"] == len(ids) - 1
                assert abs(report[prefix + "val_loss"] - loss) < 1e-6
                assert abs(report[prefix + "val_bpb"] - loss / (2 * math.log(2))) < 1e-6
