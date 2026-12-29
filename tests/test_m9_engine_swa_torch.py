"""停靠点 2。CPU 合成语料、完整断点接力、双层验证与离线 SWA。"""

import hashlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from llm_lab.data import MemmapTokenDataset
from llm_lab.model import ModelConfig, ModernLLM
from llm_lab.train import PretrainConfig, compute_wsd_lr, run_pretrain
from llm_lab.train import pretrain as engine
from llm_lab.utils import save_checkpoint, save_model_weights

MODEL = ModelConfig(
    vocab_size=64,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=32,
    max_seq_len=16,
)


@pytest.fixture
def cfg(tmp_path):
    vocab = {"<unk>": 0, **{chr(64 + i): i for i in range(1, MODEL.vocab_size)}}
    tokenizer = tmp_path / "tokenizer.json"
    bpe = {"type": "BPE", "vocab": vocab, "unk_token": "<unk>", "merges": []}
    tokenizer.write_text(json.dumps({"version": "1.0", "model": bpe}))
    rng = np.random.default_rng(78)
    for split, size, bpt in (("train", 57, 2), ("val", 36, 2), ("diag", 28, 8)):
        ids = rng.integers(1, MODEL.vocab_size, size=size, dtype="<u2")
        ids[::5] = 0
        ids.tofile(tmp_path / f"{split}.bin")
        meta = {
            "vocab_size": MODEL.vocab_size,
            "total_tokens": size,
            "bytes_per_token": bpt,
            "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        }
        (tmp_path / f"{split}.meta.json").write_text(json.dumps(meta))
    return PretrainConfig(
        train_bin=tmp_path / "train.bin",
        val_bin=tmp_path / "val.bin",
        val_meta=tmp_path / "val.meta.json",
        tokenizer=tokenizer,
        output_dir=tmp_path / "run",
        device="cpu",
        dtype="fp32",
        seq_len=8,
        reference_eval_seq_len=8,
        micro_batch_size=2,
        grad_accum_steps=3,
        grad_accum_schedule=[1, 2, 3],
        batch_warmup_steps=2,
        max_steps=3,
        save_interval=1,
        keep_last_checkpoints=1,
        eval_interval=2,
        sample_tokens=1,
        save_weights_dtype="fp32",
        document_masking=True,
        z_loss_weight=0.01,
        lr_schedule="wsd",
        warmup_steps=0,
        wsd_decay_steps="all",
    )


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _rows(cfg):
    return [
        json.loads(line) for line in (cfg.output_dir / "metrics.jsonl").read_text().splitlines()
    ]


def _assert_close(left, right):
    assert left.keys() == right.keys()
    for name, value in left.items():
        assert (value - right[name]).abs().max().item() < 1e-6, name


def test_full_recipe_resume_and_dynamic_accounting(cfg, tmp_path, monkeypatch):
    # 第 11 步进入满载，第 13 步进入退火，7 个窗口使微批跨越 epoch。
    cfg = replace(
        cfg,
        max_steps=20,
        warmup_steps=3,
        batch_warmup_steps=10,
        wsd_decay_steps=8,
        save_interval=10,
        eval_interval=10,
    )
    model = replace(MODEL, dropout=0.15)
    seen = []
    get_item = MemmapTokenDataset.__getitem__

    def record(dataset, idx):
        seen.append(int(idx))
        return get_item(dataset, idx)

    monkeypatch.setattr(MemmapTokenDataset, "__getitem__", record)
    reference = run_pretrain(cfg, model)
    expected = seen.copy()
    seen.clear()
    split = replace(cfg, output_dir=tmp_path / "split")

    def interrupt(*args, **kwargs):
        path = save_checkpoint(*args, **kwargs)
        if path.name == "step_0000010.pt":
            raise InterruptedError("step 10")
        return path

    with monkeypatch.context() as patch:
        patch.setattr(engine, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError, match="step 10"):
            run_pretrain(split, model)
    assert len(seen) == 30
    with (split.output_dir / "metrics.jsonl").open("ab") as stream:
        stream.write(b'{"step":11,"train/loss":-1}\n{"step":99}\n{"step":12,"x":"\xe4')
    resumed = run_pretrain(replace(split, resume="auto"), model)
    assert seen == expected and len(seen) == 90
    for i in range(0, 84, 7):
        assert sorted(seen[i : i + 7]) == list(range(7))
    assert resumed["resolved_doc_mask_backend"] == "sdpa_4d"
    rows = _rows(split)
    assert [row["step"] for row in rows] == list(range(21))
    valid = offset = 0
    windows = np.fromfile(cfg.train_bin, dtype="<u2")[:-1].reshape(-1, 8)
    for step, (row, ref) in enumerate(zip(rows[1:], _rows(cfg)[1:], strict=True), 1):
        accum = 1 if step <= 5 else 2 if step <= 10 else 3
        batch = accum * 2
        n = np.count_nonzero(windows[seen[offset : offset + batch]])
        offset += batch
        valid += n
        assert row["train/grad_accum_steps"] == accum
        assert row["train/global_batch_size"] == batch
        assert row["train/tokens_this_step"] == batch * 8
        assert row["train/valid_targets_this_step"] == n
        assert row["train/valid_targets_seen"] == valid
        assert row["train/tokens_seen"] == row["train/raw_tokens_seen"] == offset * 8
        assert row["train/cumulative_tokens_seen"] == offset * 8
        assert (
            row["train/lr"] == ref["train/lr"] == compute_wsd_lr(step, 20, cfg.lr, cfg.min_lr, 3, 8)
        )
        for key in ("loss", "ce_loss", "z_loss", "max_logit", "logit_z_rms"):
            assert abs(row[f"train/{key}"] - ref[f"train/{key}"]) < 1e-6
        assert row["train/loss"] == row["train/ce_loss"] + row["train/z_loss"]
        assert row["train/z_loss"] == pytest.approx(
            cfg.z_loss_weight * row["train/logit_z_rms"] ** 2
        )
    assert resumed["valid_targets_seen"] == valid
    assert resumed["raw_tokens_seen"] == resumed["cumulative_tokens_seen"] == 720
    left, right = (_load(report["final_checkpoint_path"]) for report in (reference, resumed))
    _assert_close(left["model"], right["model"])
    a, b = left["optimizer"]["state"], right["optimizer"]["state"]
    assert a and a.keys() == b.keys()
    for index, state in a.items():
        assert state["step"].item() == 20
        _assert_close(state, b[index])
    tracker = right["extra"]["spike_tracker"]
    assert tracker["history"] == [r["train/ce_loss"] for r in rows[4:]]


def test_resume_refuses_changed_identity_before_repairing_metrics(cfg):
    run_pretrain(cfg, MODEL)
    log = cfg.output_dir / "metrics.jsonl"
    original = log.read_bytes() + b'{"step":44}\n{"ste'
    log.write_bytes(original)
    for change in ({"seed": 7}, {"grad_accum_schedule": [1, 1, 3]}, {"max_steps": 4}):
        with pytest.raises(ValueError, match="身份"):
            run_pretrain(replace(cfg, resume="auto", **change), MODEL)
        assert log.read_bytes() == original
    # 字节数相同，末尾 Token 改动仍须被摘要捕获。
    data = cfg.train_bin.read_bytes()
    cfg.train_bin.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="身份"):
        run_pretrain(replace(cfg, resume="auto"), MODEL)
    assert log.read_bytes() == original


def test_dynamic_epochs_and_wsd_recheck(cfg):
    # 7 × 3 窗可完成 2 + 4 + 6 + 6 个样本，余下 3 个不够下一步。
    cfg = replace(cfg, epochs=3, max_steps=0)
    with pytest.raises(ValueError, match="warmup|退火|decay"):
        run_pretrain(replace(cfg, warmup_steps=2, wsd_decay_steps=3), MODEL)
    result = run_pretrain(cfg, MODEL)
    assert result["total_steps"] == 4 and result["raw_tokens_seen"] == 18 * 8


def test_step_normalization_handles_empty_and_unequal_micro_batches(cfg, tmp_path, monkeypatch):
    # 三个微批各有 0、2、8 个有效预测，直接对照单次整批反传的所有参数梯度。
    np.array([0] * 8 + [0] * 6 + list(range(1, 12)), dtype="<u2").tofile(cfg.train_bin)
    cfg = replace(
        cfg, micro_batch_size=1, max_steps=1, batch_warmup_steps=0, grad_accum_schedule=None
    )
    full = replace(cfg, output_dir=tmp_path / "full", micro_batch_size=3, grad_accum_steps=1)
    grads = []
    clip = torch.nn.utils.clip_grad_norm_

    def record(params, *args, **kwargs):
        params = list(params)
        grads.append([p.grad.detach().clone() for p in params])
        return clip(params, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", record)
    for plan in (cfg, full):
        run_pretrain(plan, MODEL)
    assert len(grads) == 2
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    row, ref = _rows(cfg)[1], _rows(full)[1]
    assert row["train/valid_targets_this_step"] == 10
    for key in ("loss", "ce_loss", "z_loss", "max_logit", "logit_z_rms"):
        assert abs(row[f"train/{key}"] - ref[f"train/{key}"]) < 1e-6


def test_empty_step_rejected_before_adamw(cfg, monkeypatch):
    np.zeros(57, dtype="<u2").tofile(cfg.train_bin)
    update = Mock(side_effect=AssertionError("禁止更新"))
    monkeypatch.setattr(torch.optim.AdamW, "step", update)
    with pytest.raises(ValueError, match="当前优化步有效训练目标数为 0，禁止执行参数更新"):
        run_pretrain(cfg, MODEL)
    update.assert_not_called()
    assert [row["step"] for row in _rows(cfg)] == [0]


@pytest.mark.parametrize(
    ("save_dtype", "dtype"), [("fp32", torch.float32), ("bf16", torch.bfloat16)]
)
@pytest.mark.parametrize("weights", [None, [1, 2, 1]])
def test_merge_fp64_accumulation_and_metadata(tmp_path, weights, save_dtype, dtype):
    from llm_lab.train import merge_model_weights

    paths, states = [], []
    # 大数抵消后保留中间的 1，FP32 累加会丢失它。
    for index, value in enumerate((1e8, 1.0, -1e8)):
        state = ModernLLM(MODEL).state_dict()
        state["norm.weight"][0] = value
        states.append(state)
        path = tmp_path / f"source_{index}.pt"
        prefix = ("module._orig_mod.", "_orig_mod.", "")[index]
        wrapped = {prefix + key: tensor for key, tensor in state.items()}
        torch.save({"model": wrapped, "model_config": MODEL.to_dict()}, path)
        paths.append(path)

    output = tmp_path / "swa.pt"
    result = merge_model_weights(paths, output, weights=weights, save_dtype=save_dtype)
    payload = _load(output)
    assert "optimizer" not in payload and payload["model_config"] == MODEL.to_dict()
    meta = payload["extra"]["merge_meta"]
    coefficients = weights or [1, 1, 1]
    assert meta == result["merge_meta"]
    assert meta["save_dtype"] == save_dtype
    assert meta["weights"] == pytest.approx([v / sum(coefficients) for v in coefficients])
    assert meta["sources"] == [
        {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in paths
    ]
    merged = payload["model"]
    assert merged.keys() == states[0].keys()
    assert merged["lm_head.weight"].data_ptr() == merged["embed_tokens.weight"].data_ptr()
    for key, tensor in merged.items():
        reference = sum(s[key].double() * w for s, w in zip(states, coefficients, strict=True))
        expected = (reference / sum(coefficients)).to(dtype)
        assert tensor.dtype == dtype
        assert (tensor.float() - expected.float()).abs().max().item() < 1e-6, key


@pytest.mark.parametrize(
    ("defect", "error"),
    [
        ("tied", "共享权重"),
        ("architecture", "model_config"),
        ("duplicate", "重复键"),
        ("missing", "键集合"),
        ("shape", "形状"),
        ("dtype", "dtype"),
        ("nan", "NaN"),
        ("inf", "Inf"),
        ("integer", "非浮点"),
    ],
)
def test_merge_rejects_bad_source_before_writing(tmp_path, defect, error):
    from llm_lab.train import merge_model_weights

    first = save_model_weights(tmp_path / "first.pt", ModernLLM(MODEL), MODEL)
    other = tmp_path / "other.pt"
    payload = _load(first)
    state = payload["model"]
    if defect == "tied":
        state["lm_head.weight"] = state["lm_head.weight"] + 1
    elif defect == "architecture":
        # 相同形状、不同 RoPE 也不允许合并。
        payload["model_config"]["rope_theta"] *= 2
    elif defect == "duplicate":
        state["module._orig_mod.norm.weight"] = state["norm.weight"]
    elif defect == "missing":
        del state["norm.weight"]
    elif defect == "shape":
        state["norm.weight"] = state["norm.weight"][:-1]
    elif defect == "dtype":
        state["norm.weight"] = state["norm.weight"].half()
    elif defect == "integer":
        state["counter"] = torch.tensor(1)
        torch.save(payload, first)
        state["counter"] = torch.tensor(2)
    else:
        state["norm.weight"][0] = float(defect)
    torch.save(payload, other)
    output = tmp_path / "swa.pt"
    with pytest.raises(ValueError, match=error):
        merge_model_weights([first, other], output, weights=[1, 0])
    assert not output.exists()


@pytest.mark.parametrize("weights", [[1], [0, 0], [1, -1], [1, math.nan], [1, math.inf], [True, 1]])
def test_merge_rejects_invalid_weights(tmp_path, weights):
    from llm_lab.train import merge_model_weights

    first = save_model_weights(tmp_path / "first.pt", ModernLLM(MODEL), MODEL)
    with pytest.raises(ValueError, match="weights"):
        merge_model_weights([first, first], tmp_path / "bad.pt", weights=weights)


@torch.no_grad()
def test_merge_cli_and_hf_logits(cfg, tmp_path):
    from runpy import run_path

    from transformers import Qwen3ForCausalLM

    cli = run_path(str(Path(__file__).resolve().parents[1] / "scripts/merge_weights.py"))
    paths = [
        str(save_model_weights(tmp_path / f"source_{i}.pt", ModernLLM(MODEL), MODEL))
        for i in range(2)
    ]
    output, export = tmp_path / "merged.pt", tmp_path / "hf"
    tokenizer_config = tmp_path / "tokenizer_config.json"
    tokenizer_config.write_text("{}")
    assert cli["parse_args"]([*paths, "--output", str(output)]).inputs == paths
    cli["main"](
        [
            "--inputs",
            *paths,
            "--output",
            str(output),
            "--weights",
            "1",
            "2",
            "--save-dtype",
            "fp32",
            "--export-hf",
            str(export),
            "--tokenizer",
            str(cfg.tokenizer),
        ]
    )
    for path in (Path(cfg.tokenizer), tokenizer_config):
        assert (export / path.name).read_bytes() == path.read_bytes()
    native = ModernLLM(MODEL).eval()
    native.load_state_dict(_load(output)["model"], strict=True)
    hf = Qwen3ForCausalLM.from_pretrained(export, local_files_only=True).eval()
    tokens = torch.arange(16).reshape(2, 8)
    diff = native(tokens).logits - hf(input_ids=tokens, use_cache=False).logits
    assert diff.abs().max().item() < 1e-5


def test_init_from_inherits_only_model_optimizer_and_cumulative_tokens(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(
        engine.RuntimeEnv,
        "create_grad_scaler",
        lambda self: torch.amp.GradScaler("cpu", init_scale=128),
    )
    report = run_pretrain(cfg, MODEL)
    parent = Path(report["final_checkpoint_path"])
    source = _load(parent)
    assert source["scaler"]["scale"] == 128
    monkeypatch.setattr(
        engine.RuntimeEnv,
        "create_grad_scaler",
        lambda self: torch.amp.GradScaler("cpu", init_scale=32),
    )
    # 放入易识别的历史值，避免把“没重置”误判为通过。
    source["extra"].update(
        cumulative_tokens_seen=1234,
        best_val_step=37,
        best_val_bpb=0.0,
        scaler_skips=4,
        consecutive_scaler_skips=2,
        swanlab_run_id="previous-swanlab",
        wandb_run_id="previous-wandb",
    )
    source["extra"]["spike_tracker"].update(
        spikes=[{"step": 3, "loss": 100.0}],
        spike_count=1,
    )
    torch.save(source, parent)
    before = {p: p.read_bytes() for p in cfg.output_dir.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="output_dir"):
        run_pretrain(replace(cfg, init_from=parent), MODEL)
    child = replace(
        cfg,
        output_dir=tmp_path / "child",
        init_from=parent,
        max_steps=1,
        seed=1337,
        weight_decay=0.37,
        betas=(0.82, 0.98),
        eps=1e-6,
        min_lr=0.0003,
        use_swanlab=True,
        use_wandb=True,
    )
    services = {"swanlab": Mock(), "wandb": Mock()}
    for name, sdk in services.items():
        sdk.init.return_value.id = f"new-{name}"
        monkeypatch.setitem(sys.modules, name, sdk)
    seen = []
    get_item = MemmapTokenDataset.__getitem__

    def record(dataset, idx):
        seen.append(int(idx))
        return get_item(dataset, idx)

    monkeypatch.setattr(MemmapTokenDataset, "__getitem__", record)
    step = torch.optim.AdamW.step

    def inspect_first_update(optimizer, *args, **kwargs):
        assert torch.initial_seed() == child.seed
        state = optimizer.state_dict()["state"]
        assert state.keys() == source["optimizer"]["state"].keys()
        for i, value in state.items():
            _assert_close(value, source["optimizer"]["state"][i])
        for i, group in enumerate(optimizer.param_groups):
            assert group["weight_decay"] == (child.weight_decay if i == 0 else 0.0)
            assert group["betas"] == child.betas and group["eps"] == child.eps
            assert group["lr"] == child.min_lr
            for name, param in zip(group["param_names"], group["params"], strict=True):
                assert torch.equal(param, source["model"][name])
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", inspect_first_update)
    result = run_pretrain(child, MODEL)
    assert seen == np.random.default_rng(child.seed).permutation(7)[:2].tolist()
    assert {p: p.read_bytes() for p in cfg.output_dir.rglob("*") if p.is_file()} == before
    for name, sdk in services.items():
        assert "id" not in sdk.init.call_args.kwargs
        assert result[f"{name}_run_id"] == f"new-{name}"
    payload = _load(result["final_checkpoint_path"])
    assert payload["step"] == 1 and payload["tokens_seen"] == 16
    assert payload["scaler"]["scale"] == 32 and payload["scaler"]["_growth_tracker"] == 1
    assert {s["step"].item() for s in payload["optimizer"]["state"].values()} == {4}
    extra = payload["extra"]
    rows = _rows(child)
    assert [r["step"] for r in rows] == [0, 1]
    assert extra["raw_tokens_seen"] == result["raw_tokens_seen"] == 16
    assert extra["valid_targets_seen"] == rows[1]["train/valid_targets_this_step"]
    assert extra["cumulative_tokens_seen"] == result["cumulative_tokens_seen"] == 1250
    assert extra["scaler_skips"] == extra["consecutive_scaler_skips"] == 0
    assert result["best_val_bpb"] == min(r["val/bpb"] for r in rows) > 0
    assert result["best_val_step"] in (0, 1) and result["spike_count"] == 0
    assert extra["spike_tracker"]["history"] == [rows[1]["train/ce_loss"]]
    # 本阶段已有末步断点时，无须再次读取母断点或重跑任何优化步。
    restored = run_pretrain(replace(child, resume="auto", init_from=tmp_path / "absent.pt"), MODEL)
    assert restored["cumulative_tokens_seen"] == 1250 and _rows(child) == rows
    for name, sdk in services.items():
        assert sdk.init.call_args.kwargs["id"] == f"new-{name}"


def test_init_from_light_weights_requires_explicit_cold_start(cfg, tmp_path):
    path = save_model_weights(tmp_path / "light.pt", ModernLLM(MODEL), MODEL)
    cfg = replace(cfg, init_from=path, max_steps=1)
    with pytest.raises(ValueError, match="断点缺少 optimizer 状态，无法继承优化器动量"):
        run_pretrain(cfg, MODEL)
    result = run_pretrain(replace(cfg, init_optimizer=False), MODEL)
    assert result["cumulative_tokens_seen"] == 16
    assert {
        s["step"].item()
        for s in _load(result["final_checkpoint_path"])["optimizer"]["state"].values()
    } == {1}


def test_diag_uses_own_bpt_and_only_full_primary_selects_best(cfg, tmp_path, monkeypatch):
    cfg = replace(
        cfg,
        diag_val_bin=tmp_path / "diag.bin",
        diag_val_meta=tmp_path / "diag.meta.json",
        eval_interval=1,
        eval_batches=1,
    )
    evaluate = engine.evaluate_val_loss
    primary = iter([3.0, 0.1, 0.2, 4.0])
    diagnostic = iter([2.0, 1.5, 1.0, 0.5])

    def controlled(model, runtime, path, *args):
        result = evaluate(model, runtime, path, *args)
        result["val_loss"] = next(diagnostic if path == cfg.diag_val_bin else primary)
        return result

    monkeypatch.setattr(engine, "evaluate_val_loss", controlled)
    report = run_pretrain(cfg, MODEL)
    rows = _rows(cfg)
    assert [r["val/full"] for r in rows] == [1, 0, 0, 1]
    assert [r["diag_val/full"] for r in rows] == [1, 0, 0, 1]
    assert [r["diag_val/targets"] for r in rows] == [27, 16, 16, 27]
    for row in rows:
        assert row["diag_val/bpb"] == pytest.approx(row["diag_val/loss"] / (8 * math.log(2)))
        assert row["val/bpb"] == pytest.approx(row["val/loss"] / (2 * math.log(2)))
    assert report["final_diag_val_loss"] == 0.5
    assert report["final_diag_val_bpb"] == rows[-1]["diag_val/bpb"]
    assert report["best_val_step"] == 0 and report["best_val_bpb"] == rows[0]["val/bpb"]
    assert _load(cfg.output_dir / "best_model.pt")["extra"]["step"] == 0


@pytest.mark.parametrize("key", ["total_tokens", "vocab_size", "tokenizer_sha256"])
def test_diag_rejects_invalid_metadata(cfg, tmp_path, key):
    path = tmp_path / "diag.meta.json"
    meta = json.loads(path.read_text())
    meta[key] = 123
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=key):
        run_pretrain(replace(cfg, diag_val_bin=tmp_path / "diag.bin", diag_val_meta=path), MODEL)


def test_milestone_and_swa_are_independent_from_retention(cfg):
    cfg = replace(
        cfg,
        milestone_tokens=24,
        swa_save_count=2,
        swa_start_fraction=0.6,
        save_weights_dtype="bf16",
    )
    summary = run_pretrain(cfg, MODEL)
    mile = Path(summary["milestone_checkpoint"])
    assert mile == cfg.output_dir / "milestone_1b.pt"
    original = mile.read_bytes()
    saved = _load(mile)
    assert saved["step"] == 2 and saved["tokens_seen"] == 48 and saved["optimizer"]["state"]
    assert saved["extra"]["milestone_saved"]
    final = _load(summary["final_checkpoint_path"])
    assert final["extra"]["milestone_saved"] and final["model_config"] == MODEL.to_dict()
    assert list((cfg.output_dir / "checkpoints").glob("*.pt")) == [
        Path(summary["final_checkpoint_path"])
    ]
    paths = list(map(Path, summary["swa_checkpoints"]))
    assert paths == [cfg.output_dir / "swa_ckpts" / f"swa_step_{s:07d}.pt" for s in (2, 3)]
    for path, payload in zip(paths, (saved, final), strict=True):
        snapshot = _load(path)
        assert "optimizer" not in snapshot
        assert snapshot["extra"]["swa_run_identity"] == final["extra"]["swa_run_identity"]
        assert all(t.dtype == torch.float32 for t in snapshot["model"].values())
        _assert_close(snapshot["model"], payload["model"])
    resume = replace(cfg, resume="auto")
    run_pretrain(resume, MODEL)
    assert mile.read_bytes() == original
    log = cfg.output_dir / "metrics.jsonl"
    before = log.read_bytes() + b'{"step":4}\n'
    log.write_bytes(before)
    snapshot = _load(paths[0])
    snapshot["extra"]["step"] = 1
    rogue = paths[0].with_name("swa_step_0000001.pt")
    torch.save(snapshot, rogue)
    with pytest.raises(ValueError, match="SWA"):
        run_pretrain(resume, MODEL)
    rogue.unlink()
    snapshot = _load(paths[0])
    snapshot["extra"]["swa_run_identity"] = "other"
    torch.save(snapshot, paths[0])
    with pytest.raises(ValueError, match="SWA"):
        run_pretrain(resume, MODEL)
    assert log.read_bytes() == before


def test_flex_probe_rejected_and_auto_on_cpu(cfg, monkeypatch):
    probe = Mock(return_value=(False, "CPU 不支持"))
    monkeypatch.setattr(engine, "probe_flex_attention_support", probe)
    with pytest.raises(RuntimeError, match="FlexAttention"):
        run_pretrain(replace(cfg, doc_mask_backend="flex"), MODEL)
    probe.assert_called_once()
    assert not (cfg.output_dir / "metrics.jsonl").exists()
    probe.reset_mock()
    result = run_pretrain(replace(cfg, max_steps=1, doc_mask_backend="auto"), MODEL)
    assert result["resolved_doc_mask_backend"] == "sdpa_4d"
    probe.assert_not_called()


@pytest.mark.parametrize("extension", ["yaml", "json"])
def test_legacy_resume_uses_snapshot_before_metrics(cfg, extension):
    import yaml

    cfg = replace(
        cfg,
        document_masking=False,
        z_loss_weight=0.0,
        lr_schedule="cosine",
        wsd_decay_steps=0,
        grad_accum_schedule=None,
        batch_warmup_steps=0,
        max_steps=1,
    )
    result = run_pretrain(cfg, MODEL)
    checkpoint = Path(result["final_checkpoint_path"])
    payload = _load(checkpoint)
    del payload["model_config"], payload["identity"]
    for group in payload["optimizer"]["param_groups"]:
        group.pop("param_names", None)
    for key in (
        "raw_tokens_seen",
        "valid_targets_seen",
        "cumulative_tokens_seen",
        "swa_run_identity",
    ):
        payload["extra"].pop(key, None)
    torch.save(payload, checkpoint)
    # M6 只有 YAML 配方快照，也支持迁移成 JSON 的相同结构。
    for path in cfg.output_dir.glob("config_snapshot.*"):
        path.unlink()
    legacy = cfg.to_dict()
    for key in list(legacy)[list(legacy).index("lr_schedule") :]:
        del legacy[key]
    snapshot = {"train": legacy, "model": MODEL.to_dict(), "total_steps": 1}
    text = json.dumps(snapshot) if extension == "json" else yaml.safe_dump(snapshot)
    (cfg.output_dir / f"config_snapshot.{extension}").write_text(text)
    metrics = cfg.output_dir / "metrics.jsonl"
    before = metrics.read_bytes() + b'{"step":9}\n'
    metrics.write_bytes(before)
    with pytest.raises(ValueError, match="seed"):
        run_pretrain(replace(cfg, seed=9, resume="auto"), MODEL)
    assert metrics.read_bytes() == before
    restored = run_pretrain(replace(cfg, resume="auto"), MODEL)
    assert restored["raw_tokens_seen"] == restored["valid_targets_seen"] == cfg.tokens_per_step
    assert [r["step"] for r in _rows(cfg)] == [0, 1]


def test_invalid_optimizer_or_cold_start_from_full_checkpoint(cfg, tmp_path):
    report = run_pretrain(replace(cfg, max_steps=1), MODEL)
    parent = Path(report["final_checkpoint_path"])
    bad_path = tmp_path / "bad.pt"
    child = replace(cfg, init_from=bad_path, output_dir=tmp_path / "child", max_steps=1)
    for defect in ("none", "order", "names", "shape", "groups"):
        source = _load(parent)
        groups = source["optimizer"]["param_groups"]
        if defect == "none":
            source["optimizer"] = None
        elif defect == "order":
            groups[0]["params"].reverse()
        elif defect == "names":
            groups[0]["param_names"].reverse()
        elif defect == "shape":
            source["optimizer"]["state"][0]["exp_avg"] = torch.zeros(1)
        else:
            groups.pop()
        torch.save(source, bad_path)
        with pytest.raises(ValueError):
            run_pretrain(child, MODEL)
        assert not (child.output_dir / "metrics.jsonl").exists()

    result = run_pretrain(replace(child, init_from=parent, init_optimizer=False), MODEL)
    state = _load(result["final_checkpoint_path"])["optimizer"]["state"]
    assert {s["step"].item() for s in state.values()} == {1}
    assert result["cumulative_tokens_seen"] == 2 * result["raw_tokens_seen"] == 32
