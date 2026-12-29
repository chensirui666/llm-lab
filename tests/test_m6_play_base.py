"""离线验收 M6 续写入口，无需模型权重、分词器或 PyTorch。"""

import subprocess
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
runner = run_path(str(ROOT / "scripts/play_base.py"))
parse_args = runner["parse_args"]
apply_repl_command = runner["apply_repl_command"]
IncrementalTextDecoder = runner["IncrementalTextDecoder"]


def test_defaults():
    args = parse_args([])
    assert args.weights == "outputs/v1_m6_base/best_model.pt"
    assert args.model_config == "configs/model/base_64m.yaml"
    assert args.tokenizer == "outputs/tokenizer/tokenizer.json"
    assert args.device == args.dtype == "auto"
    assert args.prompt is None and args.seed is None
    assert (args.temperature, args.top_k, args.top_p) == (0.8, 50, 0.9)
    assert (args.max_new_tokens, args.repetition_penalty) == (200, 1.15)
    assert args.stop_on_eos is True


def test_cli_overrides_and_switches():
    args = parse_args([
        "--prompt", "    return ", "--weights", "step_0000100.pt", "--model-config", "tiny.yaml",
        "--tokenizer", "tok", "--device", "mps", "--dtype", "bf16", "--max-new-tokens", "1",
        "--top-k", "0", "--top-p", "1", "--temperature", "0", "--repetition-penalty", "0.7",
        "--seed", "0", "--no-stop-on-eos",
    ])
    assert args.prompt == "    return "
    assert (args.weights, args.model_config, args.tokenizer) == ("step_0000100.pt", "tiny.yaml", "tok")
    assert (args.device, args.dtype, args.seed) == ("mps", "bf16", 0)
    assert (args.temperature, args.top_k, args.top_p) == (0, 0, 1)
    assert (args.max_new_tokens, args.repetition_penalty) == (1, 0.7)
    assert args.stop_on_eos is False
    assert parse_args(["--stop-on-eos"]).stop_on_eos is True


@pytest.mark.parametrize(("flag", "command", "bad"), [
    ("--temperature", "/temp", "-0.1"),
    ("--temperature", "/temp", "nan"),
    ("--temperature", "/temp", "inf"),
    ("--top-k", "/topk", "-1"),
    ("--top-k", "/topk", "1.5"),
    ("--top-p", "/topp", "0"),
    ("--top-p", "/topp", "1.01"),
    ("--top-p", "/topp", "nan"),
    ("--repetition-penalty", "/rep", "0"),
    ("--repetition-penalty", "/rep", "-2"),
    ("--repetition-penalty", "/rep", "inf"),
    ("--max-new-tokens", "/len", "0"),
    ("--max-new-tokens", "/len", "-1"),
    ("--max-new-tokens", "/len", "abc"),
])
def test_bad_parameters_rejected_by_cli_and_repl(flag, command, bad, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args([flag, bad])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err
    args = parse_args([])
    quit_requested, message = apply_repl_command(f"{command} {bad}", args)
    assert not quit_requested and "无效" in message
    assert args == parse_args([])


def test_repl_commands_and_status():
    args = parse_args([])
    for command, field, expected in [
        ("/temp 0", "temperature", 0),
        ("/topk 0", "top_k", 0),
        ("/topp 0.7", "top_p", 0.7),
        ("/rep 1", "repetition_penalty", 1),
        ("/len 42", "max_new_tokens", 42),
        ("/eos on", "stop_on_eos", True),
        ("/eos off", "stop_on_eos", False),
    ]:
        done, message = apply_repl_command(command, args)
        assert not done and message
        assert getattr(args, field) == expected
    done, status = apply_repl_command("/status", args)
    assert not done
    for text in ("temperature=0", "top_k=0", "top_p=0.7", "repetition_penalty=1",
                 "max_new_tokens=42", "eos=off"):
        assert text in status
    done, help_text = apply_repl_command("/help", args)
    assert not done
    for cmd in ("/temp", "/topk", "/topp", "/rep", "/len", "/eos", "/status", "/quit", "/exit"):
        assert cmd in help_text
    for cmd in ("/quit", "/exit"):
        assert apply_repl_command(cmd, args)[0]


def test_unknown_and_malformed_commands_leave_settings_unchanged():
    args = parse_args([])
    done, message = apply_repl_command("/unknown", args)
    assert not done and "未知" in message and "/help" in message
    for cmd in ("/temp", "/topk 3 4", "/eos", "/eos yes", "/quit now"):
        done, message = apply_repl_command(cmd, args)
        assert not done and "用法" in message
    assert args == parse_args([])


class ByteCodec:
    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return bytes(ids).decode("utf-8", errors="replace")


def test_streaming_incomplete_utf8_and_truncated_tail():
    decoder = IncrementalTextDecoder(ByteCodec())
    assert [decoder.push(i) for i in "汉".encode()] == ["", "", "汉"]
    assert "".join(decoder.push(i) for i in "字🙂!".encode()) == "字🙂!"
    assert decoder.push(0xE4) == decoder.push(0xB8) == decoder.flush() == ""
    assert decoder.push(ord("A")) == "A"


def test_streaming_token_with_complete_prefix_and_partial_suffix():
    codec = Mock()
    codec.decode.side_effect = ["A\ufffd", "A中\ufffd", "A中文", "B"]
    decoder = IncrementalTextDecoder(codec)
    assert [decoder.push(i) for i in range(4)] == ["A", "中", "文", "B"]
    codec.decode.assert_called_with([3], skip_special_tokens=False)


def test_missing_weights_report_path_and_flag(tmp_path):
    missing = tmp_path / "missing.pt"
    with pytest.raises(SystemExit) as exc:
        runner["main"](["--weights", str(missing)])
    assert str(missing) in str(exc.value) and "--weights" in str(exc.value)


@pytest.mark.parametrize("mode", ["single", "quit", "eof", "interrupt"])
def test_dispatch_preserves_prompt_and_exits_cleanly(mode, monkeypatch):
    main = runner["main"]
    weight = SimpleNamespace(device="cpu", dtype="fp32")
    model = SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight))
    stream = Mock()
    monkeypatch.setitem(main.__globals__, "_load", lambda args: (model, None, 0))
    monkeypatch.setitem(main.__globals__, "_stream", stream)
    prompt = "    return  "
    ending = {"quit": "/quit", "eof": EOFError, "interrupt": KeyboardInterrupt}
    read = Mock(side_effect=[] if mode == "single" else ["/len 10", prompt, ending[mode]])
    monkeypatch.setattr("builtins.input", read)
    main(["--prompt", prompt] if mode == "single" else [])
    stream.assert_called_once()
    assert stream.call_args.args[-1] == prompt
    if mode == "single":
        read.assert_not_called()
    else:
        assert stream.call_args.args[-2].max_new_tokens == 10
        read.assert_called_with("开头> ")


def test_isolated_import_and_parse_without_torch():
    code = """
import runpy
import sys

class BlockTorch:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "torch":
            raise AssertionError(f"unexpected import: {fullname}")

sys.meta_path.insert(0, BlockTorch())
script = runpy.run_path("scripts/play_base.py")
args = script["parse_args"](["--prompt", "你好"])
assert args.prompt == "你好"
assert not script["apply_repl_command"]("/temp 0", args)[0]
assert args.temperature == 0
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, check=True)
