# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for matched first-action replay, device selection and local inputs."""

import asyncio
import contextlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from benchmarks.duplex_prefix import run
from benchmarks.duplex_prefix.preflight import check_devices, collect_peaks, select_devices
from benchmarks.duplex_prefix.replay import pcm, wav
from benchmarks.duplex_prefix.results import main as rebuild
from benchmarks.duplex_prefix.run import assets, check_snapshot, configs
from tests.benchmarks.test_duplex_prefix import example

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_config_and_media(tmp_path):
    configs(tmp_path, 4096, 0.92)
    a, b = [yaml.safe_load((tmp_path / f"{arm}.yaml").read_text()) for arm in ["off", "on"]]
    assert a.pop("enable_prefix_caching") is False and b.pop("enable_prefix_caching") is True and a == b
    assert a["stages"][0]["max_model_len"] == 4096
    path = tmp_path / "mono.wav"
    path.write_bytes(wav(bytes([1, 0, 3, 0]) * 8001))
    args = SimpleNamespace(reference=path, alternate=None, question=path)
    data, x, y = assets(args, tmp_path)
    assert data == pcm(path) and len(x) == len(y) and x != y


@pytest.mark.parametrize("longer", ["reference", "alternate"])
def test_assets_reject_silence_after_trimming(tmp_path, longer):
    short = tmp_path / "short.wav"
    long = tmp_path / "long.wav"
    sound = b"\x01\x00" * 160
    short.write_bytes(wav(sound))
    long.write_bytes(wav(bytes(len(sound)) + sound))
    ref, alt = (long, short) if longer == "reference" else (short, long)
    args = SimpleNamespace(question=short, reference=ref, alternate=alt)
    with pytest.raises(ValueError, match=r"long\.wav contains no audio"):
        assets(args, tmp_path)


def test_incomplete_snapshot(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "fc_protocol.py").touch()
    (tmp_path / "model.safetensors").write_bytes(bytes(4096))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"k": "missing.safetensors"}}))
    with pytest.raises(ValueError, match="Missing shard"):
        check_snapshot(tmp_path)


@pytest.mark.parametrize(("ids", "order"), [("0", "off,on"), ("3,1", "on,off")])
def test_full_plan(tmp_path, monkeypatch, ids, order):
    """Use scripted replies and GPU telemetry with the live driver and offline report."""

    out = tmp_path / "out"
    flags = []
    fake = {(r["arm"], r["case"]): r for r in example()}

    @contextlib.contextmanager
    def server(args, arm, env):
        flags.append(arm)
        assert env["VLLM_OMNI_MINICPMO_5_5_SESSION_MODE"] == "thinker"
        assert env["CUDA_VISIBLE_DEVICES"] == ids
        path = args.out / arm
        path.mkdir()
        (path / "peak_device_MiB.txt").write_text("1024")
        (path / "peak_by_rank_MiB.json").write_text(json.dumps({str(i): 1024 - i for i in range(args.tp)}))
        yield path

    async def trial(args, folder, arm, i, case, media):
        item = fake[arm, case]
        name = f"{i:04d}-{case}"
        trace = dict(item["trace"], id=name, session=f"{arm}-{name}", tp=args.tp)
        return dict(item, index=i, screen_seed=args.seed + i, id=name, trace=trace)

    async def skip_pause(*args):
        return None

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ids)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--mode", "full", "--order", order, "--out", str(out), "--model", str(tmp_path)],
    )
    monkeypatch.setattr(run, "check_snapshot", lambda *_: {})
    monkeypatch.setattr(run, "revision", lambda: "frozen")
    monkeypatch.setattr(run, "assets", lambda *_: (b"x", b"a", b"b"))
    monkeypatch.setattr(run, "preflight", lambda *_: None)
    monkeypatch.setattr(run, "server", server)
    monkeypatch.setattr(run, "trial", trial)
    monkeypatch.setattr(run.asyncio, "sleep", skip_pause)
    assert run.main() == 0
    assert flags == order.split(",")
    assert len((out / "raw.jsonl").read_text().splitlines()) == 142
    assert len((out / "trials.csv").read_text().splitlines()) == 141
    d = json.loads((out / "summary.json").read_text())
    assert d["paired_off_minus_on"]["repeat"]["prefill_ms"]["n"] == 10
    assert d["peak_device_MiB"]["on"] == 1024
    assert d["tp"] == len(ids.split(",")) and d["revision"] == "frozen"
    assert d["paired_off_minus_on"]["repeat"]["same_first_call"] == 10
    assert len(d["peak_by_rank_MiB"]["on"]) == d["tp"]
    assert f"TP{d['tp']}" in (out / "summary.md").read_text()
    offline = tmp_path / "offline"
    assert rebuild([str(out), "--out", str(offline)]) == 0
    for filename in ("summary.md", "summary.json", "trials.csv"):
        assert (out / filename).read_bytes() == (offline / filename).read_bytes()


UUIDS = [f"GPU-{n:08x}-0011-1122-3344-5566778899aa" for n in (90, 91)]


@pytest.mark.parametrize(
    ("chosen", "mask", "expected"),
    [
        (None, None, ["0"]),
        ("1", None, ["1"]),
        (None, "2,0", ["2", "0"]),
        ("3,1", "0,1,2,3", ["3", "1"]),
        ("1", "3,1", ["1"]),
        (None, ",".join(UUIDS), UUIDS),
    ],
)
def test_selection(chosen, mask, expected):
    assert select_devices(chosen, mask) == expected


@pytest.mark.parametrize(
    ("chosen", "mask"),
    [
        ("0,0", None),
        ("-1", None),
        ("1,", None),
        ("0,1,2", None),
        (None, ""),
        ("1", "0,2"),
        ("1", ""),
        (None, "0,1,2,3"),
    ],
)
def test_bad_selection(chosen, mask):
    with pytest.raises(ValueError):
        select_devices(chosen, mask)


@pytest.mark.parametrize(("ids", "util"), [("0", 0.95), ("2,1", 0.90)])
def test_cli(tmp_path, monkeypatch, ids, util):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(sys, "argv", ["run.py", "--model", str(tmp_path), "--gpus", ids, "--mode", "full"])
    args = run.cli()
    assert args.tp == len(ids.split(",")) and args.util == util and args.context == 8192
    assert args.rounds == 10


def _local_checkpoint(model):
    model.mkdir()
    (model / "config.json").write_text('{"text_model_type":"qwen3_5_moe_text"}')
    (model / "fc_protocol.py").write_text("raise AssertionError('must not import')")
    (model / "model.safetensors").write_bytes(bytes(2048))
    (model / "assets").mkdir()
    sound = model / "assets/ref_audio_en.wav"
    sound.write_bytes(wav(bytes([1, 0, 3, 0]) * 8001))
    return sound


@pytest.mark.parametrize("flag", ["--checkpoint", "--model", "MODEL_PATH", "MINICPMO_5_5_MODEL_PATH"])
def test_local_inputs_only(tmp_path, monkeypatch, capsys, flag):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "模型 with spaces"
    sound = _local_checkpoint(model)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MINICPMO_5_5_MODEL_PATH", raising=False)
    monkeypatch.setenv("MODEL_PATH", "~/模型 with spaces" if flag == "MODEL_PATH" else "missing")
    if flag == "MINICPMO_5_5_MODEL_PATH":
        monkeypatch.setenv(flag, "~/模型 with spaces")
    argv = ["run.py", "--mode", "check-inputs", "--question", str(sound)]
    if flag.startswith("--"):
        argv.extend([flag, model.name])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(run, "preflight", Mock(side_effect=AssertionError("no CUDA needed")))
    assert run.cli().model == model.resolve()
    assert run.main() == 0
    out = capsys.readouterr().out
    assert '"shards": 1' in out and "media_sha256" in out and str(model) not in out
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        pytest.param(None, FileNotFoundError, id="missing"),
        pytest.param(b"\xff", UnicodeDecodeError, id="invalid-utf8"),
        pytest.param(b"x" * 12001, ValueError, id="too-long"),
        pytest.param(("测" * 12000).encode(), None, id="character-limit"),
    ],
)
def test_check_inputs_extra_instructions(tmp_path, monkeypatch, payload, error):
    model = tmp_path / "model"
    sound = _local_checkpoint(model)
    instructions = tmp_path / "instructions.txt"
    if payload is not None:
        instructions.write_bytes(payload)
    args = ["run.py", "--mode", "check-inputs", "--checkpoint", str(model), "--question", str(sound)]
    monkeypatch.setattr(sys, "argv", [*args, "--extra-instructions", str(instructions)])
    if error is None:
        assert run.main() == 0
    else:
        with pytest.raises(error):
            run.main()


@pytest.mark.parametrize("arg", ["", "org/model", "file.bin"])
def test_only_local_directories(tmp_path, monkeypatch, arg):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "file.bin").touch()
    monkeypatch.setattr(sys, "argv", ["run.py", "--mode", "check-inputs", "--checkpoint", arg])
    with pytest.raises(SystemExit) as ex:
        run.cli()
    assert ex.value.code == 2


@pytest.mark.parametrize("missing", ["config.json", "fc_protocol.py", "model.safetensors", "pointer", "escape"])
def test_bad_local_snapshot(tmp_path, missing):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "fc_protocol.py").touch()
    (tmp_path / "model.safetensors").write_bytes(bytes(4096))
    if missing == "pointer":
        (tmp_path / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1")
    elif missing == "escape":
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"test": "../outside.safetensors"}})
        )
    else:
        (tmp_path / missing).unlink()
    with pytest.raises(ValueError, match="Missing|relative shard"):
        run.check_snapshot(tmp_path)


def fake_cuda():
    cuda = Mock()
    cuda.device_count.return_value = 2
    cuda.device.side_effect = lambda _: contextlib.nullcontext()
    cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(major=8, minor=0, uuid=UUIDS[i][4:], name="Test")
    cuda.mem_get_info.return_value = (79 * 2**30, 80 * 2**30)
    cuda.is_bf16_supported.return_value = True
    return cuda


@pytest.mark.parametrize("case", ["memory", "bf16", "missing", "duplicate", "heterogeneous"])
def test_ineligible_second_gpu(case):
    cuda = fake_cuda()
    if case == "memory":
        cuda.mem_get_info.side_effect = [(99, 100), (87, 100)]
    elif case == "bf16":
        cuda.is_bf16_supported.side_effect = [True, False]
    elif case == "missing":
        cuda.device_count.return_value = 1
    elif case == "duplicate":
        cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(major=8, minor=0, uuid=UUIDS[0], name="Test")
    elif case == "heterogeneous":
        cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(
            major=8 + i, minor=0, uuid=UUIDS[i], name="Test"
        )
    with pytest.raises(RuntimeError):
        check_devices(cuda, ["3", "1"], 0.9)


def test_rank_mapping_and_samples(tmp_path):
    devices = check_devices(fake_cuda(), ["3", "1"], 0.9)
    assert [d["uuid"] for d in devices] == UUIDS
    assert [d["selected"] for d in devices] == ["3", "1"]
    path = tmp_path / "gpu.csv"
    a, b = UUIDS
    path.write_text(f"t, {b}, 77, 100, 0\nt, {a}, 63, 100, 0\nt, {b}, 65, 100, 0\nt, {a}, 91, 100, 0\ntruncated")
    assert collect_peaks(path, devices) == {"0": 91, "1": 77}
    path.write_text(f"t, {a}, 63, 100, 0\nt, {b}, N/A, 100, 0\n")
    with pytest.raises(RuntimeError, match="Missing valid"):
        collect_peaks(path, devices)
    with pytest.raises(RuntimeError, match="Unexpected GPU"):
        collect_peaks(path, devices[1:])


@pytest.mark.parametrize("fault", ["none", "monitor", "startup"])
def test_server_tp2_lifecycle(tmp_path, monkeypatch, fault):
    args = SimpleNamespace(port=8100, out=tmp_path, model="/local/weights with spaces", startup=5)
    (tmp_path / "devices.json").write_text(json.dumps(check_devices(fake_cuda(), ["3", "1"], 0.9)))
    calls = []
    stopped: list[Mock] = []

    def start(argv, **kwargs):
        proc = Mock()
        proc.poll.return_value = None
        calls.append((argv, kwargs, proc))
        if argv[0] == "nvidia-smi":
            uuid = argv[argv.index("-i") + 1]
            kwargs["stdout"].write(f"t, {uuid}, {41 + UUIDS.index(uuid)}, 100, 0\n")
            if fault == "monitor" and uuid == UUIDS[1]:
                proc.poll.return_value = 1
        elif fault == "startup":
            proc.poll.return_value = 1
        return proc

    monkeypatch.setattr(run, "check_port", lambda *_: None)
    monkeypatch.setattr(run.subprocess, "Popen", start)
    monkeypatch.setattr(run, "stop", stopped.append)
    monkeypatch.setattr(
        run.urllib.request, "urlopen", lambda *a, **k: contextlib.nullcontext(SimpleNamespace(status=200))
    )
    env = {"CUDA_VISIBLE_DEVICES": "3,1"}
    with pytest.raises(RuntimeError, match="exited early") if fault != "none" else contextlib.nullcontext():
        with run.server(args, "on", env) as folder:
            assert folder == tmp_path / "on"
    assert len(calls) == 3 and set(stopped) == {c[-1] for c in calls}
    assert [argv[2] for argv, _, _ in calls[:2]] == UUIDS
    cmd, kwargs, _ = calls[-1]
    assert cmd[cmd.index("serve") + 1] == args.model
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "3,1"
    assert cmd[cmd.index("--deploy-config") + 1] == str(tmp_path / "on.yaml")
    if fault == "none":
        assert json.loads((folder / "peak_by_rank_MiB.json").read_text()) == {"0": 41, "1": 42}


def test_wrong_scheduler_tp(tmp_path, monkeypatch):
    async def wrong(*_):
        return {"id": "warmup", "correct_ms": 0, "trace": {"tp": 1, "reused": 0, "prefill_ms": 0}}

    monkeypatch.setattr(run, "trial", wrong)
    args = SimpleNamespace(tp=2, out=tmp_path, rounds=1, tail=1, grace=1)
    with pytest.raises(RuntimeError, match="expected TP2"):
        asyncio.run(run.bench(args, tmp_path, "on", [], ["cold"]))


@pytest.mark.parametrize("arm", ["on", "off"])
def test_wrong_effective_policy(tmp_path, monkeypatch, arm):
    async def wrong(*_):
        bad = dict(tp=1, reused=0, prefill_ms=0, declared_policy=run.POLICY, policy="other.Policy")
        return {"id": "warmup", "correct_ms": 0, "trace": bad}

    monkeypatch.setattr(run, "trial", wrong)
    args = SimpleNamespace(tp=1, out=tmp_path, rounds=1, tail=1, grace=1)
    with pytest.raises(RuntimeError, match="scheduler prefix policy"):
        asyncio.run(run.bench(args, tmp_path, arm, [], ["cold"]))


@pytest.mark.parametrize(("ids", "tp"), [("1", 1), ("3,1", 2)])
def test_prepare_without_gpu(tmp_path, monkeypatch, ids, tp):
    model = tmp_path / "checkpoint"
    question = _local_checkpoint(model)
    out = tmp_path / "profiles"
    instructions = tmp_path / "instructions.txt"
    instructions.write_text("local text")
    argv = ["run.py", "--checkpoint", str(model), "--mode", "prepare", "--question", str(question)]
    argv += ["--gpus", ids, "--out", str(out), "--extra-instructions", str(instructions)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,3")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(run, "preflight", Mock(side_effect=AssertionError("no GPU expected")))
    assert run.main() == 0
    meta = json.loads((out / "manifest.json").read_text())
    assert meta["gpu"] == ids and meta["args"]["tp"] == tp and meta["batch_invariant"] == "1"
    assert not meta["cases"] and not meta["measured_per_arm"] and not meta["warmups_per_arm"]
    assert "shared" not in meta["args"] and len(meta["instructions_sha256"]) == 64
    off, on = [yaml.safe_load((out / f"{arm}.yaml").read_text()) for arm in ("off", "on")]
    assert off.pop("enable_prefix_caching") is False and on.pop("enable_prefix_caching") is True
    assert off == on and on["stages"][0]["tensor_parallel_size"] == tp
    assert on["stages"][0]["devices"] == ("0" if tp == 1 else "0,1")
    assert not (out / "raw.jsonl").exists()
    with pytest.raises(FileExistsError):
        run.main()


def test_preflight_checks_selected_devices(tmp_path, monkeypatch):
    args = SimpleNamespace(out=tmp_path, port=8099)
    env = {"CUDA_VISIBLE_DEVICES": "3,1"}
    calls = []

    def start(command, **kwargs):
        assert kwargs["check"] and kwargs["timeout"] > 0
        calls.append(command)
        if command[0] != "nvidia-smi":
            assert kwargs["env"] == env
            (tmp_path / "devices.json").write_text(json.dumps([{"uuid": u} for u in UUIDS]))

    monkeypatch.setattr(run.subprocess, "run", start)
    monkeypatch.setattr(run, "check_port", Mock())
    run.preflight(args, env)
    assert calls[0][1:3] == ["-m", "benchmarks.duplex_prefix.preflight"]
    assert calls[1][:3] == ["nvidia-smi", "-i", ",".join(UUIDS)]
    run.check_port.assert_called_once_with(8099)
