# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for matched first-action replay, device selection and local inputs."""

import asyncio
import contextlib
import json
import sys
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import yaml

from benchmarks.duplex_prefix import POLICY, replay, run
from benchmarks.duplex_prefix.preflight import check_devices, collect_peaks, select_devices
from benchmarks.duplex_prefix.replay import CASES, assets, correct, pcm, screen, trial, wav
from benchmarks.duplex_prefix.results import audit, report, stats
from benchmarks.duplex_prefix.run import check_snapshot, configs

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def example():
    rows = []
    for arm in ("off", "on"):
        for c in CASES:
            hit = (64 if c == "repeat" else 32 if c in ("schema", "instructions") else 0) if arm == "on" else 0
            digest = c if c in ("schema", "reference", "instructions") else "base"
            rows.append(
                dict(
                    case=c,
                    arm=arm,
                    index=0,
                    early=False,
                    calls=1,
                    first_ms=150,
                    correct_ms=150,
                    screen_seed=13173,
                    stimulus="same" if c in ("cold", "repeat") else c,
                    target=[250, 250],
                    first=dict(name="click", arguments={"x": 250, "y": 250}),
                    trace=dict(
                        declared_policy=POLICY,
                        policy=POLICY if arm == "on" else None,
                        enabled=arm == "on",
                        active=arm == "on",
                        digest=digest,
                        static=64,
                        audio="b" if c == "reference" else "a",
                        audio_tokens=10,
                        proof=hit,
                        reused=hit,
                        common=hit,
                        prefill_ms=2.5,
                        block=16,
                        prompt=80,
                        computed=80 - hit,
                        reset_ok=True,
                        salt_injected=c == "salt",
                        chunks=1,
                    ),
                )
            )
    return rows


def test_report(tmp_path):
    rows = example()
    assert report(tmp_path, rows, CASES, 1) == "PASS"
    pair = json.loads((tmp_path / "summary.json").read_text())["matched_trials"][0]
    assert [pair[k]["reused_tokens"] for k in ("off", "cold", "warm")] == [0, 0, 64]
    assert pair["cold"]["first_call"] == pair["warm"]["first_call"] == rows[0]["first"]
    assert "13173 | warm |" in (tmp_path / "summary.md").read_text()
    assert len((tmp_path / "trials.csv").read_text().splitlines()) == 15
    assert stats([1])["p95"] is None and stats(range(1, 21))["p95"] == 19
    rows[8]["trace"].update(proof=0, reused=0, computed=80)
    assert audit(rows, CASES, 1)["verdict"] == "NO_HIT"


@pytest.mark.parametrize(
    "problem",
    [
        "salt",
        "proof",
        "click",
        "missing",
        "timeout",
        "wrong_input",
        "digest",
        "early",
        "off",
        "reset",
        "schema",
        "different_seed",
        "different_recording",
        "different_valid_click",
    ],
)
def test_reject(problem):
    rows = example()
    if problem == "salt":
        rows[-2]["trace"].update(reused=16, proof=16, common=16, computed=64)
    if problem == "proof":
        rows[8]["trace"]["proof"] = 0
    if problem == "click":
        rows[8]["first"]["arguments"]["x"] = 251
    if problem == "missing":
        rows.pop()
    if problem == "timeout":
        rows[8].update(first=None, correct_ms=None, timeout=True)
    if problem == "wrong_input":
        rows[8]["stimulus"] = "bad"
    if problem == "digest":
        rows[8]["trace"]["digest"] = "bad"
    if problem == "early":
        rows[8]["early"] = True
    if problem == "off":
        rows[0]["trace"]["enabled"] = True
    if problem == "reset":
        rows[7]["trace"]["reset_ok"] = False
    if problem == "schema":
        rows[10]["trace"]["common"] = 16
    if problem == "different_seed":
        rows[8]["screen_seed"] += 1
    if problem == "different_recording":
        rows[1]["stimulus"] = rows[8]["stimulus"] = "different"
    if problem == "different_valid_click":
        rows[1]["first"]["arguments"]["x"] = rows[8]["first"]["arguments"]["x"] = 251
    assert audit(rows, CASES, 1)["verdict"] == "FAIL"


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
    assert screen(42) == screen(42)
    assert not correct({"name": "click", "arguments": {"x": 0, "y": 0}}, [250, 250])


def test_pcm_rejects_silence_after_resampling(tmp_path):
    path = tmp_path / "48k.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", ""))
        f.writeframes(b"\x00\x00\x01\x00\x02\x00" * 160)
    with pytest.raises(ValueError, match="contains no audio"):
        pcm(path)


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
    """Fake GPU processes and model replies, exercising both real scheduling loops and the report."""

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
        return dict(item, index=i, screen_seed=args.seed + i, id=f"{i}-{case}", trace=dict(item["trace"], tp=args.tp))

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


@pytest.mark.parametrize(
    ("speech_ms", "hold_last_send", "early"),
    [
        pytest.param(1050, False, True, id="partial-packet-pending"),
        pytest.param(1000, True, True, id="final-send-in-flight"),
        pytest.param(1000, False, False, id="exact-packet-sent"),
    ],
)
@pytest.mark.asyncio
async def test_click_requires_final_audio_packet(tmp_path, monkeypatch, speech_ms, hold_last_send, early):
    now = 0.0
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: now))
    click_ready = asyncio.Event()
    replying = asyncio.Event()
    speech_sent = asyncio.Event()
    packet_count = 0
    x, y = screen(8)[1]

    async def append_audio(data, *, video_frames):
        nonlocal packet_count
        packet_count += 1
        if packet_count == 15:
            click_ready.set()
            if hold_last_send:
                await replying.wait()
        if packet_count * 200 >= 2000 + speech_ms:
            speech_sent.set()

    async def events():
        nonlocal now
        now = 3.10
        await click_ready.wait()
        for call_id in ("first", "second"):
            item = dict(type="function_call", call_id=call_id, name="click", arguments=dict(x=x, y=y))
            yield SimpleNamespace(type="response.output_item.done", raw={"item": item, "_client_received_at_s": now})
            await speech_sent.wait()
            now = 3.40

    async def reply(call_id, output):
        if hold_last_send:
            replying.set()
            await speech_sent.wait()

    client = MagicMock(session_id="sid", append_audio=append_audio, events=events, send_function_call_output=reply)
    args = SimpleNamespace(seed=7, port=0, model="m", tail=1, grace=1)
    media = (bytes(speech_ms * 32), wav(bytes(32000)), wav(bytes(32000)))
    trace = dict(id="0001-repeat", case="repeat", session="sid")
    (tmp_path / "0001-repeat.json").write_text(json.dumps(trace))
    result = await asyncio.wait_for(
        trial(args, tmp_path, "off", 1, "repeat", media, client_cls=Mock(return_value=client)),
        timeout=3,
    )
    assert result["early"] is early
    assert speech_sent.is_set()
    assert result["calls"] == (2 if early else 1)
    assert result["first_ms"] == pytest.approx(1100 - speech_ms)
    assert result["correct_ms"] == pytest.approx((1400 if early else 1100) - speech_ms)


@pytest.mark.parametrize(
    ("receipt", "early"),
    [
        pytest.param(3.025, True, id="queued-before-send-completion"),
        pytest.param(3.250, False, id="exact-send-completion"),
        pytest.param(3.275, False, id="queued-during-tail"),
    ],
)
@pytest.mark.parametrize("ack_state", ["sent", "pending", "timeout"], ids=["ack-sent", "ack-pending", "ack-timeout"])
@pytest.mark.asyncio
async def test_queued_click_uses_receipt_time(tmp_path, monkeypatch, receipt, early, ack_state):
    from vllm_omni.clients.duplex import DuplexClient

    now = 0.0
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: now))
    sleep = asyncio.sleep

    async def advance(delay):
        nonlocal now
        now += delay
        await sleep(0)

    monkeypatch.setattr(asyncio, "sleep", advance)
    x, y = screen(8)[1]
    item = dict(type="function_call", call_id="c1", name="click", arguments=dict(x=x, y=y))
    ack = asyncio.get_running_loop().create_future()

    async def open_transport(self):
        await self._dispatch({"type": "session.created", "session": {"id": "sid"}})

    async def send(self, payload):
        nonlocal now
        if payload["type"] == "session.close":
            await self._dispatch({"type": "session.closed"})
        elif payload["type"] == "conversation.item.create" and ack_state == "pending":
            await ack
        elif payload.get("audio_end_ms") == 3000:
            if receipt < 3.250:
                now = receipt
                await self._dispatch({"type": "response.output_item.done", "item": item})
            now = 3.250
        elif payload.get("audio_end_ms") == 3200 and receipt >= 3.250:
            now = receipt
            await self._dispatch({"type": "response.output_item.done", "item": item})
            now = 3.300
        if payload.get("audio_end_ms") == 3200 and ack_state == "timeout":
            feeder = asyncio.current_task()
            assert feeder is not None
            feeder.add_done_callback(lambda _: ack.set_exception(asyncio.TimeoutError("ack timed out")))

    monkeypatch.setattr(DuplexClient, "_open", open_transport)
    monkeypatch.setattr(DuplexClient, "_send_command", send)
    args = SimpleNamespace(seed=7, port=0, model="m", tail=0.2, grace=0.1)
    media = (bytes(32000), wav(bytes(32000)), wav(bytes(32000)))
    trace = dict(id="0001-repeat", case="repeat", session="sid")
    (tmp_path / "0001-repeat.json").write_text(json.dumps(trace))
    replay_trial = trial(args, tmp_path, "off", 1, "repeat", media)
    if ack_state == "timeout":
        monkeypatch.setattr(DuplexClient, "send_function_call_output", lambda *_: ack)
        with pytest.raises(asyncio.TimeoutError, match="ack timed out"):
            await asyncio.wait_for(replay_trial, timeout=3)
        return
    result = await asyncio.wait_for(replay_trial, timeout=3)
    assert result["calls"] == 1
    assert result["early"] is early
    assert result["first_ms"] == pytest.approx((receipt - 3) * 1000)
    assert ack.cancelled() is (ack_state == "pending")
    assert result.get("timeout", False) is early
    if early:
        assert result["correct_ms"] is None
    else:
        assert result["correct_ms"] == result["first_ms"]


@pytest.mark.parametrize(
    ("origin", "speech_samples", "tail", "expected_packets"),
    [
        pytest.param(0.0, 28800, 7, 54, id="zero-origin"),
        pytest.param(2**20, 28800, 7, 54, id="large-origin"),
        pytest.param(2**20, 28801, 7, 55, id="one-extra-sample"),
        pytest.param(2**20, 30400, 7.1, 55, id="fractional-tail"),
    ],
)
@pytest.mark.asyncio
async def test_replay_packet_count(tmp_path, monkeypatch, origin, speech_samples, tail, expected_packets):
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: origin))
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    packets = []

    async def append_audio(data, *, video_frames):
        packets.append(bool(video_frames))

    async def events():
        yield await asyncio.Future()

    client = MagicMock(session_id="sid", append_audio=append_audio, events=events)
    args = SimpleNamespace(seed=7, port=0, model="m", tail=tail, grace=0.01)
    speech = bytes(speech_samples * 2)
    media = (speech, wav(bytes(32000)), wav(bytes(32000)))
    trace = dict(id="0001-repeat", case="repeat", session="sid")
    (tmp_path / "0001-repeat.json").write_text(json.dumps(trace))
    result = await trial(args, tmp_path, "off", 1, "repeat", media, client_cls=Mock(return_value=client))
    assert result["timeout"]
    assert packets == [i % 5 == 0 for i in range(1, expected_packets + 1)]


def test_local_socket(tmp_path):
    import websockets

    trace = []

    async def exercise():
        async def handle(sock):
            msg = json.loads(await sock.recv())
            assert msg["session"]["extra_body"]["realtime_tools"][0]["name"] == "click"
            await sock.send(
                json.dumps(
                    {
                        "type": "session.created",
                        "session": {"id": "sid", "model": "m"},
                        "attachment_generation": 1,
                        "resume_token": "token",
                    }
                )
            )
            count = 0
            async for raw in sock:
                msg = json.loads(raw)
                if msg["type"] == "session.close":
                    await sock.send(
                        json.dumps(
                            dict(
                                type="session.closed",
                                session_id="sid",
                                reason="client_close",
                                server_event_seq=99,
                            )
                        )
                    )
                    return
                if msg["type"] == "input_audio_buffer.append":
                    count += 1
                    if count == 5:
                        assert msg.get("video_frames")
                        ticket = json.loads((tmp_path / "trial.json").read_text())
                        (tmp_path / (ticket["id"] + ".json")).write_text(json.dumps(ticket))
                    if count == 12:
                        x, y = screen(8)[1]
                        item = dict(
                            type="function_call",
                            call_id="c1",
                            id="i1",
                            name="click",
                            arguments=json.dumps(dict(x=x, y=y)),
                        )
                        await sock.send(
                            json.dumps(
                                dict(
                                    type="response.output_item.done",
                                    response_id="r",
                                    item=item,
                                    output_index=0,
                                    server_event_seq=1,
                                )
                            )
                        )
                else:
                    trace.append(msg)

        async with websockets.serve(handle, "127.0.0.1", 0) as server:
            args = SimpleNamespace(seed=7, port=server.sockets[0].getsockname()[1], model="m", tail=1, grace=1)
            media = (bytes(3200), wav(bytes(32000)), wav(bytes(32000)))
            return await asyncio.wait_for(trial(args, tmp_path, "off", 1, "repeat", media), 12)

    r = asyncio.run(exercise())
    assert r["calls"] == 1 and r["correct_ms"] > 0 and trace and "c1" in str(trace)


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


@pytest.mark.parametrize("flag", ["--checkpoint", "--model", "MODEL_PATH", "MINICPMO_5_5_MODEL_PATH"])
def test_local_inputs_only(tmp_path, monkeypatch, capsys, flag):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "模型 with spaces"
    model.mkdir()
    (model / "config.json").write_text('{"text_model_type":"qwen3_5_moe_text"}')
    (model / "fc_protocol.py").write_text("raise AssertionError('must not import')")
    (model / "model.safetensors").write_bytes(bytes(2048))
    (model / "assets").mkdir()
    sound = model / "assets/ref_audio_en.wav"
    sound.write_bytes(wav(bytes([1, 0, 3, 0]) * 8001))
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
        asyncio.run(run.bench(args, tmp_path, "on", [], ["cold"], []))


@pytest.mark.parametrize("arm", ["on", "off"])
def test_wrong_effective_policy(tmp_path, monkeypatch, arm):
    async def wrong(*_):
        bad = dict(tp=1, reused=0, prefill_ms=0, declared_policy=run.POLICY, policy="other.Policy")
        return {"id": "warmup", "correct_ms": 0, "trace": bad}

    monkeypatch.setattr(run, "trial", wrong)
    args = SimpleNamespace(tp=1, out=tmp_path, rounds=1, tail=1, grace=1)
    with pytest.raises(RuntimeError, match="scheduler prefix policy"):
        asyncio.run(run.bench(args, tmp_path, arm, [], ["cold"], []))
