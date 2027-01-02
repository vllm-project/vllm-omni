# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for matched first-action replay and offline reporting."""

import asyncio
import json
import wave
from types import SimpleNamespace

import pytest

from benchmarks.duplex_prefix import POLICY, replay, results
from benchmarks.duplex_prefix.replay import CASES, pcm, screen, trial, wav
from benchmarks.duplex_prefix.results import audit, report, stats

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def example():
    rows = []
    for arm in ("off", "on"):
        for c in CASES:
            hit = (64 if c == "repeat" else 32 if c in ("schema", "instructions") else 0) if arm == "on" else 0
            digest = c if c in ("schema", "reference", "instructions") else "base"
            rows.append(
                dict(
                    id=f"0000-{c}",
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
                        id=f"0000-{c}",
                        case=c,
                        session=c,
                        tp=1,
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
        "later_click",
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
    if problem == "later_click":
        rows[8].update(first_ms=120, correct_ms=150, calls=2)
    assert audit(rows, CASES, 1)["verdict"] == "FAIL"


def test_pcm_rejects_silence_after_resampling(tmp_path):
    path = tmp_path / "48k.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", ""))
        f.writeframes(b"\x00\x00\x01\x00\x02\x00" * 160)
    with pytest.raises(ValueError, match="contains no audio"):
        pcm(path)


@pytest.mark.parametrize(("rate", "missing_bytes"), [(16000, 16000), (48000, 2), (16000, 1)])
def test_pcm_rejects_truncated_wav(tmp_path, rate, missing_bytes):
    path = tmp_path / "recording.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(b"\x01\x00" * rate)
    assert pcm(path) == b"\x01\x00" * 16000
    path.write_bytes(path.read_bytes()[:-missing_bytes])
    with pytest.raises(ValueError, match="truncated WAV"):
        pcm(path)


@pytest.mark.parametrize(
    ("speech_ms", "hold_last_send", "early"),
    [
        pytest.param(1050, False, True, id="partial-packet-pending"),
        pytest.param(1000, True, True, id="final-send-in-flight"),
        pytest.param(1000, False, False, id="exact-packet-sent"),
    ],
)
@pytest.mark.asyncio
async def test_click_requires_final_audio_packet(tmp_path, monkeypatch, mocker, speech_ms, hold_last_send, early):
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

    client = mocker.MagicMock(
        session_id="sid", append_audio=append_audio, events=events, send_function_call_output=reply
    )
    args = SimpleNamespace(seed=7, port=0, model="m", tail=1, grace=1)
    media = (bytes(speech_ms * 32), wav(bytes(32000)), wav(bytes(32000)))
    trace = dict(id="0001-repeat", case="repeat", session="sid")
    (tmp_path / "0001-repeat.json").write_text(json.dumps(trace))
    result = await asyncio.wait_for(
        trial(args, tmp_path, "off", 1, "repeat", media, client_cls=mocker.Mock(return_value=client)),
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
async def test_replay_packet_count(tmp_path, monkeypatch, mocker, origin, speech_samples, tail, expected_packets):
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: origin))
    monkeypatch.setattr(asyncio, "sleep", mocker.AsyncMock())
    packets = []

    async def append_audio(data, *, video_frames):
        packets.append(bool(video_frames))

    async def events():
        yield await asyncio.Future()

    client = mocker.MagicMock(session_id="sid", append_audio=append_audio, events=events)
    args = SimpleNamespace(seed=7, port=0, model="m", tail=tail, grace=0.01)
    speech = bytes(speech_samples * 2)
    media = (speech, wav(bytes(32000)), wav(bytes(32000)))
    trace = dict(id="0001-repeat", case="repeat", session="sid")
    (tmp_path / "0001-repeat.json").write_text(json.dumps(trace))
    result = await trial(args, tmp_path, "off", 1, "repeat", media, client_cls=mocker.Mock(return_value=client))
    assert result["timeout"]
    assert packets == [i % 5 == 0 for i in range(1, expected_packets + 1)]


@pytest.mark.parametrize("bad_trace", ["missing", "other-session"])
@pytest.mark.asyncio
async def test_traced_trial_requires_matching_session(tmp_path, monkeypatch, mocker, bad_trace):
    async def events():
        yield await asyncio.Future()

    monkeypatch.setattr(asyncio, "sleep", mocker.AsyncMock())
    client = mocker.MagicMock(session_id="sid", append_audio=mocker.AsyncMock(), events=events)
    args = SimpleNamespace(seed=7, port=0, model="m", tail=0, grace=0)
    if bad_trace == "other-session":
        trace = dict(id="0001-repeat", case="repeat", session="previous")
        (tmp_path / "0001-repeat.json").write_text(json.dumps(trace))
    media = (bytes(3200), wav(bytes(32000)), None)
    expected = "Wrong scheduler trace" if bad_trace == "other-session" else "No completed first prefill"
    with pytest.raises(RuntimeError, match=expected):
        await trial(args, tmp_path, "on", 1, "repeat", media, client_cls=mocker.Mock(return_value=client))


@pytest.mark.parametrize("traced", [False, True], ids=["standalone", "traced"])
def test_local_socket(tmp_path, capsys, traced):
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
                        if traced:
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
            if not traced:
                clip = tmp_path / "sample.wav"
                clip.write_bytes(wav(b"\x01\x00" * 1600))
                argv = [
                    "--model",
                    "m",
                    "--port",
                    str(args.port),
                    "--seed",
                    "8",
                    "--question",
                    str(clip),
                    "--reference",
                    str(clip),
                ]
                assert await asyncio.wait_for(asyncio.to_thread(replay.main, argv), 12) == 0
                return json.loads(capsys.readouterr().out)
            media = (bytes(3200), wav(bytes(32000)), wav(bytes(32000)))
            return await asyncio.wait_for(trial(args, tmp_path, "off", 1, "repeat", media), 12)

    r = asyncio.run(exercise())
    assert r["calls"] == 1 and r["correct_ms"] > 0 and trace and "c1" in str(trace)
    assert ("trace" in r) is traced
    assert (tmp_path / "trial.json").exists() is traced


def write_run(folder, rows, mode="full"):
    meta = dict(
        revision="test", args=dict(mode=mode, tp=1, rounds=1, seed=13173), cases=CASES if mode == "full" else CASES[:2]
    )
    (folder / "manifest.json").write_text(json.dumps(meta))
    (folder / "raw.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("outcome", ["PASS", "NO_HIT", "FAIL"])
def test_offline_report(tmp_path, outcome):
    rows = example()
    if outcome == "NO_HIT":
        rows[8]["trace"].update(reused=0, proof=0, computed=80)
    if outcome == "FAIL":
        rows[8]["first"]["arguments"]["x"] = 251
    write_run(tmp_path, [dict(rows[0], index=-1, early=True), *rows])
    output = tmp_path / "new"
    original = tmp_path / "summary.json"
    original.write_text("original")
    code = results.main([str(tmp_path), "--out", str(output)])
    assert code == {"PASS": 0, "FAIL": 1, "NO_HIT": 2}[outcome]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["verdict"] == outcome
    assert summary["revision"] == "test"
    assert len((output / "trials.csv").read_text().splitlines()) == 15
    assert (output / "summary.md").read_text().startswith("# " + outcome)
    assert original.read_text() == "original"
    with pytest.raises(FileExistsError):
        results.main([str(tmp_path), "--out", str(output)])


@pytest.mark.parametrize("problem", ["trace", "index", "arm", "case", "policy", "timing", "seed"])
def test_invalid_record_cannot_pass(tmp_path, problem):
    rows = example()
    row = rows[8]
    if problem == "trace":
        row.pop("trace")
    elif problem == "index":
        rows.append(dict(row, index=1))
    elif problem == "arm":
        rows.append(dict(rows[1], arm="unknown"))
    elif problem == "case":
        row["trace"]["case"] = "cold"
    elif problem == "policy":
        row["trace"]["policy"] = None
    elif problem == "timing":
        row["trace"]["prefill_ms"] = float("nan")
    elif problem == "seed":
        for r in rows:
            r["screen_seed"] += 1
    write_run(tmp_path, rows)
    with pytest.raises(ValueError):
        results.main([str(tmp_path), "--out", str(tmp_path / "new")])
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("key", ["mode", "tp", "seed"])
def test_missing_report_config(tmp_path, key):
    write_run(tmp_path, example())
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["args"][key]
    path.write_text(json.dumps(manifest))
    out = tmp_path / "new"
    with pytest.raises(ValueError, match="manifest"):
        results.main([str(tmp_path), "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "invalid"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("prefill_ms", True),
        ("first_ms", float("inf")),
        ("correct_ms", "150"),
        ("early", None),
        ("enabled", 1),
        ("active", 1),
        ("reset_ok", 0),
        ("salt_injected", 0),
    ],
)
def test_invalid_report_field(tmp_path, key, value, missing):
    rows = example()
    row = rows[8]
    record = row if key in row else row["trace"]
    if missing:
        del record[key]
    else:
        record[key] = value
    write_run(tmp_path, rows)
    out = tmp_path / "new"
    with pytest.raises(ValueError, match=r"raw\.jsonl:9 "):
        results.main([str(tmp_path), "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("early", [False, True])
def test_offline_report_preserves_timed_out_trials(tmp_path, early):
    rows = example()
    row = rows[8]
    row.update(timeout=True, early=early, correct_ms=None, first_ms=-20 if early else None)
    if not early:
        row.update(calls=0, first=None)
    row["trace"]["reset_ok"] = None
    write_run(tmp_path, rows)
    out = tmp_path / "new"
    assert results.main([str(tmp_path), "--out", str(out)]) == 1
    assert json.loads((out / "summary.json").read_text())["verdict"] == "FAIL"
    assert len((out / "trials.csv").read_text().splitlines()) == len(rows) + 1


@pytest.mark.parametrize(
    "invalid",
    [
        {"computed": -1, "prompt": 63},
        {"computed": 16.0},
        {"prompt": 0, "computed": 0, "proof": 0, "reused": 0},
        {"chunks": 0},
        {"static": 81},
        {"block": 0},
    ],
)
def test_invalid_prefill_counts(tmp_path, invalid):
    rows = example()
    rows[8]["trace"].update(invalid)
    write_run(tmp_path, rows)
    with pytest.raises(ValueError, match="prefill counts"):
        results.main([str(tmp_path), "--out", str(tmp_path / "new")])


def test_first_call_requires_a_recorded_call(tmp_path):
    rows = example()
    rows[8]["calls"] = 0
    write_run(tmp_path, rows)
    with pytest.raises(ValueError, match="call count"):
        results.main([str(tmp_path), "--out", str(tmp_path / "new")])


@pytest.mark.parametrize("tokens", [-1, 0, True, 10.0, 65])
def test_off_reference_requires_a_valid_length(tmp_path, tokens):
    rows = example()
    rows[1]["trace"]["audio_tokens"] = tokens
    write_run(tmp_path, rows)
    with pytest.raises(ValueError, match="prefill counts"):
        results.main([str(tmp_path), "--out", str(tmp_path / "new")])


@pytest.mark.parametrize("change", [{"audio": "other"}, {"audio_tokens": 9}])
def test_off_reference_must_match_before_pairing(tmp_path, change):
    rows = example()
    rows[1]["trace"].update(change)
    write_run(tmp_path, rows)
    out = tmp_path / "new"
    assert results.main([str(tmp_path), "--out", str(out)]) == 1
    summary = json.loads((out / "summary.json").read_text())
    assert "0/repeat input mismatch" in summary["issues"]
    assert summary["paired_off_minus_on"]["repeat"]["prefill_ms"]["n"] == 0


@pytest.mark.parametrize("arm", ["on", "off"])
@pytest.mark.parametrize("session", [None, " ", "cold"])
def test_repeat_requires_a_fresh_session(tmp_path, arm, session):
    rows = example()
    trace = next(r["trace"] for r in rows if r["arm"] == arm and r["case"] == "repeat")
    if session is None:
        del trace["session"]
    else:
        trace["session"] = session
    write_run(tmp_path, rows)
    out = tmp_path / "new"
    assert results.main([str(tmp_path), "--out", str(out)]) == 1
    assert f"{arm}/0/repeat missing or repeated session" in (out / "summary.md").read_text()


def test_smoke_report_preserves_recorded_peaks(tmp_path):
    rows = [row for row in example() if row["case"] in CASES[:2]]
    write_run(tmp_path, rows, "smoke")
    for arm, peak in (("off", 1024), ("on", 1025)):
        (tmp_path / arm).mkdir()
        (tmp_path / arm / "peak_device_MiB.txt").write_text(str(peak))
    out = tmp_path / "new"
    assert results.main([str(tmp_path), "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["peak_by_rank_MiB"] == {"off": {"0": 1024}, "on": {"0": 1025}}
    assert summary["matched_trials"][0]["input_id"] == "same"
    assert len(summary["groups"]) == 4


def test_missing_session_is_not_a_smaller_workload(tmp_path):
    write_run(tmp_path, example()[:-1])
    out = tmp_path / "partial"
    assert results.main([str(tmp_path), "--out", str(out)]) == 1
    assert "0/reset missing pair" in (out / "summary.md").read_text()
