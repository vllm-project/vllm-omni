# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A session resamples the audio it accepts as one stream, and nothing else.

Most tests run two sessions. One gets an extra append or command. The other is
the control and never sees it. Stage 0 must receive the same bytes from both.
"""

import asyncio

import numpy as np
import pybase64 as base64
import pytest

from tests.engine.duplex.test_native_tool_input import buffered, tick
from tests.engine.duplex.test_resident_interruption import _plugin as resident_plugin
from tests.engine.duplex.test_session_manager import FakeClock
from tests.engine.duplex.test_session_runner import (
    SESSION_ID,
    _SplitDetector,
    close_harness,
    listen_output,
    open_harness,
    tts_output,
)
from tests.engine.duplex.test_session_runner_nemotron_voicechat import (
    deliver,
    expose_function_call,
    submitted_payloads,
)
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.messages import ResumeDuplexSessionMessage
from vllm_omni.engine.duplex.turn_detection import TurnDetectionResult, TurnDetectionSegment
from vllm_omni.entrypoints.duplex.realtime_input import RealtimeEnvelope
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.input import decode_pcm_f32le
from vllm_omni.protocol.duplex import convert_input_audio_with_rate

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

RATE = 24_000
LOUD = 8000
QUIET = 50


def _pcm16(level: int, ms: int = 1000) -> bytes:
    return np.full(RATE * ms // 1000, level, dtype="<i2").tobytes()


def _wire(audio: bytes, *, rate: int = RATE, **fields: object) -> dict[str, object]:
    encoded = base64.b64encode(audio).decode("ascii")
    return {"type": "input_audio_buffer.append", "audio": encoded, "sample_rate_hz": rate, **fields}


def _typed(audio: bytes, **fields: object) -> commands.AppendAudio:
    return commands.AppendAudio(audio=audio, format="pcm16", sample_rate_hz=RATE, **fields)


both_front_ends = pytest.mark.parametrize("append", [_wire, _typed], ids=["wire", "typed"])


async def _open(*, limit: int = 1_000_000, detector=None, **session):
    """Open a session for one WebSocket connection, whose events ``h.envelope`` translates."""
    h = await open_harness(
        runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=limit), **session
    )
    h.runner.control._detector = detector
    h.envelope = RealtimeEnvelope()
    return h


async def _send(h, step) -> None:
    """Run a client's event, a typed command or a function of the session."""
    if callable(step):
        await step(h)
    else:
        await h.run(h.envelope.translate(step) if isinstance(step, dict) else step)


def _payloads(h) -> list[dict[str, object]]:
    """What Stage 0 received, unit by unit."""
    return [unit.prompt["model_intermediate_buffer"]["duplex"]["payload"] for unit in h.port.submissions]


async def _heard(*steps, **session) -> tuple[list[bytes], list[str]]:
    """Run one session step by step. Return the audio of each unit Stage 0 received, and the error codes."""
    h = await _open(**session)
    refused = []
    try:
        for step in steps:
            try:
                await _send(h, step)
            except commands.DuplexCommandError as exc:
                refused.append(exc.code)
        units = [base64.b64decode(payload["audio"]) for payload in _payloads(h) if payload.get("audio")]
        return units, refused + [event.code for event in h.events if event.type == "error"]
    finally:
        await close_harness(h)


def _reply(h, *, samples: int = 2400, **output: object):
    return h.deliver_and_settle(tts_output(h.stage0_request_id(), text="hi", samples=samples, **output), stage_id=1)


async def _barge_in_on_speech(h) -> None:
    h.session.config.overlap_policy = "barge_in_on_speech"


def _samples(unit: bytes) -> np.ndarray:
    return np.frombuffer(unit, dtype="<f4")


async def _verdict(second: np.ndarray, rate: int, hints: dict[str, object], **session: object) -> object:
    """Send one second of audio. Return whether the model is told that it is speech."""
    h = await _open()
    try:
        h.envelope.note_session_payload(session)
        await _send(h, _wire(second.tobytes(), rate=rate, **hints))
        return _payloads(h)[0]["is_speech"]
    finally:
        await close_harness(h)


@both_front_ends
@pytest.mark.asyncio
@pytest.mark.parametrize("append_ms", [250, 1000])
async def test_the_append_size_does_not_change_what_the_model_hears(append, append_ms: int) -> None:
    tone = (LOUD * np.sin(2 * np.pi * 440 * np.arange(2 * RATE) / RATE)).astype("<i2").tobytes()
    size = 2 * RATE * append_ms // 1000

    whole, _ = await _heard(append(tone))
    pieces, _ = await _heard(*(append(tone[start : start + size]) for start in range(0, len(tone), size)))

    np.testing.assert_allclose(_samples(b"".join(pieces)), _samples(b"".join(whole)), atol=1 / 32768, rtol=0)


@both_front_ends
@pytest.mark.asyncio
@pytest.mark.parametrize("auto_response", [True, False], ids=["auto", "turns"])
@pytest.mark.parametrize("between", [[], [commands.AppendAudio(video_frames=("ZnJhbWU=",))]], ids=["", "camera"])
async def test_a_refused_append_leaves_no_trace_in_the_next_one(append, between, auto_response: bool) -> None:
    """The wire append is refused at admission. The typed one is charged as sent and refused by the buffer."""
    before, refused = append(_pcm16(LOUD, 500)), append(_pcm16(-LOUD, 2000))
    after = [*between, append(_pcm16(0, 500), is_speech=True), commands.Commit(create_response=True)]
    session = {"auto_response": auto_response, "limit": 150_000}

    control, _ = await _heard(before, *after, **session)

    assert await _heard(before, refused, *after, **session) == (control, ["input_backpressure"])
    assert _samples(control[0])[8_000:8_010].any(), "the silent append still ends the loud one that was accepted"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rate", "fits"), [(8_000, 10), (16_000, 10), (24_000, 10), (48_000, 6), (96_000, 3), (192_000, 1)]
)
async def test_the_limit_covers_queued_audio_at_every_rate(rate: int, fits: int) -> None:
    """A client sends 100 ms appends, 6,400 bytes each once decoded, before the session handles any."""
    limit = 64_000
    h = await _open(limit=limit)
    try:
        append = _wire(np.full(rate // 10, LOUD, dtype="<i2").tobytes(), rate=rate)
        queued = [h.envelope.translate(append) for _ in range(fits + 1)]
        for command in queued:
            h.submit(command)

        largest = max(sum(len(command.audio) for command in queued[:fits]), fits * 6_400)
        assert largest <= h.session.pending_input_bytes <= limit

        events = await h.run(commands.ClearInput())
        assert [event.code for event in events if event.type == "error"] == ["input_backpressure"]
        assert h.session.pending_input_bytes == 0
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [8_000, 24_000])
@pytest.mark.parametrize("discard", [commands.ClearInput(), commands.CancelInput()], ids=["clear", "cancel"])
async def test_audio_discarded_behind_a_tool_call_gives_back_its_charge(monkeypatch, discard, rate: int) -> None:
    async with buffered(monkeypatch) as h:
        h.envelope = RealtimeEnvelope()
        append = _wire(np.full(rate * 80 // 1000, LOUD, dtype="<i2").tobytes(), rate=rate)
        await _send(h, append)
        await expose_function_call(h)
        await _send(h, append)
        assert h.session.pending_input_bytes == 5_120

        await _send(h, discard)
        assert h.session.pending_input_bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("invalid", "error"),
    [
        ({"type": "input_audio_buffer.append", "audio": "!!!!", "format": "pcm_f32le"}, "bad_audio"),
        (_typed(_pcm16(-LOUD) + b"\0"), "bad_audio"),
        (commands.AppendAudio(audio=_pcm16(-LOUD), format="pcm_f32le", sample_rate_hz=RATE), "bad_event"),
    ],
    ids=["front end", "decoder", "input buffer"],
)
async def test_an_invalid_append_does_not_end_the_stream(invalid, error: str) -> None:
    before, after = _wire(_pcm16(LOUD)), _wire(_pcm16(0))

    control, _ = await _heard(before, after)

    assert await _heard(before, invalid, after) == (control, [error])
    assert _samples(control[1])[:10].any()


@both_front_ends
@pytest.mark.asyncio
async def test_an_append_dropped_as_silence_continues_the_stream(append) -> None:
    """The control calls the quiet second speech, so its unit holds all three seconds."""
    before, quiet, after = append(_pcm16(LOUD)), _pcm16(QUIET), append(_pcm16(-LOUD))
    commit = commands.Commit(create_response=True)

    [control], _ = await _heard(before, append(quiet, is_speech=True), after, commit, auto_response=False)
    [heard], _ = await _heard(before, append(quiet), after, commit, auto_response=False)

    second = 4 * 16_000
    assert len(control) == 3 * second
    assert heard == control[:second] + control[2 * second :]


class _DeafDetector:
    """Records what it hears and never finds speech, so a session that waits for turns drops every append."""

    def __init__(self) -> None:
        self.heard = b""

    def segment_steps(self, audio: bytes, *, fmt: str, sample_rate_hz: int | None):
        yield from ()
        self.heard += audio
        silence = TurnDetectionResult(is_speech=False, speech_active=False)
        return [TurnDetectionSegment(base64.b64encode(audio).decode(), silence)]

    def reset(self) -> None:
        pass


@both_front_ends
@pytest.mark.asyncio
async def test_turn_detection_hears_one_stream_in_the_audio_it_drops(append) -> None:
    audio = np.random.default_rng(0).integers(-LOUD, LOUD, RATE // 5, dtype="<i2").tobytes()
    whole, split = _DeafDetector(), _DeafDetector()
    size = 2 * RATE // 50

    await _heard(append(audio), detector=whole, auto_response=False)
    units, errors = await _heard(
        *(append(audio[i : i + size]) for i in range(0, len(audio), size)), detector=split, auto_response=False
    )

    assert (units, errors) == ([], [])
    assert len(whole.heard) == 4 * 16_000 // 5
    assert split.heard == whole.heard


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hints",
    [{"overlap": "drop"}, {"overlap": "continue"}, {"turn_controller_event": "backchannel"}],
    ids=["drop", "continue", "backchannel"],
)
async def test_turn_detection_hears_one_stream_in_the_audio_dropped_during_a_reply(hints: dict[str, object]) -> None:
    audio = np.random.default_rng(0).integers(-LOUD, LOUD, RATE // 5, dtype="<i2").tobytes()

    async def nothing_is_buffered(h) -> None:
        assert h.session.active_response_id is not None
        assert not h.runner.model_state.audio_buffer.has_pending()

    async def heard(size: int) -> bytes:
        detector = _DeafDetector()
        pieces = [_typed(audio[i : i + size], hints=hints) for i in range(0, len(audio), size)]
        _, errors = await _heard(
            _wire(_pcm16(LOUD)), _reply, _barge_in_on_speech, *pieces, nothing_is_buffered, detector=detector
        )
        assert errors == []
        return detector.heard

    assert await heard(2 * RATE // 50) == await heard(len(audio))


@pytest.mark.asyncio
async def test_a_camera_frame_dropped_during_a_reply_does_not_let_a_refused_append_in() -> None:
    camera = commands.AppendAudio(video_frames=("ZnJhbWU=",), hints={"overlap": "drop"})
    refused = _typed(_pcm16(-LOUD, 2000), is_speech=True, hints={"overlap": "listen"})
    before = [_typed(_pcm16(LOUD)), _reply, _barge_in_on_speech]
    after = [camera, _typed(_pcm16(0), is_speech=True, hints={"overlap": "listen"}), commands.Commit()]

    control, _ = await _heard(*before, *after, limit=120_000)

    assert await _heard(*before, refused, *after, limit=120_000) == (control, ["input_backpressure"])


@both_front_ends
@pytest.mark.asyncio
@pytest.mark.parametrize("discard", [commands.BargeIn(), commands.ClearInput(), commands.CancelInput()])
async def test_discarded_input_is_not_heard_in_the_next_append(append, discard: commands.DuplexCommand) -> None:
    control = await _heard(append(_pcm16(0)))

    assert await _heard(append(_pcm16(LOUD, 20)), discard, append(_pcm16(0))) == control


@pytest.mark.asyncio
async def test_input_discarded_at_the_end_of_a_reply_is_not_heard_in_the_next_turn() -> None:
    """The reply ends with a turn waiting behind it and, after that turn, a sound too short to be another one."""
    commit = commands.Commit(create_response=True)

    def end_reply(h):
        turn_id = h.port.submissions[-1].context.fence.turn_id
        return _reply(h, samples=0, tts_is_last_chunk=True, finished=True, turn_end=True, turn_id=turn_id)

    waiting = [_typed(_pcm16(LOUD)), commit, _typed(_pcm16(LOUD, 100)), commit]
    after = [end_reply, end_reply, _typed(_pcm16(0), is_speech=True), commit]

    control = await _heard(*waiting, *after, auto_response=False)

    assert await _heard(*waiting, _typed(_pcm16(LOUD, 20)), *after, auto_response=False) == control
    assert len(control[0]) == 3


async def _update_weights_before_the_unit_is_submitted(h) -> None:
    h.manager.weight_sync_fence.arm()
    if h.port.submit_gate is not None:
        h.port.submit_gate.set()
    await h.settle()
    h.manager.weight_sync_fence.disarm()


@pytest.mark.asyncio
async def test_a_unit_refused_by_a_weight_update_is_not_heard_when_the_client_sends_it_again() -> None:
    async def send_during_a_weight_update(h):
        h.submit(h.envelope.translate(_wire(_pcm16(LOUD))))
        await _update_weights_before_the_unit_is_submitted(h)

    control, _ = await _heard(_wire(_pcm16(0)))

    heard = await _heard(send_during_a_weight_update, _wire(_pcm16(0)))
    assert heard == (control, ["weight_sync_in_progress"])


async def _hold_submissions(h, *behind_ms: int) -> None:
    """Keep the submission of one unit open. Appends of ``behind_ms`` wait behind it."""
    h.port.submit_gate = asyncio.Event()
    h.submit(h.envelope.translate(_wire(_pcm16(LOUD))))
    await h.port.submit_started.wait()
    for ms in behind_ms:
        h.submit(h.envelope.translate(_wire(_pcm16(LOUD, ms))))
    while h.runner._pending_input_appends:
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("behind_ms", [500, 1000], ids=["in the buffer", "queued as a unit"])
async def test_audio_behind_a_refused_unit_keeps_its_end(behind_ms: int) -> None:
    units, errors = await _heard(
        lambda h: _hold_submissions(h, 1000, behind_ms),
        _update_weights_before_the_unit_is_submitted,
        _wire(_pcm16(0)),
    )

    assert errors == ["weight_sync_in_progress"]
    assert _samples(b"".join(units[1:]))[behind_ms * 16 :][:10].any()


@both_front_ends
@pytest.mark.asyncio
@pytest.mark.parametrize("level", [0, LOUD], ids=["silence", "speech"])
@pytest.mark.parametrize("step", ["offload", "run_turn_detection"])
async def test_a_unit_refused_while_the_next_append_is_handled_does_not_change_it(
    append, step: str, level: int
) -> None:
    """The refusal resets the stream before the session gets the append back from the pool or from turn detection."""
    h = await _open()
    owner = h.runner if step == "offload" else h.runner.control
    run = getattr(owner, step)

    async def refuse_the_waiting_unit_meanwhile(*args, **kwargs):
        setattr(owner, step, run)
        result = await run(*args, **kwargs)
        h.manager.weight_sync_fence.arm()
        h.port.submit_gate.set()
        await asyncio.gather(*h.runner.tasks.append_tasks)
        h.manager.weight_sync_fence.disarm()
        return result

    try:
        await _hold_submissions(h, 1000)
        setattr(owner, step, refuse_the_waiting_unit_meanwhile)
        await _send(h, append(_pcm16(level)))
        await _send(h, append(_pcm16(0)))

        assert [event.code for event in h.events if event.type == "error"] == ["weight_sync_in_progress"]
        _, handled, following = _payloads(h)
        assert handled["is_speech"] is bool(level)
        assert _samples(base64.b64decode(following["audio"]))[:10].any() == bool(level)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_an_aborted_commit_does_not_end_the_stream() -> None:
    """A commit behind a failed unit is refused, and the unit's audio stays in the buffer."""

    async def fail(h):
        h.port.fail_submit = RuntimeError("stage 0 is unreachable")

    async def recover(h):
        h.port.fail_submit = None

    before, after = [fail, _wire(_pcm16(LOUD)), recover], _wire(_pcm16(LOUD))

    control, _ = await _heard(*before, after)

    assert await _heard(*before, commands.Commit(), after) == (control, ["runtime_append_failed", "commit_aborted"])
    assert len(control) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "end",
    [
        [commands.Commit()],
        [commands.AppendAudio(video_frames=("ZnJhbWU=",), is_speech=False), commands.Commit(is_speech=False)],
        [commands.AppendAudio(audio=bytes(64_000), format="pcm_f32le", sample_rate_hz=16_000)],
    ],
    ids=["commit", "camera commit", "pcm_f32le"],
)
async def test_the_stream_ends_with_the_turn_or_its_format(end: list[commands.DuplexCommand]) -> None:
    units, errors = await _heard(_wire(_pcm16(LOUD, 500)), *end, _wire(_pcm16(0)))

    assert errors == []
    assert not _samples(units[-1]).any()


@pytest.mark.asyncio
async def test_an_interruption_that_keeps_the_input_keeps_the_stream() -> None:
    before = [_wire(_pcm16(LOUD)), _reply, _wire(_pcm16(LOUD, 20))]
    after = _wire(_pcm16(0, 980))
    session = {"plugin": resident_plugin(False), "extra_body": {"silence_continuation": False}}

    control, _ = await _heard(*before, after, **session)

    assert (await _heard(*before, commands.BargeIn(), after, **session))[0] == control
    assert _samples(control[1])[320:330].any()


async def _resume(h) -> None:
    h.envelope = RealtimeEnvelope()
    await h.manager.handle(
        ResumeDuplexSessionMessage(
            control_id="c-resume", session_id=SESSION_ID, expected_lease_generation=h.session.lease_generation
        )
    )


@pytest.mark.asyncio
async def test_a_new_connection_starts_one_new_stream() -> None:
    """The old connection's append is still in the mailbox when the client resumes the session."""

    async def resume_behind_a_queued_append(h):
        h.submit(h.envelope.translate(_wire(_pcm16(LOUD, 20))))
        await _resume(h)

    new = [_wire(_pcm16(level, 245)) for level in (0, LOUD, 0, 0)]
    (unit,), errors = await _heard(resume_behind_a_queued_append, {"type": "session.heartbeat"}, *new)

    assert errors == []
    old, silent, loud, tail, _ = np.split(_samples(unit), [320, 4_240, 8_160, 8_170])
    assert [bool(part.any()) for part in (old, silent, loud, tail)] == [True, False, True, True]


@pytest.mark.asyncio
async def test_a_new_connection_does_not_continue_audio_queued_behind_a_native_frame(monkeypatch) -> None:
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        h.envelope = RealtimeEnvelope()
        await _send(h, _wire(_pcm16(LOUD, 80)))
        await _send(h, _wire(_pcm16(LOUD, 80)))
        await _resume(h)
        await _send(h, _wire(_pcm16(0, 80)))
        for _ in range(2):
            await deliver(h, nvc_function_token=[12])
            await tick(h)

        frames = [np.array(decode_pcm_f32le(payload)) for payload in submitted_payloads(h)]
        assert [bool(frame.any()) for frame in frames] == [True, True, False]


class _SilenceFirstDetector(_SplitDetector):
    """Calls the first second of a longer append silence."""

    def process_segments(self, audio: bytes, *, fmt: str, sample_rate_hz: int | None):
        first, rest = super().process_segments(audio, fmt=fmt, sample_rate_hz=sample_rate_hz)
        silence = TurnDetectionResult(is_speech=False, speech_active=False)
        return [TurnDetectionSegment(first.audio, silence), rest] if rest.audio else [first]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("detector", "append_ms", "limit", "kept"),
    [(_SplitDetector(), 2000, 100_000, 16_000), (_SilenceFirstDetector(), 6000, 300_000, 0)],
    ids=["kept", "dropped"],
)
async def test_an_append_refused_only_in_part_ends_the_stream(detector, append_ms: int, limit: int, kept: int) -> None:
    """The detector splits an append after one second, and the limit has no room for the rest."""
    units, errors = await _heard(
        _typed(_pcm16(LOUD, append_ms), is_speech=True),
        _typed(_pcm16(0, 20), is_speech=True),
        commands.Commit(create_response=True),
        limit=limit,
        detector=detector,
        auto_response=False,
    )

    assert errors == ["input_backpressure"]
    assert not _samples(units[0])[kept:].any()


@pytest.mark.asyncio
async def test_an_append_submitted_only_in_part_ends_the_stream() -> None:
    """While the model is busy with the first second, the limit has no room for the second one."""

    async def loud_while_the_model_is_busy(h) -> None:
        h.port.submit_gate = asyncio.Event()
        h.submit(_typed(_pcm16(LOUD, 2000), is_speech=True))
        await h.settle(timeout_s=0.5)
        h.port.submit_gate.set()
        await h.settle()

    units, errors = await _heard(
        loud_while_the_model_is_busy, _typed(_pcm16(0), is_speech=True), limit=100_000, detector=_SplitDetector()
    )

    assert errors == ["input_backpressure"]
    assert [bool(_samples(unit).any()) for unit in units] == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("append", "in_pool"),
    [(_wire(_pcm16(LOUD, 200)), False), (_wire(_pcm16(LOUD, 201)), True), (_typed(_pcm16(LOUD, 20)), True)],
)
async def test_only_long_appends_of_a_front_end_are_resampled_in_the_pool(monkeypatch, append, in_pool: bool) -> None:
    h = await _open()
    streams = []

    async def offload(fn, *args, **kwargs):
        if fn is convert_input_audio_with_rate:
            streams.append(kwargs["stream"])
        return fn(*args, **kwargs)

    monkeypatch.setattr(h.runner, "offload", offload)
    try:
        await _send(h, append)
        assert len(streams) == in_pool
        assert h.runner.run.input_stream not in streams, "an append task can reset it while the pool works"
    finally:
        await close_harness(h)


@both_front_ends
@pytest.mark.asyncio
@pytest.mark.parametrize("append_ms", [20, 1000])
async def test_a_silent_append_does_not_interrupt_the_reply(append, append_ms: int) -> None:
    """The silent append starts with the end of the loud one, which must not count as new speech."""
    h = await _open()
    try:
        h.session.config.overlap_policy = "barge_in_on_speech"
        await _send(h, append(_pcm16(LOUD)))
        await _reply(h)
        reply = h.session.active_response_id
        assert reply is not None

        await _send(h, append(_pcm16(0, append_ms)))
        assert h.session.active_response_id == reply

        await _send(h, append(_pcm16(LOUD, append_ms)))
        assert h.session.active_response_id != reply
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [16_000, 48_000])
@pytest.mark.parametrize(
    ("level", "hints", "is_speech"),
    [
        (LOUD, {}, True),
        (LOUD, {"is_speech": False}, False),
        (LOUD, {"is_speech": 0}, True),
        (LOUD, {"overlap_silence_rms": 0.5, "vad": {"silence_rms": 0.001}}, False),
        (LOUD, {"vad": {"silence_rms": 0.5}}, False),
        (QUIET, {}, False),
        (QUIET, {"speech_probability": 0.9}, True),
        (QUIET, {"overlap_silence_rms": 0.001}, True),
    ],
)
async def test_the_sample_rate_does_not_change_the_speech_verdict(
    rate: int, level: int, hints: dict[str, object], is_speech: bool
) -> None:
    """The front end judges 16 kHz audio itself. The session judges the rest once it has resampled it."""
    assert await _verdict(np.full(rate, level, dtype="<i2"), rate, hints) is is_speech


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [16_000, 48_000])
async def test_the_session_sets_the_silence_level_at_every_rate(rate: int) -> None:
    assert await _verdict(np.full(rate, LOUD, dtype="<i2"), rate, {}, overlap_silence_rms=0.5) is False


@pytest.mark.asyncio
async def test_sound_that_resampling_removes_is_not_speech() -> None:
    whistle = LOUD * np.sin(2 * np.pi * 12_000 * np.arange(48_000) / 48_000)

    assert await _verdict(whistle.astype("<i2"), 48_000, {}) is False


@pytest.mark.asyncio
async def test_uneven_appends_keep_units_and_timestamps_on_the_clients_clock() -> None:
    """Two seconds of 48 kHz audio in 1024-sample appends, then a commit."""
    seconds = np.full(2 * 48_000, LOUD, dtype="<i2")
    h = await _open(extra_body={"clock": "input"})
    try:
        for start in range(0, seconds.size, 1024):
            h.submit(h.envelope.translate(_wire(seconds[start : start + 1024].tobytes(), rate=48_000)))
        await h.run(commands.Commit())
        assert len(h.port.submissions) == 2, "the commit must not add a unit for a few leftover samples"

        for _ in range(2):
            events = await h.deliver_and_settle(listen_output(h.stage0_request_id()), stage_id=0, segment_finished=True)
        assert events[-1].type == "input_audio_buffer.processed"
        assert (events[-1].audio_end_ms, events[-1].unit_end_ms) == (2000, 2000)
    finally:
        await close_harness(h)
