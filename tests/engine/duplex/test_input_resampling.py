# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Every way into a duplex session resamples its appends as one stream per input buffer.

Each test sends a loud append at 24 kHz and then a silent one. The silent one
starts with the end of the loud audio only if both belong to the same stream.
"""

import numpy as np
import pybase64 as base64
import pytest

from tests.engine.duplex.test_session_runner import close_harness, listen_output, open_harness, tts_output
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command
from vllm_omni.entrypoints.duplex.realtime_input import RealtimeEnvelope
from vllm_omni.protocol.duplex import PCM16InputStream

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

RATE = 24_000
LOUD = np.full(RATE, 8000, dtype="<i2").tobytes()
SILENT = bytes(len(LOUD))


def _wire_append(pcm16: bytes) -> dict[str, object]:
    audio = base64.b64encode(pcm16).decode("ascii")
    return {"type": "input_audio_buffer.append", "audio": audio, "sample_rate_hz": RATE}


def _continues(command: commands.DuplexCommand) -> bool:
    assert isinstance(command, commands.AppendAudio)
    samples = np.frombuffer(command.audio, dtype="<f4")
    assert samples.size == 16_000
    return bool(samples[:10].any())


@pytest.mark.parametrize(
    ("event", "continues"),
    [
        ({"type": "input_audio_buffer.commit"}, False),
        ({"type": "input.commit"}, False),
        ({"type": "input_audio_buffer.clear"}, False),
        ({"type": "input.cancel"}, False),
        ({"type": "barge_in"}, True),
        ({"type": "turn.signal", "event": "input.cancel"}, False),
        ({"type": "response.cancel"}, True),
        ({"type": "session.heartbeat"}, True),
        (
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_audio", "audio": base64.b64encode(SILENT).decode("ascii")}],
                },
            },
            True,
        ),
    ],
)
def test_only_commands_that_always_end_the_input_buffer_start_a_new_stream(
    event: dict[str, object], continues: bool
) -> None:
    stream = PCM16InputStream()
    translate_realtime_command(_wire_append(LOUD), input_stream=stream)
    translate_realtime_command(event, input_stream=stream)

    assert _continues(translate_realtime_command(_wire_append(SILENT), input_stream=stream)) is continues


def test_each_websocket_connection_has_its_own_stream() -> None:
    envelope = RealtimeEnvelope()
    envelope.translate(_wire_append(LOUD))

    assert not _continues(RealtimeEnvelope().translate(_wire_append(SILENT)))
    assert _continues(envelope.translate(_wire_append(SILENT)))


def test_two_interleaved_connections_decode_like_each_one_alone() -> None:
    def decoded(appends: np.ndarray):
        envelope = RealtimeEnvelope()
        return (envelope.translate(_wire_append(pcm16.tobytes())).audio for pcm16 in appends)

    speakers = np.random.default_rng(0).integers(-9000, 9000, (2, 10, 480), dtype="<i2")

    interleaved = zip(*(decoded(appends) for appends in speakers))

    assert [list(audio) for audio in zip(*interleaved)] == [list(decoded(appends)) for appends in speakers]


@pytest.mark.parametrize(("accepted", "rate"), [(True, 48_000), (False, RATE)])
def test_a_session_update_changes_the_stream_only_once_it_is_accepted(accepted: bool, rate: int) -> None:
    def session(rate_hz: int) -> dict[str, object]:
        return {"audio": {"input": {"format": {"type": "audio/pcm", "rate": rate_hz}}}}

    def append(pcm16: bytes) -> commands.DuplexCommand:
        audio = base64.b64encode(pcm16).decode("ascii")
        return envelope.translate({"type": "input_audio_buffer.append", "audio": audio})

    envelope = RealtimeEnvelope()
    envelope.apply_accepted_session(session(RATE))
    append(LOUD)
    envelope.translate({"type": "session.update", "session": session(48_000)})
    if accepted:
        envelope.apply_accepted_session(session(48_000))

    assert _continues(append(bytes(2 * rate))) is not accepted


def _typed_append(pcm16: bytes) -> commands.AppendAudio:
    return commands.AppendAudio(audio=pcm16, format="pcm16", sample_rate_hz=RATE)


@pytest.mark.asyncio
@pytest.mark.parametrize("append_ms", [20, 1000])
@pytest.mark.parametrize("typed", [False, True], ids=["wire", "typed"])
async def test_a_silent_append_does_not_interrupt_the_reply(typed: bool, append_ms: int) -> None:
    """The silent append starts with the end of the loud one, which must not count as new speech."""
    envelope = RealtimeEnvelope()
    size = 2 * RATE * append_ms // 1000

    def append(pcm16: bytes) -> commands.DuplexCommand:
        return _typed_append(pcm16) if typed else envelope.translate(_wire_append(pcm16))

    h = await open_harness()
    try:
        h.session.config.overlap_policy = "barge_in_on_speech"
        await h.run(append(LOUD))
        await h.deliver_and_settle(tts_output(h.stage0_request_id(), text="hi", samples=2400), stage_id=1)
        reply = h.session.active_response_id
        assert reply is not None

        await h.run(append(SILENT[:size]))
        assert h.session.active_response_id == reply

        await h.run(append(LOUD[:size]))
        assert h.session.active_response_id != reply
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_uneven_appends_keep_units_and_timestamps_on_the_clients_clock() -> None:
    """Two seconds of 48 kHz audio in 1024-sample appends, then a commit."""
    envelope = RealtimeEnvelope()
    seconds = np.full(2 * 48_000, 8000, dtype="<i2")
    h = await open_harness(extra_body={"clock": "input"})
    try:
        for start in range(0, seconds.size, 1024):
            append = _wire_append(seconds[start : start + 1024].tobytes()) | {"sample_rate_hz": 48_000}
            h.submit(envelope.translate(append))
        await h.run(envelope.translate({"type": "input_audio_buffer.commit"}))
        assert len(h.port.submissions) == 2, "the commit must not add a unit for a few leftover samples"

        for _ in range(2):
            events = await h.deliver_and_settle(listen_output(h.stage0_request_id()), stage_id=0, segment_finished=True)
        assert events[-1].type == "input_audio_buffer.processed"
        assert (events[-1].audio_end_ms, events[-1].unit_end_ms) == (2000, 2000)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "continues"),
    [
        (None, True),
        (commands.ClearInput(), False),
        (commands.CancelInput(), False),
        (commands.Commit(), False),
        (commands.AppendAudio(audio=bytes(4 * 16_000), format="pcm_f32le", sample_rate_hz=16_000), False),
    ],
)
async def test_typed_pcm16_appends_reach_the_model_as_one_stream(command, continues: bool) -> None:
    h = await open_harness()
    try:
        await h.run(_typed_append(LOUD))
        assert len(h.port.submissions) == 1, "a whole second must run without waiting for the next append"
        if command is not None:
            await h.run(command)
        await h.run(_typed_append(SILENT))

        payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        samples = np.frombuffer(base64.b64decode(payload["audio"]), dtype="<f4")
        assert (samples.size, bool(samples[:10].any()), bool(samples[20:].any())) == (16_000, continues, False)
    finally:
        await close_harness(h)
