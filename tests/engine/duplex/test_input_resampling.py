# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Every way into a duplex session resamples its appends as one stream per input buffer.

Each test sends a loud append at 24 kHz and then a silent one. The silent one
starts with the end of the loud audio only if both belong to the same stream.
"""

import numpy as np
import pybase64 as base64
import pytest

from tests.engine.duplex.test_session_runner import close_harness, open_harness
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
        ({"type": "barge_in"}, False),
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
def test_only_commands_that_end_the_input_buffer_start_a_new_stream(event: dict[str, object], continues: bool) -> None:
    stream = PCM16InputStream()
    translate_realtime_command(_wire_append(LOUD), input_stream=stream)
    translate_realtime_command(event, input_stream=stream)

    assert _continues(translate_realtime_command(_wire_append(SILENT), input_stream=stream)) is continues


def test_each_websocket_connection_has_its_own_stream() -> None:
    envelope = RealtimeEnvelope()
    envelope.translate(_wire_append(LOUD))

    assert not _continues(RealtimeEnvelope().translate(_wire_append(SILENT)))
    assert _continues(envelope.translate(_wire_append(SILENT)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "continues"),
    [(None, True), (commands.ClearInput(), False), (commands.CancelInput(), False), (commands.Commit(), False)],
)
async def test_typed_pcm16_appends_reach_the_model_as_one_stream(command, continues: bool) -> None:
    def append(pcm16: bytes) -> commands.AppendAudio:
        return commands.AppendAudio(audio=pcm16, format="pcm16", sample_rate_hz=RATE, is_speech=True)

    h = await open_harness()
    try:
        await h.run(append(LOUD))
        assert len(h.port.submissions) == 1, "a whole second must run without waiting for the next append"
        if command is not None:
            await h.run(command)
        await h.run(append(SILENT))

        payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        samples = np.frombuffer(base64.b64decode(payload["audio"]), dtype="<f4")
        assert (samples.size, bool(samples[:10].any()), bool(samples[20:].any())) == (16_000, continues, False)
    finally:
        await close_harness(h)
