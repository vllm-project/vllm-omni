# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Malformed client values of a Sophon-Realtime v2 connection stay client errors (ValueError), never crashes."""

import asyncio
from types import SimpleNamespace

import pybase64 as base64
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.connection import (
    SophonRealtimeV2Connection,
    cancelled_response,
    decode_image,
    handler,
    mapping,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_a_data_url_without_data_is_a_client_error() -> None:
    with pytest.raises(ValueError):
        decode_image("data:image/png;base64")
    with pytest.raises(ValueError):
        decode_image("data:image/png;base64,not base64!")
    with pytest.raises(ValueError):
        decode_image(3)
    png = b"\x89PNG\r\n\x1a\n"
    assert decode_image("data:image/png;base64," + base64.b64encode(png).decode()) == png
    assert decode_image(base64.b64encode(png).decode()) == png


def test_a_field_sent_as_something_else_reads_as_empty() -> None:
    assert mapping({"rate": 16000}) == {"rate": 16000}
    assert mapping("audio/pcm") == {}
    assert mapping(None) == {}
    assert mapping(["x"]) == {}


def test_a_cancel_names_a_response_or_none_and_never_an_empty_id() -> None:
    assert cancelled_response({"type": "response.cancel"}) is None
    assert cancelled_response({"type": "response.cancel", "response_id": None}) is None
    assert cancelled_response({"type": "response.cancel", "response_id": "resp-1"}) == "resp-1"
    # Neither is "no id": read as one, they would stop whatever is playing.
    for response_id in ("", 123, ["resp-1"], False):
        with pytest.raises(ValueError):
            cancelled_response({"type": "response.cancel", "response_id": response_id})


def chat_of(custom: dict, stages: int = 3) -> SimpleNamespace:
    session_config = SimpleNamespace(model_custom_options=custom)
    engine = SimpleNamespace(duplex_session_config=session_config, stage_configs=[SimpleNamespace()] * stages)
    return SimpleNamespace(engine_client=engine)


def test_a_wrong_deployment_option_fails_when_the_handler_is_chosen() -> None:
    assert handler(chat_of({"fallback": 1.5})) is SophonRealtimeV2Connection
    with pytest.raises(ValueError):
        handler(chat_of({"turn_threshold": [0.7]}))
    with pytest.raises(ValueError):
        handler(chat_of({"lead": -0.1}))


def test_a_thinker_without_a_talker_is_refused_when_the_handler_is_chosen() -> None:
    with pytest.raises(ValueError, match="talker"):
        handler(chat_of({}, stages=1))


class Session:
    """What a connection asks of its session, recorded."""

    voice = "chelsie"

    def __init__(self) -> None:
        self.heard = 0
        self.configured: list[dict] = []
        self.answers: list[tuple[str, str]] = []

    async def hear(self, samples) -> None:
        self.heard += len(samples)

    def configure(self, **values) -> None:
        self.configured.append(values)

    async def answer_call(self, call_id: str, output: str) -> None:
        self.answers.append((call_id, output))


def connection() -> SophonRealtimeV2Connection:
    """A connection at 24 kHz without a socket: only what the event handlers use."""
    made = object.__new__(SophonRealtimeV2Connection)
    made.session = Session()
    made.voices = SimpleNamespace(voice=lambda name, default: name)
    made.input_rate = 24000
    made.resampler = None
    made.config = {"audio": {"input": {"format": {"rate": 24000}}}, "voice": "chelsie", "output_modalities": ["audio"]}
    return made


def second_of_audio() -> str:
    return base64.b64encode(b"\x01\x00" * 24000).decode()


def test_a_refused_update_changes_nothing() -> None:
    async def run():
        control = connection()
        await control.hear(second_of_audio())
        refused = connection()
        with pytest.raises(ValueError):
            # The rate is valid and the tools are not: nothing of the update takes effect.
            refused.update(
                {
                    "audio": {"input": {"format": {"rate": 8000}}, "output": {"voice": "brand"}},
                    "output_modalities": ["text"],
                    "tools": {},
                }
            )
        await refused.hear(second_of_audio())
        return control, refused

    control, refused = asyncio.run(run())
    assert refused.input_rate == 24000 and refused.config == control.config
    assert refused.session.configured == []
    # The next audio is read at the rate that was in force, as in a stream the update never interrupted.
    assert refused.session.heard == control.session.heard > 0


@pytest.mark.parametrize("tools", [{}, "get_weather", [1], ["get_weather"], [{"name": "get_weather"}, None]])
def test_tools_that_are_not_tool_objects_refuse_the_update(tools) -> None:
    made = connection()
    with pytest.raises(ValueError):
        made.update({"audio": {"input": {"format": {"rate": 8000}}}, "tools": tools})
    assert made.input_rate == 24000 and made.session.configured == []


def test_an_update_that_is_accepted_takes_effect_as_a_whole() -> None:
    made = connection()
    made.update({"audio": {"input": {"format": {"rate": 8000}}}, "voice": "brand", "output_modalities": ["text"]})
    assert made.input_rate == 8000 and made.config["audio"]["input"]["format"]["rate"] == 8000
    assert made.config["voice"] == "brand" and made.config["output_modalities"] == ["text"]
    assert made.session.configured[0]["voice"] == "brand"


def test_a_malformed_function_output_is_a_client_error() -> None:
    async def run():
        made = connection()
        for item in (["x"], "x", 3, {"type": "message"}):
            with pytest.raises(ValueError):
                await made.carry_out({"type": "conversation.item.create", "item": item})
        assert made.session.answers == []
        # A valid output after them is accepted.
        output = {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}
        await made.carry_out({"type": "conversation.item.create", "item": output})
        return made

    assert asyncio.run(run()).session.answers == [("call_1", "sunny")]
