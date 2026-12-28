# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Malformed client values of a Sophon-Realtime v2 connection stay client errors (ValueError), never crashes."""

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


def chat_of(custom: dict) -> SimpleNamespace:
    session_config = SimpleNamespace(model_custom_options=custom)
    return SimpleNamespace(engine_client=SimpleNamespace(duplex_session_config=session_config))


def test_a_wrong_deployment_option_fails_when_the_handler_is_chosen() -> None:
    assert handler(chat_of({"fallback": 1.5})) is SophonRealtimeV2Connection
    with pytest.raises(ValueError):
        handler(chat_of({"turn_threshold": [0.7]}))
    with pytest.raises(ValueError):
        handler(chat_of({"lead": -0.1}))
