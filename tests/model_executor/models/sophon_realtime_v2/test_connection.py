# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Malformed client values of a Sophon-Realtime v2 connection stay client errors (ValueError), never crashes."""

import pybase64 as base64
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.connection import decode_image, mapping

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
