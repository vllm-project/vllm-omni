# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from base64 import b64encode
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
from PIL import Image, UnidentifiedImageError
from vllm import SamplingParams
from vllm.multimodal import image
from vllm.v1.core.sched.utils import check_stop

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import (
    OPTIONS_KEY,
    MiniCPMO55DuplexPlugin,
    ToolProtocol,
    _grid_from_frame,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_cancel_instead_of_resident_interruption():
    assert MiniCPMO55DuplexPlugin(lambda *args: None).interruption_payload() is None


def test_short_silence_stays_buffered_after_the_first_audio_window():
    buffer = MiniCPMO55DuplexPlugin(lambda *args: None).create_session_state().audio_buffer
    audio = {"format": "pcm_f32le", "sample_rate_hz": 16000, "is_speech": False}
    first = buffer.prepare_append(
        {**audio, "audio": b64encode(bytes(16000 * 4)).decode()}, operation_id="first", chunk_period_ms=1000
    )
    assert first is not None
    first.commit()
    tail = buffer.prepare_append(
        {**audio, "audio": b64encode(bytes(4800 * 4)).decode()}, operation_id="tail", chunk_period_ms=1000
    )
    assert tail is None
    assert not buffer.supports_silent_tail_padding
    assert not buffer.can_pad_silent_tail(chunk_period_ms=1000)
    assert buffer.prepare_silent_tail(operation_id="pad", chunk_period_ms=1000) is None
    assert buffer.pending_byte_count == 4800 * 4


def test_stop_ids_replace_scheduler_cache():
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    original = SamplingParams(stop_token_ids=[7, 8])
    original.all_stop_token_ids.add(9)
    runtime = {"duplex_stage_sampling_params": {"0": {"stop_token_ids": [10]}}}
    (params,) = plugin.configure_sampling_params(runtime_config=runtime, defaults=(original,))
    assert original.all_stop_token_ids == {7, 8, 9}
    assert original.stop_token_ids_set == {7, 8}
    for decoded in (params, msgspec.msgpack.decode(msgspec.msgpack.encode(params), type=SamplingParams)):
        assert decoded.all_stop_token_ids == {9, 10}
        request = SimpleNamespace(
            sampling_params=decoded,
            pooling_params=None,
            num_tokens=3,
            num_output_tokens=1,
            max_tokens=10,
            output_token_ids=[7],
        )
        assert not check_stop(request, 100)
        request.output_token_ids.append(10)
        assert check_stop(request, 100)
        assert request.stop_reason == 10


@pytest.fixture
def plugin_with_tokenizer(monkeypatch):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    monkeypatch.setattr(
        plugin,
        "_tokenizer_for",
        AsyncMock(
            return_value=SimpleNamespace(encode=lambda text, **kwargs: [1], convert_tokens_to_ids=lambda token: 1)
        ),
    )
    return plugin


@pytest.mark.asyncio
async def test_window_boundary_ids_removed_on_create_and_update(plugin_with_tokenizer):
    plugin = plugin_with_tokenizer
    config = DuplexSessionConfig(modalities=("text",))
    runtime = await plugin.prepare_runtime_config(config)
    assert "duplex_boundary_token_ids" not in runtime

    inherited = {**runtime, "duplex_boundary_token_ids": [1, 2]}
    updated = plugin.runtime_config_for_update(config, inherited)
    assert "duplex_boundary_token_ids" not in updated


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
async def test_temperature_and_concurrent_protocol(monkeypatch, with_tools, plugin_with_tokenizer):
    plugin = plugin_with_tokenizer
    protocol = SimpleNamespace(context=lambda *args: ([1], [2]), stop=3)
    factory = Mock(return_value=protocol)
    monkeypatch.setattr(ToolProtocol, "from_model", factory)
    tools = {"realtime_tools": [{"type": "function", "name": "lookup"}]} if with_tools else {}

    def config(**extra):
        return DuplexSessionConfig(modalities=("text",), extra_body={**tools, **extra})

    first = config(temperature=0.2)
    first.temperature = 0.4
    runtime, _ = await asyncio.gather(plugin.prepare_runtime_config(first), plugin.prepare_runtime_config(config()))
    assert factory.call_count == int(with_tools)
    assert runtime[OPTIONS_KEY]["temperature"] == 0.4
    runtime = plugin.runtime_config_for_update(config(temperature=0.3), runtime)
    assert runtime[OPTIONS_KEY]["temperature"] == 0.3
    runtime = plugin.runtime_config_for_update(config(), runtime)
    for params in (runtime[OPTIONS_KEY], runtime["duplex_stage_sampling_params"]["0"]):
        assert params["temperature"] == (0.0 if with_tools else 0.7)


def test_planner_respects_serving_image_formats(monkeypatch):
    buffer = BytesIO()
    Image.new("RGB", (1280, 720)).save(buffer, format="PNG")
    frame = b64encode(buffer.getvalue()).decode("ascii")
    assert _grid_from_frame(frame) == (24, 44)
    monkeypatch.setattr(image, "ALLOWED_IMAGE_FORMATS", ("JPEG",))
    with pytest.raises(UnidentifiedImageError):
        _grid_from_frame(frame)
