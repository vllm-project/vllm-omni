# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duo chunk projection and cancellation at the public duplex plugin boundary."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pybase64 as base64
import pytest

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
from vllm_omni.engine.duplex.events import AudioDelta
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, DuplexRuntimeConfigError
from vllm_omni.engine.duplex.realtime_events import RealtimeProjectionState, project_internal_event
from vllm_omni.model_executor.models.duo.duplex.av_output import encode_av_chunk, sample_boundary
from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
from vllm_omni.model_executor.models.duo.duplex.session import DuoChunkState
from vllm_omni.model_executor.models.duo.h50_connector import H50Connector
from vllm_omni.protocol.realtime.session import RealtimeInputDefaults

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _open(plugin, epoch):
    state = plugin.create_session_state()
    state.request_id = duplex_resource_request_id(DuplexFence("call", epoch), "stage0")
    state.session_id = plugin.model_state_session_key("call", epoch)
    state.fence = epoch
    state.capacity = asyncio.Semaphore(0)
    plugin.data_plane.bind_state(state.request_id, state)
    return state


def _output(plugin, state, index, *, final=False):
    child_id = f"{state.request_id}-block{index}"
    chunk = DuoChunkState(
        child_id, state.request_id, state, state.session_id, state.fence, index, state.tenant, "<wait>", final=final
    )
    state.inflight[index] = child_id
    plugin.data_plane.bind_state(child_id, chunk)
    samples = sample_boundary(index + 1) - sample_boundary(index)
    payload = encode_av_chunk(np.zeros((17, 8, 8, 3), dtype=np.uint8), np.zeros((2, samples)), index)
    return SimpleNamespace(
        request_id=child_id,
        stage_id=plugin.codec_stage_id,
        custom_output={
            "payload": payload,
            "metadata": {"session_id": state.session_id, "fence": state.fence, "block": index},
        },
    )


def test_continuous_av_duration_survives_first_response_creation():
    plugin = DuoDuplexPlugin(None)
    state = _open(plugin, 0)
    elapsed = 0
    projection = RealtimeProjectionState(
        session_id="call", model="duo", defaults=RealtimeInputDefaults(output_sample_rate_hz=32000)
    )
    project_internal_event(projection, {"type": "response.created", "response_id": "response-1"})
    for index in range(3):
        output = _output(plugin, state, index, final=index == 2)
        (result,) = plugin.data_plane.project(
            {"data_plane_outputs": [output]},
            context=DuplexDataPlaneContext(epoch=0, active_response_id=None if index == 0 else "response-1"),
        )
        elapsed = result["audio_duration_ms"] + (0 if result.get("audio_duration_is_cumulative") else elapsed)
        assert elapsed == sample_boundary(index + 1) * 1000 // 32000
        assert result["video"]["chunk_index"] == index
        assert len(result["video"]["frames"]) == 17 and result["channels"] == 2
        assert result["end_of_turn"] == (index == 2)
        events = project_internal_event(
            projection,
            dict(
                result,
                type="response.output_audio.delta",
                response_id="response-1",
                audio=result["audio_data"],
                format=result["audio_format"],
                audio_duration_ms=elapsed,
            ),
        )
        wire = next(event.to_realtime() for event in events if isinstance(event, AudioDelta))
        assert wire["video"] == result["video"] and wire["channels"] == 2
        assert wire["delta"] == result["audio_data"] and wire["metadata"]["audio_duration_ms"] == elapsed
        plugin.data_plane.close_stream(output.request_id)
        assert not plugin.data_plane.is_terminal(state.request_id)


@pytest.mark.parametrize("pending", [False, True])
def test_cancel_drops_old_output_and_reopen_starts_at_block_zero(pending):
    plugin = DuoDuplexPlugin(None)
    state = _open(plugin, 0)
    state.connector = H50Connector(state.request_id, state.fence)
    if pending:
        late = _output(plugin, state, 0)
    plugin.data_plane.close_stream(state.request_id)
    assert state.connector.closed
    assert not plugin.data_plane.states
    if pending:
        assert (
            list(plugin.data_plane.project({"data_plane_outputs": [late]}, context=DuplexDataPlaneContext(epoch=1)))
            == []
        )
    reopened = _open(plugin, 1)
    output = _output(plugin, reopened, 0)
    (result,) = plugin.data_plane.project({"data_plane_outputs": [output]}, context=DuplexDataPlaneContext(epoch=1))
    assert result["video"]["chunk_index"] == 0
    plugin.data_plane.close_session("call")
    assert not plugin.data_plane.states and not plugin.data_plane.requests


def test_clean_commit_handoff_keeps_geometry_and_final_flag():
    plugin = DuoDuplexPlugin(None)
    state = _open(plugin, 0)
    state.reference = np.zeros((24, 1, 24, 20))
    codec_output = _output(plugin, state, 0, final=True)
    payload = {"video_latent": object(), "audio_latent": object()}
    output = SimpleNamespace(
        request_id=codec_output.request_id,
        custom_output={
            "payload": payload,
            "metadata": {
                "session_id": state.session_id,
                "fence": state.fence,
                "block": 0,
                "denoise_nfe": 4,
                "phase": "clean_committed",
                "commit_nfe": 1,
            },
        },
    )
    plan = plugin.plan_partial_stage_output(None, plugin.realization_stage_id, 0, output, None)
    assert plan.forward and plan.is_final_update
    assert plan.output.custom_output["realization_codec_route"] == {
        "height": 384,
        "width": 320,
        "tenant": state.tenant,
        "final": True,
    }
    assert plan.output.custom_output["payload"] is payload
    plugin.data_plane.close_stream(state.request_id)
    stale_plan = plugin.plan_partial_stage_output(None, plugin.realization_stage_id, 0, output, None)
    assert not stale_plan.forward


def test_mrv2_binds_computed_input_rows_before_buffer_reuse(monkeypatch):
    import torch

    from vllm_omni.model_executor.models.duo.model_state import DuoIntentModelState
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState

    state = object.__new__(DuoIntentModelState)
    state.model = SimpleNamespace()
    batch = SimpleNamespace(
        num_reqs=1,
        input_ids=torch.tensor([10, 11, 99, 99]),
        positions=torch.tensor([[0, 1, 9, 9]] * 3),
        num_scheduled_tokens=np.array([2]),
        num_computed_tokens_np=np.array([3]),
    )
    action = dict(start=3, limit=4, wait=20, speak=21, eos=22)
    buffers = [dict(sampling_params=SimpleNamespace(extra_args={"realization_action": action}))]
    monkeypatch.setattr(OmniModelState, "prepare_inputs", lambda *args: dict(model_intermediate_buffer=buffers))
    hidden = torch.zeros(4, 2)
    monkeypatch.setattr(OmniModelState, "postprocess_model_output", lambda *args: (hidden, {"h50": hidden}))
    state.prepare_inputs(batch, None)
    batch.input_ids.fill_(88)
    batch.positions.fill_(88)
    result_hidden, payload = state.postprocess_model_output(None, batch, None)
    assert result_hidden is hidden and payload["h50"] is hidden
    assert payload["realization_token_ids"].tolist() == [10, 11]
    assert payload["realization_positions"].tolist() == [[0, 0, 0], [1, 1, 1]]
    tokens, controls = state.model._realization_action_rows
    assert tokens.tolist() == [11] and controls.tolist() == [[2, 4, 20, 21, 22]]


def test_codec_completion_releases_next_commit_during_active_response():
    from vllm_omni.engine.duplex.session.helpers import next_commit_allowed

    plugin = DuoDuplexPlugin(None)
    session = SimpleNamespace(active_response_id="response-1", capabilities=plugin.capabilities(max_sessions=1))
    for stage_id in (0, 1, 2):
        released = plugin.release_concurrent_turn_requests(
            stage_id=stage_id, segment_finished=True, output=None, context=None
        )
        assert next_commit_allowed(session, None, concurrent_turn_requests_released=released) == (stage_id == 2)


def test_duplex_output_preserves_ordered_av_blocks():
    from io import BytesIO

    from PIL import Image

    from vllm_omni.clients.duplex import wrap_event

    state = RealtimeProjectionState(
        session_id="av",
        model="test-model",
        defaults=RealtimeInputDefaults(output_sample_rate_hz=32000),
    )
    counts = []
    for index in range(3):
        samples = sample_boundary(index + 1) - sample_boundary(index)
        counts.append(samples)
        rgb = np.stack([np.full((8, 8, 3), n * 10, dtype=np.uint8) for n in range(17)])
        wave = np.stack((np.full(samples, 0.25), np.full(samples, -0.25)))
        packet = encode_av_chunk(rgb, wave, index)
        events = project_internal_event(
            state,
            {
                "type": "response.output_audio.delta",
                "audio": packet["audio_data"],
                "format": packet["audio_format"],
                "sample_rate_hz": packet["sample_rate_hz"],
                "video": packet["video"],
                "channels": packet["channels"],
            },
        )
        event = next(event for event in events if isinstance(event, AudioDelta)).to_realtime()
        assert event["video"]["chunk_index"] == index
        assert set(event["video"]) == {"chunk_index", "codec", "frames"}
        frames = event["video"]["frames"]
        assert [Image.open(BytesIO(base64.b64decode(frame))).getpixel((0, 0))[0] for frame in frames] == list(
            range(0, 170, 10)
        )
        assert event["channels"] == 2
        assert event["sample_rate_hz"] == 32000
        assert event["delta"] == packet["audio_data"]
        assert len(base64.b64decode(event["delta"])) == 4 * samples
        received = wrap_event(event)
        assert received.raw["video"] == packet["video"] and received.raw["channels"] == 2
        assert received.audio == base64.b64decode(packet["audio_data"])

    assert counts == [22667, 22667, 22666]
    assert sum(counts) == 68000


@pytest.mark.parametrize(
    "overrides",
    [
        {"response_format": "wav"},
        {"speed": 2.0},
        {"extra_body": {"realtime_audio": {"output": {"format": "g711_ulaw"}}}},
        {"extra_body": {"realtime_audio": {"output": {"format": "audio/pcm;rate=24000"}}}},
    ],
)
def test_av_format_rejected_at_model_boundary(overrides):
    plugin = DuoDuplexPlugin(None)
    config = DuplexSessionConfig(**{"response_format": "pcm16", **overrides})
    with pytest.raises(DuplexRuntimeConfigError, match="requires"):
        plugin.runtime_config_for_update(config, {})


@pytest.mark.parametrize("fmt", ["g711_ulaw", "g711_alaw", {"type": "audio/pcm", "rate": 24000}])
@pytest.mark.parametrize("nested_pcm", [False, True])
@pytest.mark.parametrize("update", [False, True])
def test_top_level_av_format_rejected_before_format_mapping(fmt, nested_pcm, update):
    plugin = DuoDuplexPlugin(None)
    payload: dict[str, object] = {"output_audio_format": fmt}
    if nested_pcm:
        payload["audio"] = {"output": {"format": {"type": "audio/pcm", "rate": 32000}}}
    if update:
        config = DuplexSessionConfig.from_realtime({"output_audio_format": "pcm16"})
        plugin.runtime_config_for_update(config, {})
        config.apply_realtime_update(payload)
    else:
        config = DuplexSessionConfig.from_realtime(payload)
    assert config.response_format == "pcm"
    with pytest.raises(DuplexRuntimeConfigError, match="requires"):
        plugin.runtime_config_for_update(config, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [False, True])
async def test_failed_reference_load_can_be_retried(tmp_path, monkeypatch, missing):
    import json

    import torch
    from transformers import AutoProcessor, AutoTokenizer

    from vllm_omni.model_executor.models.duo.duplex import plugin as module

    path = tmp_path / "reference.pt"
    if not missing:
        torch.save(torch.zeros(1), path)
    options = dict(
        processor="processor", tokenizer="tokenizer", intent_protocol_manifest="protocol", reference_latent=str(path)
    )
    config_path = tmp_path / "session.json"
    config_path.write_text(json.dumps(options))
    monkeypatch.setenv("VLLM_OMNI_DUO_SESSION_CONFIG", str(config_path))
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 10)
    processor = object()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda path: tokenizer)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda path: processor)
    monkeypatch.setattr(module, "bind_intent_protocol", lambda *args: None)
    plugin = DuoDuplexPlugin(None)
    config = DuplexSessionConfig(response_format="pcm16")
    model_config = SimpleNamespace(max_model_len=8192, hf_config=SimpleNamespace())
    with pytest.raises(FileNotFoundError if missing else DuplexRuntimeConfigError):
        await plugin.prepare_runtime_config(config, model_config=model_config)
    assert plugin.processor is plugin.tokenizer is plugin.reference is None
    assert not hasattr(plugin, "max_rows")

    torch.save(torch.zeros(24, 1, 24, 20), path)
    await plugin.prepare_runtime_config(config, model_config=model_config)
    assert plugin.processor is processor and plugin.tokenizer is tokenizer
    assert plugin.max_rows == 8192 and plugin.eos == 10
