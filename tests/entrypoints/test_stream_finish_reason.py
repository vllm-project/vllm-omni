# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for multi-modal streaming finish_reason behavior (commit 44c799bc).

Verifies that the /v1/chat/completions streaming endpoint emits exactly one
finish_reason="stop" per choice when multiple output modalities (text, audio)
are active, complying with the OpenAI streaming spec.

Key invariants tested:
  - Single modality (text only): last chunk carries finish_reason="stop"
  - Multi-modality (text+audio): only the final modality chunk carries
    finish_reason="stop"; earlier finishing modalities emit finish_reason=null
  - n>1 with multi-modality: each choice independently tracks its own
    modality state, so each choice gets exactly one "stop"
  - Engine skips a declared modality: fallback stop chunk is emitted at
    stream end so the client always receives finish_reason="stop"
  - voice/speaker parameter compatibility in chat completions
"""

import base64
import time
from unittest.mock import MagicMock

import pytest
import torch
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.outputs import CompletionOutput, RequestOutput

from tests.helpers.serving_chat import (
    build_serving_chat,
    collect_stream,
    make_request,
    make_text_omni_output,
    parse_sse_chunks,
)
from vllm_omni.engine.orchestrator import _build_terminal_empty_output
from vllm_omni.entrypoints.client_request_state import ClientRequestState
from vllm_omni.entrypoints.openai.protocol.chat_completion import OmniChatCompletionResponse
from vllm_omni.model_executor.stage_input_processors.forced_aligner import TIMESTAMPS_MODALITY
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import SPEECH_SKIPPED_KEY

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_audio_omni_output(
    request_id: str = "test-req",
    index: int = 0,
    num_prompt_tokens: int = 3,
    stage_id: int | None = None,
    replica_id: int | None = None,
    audio_samples: int = 0,
) -> OmniRequestOutput:
    """Build an OmniRequestOutput for audio (no torch dependency)."""
    completion = CompletionOutput(
        index=index,
        text="",
        token_ids=[],
        cumulative_logprob=0.0,
        logprobs=None,
        finish_reason="stop",
        stop_reason=None,
    )
    if audio_samples > 0:
        completion.multimodal_output = {
            "audio": [MagicMock(numel=MagicMock(return_value=audio_samples))],
            "sr": 24000,
        }
    res = RequestOutput(
        request_id=request_id,
        prompt="test",
        prompt_token_ids=list(range(num_prompt_tokens)),
        prompt_logprobs=None,
        outputs=[completion],
        finished=True,
    )
    return OmniRequestOutput.from_stage_output(
        res,
        request_id=request_id,
        stage_id=stage_id,
        replica_id=replica_id,
        final_output_type="audio",
        finished=True,
    )


# ---------------------------------------------------------------------------
# Tests: finish_reason correctness
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_modality_text_only_one_stop():
    """Text-only streaming: exactly one chunk has finish_reason='stop'."""
    serving_chat = build_serving_chat()
    request = make_request(modalities=["text"])

    async def result_generator():
        yield make_text_omni_output(text="he", token_ids=[10, 11], finish_reason=None)
        yield make_text_omni_output(text="llo", token_ids=[12], finish_reason="stop")

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    finish_reasons = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices")]

    assert finish_reasons[-1] == "stop"
    assert finish_reasons.count("stop") == 1
    for fr in finish_reasons[:-1]:
        assert fr is None


@pytest.mark.asyncio
async def test_multi_modal_text_audio_only_last_stop():
    """text+audio: text finish sends finish_reason=null, audio sends stop."""
    serving_chat = build_serving_chat()
    request = make_request(modalities=["text", "audio"])

    async def result_generator():
        yield make_text_omni_output(text="he", token_ids=[10, 11], finish_reason=None)
        yield make_text_omni_output(text="llo", token_ids=[12], finish_reason="stop")
        yield _make_audio_omni_output()

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    finish_reasons = [ch["finish_reason"] for c in chunks for ch in c.get("choices", [])]

    assert finish_reasons.count("stop") == 1
    assert finish_reasons[-1] == "stop"

    # The text finish chunk must have finish_reason=None
    for idx, c in enumerate(chunks):
        for ch in c.get("choices", []):
            if c.get("modality") == "text" and ch.get("delta", {}).get("content") == "lo":
                assert ch["finish_reason"] is None


@pytest.mark.asyncio
async def test_multi_modal_n2_independent_per_choice():
    """n=2 with text+audio: each choice gets exactly one stop, at the end."""
    serving_chat = build_serving_chat()
    request = make_request(modalities=["text", "audio"], n=2)

    async def result_generator():
        yield make_text_omni_output(text="A", token_ids=[10], finish_reason=None, index=0)
        yield make_text_omni_output(text="B", token_ids=[20], finish_reason=None, index=1)
        yield make_text_omni_output(text="", token_ids=[11], finish_reason="stop", index=0)
        yield make_text_omni_output(text="", token_ids=[21], finish_reason="stop", index=1)
        yield _make_audio_omni_output(index=0)
        yield _make_audio_omni_output(index=1)

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    per_choice: dict[int, list] = {}
    for c in chunks:
        for ch in c.get("choices", []):
            per_choice.setdefault(ch["index"], []).append(ch["finish_reason"])

    for idx, reasons in per_choice.items():
        assert reasons.count("stop") == 1, f"Choice {idx} has {reasons.count('stop')} stops"
        assert reasons[-1] == "stop", f"Choice {idx} last reason is {reasons[-1]}"


@pytest.mark.asyncio
async def test_single_modality_audio_only_one_stop():
    """Audio-only streaming: the audio chunk carries finish_reason='stop'."""
    serving_chat = build_serving_chat()
    request = make_request(modalities=["audio"])

    async def result_generator():
        yield _make_audio_omni_output()

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    finish_reasons = [ch["finish_reason"] for c in chunks for ch in c.get("choices", [])]

    assert finish_reasons.count("stop") == 1
    assert finish_reasons[-1] == "stop"


@pytest.mark.parametrize(
    ("output_replica_id", "pool_replica_id", "expected_replica_id", "pool_lookup"),
    [
        (7, None, 7, False),
        (None, 5, 5, True),
    ],
)
@pytest.mark.asyncio
async def test_streaming_audio_metrics_resolve_replica_id(
    monkeypatch,
    output_replica_id,
    pool_replica_id,
    expected_replica_id,
    pool_lookup,
):
    import vllm_omni.entrypoints.openai.serving_chat as serving_chat_mod

    serving_chat = build_serving_chat()
    del serving_chat._create_audio_choice
    request = make_request(modalities=["audio"], n=2)
    req_state = ClientRequestState(
        request_id="internal-req",
        external_request_id="test-req",
    )
    req_state.request_arrival_ts = time.time() - 1.0
    serving_chat.engine_client.request_states = {"internal-req": req_state}
    serving_chat.engine_client.mod_metrics = object()
    serving_chat.engine_client.engine = MagicMock()
    serving_chat.engine_client.engine.stage_pools = [MagicMock(), MagicMock(), MagicMock()]
    serving_chat.engine_client.engine.stage_pools[2].get_bound_replica_id.return_value = pool_replica_id

    first_packet_calls = []
    finalize_calls = []

    def fake_observe_audio_first_packet(*args, **kwargs):
        first_packet_calls.append(kwargs)

    def fake_observe_audio_streaming_finalize(*args, **kwargs):
        finalize_calls.append(kwargs)

    monkeypatch.setattr(serving_chat_mod, "observe_audio_first_packet", fake_observe_audio_first_packet)
    monkeypatch.setattr(serving_chat_mod, "observe_audio_streaming_finalize", fake_observe_audio_streaming_finalize)

    first_audio = _make_audio_omni_output(stage_id=2, replica_id=output_replica_id)
    first_audio.outputs = [_make_audio_omni_output(index=index).outputs[0] for index in range(2)]
    first_audio.outputs[0].multimodal_output = {"audio": torch.zeros(0), "sr": 24000}
    first_audio.outputs[1].multimodal_output = {"audio": torch.zeros(2400), "sr": 24000}
    next_audio = _make_audio_omni_output(stage_id=2, replica_id=8)
    next_audio.outputs[0].multimodal_output = {"audio": torch.zeros(2400), "sr": 24000}
    rejected_audio = _make_audio_omni_output(stage_id=2, replica_id=9)
    rejected_audio.outputs[0].multimodal_output = {"audio": torch.zeros(2400), "audio_layout": "unknown"}
    calls_before_audio = []
    timestamps_before_audio = []

    async def result_generator():
        yield _make_audio_omni_output(stage_id=2, replica_id=9)
        yield rejected_audio
        calls_before_audio.extend(first_packet_calls)
        timestamps_before_audio.append(req_state.first_audio_ts)
        yield first_audio
        yield next_audio

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
        )
    )

    if pool_lookup:
        serving_chat.engine_client.engine.stage_pools[2].get_bound_replica_id.assert_called_once_with("internal-req")
    else:
        serving_chat.engine_client.engine.stage_pools[2].get_bound_replica_id.assert_not_called()
    assert not any("error" in chunk for chunk in parse_sse_chunks(raw_lines))
    assert raw_lines.count("data: [DONE]\n\n") == 1
    assert calls_before_audio == []
    assert timestamps_before_audio == [None]
    assert req_state.first_audio_ts is not None
    assert len(first_packet_calls) == 1
    assert first_packet_calls[0]["stage_id"] == 2
    assert first_packet_calls[0]["replica_id"] == expected_replica_id
    assert finalize_calls[0]["stage_id"] == 2
    assert finalize_calls[0]["replica_id"] == expected_replica_id


@pytest.mark.asyncio
@pytest.mark.parametrize("skipped", [True, False], ids=["skipped", "failed"])
async def test_streaming_empty_audio_finishes_without_a_first_packet(skipped, mocker):
    serving_chat = build_serving_chat()
    del serving_chat._create_audio_choice
    req_state = ClientRequestState(request_id="internal-req", external_request_id="test-req")
    req_state.request_arrival_ts = time.time() - 1.0
    serving_chat.engine_client.request_states = {"internal-req": req_state}
    first_packet = mocker.patch("vllm_omni.entrypoints.openai.serving_chat.observe_audio_first_packet")
    audio = _make_audio_omni_output(stage_id=2)
    audio.outputs[0].multimodal_output = {"audio": torch.zeros(0), "sr": 24000}
    if skipped:
        audio.outputs[0].multimodal_output[SPEECH_SKIPPED_KEY] = True

    async def result_generator():
        yield make_text_omni_output(text="Hello", finish_reason="length")
        yield audio

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=make_request(modalities=["text", "audio"]),
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=mocker.MagicMock(),
            request_metadata=mocker.MagicMock(),
        )
    )

    assert not any("error" in chunk for chunk in parse_sse_chunks(raw_lines))
    assert raw_lines.count("data: [DONE]\n\n") == 1
    choices = [choice for chunk in parse_sse_chunks(raw_lines) for choice in chunk.get("choices", [])]
    assert choices[-1]["delta"].get("content") == ""
    assert [choice["finish_reason"] for choice in choices if choice["finish_reason"]] == ["length"]
    first_packet.assert_not_called()
    assert req_state.first_audio_ts is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("modalities", "text", "finish_reasons"),
    [(["text", "audio", "timestamps"], "Hello", ["length"]), (["audio", "timestamps"], "", [])],
    ids=["text-requested", "audio-and-timestamps"],
)
async def test_streaming_reply_that_ends_at_an_aligner_without_speech(modalities, text, finish_reasons, mocker):
    timestamps = OmniRequestOutput.from_stage_output(
        _build_terminal_empty_output("test-req", final_output_type=TIMESTAMPS_MODALITY),
        request_id="test-req",
        stage_id=3,
        final_output_type=TIMESTAMPS_MODALITY,
        finished=True,
    )

    async def result_generator():
        yield make_text_omni_output(text="Hello", finish_reason="length")
        yield timestamps

    raw_lines = await collect_stream(
        build_serving_chat().chat_completion_stream_generator(
            request=make_request(modalities=modalities),
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=mocker.MagicMock(),
            request_metadata=mocker.MagicMock(),
        )
    )

    assert raw_lines[-1] == "data: [DONE]\n\n"
    assert raw_lines.count("data: [DONE]\n\n") == 1
    chunks = parse_sse_chunks(raw_lines)
    assert len(chunks) == len(raw_lines) - 1
    assert all(chunk.get("modality") in ("text", None) for chunk in chunks)
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    assert "".join(choice["delta"].get("content") or "" for choice in choices) == text
    assert [choice["finish_reason"] for choice in choices if choice["finish_reason"]] == finish_reasons
    if not text:
        assert chunks == []


# ---------------------------------------------------------------------------
# Tests: fallback stop chunk when declared modality is not produced
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_declared_modality_not_produced_emits_fallback_stop():
    """If request.modalities declares ["text","audio"] but engine only produces
    text, a fallback stop chunk is emitted at stream end."""
    serving_chat = build_serving_chat()
    request = make_request(modalities=["text", "audio"])

    async def result_generator():
        # Engine only produces text, no audio output at all
        yield make_text_omni_output(text="hi", token_ids=[10], finish_reason=None)
        yield make_text_omni_output(text="!", token_ids=[11], finish_reason="stop")

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    finish_reasons = [ch["finish_reason"] for c in chunks for ch in c.get("choices", [])]

    # Text finish is suppressed (audio not seen yet), but fallback stop
    # chunk must appear at end.
    assert finish_reasons.count("stop") == 1, f"Expected 1 stop, got {finish_reasons}"
    assert finish_reasons[-1] == "stop"


@pytest.mark.asyncio
async def test_declared_modality_not_produced_text_finish_suppressed():
    """When text finishes but audio (declared in modalities) never appears,
    the text finish chunk has finish_reason=null (suppressed)."""
    serving_chat = build_serving_chat()
    request = make_request(modalities=["text", "audio"])

    async def result_generator():
        yield make_text_omni_output(text="hi", token_ids=[10], finish_reason=None)
        yield make_text_omni_output(text="!", token_ids=[11], finish_reason="stop")
        # No audio output — stream ends

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
        )
    )

    chunks = parse_sse_chunks(raw_lines)

    # Find the text finish chunk (content "!")
    for c in chunks:
        for ch in c.get("choices", []):
            if c.get("modality") == "text" and ch.get("delta", {}).get("content") == "!":
                # Text finish should be suppressed because audio hasn't appeared
                assert ch["finish_reason"] is None


# ---------------------------------------------------------------------------
# Tests: audio chunks that carry no waveform
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("choice_order", [(0,), (0, 1), (1, 0)])
@pytest.mark.parametrize("empty_audio_kind", ["list", "tensor"])
@pytest.mark.parametrize("batched", [False, True])
async def test_streaming_wav_header_is_only_in_first_chunk(choice_order, empty_audio_kind, batched, mocker):
    serving_chat = build_serving_chat()
    request = make_request(modalities=["audio"], n=len(choice_order))
    request.audio = {"format": "wav", "voice": "alloy"}

    def make_audio_chunk(index, *, empty=False, finished=False):
        result = _make_audio_omni_output(index=index)
        if empty:
            audio = [] if empty_audio_kind == "list" else torch.empty(0)
        else:
            audio = torch.linspace(-0.5, 0.5, 100) * (index + 1) / 2
            if index == 1:
                audio = torch.stack((audio, -audio))
        result.outputs[0].multimodal_output = {"audio": audio, "sr": 16000 + index * 8000}
        result.outputs[0].finish_reason = "stop" if finished else None
        result.finished = finished
        return result

    del serving_chat._create_audio_choice

    async def result_generator():
        first_index = choice_order[0]
        batches = [
            [make_audio_chunk(index, empty=True) for index in choice_order],
            [make_audio_chunk(first_index)],
            [make_audio_chunk(first_index, finished=True)],
        ]
        if len(choice_order) > 1:
            second_index = choice_order[1]
            # In the same result, one choice needs its header while the other
            # already emitted it. Their waveforms and sample rates also differ.
            batches[1].append(make_audio_chunk(second_index, empty=True))
            batches[2].append(make_audio_chunk(second_index))
            batches.extend(
                [
                    [make_audio_chunk(second_index, empty=True)],
                    [make_audio_chunk(second_index, finished=True)],
                ]
            )
        for batch in batches:
            if batched:
                result = batch[0]
                for other in batch[1:]:
                    result.outputs.extend(other.outputs)
                yield result
            else:
                for result in batch:
                    yield result

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=mocker.MagicMock(),
            request_metadata=mocker.MagicMock(),
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    per_choice: dict[int, list[bytes]] = {}
    for chunk in chunks:
        if chunk.get("modality") != "audio":
            continue
        for choice in chunk["choices"]:
            content = choice.get("delta", {}).get("content")
            if not content:
                continue
            index = choice["index"]
            per_choice.setdefault(index, []).append(base64.b64decode(content))
            assert choice["audio_metadata"] == {
                "format": "wav",
                "sample_rate_hz": 16000 + index * 8000,
                "frame_count": 100,
                "channels": index + 1,
            }

    assert set(per_choice) == set(choice_order)
    for index, audio_chunks in per_choice.items():
        assert len(audio_chunks) == 2
        assert audio_chunks[0][:4] == b"RIFF"
        assert int.from_bytes(audio_chunks[0][24:28], "little") == 16000 + index * 8000
        assert int.from_bytes(audio_chunks[0][22:24], "little") == index + 1
        assert len(audio_chunks[0]) == 44 + 100 * (index + 1) * 2
        assert len(audio_chunks[1]) == 100 * (index + 1) * 2
        assert audio_chunks[1][:4] != b"RIFF"
        assert audio_chunks[0][44:] == audio_chunks[1]
    if len(choice_order) > 1:
        assert per_choice[0][1] != per_choice[1][1]


@pytest.mark.asyncio
async def test_audio_chunk_without_waveform_keeps_stream_alive(mocker):
    """An audio message with no PCM must not break the stream.

    ``_create_audio_choice`` used to return an ErrorResponse here, which the
    stream generator then iterated as a list of choices; the pydantic model
    yields (field, value) tuples, so the loop raised
    ``AttributeError: 'tuple' object has no attribute 'finish_reason'``.
    """
    serving_chat = build_serving_chat()
    request = make_request(modalities=["text", "audio"])

    empty_audio = _make_audio_omni_output()
    empty_audio.outputs[0].multimodal_output = {"audio": []}

    del serving_chat._create_audio_choice

    async def result_generator():
        yield make_text_omni_output(text="hi", token_ids=[10], finish_reason=None)
        yield make_text_omni_output(text="!", token_ids=[11], finish_reason="stop")
        yield empty_audio

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=mocker.MagicMock(),
            request_metadata=mocker.MagicMock(),
        )
    )

    assert not any("Error in chat completion stream generator" in line for line in raw_lines)
    chunks = parse_sse_chunks(raw_lines)
    finish_reasons = [ch["finish_reason"] for c in chunks for ch in c.get("choices", [])]
    assert finish_reasons.count("stop") == 1, f"Expected 1 stop, got {finish_reasons}"
    assert finish_reasons[-1] == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("modalities", [["text", "audio"], ["audio"]], ids=["text-audio", "audio"])
@pytest.mark.parametrize("skipped", [True, False], ids=["skipped", "failed"])
async def test_non_streaming_empty_audio_is_an_error_unless_speech_was_skipped(modalities, skipped, mocker):
    serving_chat = build_serving_chat()
    del serving_chat._create_audio_choice
    audio = _make_audio_omni_output()
    audio.outputs[0].multimodal_output = {"audio": torch.zeros(0), "sr": 24000}
    if skipped:
        audio.outputs[0].multimodal_output[SPEECH_SKIPPED_KEY] = True

    async def result_generator():
        yield make_text_omni_output(text="Hello", finish_reason="length")
        yield audio

    response = await serving_chat.chat_completion_full_generator(
        request=make_request(modalities=modalities, stream=False),
        result_generator=result_generator(),
        request_id="test-req",
        model_name="test-model",
        conversation=[],
        tokenizer=mocker.MagicMock(),
        request_metadata=mocker.MagicMock(),
    )

    if not skipped:
        assert isinstance(response, ErrorResponse)
        assert response.error.code == 400
        assert response.error.message == "Audio generation completed but no audio was produced."
        return
    assert isinstance(response, OmniChatCompletionResponse), response
    [choice] = response.choices
    assert choice.message.content == ("Hello" if "text" in modalities else None)
    dumped = choice.model_dump(mode="json")
    assert dumped["message"]["audio"] is None
    assert dumped["audio_metadata"] is None
    assert dumped["finish_reason"] == ("length" if "text" in modalities else "stop")


@pytest.mark.asyncio
async def test_audio_choice_error_response_is_not_iterated_as_choices(mocker):
    """Any ErrorResponse from the audio path is skipped, not iterated."""
    serving_chat = build_serving_chat()
    request = make_request(modalities=["text", "audio"])

    serving_chat._create_audio_choice = mocker.MagicMock(
        side_effect=lambda omni_res, role, request, stream=False, wav_header_sent=None: (
            serving_chat._create_error_response("boom"),
            set(),
        )
    )

    async def result_generator():
        yield make_text_omni_output(text="hi", token_ids=[10], finish_reason="stop")
        yield _make_audio_omni_output()

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=mocker.MagicMock(),
            request_metadata=mocker.MagicMock(),
        )
    )

    assert isinstance(serving_chat._create_error_response("boom"), ErrorResponse)
    assert not any("AttributeError" in line for line in raw_lines)
    chunks = parse_sse_chunks(raw_lines)
    finish_reasons = [ch["finish_reason"] for c in chunks for ch in c.get("choices", [])]
    assert finish_reasons.count("stop") == 1, f"Expected 1 stop, got {finish_reasons}"


# ---------------------------------------------------------------------------
# Tests: voice/speaker parameter compatibility
# ---------------------------------------------------------------------------


class TestVoiceSpeakerCompat:
    """Tests for voice/speaker parameter handling in chat completions."""

    def test_voice_parameter_takes_priority(self):
        """When both voice and speaker are provided via extra_body, voice wins."""
        req = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hello"}],
        )
        # Pydantic model_extra collects unknown fields
        req.voice = "alloy"  # type: ignore[attr-defined]
        req.speaker = "vivian"  # type: ignore[attr-defined]

        # voice takes priority: getattr(request, "voice", None) returns "alloy"
        speaker = getattr(req, "voice", None) or getattr(req, "speaker", None)
        assert speaker == "alloy"

    def test_speaker_fallback_when_no_voice(self):
        """When only speaker is provided, it is used."""
        req = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hello"}],
        )
        req.speaker = "vivian"  # type: ignore[attr-defined]

        speaker = getattr(req, "voice", None) or getattr(req, "speaker", None)
        assert speaker == "vivian"

    def test_neither_voice_nor_speaker(self):
        """When neither is provided, result is None."""
        req = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hello"}],
        )

        speaker = getattr(req, "voice", None) or getattr(req, "speaker", None)
        assert speaker is None

    def test_empty_voice_falls_back_to_speaker(self):
        """Empty string voice falls back to speaker."""
        req = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hello"}],
        )
        req.voice = ""  # type: ignore[attr-defined]
        req.speaker = "vivian"  # type: ignore[attr-defined]

        # Empty string is falsy, so speaker is used
        speaker = getattr(req, "voice", None) or getattr(req, "speaker", None)
        assert speaker == "vivian"
