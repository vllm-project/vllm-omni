# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for OmniRequestState multimodal DELTA drain and consolidation guard."""

from dataclasses import dataclass
from enum import Flag
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.outputs import PoolingRequestOutput, RequestError, RequestOutput
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine import EngineCoreEvent, EngineCoreEventType, FinishReason
from vllm.v1.engine.detokenizer import IncrementalDetokenizer
from vllm.v1.engine.logprobs import LogprobsProcessor
from vllm.v1.engine.output_processor import OutputProcessor as VLLMOutputProcessor
from vllm.v1.metrics.stats import (
    IterationStats,
    LoRARequestStates,
    PrefillStats,
    RequestStateStats,
)
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreRequest
from vllm_omni.outputs import output_processor
from vllm_omni.outputs.output_modality import OutputModality, OutputModalityNames
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor, OmniRequestState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Audio is explicitly listed as a drainable modality
AUDIO = OutputModalityNames.AUDIO

# Latent is explicitly not drainable, but the choice doesn't matter here as
# long as isn't listed as drainable. I.e., could also be arbitrary keys for
# the purposes of these tests
LATENT = OutputModalityNames.LATENT

# NOTE: detokenizer and logprobs aren't really used here, but we mock them since
# some of the utils called in vLLM superclass assert require them to be None.
_DETOK = MagicMock(
    output_token_ids=[0],
    get_next_output_text=MagicMock(return_value=""),
    num_output_tokens=MagicMock(return_value=1),
)
_LOGPROBS = MagicMock(logprobs=None, cumulative_logprob=None, prompt_logprobs=None)


@dataclass
class _StreamingUpdate:
    final: bool
    prompt: object | None
    prompt_token_ids: list[int]
    arrival_time: float


@dataclass
class _FinishedRequestMetric:
    request_id: str
    mean_time_per_output_token: float


_DEFAULT_STATE_KWARGS = dict(
    request_id="r",
    external_req_id="r",
    parent_req=None,
    request_index=0,
    lora_request=None,
    prompt=None,
    prompt_token_ids=[0],
    prompt_embeds=None,
    logprobs_processor=_LOGPROBS,
    detokenizer=_DETOK,
    max_tokens_param=None,
    arrival_time=0.0,
    queue=None,
    collect_stats=False,
    stream_interval=1,
)


def _make_state(output_kind: RequestOutputKind):
    return OmniRequestState(**_DEFAULT_STATE_KWARGS, output_kind=output_kind)


def test_output_modality_name_uses_string_value():
    assert str(OutputModalityNames.AUDIO) == "audio"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("TOKEN_IDS", "token_ids"),
        ("TEXT|TOKEN_IDS", "token_ids"),
        ("LATENT|TOKEN_IDS", "latent"),
        ("IMAGE|TOKEN_IDS", "image"),
        ("AUDIO|TOKEN_IDS", "audio"),
    ],
)
def test_modality_type_string_handles_reloaded_token_id_enum(name, expected):
    # A separate Flag class reproduces enum identity changes after module reload.
    ReloadedOutputModality = Flag("ReloadedOutputModality", ["TEXT", "IMAGE", "AUDIO", "LATENT", "TOKEN_IDS"])
    value = ReloadedOutputModality(0)
    for member in name.split("|"):
        value |= ReloadedOutputModality[member]

    assert output_processor._modality_to_type_string(value) == expected


def test_init_empty_dict():
    """Ensure mm_accumulated is initially empty."""
    assert _make_state(RequestOutputKind.CUMULATIVE).mm_accumulated == {}
    assert _make_state(RequestOutputKind.DELTA).mm_accumulated == {}


def test_streaming_update_resets_native_text_metrics_for_next_segment():
    state = _make_state(RequestOutputKind.DELTA)
    state.native_text_stats.num_generation_tokens = 12
    state.native_text_stats.first_token_ts = 10.0
    state.native_text_stats.last_token_ts = 10.2

    state.apply_streaming_update(
        SimpleNamespace(
            final=False,
            prompt=None,
            prompt_token_ids=[],
            arrival_time=20.0,
        )
    )

    assert state.native_text_stats.arrival_time == 20.0
    assert state.native_text_stats.num_generation_tokens == 0
    assert state.native_text_stats.first_token_ts == 0.0
    assert state.native_text_stats.last_token_ts == 0.0


def test_native_text_tpot_snapshot_matches_vllm_finished_metric_definition():
    calculate = getattr(output_processor, "_mean_time_per_output_token_ms", None)
    assert calculate is not None
    stats = SimpleNamespace(
        num_generation_tokens=4,
        first_token_ts=10.0,
        last_token_ts=10.045,
    )

    assert calculate(stats) == pytest.approx(15.0)


def test_native_text_metrics_include_segment_generation_token_count(monkeypatch):
    monkeypatch.setattr(VLLMOutputProcessor, "_update_stats_from_output", lambda *args, **kwargs: None)
    processor = object.__new__(MultimodalOutputProcessor)
    processor._native_text_metrics_by_request = {}
    processor.lora_states = {}
    state = _make_state(RequestOutputKind.DELTA)
    state.is_prefilling = False
    iteration_stats = MagicMock()

    def update_native_stats(_output, _timestamp, _was_prefilling, native_stats, *_args):
        native_stats.num_generation_tokens = 27
        native_stats.first_token_ts = 10.0
        native_stats.last_token_ts = 10.26

    iteration_stats.update_from_output.side_effect = update_native_stats

    processor._update_stats_from_output(
        state,
        SimpleNamespace(),
        10.26,
        iteration_stats,
    )

    assert processor.pop_native_text_metrics("r")["num_generation_tokens"] == 27


def test_native_text_metrics_exclude_cross_segment_gap(monkeypatch):
    monkeypatch.setattr(VLLMOutputProcessor, "_update_stats_from_output", lambda *args, **kwargs: None)
    processor = object.__new__(MultimodalOutputProcessor)
    processor._native_text_metrics_by_request = {}
    processor.lora_states = {}
    state = _make_state(RequestOutputKind.DELTA)
    iteration_stats = MagicMock()

    def update_segment(_output, timestamp, _was_prefilling, native_stats, *_args):
        native_stats.num_generation_tokens = 2 if timestamp == 10.03 else 1
        native_stats.first_token_ts = 10.02 if timestamp == 10.03 else timestamp
        native_stats.last_token_ts = timestamp
        native_stats.first_token_latency = 0.01

    iteration_stats.update_from_output.side_effect = update_segment
    processor._update_stats_from_output(
        state,
        MagicMock(),
        10.0,
        iteration_stats,
    )
    first_segment = processor.pop_native_text_metrics("r")
    assert first_segment["vllm_tpot_ms"] == 0.0
    assert first_segment["vllm_itls_ms"] == []

    state.apply_streaming_update(
        _StreamingUpdate(
            final=False,
            prompt=None,
            prompt_token_ids=[],
            arrival_time=10.01,
        )
    )
    state.is_prefilling = True
    processor._update_stats_from_output(
        state,
        MagicMock(),
        10.02,
        iteration_stats,
    )
    state.is_prefilling = False
    processor._update_stats_from_output(
        state,
        MagicMock(),
        10.03,
        iteration_stats,
    )
    second_segment = processor.pop_native_text_metrics("r")

    assert second_segment["num_generation_tokens"] == 2
    assert second_segment["vllm_itls_ms"] == pytest.approx([10.0])
    assert second_segment["vllm_tpot_ms"] == pytest.approx(10.0)


def test_native_text_tpot_weights_multi_token_engine_output(monkeypatch):
    monkeypatch.setattr(VLLMOutputProcessor, "_update_stats_from_output", lambda *args, **kwargs: None)
    processor = object.__new__(MultimodalOutputProcessor)
    processor._native_text_metrics_by_request = {}
    processor.lora_states = {}
    state = _make_state(RequestOutputKind.DELTA)
    iteration_stats = MagicMock()

    def update_segment(_output, timestamp, _was_prefilling, native_stats, *_args):
        native_stats.num_generation_tokens = 1 if timestamp == 10.0 else 4
        native_stats.first_token_ts = 10.0
        native_stats.last_token_ts = timestamp
        native_stats.first_token_latency = 0.01

    iteration_stats.update_from_output.side_effect = update_segment
    state.is_prefilling = True
    processor._update_stats_from_output(state, MagicMock(), 10.0, iteration_stats)
    state.is_prefilling = False
    processor._update_stats_from_output(state, MagicMock(), 10.03, iteration_stats)
    record = processor.pop_native_text_metrics("r")

    assert record["num_generation_tokens"] == 4
    assert record["vllm_itls_ms"] == pytest.approx([30.0])
    assert record["vllm_itl_ms"] == pytest.approx(30.0)
    assert record["vllm_tpot_ms"] == pytest.approx(10.0)
    assert "_tpot_elapsed_ms" not in record
    assert "_tpot_intervals" not in record


@pytest.mark.parametrize("is_coalesced", [False, True])
def test_coalesced_outputs_skip_itl_but_preserve_token_and_finish_stats(is_coalesced):
    processor = object.__new__(MultimodalOutputProcessor)
    processor._native_text_metrics_by_request = {}
    processor.lora_states = LoRARequestStates()
    state = _make_state(RequestOutputKind.DELTA)
    stats = IterationStats()
    stats.inter_token_latencies_iter = [0.02]  # Another request's sample must survive.
    for timestamp, tokens, coalesced in [
        (100.0, [0], False),
        (100.16, list(range(1, 17)), is_coalesced),
        (100.17, [17], False),
    ]:
        output = OmniEngineCoreOutput(request_id="r", new_token_ids=tokens, is_coalesced=coalesced)
        output = MsgpackDecoder(OmniEngineCoreOutput).decode(MsgpackEncoder().encode(output))
        processor._update_stats_from_output(state, output, timestamp, stats)
        state.is_prefilling = False
    processor._update_stats_from_finished(state, FinishReason.STOP, stats)
    record = processor.pop_native_text_metrics("r")
    expected_itls = [10.0] if is_coalesced else [160.0, 10.0]
    assert stats.inter_token_latencies_iter == pytest.approx([0.02] + [x / 1000 for x in expected_itls])
    assert record["vllm_itls_ms"] == pytest.approx(expected_itls)
    assert record["num_generation_tokens"] == 18
    assert record["vllm_tpot_ms"] == pytest.approx(10.0)
    assert len(stats.time_to_first_tokens_iter) == 1
    assert stats.finished_requests[-1].num_generation_tokens == 18
    assert stats.finished_requests[-1].decode_time == pytest.approx(0.17)


@pytest.mark.parametrize(
    ("finished_tpot_s", "expected_tpot_ms"),
    [(0.0, 19.0), (0.023, 23.0)],
)
def test_native_text_tpot_only_accepts_positive_finished_metric(
    monkeypatch,
    finished_tpot_s,
    expected_tpot_ms,
):
    monkeypatch.setattr(VLLMOutputProcessor, "_update_stats_from_finished", lambda *args, **kwargs: None)
    processor = object.__new__(MultimodalOutputProcessor)
    processor._native_text_metrics_by_request = {"r": {"vllm_tpot_ms": 19.0}}
    processor.lora_states = LoRARequestStates()
    state = _make_state(RequestOutputKind.DELTA)
    iteration_stats = MagicMock()
    iteration_stats.finished_requests = [
        _FinishedRequestMetric(
            request_id="r",
            mean_time_per_output_token=finished_tpot_s,
        )
    ]

    processor._update_stats_from_finished(
        state,
        FinishReason.STOP,
        iteration_stats,
    )

    assert processor.pop_native_text_metrics("r")["vllm_tpot_ms"] == expected_tpot_ms


@pytest.mark.parametrize(("taken_per_segment", "expected"), [(False, 60 + 40 + 72), (True, 72)])
def test_token_count_sums_the_segments_of_a_record_that_is_kept(monkeypatch, taken_per_segment, expected):
    monkeypatch.setattr(VLLMOutputProcessor, "_update_stats_from_output", lambda *args, **kwargs: None)
    processor = object.__new__(MultimodalOutputProcessor)
    processor._native_text_metrics_by_request = {}
    state = _make_state(RequestOutputKind.FINAL_ONLY)
    for count, segment_finished in ((60, True), (25, False), (40, True), (72, False)):
        output = SimpleNamespace(new_token_ids=[], num_generation_tokens=count, is_segment_finished=segment_finished)
        processor._update_stats_from_output(state, output, None, None)
        if taken_per_segment and segment_finished:
            assert processor.pop_native_text_metrics("r")["num_generation_tokens"] == count
    assert processor.pop_native_text_metrics("r") == {
        "num_generation_tokens": expected,
        "vllm_ttft_ms": 0.0,
        "vllm_tpot_ms": 0.0,
        "vllm_itl_ms": 0.0,
        "vllm_itls_ms": [],
    }


def test_suppressed_native_tokens_use_authoritative_count_even_without_stats(monkeypatch):
    monkeypatch.setattr(VLLMOutputProcessor, "_update_stats_from_output", lambda *args, **kwargs: None)
    processor = object.__new__(MultimodalOutputProcessor)
    processor._native_text_metrics_by_request = {}
    state = _make_state(RequestOutputKind.FINAL_ONLY)
    processor._update_stats_from_output(
        state, SimpleNamespace(new_token_ids=[2150], num_generation_tokens=2048), None, None
    )
    assert processor.pop_native_text_metrics("r")["num_generation_tokens"] == 2048


def test_delta_drains_output_modality_per_step():
    """DELTA drains the mm_type key (output modality) but preserves hidden-state keys."""
    s = _make_state(RequestOutputKind.DELTA)
    audio1, audio2, hs1, hs2 = [torch.ones(num_elem) for num_elem in range(1, 5)]

    # Add audio and hidden state tensors
    s.add_multimodal_tensor(audio1, mm_type=AUDIO)  # should be drained
    s.add_multimodal_tensor(hs1, mm_type=LATENT)  # shouldn't be drained

    out1 = s._new_completion_output([1], None, None)
    out1_audio = out1.multimodal_output[AUDIO]
    out1_hidden = out1.multimodal_output[LATENT]
    assert isinstance(out1_audio, torch.Tensor)
    assert torch.equal(out1.multimodal_output[AUDIO], audio1)
    assert isinstance(out1_hidden, torch.Tensor)
    assert torch.equal(out1.multimodal_output[LATENT], hs1)

    # After emission, hidden states should remain, but audio is drained
    assert set(s.mm_accumulated.keys()) == {LATENT}

    s.add_multimodal_tensor(audio2, AUDIO)
    s.add_multimodal_tensor(hs2, mm_type=LATENT)
    out2 = s._new_completion_output([2], None, None)
    out2_audio = out2.multimodal_output[AUDIO]
    out2_hidden = out2.multimodal_output[LATENT]
    assert isinstance(out2_audio, torch.Tensor)
    assert torch.equal(out2_audio, audio2)
    # Since hidden isn't drained, it's grown to a list
    assert isinstance(out2_hidden, list) and len(out2_hidden) == 2
    assert torch.equal(hs1, out2_hidden[0])
    assert torch.equal(hs2, out2_hidden[1])


def test_cumulative_emits_consolidated_audio_each_step():
    """Ensure cumulative accumulates and consolidates modality keys every step."""
    s = _make_state(RequestOutputKind.CUMULATIVE)
    # NOTE: audio is usually emitted as (1, size) chunks; we need to be sure
    # to not change the tensor dimension when we consolidate
    audio1 = torch.ones(1, 500)
    s.add_multimodal_tensor(audio1, mm_type=AUDIO)
    req_out = s.make_request_output([1], None, None, None)
    assert req_out is not None
    cons_audio = req_out.outputs[0].multimodal_output[AUDIO]
    # Single chunk keeps original shape [1, 500]
    assert isinstance(cons_audio, torch.Tensor) and cons_audio.shape == audio1.shape

    audio2 = torch.ones(1, 300)
    s.add_multimodal_tensor(audio2, mm_type=AUDIO)
    req_out = s.make_request_output([2], None, None, None)
    assert req_out is not None
    cons_audio = req_out.outputs[0].multimodal_output[AUDIO]
    # After consolidation, audio chunks are concatenated on last axis,
    # preserving the [1, N] channel dimension
    total_audio_len = audio1.shape[-1] + audio2.shape[-1]
    assert isinstance(audio2, torch.Tensor) and cons_audio.shape == (1, total_audio_len)

    assert "audio" in s.mm_accumulated


def test_finish_consolidates_hidden_states():
    """Ensure consolidation merges hidden-state tensor lists on finish."""
    s = _make_state(RequestOutputKind.CUMULATIVE)
    s.add_multimodal_tensor(torch.ones(5, 4), mm_type=LATENT)
    s.add_multimodal_tensor(torch.ones(3, 4), mm_type=LATENT)

    result = s.make_request_output([1], None, FinishReason.STOP, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)

    hs = result.outputs[0].multimodal_output[LATENT]
    assert isinstance(hs, torch.Tensor) and hs.shape[0] == 8


def test_delta_drains_nemotron_per_frame_function_fields():
    """Each DELTA completion carries one frame's function token and no stale acknowledgement."""
    s = _make_state(RequestOutputKind.DELTA)
    s.add_multimodal_tensor(
        {"nvc_function_token": torch.tensor([20]), "nvc_function_response_consumed_generation": torch.tensor([3])},
        mm_type=LATENT,
    )
    first = s._new_completion_output([1], None, None).multimodal_output
    assert first["nvc_function_token"].tolist() == [20]
    assert first["nvc_function_response_consumed_generation"].tolist() == [3]

    s.add_multimodal_tensor({"nvc_function_token": torch.tensor([7])}, mm_type=LATENT)
    second = s._new_completion_output([2], None, None).multimodal_output
    assert second["nvc_function_token"].tolist() == [7]
    assert "nvc_function_response_consumed_generation" not in second


def test_delta_drains_nemotron_fast_path_flag_after_call_ends():
    """A fast-path flag from a frame inside a call is not repeated after the call ends."""
    s = _make_state(RequestOutputKind.DELTA)
    for token_id in (20, 7):  # Frames inside the call publish the flag.
        s.add_multimodal_tensor(
            {"nvc_function_token": torch.tensor([token_id]), "nvc_function_fast_path": torch.tensor([1])},
            mm_type=LATENT,
        )
        inside = s._new_completion_output([1], None, None).multimodal_output
        assert inside["nvc_function_fast_path"].tolist() == [1]

    # The thinker omits the flag on the frame that leaves the call.
    s.add_multimodal_tensor({"nvc_function_token": torch.tensor([21])}, mm_type=LATENT)
    after = s._new_completion_output([2], None, None).multimodal_output
    assert after["nvc_function_token"].tolist() == [21]
    assert "nvc_function_fast_path" not in after


def test_finish_consolidation_for_hs_delta():
    """Ensure finish doesn't drop the accumulated hidden states."""
    s = _make_state(RequestOutputKind.DELTA)
    # hidden state accumulation (nothing drained)
    s.add_multimodal_tensor({"foo": torch.ones(5, 4)}, mm_type=LATENT)
    result = s.make_request_output([0], None, FinishReason.STOP, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)
    hs = result.outputs[0].multimodal_output["foo"]
    assert isinstance(hs, torch.Tensor) and hs.shape[0] == 5

    # Since we don't drain the hidden states, if we add 3 elements, we should get 8
    s.add_multimodal_tensor({"foo": torch.ones(3, 4)}, mm_type=LATENT)
    result = s.make_request_output([0], None, FinishReason.STOP, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)
    hs = result.outputs[0].multimodal_output["foo"]
    assert isinstance(hs, torch.Tensor) and hs.shape[0] == 8
    assert "foo" in s.mm_accumulated


def test_finish_consolidation_drains_mm_delta():
    """Ensure making the request output drains modality deltas (e.g., audio)."""
    s = _make_state(RequestOutputKind.DELTA)
    # multimodal data accumulation (drained)
    s.add_multimodal_tensor({AUDIO: torch.ones(5, 4)}, mm_type=AUDIO)
    result = s.make_request_output([0], None, FinishReason.STOP, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)
    hs = result.outputs[0].multimodal_output[AUDIO]
    assert isinstance(hs, torch.Tensor) and hs.shape[0] == 5

    # Since we did drain the hidden states, we no longer get the 5 back
    s.add_multimodal_tensor({AUDIO: torch.ones(3, 4)}, mm_type=AUDIO)
    result = s.make_request_output([0], None, FinishReason.STOP, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)
    hs = result.outputs[0].multimodal_output[AUDIO]
    assert isinstance(hs, torch.Tensor) and hs.shape[0] == 3
    assert AUDIO not in s.mm_accumulated  # drained


def test_delta_drains_audio_chunk_metadata_per_step():
    s = _make_state(RequestOutputKind.DELTA)
    segment_text = "你好"
    segment_utf8 = torch.tensor(list(segment_text.encode("utf-8")), dtype=torch.uint8)

    s.add_multimodal_tensor(
        {
            "model_outputs": torch.ones(5),
            "meta.duplex_epoch": torch.tensor([7], dtype=torch.int32),
            "meta.duplex_turn_id": torch.tensor([1], dtype=torch.int32),
            "meta.llm_output_text_utf8": segment_utf8,
            "meta.audio_text_total_chars": torch.tensor([len(segment_text)], dtype=torch.int32),
            "meta.tts_is_last_chunk": torch.tensor([0], dtype=torch.int32),
        },
        mm_type=AUDIO,
    )
    result1 = s.make_request_output([1], None, FinishReason.STOP, None)
    assert result1 is not None and not isinstance(result1, PoolingRequestOutput)
    meta1 = result1.outputs[0].multimodal_output["meta"]
    assert bytes(meta1["llm_output_text_utf8"].tolist()).decode("utf-8") == segment_text

    s.add_multimodal_tensor(
        {
            "model_outputs": torch.ones(3),
            "meta.duplex_epoch": torch.tensor([8], dtype=torch.int32),
            "meta.duplex_turn_id": torch.tensor([2], dtype=torch.int32),
            "meta.llm_output_text_utf8": segment_utf8,
            "meta.audio_text_total_chars": torch.tensor([len(segment_text)], dtype=torch.int32),
            "meta.tts_is_last_chunk": torch.tensor([1], dtype=torch.int32),
        },
        mm_type=AUDIO,
    )
    result2 = s.make_request_output([2], None, FinishReason.STOP, None)

    assert result2 is not None and not isinstance(result2, PoolingRequestOutput)
    meta2 = result2.outputs[0].multimodal_output["meta"]
    assert bytes(meta2["llm_output_text_utf8"].tolist()).decode("utf-8") == segment_text
    assert meta2["audio_text_total_chars"].tolist() == [len(segment_text)]
    assert meta2["duplex_epoch"].tolist() == [8]
    assert meta2["duplex_turn_id"].tolist() == [2]


@pytest.mark.parametrize("as_tensor", [False, True])
@pytest.mark.parametrize("key", ["duplex_text_input", "duplex_interruption"])
def test_cumulative_duplex_marker_is_replaced_by_the_next_append(as_tensor, key):
    s = _make_state(RequestOutputKind.CUMULATIVE)
    # Sync transport tensorizes the marker. Async handoff keeps the original bool.
    for enabled in (False, True, False):
        value = torch.tensor(enabled) if as_tensor else enabled
        s.add_multimodal_tensor({key: value}, mm_type="latent")
        result = s.make_request_output([1], None, None, None)
        assert result is not None and not isinstance(result, PoolingRequestOutput)
        assert result.outputs[0].multimodal_output[key] == value


def test_cumulative_audio_replaces_chunk_metadata_per_step():
    s = _make_state(RequestOutputKind.CUMULATIVE)
    segment_text = "你好"
    segment_utf8 = torch.tensor(list(segment_text.encode("utf-8")), dtype=torch.uint8)

    s.add_multimodal_tensor(
        {
            "model_outputs": torch.ones(5),
            "meta.duplex_epoch": torch.tensor([7], dtype=torch.int32),
            "meta.duplex_turn_id": torch.tensor([1], dtype=torch.int32),
            "meta.llm_output_text_utf8": segment_utf8,
            "meta.audio_text_total_chars": torch.tensor([len(segment_text)], dtype=torch.int32),
            "meta.tts_is_last_chunk": torch.tensor([0], dtype=torch.int32),
        },
        mm_type=AUDIO,
    )
    result1 = s.make_request_output([1], None, None, None)
    assert result1 is not None and not isinstance(result1, PoolingRequestOutput)
    assert result1.outputs[0].multimodal_output["audio"].shape[0] == 5

    s.add_multimodal_tensor(
        {
            "model_outputs": torch.ones(3),
            "meta.duplex_epoch": torch.tensor([8], dtype=torch.int32),
            "meta.duplex_turn_id": torch.tensor([2], dtype=torch.int32),
            "meta.llm_output_text_utf8": segment_utf8,
            "meta.audio_text_total_chars": torch.tensor([len(segment_text)], dtype=torch.int32),
            "meta.tts_is_last_chunk": torch.tensor([1], dtype=torch.int32),
        },
        mm_type=AUDIO,
    )
    result2 = s.make_request_output([2], None, None, None)

    assert result2 is not None and not isinstance(result2, PoolingRequestOutput)
    output = result2.outputs[0].multimodal_output
    assert output["audio"].shape[0] == 8
    meta = output["meta"]
    assert bytes(meta["llm_output_text_utf8"].tolist()).decode("utf-8") == segment_text
    assert meta["audio_text_total_chars"].tolist() == [len(segment_text)]
    assert meta["duplex_epoch"].tolist() == [8]
    assert meta["duplex_turn_id"].tolist() == [2]
    assert meta["tts_is_last_chunk"].tolist() == [1]


def test_delta_audio_non_final_tts_chunk_overrides_spurious_finish():
    s = _make_state(RequestOutputKind.DELTA)
    s.add_multimodal_tensor(
        {
            "model_outputs": torch.ones(5),
            "meta.tts_is_last_chunk": torch.tensor([0]),
        },
        mm_type=AUDIO,
    )

    result = s.make_request_output([1], None, FinishReason.STOP, None)

    assert result is not None and not isinstance(result, PoolingRequestOutput)
    assert result.finished is False
    assert result.outputs[0].finish_reason is None
    assert result.outputs[0].multimodal_output["meta"]["tts_is_last_chunk"].tolist() == [0]
    assert torch.equal(result.outputs[0].multimodal_output[AUDIO], torch.ones(5))


def _nemotron_snapshot(rows: int, *, cols: int = 4, step: int) -> dict:
    """One Nemotron talker wake: cumulative code stack + its meta marker."""
    prefix = torch.arange(rows * cols, dtype=torch.long).reshape(rows, cols)
    return {
        "codes.audio": prefix,
        "meta.nvc_logical_prompt_len": 3,
        "meta.nvc_tts_step": torch.tensor([step], dtype=torch.long),
    }


def test_nemotron_cumulative_codes_snapshot_keeps_latest_prefix():
    """A re-shipped cumulative prefix replaces, never concatenates, its predecessor."""
    s = _make_state(RequestOutputKind.CUMULATIVE)
    s.add_multimodal_tensor(_nemotron_snapshot(2, step=1), mm_type=LATENT)
    first = s.make_request_output([1], None, None, None)
    assert first is not None and not isinstance(first, PoolingRequestOutput)
    assert first.outputs[0].multimodal_output["codes"]["audio"].shape[0] == 2

    s.add_multimodal_tensor(_nemotron_snapshot(5, step=2), mm_type=LATENT)
    # Storage holds only the latest full prefix (single tensor), never a list
    # of every prefix seen; total size tracks the current prefix, not the sum.
    stored = s.mm_accumulated["codes.audio"]
    assert isinstance(stored, torch.Tensor)
    assert stored.shape[0] == 5

    second = s.make_request_output([2], None, None, None)
    assert second is not None and not isinstance(second, PoolingRequestOutput)
    out = second.outputs[0].multimodal_output["codes"]["audio"]
    assert out.shape == (5, 4)
    assert torch.equal(out, _nemotron_snapshot(5, step=2)["codes.audio"])
    meta = second.outputs[0].multimodal_output["meta"]
    assert meta["nvc_tts_step"].tolist() == [2]
    assert meta["nvc_logical_prompt_len"] == 3


def test_nemotron_delta_codes_snapshot_retains_only_latest_prefix():
    s = _make_state(RequestOutputKind.DELTA)
    for step, rows in enumerate((2, 4, 5), start=1):
        s.add_multimodal_tensor(_nemotron_snapshot(rows, step=step), mm_type=LATENT)
        result = s.make_request_output([step], None, None, None)
        assert result is not None and not isinstance(result, PoolingRequestOutput)
        out = result.outputs[0].multimodal_output
        assert out["codes"]["audio"].shape == (rows, 4)
        assert torch.equal(out["codes"]["audio"], _nemotron_snapshot(rows, step=step)["codes.audio"])
        # Per-wake tensor metadata is a snapshot, not an accumulated list.
        assert out["meta"]["nvc_tts_step"].tolist() == [step]

    stored = s.mm_accumulated["codes.audio"]
    assert isinstance(stored, torch.Tensor)
    assert stored.shape[0] == 5


def test_nemotron_marker_without_codes_key_preserves_prior_prefix():
    """A marker-only update must not erase content from an earlier wake."""
    s = _make_state(RequestOutputKind.CUMULATIVE)
    s.add_multimodal_tensor(_nemotron_snapshot(4, step=1), mm_type=LATENT)
    s.add_multimodal_tensor(
        {"meta.nvc_logical_prompt_len": 3, "meta.nvc_tts_step": torch.tensor([2], dtype=torch.long)},
        mm_type=LATENT,
    )
    result = s.make_request_output([1], None, None, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)
    out = result.outputs[0].multimodal_output["codes"]["audio"]
    assert isinstance(out, torch.Tensor) and out.shape[0] == 4
    assert result.outputs[0].multimodal_output["meta"]["nvc_tts_step"].tolist() == [2]


def test_codes_audio_without_nemotron_marker_still_accumulates():
    """Other models keep CONCAT semantics for the same key when unmarked."""
    s = _make_state(RequestOutputKind.CUMULATIVE)
    s.add_multimodal_tensor({"codes.audio": torch.ones(2, 4, dtype=torch.long)}, mm_type=LATENT)
    s.add_multimodal_tensor({"codes.audio": torch.full((3, 4), 2, dtype=torch.long)}, mm_type=LATENT)
    result = s.make_request_output([1], None, None, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)
    out = result.outputs[0].multimodal_output["codes"]["audio"]
    assert out.shape == (5, 4)
    assert out[:2].eq(1).all() and out[2:].eq(2).all()


def test_delta_audio_final_tts_chunk_keeps_finish():
    s = _make_state(RequestOutputKind.DELTA)
    s.add_multimodal_tensor(
        {
            "model_outputs": torch.ones(5),
            "meta.tts_is_last_chunk": torch.tensor([1]),
        },
        mm_type=AUDIO,
    )

    result = s.make_request_output([151645], None, FinishReason.STOP, None)

    assert result is not None and not isinstance(result, PoolingRequestOutput)
    assert result.finished is True
    assert result.outputs[0].finish_reason == "stop"


def test_delta_audio_non_final_tts_chunk_accepts_nested_meta():
    s = _make_state(RequestOutputKind.DELTA)
    s.add_multimodal_tensor(
        {
            AUDIO: torch.ones(5),
            "meta": {"tts_is_last_chunk": torch.tensor([0])},
        },
        mm_type=AUDIO,
    )

    result = s.make_request_output([1], None, FinishReason.STOP, None)

    assert result is not None and not isinstance(result, PoolingRequestOutput)
    assert result.finished is False
    assert result.outputs[0].multimodal_output["meta"]["tts_is_last_chunk"].tolist() == [0]


@pytest.mark.parametrize("mm_type", [AUDIO, "hidden"])
def test_final_only_consolidates_drainable_keys(mm_type):
    """FINAL_ONLY never drains per-step, so modality keys and hidden state
    keys both accumulate and are consolidated on finish."""
    s = _make_state(RequestOutputKind.FINAL_ONLY)

    # NOTE: Currently there is brittlness in the tensor stacking, so we just
    # test a 1D tensor here. The intention is just to ensure audio /hidden
    # behave the same.
    s.add_multimodal_tensor(torch.ones(500), mm_type=mm_type)
    # Non-finish step returns None without calling _new_completion_output
    assert s.make_request_output([1], None, None, None) is None
    assert mm_type in s.mm_accumulated

    s.add_multimodal_tensor(torch.ones(300), mm_type=mm_type)
    result = s.make_request_output([2], None, FinishReason.STOP, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)

    audio = result.outputs[0].multimodal_output[mm_type]
    assert isinstance(audio, torch.Tensor)
    assert audio.shape == (800,)


def test_final_only_audio_exposes_concatenated_public_waveform():
    """Tensor-only model payloads become one public audio tensor, not a chunk list."""
    state = _make_state(RequestOutputKind.FINAL_ONLY)
    chunks = [torch.arange(4, dtype=torch.float32), torch.arange(4, 7, dtype=torch.float32)]
    for chunk in chunks:
        state.add_multimodal_tensor({"model_outputs": chunk, "sr": torch.tensor(24000)}, mm_type=AUDIO)
        assert state.make_request_output([1], None, None, None) is None

    result = state.make_request_output([2], None, FinishReason.STOP, None)
    assert result is not None and not isinstance(result, PoolingRequestOutput)
    mm = result.outputs[0].multimodal_output
    assert "model_outputs" not in mm
    audio = mm["audio"]
    assert isinstance(audio, torch.Tensor) and audio.dtype == torch.float32
    assert audio.shape == (7,)
    torch.testing.assert_close(audio, torch.cat(chunks), atol=0, rtol=0)
    assert mm["sr"].item() == 24000


def test_cumulative_token_ids_always_set():
    """cumulative_token_ids is set for all output kinds."""
    for kind in (RequestOutputKind.DELTA, RequestOutputKind.CUMULATIVE, RequestOutputKind.FINAL_ONLY):
        s = _make_state(kind)
        out = s._new_completion_output([42], None, None)
        assert hasattr(out, "cumulative_token_ids")
        # The mock detokenizer has output_token_ids=[0]
        assert list(out.cumulative_token_ids) == [0]


def test_cumulative_token_ids_is_a_copy():
    """cumulative_token_ids must be a snapshot, not a live reference."""
    s = _make_state(RequestOutputKind.DELTA)
    out = s._new_completion_output([42], None, None)
    assert out.cumulative_token_ids is not _DETOK.output_token_ids


# ---------------------------------------------------------------------------
# No-detokenizer regression tests (Concern 2)
# ---------------------------------------------------------------------------

_NO_DETOK_STATE_KWARGS = {
    **_DEFAULT_STATE_KWARGS,
    "detokenizer": None,
    "logprobs_processor": None,
}


def _make_no_detok_state(output_kind: RequestOutputKind):
    return OmniRequestState(**_NO_DETOK_STATE_KWARGS, output_kind=output_kind)


def test_token_id_delta_retains_ids_and_latents_until_final_consolidation(mocker):
    state = _make_state(RequestOutputKind.DELTA)
    state.detokenizer = mocker.MagicMock(
        output_token_ids=[10],
        get_next_output_text=mocker.MagicMock(return_value=""),
        num_output_tokens=mocker.MagicMock(return_value=1),
    )
    first_ids = torch.tensor([[1, 2]], dtype=torch.long)
    last_ids = torch.tensor([[3, 4]], dtype=torch.long)
    first_latent = torch.tensor([[0.1, 0.2, 0.3]])
    last_latent = torch.tensor([[0.4, 0.5, 0.6]])
    state.add_multimodal_tensor({"model_outputs": first_ids, "latent": first_latent}, mm_type="token_ids")

    first = state.make_request_output([10], None, None, None)

    assert first is not None and not isinstance(first, PoolingRequestOutput)
    first_completion = first.outputs[0]
    assert set(state.mm_accumulated) == {"token_ids", "latent"}
    torch.testing.assert_close(first_completion.multimodal_output["token_ids"], first_ids)
    torch.testing.assert_close(first_completion.multimodal_output["latent"], first_latent)
    assert first_completion.cumulative_token_ids == [10]

    state.detokenizer.output_token_ids.append(11)
    state.add_multimodal_tensor({"model_outputs": last_ids, "latent": last_latent}, mm_type="token_ids")
    final = state.make_request_output([11], None, FinishReason.STOP, None)

    assert final is not None and not isinstance(final, PoolingRequestOutput)
    completion = final.outputs[0]
    assert set(state.mm_accumulated) == {"token_ids", "latent"}
    torch.testing.assert_close(completion.multimodal_output["token_ids"], torch.cat([first_ids, last_ids], dim=0))
    torch.testing.assert_close(completion.multimodal_output["latent"], torch.cat([first_latent, last_latent], dim=0))
    # Completion tokens remain on their own cumulative path, independent of
    # tensor payload IDs; the earlier completion keeps its original snapshot.
    assert completion.cumulative_token_ids == [10, 11]
    assert first_completion.cumulative_token_ids == [10]


@pytest.mark.parametrize(
    ("engine_output_type", "expected_key", "expected_values"),
    [
        (None, "text", [[0, 1, 2], [3, 4, 5]]),
        ("text", "text", [[0, 1, 2], [3, 4, 5]]),
        ("image", "image", [[0, 1, 2], [3, 4, 5]]),
        ("latent", "latent", [[0, 1, 2], [3, 4, 5]]),
        ("token_ids", "token_ids", [[0, 1, 2], [3, 4, 5]]),
        ("audio", "audio", [[0, 1, 2, 3, 4, 5]]),
        ("text+image", "image", [[0, 1, 2], [3, 4, 5]]),
        ("text,latent", "latent", [[0, 1, 2], [3, 4, 5]]),
        ("text+audio", "audio", [[0, 1, 2, 3, 4, 5]]),
        ("text+token_ids", "token_ids", [[0, 1, 2], [3, 4, 5]]),
        ("latent,token_ids", "latent", [[0, 1, 2], [3, 4, 5]]),
        ("image+token_ids", "image", [[0, 1, 2], [3, 4, 5]]),
        ("audio+token_ids", "audio", [[0, 1, 2, 3, 4, 5]]),
    ],
)
def test_engine_output_type_controls_payload_key_and_concatenation(engine_output_type, expected_key, expected_values):
    """Canonical config values retain output naming and tensor merge behavior."""
    processor = MultimodalOutputProcessor(
        tokenizer=None,
        log_stats=False,
        engine_core_output_type=engine_output_type,
    )
    state = _make_no_detok_state(RequestOutputKind.FINAL_ONLY)
    processor.request_states[state.request_id] = state
    processor.external_req_ids[state.external_req_id].append(state.request_id)

    first = OmniEngineCoreOutput(
        request_id=state.request_id,
        new_token_ids=[10],
        multimodal_output={"model_outputs": torch.tensor([[0, 1, 2]])},
    )
    assert not processor.process_outputs([first]).request_outputs

    last = OmniEngineCoreOutput(
        request_id=state.request_id,
        new_token_ids=[11],
        finish_reason=FinishReason.STOP,
        multimodal_output={"model_outputs": torch.tensor([[3, 4, 5]])},
    )
    result = processor.process_outputs([last])
    assert len(result.request_outputs) == 1
    payload = result.request_outputs[0].outputs[0].multimodal_output
    assert set(payload) == {expected_key}
    torch.testing.assert_close(payload[expected_key], torch.tensor(expected_values))


def test_no_detokenizer_completion_output():
    """_new_completion_output works when detokenizer is None (generation stages)."""
    s = _make_no_detok_state(RequestOutputKind.CUMULATIVE)
    s.add_multimodal_tensor(torch.randn(10), mm_type=AUDIO)
    out = s._new_completion_output([1, 2], None, None)
    # Should still produce output with empty text and the token_ids as-is
    assert out.text == ""
    assert list(out.token_ids) == [1, 2]
    assert hasattr(out, "cumulative_token_ids")
    assert list(out.cumulative_token_ids) == [1, 2]
    # Multimodal data should be attached
    assert AUDIO in out.multimodal_output


def test_no_detokenizer_make_request_output():
    """make_request_output works without detokenizer when multimodal data is present."""
    s = _make_no_detok_state(RequestOutputKind.CUMULATIVE)
    s.add_multimodal_tensor(torch.randn(10), mm_type=AUDIO)
    result = s.make_request_output([], None, FinishReason.STOP, None)
    assert result is not None
    assert not isinstance(result, PoolingRequestOutput)
    assert AUDIO in result.outputs[0].multimodal_output


@pytest.mark.parametrize("cache_miss", [False, True])
def test_pooling_completion_uses_upstream_output_and_finishes_request(cache_miss):
    """Native pooling success and cache-miss errors retain their output types."""
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    request = OmniEngineCoreRequest(
        request_id="aligner-internal",
        external_req_id="aligner-external",
        prompt_token_ids=[10, 11],
        mm_features=None,
        sampling_params=None,
        pooling_params=PoolingParams(task="token_classify"),
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    processor.add_request(request, prompt=None, parent_req=None, request_index=0, queue=None)
    timestamps = torch.tensor([[0, 125], [125, 300]], dtype=torch.int32)

    processed = processor.process_outputs(
        [
            OmniEngineCoreOutput(
                request_id=request.request_id,
                new_token_ids=[],
                pooling_output=None if cache_miss else timestamps,
                finish_reason=FinishReason.ERROR if cache_miss else FinishReason.STOP,
                mm_cache_miss_hashes=["audio-feature"] if cache_miss else None,
            )
        ]
    )

    assert len(processed.request_outputs) == 1
    output = processed.request_outputs[0]
    assert isinstance(output, PoolingRequestOutput)
    assert output.request_id == request.external_req_id
    assert output.prompt_token_ids == request.prompt_token_ids
    assert output.finished
    if cache_miss:
        assert output.error is not None
        assert output.error.code == "multimodal_cache_miss"
        assert output.error.retryable
        assert output.outputs.data.numel() == 0
    else:
        assert output.error is None
        torch.testing.assert_close(output.outputs.data, timestamps)
    assert request.request_id not in processor.request_states
    assert request.external_req_id not in processor.external_req_ids


def test_add_request_normalizes_numpy_prompt_ids_before_upstream_detokenizer(monkeypatch):
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    request = OmniEngineCoreRequest(
        request_id="numpy-prompt",
        external_req_id="numpy-prompt",
        prompt_token_ids=np.array([10, 11], dtype=np.int32),
        mm_features=None,
        sampling_params=None,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    captured = {}

    def fake_from_new_request(**kwargs):
        captured["prompt_token_ids"] = kwargs["request"].prompt_token_ids
        return SimpleNamespace(
            external_req_id="numpy-prompt",
            is_pooling_request=False,
        )

    monkeypatch.setattr(OmniRequestState, "from_new_request", staticmethod(fake_from_new_request))

    processor.add_request(request, prompt=None)

    assert captured["prompt_token_ids"] == [10, 11]


def test_admission_error_returns_external_pause_message():
    """A queue=None generation request must surface RequestError, not a chunk."""
    kwargs = dict(_NO_DETOK_STATE_KWARGS)
    kwargs["request_id"] = "internal"
    kwargs["external_req_id"] = "ext"
    state = OmniRequestState(**kwargs, output_kind=RequestOutputKind.CUMULATIVE, stream_input=True)
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False, engine_core_output_type="audio")
    processor.request_states[state.request_id] = state
    processor.external_req_ids[state.external_req_id].append(state.request_id)
    pause = "Generation is paused. Please retry after it resumes."

    processed = processor.process_outputs(
        [
            OmniEngineCoreOutput(
                request_id="internal",
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                error=RequestError(code="engine_paused", message=pause, retryable=True),
                multimodal_output={"audio": torch.tensor([1.0, 2.0])},
            )
        ]
    )

    assert processed.reqs_to_abort == ["internal"]
    assert len(processed.request_outputs) == 1
    output = processed.request_outputs[0]
    assert output.request_id == "ext"
    assert output.error == pause
    assert output.error_type == "engine_paused"
    assert output.finished is True
    assert output.outputs == []
    assert state.mm_accumulated.is_empty
    assert "internal" not in processor.request_states


def test_no_detokenizer_preserves_explicit_audio_skip():
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False, output_modality=OutputModality.AUDIO)
    state = _make_no_detok_state(RequestOutputKind.FINAL_ONLY)
    processor.request_states[state.request_id] = state
    processor.external_req_ids[state.external_req_id].append(state.request_id)
    terminal = OmniEngineCoreOutput(
        request_id=state.request_id, new_token_ids=[], finish_reason=FinishReason.STOP, skip_generation=True
    )
    [result] = processor.process_outputs([terminal]).request_outputs
    assert result.finished
    [completion] = result.outputs
    assert completion.finish_reason == "stop"
    assert completion.multimodal_output == {"skip_generation": True}


def test_no_detokenizer_generation_cache_miss_keeps_multimodal_completion():
    """A generation-stage error must retain its completion type and payload."""
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False, output_modality=OutputModality.AUDIO)
    state = _make_no_detok_state(RequestOutputKind.CUMULATIVE)
    processor.request_states[state.request_id] = state
    processor.external_req_ids[state.external_req_id].append(state.request_id)
    audio = torch.tensor([0.1, 0.2])

    processed = processor.process_outputs(
        [
            OmniEngineCoreOutput(
                request_id=state.request_id,
                new_token_ids=[],
                multimodal_output={AUDIO: audio},
                finish_reason=FinishReason.ERROR,
                mm_cache_miss_hashes=["audio-feature"],
            )
        ]
    )

    assert len(processed.request_outputs) == 1
    output = processed.request_outputs[0]
    assert isinstance(output, RequestOutput)
    assert output.finished
    torch.testing.assert_close(output.outputs[0].multimodal_output[AUDIO], audio)
    assert state.request_id not in processor.request_states


def test_no_detokenizer_process_outputs_returns_nonterminal_audio_chunk(monkeypatch):
    """Generation-stage MM-only chunks must reach the orchestrator.

    StagePool registers generation requests without a per-request collector,
    so the processor return value is the only path from Stage2 to
    Orchestrator._handle_processed_outputs().
    """
    state = _make_no_detok_state(RequestOutputKind.DELTA)
    processor = object.__new__(MultimodalOutputProcessor)
    processor.output_modality = OutputModality.AUDIO
    processor.request_states = {"r": state}
    upstream_result = SimpleNamespace(request_outputs=[], reqs_to_abort=[])
    monkeypatch.setattr(
        VLLMOutputProcessor,
        "process_outputs",
        lambda *_args, **_kwargs: upstream_result,
    )
    engine_output = SimpleNamespace(
        request_id="r",
        multimodal_output={
            "model_outputs": torch.arange(8, dtype=torch.float32),
            "sr": torch.tensor(24000, dtype=torch.int32),
        },
        output_type="audio",
        pooling_output=None,
        new_token_ids=[],
        finish_reason=None,
        stop_reason=None,
        kv_transfer_params=None,
        ec_transfer_params=None,
        routed_experts=None,
        num_cached_tokens=0,
        error=None,
    )

    result = processor.process_outputs([engine_output])

    assert len(result.request_outputs) == 1
    assert result.request_outputs[0].request_id == "r"
    assert AUDIO in result.request_outputs[0].outputs[0].multimodal_output


def _make_mm_only_output_processor(monkeypatch):
    processor = object.__new__(MultimodalOutputProcessor)
    processor.output_modality = OutputModality.AUDIO
    processor.request_states = {"r": _make_no_detok_state(RequestOutputKind.DELTA)}
    processor.tracing_enabled = False
    monkeypatch.setattr(
        VLLMOutputProcessor,
        "process_outputs",
        lambda *_args, **_kwargs: SimpleNamespace(
            request_outputs=[],
            reqs_to_abort=[],
        ),
    )

    def finish_request(req_state):
        processor.request_states.pop(req_state.request_id, None)

    processor._finish_request = finish_request
    return processor


def _audio_engine_output(*, is_segment_finished: bool, is_last_chunk: bool):
    return SimpleNamespace(
        request_id="r",
        multimodal_output={
            "model_outputs": torch.arange(8, dtype=torch.float32),
            "meta.tts_is_last_chunk": torch.tensor([int(is_last_chunk)]),
        },
        output_type="audio",
        pooling_output=None,
        new_token_ids=[],
        finish_reason=FinishReason.STOP,
        stop_reason=None,
        kv_transfer_params=None,
        ec_transfer_params=None,
        routed_experts=None,
        num_cached_tokens=0,
        is_segment_finished=is_segment_finished,
        error=None,
    )


def test_mm_only_segment_finish_retains_request_state_for_next_audio_chunk(monkeypatch):
    processor = _make_mm_only_output_processor(monkeypatch)

    first = processor.process_outputs([_audio_engine_output(is_segment_finished=True, is_last_chunk=False)])

    assert "r" in processor.request_states
    assert len(first.request_outputs) == 1
    assert first.request_outputs[0].finished is False

    second = processor.process_outputs([_audio_engine_output(is_segment_finished=False, is_last_chunk=True)])

    assert len(second.request_outputs) == 1
    assert second.request_outputs[0].finished is True
    assert "r" not in processor.request_states


def test_mm_only_nonfinal_audio_retains_state_without_segment_marker(monkeypatch):
    processor = _make_mm_only_output_processor(monkeypatch)

    first = processor.process_outputs([_audio_engine_output(is_segment_finished=False, is_last_chunk=False)])

    assert "r" in processor.request_states
    assert len(first.request_outputs) == 1
    assert first.request_outputs[0].finished is False

    second = processor.process_outputs([_audio_engine_output(is_segment_finished=False, is_last_chunk=True)])

    assert len(second.request_outputs) == 1
    assert second.request_outputs[0].finished is True
    assert "r" not in processor.request_states


@pytest.mark.parametrize("segment_finished", [False, True])
def test_mm_only_same_batch_preserves_audio_deltas(segment_finished):
    state = _make_no_detok_state(RequestOutputKind.DELTA)
    processor = _stats_processor(state)
    chunks = [torch.tensor([0.1, 0.2]), torch.tensor([0.3])]
    outputs = [
        OmniEngineCoreOutput(
            request_id=state.request_id,
            new_token_ids=[],
            multimodal_output={"model_outputs": audio, "meta.tts_is_last_chunk": torch.tensor([index])},
            finish_reason=FinishReason.STOP,
            is_segment_finished=segment_finished and index == 0,
        )
        for index, audio in enumerate(chunks)
    ]

    processed = processor.process_outputs(outputs)

    assert [out.finished for out in processed.request_outputs] == [False, True]
    for index, out in enumerate(processed.request_outputs):
        payload = out.outputs[0].multimodal_output
        torch.testing.assert_close(payload[AUDIO], chunks[index])
        assert payload["meta"]["tts_is_last_chunk"].item() == index
    assert state.request_id not in processor.request_states
    assert not processed.reqs_to_abort


def test_mm_only_terminal_finish_removes_request_state(monkeypatch):
    processor = _make_mm_only_output_processor(monkeypatch)

    result = processor.process_outputs([_audio_engine_output(is_segment_finished=False, is_last_chunk=True)])

    assert len(result.request_outputs) == 1
    assert result.request_outputs[0].finished is True
    assert "r" not in processor.request_states


def test_no_detokenizer_make_request_output_with_routed_experts():
    """make_request_output accepts the routed_experts arg that the multimodal
    output channel (_process_mm_only_outputs) passes, and attaches it to the
    completion output.

    routed_experts is omni-specific keyword-only: the 6th positional now
    matches upstream's ec_transfer_params so that super().process_outputs()
    calls do not misroute it.
    """
    s = _make_no_detok_state(RequestOutputKind.CUMULATIVE)
    s.add_multimodal_tensor(torch.randn(10), mm_type=AUDIO)
    routed_experts = np.zeros((2, 3), dtype=np.int32)
    # Mirror the exact call shape of _process_mm_only_outputs.
    result = s.make_request_output([], None, FinishReason.STOP, None, None, routed_experts=routed_experts)
    assert result is not None
    assert not isinstance(result, PoolingRequestOutput)
    assert result.outputs[0].routed_experts is routed_experts


def test_no_detokenizer_stream_interval_skipped():
    """stream_interval > 1 does not crash when detokenizer is None."""
    kwargs = {**_NO_DETOK_STATE_KWARGS, "stream_interval": 5}
    s = OmniRequestState(**kwargs, output_kind=RequestOutputKind.DELTA)
    s.add_multimodal_tensor(torch.randn(10), mm_type=AUDIO)
    # Should not assert; stream_interval logic is simply skipped
    result = s.make_request_output([], None, FinishReason.STOP, None)
    assert result is not None


def test_no_detokenizer_final_only():
    """FINAL_ONLY with no detokenizer returns None until finish."""
    s = _make_no_detok_state(RequestOutputKind.FINAL_ONLY)
    s.add_multimodal_tensor(torch.randn(10), mm_type=AUDIO)
    # Non-finish step should return None
    assert s.make_request_output([], None, None, None) is None
    # Finish step should return output
    result = s.make_request_output([], None, FinishReason.STOP, None)
    assert result is not None
    assert AUDIO in result.outputs[0].multimodal_output


def test_mm_only_outputs_update_iteration_stats():
    processor = MultimodalOutputProcessor(
        tokenizer=None,
        log_stats=True,
        engine_core_output_type=AUDIO,
    )
    state = _make_no_detok_state(RequestOutputKind.CUMULATIVE)
    processor.request_states[state.request_id] = state
    processor.external_req_ids[state.external_req_id].append(state.request_id)

    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=4,
        num_local_cached_tokens=0,
        num_external_cached_tokens=0,
    )
    output = OmniEngineCoreOutput(
        request_id=state.request_id,
        new_token_ids=[10, 11],
        finish_reason=FinishReason.STOP,
        events=[
            EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
            EngineCoreEvent(EngineCoreEventType.SCHEDULED, 2.0),
        ],
        prefill_stats=prefill_stats,
        multimodal_output={AUDIO: torch.ones(1, 8)},
    )
    iteration_stats = IterationStats()

    processor.process_outputs(
        [output],
        engine_core_timestamp=3.0,
        iteration_stats=iteration_stats,
    )

    assert iteration_stats.num_prompt_tokens == 4
    assert iteration_stats.num_generation_tokens == 2
    assert len(iteration_stats.time_to_first_tokens_iter) == 1
    assert len(iteration_stats.finished_requests) == 1
    finished = iteration_stats.finished_requests[0]
    assert finished.finish_reason == FinishReason.STOP
    assert finished.num_prompt_tokens == state.prompt_len
    assert finished.num_generation_tokens == 2


_PHASE_KEYS = ("vllm_queued_ms", "vllm_prefill_ms", "vllm_decode_ms", "vllm_num_preemptions")


@pytest.mark.parametrize(
    ("timestamps", "expected"),
    [
        pytest.param(
            dict(num_preemptions=1, queued_ts=100.0, scheduled_ts=100.25, first_token_ts=100.75, last_token_ts=102.0),
            {"vllm_queued_ms": 250.0, "vllm_prefill_ms": 500.0, "vllm_decode_ms": 1250.0, "vllm_num_preemptions": 1},
            id="all_events",
        ),
        pytest.param(
            # A one-token output and an immediate schedule are measured zeros.
            dict(queued_ts=10.0, scheduled_ts=10.0, first_token_ts=10.5, last_token_ts=10.5),
            {"vllm_queued_ms": 0.0, "vllm_prefill_ms": 500.0, "vllm_decode_ms": 0.0, "vllm_num_preemptions": 0},
            id="measured_zero",
        ),
        pytest.param(dict(), {}, id="nothing_observed"),
        pytest.param(
            # No QUEUED/SCHEDULED: "first_token_ts - 0.0" would invent a prefill.
            dict(first_token_ts=50.0, last_token_ts=50.5),
            {"vllm_decode_ms": 500.0},
            id="no_engine_core_events",
        ),
        pytest.param(
            dict(scheduled_ts=5.0, first_token_ts=6.0, last_token_ts=7.0),
            {"vllm_prefill_ms": 1000.0, "vllm_decode_ms": 1000.0, "vllm_num_preemptions": 0},
            id="no_queued_event",
        ),
        pytest.param(
            # Finished (e.g. aborted) before it was ever scheduled.
            dict(queued_ts=7.0),
            {"vllm_num_preemptions": 0},
            id="never_scheduled",
        ),
        pytest.param(
            # The first output was processed without stats, so no first token.
            dict(queued_ts=1.0, scheduled_ts=2.0, last_token_ts=3.0),
            {"vllm_queued_ms": 1000.0, "vllm_num_preemptions": 0},
            id="no_first_token",
        ),
        pytest.param(
            dict(queued_ts=5.0, scheduled_ts=4.0, first_token_ts=6.0, last_token_ts=5.5),
            {"vllm_prefill_ms": 2000.0, "vllm_num_preemptions": 0},
            id="negative_intervals",
        ),
    ],
)
def test_native_phase_split_omits_unobserved_intervals(timestamps, expected):
    metrics = output_processor._native_phase_metrics(RequestStateStats(**timestamps))

    assert metrics == pytest.approx(expected)


def _make_text_stage_state(*, stream_input: bool = False) -> OmniRequestState:
    # vLLM's no-tokenizer detokenizer keeps the output on the AR text path
    # (upstream process_outputs) instead of the multimodal-only path.
    return OmniRequestState(
        **{
            **_DEFAULT_STATE_KWARGS,
            "detokenizer": IncrementalDetokenizer(),
            "logprobs_processor": LogprobsProcessor(
                tokenizer=None,
                logprobs=None,
                prompt_logprobs=None,
                cumulative_logprob=None,
                num_logprobs=None,
                num_prompt_logprobs=None,
            ),
        },
        output_kind=RequestOutputKind.CUMULATIVE,
        stream_input=stream_input,
    )


def _stats_processor(state: OmniRequestState) -> MultimodalOutputProcessor:
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=True, engine_core_output_type=AUDIO)
    processor.request_states[state.request_id] = state
    processor.external_req_ids[state.external_req_id].append(state.request_id)
    return processor


def _stats_output(
    *, events=None, finish_reason=None, is_segment_finished=False, new_token_ids=(10,)
) -> OmniEngineCoreOutput:
    return OmniEngineCoreOutput(
        request_id="r",
        new_token_ids=list(new_token_ids),
        events=events,
        finish_reason=finish_reason,
        is_segment_finished=is_segment_finished,
        multimodal_output={AUDIO: torch.ones(1, 4)},
    )


@pytest.mark.parametrize(
    "make_state",
    [_make_text_stage_state, lambda: _make_no_detok_state(RequestOutputKind.CUMULATIVE)],
    ids=["ar_text_path", "mm_only_path"],
)
def test_engine_core_events_reach_native_phase_split(make_state):
    state = make_state()
    processor = _stats_processor(state)
    prefill = _stats_output(
        events=[
            EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
            EngineCoreEvent(EngineCoreEventType.SCHEDULED, 1.25),
        ]
    )
    processor.process_outputs([prefill], engine_core_timestamp=1.75, iteration_stats=IterationStats())
    decode = _stats_output(
        events=[
            EngineCoreEvent(EngineCoreEventType.PREEMPTED, 2.0),
            # Re-scheduling after preemption must not move the prefill start.
            EngineCoreEvent(EngineCoreEventType.SCHEDULED, 2.5),
        ],
        finish_reason=FinishReason.LENGTH,
    )
    iteration_stats = IterationStats()
    processor.process_outputs([decode], engine_core_timestamp=3.0, iteration_stats=iteration_stats)

    record = processor.pop_native_text_metrics("r")

    assert {key: record[key] for key in _PHASE_KEYS} == pytest.approx(
        {"vllm_queued_ms": 250.0, "vllm_prefill_ms": 500.0, "vllm_decode_ms": 1250.0, "vllm_num_preemptions": 1}
    )
    finished = iteration_stats.finished_requests[0]
    assert record["vllm_queued_ms"] == pytest.approx(finished.queued_time * 1000.0)
    assert record["vllm_prefill_ms"] == pytest.approx(finished.prefill_time * 1000.0)
    assert record["vllm_decode_ms"] == pytest.approx(finished.decode_time * 1000.0)
    assert record["vllm_num_preemptions"] == finished.num_preemptions


def test_native_phase_split_with_coalesced_decode_output():
    # A final audio stage folds token-only decode steps into its next emitted
    # output (is_coalesced). The scheduler never holds the output that carries
    # prefill stats, and a coalesced output is stamped when it is emitted, so
    # the split is unchanged; only its ITL sample is dropped.
    state = _make_no_detok_state(RequestOutputKind.CUMULATIVE)
    processor = _stats_processor(state)
    coalesced = _stats_output(new_token_ids=(11, 12, 13))
    coalesced.is_coalesced = True
    steps = [
        (
            1.75,
            _stats_output(
                events=[
                    EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
                    EngineCoreEvent(EngineCoreEventType.SCHEDULED, 1.25),
                ]
            ),
        ),
        (2.0, _stats_output()),
        (2.5, coalesced),
        (3.0, _stats_output(finish_reason=FinishReason.STOP)),
    ]
    itls = []
    for timestamp, output in steps:
        iteration_stats = IterationStats()
        processor.process_outputs([output], engine_core_timestamp=timestamp, iteration_stats=iteration_stats)
        itls += iteration_stats.inter_token_latencies_iter

    record = processor.pop_native_text_metrics("r")

    assert _phase_split(record) == pytest.approx(
        {"vllm_queued_ms": 250.0, "vllm_prefill_ms": 500.0, "vllm_decode_ms": 1250.0, "vllm_num_preemptions": 0}
    )
    finished = iteration_stats.finished_requests[0]
    assert record["vllm_decode_ms"] == pytest.approx(finished.decode_time * 1000.0)
    assert finished.num_generation_tokens == 6
    assert itls == pytest.approx([0.25, 0.5])


def test_one_shot_generation_phase_split_reports_whole_run_as_prefill():
    # A generation stage that emits a single token-less output at stop: the
    # first engine-core output sets the first-token timestamp, so the whole
    # run is prefill and decode is a measured 0.
    state = _make_no_detok_state(RequestOutputKind.CUMULATIVE)
    processor = _stats_processor(state)
    only = _stats_output(
        events=[
            EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
            EngineCoreEvent(EngineCoreEventType.SCHEDULED, 1.25),
        ],
        finish_reason=FinishReason.STOP,
        new_token_ids=(),
    )
    processor.process_outputs([only], engine_core_timestamp=2.0, iteration_stats=IterationStats())

    record = processor.pop_native_text_metrics("r")

    assert {key: record[key] for key in _PHASE_KEYS} == pytest.approx(
        {"vllm_queued_ms": 250.0, "vllm_prefill_ms": 750.0, "vllm_decode_ms": 0.0, "vllm_num_preemptions": 0}
    )


def test_first_output_without_stats_leaves_prefill_and_decode_out():
    # The orchestrator flushes a codec stage's first audio frame without
    # iteration stats, so the native first-token timestamp is never set.
    processor = _stats_processor(_make_no_detok_state(RequestOutputKind.CUMULATIVE))
    processor.process_outputs([_stats_output()], engine_core_timestamp=1.5, iteration_stats=None)
    processor.process_outputs(
        [
            _stats_output(
                events=[
                    EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
                    EngineCoreEvent(EngineCoreEventType.SCHEDULED, 1.25),
                ],
                finish_reason=FinishReason.STOP,
            )
        ],
        engine_core_timestamp=2.0,
        iteration_stats=IterationStats(),
    )

    record = processor.pop_native_text_metrics("r")

    assert {key: record[key] for key in _PHASE_KEYS if key in record} == pytest.approx(
        {"vllm_queued_ms": 250.0, "vllm_num_preemptions": 0}
    )


@pytest.mark.parametrize(
    ("stats_on", "is_segment_finished"),
    [(False, False), (True, True)],
    ids=["stats_off", "segment_finish"],
)
def test_no_native_phase_split_without_finished_request_stats(stats_on, is_segment_finished):
    # Only a terminal finish with stats on is a finished vLLM request.
    processor = _stats_processor(_make_no_detok_state(RequestOutputKind.CUMULATIVE))
    processor.process_outputs(
        [
            _stats_output(
                events=[
                    EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
                    EngineCoreEvent(EngineCoreEventType.SCHEDULED, 1.25),
                ],
                finish_reason=FinishReason.STOP,
                is_segment_finished=is_segment_finished,
            )
        ],
        engine_core_timestamp=1.75,
        iteration_stats=IterationStats() if stats_on else None,
    )

    record = processor.pop_native_text_metrics("r")

    assert not set(_PHASE_KEYS) & set(record)


def _streaming_input(arrival_time: float, *, resumable: bool = True) -> SimpleNamespace:
    # The EngineCoreRequest fields the output processor reads for a request
    # that is already registered: the next input segment, or (resumable=False)
    # the end of the input stream.
    return SimpleNamespace(request_id="r", resumable=resumable, prompt_token_ids=[1], arrival_time=arrival_time)


def _phase_split(record: dict) -> dict:
    return {key: record[key] for key in _PHASE_KEYS if key in record}


@pytest.mark.parametrize("next_input_before_stop", [True, False], ids=["queued_before_stop", "after_stop"])
def test_text_path_phase_split_covers_last_streaming_segment(next_input_before_stop):
    # On the AR text path, vLLM's process_outputs applies the next streaming
    # update at a segment stop instead of finishing the request, and the
    # update restarts the request stats.
    processor = _stats_processor(_make_text_stage_state(stream_input=True))
    processor.process_outputs(
        [
            _stats_output(
                events=[
                    EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
                    EngineCoreEvent(EngineCoreEventType.SCHEDULED, 1.25),
                ]
            )
        ],
        engine_core_timestamp=1.75,
        iteration_stats=IterationStats(),
    )
    stop_events = None
    if next_input_before_stop:
        processor.add_request(_streaming_input(2.9), prompt=None)
        # The scheduler starts the queued segment at the stop, so its QUEUED
        # event rides on segment 1's last output, before the stats restart.
        stop_events = [EngineCoreEvent(EngineCoreEventType.QUEUED, 3.0)]
    stop_stats = IterationStats()
    processor.process_outputs(
        [_stats_output(events=stop_events, finish_reason=FinishReason.STOP, is_segment_finished=True)],
        engine_core_timestamp=3.0,
        iteration_stats=stop_stats,
    )
    segment_1 = processor.pop_native_text_metrics("r")

    segment_2_events = [EngineCoreEvent(EngineCoreEventType.SCHEDULED, 4.0)]
    if not next_input_before_stop:
        processor.add_request(_streaming_input(3.4), prompt=None)
        segment_2_events.insert(0, EngineCoreEvent(EngineCoreEventType.QUEUED, 3.5))
    processor.add_request(_streaming_input(4.1, resumable=False), prompt=None)
    processor.process_outputs(
        [_stats_output(events=segment_2_events)], engine_core_timestamp=4.5, iteration_stats=IterationStats()
    )
    final_stats = IterationStats()
    processor.process_outputs(
        [_stats_output(finish_reason=FinishReason.STOP)], engine_core_timestamp=6.0, iteration_stats=final_stats
    )
    segment_2 = processor.pop_native_text_metrics("r")

    assert not stop_stats.finished_requests and not _phase_split(segment_1)
    expected = {"vllm_prefill_ms": 500.0, "vllm_decode_ms": 1500.0, "vllm_num_preemptions": 0}
    if not next_input_before_stop:
        expected["vllm_queued_ms"] = 500.0
    assert _phase_split(segment_2) == pytest.approx(expected)
    assert len(final_stats.finished_requests) == 1


def test_text_path_stop_after_input_end_carries_phase_split():
    # The end of input reaches the output processor before the engine core,
    # so the engine core still reports the last segment's stop as a segment
    # stop. vLLM's process_outputs finishes the request on it, and the split
    # matches the FinishedRequestStats recorded there.
    processor = _stats_processor(_make_text_stage_state(stream_input=True))
    processor.process_outputs(
        [
            _stats_output(
                events=[
                    EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
                    EngineCoreEvent(EngineCoreEventType.SCHEDULED, 1.25),
                ]
            )
        ],
        engine_core_timestamp=1.75,
        iteration_stats=IterationStats(),
    )
    processor.add_request(_streaming_input(2.0, resumable=False), prompt=None)
    iteration_stats = IterationStats()
    processor.process_outputs(
        [_stats_output(finish_reason=FinishReason.STOP, is_segment_finished=True)],
        engine_core_timestamp=3.0,
        iteration_stats=iteration_stats,
    )
    record = processor.pop_native_text_metrics("r")

    assert "r" not in processor.request_states
    assert _phase_split(record) == pytest.approx(
        {"vllm_queued_ms": 250.0, "vllm_prefill_ms": 500.0, "vllm_decode_ms": 1250.0, "vllm_num_preemptions": 0}
    )
    (finished,) = iteration_stats.finished_requests
    assert record["vllm_prefill_ms"] == pytest.approx(finished.prefill_time * 1000.0)
    assert record["vllm_decode_ms"] == pytest.approx(finished.decode_time * 1000.0)


def test_generation_stage_phase_split_spans_streaming_segments():
    # The multimodal-only path does not apply streaming updates, so the stats
    # of a generation stage do not restart between segments.
    state = OmniRequestState(**_NO_DETOK_STATE_KWARGS, output_kind=RequestOutputKind.CUMULATIVE, stream_input=True)
    processor = _stats_processor(state)
    processor.process_outputs(
        [
            _stats_output(
                events=[
                    EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0),
                    EngineCoreEvent(EngineCoreEventType.SCHEDULED, 1.25),
                ]
            )
        ],
        engine_core_timestamp=1.75,
        iteration_stats=IterationStats(),
    )
    processor.process_outputs(
        [_stats_output(finish_reason=FinishReason.STOP, is_segment_finished=True)],
        engine_core_timestamp=3.0,
        iteration_stats=IterationStats(),
    )
    segment_1 = processor.pop_native_text_metrics("r")
    processor.add_request(_streaming_input(3.4), prompt=None)
    processor.add_request(_streaming_input(4.1, resumable=False), prompt=None)
    processor.process_outputs(
        [
            _stats_output(
                events=[
                    EngineCoreEvent(EngineCoreEventType.QUEUED, 3.5),
                    EngineCoreEvent(EngineCoreEventType.SCHEDULED, 4.0),
                ]
            )
        ],
        engine_core_timestamp=4.5,
        iteration_stats=IterationStats(),
    )
    processor.process_outputs(
        [_stats_output(finish_reason=FinishReason.STOP)], engine_core_timestamp=6.0, iteration_stats=IterationStats()
    )
    record = processor.pop_native_text_metrics("r")

    assert not _phase_split(segment_1)
    # Prefill is segment 1's; decode runs from segment 1's first output to the
    # last output; segment 2's QUEUED comes after the first SCHEDULED, so the
    # queue interval would be negative and is left out.
    assert _phase_split(record) == pytest.approx(
        {"vllm_prefill_ms": 500.0, "vllm_decode_ms": 4250.0, "vllm_num_preemptions": 0}
    )


def test_ec_transfer_params_survive_both_construction_paths():
    """v0.28 contract: encoder-cache transfer metadata must reach
    RequestOutput.ec_transfer_params through BOTH omni construction paths —
    the upstream-delegating one (logprobs processor present) and the
    no-detokenizer generation-stage one (direct RequestOutput build).
    Regression: the override accepted the argument but dropped it."""
    ec = {"remote_handle": "enc-cache-1"}

    state = _make_state(RequestOutputKind.CUMULATIVE)
    out = state.make_request_output([1], None, None, None, {"kv": 1}, ec)
    assert out is not None and out.ec_transfer_params == ec

    kwargs = dict(_DEFAULT_STATE_KWARGS)
    kwargs.update(logprobs_processor=None, detokenizer=None)
    gen_state = OmniRequestState(**kwargs, output_kind=RequestOutputKind.CUMULATIVE)
    completion = gen_state._new_completion_output([1], None, None)
    direct = gen_state._new_request_output("r", [completion], False, {"kv": 1}, ec)
    assert direct.ec_transfer_params == ec


def test_num_cache_creation_tokens_reaches_direct_request_output():
    """v0.28 contract: prefix-cache creation usage must reach
    RequestOutput.num_cache_creation_tokens through the no-detokenizer
    direct build, which previously passed only num_cached_tokens."""
    kwargs = dict(_DEFAULT_STATE_KWARGS)
    kwargs.update(logprobs_processor=None, detokenizer=None)
    gen_state = OmniRequestState(**kwargs, output_kind=RequestOutputKind.CUMULATIVE)
    gen_state.num_cached_tokens = 3
    gen_state.num_cache_creation_tokens = 2

    completion = gen_state._new_completion_output([1], None, None)
    direct = gen_state._new_request_output("r", [completion], False, None, None)

    assert direct.num_cached_tokens == 3
    assert direct.num_cache_creation_tokens == 2


def _abort_processor_with_parent(child_ids: list[str]):
    processor = object.__new__(MultimodalOutputProcessor)
    processor.request_states = {}
    processor.external_req_ids = {}
    processor.parent_requests = {}
    processor._native_text_metrics_by_request = {}
    processor.lora_states = SimpleNamespace(request_finished=lambda *_args, **_kwargs: None)
    processor.admission_stats = None
    parent = SimpleNamespace(request_id="parent", child_requests=set(child_ids))
    processor.parent_requests["parent"] = parent
    for child_id in child_ids:
        req_state = SimpleNamespace(
            parent_req=parent,
            lora_name=None,
            output_kind=RequestOutputKind.CUMULATIVE,
            detokenizer=SimpleNamespace(output_token_ids=[7, 8]),
            queue=None,
            external_req_id="parent",
            make_request_output=MagicMock(return_value=SimpleNamespace(request_id=child_id)),
        )
        processor.request_states[child_id] = req_state
    return processor, parent


def test_abort_last_parallel_child_drops_parent_request():
    processor, parent = _abort_processor_with_parent(["0_parent", "1_parent"])

    aborted, _outputs = processor.abort_requests_collecting_outputs(["0_parent"], internal=True)
    assert aborted == ["0_parent"]
    assert "parent" in processor.parent_requests
    assert parent.child_requests == {"1_parent"}

    aborted, _outputs = processor.abort_requests_collecting_outputs(["1_parent"], internal=True)
    assert aborted == ["1_parent"]
    assert "parent" not in processor.parent_requests
    assert not parent.child_requests


def test_abort_snapshot_leaves_state_until_commit():
    processor, parent = _abort_processor_with_parent(["0_parent"])
    processor.external_req_ids["parent"] = ["0_parent"]

    aborted, outputs = processor.abort_requests_collecting_outputs(
        ["parent"],
        internal=False,
        commit_state=False,
    )
    assert aborted == ["0_parent"]
    assert outputs
    assert "0_parent" in processor.request_states
    assert processor.external_req_ids["parent"] == ["0_parent"]
    assert "parent" in processor.parent_requests
    assert parent.child_requests == {"0_parent"}

    processor.commit_aborted_request_state(["parent"], internal=False)
    assert "0_parent" not in processor.request_states
    assert "parent" not in processor.parent_requests
    assert "parent" not in processor.external_req_ids


def test_cumulative_audio_terminal_output_supplies_full_aligner_waveform():
    from vllm_omni.model_executor.stage_input_processors.forced_aligner import code2wav2aligner

    state = _make_state(RequestOutputKind.CUMULATIVE)
    for index, count in enumerate((800, 1200, 400)):
        state.add_multimodal_tensor(torch.full((1, count), float(index)), mm_type=AUDIO)
        output = state.make_request_output([index], None, FinishReason.STOP if index == 2 else None, None)
        assert output is not None
        if index < 2:
            assert code2wav2aligner([output], {}) == []
    prompt = {"additional_information": {"text": ["Hello world"], "language": ["English"]}}
    aligned = code2wav2aligner([output], prompt)[0]
    waveform, sr = aligned["multi_modal_data"]["audio"]
    assert sr == 24000
    assert waveform.shape == (2400,)
    assert (waveform[:800] == 0).all()
    assert (waveform[800:2000] == 1).all()
    assert (waveform[2000:] == 2).all()
    assert aligned["additional_information"]["aligner_audio_duration_ms"] == [100.0]


@pytest.mark.parametrize("streaming_update", [False, True])
@pytest.mark.parametrize("watermarked,skipped", [(True, False), (False, True), (False, False)])
def test_native_finished_stats_preserve_watermark_status(watermarked, skipped, streaming_update):
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=True, engine_core_output_type=AUDIO)
    kwargs = {**_NO_DETOK_STATE_KWARGS, "collect_stats": True}
    state = OmniRequestState(**kwargs, output_kind=RequestOutputKind.CUMULATIVE)
    assert state.stats is not None
    state.stats.is_watermarked = watermarked
    state.stats.is_watermark_skipped = skipped
    if streaming_update:
        state.apply_streaming_update(SimpleNamespace(final=True, prompt=None, prompt_token_ids=[], arrival_time=1.0))
    stats = IterationStats()

    processor._update_stats_from_finished(state, FinishReason.STOP, stats)

    assert stats.num_watermarked_reqs == int(watermarked)
    assert stats.num_watermark_skipped_reqs == int(skipped)
    assert stats.num_not_watermarked_reqs == int(not watermarked and not skipped)


def test_streaming_update_drains_segment_latent_ledger_per_unit():
    state = OmniRequestState(**_DEFAULT_STATE_KWARGS, output_kind=RequestOutputKind.DELTA, stream_input=True)
    state.add_multimodal_tensor(
        {
            "latent": torch.full((2, 4), 1.0),
            "latent_input_ids": torch.tensor([[10], [11]]),
            "latent_positions": torch.tensor([[0], [1]]),
            "duplex_prompt_token_ids": [10, 11],
            "meta.listen_token_id": torch.tensor([151705]),
        },
        mm_type=LATENT,
    )
    step1 = state.make_request_output([12], None, None, None)
    assert step1 is not None
    state.add_multimodal_tensor(
        {
            "latent": torch.full((1, 4), 2.0),
            "latent_input_ids": torch.tensor([[12]]),
            "latent_positions": torch.tensor([[2]]),
        },
        mm_type=LATENT,
    )
    assert isinstance(state.mm_accumulated.tensors["latent"], list)
    seg1 = state.make_request_output([13], None, FinishReason.STOP, None)
    assert seg1 is not None
    assert seg1.outputs[0].multimodal_output["latent"].shape == (3, 4)

    state.apply_streaming_update(_StreamingUpdate(final=False, prompt=None, prompt_token_ids=[20], arrival_time=1.0))
    assert "latent" not in state.mm_accumulated
    assert "latent_input_ids" not in state.mm_accumulated
    assert "latent_positions" not in state.mm_accumulated
    assert state.mm_accumulated["duplex_prompt_token_ids"] == [10, 11]
    assert state.mm_accumulated["meta.listen_token_id"].tolist() == [151705]

    state.add_multimodal_tensor(
        {
            "latent": torch.full((2, 4), 3.0),
            "latent_input_ids": torch.tensor([[20], [21]]),
            "latent_positions": torch.tensor([[3], [4]]),
        },
        mm_type=LATENT,
    )
    seg2 = state.make_request_output([22], None, FinishReason.STOP, None)
    assert seg2 is not None
    assert seg2.outputs[0].multimodal_output["latent"].shape == (2, 4)
    assert torch.equal(seg2.outputs[0].multimodal_output["latent_input_ids"], torch.tensor([[20], [21]]))


def test_process_outputs_flushes_same_request_before_next_segment_tensors():
    state = _make_text_stage_state(stream_input=True)
    state.output_kind = RequestOutputKind.DELTA
    processor = _stats_processor(state)
    processor.output_modality = OutputModality.LATENT
    processor.add_request(_streaming_input(1.0), prompt=None)
    processor.add_request(_streaming_input(2.0, resumable=False), prompt=None)

    seg1_end = OmniEngineCoreOutput(
        request_id=state.request_id,
        multimodal_output={
            "latent": torch.full((2, 4), 1.0),
            "latent_input_ids": torch.tensor([[10], [11]]),
            "latent_positions": torch.tensor([[0], [1]]),
        },
        new_token_ids=[12],
        finish_reason=FinishReason.STOP,
        is_segment_finished=True,
    )
    seg2_end = OmniEngineCoreOutput(
        request_id=state.request_id,
        multimodal_output={
            "latent": torch.full((3, 4), 5.0),
            "latent_input_ids": torch.tensor([[20], [21], [22]]),
            "latent_positions": torch.tensor([[2], [3], [4]]),
        },
        new_token_ids=[23],
        finish_reason=FinishReason.STOP,
    )

    processed = processor.process_outputs([seg1_end, seg2_end])

    assert [out.finished for out in processed.request_outputs] == [False, True]
    for out, segment in zip(processed.request_outputs, [seg1_end, seg2_end], strict=True):
        for key, expected in segment.multimodal_output.items():
            torch.testing.assert_close(out.outputs[0].multimodal_output[key], expected)
    assert state.request_id not in processor.request_states


def test_delta_keeps_repeated_meta_token_ids_scalar_for_special_token_lookup():
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.data_plane import _special_token_ids

    state = OmniRequestState(**_DEFAULT_STATE_KWARGS, output_kind=RequestOutputKind.DELTA, stream_input=True)
    special = {
        "meta.listen_token_id": torch.tensor([151705]),
        "meta.chunk_eos_token_id": torch.tensor([151718]),
        "meta.turn_eos_token_id": torch.tensor([151719]),
    }
    state.add_multimodal_tensor(
        {
            **special,
            "latent": torch.ones(2, 4),
            "latent_input_ids": torch.tensor([[1], [2]]),
            "latent_positions": torch.tensor([[0], [1]]),
        },
        mm_type=LATENT,
    )
    assert state.make_request_output([3], None, FinishReason.STOP, None) is not None
    state.apply_streaming_update(_StreamingUpdate(final=False, prompt=None, prompt_token_ids=[4], arrival_time=1.0))

    state.add_multimodal_tensor(
        {
            **special,
            "latent": torch.ones(1, 4),
            "latent_input_ids": torch.tensor([[4]]),
            "latent_positions": torch.tensor([[2]]),
        },
        mm_type=LATENT,
    )
    non_final_prefill = state.make_request_output([5], None, None, None)
    assert non_final_prefill is not None
    mm_prefill = non_final_prefill.outputs[0].multimodal_output
    assert isinstance(mm_prefill["meta"]["listen_token_id"], torch.Tensor)
    assert mm_prefill["meta"]["listen_token_id"].tolist() == [151705]
    assert _special_token_ids(dict(mm_prefill)) == {
        "listen_token_id": 151705,
        "chunk_eos_token_id": 151718,
        "turn_eos_token_id": 151719,
    }

    state.add_multimodal_tensor(
        {
            "latent": torch.ones(1, 4),
            "latent_input_ids": torch.tensor([[5]]),
            "latent_positions": torch.tensor([[3]]),
        },
        mm_type=LATENT,
    )
    non_final_decode = state.make_request_output([6], None, None, None)
    assert non_final_decode is not None
    mm_decode = non_final_decode.outputs[0].multimodal_output
    assert _special_token_ids(dict(mm_decode)) == {
        "listen_token_id": 151705,
        "chunk_eos_token_id": 151718,
        "turn_eos_token_id": 151719,
    }


@pytest.mark.parametrize("key", ["duplex_text_input", "duplex_explicit_reply", "duplex_interruption"])
def test_delta_persists_top_level_duplex_markers_until_next_append(key):
    state = OmniRequestState(**_DEFAULT_STATE_KWARGS, output_kind=RequestOutputKind.DELTA, stream_input=True)
    state.add_multimodal_tensor({key: True, "latent": torch.ones(1, 4)}, mm_type=LATENT)
    first = state.make_request_output([1], None, None, None)
    assert first is not None
    assert first.outputs[0].multimodal_output[key] is True

    state.add_multimodal_tensor({"latent": torch.ones(1, 4)}, mm_type=LATENT)
    second = state.make_request_output([2], None, FinishReason.STOP, None)
    assert second is not None
    assert second.outputs[0].multimodal_output[key] is True

    state.apply_streaming_update(_StreamingUpdate(final=False, prompt=None, prompt_token_ids=[3], arrival_time=1.0))
    state.add_multimodal_tensor({key: False, "latent": torch.ones(1, 4)}, mm_type=LATENT)
    third = state.make_request_output([4], None, FinishReason.STOP, None)
    assert third is not None
    assert third.outputs[0].multimodal_output[key] is False
