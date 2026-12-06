# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU admission contracts for Qwen3-TTS active token input."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.qwen3_tts.input_stream import (
    Qwen3TTSTextInput,
    TextEndGate,
    text_ready,
    text_row,
)
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration as Talker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def request_and_config():
    request = SimpleNamespace(
        request_id="request",
        additional_information={"input_stream": {"token_ids": [31, 32]}},
        model_intermediate_buffer=None,
        resumable=False,
        max_tokens=8,
        num_prompt_tokens=5,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            final_output=True,
            engine_output_type="audio",
            use_v2_model_runner=True,
            max_model_len=32,
            hf_config=SimpleNamespace(talker_config=SimpleNamespace(text_vocab_size=64)),
        ),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
        num_speculative_tokens=0,
    )
    return request, config


@pytest.mark.parametrize("channel", ["plain", "wire", "native"])
def test_initial_stream_survives_request_payload_transport(channel):
    request, config = request_and_config()
    if channel == "wire":
        request.additional_information = serialize_additional_information(request.additional_information)
    elif channel == "native":
        request.model_intermediate_buffer = request.additional_information
        request.additional_information = None
    stream = Talker.create_input_stream(request, config)
    assert stream.take_update(reset=True) == {"token_ids": [31, 32], "final": False}
    stream.append([33])
    assert stream.take_update(reset=False) == {"token_ids": [33], "final": False}


@pytest.mark.parametrize(
    "unsupported",
    ["v1", "prefix", "speculation", "tp", "pp", "dp", "resumable", "base", "layout"],
)
def test_unsupported_streams_are_rejected_during_admission(unsupported):
    request, config = request_and_config()
    if unsupported == "v1":
        config.model_config.use_v2_model_runner = False
    elif unsupported == "prefix":
        config.cache_config.enable_prefix_caching = True
    elif unsupported == "speculation":
        config.num_speculative_tokens = 1
    elif unsupported == "tp":
        config.parallel_config.tensor_parallel_size = 2
    elif unsupported == "pp":
        config.parallel_config.pipeline_parallel_size = 2
    elif unsupported == "dp":
        config.parallel_config.data_parallel_size = 2
    elif unsupported == "resumable":
        request.resumable = True
    elif unsupported == "base":
        request.additional_information["task_type"] = ["Base"]
    else:
        request.additional_information["non_streaming_mode"] = [True]
    with pytest.raises(ValueError):
        Talker.create_input_stream(request, config)


def test_nonfinal_latent_talker_accepts_the_same_text_stream():
    request, config = request_and_config()
    config.model_config.final_output = False
    config.model_config.engine_output_type = "latent"
    stream = Talker.create_input_stream(request, config)
    assert stream.take_update(reset=True) == {"token_ids": [31, 32], "final": False}
    stream.append([33], final=True)
    assert stream.take_update(reset=False) == {"token_ids": [33], "final": True}


@pytest.mark.parametrize("max_tokens,max_model_len,capacity", [(8, 32, 7), (16, 10, 4)])
def test_append_preserves_text_eos_capacity_within_generation_and_context_limits(max_tokens, max_model_len, capacity):
    request, config = request_and_config()
    request.max_tokens = max_tokens
    config.model_config.max_model_len = max_model_len
    stream = Talker.create_input_stream(request, config)
    stream.append([33] * (capacity - 2))
    accepted = list(stream.token_ids)
    with pytest.raises(ValueError, match="capacity"):
        stream.append([34])
    assert len(stream.token_ids) == capacity
    assert stream.token_ids == accepted
    stream.append([], final=True)
    assert stream.take_update(reset=False) == {"token_ids": accepted, "final": True}


def test_input_owns_tokens_and_delivers_only_new_tokens_until_readmission():
    initial = [31]
    stream = Qwen3TTSTextInput(initial, 8, 64)
    initial.append(32)
    assert stream.take_update(reset=True)["token_ids"] == [31]
    tokens = [32, 32]
    stream.append(tokens)
    tokens.clear()
    delta = stream.take_update(reset=False)
    assert delta == {"token_ids": [32, 32], "final": False}
    delta["token_ids"].clear()
    assert stream.take_update(reset=False) is None
    assert stream.take_update(reset=True)["token_ids"] == [31, 32, 32]
    stream.append([], final=True)
    assert stream.take_update(reset=False) == {"token_ids": [], "final": True}
    assert stream.take_update(reset=False) is None
    with pytest.raises(ValueError, match="EOF"):
        stream.append([34])


# -------------------- the text lead --------------------


def progress(*, computed, prompt=5, output=0, preemptions=0):
    return SimpleNamespace(
        num_computed_tokens=computed, num_prompt_tokens=prompt, num_output_tokens=output, num_preemptions=preemptions
    )


def test_admission_reads_the_text_lead_and_widens_the_capacity_by_its_rows():
    request, config = request_and_config()
    request.additional_information["text_lead"] = [3]
    stream = Talker.create_input_stream(request, config)
    # The prompt reads 3 more ids than the stock layout, so the END is read 3 frames sooner.
    assert stream.lead == 3 and stream.capacity == min(8 - 1, 32 - 5 - 1) + 3


@pytest.mark.parametrize("lead", [-1, 1.5, True, "2"])
def test_admission_refuses_a_malformed_text_lead(lead):
    request, config = request_and_config()
    request.additional_information["text_lead"] = [lead]
    with pytest.raises(ValueError, match="text_lead"):
        Talker.create_input_stream(request, config)


def test_a_step_runs_once_every_text_row_it_reads_has_arrived():
    # The prompt reads ids 0..2 (a lead of 2); frame f reads id 2 + f.
    assert not text_ready(2, 0, 2, final=False)
    assert text_ready(2, 0, 3, final=False)
    assert not text_ready(2, 1, 3, final=False)
    assert text_ready(2, 1, 4, final=False)
    # After the END only END and PAD rows remain to read.
    assert text_ready(2, 7, 0, final=True)


def test_a_lead_holds_the_prefill_and_each_frame_for_the_text_row_it_reads():
    stream = Qwen3TTSTextInput([31], 16, 64, lead=2)
    before_prefill = progress(computed=0)
    assert not stream.is_ready(before_prefill)
    stream.append([32, 33])
    assert stream.is_ready(before_prefill)
    # The first decode samples frame 1, which reads id 3.
    first_decode = progress(computed=5)
    assert not stream.is_ready(first_decode)
    stream.append([34])
    assert stream.is_ready(first_decode)
    stream.append([], final=True)
    assert stream.is_ready(progress(computed=40))


@pytest.mark.parametrize("lead", [0, 2])
def test_a_replay_after_preemption_waits_for_the_row_of_its_next_frame(lead):
    stream = Qwen3TTSTextInput(list(range(6)), 16, 64, lead=lead)
    # Preempted after 4 frames, the replay samples frame 4, which reads id lead + 4.
    replay = progress(computed=0, output=4, preemptions=1)
    assert stream.is_ready(replay) == (lead + 4 < 6)
    stream.append([6, 7])
    assert stream.is_ready(replay)


def _readiness_without_a_lead(stream, request):
    """The readiness rule before text leads, kept here to pin the lead-0 behavior."""
    if stream.final:
        return True
    if request.num_computed_tokens < request.num_prompt_tokens:
        return not request.num_preemptions or request.num_output_tokens < len(stream.token_ids)
    return request.num_computed_tokens - request.num_prompt_tokens + 1 < len(stream.token_ids)


@pytest.mark.parametrize("final", [False, True])
def test_a_lead_of_zero_keeps_the_stock_readiness(final):
    for num_ids in range(1, 5):
        stream = Qwen3TTSTextInput(list(range(num_ids)), 16, 64, final=final)
        for computed in range(12):
            for output in range(7):
                for preemptions in (0, 1):
                    request = progress(computed=computed, output=output, preemptions=preemptions)
                    assert stream.is_ready(request) == _readiness_without_a_lead(stream, request)


def test_a_final_text_too_short_for_its_lead_is_refused():
    # Four lead rows hold at least 3 ids and the END.
    stream = Qwen3TTSTextInput([31], 16, 64, lead=4)
    with pytest.raises(ValueError, match="at least 3"):
        stream.append([32], final=True)
    assert stream.token_ids == [31] and not stream.final
    stream.append([32, 33], final=True)
    assert stream.final and stream.is_ready(progress(computed=0))
    with pytest.raises(ValueError, match="at least 3"):
        Qwen3TTSTextInput([31, 32], 16, 64, final=True, lead=4)


@pytest.mark.parametrize("lead", [0, 2])
@pytest.mark.parametrize("num_ids", [1, 4, 7])
@pytest.mark.parametrize("final", [False, True])
def test_the_hold_and_the_eos_check_read_one_row_index(lead, num_ids, final):
    """The scheduler's hold and the Talker's codec EOS check are one contract (one index, text_row)."""
    gate = TextEndGate()
    gate.record({"req_id": "r", "text_lead": [lead]}, {"token_ids": list(range(num_ids)), "final": final})
    frames = torch.arange(16)
    logits = gate.forbid_early_eos(torch.zeros(16, 8), ["r"] * 16, frames, eos_token_id=3)
    for frame in range(16):
        row = text_row(lead, frame)
        assert text_ready(lead, frame, num_ids, final) == (final or row < num_ids)
        end_read = not torch.isinf(logits[frame, 3])
        assert end_read == (final and row >= num_ids)
        # EOS is only sampled on a step the scheduler lets run, after the END row is read.
        assert not end_read or text_ready(lead, frame, num_ids, final)
    if final:
        assert int(torch.isinf(logits[:, 3]).sum()) == max(0, num_ids - lead)


def test_the_eos_check_touches_codec_eos_of_recorded_rows_only():
    gate = TextEndGate()
    gate.record({"req_id": "open"}, {"token_ids": [5, 6], "final": False})
    gate.record({"req_id": "ended", "text_lead": [1]}, {"token_ids": [5, 6], "final": True})
    logits = gate.forbid_early_eos(torch.zeros(3, 8), ["open", "plain", "ended"], torch.tensor([9, 9, 0]), 3)
    # "ended" samples frame 0 after reading row 1, which is not its END (row 2).
    assert torch.isinf(logits[0, 3]) and torch.isinf(logits[2, 3]) and int(torch.isinf(logits).sum()) == 2
    with pytest.raises(ValueError, match="batch"):
        gate.forbid_early_eos(torch.zeros(3, 8), ["open"], torch.tensor([0]), 3)
    gate.release(["open", "ended", "never-recorded"])
    assert not gate
