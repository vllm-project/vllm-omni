# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_omni.data_entry_keys import serialize_payload
from vllm_omni.model_executor.stage_input_processors.cosyvoice3 import (
    talker2code2wav_async_chunk,
    text2flow_full_payload,
    text2flow_token_only,
)
from vllm_omni.outputs.mm_outputs import MultimodalPayload
from vllm_omni.request import OmniRequest
from vllm_omni.worker_v2.omni_data_plane import _NativeRequestState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _source_output(request_id: str, prompt_ids: list[int], out_ids: list[int], mm: dict, finished: bool = True):
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=prompt_ids,
        finished=finished,
        outputs=[SimpleNamespace(token_ids=out_ids, cumulative_token_ids=out_ids, multimodal_output=mm)],
    )


def _transfer_manager(
    *,
    chunk_frames: int = 2,
    pre_lookahead_frames: int = 0,
    stream_scale_factor: int = 1,
    max_chunk_frames: int | None = None,
):
    if max_chunk_frames is None:
        max_chunk_frames = chunk_frames
    return SimpleNamespace(
        code_prompt_token_ids=defaultdict(list),
        request_payload={},
        connector=SimpleNamespace(
            config={
                "extra": {
                    "codec_chunk_frames": chunk_frames,
                    "codec_pre_lookahead_frames": pre_lookahead_frames,
                    "codec_max_chunk_frames": max_chunk_frames,
                    "codec_stream_scale_factor": stream_scale_factor,
                    "codec_vocab_size": 6561,
                }
            }
        ),
    )


def test_text2flow_token_only_supports_batched_source_outputs():
    source_outputs = [
        _source_output("req-0", [10, 11], [1, 2, 3], {"speech_token": torch.tensor([[8, 9]])}),
        _source_output("req-1", [20, 21], [4, 5], {"speech_token": torch.tensor([[6, 7]])}),
    ]

    outputs = text2flow_token_only(source_outputs=source_outputs, prompt=None)

    assert len(outputs) == 2
    assert outputs[0]["prompt_token_ids"] == [1, 2, 3]
    assert outputs[1]["prompt_token_ids"] == [4, 5]
    assert outputs[0]["additional_information"]["ids"]["prompt"] == [10, 11]
    assert outputs[1]["additional_information"]["ids"]["prompt"] == [20, 21]


def test_text2flow_token_only_strips_reference_speech_prefix_from_cumulative_ids():
    source_outputs = [
        _source_output(
            "req-strip",
            [10, 11],
            [4, 5, 1, 2, 3],
            {"embed": {"speech_token": torch.tensor([[4, 5]])}},
        )
    ]

    outputs = text2flow_token_only(source_outputs=source_outputs, prompt=None)

    assert len(outputs) == 1
    assert outputs[0]["prompt_token_ids"] == [1, 2, 3]
    assert outputs[0]["additional_information"]["ids"]["prompt"] == [10, 11]


def test_text2flow_token_only_does_not_mark_prompt_trim():
    # The talker prompt is wrapped with the CosyVoice3 instruction template in
    # _build_cosyvoice3_prompt, so the talker emits target-only speech and no
    # prompt-trim offset is required; the flow stage trims prompt_feat itself
    # (issue #4644). Confirm no talker_prefill_offset is set.
    source_outputs = [
        _source_output(
            "req-stop",
            [10, 11],
            [4, 5, 1, 2, 6562],
            {"embed": {"speech_token": torch.tensor([[4, 5]])}},
        )
    ]

    outputs = text2flow_token_only(source_outputs=source_outputs, prompt=None)

    assert outputs[0]["prompt_token_ids"] == [1, 2, 6562]
    meta = outputs[0]["additional_information"].get("meta") or {}
    assert "talker_prefill_offset" not in meta


def test_text2flow_full_payload_does_not_send_codec_ids():
    payload = text2flow_full_payload(
        None,
        {
            "embed.speech_token": torch.tensor([[1, 2]], dtype=torch.long),
            "codes.audio": torch.tensor([7, 8, 9], dtype=torch.long),
        },
        SimpleNamespace(),
    )

    assert payload is not None
    assert "codes" not in payload
    assert "next_stage_prompt_len" not in payload["meta"]
    assert torch.equal(payload["embed"]["speech_token"], torch.tensor([[1, 2]], dtype=torch.long))


def test_text2flow_full_payload_accepts_structured_multimodal_payload():
    speech_token = torch.tensor([[1, 2]], dtype=torch.long)
    payload = text2flow_full_payload(
        None,
        MultimodalPayload(
            tensors={
                "embed.speech_token": speech_token,
                "codes.audio": torch.tensor([7, 8, 9], dtype=torch.long),
            }
        ),
        SimpleNamespace(external_req_id="req-structured"),
    )

    assert payload is not None
    assert "codes" not in payload
    assert torch.equal(payload["embed"]["speech_token"], speech_token)


def test_talker2code2wav_async_chunk_final_payload_uses_absolute_token_offset():
    transfer_manager = _transfer_manager()
    request = SimpleNamespace(
        external_req_id="rid-0",
        output_token_ids=[1, 2, 6562, 3],
        additional_information={
            "embed": {
                "speech_token": [torch.tensor([[11, 12, 13]])],
                "speech_feat": [torch.tensor([[[0.1, 0.2], [0.3, 0.4]]])],
                "embedding": [torch.tensor([[0.5, 0.6]])],
            },
        },
        is_finished=lambda: True,
    )

    payload = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=True,
    )

    assert payload is not None
    assert payload.meta.finished.item() is True
    assert payload.codes.audio.tolist() == [1, 2, 3]
    assert payload.meta.left_context_size == 0
    assert payload.meta.req_id == ["rid-0"]
    assert payload.meta.stream_finished.item() is True
    assert payload.embed.speech_token is not None
    assert payload.embed.speech_feat is not None
    assert payload.embed.embedding is not None


def test_talker2code2wav_async_chunk_decodes_bfloat16_conditioning():
    speech_feat = torch.tensor([[[0.1, 0.2], [0.3, 0.4]]], dtype=torch.bfloat16)
    additional_information = serialize_payload(
        {
            "embed": {
                "speech_token": torch.tensor([[11]], dtype=torch.long),
                "speech_feat": speech_feat,
                "embedding": torch.tensor([[0.5, 0.6]], dtype=torch.bfloat16),
            }
        }
    )
    request = SimpleNamespace(
        external_req_id="rid-bfloat16",
        output_token_ids=[1],
        additional_information=additional_information,
        is_finished=lambda: True,
    )

    payload = talker2code2wav_async_chunk(
        transfer_manager=_transfer_manager(),
        multimodal_output=None,
        request=request,
        is_finished=True,
    )

    assert payload is not None
    assert payload.embed.speech_feat.dtype == torch.bfloat16
    assert torch.equal(payload.embed.speech_feat, speech_feat)


def test_talker2code2wav_async_chunk_emits_eof_when_finished_without_valid_codes():
    transfer_manager = _transfer_manager(chunk_frames=25)
    request = SimpleNamespace(
        external_req_id="rid-eof",
        output_token_ids=[6561, 6562],  # all filtered out
        additional_information={},
        is_finished=lambda: True,
    )

    payload = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=True,
    )

    assert payload is not None
    assert payload.codes.audio.tolist() == []
    assert payload.meta.finished.item() is True


def test_talker2code2wav_async_chunk_does_not_reemit_without_new_tokens():
    transfer_manager = _transfer_manager()
    request = SimpleNamespace(
        external_req_id="rid-stable",
        output_token_ids=[1, 2],
        additional_information={},
        is_finished=lambda: False,
    )

    payload1 = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=False,
    )
    payload2 = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=False,
    )

    assert payload1 is not None
    assert payload1.codes.audio.tolist() == [1, 2]
    assert payload1.meta.left_context_size == 0
    assert payload2 is None


def test_talker2code2wav_async_chunk_waits_for_prelookahead_and_emits_cumulative_prefix():
    transfer_manager = _transfer_manager(pre_lookahead_frames=1)
    request = SimpleNamespace(
        external_req_id="rid-pre",
        output_token_ids=[1, 2],
        additional_information={},
        is_finished=lambda: False,
    )

    payload_pending = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=False,
    )
    request.output_token_ids = [1, 2, 3]
    payload_ready = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=False,
    )

    assert payload_pending is None
    assert payload_ready is not None
    assert payload_ready.codes.audio.tolist() == [1, 2, 3]
    assert payload_ready.meta.left_context_size == 0
    assert payload_ready.meta.finished.item() is False


def test_talker2code2wav_async_chunk_final_flush_uses_previous_token_offset():
    transfer_manager = _transfer_manager(pre_lookahead_frames=1)
    request = SimpleNamespace(
        external_req_id="rid-tail",
        output_token_ids=[3, 4, 5],
        additional_information={},
        is_finished=lambda: False,
    )

    payload_stream = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=False,
    )
    request.output_token_ids = [3, 4, 5, 6]
    payload_final = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=True,
    )

    assert payload_stream is not None
    assert payload_stream.meta.finished.item() is False
    assert payload_stream.codes.audio.tolist() == [3, 4, 5]
    assert payload_stream.meta.left_context_size == 0
    assert payload_final is not None
    assert payload_final.meta.finished.item() is True
    assert payload_final.codes.audio.tolist() == [3, 4, 5, 6]
    assert payload_final.meta.left_context_size == 2


def test_talker2code2wav_async_chunk_respects_prompt_token_pad_on_first_chunk():
    transfer_manager = _transfer_manager(pre_lookahead_frames=1)
    request = SimpleNamespace(
        external_req_id="rid-pad",
        output_token_ids=[8, 9, 10],
        additional_information={
            "embed": {"speech_token": [torch.tensor([[1, 2, 3]])]},
        },
        is_finished=lambda: False,
    )

    payload_pending = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=False,
    )
    request.output_token_ids = [8, 9, 10, 11]
    payload_ready = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=False,
    )

    assert payload_pending is None
    assert payload_ready is not None
    assert payload_ready.codes.audio.tolist() == [8, 9, 10, 11]
    assert payload_ready.meta.left_context_size == 0


def test_talker2code2wav_async_chunk_emits_terminal_eof_without_duplicate_audio():
    transfer_manager = _transfer_manager()
    request = SimpleNamespace(
        external_req_id="rid-eof-tail",
        output_token_ids=[3, 4],
        additional_information={},
        is_finished=lambda: False,
    )

    payload_stream = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=False,
    )
    payload_final = talker2code2wav_async_chunk(
        transfer_manager=transfer_manager,
        multimodal_output=None,
        request=request,
        is_finished=True,
    )

    assert payload_stream is not None
    assert payload_stream.meta.finished.item() is False
    assert payload_stream.codes.audio.tolist() == [3, 4]
    assert payload_final is not None
    assert payload_final.meta.finished.item() is True
    # Re-submit the prefix with every mel frame trimmed. HiFT must still run
    # finalize to release its withheld samples at an exact chunk boundary.
    assert payload_final.codes.audio.tolist() == [3, 4]
    assert payload_final.meta.left_context_size == 2
    assert payload_final.meta.stream_finished.item() is True


def test_native_deltas_keep_codes_after_first_chunk_and_flush_once():
    manager = _transfer_manager(pre_lookahead_frames=1)
    state = _NativeRequestState("internal", "external", [100])
    state.accept_tokens([1, 2, 3])
    first = talker2code2wav_async_chunk(manager, None, state.snapshot(include_token_history=True))
    assert first.codes.audio.tolist() == [1, 2, 3]
    state.accept_tokens([4, 5])
    delta = state.snapshot(include_token_history=False, sampled_token_ids=[4, 5])
    middle = talker2code2wav_async_chunk(manager, None, delta)
    assert middle.codes.audio.tolist() == [1, 2, 3, 4, 5]
    assert middle.meta.left_context_size == 2
    assert talker2code2wav_async_chunk(manager, None, delta) is None
    state.accept_tokens([6562])
    assert (
        talker2code2wav_async_chunk(
            manager, None, state.snapshot(include_token_history=False, sampled_token_ids=[6562])
        )
        is None
    )
    state.finished = True
    final = talker2code2wav_async_chunk(manager, None, state.snapshot(include_token_history=False))
    assert final.codes.audio.tolist() == [1, 2, 3, 4, 5]
    assert final.meta.left_context_size == 4
    assert final.meta.stream_finished.item() is True
    assert talker2code2wav_async_chunk(manager, None, state.snapshot(include_token_history=False)) is None


def test_native_first_delta_without_tensor_payload_seeds_conditioning():
    manager = _transfer_manager()
    conditioning = {
        "embed": {
            "speech_token": torch.tensor([[10, 11]]),
            "speech_feat": torch.ones(1, 4, 2),
            "embedding": torch.ones(1, 2),
        }
    }
    state = _NativeRequestState("internal", "external", [100], model_intermediate_buffer=conditioning)
    state.accept_tokens([1, 2])
    payload = talker2code2wav_async_chunk(
        manager, None, state.snapshot(include_token_history=False, sampled_token_ids=[1, 2])
    )
    assert payload.codes.audio.tolist() == [1, 2]
    torch.testing.assert_close(payload.embed.embedding, conditioning["embed"]["embedding"])


def test_native_cancel_does_not_flush_buffered_speech():
    manager = _transfer_manager(chunk_frames=25)
    state = _NativeRequestState("internal", "external", [100])
    state.accept_tokens([1, 2])
    assert talker2code2wav_async_chunk(manager, None, state.snapshot(include_token_history=True)) is None
    state.finished = state.aborted = True
    payload = talker2code2wav_async_chunk(manager, None, state.snapshot(include_token_history=False))
    assert payload.meta.finished.item() is True
    assert payload.codes is None


def test_native_missing_delta_fails_instead_of_truncating_audio():
    state = _NativeRequestState("internal", "external", [100])
    state.accept_tokens([1, 2, 3])
    with pytest.raises(ValueError, match="missing codec token delta"):
        talker2code2wav_async_chunk(
            _transfer_manager(), None, state.snapshot(include_token_history=False, sampled_token_ids=[3])
        )


def test_interleaved_token_only_requests_keep_conditioning_and_eof_separate():
    transfer_manager = _transfer_manager()
    requests = [
        OmniRequest(
            request_id=f"token-only-{index}",
            external_req_id=f"token-only-{index}",
            prompt_token_ids=[1],
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
            arrival_time=0.0,
            block_hasher=None,
        )
        for index in range(2)
    ]
    conditioning = [
        {
            "embed": {
                "speech_token": torch.tensor([[101 + index, 201 + index]]),
                "speech_feat": torch.arange(8, dtype=torch.float32).reshape(1, 4, 2) + index,
                "embedding": torch.tensor([[0.1 + index, 0.2 + index]]),
            }
        }
        for index in range(2)
    ]

    requests[0].append_output_token_ids([8, 9])
    requests[1].append_output_token_ids([18, 19])
    first_chunks = [
        talker2code2wav_async_chunk(transfer_manager, payload, request)
        for request, payload in zip(requests, conditioning)
    ]
    for index, chunk in enumerate(first_chunks):
        assert chunk is not None
        assert chunk.codes.audio.tolist() == ([8, 9] if index == 0 else [18, 19])
        torch.testing.assert_close(chunk.embed.embedding, conditioning[index]["embed"]["embedding"])

    requests[0].append_output_token_ids([10, 11])
    final_a = talker2code2wav_async_chunk(transfer_manager, None, requests[0], is_finished=True)
    requests[1].append_output_token_ids([20])
    pending_b = talker2code2wav_async_chunk(transfer_manager, None, requests[1])
    final_b = talker2code2wav_async_chunk(transfer_manager, None, requests[1], is_finished=True)

    assert final_a.codes.audio.tolist() == [8, 9, 10, 11]
    assert final_a.meta.left_context_size == 2
    assert final_a.meta.finished.item() is True
    assert pending_b is None
    assert final_b.codes.audio.tolist() == [18, 19, 20]
    assert final_b.meta.left_context_size == 2
    assert final_b.meta.finished.item() is True
    # MRv2 recycles Code2Wav's slot between chunks, so each chunk must carry
    # its own conditioning. Reuse the cached tensors without copying them.
    for first, final in zip(first_chunks, (final_a, final_b)):
        assert final.embed is not None
        assert final.embed.embedding is first.embed.embedding
        assert final.embed.speech_token is first.embed.speech_token
        assert final.embed.speech_feat is first.embed.speech_feat
    for request in requests:
        assert talker2code2wav_async_chunk(transfer_manager, None, request, is_finished=True) is None


def test_full_payload_retains_true_length_for_padded_conditioning():
    from vllm_omni.data_entry_keys import to_struct

    token = torch.tensor([[7, 8, 0, 0]], dtype=torch.int32)
    feat = torch.randn(1, 8, 80)
    speaker = torch.randn(1, 192)
    length = torch.tensor([[2]], dtype=torch.int32)
    result = text2flow_full_payload(
        None,
        {
            "embed.speech_token": token,
            "embed.speech_feat": feat,
            "embed.embedding": speaker,
            "embed.speech_token_len": length,
        },
        SimpleNamespace(request_id="padded"),
    )
    payload = to_struct(result)
    assert payload.embed.speech_token_len is length


def test_reference_features_are_snapshots_under_output_accumulation():
    from vllm_omni.outputs.mm_outputs import MultimodalPayload
    from vllm_omni.outputs.output_modality import OutputModality

    first = torch.ones(1, 174, 80)
    latest = torch.zeros(1, 1500, 80)
    payload = MultimodalPayload.from_dict({"embed.speech_feat": first})
    payload = payload.merged_with(MultimodalPayload.from_dict({"embed.speech_feat": latest}))
    payload.consolidate_tensors(OutputModality.LATENT)
    assert payload["embed.speech_feat"] is latest
