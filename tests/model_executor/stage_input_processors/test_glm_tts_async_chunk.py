# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.glm_tts.glm_tts_dit_wrapper import (
    split_request_ids,
    valid_speech_tokens,
)
from vllm_omni.model_executor.stage_input_processors.glm_tts import (
    ar_to_dit,
    ar_to_dit_async_chunk,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Request:
    external_req_id = "req-1"
    additional_information = None

    def is_finished(self) -> bool:
        return False


def _transfer_manager() -> SimpleNamespace:
    connector = SimpleNamespace(
        config={
            "extra": {
                "codec_chunk_frames": 25,
                "codec_left_context_frames": 25,
            }
        }
    )
    return SimpleNamespace(connector=connector)


def _progressive_transfer_manager() -> SimpleNamespace:
    connector = SimpleNamespace(
        config={
            "extra": {
                "codec_chunk_frames": [25, 50, 200],
                "codec_left_context_frames": 25,
            }
        }
    )
    return SimpleNamespace(connector=connector)


def _source_output(mm: dict, request_id: str = "req-0") -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        outputs=[
            SimpleNamespace(
                multimodal_output=mm,
            )
        ],
    )


def _audio_codes(payload) -> list[int]:
    assert payload.codes is not None
    assert payload.codes.audio is not None
    return payload.codes.audio.tolist()


@pytest.mark.parametrize("decode_index,batch_size", [(0, 2), (1, 2), (1, 3)])
@pytest.mark.parametrize("async_chunk", [False, True])
def test_glm_tts_mixed_prefill_decode_keeps_each_reference(decode_index, batch_size, async_chunk):
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )
    from vllm_omni.model_executor.models.glm_tts.glm_tts import GLMTTSForConditionalGeneration
    from vllm_omni.utils.mm_outputs import to_payload_element
    from vllm_omni.worker_v2.omni_ar_model_runner import OmniARModelRunner

    model = object.__new__(GLMTTSForConditionalGeneration)
    rows = [
        {
            "speech_tokens": torch.full((2, 1), -1),
            "prompt_speech_token": torch.tensor([i, i + 1]),
            "prompt_feat": torch.full((3, 4), float(i)),
            "embedding": torch.full((4,), float(i)),
        }
        for i in range(batch_size)
    ]
    decoding = rows[decode_index]
    first = model.make_omni_output(torch.zeros(2, 4), model_intermediate_buffer=[decoding])
    initial = {key: to_payload_element(value, 0, 0, 2) for key, value in first.multimodal_outputs.items()}

    decoding["speech_tokens"] = torch.tensor([[17]])
    lengths = np.array([len(row["speech_tokens"]) for row in rows])
    offsets = np.cumsum([0, *lengths])
    mixed = model.make_omni_output(torch.zeros(offsets[-1], 4), model_intermediate_buffer=rows)
    mm = mixed.multimodal_outputs
    if async_chunk:
        payloads, _ = OmniARModelRunner._build_async_chunk_outputs_from_mm(
            mm, offsets, lengths, batch_size, offsets[-1]
        )
    else:
        payloads = OmniARModelRunner._build_pooler_output_from_cpu(None, mm, offsets, lengths, batch_size)

    for i, row in enumerate(rows):
        for key in ("prompt_speech_token", "prompt_feat", "embedding"):
            assert len(mm[key]) == batch_size
            expected = None if i == decode_index else row[key]
            torch.testing.assert_close(to_payload_element(mm[key], i, offsets[i], offsets[i + 1]), expected)
            torch.testing.assert_close(payloads[i][key], expected)

    delta = payloads[decode_index]
    if async_chunk:
        transfer = _transfer_manager()
        request = _Request()
        assert ar_to_dit_async_chunk(transfer, initial, request) is None
        terminal = ar_to_dit_async_chunk(transfer, delta, request, is_finished=True)
        assert _audio_codes(terminal) == [17]
        embed = terminal.embed
        torch.testing.assert_close(embed.speech_token, decoding["prompt_speech_token"])
        torch.testing.assert_close(embed.speech_feat, decoding["prompt_feat"])
        torch.testing.assert_close(embed.embedding, decoding["embedding"])
    else:
        transport = _OmniConnectorPayloadTransportMixin()
        transport._pending_full_payload_send = {}
        transport.accumulate_full_payload_output("req", initial, None, token_range=(0, 2))
        transport.accumulate_full_payload_output("req", delta, None, token_range=(2, 3))
        merged, _ = transport._materialize_full_payload_entry(transport._pending_full_payload_send["req"])
        assert merged["speech_tokens"].flatten().tolist() == [-1, -1, 17]
        for key in ("prompt_speech_token", "prompt_feat", "embedding"):
            torch.testing.assert_close(merged[key], decoding[key])


def test_ar_to_dit_filters_invalid_tokens_and_preserves_conditioning() -> None:
    prompt_token = torch.tensor([[1, 2, 3]])
    prompt_feat = torch.randn(1, 4, 80)
    embedding = torch.randn(1, 192)
    source_outputs = [
        _source_output(
            {
                "speech_tokens": torch.tensor([[-1, 0, 7, -1, 32767]]),
                "prompt_token": prompt_token,
                "prompt_feat": prompt_feat,
                "embedding": embedding,
            }
        )
    ]

    outputs = ar_to_dit(source_outputs)

    assert len(outputs) == 1
    assert outputs[0]["prompt_token_ids"] == [0, 7, 32767]
    additional_info = outputs[0]["additional_information"]
    assert additional_info["speech_tokens"] == [0, 7, 32767]
    # Voice clone data stored in nested embed dict (matches async_chunk path)
    embed = additional_info["embed"]
    assert embed["speech_token"] is prompt_token
    assert embed["speech_feat"] is prompt_feat
    assert embed["embedding"] is embedding
    # Meta dict enables block-causal attention in DiT wrapper
    meta = additional_info["meta"]
    assert meta["req_id"] == ["req-0"]
    assert meta["left_context_size"] == 0
    assert meta["stream_finished"] is True
    private = additional_info["kv_metadata"]["glm_tts"]
    assert private["block_pattern"] == [3]  # len([0, 7, 32767])
    assert private["chunk_sizes_history"] == [3]


def test_dit_explicit_empty_speech_tokens_override_scheduler_placeholder() -> None:
    placeholder = torch.tensor([0], dtype=torch.long)

    token = valid_speech_tokens([], device=placeholder.device, fallback=placeholder)

    assert token.numel() == 0


def test_ar_to_dit_async_chunk_restores_serialized_conditioning_payload() -> None:
    transfer = _transfer_manager()
    request = _Request()
    prompt_token = torch.tensor([[1, 2, 3]])
    prompt_feat = torch.randn(1, 4, 80)
    embedding = torch.randn(1, 192)
    request.additional_information = serialize_additional_information(
        {
            "prompt_speech_token": prompt_token,
            "prompt_feat": prompt_feat,
            "embedding": embedding,
        }
    )

    payload = ar_to_dit_async_chunk(
        transfer,
        {"speech_tokens": torch.tensor([[0]])},
        request,
        is_finished=False,
    )

    assert payload is None
    state = transfer.request_payload["req-1"]["_glm_tts_async_state"]
    prompt_payload = state["prompt_payload"]
    assert torch.equal(prompt_payload["prompt_speech_token"], prompt_token)
    assert torch.equal(prompt_payload["prompt_feat"], prompt_feat)
    assert torch.equal(prompt_payload["embedding"], embedding)


def test_split_request_ids_uses_seq_token_counts() -> None:
    ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)

    split = split_request_ids(ids, seq_token_counts=[2, 3, 1])

    assert [part.tolist() for part in split] == [[1, 2], [3, 4, 5], [6]]


def test_ar_to_dit_async_chunk_emits_cumulative_prefixes() -> None:
    transfer = _transfer_manager()
    request = _Request()
    payloads = []

    for token in range(75):
        payload = ar_to_dit_async_chunk(
            transfer,
            {"speech_tokens": torch.tensor([[token]])},
            request,
            is_finished=False,
        )
        if payload is not None:
            payloads.append(payload)

    assert len(payloads) == 3
    assert _audio_codes(payloads[0]) == list(range(25))
    assert payloads[0].meta.left_context_size == 0
    assert payloads[0].kv_metadata["glm_tts"]["block_pattern"] == [25]
    assert _audio_codes(payloads[1]) == list(range(50))
    assert payloads[1].meta.left_context_size == 25
    assert payloads[1].kv_metadata["glm_tts"]["block_pattern"] == [25]
    assert _audio_codes(payloads[2]) == list(range(75))
    assert payloads[2].meta.left_context_size == 50
    assert payloads[2].kv_metadata["glm_tts"]["block_pattern"] == [25]


def test_ar_to_dit_async_chunk_keeps_progressive_block_pattern_fixed() -> None:
    transfer = _progressive_transfer_manager()
    request = _Request()
    payloads = []

    for token in range(30):
        payload = ar_to_dit_async_chunk(
            transfer,
            {"speech_tokens": torch.tensor([[token]])},
            request,
            is_finished=False,
        )
        if payload is not None:
            payloads.append(payload)

    final_payload = ar_to_dit_async_chunk(
        transfer,
        None,
        request,
        is_finished=True,
    )

    assert len(payloads) == 1
    assert payloads[0].kv_metadata["glm_tts"]["chunk_sizes_history"] == [25]
    assert payloads[0].kv_metadata["glm_tts"]["block_pattern"] == [25, 50, 200]
    assert final_payload is not None
    assert final_payload.kv_metadata["glm_tts"]["chunk_sizes_history"] == [25, 5]
    assert final_payload.kv_metadata["glm_tts"]["block_pattern"] == [25, 50, 200]


def test_ar_to_dit_async_chunk_terminal_boundary_is_metadata_only() -> None:
    transfer = _transfer_manager()
    request = _Request()
    payloads = []

    for token in range(50):
        payload = ar_to_dit_async_chunk(
            transfer,
            {"speech_tokens": torch.tensor([[token]])},
            request,
            is_finished=False,
        )
        if payload is not None:
            payloads.append(payload)

    final_payload = ar_to_dit_async_chunk(
        transfer,
        None,
        request,
        is_finished=True,
    )

    assert len(payloads) == 2
    assert final_payload is not None
    assert _audio_codes(final_payload) == []
    assert final_payload.meta.left_context_size == 50
    assert final_payload.meta.req_id == ["req-1"]
    assert bool(final_payload.meta.stream_finished.item())


def test_ar_to_dit_async_chunk_finished_flushes_partial_unsent_tail() -> None:
    transfer = _transfer_manager()
    request = _Request()
    payloads = []

    for token in range(30):
        payload = ar_to_dit_async_chunk(
            transfer,
            {"speech_tokens": torch.tensor([[token]])},
            request,
            is_finished=False,
        )
        if payload is not None:
            payloads.append(payload)

    final_payload = ar_to_dit_async_chunk(
        transfer,
        None,
        request,
        is_finished=True,
    )

    assert len(payloads) == 1
    assert _audio_codes(payloads[0]) == list(range(25))
    assert payloads[0].meta.left_context_size == 0
    assert final_payload is not None
    assert _audio_codes(final_payload) == list(range(30))
    assert final_payload.meta.left_context_size == 25
    assert final_payload.meta.req_id == ["req-1"]
    assert bool(final_payload.meta.finished.item())
    assert bool(final_payload.meta.stream_finished.item())
    assert (
        ar_to_dit_async_chunk(
            transfer,
            None,
            request,
            is_finished=True,
        )
        is None
    )
