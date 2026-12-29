# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for Breeze's decode-only embedding preprocessing."""

from dataclasses import dataclass

import pytest
import torch

from tests.model_executor.models.breeze_tts_2_helpers import _decode_info, _embedding_talker
from vllm_omni.model_executor.models.breeze_tts_2 import modeling_breeze
from vllm_omni.model_executor.models.breeze_tts_2.reference_encoder import BreezeReferenceEncoder
from vllm_omni.model_executor.models.breeze_tts_2.text_encoder_graph import BreezeTextEncoderGraph
from vllm_omni.utils.speaker_cache import SpeakerEmbeddingCache

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_decode_batch_matches_scalar_after_reordering_shrinking_and_cfg(dtype):
    model = _embedding_talker(dtype)
    shared_frame = torch.arange(16, dtype=torch.long).reshape(1, 16) % 7
    infos = [
        _decode_info("unconditional", shared_frame, 1),
        _decode_info("other", (shared_frame + 1) % 7, 2),
        _decode_info("conditioned", shared_frame, 3),
        _decode_info("last", (shared_frame + 3) % 7, 4),
    ]
    infos[0]["breeze_prompt"] = {"role": "uncond", "guidance_scale": 4.0}
    infos[2]["breeze_prompt"]["guidance_scale"] = 4.0
    saved = []
    for indices in ([0, 1, 2, 3], [2, 0, 1], [1]):
        selected = [infos[index] for index in indices]
        # Placeholder IDs deliberately differ from the RVQ frame IDs.
        input_ids = torch.arange(len(selected), dtype=torch.long) + 100
        expected = torch.cat(
            [
                model.preprocess(input_ids=input_ids[row : row + 1], input_embeds=None, **info)[1]
                for row, info in enumerate(selected)
            ]
        )
        state_before = [
            (
                info["breeze_state"]["current"].clone(),
                info["breeze_state"]["history"].clone(),
                info["breeze_state"]["generator"].get_state(),
            )
            for info in infos
        ]
        output_ids, embeds, updates = model.preprocess_decode_batch(input_ids=input_ids, req_infos=selected)
        assert output_ids is input_ids
        torch.testing.assert_close(embeds, expected, rtol=0, atol=0)
        assert updates == [{} for _ in selected]
        for info, (current, history, rng) in zip(infos, state_before, strict=True):
            state = info["breeze_state"]
            assert torch.equal(state["current"], current)
            assert torch.equal(state["history"], history)
            assert torch.equal(state["generator"].get_state(), rng)
        saved.append((embeds, embeds.clone()))
        # Simulate the next generated frame. CFG branches share the new frame.
        next_frame = (infos[2]["breeze_state"]["current"] + 2) % 7
        infos[0]["breeze_state"]["current"] = next_frame
        infos[2]["breeze_state"]["current"] = next_frame
        infos[1]["breeze_state"]["current"] = (infos[1]["breeze_state"]["current"] + 1) % 7
    assert infos[0]["breeze_state"]["current"] is infos[2]["breeze_state"]["current"]
    for output, snapshot in saved:
        assert torch.equal(output, snapshot)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_batch_empty_preserves_embedding_shape_and_dtype(dtype):
    model = _embedding_talker(dtype)
    ids = torch.empty(0, dtype=torch.long)
    output_ids, embeds, updates = model.preprocess_decode_batch(input_ids=ids, req_infos=[])
    assert output_ids is ids
    assert embeds.shape == (0, 8)
    assert embeds.dtype == dtype
    assert embeds.device == model.depth_decoder.embed_tokens.weight.device
    assert updates == []


@pytest.mark.parametrize("invalid", ["count", "state", "frame_shape", "prefill"])
def test_decode_batch_rejects_invalid_request_state(invalid):
    model = _embedding_talker(torch.float32)
    info = _decode_info("request", torch.zeros(1, 16, dtype=torch.long), 42)
    ids = torch.tensor([0])
    if invalid == "count":
        ids = torch.tensor([0, 1])
    elif invalid == "state":
        del info["breeze_state"]
    elif invalid == "frame_shape":
        info["breeze_state"]["current"] = torch.zeros(2, 16, dtype=torch.long)
    else:
        info["_omni_is_prefill"] = True
    with pytest.raises(ValueError, match="Breeze decode"):
        model.preprocess_decode_batch(input_ids=ids, req_infos=[info])


@dataclass
class _CodecConfig:
    codebook_eos_token_id: int


def _clone_info(request_id, *, voice=None, created_at=1, reference_ids=(1, 2), target_ids=(3,)):
    conditioning = {
        "role": "cond",
        "guidance_scale": 1.0,
        "target_ids": list(target_ids),
        "reference_ids": list(reference_ids),
        "reference_frames": 2,
    }
    if voice is not None:
        conditioning.update(voice_name=voice, voice_created_at=created_at)
    return {
        "global_request_id": [request_id],
        "breeze_prompt": conditioning,
        "reference_waveform": torch.ones(3840),
    }


@pytest.fixture
def cloning_talker(mocker):
    model = _embedding_talker(torch.float32)
    model.config = _CodecConfig(codebook_eos_token_id=0)
    graph = mocker.Mock(spec=BreezeTextEncoderGraph)
    graph.run_batch.side_effect = lambda prompts: [ids.float()[:, None].expand(-1, 8) for ids in prompts]
    model._text_graphs = {(batch, 32): graph for batch in range(1, 9)}
    encoder = mocker.Mock(spec=BreezeReferenceEncoder)
    encoder.encode_batch.side_effect = lambda waves, frames: [
        torch.ones(count, 16, dtype=torch.long) for count in frames
    ]
    object.__setattr__(model, "reference_encoder", encoder)
    mocker.patch.object(modeling_breeze, "get_speaker_cache", return_value=SpeakerEmbeddingCache(max_bytes=1 << 20))
    return model, encoder.encode_batch


def _prefill(model, *infos):
    buffers = {info["global_request_id"][0]: info for info in infos}
    model.preprocess_batch(req_ids=list(buffers), model_intermediate_buffer=buffers, device=torch.device("cpu"))
    return [info["breeze_prepared"]["embeds"] for info in infos]


def test_uploaded_voice_is_encoded_once_and_matches_an_inline_reference(cloning_talker):
    model, encode = cloning_talker
    (inline,) = _prefill(model, _clone_info("inline"))
    first, second = _prefill(model, _clone_info("a", voice="clara"), _clone_info("b", voice="clara"))
    assert encode.call_count == 2 and len(encode.call_args.args[0]) == 1
    (later,) = _prefill(model, _clone_info("c", voice="clara"))
    assert encode.call_count == 2
    for embeds in (first, second, later):
        torch.testing.assert_close(embeds, inline, rtol=0, atol=0)


def test_replaced_upload_or_transcript_is_encoded_again(cloning_talker):
    model, encode = cloning_talker
    _prefill(model, _clone_info("a", voice="clara"))
    _prefill(model, _clone_info("b", voice="clara", created_at=2))
    _prefill(model, _clone_info("c", voice="clara", created_at=2, reference_ids=(4, 5, 6)))
    assert encode.call_count == 3


def test_one_batch_keeps_transcripts_of_the_same_voice_apart(cloning_talker):
    model, encode = cloning_talker
    transcripts = ((1, 2), (4, 5))
    expected = [_prefill(model, _clone_info("inline", reference_ids=ids))[0] for ids in transcripts]
    encode.reset_mock()
    results = _prefill(
        model, *(_clone_info(f"r{i}", voice="clara", reference_ids=ids) for i, ids in enumerate(transcripts))
    )
    assert encode.call_count == 1 and len(encode.call_args.args[0]) == 2
    for embeds, inline in zip(results, expected, strict=True):
        torch.testing.assert_close(embeds, inline, rtol=0, atol=0)


def test_inline_references_are_not_cached(cloning_talker):
    model, encode = cloning_talker
    _prefill(model, _clone_info("a"))
    _prefill(model, _clone_info("b"))
    assert encode.call_count == 2
