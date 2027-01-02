# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for IndexTTS 2 Stage 0 speculative decoding support on MRv2."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn

from vllm_omni.config.stage_config import load_deploy_config, resolve_deploy_yaml
from vllm_omni.model_executor.models.indextts2.gpt.embeddings import LearnedPositionEmbeddings
from vllm_omni.model_executor.models.indextts2.indextts2_talker import (
    IndexTTS2TalkerForConditionalGeneration,
)
from vllm_omni.model_executor.models.output_templates import OwnedBatchTensor
from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker.model_states.omni_model_state import OmniModelState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEPLOY_DIR = Path(__file__).parents[4] / "vllm_omni" / "deploy"


def _make_stub_talker(*, use_gpt_latent: bool = True, dim: int = 8) -> IndexTTS2TalkerForConditionalGeneration:
    talker = object.__new__(IndexTTS2TalkerForConditionalGeneration)
    nn.Module.__init__(talker)
    talker.use_gpt_latent = use_gpt_latent
    talker.postprocess_after_spec_sample = use_gpt_latent
    talker.gpu_resident_buffer_keys = {("meta", "latent_acc")}
    talker.model_dim = dim
    talker.mel_embedding = nn.Embedding(32, dim)
    talker.mel_pos_embedding = LearnedPositionEmbeddings(64, dim)
    with torch.no_grad():
        talker.mel_embedding.weight.copy_(torch.arange(32 * dim, dtype=torch.float32).reshape(32, dim))
        talker.mel_pos_embedding.emb.weight.copy_(torch.arange(64 * dim, dtype=torch.float32).reshape(64, dim) * 100.0)
    return talker


def test_preprocess_speculative_decode_uses_omni_positions() -> None:
    talker = _make_stub_talker(use_gpt_latent=True)
    prev_latent = torch.full((1, 8), 7.0)
    meta: dict[str, object] = {
        "mel_start_offset": 39,
        "mel_code_count": 0,
        "latent_acc": prev_latent,
        "S_ref": torch.ones(1, 4),
    }

    input_ids = torch.tensor([3, 5, 7, 9], dtype=torch.long)
    positions = torch.tensor([40, 41, 42, 43], dtype=torch.long)
    out_ids, out_embeds, updates = talker.preprocess(
        input_ids,
        None,
        meta=meta,
        _omni_is_prefill=False,
        _omni_positions=positions,
    )

    expected_pos = torch.tensor([2, 3, 4, 5], dtype=torch.long)
    expected_embeds = talker.mel_embedding(input_ids) + talker.mel_pos_embedding.emb(expected_pos)
    assert torch.equal(out_ids, input_ids)
    torch.testing.assert_close(out_embeds, expected_embeds)
    assert torch.equal(updates["codes"]["mel"], input_ids)
    assert updates["meta"]["emit_conditioning"] is True
    assert "conditioning_emitted" not in updates["meta"]
    assert updates["meta"]["step_latent"] is prev_latent

    serial_meta: dict[str, object] = {"mel_start_offset": 39, "mel_code_count": 0}
    serial_embeds = []
    for token in input_ids:
        _, emb_step, step_upd = talker.preprocess(token.unsqueeze(0), None, meta=serial_meta, _omni_is_prefill=False)
        serial_embeds.append(emb_step)
        serial_meta.update(step_upd["meta"])
    torch.testing.assert_close(out_embeds, torch.cat(serial_embeds, dim=0))

    meta.update(updates["meta"])
    rejected_positions = torch.tensor([42, 43, 44, 45], dtype=torch.long)
    next_ids = torch.tensor([11, 12, 13, 14], dtype=torch.long)
    _, next_embeds, next_updates = talker.preprocess(
        next_ids,
        None,
        meta=meta,
        _omni_is_prefill=False,
        _omni_positions=rejected_positions,
    )

    expected_next_pos = torch.tensor([4, 5, 6, 7], dtype=torch.long)
    expected_next_embeds = talker.mel_embedding(next_ids) + talker.mel_pos_embedding.emb(expected_next_pos)
    torch.testing.assert_close(next_embeds, expected_next_embeds)
    assert next_updates["meta"]["emit_conditioning"] is False


def test_preprocess_decode_batch_mrv2_uses_omni_positions() -> None:
    talker = _make_stub_talker(use_gpt_latent=True)
    req_infos = [
        {
            "meta": {
                "mel_start_offset": 39,
                "mel_code_count": 7,
                "latent_acc": torch.ones(1, 8),
            },
            "_omni_positions": torch.tensor([42], dtype=torch.long),
        },
        {
            "meta": {
                "mel_start_offset": 10,
                "mel_code_count": 0,
                "latent_acc": torch.full((1, 8), 2.0),
            },
            "_omni_positions": torch.tensor([11], dtype=torch.long),
        },
    ]
    input_ids = torch.tensor([4, 6], dtype=torch.long)
    _, embeds, updates = talker.preprocess_decode_batch_mrv2(
        input_ids=input_ids,
        input_embeds=torch.zeros(2, 8),
        req_infos=req_infos,
    )

    expected_pos = torch.tensor([4, 2], dtype=torch.long)
    expected_embeds = talker.mel_embedding(input_ids) + talker.mel_pos_embedding.emb(expected_pos)
    torch.testing.assert_close(embeds, expected_embeds)
    assert updates[0]["meta"]["emit_conditioning"] is False
    assert updates[1]["meta"]["emit_conditioning"] is True
    assert "conditioning_emitted" not in updates[1]["meta"]

    mixed_infos = [
        {
            "meta": {
                "mel_start_offset": 39,
                "mel_code_count": 7,
                "latent_acc": torch.ones(1, 8),
            },
            "_omni_positions": torch.tensor([42], dtype=torch.long),
        },
        {
            "meta": {
                "mel_start_offset": 10,
                "mel_code_count": 0,
                "latent_acc": torch.full((1, 8), 2.0),
            },
        },
    ]
    _, mixed_embeds, _ = talker.preprocess_decode_batch_mrv2(
        input_ids=input_ids,
        input_embeds=torch.zeros(2, 8),
        req_infos=mixed_infos,
    )
    torch.testing.assert_close(mixed_embeds, expected_embeds)


def test_make_omni_output_aligns_multitoken_codes_and_latents() -> None:
    talker = _make_stub_talker(use_gpt_latent=True, dim=4)
    prev_latent = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    hidden = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    s_ref = torch.ones(1, 4, 4)
    ref_mel = torch.ones(1, 80, 4)
    style = torch.ones(1, 192)
    info_dicts = [
        {"meta": {"mel_code_count": 0}},
        {
            "meta": {
                "mel_code_count": 4,
                "step_latent": prev_latent,
                "emit_conditioning": True,
                "S_ref": s_ref,
                "ref_mel": ref_mel,
                "style": style,
                "duration_factor": 1.25,
            },
            "codes": {"mel": torch.tensor([101, 102, 103, 104], dtype=torch.long)},
        },
    ]

    output = talker.make_omni_output(
        hidden,
        model_intermediate_buffer=info_dicts,
        request_token_spans=[(0, 1), (1, 5)],
    )

    mm = output.multimodal_outputs
    assert mm is not None
    assert mm["codes"]["mel"][0].shape == (0, 1)
    assert mm["codes"]["mel"][1].tolist() == [[101], [102], [103], [104]]
    expected_latent = torch.cat([prev_latent, hidden[1:4]], dim=0)
    torch.testing.assert_close(mm["hidden_states"]["latent"][1], expected_latent)
    assert mm["meta"][1]["use_gpt_latent"] is True
    assert mm["meta"][1]["duration_factor"] == 1.25
    assert mm["meta"][1]["S_ref"] is s_ref
    assert mm["meta"][1]["ref_mel"] is ref_mel
    assert mm["meta"][1]["style"] is style

    with pytest.raises(RuntimeError, match="requires request_token_spans"):
        talker.make_omni_output(hidden, model_intermediate_buffer=info_dicts)

    with pytest.raises(RuntimeError, match="shorter than step_tokens=4"):
        talker.make_omni_output(
            hidden,
            model_intermediate_buffer=info_dicts,
            request_token_spans=[(0, 1), (1, 3)],
        )


def test_postprocess_multitoken_decode_keeps_tail_latent() -> None:
    talker = _make_stub_talker(use_gpt_latent=True, dim=4)
    hidden = torch.arange(16, dtype=torch.float32).reshape(4, 4)

    decode_update = talker.postprocess(
        hidden[:3],
        meta={"mel_code_count": 3, "prefill_mel_index": 1},
    )
    torch.testing.assert_close(decode_update["meta"]["latent_acc"], hidden[2:3])

    prefill_update = talker.postprocess(
        hidden,
        meta={"mel_code_count": 0, "prefill_mel_index": 1},
    )
    torch.testing.assert_close(prefill_update["meta"]["latent_acc"], hidden[1:2])


def test_omni_model_state_run_postprocess_batched_matches_scalar_after_rejection(mocker) -> None:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    talker = _make_stub_talker(use_gpt_latent=True, dim=4)
    hidden = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    batch = mocker.Mock(spec=InputBatch)
    batch.num_reqs = 2
    batch.idx_mapping_np = np.array([0, 1], dtype=np.int32)
    batch.query_start_loc = torch.tensor([0, 4, 8], dtype=torch.long)
    batch.query_start_loc_np = np.array([0, 4, 8], dtype=np.int32)
    batch.num_scheduled_tokens = np.array([4, 4], dtype=np.int32)

    state = object.__new__(OmniModelState)
    state.model = talker
    state.has_postprocess = True
    state._mtp_state = mocker.Mock(raw_mtp=None, prepare_audio_output=MagicMock(return_value=None))
    state.intermediate_buffer = OmniIntermediateBuffer(2)
    state.intermediate_buffer.buffers[0] = {"req_id": "req-0", "meta": {"mel_code_count": 4}}
    state.intermediate_buffer.buffers[1] = {"req_id": "req-1", "meta": {"mel_code_count": 4}}

    num_rejected = torch.tensor([2, 0], dtype=torch.int32)
    state.run_postprocess(hidden, batch, num_rejected=num_rejected)

    scalar_r0 = talker.postprocess(hidden[0:2], meta={"mel_code_count": 4})["meta"]["latent_acc"]
    scalar_r1 = talker.postprocess(hidden[4:8], meta={"mel_code_count": 4})["meta"]["latent_acc"]
    batched_r0 = state.intermediate_buffer.buffers[0]["meta"]["latent_acc"]
    batched_r1 = state.intermediate_buffer.buffers[1]["meta"]["latent_acc"]
    assert isinstance(
        talker.postprocess_batch_mrv2(hidden_states=hidden, last_token_indices=torch.tensor([1, 7]))[1],
        OwnedBatchTensor,
    )
    torch.testing.assert_close(batched_r0, hidden[1:2])
    torch.testing.assert_close(batched_r1, hidden[7:8])
    torch.testing.assert_close(batched_r0, scalar_r0)
    torch.testing.assert_close(batched_r1, scalar_r1)


def test_preprocess_decode_clamps_negative_positions_and_fails_fast_on_overflow() -> None:
    talker = _make_stub_talker(use_gpt_latent=True, dim=4)
    meta = {"mel_start_offset": 10, "mel_code_count": 0, "latent_acc": torch.ones(1, 4)}
    input_ids = torch.tensor([2, 3], dtype=torch.long)
    neg_positions = torch.tensor([7, 9], dtype=torch.long)
    _, embeds, _ = talker.preprocess(
        input_ids,
        None,
        meta=meta,
        _omni_is_prefill=False,
        _omni_positions=neg_positions,
    )
    expected = talker.mel_embedding(input_ids) + talker.mel_pos_embedding.emb(torch.tensor([0, 0], dtype=torch.long))
    torch.testing.assert_close(embeds, expected)

    oob_ids = torch.tensor([-2, 99], dtype=torch.long)
    out_ids, oob_embeds, _ = talker.preprocess(
        oob_ids,
        None,
        meta=meta,
        _omni_is_prefill=False,
        _omni_positions=torch.tensor([11, 12], dtype=torch.long),
    )
    assert torch.equal(out_ids, oob_ids)
    clamped_ids = torch.tensor([0, 31], dtype=torch.long)
    expected_oob = talker.mel_embedding(clamped_ids) + talker.mel_pos_embedding.emb(
        torch.tensor([2, 3], dtype=torch.long)
    )
    torch.testing.assert_close(oob_embeds, expected_oob)

    overflow_positions = torch.tensor([10, 10 + 63], dtype=torch.long)
    with pytest.raises(IndexError):
        talker.preprocess(
            input_ids,
            None,
            meta=meta,
            _omni_is_prefill=False,
            _omni_positions=overflow_positions,
        )

    req_infos = [
        {"meta": dict(meta), "_omni_positions": torch.tensor([7], dtype=torch.long)},
        {"meta": dict(meta), "_omni_positions": torch.tensor([10 + 63], dtype=torch.long)},
    ]
    with pytest.raises(IndexError):
        talker.preprocess_decode_batch_mrv2(
            input_ids=input_ids,
            input_embeds=torch.zeros(2, 4),
            req_infos=req_infos,
        )


def test_ngram_deploy_overlay_preserves_base_defaults() -> None:
    base_raw = resolve_deploy_yaml(_DEPLOY_DIR / "indextts2.yaml")
    overlay_raw = resolve_deploy_yaml(_DEPLOY_DIR / "indextts2_ngram.yaml")
    overlay_cfg = load_deploy_config(_DEPLOY_DIR / "indextts2_ngram.yaml")

    base_stages = base_raw["stages"]
    overlay_stages = overlay_raw["stages"]
    assert len(base_stages) == 2
    assert len(overlay_stages) == 2
    assert len(overlay_cfg.stages) == 2
    assert "speculative_config" not in base_stages[0]

    spec_cfg = overlay_stages[0].get("speculative_config")
    assert spec_cfg == {
        "method": "ngram_gpu",
        "num_speculative_tokens": 3,
        "prompt_lookup_min": 1,
        "prompt_lookup_max": 4,
    }
    assert overlay_stages[0]["async_scheduling"] is True
    assert overlay_stages[0]["enable_chunked_prefill"] is False
    assert overlay_stages[1]["max_model_len"] == base_stages[1]["max_model_len"]
