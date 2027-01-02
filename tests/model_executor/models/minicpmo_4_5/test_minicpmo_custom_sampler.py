# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dispatch tests for MiniCPM-o Talker ``mrv2_custom_sampler``.

The stage-1 ``speculative_config`` carries two unrelated meanings on the
MRv2 Talker: a duplex session uses it to arm the K-step frame loop (the
drafts are booked by the runner's ``_propose_draft_tokens``, no speculator
installed), while a turn session uses it to verify DSpark draft codes
(``MiniCPMO45TalkerRejectionSampler``). Merging an upstream turn-draft
feature must not turn the duplex K-step deployment into a hard error, and
vice versa.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5 import (
    minicpmo_4_5_omni_tts as tts_mod,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
    MiniCPMO45OmniTTSForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_duplex_kstep_returns_no_speculator(monkeypatch):
    # Duplex + K>0 is how the K-step count reaches the Talker; it must not
    # raise and must not install a draft speculator.
    fake_sampler = object()
    monkeypatch.setattr(tts_mod, "_install_mrv2_talker_sampler", lambda s, talker: s)
    talker = object.__new__(MiniCPMO45OmniTTSForConditionalGeneration)
    talker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
    )
    talker._k_step_frames = 8
    assert tts_mod.MiniCPMO45OmniTTSForConditionalGeneration.mrv2_custom_sampler(talker, fake_sampler) == (
        fake_sampler,
        None,
    )


@pytest.mark.parametrize(
    ("device_type", "spec_method", "turn_end", "expected"),
    [
        ("cuda", None, False, None),
        ("npu", None, False, None),
        ("cuda", "ngram", False, "stock"),
        ("cuda", "ngram", True, "stock"),
        ("npu", "ngram", False, "stock"),
        ("cuda", "dspark", False, "stock"),
        ("npu", "dspark", False, "native"),
    ],
)
def test_thinker_selects_verifier_for_underlying_sampler(monkeypatch, device_type, spec_method, turn_end, expected):
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler

    from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni as omni_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import MiniCPMO45DuplexSampler
    from vllm_omni.platforms.npu.models import minicpmo_dspark_sampler

    width = 1 if turn_end else 7
    spec = (
        SimpleNamespace(
            method=spec_method, num_speculative_tokens=width, uses_dynamic_speculative_decoding=lambda: False
        )
        if spec_method
        else None
    )
    model = SimpleNamespace(
        model_stage="llm",
        vllm_config=SimpleNamespace(
            additional_config={"minicpmo_duplex_turn_end": turn_end},
            device_config=SimpleNamespace(device_type=device_type),
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            model_config=SimpleNamespace(
                enforce_eager=True,
                duplex_max_sessions=1,
                model_stage="llm",
                session_mode="duplex",
                architecture="MiniCPMO45OmniForConditionalGeneration",
                use_v2_model_runner=True,
            ),
            speculative_config=spec,
            scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=1),
            parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1, decode_context_parallel_size=1),
            kv_transfer_config=None,
        ),
    )
    device = object()
    base_sampler = SimpleNamespace(req_states=SimpleNamespace(draft_tokens=SimpleNamespace(device=device)))
    original_gather = rejection_sampler.gather_draft_sampled
    monkeypatch.setattr(omni_mod, "current_omni_platform", SimpleNamespace(is_npu=lambda: device_type == "npu"))
    monkeypatch.setattr(rejection_sampler, "RejectionSampler", lambda *args: ("stock", *args))
    monkeypatch.setattr(minicpmo_dspark_sampler, "MiniCPMONPUDSparkRejectionSampler", lambda *args: ("native", *args))

    sampler, verifier = omni_mod.MiniCPMO45OmniForConditionalGeneration.mrv2_custom_sampler(model, base_sampler)

    assert isinstance(sampler, MiniCPMO45DuplexSampler)
    assert sampler.turn_end_enabled is turn_end
    if spec_method == "dspark" or turn_end:
        from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import DuplexDSparkVerifier

        assert isinstance(verifier, DuplexDSparkVerifier)
        assert verifier.policy is sampler and verifier.width == width
        verifier = verifier.ordinary
    assert verifier == ((expected, base_sampler, spec, device) if expected is not None else None)
    assert rejection_sampler.gather_draft_sampled is original_gather
    if spec_method == "dspark":
        model.vllm_config.scheduler_config.async_scheduling = True
        with pytest.raises(ValueError, match="synchronous Thinker"):
            omni_mod.MiniCPMO45OmniForConditionalGeneration.mrv2_custom_sampler(model, base_sampler)


def test_native_dspark_verifier_masks_only_prefill_placeholders(monkeypatch):
    from vllm_omni.platforms.npu.models import minicpmo_dspark_sampler

    prefill_len = torch.tensor([5, 7], dtype=torch.int32)
    verifier = object.__new__(minicpmo_dspark_sampler.MiniCPMONPUDSparkRejectionSampler)
    verifier.sampler = SimpleNamespace(
        compute_nans=False,
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=prefill_len)),
        get_logprobs_dims=lambda _: None,
    )
    batch = SimpleNamespace(
        input_ids=torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32),
        positions=torch.tensor([4, 7, 5, 8, 6, 9]),
        logits_indices=torch.tensor([2, 0, 5, 3, 1], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([1, 0, 1, 1, 0], dtype=torch.int32),
        expanded_local_pos=torch.tensor([1, 0, 2, 1, 2], dtype=torch.int32),
        idx_mapping_np=None,
        seq_lens=None,
        cu_num_logits=None,
        idx_mapping=None,
    )

    def check_gather(logits, input_batch, draft_logits, draft_ids, positions, chunk_limit, logprobs_dims):
        torch.testing.assert_close(draft_ids, torch.tensor([-1, 10, 15, 13, 11], dtype=torch.int32))
        torch.testing.assert_close(positions, torch.tensor([5, 4, 9, 8, 7]))
        return draft_ids, torch.tensor([3, 2]), None, None

    def count_sampled(counts, seq_lens, cu_num_logits, idx_mapping, cache_prefill_len):
        assert (seq_lens, cu_num_logits, idx_mapping) == (batch.seq_lens, batch.cu_num_logits, batch.idx_mapping)
        assert cache_prefill_len is prefill_len
        return counts, counts

    monkeypatch.setattr(verifier, "_verify_in_chunks", check_gather)
    monkeypatch.setattr(minicpmo_dspark_sampler, "get_num_sampled_and_rejected", count_sampled)
    result = verifier(torch.empty(5, 16), batch)
    torch.testing.assert_close(result.sampled_token_ids, torch.tensor([-1, 10, 15, 13, 11], dtype=torch.int32))


@pytest.mark.parametrize(("last_token", "expected"), [(3, 19), (4, None), (5, None), (6, 19)])
def test_turn_end_proposal_reaches_worker_buffer(last_token, expected):
    import numpy as np
    from vllm.sampling_params import SamplingParams

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import MiniCPMO45DuplexSampler
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner

    request_id = "speech"
    model = SimpleNamespace(
        _mrv2_sampling_infos={
            request_id: {
                "duplex": {"data_plane": True, "payload": {}},
                "sampling_params": SamplingParams(temperature=0),
            },
        },
        _minicpmo45_duplex_data_plane_helper=SimpleNamespace(
            sessions={"session": SimpleNamespace(current_turn_ended=False, in_delegate_unit=False)},
        ),
        _minicpmo45_duplex_request_sessions={request_id: "session"},
        _minicpmo45_tokenizer=lambda: SimpleNamespace(
            all_special_ids=[5],
            decode=lambda ids, **kwargs: {3: "!", 4: " hello", 5: ".", 6: "\u3002"}[ids[0]],
        ),
        _minicpmo45_native_duplex_token_ids=lambda: {"turn_eos_token_id": 19},
        _commit_minicpmo45_duplex_pending_samples=lambda: None,
    )
    buffer = torch.full((4, 1), 99, dtype=torch.int32)
    states = SimpleNamespace(draft_tokens=buffer)
    policy = MiniCPMO45DuplexSampler(SimpleNamespace(req_states=states), model)
    policy.turn_end_enabled = True
    policy._histories[request_id] = ((2, 10, None), [last_token])
    emitted = []
    runner = SimpleNamespace(
        sampler=policy,
        req_states=states,
        _model_state_drafts=False,
        _kstep_frames=0,
        draft_tokens_handler=SimpleNamespace(set_draft_tokens=lambda batch, tokens: emitted.extend(tokens.tolist())),
    )
    batch = SimpleNamespace(
        num_reqs=1, req_ids=[request_id], idx_mapping=torch.tensor([2]), is_prefilling_np=np.array([False])
    )
    OmniARModelRunner._propose_draft_tokens(
        runner, batch, SimpleNamespace(num_spec_tokens=1), torch.tensor([1]), torch.tensor([0]), None
    )
    assert emitted == ([[]] if expected is None else [[expected]])
    assert buffer[:, 0].tolist() == [99, 99, -1 if expected is None else expected, 99]
