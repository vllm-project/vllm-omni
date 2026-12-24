# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dispatch tests for MiniCPM-o Talker ``create_custom_sampler``.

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
    assert tts_mod.MiniCPMO45OmniTTSForConditionalGeneration.create_custom_sampler(talker, fake_sampler) == (
        fake_sampler,
        None,
    )


@pytest.mark.parametrize(
    ("device_type", "spec_method", "expected"),
    [
        ("cuda", None, None),
        ("npu", None, None),
        ("cuda", "ngram", "stock"),
        ("npu", "ngram", "stock"),
        ("cuda", "dspark", "stock"),
        ("npu", "dspark", "native"),
    ],
)
def test_thinker_selects_verifier_for_underlying_sampler(monkeypatch, device_type, spec_method, expected):
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler

    from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni as omni_mod
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import MiniCPMO45DuplexSampler
    from vllm_omni.platforms.npu.models import minicpmo_dspark_sampler

    spec = SimpleNamespace(method=spec_method, num_speculative_tokens=7) if spec_method else None
    model = SimpleNamespace(
        model_stage="llm",
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                model_stage="llm",
                session_mode="duplex",
                architecture="MiniCPMO45OmniForConditionalGeneration",
                use_v2_model_runner=True,
            ),
            speculative_config=spec,
            scheduler_config=SimpleNamespace(async_scheduling=False),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
            ),
            kv_transfer_config=None,
        ),
    )
    device = object()
    base_sampler = SimpleNamespace(req_states=SimpleNamespace(draft_tokens=SimpleNamespace(device=device)))
    original_gather = rejection_sampler.gather_draft_sampled
    monkeypatch.setattr(omni_mod, "current_omni_platform", SimpleNamespace(is_npu=lambda: device_type == "npu"))
    monkeypatch.setattr(rejection_sampler, "RejectionSampler", lambda *args: ("stock", *args))
    monkeypatch.setattr(minicpmo_dspark_sampler, "MiniCPMONPUDSparkRejectionSampler", lambda *args: ("native", *args))

    sampler, verifier = omni_mod.MiniCPMO45OmniForConditionalGeneration.create_custom_sampler(model, base_sampler)

    assert isinstance(sampler, MiniCPMO45DuplexSampler)
    if spec_method == "dspark":
        from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import DuplexDSparkVerifier

        assert isinstance(verifier, DuplexDSparkVerifier)
        assert verifier.policy is sampler and verifier.width == 7
        verifier = verifier.ordinary
    assert verifier == ((expected, base_sampler, spec, device) if expected is not None else None)
    assert rejection_sampler.gather_draft_sampled is original_gather
    if spec_method == "dspark":
        model.vllm_config.scheduler_config.async_scheduling = True
        with pytest.raises(ValueError, match="synchronous Thinker"):
            omni_mod.MiniCPMO45OmniForConditionalGeneration.create_custom_sampler(model, base_sampler)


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
