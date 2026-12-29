# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Phase 43B tests: invariant all-ones Mamba accepted-token skip & resumable sampler fast skip."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_resumable_sampler_skip_handles_omni_delegation_and_neutralized_duplex(monkeypatch) -> None:
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    import vllm_omni.worker.omni_model_runner as runner_module
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import MiniCPMO45DuplexSampler
    from vllm_omni.worker.omni_sampler import OmniSampler

    class FakeLogitBiasState:
        def __init__(self) -> None:
            self.min_lens = SimpleNamespace(
                np=np.zeros(4, dtype=np.int32),
                copy_to_uva=Mock(),
            )
            self.num_stop_token_ids = SimpleNamespace(np=np.zeros(4, dtype=np.int32))

    monkeypatch.setattr(runner_module, "LogitBiasState", FakeLogitBiasState)

    def make_base():
        base = object.__new__(Sampler)
        base.trace_replay_state = None
        base.penalties_state = SimpleNamespace(use_penalty=np.zeros(4, dtype=bool))
        base.sampling_states = SimpleNamespace(
            seeds=SimpleNamespace(
                np=np.zeros(4, dtype=np.int64),
                copy_to_uva=Mock(),
            )
        )
        base.logits_processors = [FakeLogitBiasState()]
        base.needs_logits_processing = np.zeros(4, dtype=bool)
        base.return_sampling_mask = False
        return base

    # OmniSampler has no class-level add_request; lifecycle delegation is via
    # __getattr__ and must not make the fast-path type check raise or reject it.
    plain_base = make_base()
    plain_base.add_request = Mock()
    plain = OmniSampler(plain_base)
    runner = object.__new__(runner_module.OmniGPUModelRunner)
    runner.sampler = plain
    runner.model = SimpleNamespace()
    runner._resumable_sampler_min_lens_dirty = False
    params = SimpleNamespace(seed=123, min_tokens=0)
    plain.logits_processors[0].num_stop_token_ids.np[0] = 1
    assert runner._try_skip_resumable_sampler_admission(0, 7, params) is True
    plain_base.add_request.assert_not_called()
    assert plain.logits_processors[0].min_lens.np[0] == 7
    assert runner._resumable_sampler_min_lens_dirty is True

    # A native duplex admission with non-neutral penalties already leaves the
    # base state penalty-neutralized while preserving logits processing. The
    # resumable append may skip the custom MiniCPM add_request in this state.
    duplex_base = make_base()

    def record_base_admission(req_idx, sampling_params):
        duplex_base.penalties_state.use_penalty[req_idx] = bool(
            sampling_params.repetition_penalty != 1.0
            or sampling_params.frequency_penalty != 0.0
            or sampling_params.presence_penalty != 0.0
        )

    duplex_base.add_request = Mock(side_effect=record_base_admission)
    model = SimpleNamespace(
        model_stage="llm",
        vllm_config=SimpleNamespace(speculative_config=None),
        _minicpmo45_native_duplex_token_ids=lambda: {"unit_token_id": 10},
    )
    duplex = MiniCPMO45DuplexSampler(duplex_base, model)
    duplex_params = SimpleNamespace(
        seed=123,
        min_tokens=0,
        repetition_penalty=1.05,
        frequency_penalty=0.2,
        presence_penalty=0.1,
        logprobs=None,
        logprob_token_ids=None,
    )
    duplex.mark_native_duplex_slot(0, True)
    duplex.add_request(0, duplex_params)
    assert not duplex_base.penalties_state.use_penalty[0]
    assert duplex_base.needs_logits_processing[0]
    duplex_base.add_request.reset_mock()

    runner.sampler = duplex
    runner.model = model
    assert runner._try_skip_resumable_sampler_admission(0, 8, duplex_params) is True
    duplex_base.add_request.assert_not_called()
    assert not duplex_base.penalties_state.use_penalty[0]
    assert duplex_base.needs_logits_processing[0]


@pytest.mark.cpu
def test_resumable_sampler_skip_rejects_min_tokens_and_active_penalty(monkeypatch) -> None:
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    import vllm_omni.worker.omni_model_runner as runner_module
    from vllm_omni.worker.omni_sampler import OmniSampler

    class FakeLogitBiasState:
        def __init__(self) -> None:
            self.min_lens = SimpleNamespace(np=np.zeros(2, dtype=np.int32), copy_to_uva=Mock())
            self.num_stop_token_ids = SimpleNamespace(np=np.zeros(2, dtype=np.int32))

    monkeypatch.setattr(runner_module, "LogitBiasState", FakeLogitBiasState)
    base = object.__new__(Sampler)
    base.trace_replay_state = None
    base.penalties_state = SimpleNamespace(use_penalty=np.zeros(2, dtype=bool))
    base.sampling_states = SimpleNamespace(seeds=SimpleNamespace(np=np.zeros(2, dtype=np.int64), copy_to_uva=Mock()))
    base.logits_processors = [FakeLogitBiasState()]
    runner = object.__new__(runner_module.OmniGPUModelRunner)
    runner.sampler = OmniSampler(base)
    runner.model = SimpleNamespace()

    assert runner._try_skip_resumable_sampler_admission(0, 4, SimpleNamespace(seed=1, min_tokens=1)) is False
    base.penalties_state.use_penalty[0] = True
    assert runner._try_skip_resumable_sampler_admission(0, 4, SimpleNamespace(seed=1, min_tokens=0)) is False


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_mamba_hybrid_skips_redundant_fill_and_falls_back_on_spec(monkeypatch) -> None:
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
    from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

    dev = torch.device("cuda", torch.accelerator.current_device_index())
    state = object.__new__(OmniMambaHybridModelState)
    state.vllm_config = SimpleNamespace(kv_transfer_config=None)
    state.model = SimpleNamespace(uses_canvas_positions_for_duplex=True)
    state.device = dev
    state.prefix_caching = False
    state.num_speculative_tokens = 0
    state._use_replayssm_trackers = False
    state.recoverssm = None
    state._num_accepted_all_ones = True
    state.mm_prefix_ranges = None
    state.prompt_embeds_state = None
    state.rope_state = None
    state.num_accepted_tokens_gpu = torch.ones(4, dtype=torch.int32, device=dev)
    state.intermediate_buffer = OmniIntermediateBuffer(4)
    state._mtp_state = SimpleNamespace(resume_audio=lambda *_a, **_kw: None)

    mamba_add_calls = [0]
    orig_mamba_add = MambaHybridModelState.add_request

    def spy_mamba_add(self, req_index, new_req_data):
        mamba_add_calls[0] += 1
        return orig_mamba_add(self, req_index, new_req_data)

    monkeypatch.setattr(MambaHybridModelState, "add_request", spy_mamba_add)

    req = SimpleNamespace(
        req_id="r0",
        mm_features=[],
        prompt_token_ids=[1, 2],
        prefill_token_ids=[1, 2],
        num_computed_tokens=0,
        sampling_params=None,
        model_intermediate_buffer={"duplex": {"data_plane": True}},
    )
    # Non-speculative steady state skips MambaHybridModelState.add_request fill_(1).
    state.add_request(0, req)
    assert mamba_add_calls[0] == 0
    assert state.num_accepted_tokens_gpu[0].item() == 1

    # Scalar num_sampled <= 1 keeps invariant intact and skips postprocess kernel.
    idx_map = torch.tensor([0], dtype=torch.int32, device=dev)
    state.postprocess_state(idx_map, 1)
    assert state._num_accepted_all_ones is True
    assert state.num_accepted_tokens_gpu[0].item() == 1

    # ReplaySSM and RecoverSSM disable the admission bypass and permanently
    # retire the invariant, even before a speculative postprocess arrives.
    state._use_replayssm_trackers = True
    state.add_request(0, req)
    assert mamba_add_calls[0] == 1
    assert state._num_accepted_all_ones is False
    state._use_replayssm_trackers = False
    state._num_accepted_all_ones = True
    state.recoverssm = object()
    state.add_request(0, req)
    assert mamba_add_calls[0] == 2
    assert state._num_accepted_all_ones is False
    state.recoverssm = None
    state._num_accepted_all_ones = True

    # Non-speculative tensor num_sampled keeps invariant intact (all entries clamp to 1).
    state.postprocess_state(idx_map, torch.tensor([1], dtype=torch.int32, device=dev))
    assert state._num_accepted_all_ones is True

    # Speculative tensor num_sampled clears invariant and restores stock reset on next add_request.
    state.num_speculative_tokens = 2
    state.postprocess_state(idx_map, torch.tensor([3], dtype=torch.int32, device=dev))
    assert state._num_accepted_all_ones is False
    assert state.num_accepted_tokens_gpu[0].item() == 3

    state.add_request(0, req)
    assert mamba_add_calls[0] == 3
    assert state.num_accepted_tokens_gpu[0].item() == 1
