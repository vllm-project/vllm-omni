# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for invariant all-ones Mamba accepted-token skip."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model]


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
