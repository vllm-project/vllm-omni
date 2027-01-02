# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the replicated Drama3 NPU sampling state."""

from unittest.mock import Mock

import torch

from vllm_omni.model_executor.models.fish_omni import fish_omni_model as module


def test_tp_hidden_states_are_broadcast_from_rank_zero(monkeypatch):
    hidden_states = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    reduced_inputs = []

    def fake_all_reduce(value):
        reduced_inputs.append(value.clone())
        # Rank zero is the source. Other ranks contribute zeros before the
        # existing all-reduce, so the collective result is the rank-zero value.
        return hidden_states

    all_reduce = Mock(side_effect=fake_all_reduce)
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(module, "tensor_model_parallel_all_reduce", all_reduce)

    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    rank_zero_result = module._sync_tp_hidden_states(hidden_states)
    assert torch.equal(rank_zero_result, hidden_states)

    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 1)
    rank_one_result = module._sync_tp_hidden_states(hidden_states)
    assert torch.equal(rank_one_result, hidden_states)
    assert torch.equal(reduced_inputs[0], hidden_states)
    assert torch.equal(reduced_inputs[1], torch.zeros_like(hidden_states))
    assert all_reduce.call_count == 2


def test_tp_hidden_state_sync_is_a_noop_for_single_rank(monkeypatch):
    hidden_states = torch.ones(2, 4, dtype=torch.bfloat16)
    all_reduce = Mock()
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "tensor_model_parallel_all_reduce", all_reduce)

    result = module._sync_tp_hidden_states(hidden_states)

    assert result is hidden_states
    all_reduce.assert_not_called()
