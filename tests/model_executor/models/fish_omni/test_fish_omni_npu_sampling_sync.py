# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the replicated Drama3 NPU sampling state."""

from unittest.mock import Mock

import torch

from vllm_omni.model_executor.models.fish_omni import fish_omni_model as module


def test_tp_hidden_states_are_broadcast_from_rank_zero(monkeypatch):
    hidden_states = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    all_reduce = Mock(side_effect=lambda value: value)
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(module, "tensor_model_parallel_all_reduce", all_reduce)

    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    assert torch.equal(module._sync_tp_hidden_states(hidden_states), hidden_states)

    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 1)
    result = module._sync_tp_hidden_states(hidden_states)
    assert torch.equal(result, torch.zeros_like(hidden_states))
    assert all_reduce.call_count == 2


def test_tp_hidden_state_sync_is_a_noop_for_single_rank(monkeypatch):
    hidden_states = torch.ones(2, 4, dtype=torch.bfloat16)
    all_reduce = Mock()
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "tensor_model_parallel_all_reduce", all_reduce)

    result = module._sync_tp_hidden_states(hidden_states)

    assert result is hidden_states
    all_reduce.assert_not_called()
