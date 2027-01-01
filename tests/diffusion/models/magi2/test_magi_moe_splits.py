# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

import vllm_omni.diffusion.models.magi2.layers.native.mh_moe as mh_moe
from tests.diffusion.models.magi2.test_native_packing import _tiny_model
from vllm_omni.diffusion.models.magi2 import modeling_magi2
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler
from vllm_omni.diffusion.models.magi2.magi_compile_boundaries import bind_block_exec_context, install_layer_boundary_ops
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture(autouse=True)
def native_moe(monkeypatch):
    monkeypatch.setattr(modeling_magi2, "Magi2MultiHeadMoE", mh_moe.Magi2MultiHeadMoE)


@pytest.mark.parametrize("pass_moe_weights", [False, True])
@torch.inference_mode()
def test_moe_boundary_reuses_uneven_sp_splits(pass_moe_weights: bool) -> None:
    group = Magi2ParallelGroup(None, world_size=2, rank=0)
    with patch.object(mh_moe, "get_magi2_ep_group", return_value=group):
        layer = _tiny_model().block.layers[0]
    moe = layer.mlp.moe_mlp
    install_layer_boundary_ops(layer, pass_moe_weights=pass_moe_weights)
    splits = [3, 2]
    routed = torch.randn(splits[0], moe.config.hidden_size)

    def gather_sizes(output, local, *, group):
        output[0].copy_(local)
        output[1].fill_(splits[1])

    def exchange(output, inputs, *, output_split_sizes, input_split_sizes, group):
        output.zero_()
        output[: output_split_sizes[0]].copy_(inputs[: input_split_sizes[0]])

    with (
        patch.object(dist, "all_gather", side_effect=gather_sizes) as gather,
        patch.object(dist, "all_to_all_single", side_effect=exchange) as transfer,
    ):
        expected = moe(routed)
        gather.assert_called_once()
        gather.reset_mock()
        transfer.reset_mock()
        with bind_block_exec_context(VarlenHandler(None, None), splits):
            actual = moe(routed)
        gather.assert_not_called()
        dispatch, undispatch = transfer.call_args_list
        sizes = [tokens * moe.local_num_heads * moe.d_head for tokens in splits]
        assert dispatch.kwargs["output_split_sizes"] == sizes
        assert undispatch.kwargs["input_split_sizes"] == sizes
        torch.testing.assert_close(actual, expected)


@torch.inference_mode()
def test_moe_boundary_keeps_tp_heads_local() -> None:
    group = Magi2ParallelGroup(None, world_size=2, rank=0, replicated_sequence=True)
    with patch.object(mh_moe, "get_magi2_ep_group", return_value=group):
        layer = _tiny_model().block.layers[0]
    moe = layer.mlp.moe_mlp
    routed = torch.randn(3, moe.local_num_heads * moe.d_head)
    expected = moe(routed)
    install_layer_boundary_ops(layer, pass_moe_weights=False)
    with bind_block_exec_context(VarlenHandler(None, None), [3]):
        torch.testing.assert_close(moe(routed), expected)
