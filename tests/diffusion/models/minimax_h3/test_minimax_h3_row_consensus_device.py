# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _module(cls):
    layer = cls.__new__(cls)
    nn.Module.__init__(layer)
    return layer


def _check_consensus(rank, rendezvous):
    import torch_npu
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
        UnquantizedLinearMethod,
    )

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
        MiniMaxH3DiTBlock,
        MiniMaxH3MLP,
    )
    from vllm_omni.diffusion.models.minimax_h3.npu.row_parallel import RowParallelResidual, native_residual
    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import MiniMaxH3ImageNPUAttention

    torch_npu.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group(
        "hccl", rank=rank, world_size=4, init_method="file://" + rendezvous, timeout=timedelta(seconds=100)
    )
    try:
        group = SimpleNamespace(
            world_size=4, rank_in_group=rank, device_group=dist.group.WORLD, cpu_group=dist.new_group(backend="gloo")
        )
        model = nn.Module()
        block = _module(MiniMaxH3DiTBlock)
        model.blocks = nn.ModuleList([block])
        block.attn = _module(MiniMaxH3ImageNPUAttention)
        block.mlp = _module(MiniMaxH3MLP)
        block.attn.vdn = block.attn.to_gate_compress = None
        block.attn.qkv_proj, block.mlp.fc1 = _module(QKVParallelLinear), _module(MergedColumnParallelLinear)
        block.attn.out_proj, block.mlp.fc2 = _module(RowParallelLinear), _module(RowParallelLinear)
        for layer in (block.attn.qkv_proj, block.mlp.fc1, block.attn.out_proj, block.mlp.fc2):
            layer.weight = nn.Parameter(torch.ones(64, 64, device=device, dtype=torch.bfloat16), requires_grad=False)
            layer.bias = None
            layer.quant_method = UnquantizedLinearMethod()
            layer.gather_output = False
            layer.input_is_parallel = layer.reduce_results = True
            layer.tp_size = 4
        model.eval()
        sample = torch.zeros(128, 64, device=device, dtype=torch.bfloat16)
        with (
            patch("vllm.distributed.get_tp_group", return_value=group),
            patch.dict("os.environ", HCCL_DETERMINISTIC="true"),
            patch.object(RowParallelResidual, "verify", return_value=True) as verify,
        ):
            if torch.npu.get_device_name(rank) != "Ascend910B1":
                model._native_projection_replicas = (group, device, {rank: sample})
                assert native_residual(model, sample, eligible_step=True) is None
                assert model._native_projection_replicas is None
                verify.assert_not_called()
                return
            assert native_residual(model, sample, eligible_step=True) is not None
            request_weights = {rank: sample}
            model._native_projection_replicas = (group, device, request_weights)
            assert native_residual(model, sample, eligible_step=rank != 0) is None
            assert model._native_projection_replicas is None
            assert request_weights[rank] is sample
            with ExitStack() as stack:
                if rank == 1:
                    stack.enter_context(model.register_forward_pre_hook(lambda *args: None))
                assert native_residual(model, sample, eligible_step=True) is None
            with ExitStack() as stack:
                if rank == 2:
                    stack.enter_context(patch.object(ColumnParallelLinear, "forward", lambda *args: None))
                assert native_residual(model, sample, eligible_step=True) is None
            with ExitStack() as stack:
                if rank == 2:
                    stack.enter_context(patch.object(block.attn, "_project_qkv", lambda *args: None))
                assert native_residual(model, sample, eligible_step=True) is None
            with torch.autocast("npu", dtype=torch.float16, enabled=rank == 3):
                assert native_residual(model, sample, eligible_step=True) is None
            with torch.autocast("npu", dtype=torch.bfloat16, enabled=rank == 0):
                assert native_residual(model, sample, eligible_step=True) is None
            assert native_residual(model, sample, eligible_step=True) is not None
            if rank == 1:
                model._native_residual_layouts.clear()
            assert native_residual(model, sample, eligible_step=True) is not None
            assert verify.call_count == 3
            if rank == 0:
                key = next(iter(model._native_residual_layouts))
                model._native_residual_layouts[key] = None
            assert native_residual(model, sample, eligible_step=True) is None

        layout = RowParallelResidual(group, rows=128, width=64)
        with ExitStack() as stack:
            if rank == 1:
                stack.enter_context(
                    patch.object(torch.Tensor, "new_full", side_effect=torch.OutOfMemoryError("injected"))
                )
            assert not layout.verify(sample)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@hardware_test(res={"npu": "A2"}, num_cards=4)
def test_native_image_row_policy_agrees_on_local_changes_and_witness_oom(tmp_path):
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_npu():
        pytest.skip("Requires four Ascend NPU devices")
    mp.spawn(_check_consensus, args=(str(tmp_path / "rendezvous"),), nprocs=4)
