# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import QKVParallelLinear, UnquantizedLinearMethod

from vllm_omni.platforms.npu.models.minimax_h3_token_parallel import MiniMaxH3ImageTokenParallel

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def token_parallel(monkeypatch):
    layer = QKVParallelLinear.__new__(QKVParallelLinear)
    nn.Module.__init__(layer)
    layer.quant_method = UnquantizedLinearMethod()
    layer.bias = None
    layer.gather_output = False
    layer.input_size = layer.output_size_per_partition = 256
    layer.weight = nn.Parameter(torch.empty(256, 256, dtype=torch.bfloat16))
    transformer = SimpleNamespace(
        blocks=[
            SimpleNamespace(
                attn=SimpleNamespace(qkv_proj=layer, out_proj=layer), mlp=SimpleNamespace(fc1=layer, fc2=layer)
            )
        ]
    )
    npu = SimpleNamespace(
        get_npu_format=lambda tensor: "ND",
        npu=SimpleNamespace(is_current_stream_capturing=lambda: False),
        npu_all_gather_base_mm=None,
        npu_mm_reduce_scatter_base=None,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    backend = SimpleNamespace(get_hccl_comm_name=lambda rank: "test-comm")
    group = SimpleNamespace(
        cpu_group=object(),
        world_size=2,
        rank=0,
        rank_in_group=0,
        device_group=SimpleNamespace(_get_backend=lambda device: backend),
    )
    parallel = MiniMaxH3ImageTokenParallel(transformer, group, torch.device("cpu"))
    return parallel, transformer, torch.empty(2048, 256, dtype=torch.bfloat16)


@pytest.mark.parametrize("remote_rows,expected", [(2048, True), (0, False), (2050, False), (2046, False)])
@torch.inference_mode()
def test_ascend_tp2_requires_matching_rank_votes(token_parallel, monkeypatch, remote_rows, expected):
    parallel, transformer, hidden = token_parallel

    def reduce(vote, *, op, group):
        assert op == torch.distributed.ReduceOp.MIN and group is parallel.group.cpu_group
        assert vote.tolist() == [2048, -2048]
        vote.copy_(torch.minimum(vote, torch.tensor([remote_rows, -remote_rows])))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert parallel.should_shard(transformer, hidden, eligible=True) is expected


@pytest.mark.parametrize("changed_layer", ["lora", "forward", "hook", "nz_weight", "odd_tokens"])
@torch.inference_mode()
def test_ascend_tp2_votes_for_native_path_on_live_changes(token_parallel, monkeypatch, changed_layer):
    parallel, transformer, hidden = token_parallel
    attn = transformer.blocks[0].attn
    original = attn.qkv_proj
    if changed_layer == "lora":
        wrapper = BaseLayerWithLoRA()
        wrapper.base_layer = original
        attn.qkv_proj = wrapper
        assert wrapper.weight is original.weight
    elif changed_layer == "forward":
        original.forward = lambda value: value
    elif changed_layer == "hook":
        original.register_forward_pre_hook(lambda module, args: None)
    elif changed_layer == "nz_weight":
        parallel._format = lambda value: "FRACTAL_NZ" if value is original.weight else "ND"
    else:
        hidden = torch.empty(2049, 256, dtype=torch.bfloat16)

    def reduce(vote, *, op, group):
        assert vote.tolist() == [0, 0] and group is parallel.group.cpu_group
        vote.copy_(torch.minimum(vote, torch.tensor([2048, -2048])))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert not parallel.should_shard(transformer, hidden, eligible=True)


@torch.inference_mode()
def test_ascend_tp2_does_not_vote_during_graph_capture(token_parallel, monkeypatch):
    parallel, transformer, hidden = token_parallel
    parallel._capturing = lambda: True

    def unexpected_collective(*args, **kwargs):
        pytest.fail("CPU collective entered during graph capture")

    monkeypatch.setattr(torch.distributed, "all_reduce", unexpected_collective)
    assert not parallel.should_shard(transformer, hidden, eligible=True)
