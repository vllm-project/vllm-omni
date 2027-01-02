# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Grouped native H3 QKV stays lazy through native TP parameter loaders."""

from dataclasses import replace

import pytest
import safetensors
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor import parameter as parameter_module
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.model_executor.parameter import ModelWeightParameter

from tests.diffusion.weight_management.fakes import make_startup_context
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.construct import WeightSource
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MiniMaxH3DiTModel,
    _reorder_grouped_qkv_to_qkv,
)
from vllm_omni.diffusion.weight_management.loader import reader as reader_module
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("device", ["meta", "cpu"])
@pytest.mark.parametrize("tp_size,rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("kind", ["weight", "weight_scale"])
@pytest.mark.parametrize("source_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("loader_version", [1, 2])
def test_native_grouped_qkv_reads_only_owned_tp_rows(
    tmp_path, monkeypatch, device, tp_size, rank, kind, source_dtype, loader_version
):
    source = ((torch.arange(24 * 3, dtype=torch.float32).reshape(24, 3) + 0.12345) / 7).to(source_dtype)
    name = f"blocks.0.attn.qkv_proj.{kind}"
    save_file({name: source}, tmp_path / "model.safetensors")
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    model.arch = MiniMaxH3DiTArchConfig(num_attention_heads=4, attention_head_dim=2)
    model.blocks = nn.ModuleList([nn.Module()])
    model.blocks[0].attn = nn.Module()
    qkv = QKVParallelLinear.__new__(QKVParallelLinear)
    nn.Module.__init__(qkv)
    qkv.tp_rank = rank
    qkv.num_heads = qkv.num_kv_heads = 4 // tp_size
    qkv.total_num_heads = qkv.total_num_kv_heads = 4
    qkv.head_size = qkv.v_head_size = 2
    qkv.num_kv_head_replicas = 1
    qkv.loaded_shard_ids = {}
    target = torch.empty((24 // tp_size, 3), dtype=torch.float32, device=device)
    if loader_version == 1:
        parameter = nn.Parameter(target, requires_grad=False)
        parameter.output_dim = 0
        parameter.weight_loader = qkv.weight_loader
    else:
        monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_world_size", lambda: tp_size)
        parameter = ModelWeightParameter(data=target, input_dim=1, output_dim=0, weight_loader=qkv.weight_loader_v2)
    qkv.register_parameter(kind, parameter)
    model.blocks[0].attn.qkv_proj = qkv
    expected = _reorder_grouped_qkv_to_qkv(source.half().float(), num_query_groups=4, heads_per_group=1, head_dim=2)
    expected = torch.cat([part.chunk(tp_size)[rank] for part in expected.chunk(3)])
    selections = []
    safe_open = safetensors.safe_open

    class Handle:
        def __init__(self, *args, **kwargs):
            self.real = safe_open(*args, **kwargs)

        def __enter__(self):
            self.real.__enter__()
            return self

        def __exit__(self, *args):
            return self.real.__exit__(*args)

        def get_tensor(self, key):
            pytest.fail("native QKV must use selected safetensors slices")

        def get_slice(self, key):
            real = self.real.get_slice(key)

            class Slice:
                def __getitem__(self, selection):
                    selections.append(torch.arange(source.numel()).reshape(source.shape)[selection].flatten().tolist())
                    return real[selection]

            return Slice()

    def no_element_indices(*args):
        pytest.fail("regular grouped QKV must not construct per-element source indices")

    context = replace(make_startup_context(), od_config=OmniDiffusionConfig(model=str(tmp_path)))
    with StructureContext() as structure:
        reader = NativeReader(context, structure.trap)
        reader.streams = (reader.resolve("part", WeightSource(str(tmp_path))),)
        monkeypatch.setattr(safetensors, "safe_open", Handle)
        monkeypatch.setattr(reader_module, "_source_indices", no_element_indices)
        descriptors = [(key, value.half().float()) for key, value in reader.iter_tensors("part")]
        assert not selections
        assert model.load_weights(descriptors) == {name}
        if device == "meta":
            assert not selections
        else:
            assert torch.equal(parameter, expected)
            assert len(selections) == 12 // tp_size
            indices = torch.arange(source.numel()).reshape(4, 6, 3).chunk(tp_size)[rank].flatten().tolist()
            assert sorted(index for selection in selections for index in selection) == indices
        structure.check_violations()
        reader.close()
