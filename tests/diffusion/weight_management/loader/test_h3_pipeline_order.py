# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from dataclasses import dataclass, replace
from itertools import groupby

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.layers.linear import QKVParallelLinear

from tests.diffusion.weight_management.loader.test_bounded_loading import PAGE, allocate, loader_for
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MiniMaxH3DiTModel,
    _reorder_grouped_qkv_to_qkv,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.host.shard_storage import ShardHostStorage
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass
class ShardTransaction:
    storage: ShardHostStorage
    host_names: frozenset[str]

    def target(self, name: str) -> torch.Tensor | None:
        return self.storage.view(name) if name in self.host_names else None


def native_pipeline(root):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline._unified_weights = True
    pipeline._vdn = pipeline._regenerate = pipeline._fasth3 = pipeline._fasth3_checkpoint = None
    transformer = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    nn.Module.__init__(transformer)
    transformer.arch = MiniMaxH3DiTArchConfig(num_attention_heads=4, attention_head_dim=2)
    transformer.tail = nn.Parameter(torch.empty(4), requires_grad=False)
    transformer.blocks = nn.ModuleList([nn.Module(), nn.Module()])
    for block in transformer.blocks:
        block.attn = nn.Module()
        qkv = QKVParallelLinear.__new__(QKVParallelLinear)
        nn.Module.__init__(qkv)
        qkv.tp_rank = 0
        qkv.num_heads = qkv.num_kv_heads = qkv.total_num_heads = qkv.total_num_kv_heads = 4
        qkv.head_size = qkv.v_head_size = 2
        qkv.num_kv_head_replicas = 1
        qkv.loaded_shard_ids = {}
        qkv.weight = nn.Parameter(torch.empty(24, PAGE // 16), requires_grad=False)
        qkv.weight.output_dim = 0
        qkv.weight.weight_loader = qkv.weight_loader
        block.attn.qkv_proj = qkv
    pipeline.transformer = transformer
    encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
    nn.Module.__init__(encoder)
    encoder.quant_config = None
    encoder.text_model = nn.Module()
    encoder.text_model.embed_tokens = nn.Embedding(4, 2)
    pipeline.text_encoder = encoder
    pipeline.weights_sources = [
        DiffusersPipelineLoader.ComponentSource(
            model_or_path=str(root),
            allow_patterns_overrides=[file],
            subfolder=None,
            revision=None,
            prefix=prefix,
            weight_name_patterns=(),
        )
        for file, prefix in (("dit.safetensors", "transformer."), ("encoder.safetensors", "text_encoder."))
    ]
    declare_components(
        pipeline,
        (
            ComponentDecl("dit", "dit", "transformer", repeated_blocks=("blocks",)),
            ComponentDecl("encoder", "text_encoder", "text_encoder"),
        ),
    )
    return pipeline


@pytest.mark.parametrize("transfer", [None, "rank-local", "allgather"])
@pytest.mark.parametrize("rank", [0, 1])
def test_native_h3_pipeline_keeps_component_remainder_before_next_source(
    tmp_path, monkeypatch, unified, transfer, rank
):
    weights = {
        f"blocks.{index}.attn.qkv_proj.weight": torch.arange(24.0).reshape(24, 1).expand(24, PAGE // 16).contiguous()
        for index in range(2)
    }
    weights["tail"] = torch.arange(4.0)
    save_file(weights, tmp_path / "dit.safetensors")
    embedding = torch.arange(8.0).reshape(4, 2)
    save_file({"model.language_model.embed_tokens.weight": embedding}, tmp_path / "encoder.safetensors")
    loader = loader_for(tmp_path, monkeypatch, lambda: native_pipeline(tmp_path))
    loader.ctx = replace(loader.ctx, rank=rank, world_size=2)
    storage = None
    try:
        model, catalog = loader.build_structure()
        plan = None
        if transfer is not None:
            document = parse_policy_choice(
                None,
                {"components": {"dit": {"mode": "layer", "weight_transfer": transfer}}},
                host=HostPolicy(True, 0),
            )
            base = topology()
            plan = UnifiedOffloader(loader.ctx).plan(
                catalog, replace(base, world_size=2, coordinates=base.coordinates * 2), document
            )
        preflight = loader.preflight(catalog, plan)
        names = tuple(name for name, _ in preflight.reader_state.iter_tensors(pipeline=True))
        source_refs: list[weakref.ReferenceType[torch.Tensor]] = []
        read = preflight.reader_state._read

        def record(file, header, selection):
            assert not any(ref() is not None for ref in source_refs)
            value = read(file, header, selection)
            source_refs.append(weakref.ref(value))
            return value

        monkeypatch.setattr(preflight.reader_state, "_read", record)
        if transfer == "allgather":
            _, storage = allocate(preflight, plan)
            transaction: ShardTransaction | Transaction = ShardTransaction(storage, preflight.sharded_names)
        else:
            storage = Storage(preflight.expected_manifest, ())
            transaction = Transaction(storage)
        loaded = []
        load = model.load_weights

        def observed(stream):
            result = load(stream)
            loaded.append(result)
            return result

        monkeypatch.setattr(model, "load_weights", observed)
        loader.write(model, storage, transaction)
        assert names[-1] == "text_encoder.model.language_model.embed_tokens.weight"
        assert names[-2] == "transformer.tail"
        final = loader.finalize(model, storage)
        assert loaded == [{entry.name for entry in final.entries}]
        assert torch.equal(model.transformer.tail, weights["tail"])
        assert torch.equal(model.text_encoder.text_model.embed_tokens.weight, embedding)
        assert not any(ref() is not None for ref in source_refs)
        for index, block in enumerate(model.transformer.blocks):
            expected = _reorder_grouped_qkv_to_qkv(
                weights[f"blocks.{index}.attn.qkv_proj.weight"],
                num_query_groups=4,
                heads_per_group=1,
                head_dim=2,
            )
            if transfer == "allgather":
                begin = rank * expected.numel() // 2
                end = begin + expected.numel() // 2
                assert torch.equal(block.attn.qkv_proj.weight.flatten()[begin:end], expected.flatten()[begin:end])
            else:
                assert torch.equal(block.attn.qkv_proj.weight, expected)
    finally:
        loader.close()
        if storage is not None and hasattr(storage, "close"):
            storage.close()


@pytest.mark.parametrize(
    "names,message",
    [
        (
            ("transformer.tail", "text_encoder.model.language_model.embed_tokens.weight", "transformer.tail"),
            "not contiguous",
        ),
        (("unknown.weight",), "unexpected MiniMax-H3 weight"),
    ],
)
def test_native_h3_pipeline_still_rejects_invalid_source_streams(tmp_path, names, message):
    pipeline = native_pipeline(tmp_path)
    with pytest.raises(ValueError, match=message):
        pipeline.load_weights(
            (name, torch.ones(4, 2) if name.startswith("text_encoder.") else torch.ones(4)) for name in names
        )


class NestedPipeline(nn.Module):
    def __init__(self, root):
        super().__init__()
        self.model = nn.Module()
        for name in ("dit", "text_encoder"):
            component = nn.Module()
            component.blocks = nn.ModuleList([nn.Linear(PAGE // 16, 4, bias=False) for _ in range(2)])
            component.tail = nn.Parameter(torch.empty(4), requires_grad=False)
            setattr(self.model, name, component)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(root),
                allow_patterns_overrides=[file],
                prefix=prefix,
                subfolder=None,
                revision=None,
            )
            for file, prefix in (("dit.safetensors", "model.dit."), ("encoder.safetensors", "model.text_encoder."))
        ]
        self.loaded_groups: list[str] = []
        declare_components(
            self,
            (
                ComponentDecl("dit", "dit", "model.dit", repeated_blocks=("blocks",)),
                ComponentDecl("encoder", "text_encoder", "model.text_encoder", repeated_blocks=("blocks",)),
            ),
        )

    def load_weights(self, weights):
        parameters = dict(self.named_parameters())
        loaded = set()

        def source_prefix(item):
            return next(source.prefix for source in self.weights_sources if item[0].startswith(source.prefix))

        for prefix, group in groupby(weights, source_prefix):
            assert prefix not in self.loaded_groups, "component loader is not reentrant"
            self.loaded_groups.append(prefix)
            own = set()
            for name, value in group:
                parameters[name].copy_(value)
                own.add(name)
            assert own == {name for name in parameters if name.startswith(prefix)}, "incomplete source group"
            loaded.update(own)
        return loaded


@pytest.mark.parametrize("transfer", [None, "rank-local", "allgather"])
@pytest.mark.parametrize("rank", [0, 1])
def test_nested_pipeline_source_prefixes_keep_complete_component_streams(
    tmp_path, monkeypatch, unified, transfer, rank
):
    weights = {f"blocks.{index}.weight": torch.full((4, PAGE // 16), index + 1.0) for index in range(2)}
    weights["tail"] = torch.arange(4.0)
    save_file(weights, tmp_path / "dit.safetensors")
    save_file(weights, tmp_path / "encoder.safetensors")
    loader = loader_for(tmp_path, monkeypatch, lambda: NestedPipeline(tmp_path))
    loader.ctx = replace(loader.ctx, rank=rank, world_size=2)
    storage = None
    try:
        model, catalog = loader.build_structure()
        plan = None
        if transfer is not None:
            document = parse_policy_choice(
                None,
                {"components": {name: {"mode": "layer", "weight_transfer": transfer} for name in ("dit", "encoder")}},
                host=HostPolicy(True, 0),
            )
            base = topology()
            plan = UnifiedOffloader(loader.ctx).plan(
                catalog, replace(base, world_size=2, coordinates=base.coordinates * 2), document
            )
        preflight = loader.preflight(catalog, plan)
        names = tuple(name for name, _ in preflight.reader_state.iter_tensors(pipeline=True))
        source_refs: list[weakref.ReferenceType[torch.Tensor]] = []
        read = preflight.reader_state._read

        def record(file, header, selection):
            assert not any(ref() is not None for ref in source_refs)
            value = read(file, header, selection)
            source_refs.append(weakref.ref(value))
            return value

        monkeypatch.setattr(preflight.reader_state, "_read", record)
        if transfer == "allgather":
            _, storage = allocate(preflight, plan)
            transaction: ShardTransaction | Transaction = ShardTransaction(storage, preflight.sharded_names)
        else:
            storage = Storage(preflight.expected_manifest, ())
            transaction = Transaction(storage)
        loader.write(model, storage, transaction)
        final = loader.finalize(model, storage)
        assert {entry.name for entry in final.entries} == set(names)
        assert model.loaded_groups == ["model.dit.", "model.text_encoder."]
        assert names == (
            "model.dit.blocks.0.weight",
            "model.dit.blocks.1.weight",
            "model.dit.tail",
            "model.text_encoder.blocks.0.weight",
            "model.text_encoder.blocks.1.weight",
            "model.text_encoder.tail",
        )
        assert not any(ref() is not None for ref in source_refs)
        for component in (model.model.dit, model.model.text_encoder):
            assert torch.equal(component.tail, weights["tail"])
            for index, block in enumerate(component.blocks):
                expected = weights[f"blocks.{index}.weight"]
                if transfer == "allgather":
                    begin = rank * expected.numel() // 2
                    end = begin + expected.numel() // 2
                    assert torch.equal(block.weight.flatten()[begin:end], expected.flatten()[begin:end])
                else:
                    assert torch.equal(block.weight, expected)
    finally:
        loader.close()
        if storage is not None and hasattr(storage, "close"):
            storage.close()
