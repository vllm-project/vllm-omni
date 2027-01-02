# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-rank native HSDP values, forward parity and real sleep-pool ownership."""

import gc
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.tensor import DTensor
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_hsdp_loader import NoHostStorage
from tests.diffusion.weight_management.loader.test_quant_gpu import Fp8Layer
from tests.diffusion.weight_management.offload.conftest import topology
from tests.helpers.distributed import start_collective_workers
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_world_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights, is_building_structure
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, _get_mem_allocator_instance
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=2)]


class Fp8Block(Fp8Layer):
    """Execute the existing native per-tensor Cutlass method after FSDP gathers."""

    def forward(self, value):
        """Read the live parameters through the method's normal kernel adapter."""
        return self.quant_method.apply(self, value, bias=None)


class DiT(nn.Module):
    """Use existing HSDP conditions with a gathered block and a gathered root weight."""

    _hsdp_shard_conditions = [lambda name, module: name == "block"]

    def __init__(self, quantized):
        """Keep real initialized buffers while native parameters construct on meta."""
        super().__init__()
        self.block = Fp8Block(32, 32) if quantized else nn.Linear(32, 32, bias=False)
        self.root_weight = nn.Parameter(torch.empty(2))
        self.register_buffer("rope", torch.tensor([3.0, 7.0]))
        self.register_buffer("scratch", torch.tensor([11.0]), persistent=False)

    def forward(self, value):
        """Exercise both nested FSDP and root FSDP all-gathers."""
        return self.block(value) + self.root_weight.sum() + self.rope.sum() + self.scratch.sum()

    def post_load_weights(self):
        """Reject separate legacy post-processing from unified loading."""
        raise AssertionError("unified HSDP invoked a legacy post-load hook")


class Pipeline(nn.Module):
    """Expose one native HSDP source with no host-manager allocation."""

    def __init__(self, root, quantized):
        """Declare sources only during Loader-owned structure construction."""
        super().__init__()
        self.transformer = DiT(quantized)
        if is_building_structure():
            declare_components(self, (ComponentDecl("dit", "dit", "transformer"),))
            declare_weights(self.transformer, sources=WeightSource(str(root), files=("model.safetensors",)))


class Storage(NoHostStorage):
    """Release the manifest when the real no-host transaction closes."""

    def close(self):
        """Drop test-only live references; no host allocation exists."""
        self.manifest = None


def worker(rank, root, strategy, quantized):
    """Run real NCCL/FSDP with native allocator backup on one allocated GPU."""
    root = Path(root)
    device = current_omni_platform.get_torch_device(rank)
    current_omni_platform.set_device(device)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(root / "config"), dtype="bfloat16", skip_tokenizer_init=True, max_model_len=16, enforce_eager=True
        )
    )
    init_distributed_environment(
        world_size=2, rank=rank, local_rank=rank, distributed_init_method=f"file://{root / 'dist'}", backend="nccl"
    )
    with set_current_vllm_config(config):
        initialize_model_parallel(
            data_parallel_size=1, tensor_parallel_size=1, fully_shard_degree=2, use_hsdp=True, backend="nccl"
        )
    assert get_world_group().world_size == dist.get_world_size() == 2
    from vllm.distributed import get_world_group as upstream_world_group

    assert upstream_world_group().world_size == 2
    owner = object()
    loader = None
    runtime = None
    transaction = None
    try:
        with set_current_vllm_config(config):
            with set_default_torch_dtype(torch.bfloat16), torch.device(device):
                baseline = Pipeline(root, quantized)
            values = load_file(root / "model.safetensors")
            if quantized:
                original_weight = baseline.transformer.block.weight
                baseline.transformer.block.weight = nn.Parameter(
                    values["block.weight"].to(device), requires_grad=original_weight.requires_grad
                )
                baseline.transformer.block.weight.__dict__.update(original_weight.__dict__)
            targets = dict(baseline.transformer.named_parameters()) | dict(baseline.transformer.named_buffers())
            for name, value in values.items():
                default_weight_loader(targets[name], value)
            assert all(not parameter.is_meta and parameter.device == device for parameter in baseline.parameters())
            if quantized:
                baseline.transformer.block.quant_method.process_weights_after_loading(baseline.transformer.block)
            expected_parameters = {
                "transformer." + name: parameter.detach().cpu().clone()
                for name, parameter in baseline.transformer.named_parameters()
            }
            if quantized:
                expected_parameters["transformer.block.weight"] = expected_parameters["transformer.block.weight"].t()
            inputs = torch.arange(64, dtype=torch.bfloat16, device=device).reshape(2, 32) / 32
            expected = baseline.transformer(inputs).detach()
            del targets, baseline
            gc.collect()
            set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
            od_config = OmniDiffusionConfig(
                model=str(root),
                dtype=torch.bfloat16,
                enforce_eager=True,
                enable_sleep_mode=True,
                weight_backend="unified",
                hsdp_weight_load_strategy=strategy,
                parallel_config=DiffusionParallelConfig(use_hsdp=True, hsdp_replicate_size=1, hsdp_shard_size=2),
            )
            sleep_worker = object.__new__(DiffusionWorker)
            sleep_worker.od_config = od_config
            sleep_worker.device = device
            sleep_worker.rank = rank
            sleep_worker.model_runner = None
            sleep_worker._sleep_saved_buffers = {}
            pools = sleep_worker._build_unified_memory_pools()
            loader = UnifiedLoader(
                replace(
                    make_startup_context(rank=rank, world_size=2),
                    od_config=od_config,
                    vllm_config=config,
                    device=device,
                    memory_pools=pools,
                )
            )
            loader._construct = lambda: Pipeline(root, quantized)
            model, catalog = loader.build_structure()
            offloader = UnifiedOffloader(loader.ctx)
            base_topology = topology(fs=2)
            coordinate = base_topology.coordinates[0]
            coordinates = tuple(replace(coordinate, fs=replace(coordinate.fs, rank=index)) for index in range(2))
            plan = offloader.plan(catalog, replace(base_topology, world_size=2, coordinates=coordinates), None)
            plan.bind_groups({})
            loader.preflight(catalog, plan)
            storage = Storage()
            transaction = offloader.prepare_materialization(model, plan, storage)
            loader.write(model, storage, transaction)
            if strategy == "full":
                assert all(parameter.device.type == "cpu" for parameter in model.parameters())
            final = loader.finalize(model, storage)
            loader.close()
            loader = None
            runtime = transaction.commit(final)
            sleep_worker.model_runner = SimpleNamespace(weight_runtime=SimpleNamespace(runtime=runtime))
            with runtime.execution(), runtime.grad_mode():
                assert not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                actual = model.transformer(inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            allocator = _get_mem_allocator_instance()
            shards = {
                name: parameter.to_local() if isinstance(parameter, DTensor) else parameter
                for name, parameter in model.named_parameters()
            }
            snapshots = {name: value.detach().cpu().clone() for name, value in shards.items()}
            for name, snapshot in snapshots.items():
                expected_shard = expected_parameters[name].tensor_split(2, dim=0)[rank]
                assert snapshot.shape == expected_shard.shape
                assert torch.equal(
                    snapshot.contiguous().view(torch.uint8), expected_shard.contiguous().view(torch.uint8)
                )
            pointers = {name: value.data_ptr() for name, value in shards.items()}
            owners = {
                name: next(
                    data
                    for base, data in allocator.pointer_to_data.items()
                    if base <= value.data_ptr() < base + data.handle[1]
                )
                for name, value in shards.items()
                if value.numel()
            }
            assert all(data.tag == "weights" for data in owners.values())
            assert all(entry.residency == "hsdp" for entry in final.entries)
            sleep_worker.sleep(level=1)
            assert all(data.is_asleep and data.cpu_backup_tensor is not None for data in owners.values())
            sleep_worker.wake_up(tags=["weights"])
            for name, value in shards.items():
                assert value.data_ptr() == pointers[name]
                assert torch.equal(value.detach().cpu().view(torch.uint8), snapshots[name].view(torch.uint8))
            with runtime.execution(), runtime.grad_mode():
                torch.testing.assert_close(model.transformer(inputs), expected, rtol=0, atol=0)
            print(
                json.dumps(
                    {
                        "rank": rank,
                        "strategy": strategy,
                        "quantized": quantized,
                        "local_shapes": {name: list(value.shape) for name, value in shards.items()},
                        "sleep_backup": True,
                    }
                ),
                flush=True,
            )
            runtime.close()
            runtime = None
            sleep_worker.model_runner = None
            del actual, expected, inputs, shards, snapshots, final, model, owners, value
            gc.collect()
            allocator.release_pools()
    finally:
        if loader is not None:
            loader.close()
        if runtime is not None:
            runtime.close()
        if transaction is not None:
            transaction.abort()
        clear_process_weight_backend(owner=owner)
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("strategy,quantized", [("full", False), ("full", True), ("pre_sharded", False)])
def test_two_rank_native_hsdp_values_forward_and_sleep(tmp_path, strategy, quantized):
    """Prove real shards, forwards and CuMem-backed sleep on two allocated devices."""
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 2:
        pytest.skip("requires two allocated CUDA devices")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                num_hidden_layers=1,
                num_key_value_heads=2,
                vocab_size=32,
                max_position_embeddings=32,
            )
        )
    )
    save_file(
        {
            "block.weight": (torch.arange(1024).reshape(32, 32) % 31 - 15).to(torch.bfloat16),
            "root_weight": torch.tensor([13.0, 17.0], dtype=torch.bfloat16),
            "rope": torch.tensor([3.0, 7.0], dtype=torch.bfloat16),
        },
        tmp_path / "model.safetensors",
    )
    start_collective_workers(worker, args=(str(tmp_path), strategy, quantized), nprocs=2, device_kind="cuda")
