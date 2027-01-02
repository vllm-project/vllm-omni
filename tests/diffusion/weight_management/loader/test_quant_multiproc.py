# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real Gloo TP statistics retain coherent ownership and layer processing order."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from vllm.distributed import get_tp_group

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_quant import QuantShardedPlan
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from tests.helpers.distributed import collective_context, configure_cpu_collective_worker
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.lora.manager import LoRABackend
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import WriteError
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.quant import (
    QuantizationSpec,
    QuantOutputSpec,
    register_quantization_method,
)
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def shard_loader(parameter, tensor):
    """Retain native TP slicing before copying into the layer's preweights."""
    parameter.data.copy_(tensor.chunk(2, dim=0)[get_tp_group().rank_in_group])


class CollectiveMethod:
    """An observable reference method with an actual TP MAX collective."""

    def process_weights_after_loading(self, layer):
        """Produce weight and scale jointly from complete TP-wide statistics."""
        assert all(reference.expired() for reference in layer.refs)
        layer.refs.append(StorageWeakRef(layer.weight.untyped_storage()))
        layer.events.append(("before", layer.index))
        scale = layer.weight.abs().amax().reshape(1)
        torch.distributed.all_reduce(scale, op=torch.distributed.ReduceOp.MAX, group=get_tp_group().device_group)
        layer.events.append(("after", layer.index))
        layer.weight.data = (layer.weight.detach() * 16 / scale.clamp_min(1)).to(torch.int8).t()
        layer.register_parameter("weight_scale", nn.Parameter(scale, requires_grad=False))
        layer.processed = True


def collective_specs(layer):
    """Declare both outputs and the real TP dependency without model naming rules."""
    return QuantizationSpec(
        ("weight",),
        (
            QuantOutputSpec("weight", (3, 2), torch.int8, (1, 3)),
            QuantOutputSpec("weight_scale", (1,), torch.float32, (1,)),
        ),
        identity="gloo-amax-int8-v1",
        tp_collective=True,
    )


class CollectivePipeline(nn.Module):
    """Two layer-ordered sources whose producers can use different TP tiles."""

    def __init__(self, root, events, refs):
        """Declare local preweight shapes and retain the original shard loader."""
        super().__init__()
        self.part = nn.ModuleList([nn.Module(), nn.Module()])
        for index, layer in enumerate(self.part):
            layer.weight = nn.Parameter(torch.empty(2, 3), requires_grad=False)
            layer.weight.weight_loader = shard_loader
            layer.quant_method = CollectiveMethod()
            layer.index, layer.events, layer.refs = index, events, refs
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))


def collective_worker(rank, root, init_file, mode, queue, fused=False):
    """Run the public Loader against actual TP groups in an isolated CPU process."""
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    configure_cpu_collective_worker()
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    init_distributed_environment(
        world_size=4, rank=rank, local_rank=rank, distributed_init_method=f"file://{init_file}", backend="gloo"
    )
    initialize_model_parallel(tensor_parallel_size=2, sequence_parallel_size=2, ulysses_degree=2, backend="gloo")
    register_quantization_method(CollectiveMethod, collective_specs)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    config = OmniDiffusionConfig(
        model=root,
        dtype=torch.float32,
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=2, sequence_parallel_size=2, ulysses_degree=2),
    )
    if fused:
        config.lora_path = str(Path(root) / "adapter.safetensors")
        config.lora_backend = LoRABackend.DISTILL
    loader = UnifiedLoader(replace(make_startup_context(rank=rank, world_size=4), od_config=config))
    events: list[tuple[str, int]] = []
    refs: list[StorageWeakRef] = []
    reads: list[str] = []
    loader._construct = lambda: CollectivePipeline(root, events, refs)
    try:
        model, catalog = loader.build_structure()
        sharded = mode.startswith("sharded")
        names = tuple(f"part.{index}.{name}" for index in range(2) for name in ("weight", "weight_scale"))
        preflight = loader.preflight(catalog, QuantShardedPlan(names) if sharded else None)
        storage = Storage(preflight.expected_manifest)
        for entry in preflight.expected_manifest.entries:
            layer_index = int(entry.name.split(".")[1])
            produce = rank // 2 == layer_index
            if sharded:
                produce = produce and entry.name.endswith("weight_scale" if rank % 2 == 0 else "weight")
            if mode in ("mismatch", "sharded_mismatch") and rank == 1 and layer_index == 0:
                produce = False
            if not produce:
                storage.views[entry.name] = torch.empty_strided(
                    entry.shape, entry.stride, dtype=entry.dtype, device="meta"
                )
        read = preflight.reader_state._read

        def observed(file, header, *args):
            """Record real payload materialization without retaining source tensors."""
            if "lora_" not in header.name:
                reads.append(header.name)
            return read(file, header, *args)

        preflight.reader_state._read = observed
        try:
            loader.write(model, storage, Transaction(storage))
        except WriteError as error:
            queue.put((rank, {"error": str(error), "reads": reads}))
        else:
            assert all(reference.expired() for reference in refs)
            if sharded:
                loader.finalize(model, storage)
                layer = model.part[rank // 2]
                if rank % 2 == 0:
                    assert layer.weight.is_meta
                    assert layer.weight_scale.item() == (12 if rank < 2 else 32) + (2 if fused else 0)
                else:
                    assert layer.weight_scale.is_meta
                    values = torch.arange(1.0, 13.0) if rank < 2 else torch.arange(21.0, 33.0)
                    expected = (
                        (values.reshape(4, 3).chunk(2)[rank % 2] + (2 if fused else 0))
                        * 16
                        / ((12 if rank < 2 else 32) + (2 if fused else 0))
                    )
                    assert torch.equal(layer.weight, expected.to(torch.int8).t())
                assert layer.processed
                scale = None
            else:
                scale = model.part[rank // 2].weight_scale.item()
            queue.put((rank, {"events": events, "reads": reads, "scale": scale, "tp": tuple(get_tp_group().ranks)}))
    except BaseException as error:
        queue.put((rank, {"unexpected": repr(error)}))
    finally:
        loader.close()
        clear_process_weight_backend(owner=owner)
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("mode", ["shared", "mismatch", "sharded", "sharded_mismatch"])
def test_collective_statistics_processing_order_and_meta_read_elision(tmp_path, mode, fused):
    """Parallel owners run complete TP tiles; mixed real/dummy statistics fail early."""
    save_file(
        {
            "0.weight": torch.arange(1.0, 13.0).reshape(4, 3),
            "1.weight": torch.arange(21.0, 33.0).reshape(4, 3),
        },
        tmp_path / "model.safetensors",
    )
    if fused:
        save_file(
            {
                f"part.{index}.lora_{role}.weight": value
                for index in range(2)
                for role, value in (("A", torch.ones(1, 3)), ("B", torch.ones(4, 1) * 2))
            },
            tmp_path / "adapter.safetensors",
        )
    context = collective_context("cpu")
    queue = context.Queue()
    workers = [
        context.Process(
            target=collective_worker, args=(rank, str(tmp_path), str(tmp_path / "dist"), mode, queue, fused)
        )
        for rank in range(4)
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=90)
            assert worker.exitcode == 0
        results = dict(queue.get(timeout=5) for _ in workers)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
    for rank, result in results.items():
        assert "unexpected" not in result, result
        if mode in ("mismatch", "sharded_mismatch") and rank < 2:
            assert "within the actual TP group" in result["error"]
            assert result["reads"] == []
        else:
            assert result["events"] == [("before", 0), ("after", 0), ("before", 1), ("after", 1)]
            assert result["reads"] == [f"{rank // 2}.weight"]
            assert result["scale"] == (
                None if mode.startswith("sharded") else (12 if rank < 2 else 32) + (2 if fused else 0)
            )
            assert result["tp"] == ((0, 1) if rank < 2 else (2, 3))
