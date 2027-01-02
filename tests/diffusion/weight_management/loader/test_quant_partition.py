# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Thin online quantization consumes each disjoint source payload once."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.diffusion.weight_management.host.test_layout import ShardComponentRequest, ShardRequest, ShardUnitRequest
from tests.diffusion.weight_management.loader import test_quant as fixtures
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.shard_storage import ShardHostStorage
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.interfaces import WritePartition
from vllm_omni.diffusion.weight_management.loader import quant as quant_module
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.writer import NativeWriter

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
quant_loader = fixtures.quant_loader


@pytest.mark.parametrize("shape,count", [((64, 64), 2), ((1, 1), 4), ((2, 3), 8)])
def test_thin_shards_quantize_each_source_element_once(quant_loader, monkeypatch, tmp_path, shape, count):
    """Actual read, allocation and quantization work sum to unique source values."""
    values = torch.arange(float(shape[0] * shape[1])).reshape(shape).remainder(128)
    save_file({"weight": values}, tmp_path / "model.safetensors")
    counts = []
    covered = torch.zeros(values.numel(), dtype=torch.int32)
    start = NativeWriter._start_quant_layer
    process = fixtures.TinyMethod.process_weights_after_loading

    def observed_start(writer, layer, *args):
        """Count concrete preweights after the actual allocation boundary."""
        result = start(writer, layer, *args)
        row["allocated"] += sum(p.numel() for p in layer.parameters.values() if not p.is_meta)
        return result

    def observed_process(method, layer):
        """Count values consumed by the actual quantization operation."""
        row["quantized"] += layer.weight.numel()
        return process(method, layer)

    def partial(layer, inputs, partitions, device):
        """Run the same reference transform over only the physically owned input."""
        partition = partitions["weight"]
        values = quant_module.materialize_quant_input(
            inputs["weight"], [(partition.start, partition.stop)], layer.parameters["weight"].dtype, device
        )
        row["allocated"] += values.numel()
        temporary = nn.Module()
        temporary.weight = nn.Parameter(values.reshape(-1, 1), requires_grad=False)
        observed_process(layer.method, temporary)
        layer.module.processed = temporary.processed
        layer.module.input_scale = temporary.input_scale
        scale = partitions["weight_scale"]
        return {
            "weight": temporary.weight.reshape(-1),
            "weight_scale": temporary.weight_scale.narrow(0, scale.start // 4, (scale.stop - scale.start) // 4),
        }

    monkeypatch.setitem(
        quant_module._REGISTRY, fixtures.TinyMethod, lambda layer: replace(fixtures.tiny_specs(layer), partial=partial)
    )
    monkeypatch.setattr(NativeWriter, "_start_quant_layer", observed_start)
    monkeypatch.setattr(fixtures.TinyMethod, "process_weights_after_loading", observed_process)
    for rank in range(count):
        row = dict(read=0, allocated=0, quantized=0)
        loader = quant_loader if rank == 0 else UnifiedLoader(replace(quant_loader.ctx))
        storage = None

        def construct():
            """Keep the existing native fixture with a genuinely split weight."""
            model = fixtures.QuantPipeline(tmp_path)
            model.part.weight = nn.Parameter(torch.empty_like(values), requires_grad=False)
            model.part.weight.weight_loader = default_weight_loader
            return model

        monkeypatch.setattr(loader, "_construct", construct)
        try:
            model, catalog = loader.build_structure()
            names = ("part.weight", "part.weight_scale")
            request = ShardRequest(
                (ShardUnitRequest("dit", "dit", "sharded", names),),
                {"dit": ShardComponentRequest("dit", count, rank, "thin")},
                staging_bytes=0,
            )
            plan = SimpleNamespace(units={}, host_request=lambda: request)
            preflight = loader.preflight(catalog, plan)
            layout = build_layout(request, preflight.expected_manifest)
            object.__setattr__(layout, "_bound", True)
            storage = ShardHostStorage(layout, SysApi())
            storage.connect_writer()
            read = preflight.reader_state._read

            def observed_read(*args):
                """Count returned checkpoint payload, including repeated materialization."""
                result = read(*args)
                row["read"] += result.numel()
                return result

            monkeypatch.setattr(preflight.reader_state, "_read", observed_read)

            def partition(name):
                """Attach a local reference group to the real storage ownership."""
                interval = storage.owned_interval(name)
                assert interval is not None
                return WritePartition(*interval, torch.distributed.ProcessGroup(0, 1))

            transaction = SimpleNamespace(target=storage.view, write_partition=partition)
            loader.write(model, storage, transaction)
            interval = partition("part.weight")
            covered[interval.start : interval.stop] += 1
            actual = model.part.weight.as_strided((values.numel(),), (1,))
            expected = (values / 2).to(torch.int8).reshape(-1)
            if interval.start < interval.stop:
                assert torch.equal(actual[interval.start : interval.stop], expected[interval.start : interval.stop])
            del actual
            loader.finalize(model, storage)
            counts.append(row)
        finally:
            loader.close()
            if storage is not None:
                storage.close()
    assert torch.all(covered == 1)
    assert {key: sum(row[key] for row in counts) for key in ("read", "allocated", "quantized")} == {
        "read": values.numel(),
        "allocated": values.numel(),
        "quantized": values.numel(),
    }, counts


@pytest.mark.parametrize("n,k", [(19, 23), (1, 1), (32, 32)])
def test_owned_physical_runs_match_full_transpose_and_padding(n, k):
    """Every awkward interval selects exact unpadded values without element indices."""
    padded_k, padded_n = (k + 15) // 16 * 16, (n + 15) // 16 * 16
    values = torch.arange(float(n * k)).reshape(n, k) + 0.0037
    expected = torch.nn.functional.pad(values, (0, padded_k - k, 0, padded_n - n)).reshape(-1)
    boundaries = sorted({0, 1, k, padded_k - 1, padded_k, padded_k + 1, n * padded_k - 1, padded_n * padded_k})
    for first in boundaries:
        for last in boundaries:
            if first > last:
                continue
            runs = quant_module._owned_weight_runs(n, k, padded_k, first, last)
            compact = quant_module.materialize_quant_input(
                [quant_module.QuantInputWrite(0, values)],
                [(run.start, run.stop) for run in runs],
                torch.bfloat16,
                torch.device("cpu"),
            )
            actual = torch.zeros(last - first, dtype=torch.bfloat16)
            cursor = 0
            for run in runs:
                target = actual.as_strided((run.rows, run.width), (padded_k, 1), run.output)
                target.copy_(compact[cursor : cursor + run.stop - run.start].reshape(run.rows, run.width))
                cursor += run.stop - run.start
            assert torch.equal(actual, expected[first:last].to(torch.bfloat16))


class OwnedMethod(fixtures.TinyMethod):
    """Reference quantization with an actual shard statistic collective."""


def owned_specs(layer):
    """Register a reference partial producer without changing complete semantics."""
    return replace(fixtures.tiny_specs(layer), partial=owned_reference)


def owned_reference(layer, inputs, partitions, device):
    """Materialize owned values once and keep empty owners in collective order."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import weight_amax

    partition = partitions["weight"]
    values = quant_module.materialize_quant_input(
        inputs["weight"], [(partition.start, partition.stop)], layer.parameters["weight"].dtype, device
    )
    amax = weight_amax(values).reshape(1) if values.numel() else torch.zeros(1)
    torch.distributed.all_reduce(amax, op=torch.distributed.ReduceOp.MAX, group=partition.group)
    layer.module.events.append((layer.path, amax.item(), values.numel()))
    scale = partitions["weight_scale"]
    layer.module.processed = True
    layer.module.input_scale = None
    return {
        "weight": (values / 2).to(torch.int8),
        "weight_scale": torch.tensor([2.0]).narrow(0, scale.start // 4, (scale.stop - scale.start) // 4),
    }


class OwnedPipeline(nn.Module):
    """Catalog order intentionally differs from checkpoint and physical name order."""

    def __init__(self, root, events):
        """Declare small boundary layers around a split large weight."""
        from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
        from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components

        super().__init__()
        self.part = nn.ModuleDict()
        for name, shape in (("z", (2, 3)), ("a", (64, 64)), ("middle", (2, 3))):
            layer = nn.Module()
            layer.weight = nn.Parameter(torch.empty(shape), requires_grad=False)
            layer.weight.weight_loader = default_weight_loader
            layer.quant_method = OwnedMethod()
            layer.events = events
            self.part[name] = layer
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))


def owned_worker(rank, root, init_file, fail, queue):
    """Exercise real shard collectives and bounded read failure in an isolated process."""
    from datetime import timedelta

    from tests.diffusion.weight_management.fakes import make_startup_context
    from tests.helpers.distributed import configure_cpu_collective_worker
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.weight_management.errors import WriteError
    from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

    configure_cpu_collective_worker()
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=3)
    )
    quant_module.register_quantization_method(OwnedMethod, owned_specs)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    context = replace(
        make_startup_context(rank=rank, world_size=2),
        od_config=OmniDiffusionConfig(model=root, dtype=torch.float32, enforce_eager=True),
    )
    loader = UnifiedLoader(context)
    storage = None
    events: list[tuple[str, float, int]] = []
    reductions = []
    all_reduce = torch.distributed.all_reduce

    def observed_reduce(*args, **kwargs):
        """Observe actual collectives so cleanup cannot quietly add another."""
        reductions.append(True)
        return all_reduce(*args, **kwargs)

    torch.distributed.all_reduce = observed_reduce
    loader._construct = lambda: OwnedPipeline(root, events)
    try:
        model, catalog = loader.build_structure()
        names = tuple(tensor.name for tensor in catalog.entries["dit"].tensors)
        request = ShardRequest(
            (ShardUnitRequest("dit", "dit", "sharded", names),),
            {"dit": ShardComponentRequest("dit", 2, rank, "thin")},
            staging_bytes=0,
        )
        preflight = loader.preflight(catalog, SimpleNamespace(units={}, host_request=lambda: request))
        layout = build_layout(request, preflight.expected_manifest)
        object.__setattr__(layout, "_bound", True)
        storage = ShardHostStorage(layout, SysApi())
        storage.connect_writer()
        read = preflight.reader_state._read

        def observed_read(file, header, plan):
            """Keep the original source phase and cause for a failing rank."""
            if fail and rank == 0 and header.name == "a.weight":
                try:
                    raise OSError("fixture checkpoint read")
                except OSError as cause:
                    raise WriteError("rank zero read failure", phase="read_payload") from cause
            return read(file, header, plan)

        preflight.reader_state._read = observed_read

        def partition(name):
            """Use authoritative storage coordinates with the actual process group."""
            interval = storage.owned_interval(name)
            assert interval is not None
            return WritePartition(*interval, torch.distributed.group.WORLD)

        try:
            loader.write(model, storage, SimpleNamespace(target=storage.view, write_partition=partition))
            loader.finalize(model, storage)
        except WriteError as error:
            result = dict(error=str(error), phase=error.phase, cause=str(error.__cause__))
        else:
            result = dict(events=events)
        before = len(reductions)
        loader.close()
        if storage is not None:
            storage.close()
        assert len(reductions) == before
        queue.put((rank, result))
    except BaseException as error:
        queue.put((rank, dict(unexpected=repr(error))))
    finally:
        loader.close()
        if storage is not None:
            storage.close()
        clear_process_weight_backend(owner=owner)
        torch.distributed.destroy_process_group()


@pytest.mark.parallel
@pytest.mark.parametrize("fail", [False, True])
def test_partial_catalog_order_empty_owners_and_bounded_failure(tmp_path, fail):
    """All owners join ordered statistics and a local read failure leaves no live peers."""
    from tests.helpers.distributed import collective_context

    save_file(
        {
            "z.weight": torch.arange(6.0).reshape(2, 3),
            "a.weight": torch.arange(4096.0).reshape(64, 64).remainder(128),
            "middle.weight": torch.arange(6.0).reshape(2, 3) + 3,
        },
        tmp_path / "model.safetensors",
    )
    context = collective_context("cpu")
    queue = context.Queue()
    workers = [
        context.Process(target=owned_worker, args=(rank, str(tmp_path), str(tmp_path / "dist"), fail, queue))
        for rank in range(2)
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=45)
            assert worker.exitcode == 0
        results = dict(queue.get(timeout=5) for _ in workers)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        assert all(not worker.is_alive() for worker in workers)
    assert all("unexpected" not in result for result in results.values()), results
    if fail:
        assert "rank zero read failure" in results[0]["error"]
        assert results[0]["phase"] == "read_payload"
        assert results[0]["cause"] == "fixture checkpoint read"
        assert "error" in results[1]
    else:
        for result in results.values():
            assert [event[0] for event in result["events"]] == ["part.z", "part.a", "part.middle"]
            assert [event[1] for event in result["events"]] == [5.0, 127.0, 8.0]
        assert results[0]["events"][0][2] == results[0]["events"][2][2] == 0
        assert sum(event[2] for result in results.values() for event in result["events"]) == 4108


def test_strided_tp_source_reads_rectangles_without_element_indices(tmp_path, monkeypatch):
    """A row-TP source stays rectangular through compact original-dtype copying."""
    from tests.diffusion.weight_management.fakes import make_startup_context
    from vllm_omni.diffusion.model_loader.construct import WeightSource
    from vllm_omni.diffusion.weight_management.loader import reader as reader_module
    from vllm_omni.diffusion.weight_management.loader.context import StructureContext

    values = torch.arange(4101 * 48, dtype=torch.float32).reshape(4101, 48) * 0.01234567
    save_file({"weight": values}, tmp_path / "model.safetensors")
    with StructureContext() as context:
        reader = reader_module.NativeReader(make_startup_context(), context.trap)
        try:
            reader.streams = (reader.resolve("", WeightSource(str(tmp_path / "model.safetensors"))),)
            _, source = next(reader.iter_tensors())
            source = source.narrow(1, 24, 24)

            def forbidden_indices(*args):
                """Reject hidden element-index allocation for a rectangular source."""
                raise AssertionError("rectangular TP source allocated element indices")

            monkeypatch.setattr(reader_module, "_source_indices", forbidden_indices)
            for first, last in ((0, source.numel()), (1, source.numel() - 2), (20, 120), (23, 24), (24, 48)):
                actual = quant_module.materialize_quant_input(
                    [quant_module.QuantInputWrite(0, source)], [(first, last)], torch.bfloat16, torch.device("cpu")
                )
                assert torch.equal(actual, values[:, 24:].reshape(-1)[first:last].to(torch.bfloat16))
        finally:
            reader.close()
