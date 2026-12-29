# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 interleaved DLO placement and two-slot handoff on a CPU runtime."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import vllm_omni.diffusion.offloader.distributed_layerwise_backend as dlo
from tests.diffusion.offloader.helpers import DummyStream, patch_offload_runtime
from vllm_omni.diffusion.model_loader.host_weight_plan import HostWeightPlan, TensorBinding
from vllm_omni.diffusion.models.magi2.weight_loading import resident_offload_plan
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.offloader.plan_resolver import resolve_offload_plan

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _plan(count, *, striped=True, retain=True, pinned=True):
    config = SimpleNamespace(
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        dlo_resident_layers=count,
        pin_cpu_memory=pinned,
        enable_sleep_mode=False,
        dtype=torch.bfloat16,
        quantization_config=None,
        weight_transfer_config=None,
        lora_application="runtime",
        lora_path=None,
    )
    plan = OffloadPlan(
        block_attrs={"transformer": ("layers",)},
        resident_dit_paths=frozenset({"transformer"}),
        mmap_cache_bytes=2**30,
    )
    return resident_offload_plan(config, plan, retain, striped=striped)


def test_magi2_interleaving_keeps_weight_budget_and_balances_heavy_transfers():
    assert not _plan(28, striped=False).streamed_dit_indices
    assert _plan(28).streamed_dit_indices["transformer"] == (1, 4, 8, 11, 15, 19, 22, 26, 29, 33, 37, 38)
    for count in range(2, 39):
        streamed = _plan(count).streamed_dit_indices["transformer"]
        assert len(streamed) == 40 - count
        assert streamed[0] == 1 and streamed[-1] == 38
        if count < 38:
            gaps = [b - a for a, b in zip(streamed, streamed[1:-1])]
            assert sum(gaps) == 36 and min(gaps) >= 1 and max(gaps) - min(gaps) <= 1
    for kwargs in ({"retain": False}, {"striped": 1}, {"pinned": False}):
        with pytest.raises(ValueError, match="striped"):
            _plan(28, **kwargs)
    for count in (1, 39, 40):
        with pytest.raises(ValueError, match="striped"):
            _plan(count)


def _pipeline(indices, *, prefix=False):
    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    pipeline.transformer.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(8)])
    count = 8 - len(indices)
    plan = _plan(count, striped=False)
    pipeline._offload_plan = plan if prefix else replace(plan, streamed_dit_indices={"transformer": indices})
    config = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        dp_size=4,
        dlo_use_allgather=False,
        dlo_resident_layers=count,
    )
    return pipeline, config


@pytest.mark.parametrize("indices", [(1, 1), (5, 1), (True, 2), (0, 8), (-1, 3), (5,)])
def test_malformed_stream_indices_fail_before_placement(indices):
    pipeline, config = _pipeline(indices)
    with pytest.raises(ValueError, match="indices"):
        resolve_offload_plan(pipeline, config)


def _enable(tmp_path, monkeypatch, indices, *, prefix=False):
    pipeline, config = _pipeline(indices, prefix=prefix)
    layers = pipeline.transformer.layers
    (stack,) = resolve_offload_plan(pipeline, config).dits[0].stacks
    assert stack.blocks == tuple(layers)
    assert stack.streaming == tuple(layers[i] for i in indices)
    assert stack.resident == tuple(layer for i, layer in enumerate(layers) if i not in indices)
    patch_offload_runtime(monkeypatch, dlo.current_omni_platform, synchronize=True)
    monkeypatch.setattr(dlo.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(dlo, "_configure_pinned_host_allocator", lambda: None)
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    path = str(tmp_path / "layers.safetensors")
    banks = {
        f"transformer.layers.{i}.weight": torch.arange(16, dtype=torch.float32).reshape(8, 2) + 16 * i
        for i in range(len(layers))
    }
    save_file(banks, path)
    bindings = {name: TensorBinding(name, path, lambda bank: bank[2:4]) for name in banks}
    backend = dlo.DistributedLayerwiseOffloadBackend(
        config, torch.device("cpu"), HostWeightPlan("checkpoint_mmap", bindings, frozenset({"transformer."}))
    )
    backend.enable(pipeline)
    assert backend._resident_blocks == list(stack.resident)
    (hooks,) = backend._all_hook_groups
    assert tuple(hook.next_block for hook in hooks) == stack.streaming
    assert all(hook.cpu_shards and hook._wait_on_consumer is not prefix for hook in hooks)
    return pipeline, backend, [bank[2:4] for bank in banks.values()]


@pytest.mark.parametrize("indices", [(1, 4, 6), (1, 3, 5, 7)])
@torch.no_grad()
def test_consumer_wait_across_steps_skips_and_abort(tmp_path, monkeypatch, indices):
    pipeline, backend, expected = _enable(tmp_path, monkeypatch, indices)
    layers = pipeline.transformer.layers
    (hooks,) = backend._all_hook_groups
    producers = dict(zip(indices, hooks, strict=True))
    waited: list[object] = []
    stream = DummyStream()
    monkeypatch.setattr(stream, "wait_event", waited.append)
    monkeypatch.setattr(dlo.current_omni_platform, "current_stream", lambda: stream)
    slots = []
    for skip in (None, None, indices[1], None):
        backend.load_resident_layers()
        for i, layer in enumerate(layers):
            if i == skip:
                continue
            waited.clear()
            out = layer(torch.eye(2))
            assert torch.equal(out, expected[i].T)
            if i not in producers:
                assert not waited
                continue
            producer = producers[i]
            slot = producer._prefetched_slot
            assert waited == [producer.ready_events[slot]]
            if i == indices[0]:
                slots.append(slot)
        backend.offload_resident_layers()
    assert (slots[0] != slots[1]) == bool(len(indices) % 2)

    producer = hooks[0]
    bind = producer._bind_next_block

    def fail_bind(buffers):
        bind(buffers)
        producer.next_block.weight.zero_()
        raise RuntimeError("interrupted rebind")

    backend.load_resident_layers()
    with monkeypatch.context() as fault:
        fault.setattr(producer, "_bind_next_block", fail_bind)
        with pytest.raises(RuntimeError, match="interrupted rebind"):
            for layer in layers:
                layer(torch.eye(2))
    backend.offload_resident_layers()
    backend.load_resident_layers()
    for layer, weight in zip(layers, expected, strict=True):
        assert torch.equal(layer(torch.eye(2)), weight.T)
    backend.disable()
    for layer, weight in zip(layers, expected, strict=True):
        assert torch.equal(layer.weight, weight)


def test_default_prefix_waits_in_producer_post_forward(tmp_path, monkeypatch):
    pipeline, backend, _ = _enable(tmp_path, monkeypatch, (5, 6, 7), prefix=True)
    backend.load_resident_layers()
    waited: list[object] = []
    stream = DummyStream()
    monkeypatch.setattr(stream, "wait_event", waited.append)
    monkeypatch.setattr(dlo.current_omni_platform, "current_stream", lambda: stream)
    pipeline.transformer.layers[5](torch.eye(2))
    first, second, _ = backend._all_hook_groups[0]
    assert waited == [hook.ready_events[hook._prefetched_slot] for hook in (first, second)]
    backend.shutdown()
