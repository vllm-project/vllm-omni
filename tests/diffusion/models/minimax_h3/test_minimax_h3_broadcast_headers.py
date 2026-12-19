# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for OmniPlatform.supports_device_int_header_broadcast in MiniMaxH3Pipeline."""

import time
from dataclasses import dataclass, field
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass
class _FakeGroupCoordinator:
    """Typed stand-in for GroupCoordinator fields read by broadcast helpers."""

    device_group: object
    cpu_group: object = None
    world_size: int = 2
    ranks: list[int] = field(default_factory=lambda: [0, 1])
    rank_in_group: int = 0


def _set_device_int_header_broadcast(monkeypatch: pytest.MonkeyPatch, supported: bool) -> None:
    monkeypatch.setattr(module.current_omni_platform, "supports_device_int_header_broadcast", lambda: supported)


def _make_pipeline(encoder_group: _FakeGroupCoordinator) -> module.MiniMaxH3Pipeline:
    pipeline = object.__new__(module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.text_encoder_group = encoder_group
    return pipeline


def test_platform_supports_device_int_header_broadcast_by_default():
    assert OmniPlatform.supports_device_int_header_broadcast() is True


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("with_cpu_group", [True, False])
def test_broadcast_tensor_header_routing_and_payload_group(monkeypatch, supported, with_cpu_group):
    _set_device_int_header_broadcast(monkeypatch, supported)
    device_group, cpu_group = object(), (object() if with_cpu_group else None)
    world = _FakeGroupCoordinator(device_group=device_group, cpu_group=cpu_group)
    monkeypatch.setattr(module, "get_world_group", lambda: world)
    monkeypatch.setattr(module, "_dit_rank_world", lambda: (device_group, 0, 2))
    calls: list[tuple] = []
    monkeypatch.setattr(
        module.dist,
        "broadcast",
        lambda t, src=0, group=None: calls.append((group, src, t.device.type, tuple(t.shape), t.dtype, t.tolist())),
    )

    source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    out = module._broadcast_tensor(source, dtype=torch.float32, device=torch.device("cpu"))
    hdr = cpu_group if (not supported and with_cpu_group) else device_group
    assert calls[0] == (hdr, 0, "cpu", (5,), torch.long, [2, 2, 3, 0, 0])
    assert calls[1][:5] == (device_group, 0, "cpu", (2, 3), torch.float32)
    assert torch.equal(out, source)


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("with_cpu_group", [True, False])
def test_distribute_encode_inputs_header_routing_and_payload_groups(monkeypatch, supported, with_cpu_group):
    _set_device_int_header_broadcast(monkeypatch, supported)
    device_group, cpu_group = object(), (object() if with_cpu_group else None)
    enc = _FakeGroupCoordinator(
        world_size=2,
        ranks=[2, 3],
        rank_in_group=0,
        device_group=device_group,
        cpu_group=cpu_group,
    )
    pipeline = _make_pipeline(enc)
    calls: list[tuple] = []
    monkeypatch.setattr(
        module.dist,
        "broadcast",
        lambda t, src=0, group=None: calls.append((group, src, t.device.type, tuple(t.shape), t.dtype)),
    )

    ids = torch.tensor([10, 20, 30], dtype=torch.long)
    vision_kwargs = {
        "pixel_values": torch.ones(2, 4, dtype=torch.bfloat16),
        "video_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
    }
    assert torch.equal(pipeline._distribute_encode_inputs(ids, vision_kwargs), ids)
    hdr = cpu_group if (not supported and with_cpu_group) else device_group
    assert calls == [
        (hdr, 2, "cpu", (4,), torch.long),
        (hdr, 2, "cpu", (8,), torch.long),
        (device_group, 2, "cpu", (3,), torch.long),
        (hdr, 2, "cpu", (8,), torch.long),
        (device_group, 2, "cpu", (2, 4), torch.bfloat16),
        (hdr, 2, "cpu", (8,), torch.long),
        (device_group, 2, "cpu", (1, 3), torch.long),
    ]


def test_broadcast_shape_and_rank0_validation(monkeypatch):
    _set_device_int_header_broadcast(monkeypatch, False)
    device_group, dev = object(), torch.device("cpu")
    monkeypatch.setattr(module, "_dit_rank_world", lambda: (device_group, 0, 2))
    monkeypatch.setattr(
        module,
        "get_world_group",
        lambda: _FakeGroupCoordinator(device_group=device_group, cpu_group=None),
    )
    with pytest.raises(ValueError, match="rank 0 must provide a tensor"):
        module._broadcast_tensor(None, dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="at most 4 dimensions"):
        module._broadcast_tensor(torch.zeros(1, 1, 1, 1, 1), dtype=torch.float32, device=dev)

    pipeline = _make_pipeline(
        _FakeGroupCoordinator(world_size=2, ranks=[0, 1], rank_in_group=0, device_group=device_group)
    )
    with pytest.raises(ValueError, match="encoder rank 0 must provide a tensor"):
        pipeline._encoder_group_broadcast_tensor(None, dtype=torch.long, device=dev)
    with pytest.raises(RuntimeError, match="at most 7 dimensions"):
        pipeline._encoder_group_broadcast_tensor(torch.zeros(1, 1, 1, 1, 1, 1, 1, 1), dtype=torch.long, device=dev)


def test_dit_world_cpu_group_returns_none_when_world_uninitialized(monkeypatch):
    def _uninitialized_world():
        raise AssertionError("world group is not initialized")

    monkeypatch.setattr(module, "get_world_group", _uninitialized_world)
    assert module._dit_world_cpu_group(None) is None


@pytest.mark.parametrize("rank", [0, 1])
def test_broadcast_header_explicit_cpu_device_under_meta_default(monkeypatch, rank):
    _set_device_int_header_broadcast(monkeypatch, False)
    device_group, cpu_group = object(), object()
    world = _FakeGroupCoordinator(device_group=device_group, cpu_group=cpu_group)
    monkeypatch.setattr(module, "get_world_group", lambda: world)
    monkeypatch.setattr(module, "_dit_rank_world", lambda: (device_group, rank, 2))
    calls: list[tuple[object, int, torch.device, tuple[int, ...], torch.dtype]] = []

    def fake_broadcast(tensor, src=0, group=None):
        calls.append((group, src, tensor.device, tuple(tensor.shape), tensor.dtype))
        if group is cpu_group:
            assert tensor.device == torch.device("cpu")
            if rank != 0:
                tensor.copy_(torch.tensor([2, 2, 3, 0, 0], dtype=torch.long, device=torch.device("cpu")))

    monkeypatch.setattr(module.dist, "broadcast", fake_broadcast)

    with torch.device("meta"):
        source = torch.empty(2, 3, dtype=torch.float32) if rank == 0 else None
        out = module._broadcast_tensor(source, dtype=torch.float32, device=torch.device("meta"))

    assert calls == [
        (cpu_group, 0, torch.device("cpu"), (5,), torch.long),
        (device_group, 0, torch.device("meta"), (2, 3), torch.float32),
    ]
    assert out.device == torch.device("meta")
    assert tuple(out.shape) == (2, 3)


def _gloo_headers_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    shared_cpu_pg = dist.new_group([0, 1], backend="gloo")
    try:
        device_pg, dev = dist.group.WORLD, torch.device("cpu")
        orig_supports = module.current_omni_platform.supports_device_int_header_broadcast
        orig_get_world = module.get_world_group
        orig_rank_world = module._dit_rank_world
        orig_broadcast = dist.broadcast
        groups: list[object] = []
        active_cpu_pg: object = None

        def spy_broadcast(tensor, src=0, group=None, **kwargs):
            groups.append(group)
            return orig_broadcast(tensor, src=src, group=group, **kwargs)

        def _world_group() -> _FakeGroupCoordinator:
            return _FakeGroupCoordinator(device_group=device_pg, cpu_group=active_cpu_pg)

        platform = module.current_omni_platform
        platform.supports_device_int_header_broadcast = lambda: False  # type: ignore[method-assign]
        module.get_world_group = _world_group  # type: ignore[assignment]
        module._dit_rank_world = lambda: (device_pg, rank, 2)
        module.dist.broadcast = spy_broadcast
        try:
            for with_cpu_group in (True, False):
                groups.clear()
                active_cpu_pg = shared_cpu_pg if with_cpu_group else None
                expected_2d = torch.arange(6, dtype=torch.float32).reshape(2, 3)
                assert torch.equal(
                    module._broadcast_tensor(expected_2d if rank == 0 else None, dtype=torch.float32, device=dev),
                    expected_2d,
                )
                expected_0d = torch.tensor(42.0, dtype=torch.float32)
                assert torch.equal(
                    module._broadcast_tensor(expected_0d if rank == 0 else None, dtype=torch.float32, device=dev),
                    expected_0d,
                )

                enc = _FakeGroupCoordinator(
                    world_size=2,
                    ranks=[0, 1],
                    rank_in_group=rank,
                    device_group=device_pg,
                    cpu_group=active_cpu_pg,
                )
                pipeline = _make_pipeline(enc)
                expected_ids = torch.tensor([7, 8, 9, 10], dtype=torch.long)
                expected_pixels = torch.arange(12, dtype=torch.float32).reshape(3, 4).to(torch.bfloat16)
                expected_grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
                vision_kwargs = {"pixel_values": expected_pixels, "image_grid_thw": expected_grid} if rank == 0 else {}
                got_ids = pipeline._distribute_encode_inputs(expected_ids if rank == 0 else None, vision_kwargs)
                assert torch.equal(got_ids, expected_ids)
                assert set(vision_kwargs) == {"pixel_values", "image_grid_thw"}
                assert torch.equal(vision_kwargs["pixel_values"], expected_pixels)
                assert torch.equal(vision_kwargs["image_grid_thw"], expected_grid)

                hdr = shared_cpu_pg if with_cpu_group else device_pg
                assert groups == [
                    hdr,
                    device_pg,
                    hdr,
                    device_pg,
                    hdr,
                    hdr,
                    device_pg,
                    hdr,
                    device_pg,
                    hdr,
                    device_pg,
                ]
                dist.barrier()
        finally:
            module.dist.broadcast = orig_broadcast
            module._dit_rank_world = orig_rank_world
            module.get_world_group = orig_get_world
            platform.supports_device_int_header_broadcast = orig_supports  # type: ignore[method-assign]
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_host_broadcast_headers(tmp_path):
    context = mp.spawn(_gloo_headers_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("2-rank gloo broadcast header test timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
