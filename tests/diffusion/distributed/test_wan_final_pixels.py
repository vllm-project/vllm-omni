# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for the Wan decoder's final pixel gather; device gates are separate."""

import gc
import sys
import weakref
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.distributed import in_flight
from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
from vllm_omni.diffusion.distributed.autoencoders.wan_final_pixels import (
    FinalPixelGather,
    current_final_pixel_gather,
    final_pixel_gather_context,
    gather_final_pixels,
    planar_uint8_pixels,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_LINGBOT_PACKAGE = "vllm_omni.diffusion.models.lingbot_world"


class _AllGather:
    """Fill every receive buffer from the group's shards, in rank order."""

    def __init__(self, shards):
        self.shards = shards
        self.groups = []

    def __call__(self, received, local, group=None):
        self.groups.append(group)
        for out, shard in zip(received, self.shards, strict=True):
            out.copy_(shard)


class _FailingAllGather:
    def __init__(self, error):
        self.error = error
        self.groups = []
        self.submitted = []

    def __call__(self, received, local, group=None):
        self.groups.append(group)
        self.submitted.extend(weakref.ref(value) for value in (local, *received))
        raise self.error


class _Work:
    def __init__(self, log, error=None):
        self.log = log
        self.error = error

    def wait(self):
        self.log.append("wait")
        if self.error is not None:
            raise self.error


class _PointToPoint:
    """Record submitted operations; a receive is filled from its peer's shard."""

    def __init__(self, shards=None, error=None):
        self.shards = shards
        self.error = error
        self.log = []
        self.operations = []
        self.buffers = []
        self.sent = []

    def global_rank(self, group, rank):
        return rank + 10

    def op(self, fn, tensor, peer, group):
        self.operations.append((fn, peer, group))
        self.buffers.append(weakref.ref(tensor))
        if fn is torch.distributed.isend:
            self.sent.append((tensor.dtype, tensor.is_contiguous(), tensor.clone()))
        if fn is torch.distributed.irecv:
            self.log.append(peer)
            if self.shards is not None:
                tensor.copy_(planar_uint8_pixels(self.shards[peer - 10]))
        return self.operations[-1]

    def batch(self, ops):
        return [_Work(self.log, self.error) for _ in ops]

    def install(self, monkeypatch):
        monkeypatch.setattr(torch.distributed, "get_global_rank", self.global_rank)
        monkeypatch.setattr(torch.distributed, "P2POp", self.op)
        monkeypatch.setattr(torch.distributed, "batch_isend_irecv", self.batch)


class _PlainDecoder(torch.nn.Module):
    """A decoder with nothing to patch, so the install only wraps ``forward``."""

    def forward(self, x, feat_cache=None, feat_idx=None, first_chunk=False):
        return x


class _LocalShard:
    """Stand in for the latent split: the input already is this rank's shard."""

    def __init__(self, expected_extent):
        self.expected_extent = expected_extent

    def __call__(self, x, *, upsample_count, split_dim, group):
        return x, self.expected_extent


class _RankWorld:
    def __init__(self, rank, world_size):
        self.value = (rank, world_size)

    def __call__(self, group):
        return self.value


def _installed_decoder(monkeypatch, *, rank, world_size, expected_extent, dst):
    group = object()
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", _RankWorld(rank, world_size))
    monkeypatch.setattr(wan_spatial_shard, "split_for_parallel_decode", _LocalShard(expected_extent))
    vae = SimpleNamespace(decoder=_PlainDecoder())
    wan_spatial_shard.install_wan_spatial_shard_decode(vae, group, split_dim="width", dst=dst)
    return vae.decoder, group


def _float_shards(world_size):
    return [torch.linspace(-2, 2, 36).reshape(1, 3, 2, 3, 2) + rank / 32 for rank in range(world_size)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("split_dim,video_dim,pixel_dim", [("width", 4, 3), ("height", 3, 2)])
def test_allgather_preserves_source_order_and_trim(monkeypatch, dtype, split_dim, video_dim, pixel_dim):
    shape = (1, 3, 2, 3, 2) if split_dim == "width" else (1, 3, 2, 2, 3)
    shards = [torch.linspace(-2, 2, 36).reshape(shape).to(dtype) + rank / 32 for rank in range(8)]
    snapshots = [value.clone() for value in shards]
    reference = planar_uint8_pixels(torch.cat(shards, dim=video_dim)).narrow(pixel_dim, 0, 14)
    monkeypatch.setattr(torch.distributed, "all_gather", _AllGather([planar_uint8_pixels(shard) for shard in shards]))
    for rank in range(8):
        gather = FinalPixelGather("root_uint8_allgather", object(), rank, 8)
        out = gather_final_pixels(shards[rank], gather=gather, split_dim=split_dim, expected_extent=14)
        assert torch.equal(out, reference) if rank == 0 else out.numel() == 0
    assert all(torch.equal(value, old) for value, old in zip(shards, snapshots, strict=True))


def test_root_batch_receive_order_and_wait(monkeypatch):
    shards = [torch.full((1, 3, 2, 3, 2), rank / 8, dtype=torch.bfloat16) for rank in range(8)]
    transport = _PointToPoint(shards)
    transport.install(monkeypatch)
    gather = FinalPixelGather("root_uint8_p2p", object(), 0, 8)
    out = gather_final_pixels(shards[0], gather=gather, split_dim="width", expected_extent=16)
    assert transport.log == list(range(11, 18)) + ["wait"] * 7
    assert all(fn is torch.distributed.irecv and group is gather.group for fn, _, group in transport.operations)
    assert torch.equal(out, planar_uint8_pixels(torch.cat(shards, dim=4)))


def test_nonprimary_batch_sends_only_to_group_primary(monkeypatch):
    shard = torch.full((1, 3, 2, 3, 2), 0.25, dtype=torch.bfloat16)
    old = shard.clone()
    transport = _PointToPoint()
    transport.install(monkeypatch)
    gather = FinalPixelGather("root_uint8_p2p", object(), 5, 8)
    out = gather_final_pixels(shard, gather=gather, split_dim="width", expected_extent=16)
    assert out.numel() == 0
    assert transport.operations == [(torch.distributed.isend, 10, gather.group)]
    assert len(transport.sent) == 1
    sent_dtype, sent_contiguous, sent_values = transport.sent[0]
    assert sent_dtype == torch.uint8 and sent_contiguous
    assert torch.equal(sent_values, planar_uint8_pixels(shard))
    assert transport.log == ["wait"]
    assert torch.equal(shard, old)


def test_collective_failure_retains_owners_and_propagates_original_error(monkeypatch):
    """The owner quarantine, not the exception traceback, keeps source/send/receive storage alive after unwinding."""
    quarantine: list[tuple[object, ...]] = []
    monkeypatch.setattr(in_flight, "_QUARANTINE", quarantine)
    source = torch.zeros(1, 3, 2, 2, 2)
    references = [weakref.ref(source)]
    error = RuntimeError("injected pixel collective failure")
    collective = _FailingAllGather(error)
    monkeypatch.setattr(torch.distributed, "all_gather", collective)
    gather = FinalPixelGather("root_uint8_allgather", object(), 0, 8)
    with pytest.raises(RuntimeError) as observed:
        gather_final_pixels(source, gather=gather, split_dim="width", expected_extent=16)
    assert observed.value is error and collective.groups == [gather.group]
    assert len(quarantine) == 1 and len(collective.submitted) == 9
    references.extend(collective.submitted)
    error.__traceback__ = None
    del observed, source
    gc.collect()
    assert all(reference() is not None for reference in references)
    quarantine.clear()
    gc.collect()
    assert all(reference() is None for reference in references)


def test_failed_wait_retains_every_submitted_receive_buffer(monkeypatch):
    """Only the first wait runs, so the other six receives are still in flight when the call unwinds."""
    quarantine: list[tuple[object, ...]] = []
    monkeypatch.setattr(in_flight, "_QUARANTINE", quarantine)
    error = RuntimeError("injected wait failure after submission")
    transport = _PointToPoint(error=error)
    transport.install(monkeypatch)
    source = torch.zeros(1, 3, 2, 2, 2)
    references = [weakref.ref(source)]
    gather = FinalPixelGather("root_uint8_p2p", object(), 0, 8)
    with pytest.raises(RuntimeError) as observed:
        gather_final_pixels(source, gather=gather, split_dim="width", expected_extent=16)
    assert observed.value is error and len(transport.buffers) == 7
    assert transport.log.count("wait") == 1 and len(quarantine) == 1
    references.extend(transport.buffers)
    error.__traceback__ = None
    del observed, source
    gc.collect()
    assert all(reference() is not None for reference in references)
    quarantine.clear()
    gc.collect()
    assert all(reference() is None for reference in references)


def test_invalid_shard_is_rejected_before_any_collective(monkeypatch):
    quarantine: list[tuple[object, ...]] = []
    monkeypatch.setattr(in_flight, "_QUARANTINE", quarantine)
    collective = _AllGather([])
    monkeypatch.setattr(torch.distributed, "all_gather", collective)
    gather = FinalPixelGather("root_uint8_allgather", object(), 0, 8)
    with pytest.raises(ValueError, match="floating"):
        gather_final_pixels(torch.zeros(1, 4, 2, 2, 2), gather=gather, split_dim="width", expected_extent=16)
    with pytest.raises(ValueError, match="dtype/extent"):
        gather_final_pixels(torch.zeros(1, 3, 2, 2, 2), gather=gather, split_dim="width", expected_extent=None)
    with pytest.raises(ValueError, match="spatial split"):
        gather_final_pixels(torch.zeros(1, 3, 2, 2, 2), gather=gather, split_dim="depth", expected_extent=16)
    assert collective.groups == [] and quarantine == []


def test_exhaustive_bf16_pixel_rounding():
    source = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(1, 1, 1, 256, 256)
    source = source.expand(1, 3, 1, 256, 256).clone()
    expected = source.clamp(-1, 1)
    expected = ((expected[0] / 2 + 0.5).clamp(0, 1).float() * 255).round().to(torch.uint8)
    assert torch.equal(expected, planar_uint8_pixels(source))


@pytest.mark.parametrize("world_size", [2, 3, 8])
def test_gather_is_not_tied_to_one_group_size(world_size):
    for rank in range(world_size):
        gather = FinalPixelGather("root_float", object(), rank, world_size)
        assert gather.produce_output is (rank == 0) and not gather.planar_uint8
    assert FinalPixelGather("root_uint8_p2p", object(), 0, world_size).planar_uint8


@pytest.mark.parametrize("mode, rank, world_size", [("native", 0, 8), ("root", 0, 8), ("root_float", 0, 1)])
def test_gather_rejects_unknown_mode_and_single_rank_group(mode, rank, world_size):
    with pytest.raises(ValueError, match="Final pixel gather"):
        FinalPixelGather(mode, object(), rank, world_size)


@pytest.mark.parametrize("rank", [-1, 8])
def test_gather_rejects_rank_outside_group(rank):
    with pytest.raises(ValueError, match="rank inside a multi-rank group"):
        FinalPixelGather("root_float", object(), rank, 8)


def test_context_resets_after_failure_and_rejects_nesting():
    gather = FinalPixelGather("root_float", object(), 0, 2)
    with pytest.raises(RuntimeError, match="controlled"):
        with final_pixel_gather_context(gather):
            assert current_final_pixel_gather() is gather
            with pytest.raises(RuntimeError, match="Nested pixel-output"):
                with final_pixel_gather_context(gather):
                    pytest.fail("a nested gather must not start")
            assert current_final_pixel_gather() is gather
            raise RuntimeError("controlled")
    assert current_final_pixel_gather() is None


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("dst", [0, None])
def test_decoder_without_gather_option_keeps_installed_float_assembly(monkeypatch, rank, dst):
    """A Wan decode that never opts in is unchanged and needs no model package."""
    for helper in ("pixel_output", "failure", "pixels"):
        monkeypatch.setitem(sys.modules, f"{_LINGBOT_PACKAGE}.{helper}", None)
    shards = _float_shards(2)
    collective = _AllGather(shards)
    monkeypatch.setattr(torch.distributed, "all_gather", collective)
    decoder, group = _installed_decoder(monkeypatch, rank=rank, world_size=2, expected_extent=3, dst=dst)
    assert current_final_pixel_gather() is None

    out = decoder(shards[rank])

    assert collective.groups == [group]
    if dst is None or rank == dst:
        assert out.dtype == torch.float32
        assert torch.equal(out, torch.cat(shards, dim=4)[..., :3])
    else:
        assert out.numel() == 0


@pytest.mark.parametrize("rank", [0, 1])
def test_decoder_root_float_gather_assembles_on_group_root_only(monkeypatch, rank):
    """The decoder is installed to keep the frame on every rank, and the option narrows it to rank zero."""
    shards = _float_shards(2)
    collective = _AllGather(shards)
    monkeypatch.setattr(torch.distributed, "all_gather", collective)
    decoder, group = _installed_decoder(monkeypatch, rank=rank, world_size=2, expected_extent=4, dst=None)

    with final_pixel_gather_context(FinalPixelGather("root_float", group, rank, 2)):
        out = decoder(shards[rank])

    assert collective.groups == [group]
    if rank == 0:
        assert torch.equal(out, torch.cat(shards, dim=4))
    else:
        assert out.numel() == 0
    assert current_final_pixel_gather() is None


@pytest.mark.parametrize("rank", [0, 5])
def test_decoder_uint8_gather_returns_trimmed_planar_bytes_on_group_root(monkeypatch, rank):
    for helper in ("pixel_output", "failure", "pixels"):
        monkeypatch.setitem(sys.modules, f"{_LINGBOT_PACKAGE}.{helper}", None)
    shards = _float_shards(8)
    collective = _AllGather([planar_uint8_pixels(shard) for shard in shards])
    monkeypatch.setattr(torch.distributed, "all_gather", collective)
    decoder, group = _installed_decoder(monkeypatch, rank=rank, world_size=8, expected_extent=14, dst=None)

    with final_pixel_gather_context(FinalPixelGather("root_uint8_allgather", group, rank, 8)):
        out = decoder(shards[rank])

    assert collective.groups == [group]
    if rank == 0:
        assert out.dtype == torch.uint8 and out.shape == (3, 2, 3, 14)
        assert torch.equal(out, planar_uint8_pixels(torch.cat(shards, dim=4)).narrow(3, 0, 14))
    else:
        assert out.numel() == 0


@pytest.mark.parametrize("mismatch", ["group", "rank", "world_size"])
def test_decoder_rejects_gather_for_another_group_before_communication(monkeypatch, mismatch):
    shards = _float_shards(2)
    collective = _AllGather(shards)
    monkeypatch.setattr(torch.distributed, "all_gather", collective)
    decoder, group = _installed_decoder(monkeypatch, rank=0, world_size=2, expected_extent=4, dst=None)
    gather = {
        "group": FinalPixelGather("root_uint8_allgather", object(), 0, 2),
        "rank": FinalPixelGather("root_uint8_allgather", group, 1, 2),
        "world_size": FinalPixelGather("root_uint8_allgather", group, 0, 4),
    }[mismatch]

    with final_pixel_gather_context(gather):
        with pytest.raises(RuntimeError, match="owner/group changed"):
            decoder(shards[0])

    assert collective.groups == []
