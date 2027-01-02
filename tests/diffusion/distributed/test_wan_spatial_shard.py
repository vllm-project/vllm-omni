# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import get_open_port
from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    DistributedAutoencoderKLWan,
)
from vllm_omni.platforms import current_omni_platform

# CPU unit tests are marked core_model + cpu. The full-model tests exercise
# spatially sharded decode across two GPUs.


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_for_parallel_decode_pads_uneven_height():
    x = torch.arange(1 * 1 * 1 * 5 * 2, dtype=torch.float32).reshape(1, 1, 1, 5, 2)

    local, expected_height = wan_spatial_shard.split_for_parallel_decode(
        x,
        upsample_count=2,
        rank=2,
        world_size=3,
    )

    assert expected_height == 20
    assert local.shape == (1, 1, 1, 2, 2)
    assert torch.equal(local[..., 0, :], x[..., 4, :])
    assert torch.equal(local[..., 1, :], torch.zeros_like(local[..., 1, :]))


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_for_parallel_decode_pads_uneven_width():
    x = torch.arange(1 * 1 * 1 * 2 * 5, dtype=torch.float32).reshape(1, 1, 1, 2, 5)

    local, expected_width = wan_spatial_shard.split_for_parallel_decode(
        x,
        upsample_count=2,
        split_dim="width",
        rank=2,
        world_size=3,
    )

    assert expected_width == 20
    assert local.shape == (1, 1, 1, 2, 2)
    assert torch.equal(local[..., :, 0], x[..., :, 4])
    assert torch.equal(local[..., :, 1], torch.zeros_like(local[..., :, 1]))


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_for_parallel_decode_rejects_invalid_split_dim():
    x = torch.zeros((1, 1, 1, 4, 4), dtype=torch.float32)

    with pytest.raises(ValueError, match="split_dim"):
        wan_spatial_shard.split_for_parallel_decode(
            x,
            upsample_count=1,
            split_dim="depth",
            rank=0,
            world_size=2,
        )


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_for_parallel_decode_rejects_zero_world_size():
    x = torch.zeros((1, 1, 1, 4, 4), dtype=torch.float32)

    with pytest.raises(ValueError, match="world_size"):
        wan_spatial_shard.split_for_parallel_decode(
            x,
            upsample_count=1,
            rank=0,
            world_size=0,
        )


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_for_parallel_decode_rejects_rank_out_of_range():
    x = torch.zeros((1, 1, 1, 4, 4), dtype=torch.float32)

    with pytest.raises(ValueError, match="rank"):
        wan_spatial_shard.split_for_parallel_decode(
            x,
            upsample_count=1,
            rank=3,
            world_size=3,
        )


@pytest.mark.core_model
@pytest.mark.cpu
def test_gather_and_trim_height(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, 3))

    def fake_all_gather(gathered, x, group=None):
        for idx, output in enumerate(gathered):
            output.copy_(x + idx)

    monkeypatch.setattr(wan_spatial_shard.dist, "all_gather", fake_all_gather)

    x = torch.zeros((1, 1, 1, 2, 1), dtype=torch.float32)
    out = wan_spatial_shard.gather_and_trim_extent(x, expected_extent=5, split_dim="height", group=object())

    assert out.shape == (1, 1, 1, 5, 1)
    assert torch.equal(out.flatten(), torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0]))


@pytest.mark.core_model
@pytest.mark.cpu
def test_gather_and_trim_width(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, 3))

    def fake_all_gather(gathered, x, group=None):
        for idx, output in enumerate(gathered):
            output.copy_(x + idx)

    monkeypatch.setattr(wan_spatial_shard.dist, "all_gather", fake_all_gather)

    x = torch.zeros((1, 1, 1, 1, 2), dtype=torch.float32)
    out = wan_spatial_shard.gather_and_trim_extent(x, expected_extent=5, split_dim="width", group=object())

    assert out.shape == (1, 1, 1, 1, 5)
    assert torch.equal(out.flatten(), torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0]))


@pytest.mark.core_model
@pytest.mark.cpu
def test_gather_and_trim_rank0_only_assembles_on_rank0(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, 3))

    def fake_all_gather(gathered, x, group=None):
        for idx, output in enumerate(gathered):
            output.copy_(x + idx)

    monkeypatch.setattr(wan_spatial_shard.dist, "all_gather", fake_all_gather)

    x = torch.zeros((1, 1, 1, 2, 1), dtype=torch.float32)
    out = wan_spatial_shard.gather_and_trim_extent(x, expected_extent=5, split_dim="height", group=object(), dst=0)

    assert out.shape == (1, 1, 1, 5, 1)
    assert torch.equal(out.flatten(), torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0]))


@pytest.mark.core_model
@pytest.mark.cpu
def test_gather_and_trim_rank0_only_returns_empty_on_non_zero_rank(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (1, 3))

    gathered_sizes = []

    def fake_all_gather(gathered, x, group=None):
        # Every rank must still take part in the collective even when it discards the result.
        gathered_sizes.append(len(gathered))
        for output in gathered:
            output.copy_(x)

    monkeypatch.setattr(wan_spatial_shard.dist, "all_gather", fake_all_gather)

    x = torch.ones((1, 1, 1, 2, 1), dtype=torch.float32)
    out = wan_spatial_shard.gather_and_trim_extent(x, expected_extent=5, split_dim="height", group=object(), dst=0)

    assert gathered_sizes == [3]
    assert out.numel() == 0


@pytest.mark.core_model
@pytest.mark.cpu
def test_reshard_from_trimmed_height_pads_invalid_rows(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (2, 3))

    x = torch.arange(5, dtype=torch.float32).reshape(1, 1, 1, 5, 1)
    token = wan_spatial_shard._SPATIAL_SHARD_CONTEXT.set(
        wan_spatial_shard.SpatialShardContext(
            input_extent=5,
            local_input_extent=2,
            split_dim="height",
            rank=2,
            world_size=3,
        )
    )
    try:
        out = wan_spatial_shard.reshard_from_trimmed_extent(
            x,
            local_extent=2,
            split_dim="height",
            group=object(),
        )
    finally:
        wan_spatial_shard._SPATIAL_SHARD_CONTEXT.reset(token)

    assert out.shape == (1, 1, 1, 2, 1)
    assert torch.equal(out.flatten(), torch.tensor([4.0, 0.0]))


@pytest.mark.core_model
@pytest.mark.cpu
def test_reshard_from_trimmed_width_pads_invalid_columns(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (2, 3))

    x = torch.arange(5, dtype=torch.float32).reshape(1, 1, 1, 1, 5)
    token = wan_spatial_shard._SPATIAL_SHARD_CONTEXT.set(
        wan_spatial_shard.SpatialShardContext(
            input_extent=5,
            local_input_extent=2,
            split_dim="width",
            rank=2,
            world_size=3,
        )
    )
    try:
        out = wan_spatial_shard.reshard_from_trimmed_extent(
            x,
            local_extent=2,
            split_dim="width",
            group=object(),
        )
    finally:
        wan_spatial_shard._SPATIAL_SHARD_CONTEXT.reset(token)

    assert out.shape == (1, 1, 1, 1, 2)
    assert torch.equal(out.flatten(), torch.tensor([4.0, 0.0]))


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("split_dim", ["height", "width"])
@pytest.mark.parametrize(
    ("full_extent", "world_size"),
    [
        pytest.param(5, 4, id="four-ranks-empty-tail"),
        pytest.param(20, 8, id="production-eight-ranks-empty-tail"),
        pytest.param(39, 2, id="two-ranks-partial-tail"),
    ],
)
def test_reshard_from_trimmed_extent_clamps_and_reconstructs(
    monkeypatch: pytest.MonkeyPatch,
    split_dim: str,
    full_extent: int,
    world_size: int,
):
    local_extent = (full_extent + world_size - 1) // world_size
    shape = (1, 1, 1, full_extent, 1) if split_dim == "height" else (1, 1, 1, 1, full_extent)
    x = torch.arange(full_extent, dtype=torch.float32).reshape(shape)
    outputs = []

    for rank in range(world_size):
        monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group, rank=rank: (rank, world_size))
        token = wan_spatial_shard._SPATIAL_SHARD_CONTEXT.set(
            wan_spatial_shard.SpatialShardContext(
                input_extent=full_extent,
                local_input_extent=local_extent,
                split_dim=split_dim,
                rank=rank,
                world_size=world_size,
            )
        )
        try:
            out = wan_spatial_shard.reshard_from_trimmed_extent(
                x,
                local_extent=local_extent,
                split_dim=split_dim,
                group=object(),
            )
        finally:
            wan_spatial_shard._SPATIAL_SHARD_CONTEXT.reset(token)

        start = rank * local_extent
        valid_extent = min(local_extent, max(0, full_extent - start))
        expected = torch.zeros(local_extent, dtype=torch.float32)
        if valid_extent:
            expected[:valid_extent] = torch.arange(start, start + valid_extent, dtype=torch.float32)
        assert out.shape[_spatial_dim_for_test(split_dim)] == local_extent
        assert torch.equal(out.flatten(), expected)
        outputs.append(out)

    reconstructed = torch.cat(outputs, dim=_spatial_dim_for_test(split_dim))
    reconstructed = reconstructed.narrow(_spatial_dim_for_test(split_dim), 0, full_extent)
    assert torch.equal(reconstructed, x)


def _spatial_dim_for_test(split_dim: str) -> int:
    return -2 if split_dim == "height" else -1


@pytest.mark.core_model
@pytest.mark.cpu
def test_reshard_from_trimmed_extent_rejects_rank_mismatch(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (1, 2))
    x = torch.zeros((1, 1, 1, 1, 4), dtype=torch.float32)
    token = wan_spatial_shard._SPATIAL_SHARD_CONTEXT.set(
        wan_spatial_shard.SpatialShardContext(
            input_extent=4,
            local_input_extent=2,
            split_dim="width",
            rank=0,
            world_size=2,
        )
    )
    try:
        with pytest.raises(RuntimeError, match="group_rank=1, context_rank=0"):
            wan_spatial_shard.reshard_from_trimmed_extent(
                x,
                local_extent=2,
                split_dim="width",
                group=object(),
            )
    finally:
        wan_spatial_shard._SPATIAL_SHARD_CONTEXT.reset(token)


@pytest.mark.core_model
@pytest.mark.cpu
def test_attention_wrapper_rejects_spatial_extent_change(monkeypatch: pytest.MonkeyPatch):
    class ShrinkingWanAttentionBlock(torch.nn.Module):
        def forward(self, x):
            return x[..., :-1]

    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, 2))
    monkeypatch.setattr(
        wan_spatial_shard,
        "all_gather_along_dim",
        lambda x, *, group, dim, dst=None: torch.cat([x, x], dim=dim),
    )
    module = ShrinkingWanAttentionBlock()
    wan_spatial_shard._patch_attention_block(module, group=object(), split_dim="width")
    x = torch.zeros((1, 1, 1, 1, 2), dtype=torch.float32)
    token = wan_spatial_shard._SPATIAL_SHARD_CONTEXT.set(
        wan_spatial_shard.SpatialShardContext(
            input_extent=4,
            local_input_extent=2,
            split_dim="width",
            rank=0,
            world_size=2,
        )
    )
    try:
        with pytest.raises(
            RuntimeError,
            match=r"local_extent=2, gathered_extent=4, trimmed_extent=4, output_extent=3",
        ):
            module(x)
    finally:
        wan_spatial_shard._SPATIAL_SHARD_CONTEXT.reset(token)


def _reference_conv_input(conv, x, cache_x):
    """The conv input the previous implementation built: cat, F.pad, then halo_exchange."""
    padding = list(conv._padding)
    if cache_x is not None and padding[4] > 0:
        x = torch.cat([cache_x, x], dim=2)
        padding[4] -= cache_x.shape[2]
    x = torch.nn.functional.pad(x, padding)
    x_padded, _, _ = wan_spatial_shard.halo_exchange(
        x, group=object(), halo_size=conv.halo_size, split_dim=conv.split_dim
    )
    return x_padded, x.shape[conv.split_tensor_dim]


def _dist_conv(split_dim, kernel=(3, 3, 3), padding=(1, 1, 1)):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    torch.manual_seed(0)
    source = WanCausalConv3d(3, 4, kernel, padding=padding)
    return source, wan_spatial_shard.WanDistCausalConv3d(source, object(), split_dim=split_dim)


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("split_dim", ["width", "height"])
@pytest.mark.parametrize("with_cache", [False, True])
def test_single_pass_conv_input_matches_cat_pad_halo_on_one_rank(monkeypatch, split_dim, with_cache):
    """One rank, halo-bearing kernel: same bytes as the previous cat -> F.pad -> halo_exchange path."""
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, 1))
    _, conv = _dist_conv(split_dim)
    x = torch.randn(1, 3, 2, 6, 8)
    cache_x = torch.randn(1, 3, 2, 6, 8) if with_cache else None

    expected, expected_extent = _reference_conv_input(conv, x, cache_x)
    got, got_extent = conv._assemble_input(x, cache_x)

    assert got.shape == expected.shape and got_extent == expected_extent
    assert torch.equal(got, expected)


@pytest.mark.core_model
@pytest.mark.cpu
def test_single_pass_conv_rejects_cache_longer_than_causal_padding():
    _, conv = _dist_conv("width")
    with pytest.raises(AssertionError, match="temporal cache exceeds"):
        conv._assemble_input(torch.randn(1, 3, 2, 6, 8), torch.randn(1, 3, 3, 6, 8))


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("split_dim", ["width", "height"])
def test_single_pass_conv_without_a_halo_matches_the_stock_causal_conv(monkeypatch, split_dim):
    """A kernel with no spatial extent along the split (the temporal conv) needs no halo and equals the stock conv."""
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, 1))
    source, conv = _dist_conv(split_dim, kernel=(3, 1, 1), padding=(1, 0, 0))
    x = torch.randn(1, 3, 2, 6, 8)
    cache_x = torch.randn(1, 3, 2, 6, 8)

    assert torch.equal(conv(x, cache_x), source(x, cache_x))
    assert torch.equal(conv(x, None), source(x, None))


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("split_dim", ["width", "height"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("kernel,padding", [((3, 3, 3), (1, 1, 1)), ((3, 1, 1), (0, 0, 0))])
def test_single_pass_conv_input_matches_cat_pad_halo_on_two_ranks(monkeypatch, split_dim, rank, kernel, padding):
    """Same bytes as cat -> F.pad -> halo_exchange, halos included, on either rank of a pair."""
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (rank, 2))

    def fake_p2p(*, rank, world_size, group, top_row_ref, bottom_row_ref, recv_top_buf, recv_bottom_buf):
        # A neighbour's halo is whatever it sent; stand in with a marker derived from our own edge so
        # both the reference and the single-pass path see the same exchange. Global edges stay zero.
        recv_top_buf.copy_(top_row_ref * 0 + 7.0) if rank > 0 else recv_top_buf.zero_()
        recv_bottom_buf.copy_(bottom_row_ref * 0 + 9.0) if rank < world_size - 1 else recv_bottom_buf.zero_()

    monkeypatch.setattr(wan_spatial_shard, "_halo_exchange_p2p", fake_p2p)
    _, conv = _dist_conv(split_dim, kernel=kernel, padding=padding)
    x = torch.randn(1, 3, 1, 6, 8)
    cache_x = torch.randn(1, 3, 2, 6, 8)

    expected, expected_extent = _reference_conv_input(conv, x, cache_x)
    got, got_extent = conv._assemble_input(x, cache_x)

    assert got.shape == expected.shape and got_extent == expected_extent
    assert torch.equal(got, expected)


@pytest.mark.core_model
@pytest.mark.cpu
def test_halo_exchange_single_rank_noop(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, 1))

    x = torch.randn((1, 1, 1, 4, 2))
    out, recv_top, recv_bottom = wan_spatial_shard.halo_exchange(
        x,
        group=object(),
        halo_size=1,
    )

    assert out is x
    assert recv_top is None
    assert recv_bottom is None


@pytest.mark.core_model
@pytest.mark.cpu
def test_dist_zero_pad_only_applies_global_height_edges(monkeypatch: pytest.MonkeyPatch):
    x = torch.ones((1, 1, 2, 2))

    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (1, 3))
    mid_rank_pad = wan_spatial_shard.WanDistZeroPad2d((0, 1, 1, 1), group=object())
    mid = mid_rank_pad(x)
    assert mid.shape == (1, 1, 2, 3)

    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (2, 3))
    last_rank_pad = wan_spatial_shard.WanDistZeroPad2d((0, 1, 1, 1), group=object())
    last = last_rank_pad(x)
    assert last.shape == (1, 1, 3, 3)


@pytest.mark.core_model
@pytest.mark.cpu
def test_dist_zero_pad_only_applies_global_width_edges(monkeypatch: pytest.MonkeyPatch):
    x = torch.ones((1, 1, 2, 2))

    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (1, 3))
    mid_rank_pad = wan_spatial_shard.WanDistZeroPad2d((1, 1, 0, 0), group=object(), split_dim="width")
    mid = mid_rank_pad(x)
    assert mid.shape == (1, 1, 2, 2)

    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (2, 3))
    last_rank_pad = wan_spatial_shard.WanDistZeroPad2d((1, 1, 0, 0), group=object(), split_dim="width")
    last = last_rank_pad(x)
    assert last.shape == (1, 1, 2, 3)


@pytest.mark.core_model
@pytest.mark.cpu
class _PlainDecoder(torch.nn.Module):
    """A decoder with nothing to patch, so the install only wraps ``forward``."""

    def __init__(self):
        super().__init__()
        self.calls: list[dict] = []

    def forward(self, x, feat_cache=None, feat_idx=None, first_chunk=False):
        self.calls.append({"feat_cache": feat_cache, "feat_idx": feat_idx, "first_chunk": first_chunk})
        return x


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("world_size, dst", [(4, -1), (4, 4), (4, 5), (1, 1), (4, 1.5)])
def test_install_rejects_invalid_destination_before_mutating_decoder(monkeypatch, world_size, dst):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, world_size))
    vae = SimpleNamespace(decoder=torch.nn.Identity())
    original_forward = vae.decoder.forward

    def unexpected_patch(*args, **kwargs):
        pytest.fail("invalid destination must fail before patching modules")

    monkeypatch.setattr(wan_spatial_shard, "_patch_decoder_modules", unexpected_patch)
    with pytest.raises(ValueError, match="dst must be None or an integer"):
        wan_spatial_shard.install_wan_spatial_shard_decode(vae, object(), dst=dst)
    assert vae.decoder.forward == original_forward
    assert not getattr(vae, "_vllm_omni_wan_spatial_shard_installed", False)


def _install_on_plain_decoder(monkeypatch: pytest.MonkeyPatch, *, dst):
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (1, 2))
    monkeypatch.setattr(
        wan_spatial_shard,
        "split_for_parallel_decode",
        lambda x, *, upsample_count, split_dim, group: (x, x.shape[wan_spatial_shard._spatial_dim(split_dim)]),
    )
    gathers: list[dict] = []

    def gather(x, *, expected_extent, split_dim, group, dst=None):
        gathers.append({"expected_extent": expected_extent, "split_dim": split_dim, "dst": dst})
        return x

    monkeypatch.setattr(wan_spatial_shard, "gather_and_trim_extent", gather)
    vae = SimpleNamespace(decoder=_PlainDecoder())
    wan_spatial_shard.install_wan_spatial_shard_decode(vae, object(), split_dim="width", dst=dst)
    return vae, gathers


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("dst", [0, 1, None])
def test_install_passes_the_assembling_rank_through_to_the_gather(monkeypatch: pytest.MonkeyPatch, dst):
    vae, gathers = _install_on_plain_decoder(monkeypatch, dst=dst)
    cache = [None]

    out = vae.decoder(torch.zeros(1, 3, 1, 4, 6), feat_cache=cache, feat_idx=[0], first_chunk=True)

    assert out.shape == (1, 3, 1, 4, 6)
    assert gathers == [{"expected_extent": 6, "split_dim": "width", "dst": dst}]
    # The streaming arguments reach the wrapped decoder untouched.
    assert vae.decoder.calls == [{"feat_cache": cache, "feat_idx": [0], "first_chunk": True}]
    assert vae._vllm_omni_wan_spatial_shard_dst == dst


@pytest.mark.core_model
@pytest.mark.cpu
def test_install_refuses_to_change_the_assembling_rank(monkeypatch: pytest.MonkeyPatch):
    vae, _ = _install_on_plain_decoder(monkeypatch, dst=None)

    # Same settings again: a no-op, as before.
    group = vae._vllm_omni_wan_spatial_shard_group
    wan_spatial_shard.install_wan_spatial_shard_decode(vae, group, split_dim="width", dst=None)
    with pytest.raises(ValueError, match="already patched to assemble on None"):
        wan_spatial_shard.install_wan_spatial_shard_decode(vae, object(), split_dim="width", dst=0)


@pytest.mark.core_model
@pytest.mark.cpu
def test_spatial_install_retries_failed_fast_path_binding(monkeypatch):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import install

    vae = SimpleNamespace(decoder=_PlainDecoder())
    setattr(vae, install.SPATIAL_LEVEL_ATTR, "channels_last")
    group = object()
    calls = []

    def bind(vae, *, level):
        calls.append(level)
        if len(calls) == 1:
            raise RuntimeError("binding failed")

    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, 2))
    monkeypatch.setattr(install, "install_wan_vae_fastpath", bind)
    with pytest.raises(RuntimeError, match="binding failed"):
        wan_spatial_shard.install_wan_spatial_shard_decode(vae, group)
    wrapped = vae.decoder.forward
    wan_spatial_shard.install_wan_spatial_shard_decode(vae, group)
    wan_spatial_shard.install_wan_spatial_shard_decode(vae, group)
    assert calls == ["channels_last", "channels_last"]
    assert vae.decoder.forward is wrapped


@pytest.mark.core_model
@pytest.mark.cpu
def test_install_refuses_to_change_process_group(monkeypatch):
    vae, _ = _install_on_plain_decoder(monkeypatch, dst=0)
    original_forward = vae.decoder.forward
    with pytest.raises(ValueError, match="different process group"):
        wan_spatial_shard.install_wan_spatial_shard_decode(vae, object(), split_dim="width", dst=0)
    assert vae.decoder.forward == original_forward


@pytest.mark.core_model
@pytest.mark.cpu
def test_spatial_shard_height_gate_falls_back_for_partial_group(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan.dist.get_world_size",
        lambda group=None: 4,
    )

    vae = DistributedAutoencoderKLWan.__new__(DistributedAutoencoderKLWan)
    vae.use_tiling = True
    vae.distributed_executor = SimpleNamespace(group=object(), parallel_size=2, parallel_mode="spatial_shard_height")
    vae.is_distributed_enabled = lambda: True

    z = torch.zeros((1, 16, 1, 8, 8))

    assert vae._spatial_shard_decode_split_dim() == "height"
    assert vae._spatial_shard_decode_enabled(z) is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_spatial_shard_width_gate_selects_width(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan.dist.get_world_size",
        lambda group=None: 2,
    )

    vae = DistributedAutoencoderKLWan.__new__(DistributedAutoencoderKLWan)
    vae.distributed_executor = SimpleNamespace(group=object(), parallel_size=2, parallel_mode="spatial_shard_width")
    vae.is_distributed_enabled = lambda: True

    z = torch.zeros((1, 16, 1, 8, 8))

    assert vae._spatial_shard_decode_split_dim() == "width"
    assert vae._spatial_shard_decode_enabled(z) is True


@pytest.mark.core_model
@pytest.mark.cpu
def test_tile_mode_disables_spatial_shard_decode():
    vae = DistributedAutoencoderKLWan.__new__(DistributedAutoencoderKLWan)
    vae.distributed_executor = SimpleNamespace(group=object(), parallel_size=2, parallel_mode="tile")
    vae.is_distributed_enabled = lambda: True

    z = torch.zeros((1, 16, 1, 8, 8))

    assert vae._spatial_shard_decode_split_dim() is None
    assert vae._spatial_shard_decode_enabled(z) is False


def _tiny_wan_vae(kind: str):
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    stats = {"latents_mean": [0.0] * 4, "latents_std": [1.0] * 4}
    if kind == "wan2.1":
        vae = AutoencoderKLWan(base_dim=8, z_dim=4, **stats)
    else:  # Wan2.2 TI2V-style residual, patchified VAE
        vae = AutoencoderKLWan(
            base_dim=8,
            decoder_base_dim=8,
            z_dim=4,
            is_residual=True,
            patch_size=2,
            in_channels=12,
            out_channels=12,
            scale_factor_spatial=16,
            **stats,
        )
    # Perturb every parameter so zero biases and unit norms cannot hide boundary errors.
    with torch.no_grad():
        for param in vae.parameters():
            param.add_(torch.randn_like(param) * 0.1)
    return vae.double().eval()


def _halo_path_equivalence_worker(rank, world_size, split_dim, halo_size, port, return_dict):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        shape = (1, 2, 3, 8, 6) if split_dim == "height" else (1, 2, 3, 6, 8)
        # Distinct data per rank, so a halo that came from the wrong neighbour cannot match.
        x = torch.randn(shape, generator=torch.Generator().manual_seed(100 + rank), dtype=torch.float64)
        outs = {}
        for name, uses_all_gather in (("p2p", False), ("all_gather", True)):
            wan_spatial_shard._halo_exchange_uses_all_gather = lambda value=uses_all_gather: value
            out, _, _ = wan_spatial_shard.halo_exchange(
                x, group=dist.group.WORLD, halo_size=halo_size, split_dim=split_dim
            )
            outs[name] = out.clone()
        return_dict[rank] = {
            "equal": torch.equal(outs["p2p"], outs["all_gather"]),
            "grew_by": outs["p2p"].shape[-2 if split_dim == "height" else -1]
            - shape[-2 if split_dim == "height" else -1],
        }
    finally:
        dist.destroy_process_group()


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("split_dim", ["height", "width"])
def test_all_gather_halo_matches_point_to_point_on_every_rank(world_size, split_dim):
    """The XPU all-gather halo must deliver exactly what the point-to-point halo does.

    ``_halo_exchange_uses_all_gather`` is ``is_xpu()`` in production, so this forces the
    collective branch under gloo. The collective is entered once per halo exchange on every
    rank -- a rank-conditional exchange would hang here instead of reaching the assert.
    """
    halo_size = 2
    return_dict = mp.get_context("spawn").Manager().dict()
    port = str(get_open_port())
    mp.spawn(
        _halo_path_equivalence_worker,
        args=(world_size, split_dim, halo_size, port, return_dict),
        nprocs=world_size,
        join=True,
    )

    assert len(return_dict) == world_size
    for rank in range(world_size):
        assert return_dict[rank]["equal"], f"rank {rank}: all-gather halo differs from P2P"
        assert return_dict[rank]["grew_by"] == 2 * halo_size


def _spatial_shard_encode_cpu_worker(rank, world_size, kind, split_dim, shape, all_gather_halo, port, return_dict):
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    wan_spatial_shard._halo_exchange_uses_all_gather = lambda: all_gather_halo
    try:
        vae = _tiny_wan_vae(kind)
        state_keys = list(vae.state_dict())
        pixels = torch.randn(shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        with torch.no_grad():
            reference = vae._encode(pixels)
            x = pixels if vae.config.patch_size is None else patchify(pixels, patch_size=vae.config.patch_size)
            assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim=split_dim, world_size=world_size)
            sharded = wan_spatial_shard.spatial_shard_encode(vae, x, group=dist.group.WORLD, split_dim=split_dim)
            repeated = wan_spatial_shard.spatial_shard_encode(vae, x, group=dist.group.WORLD, split_dim=split_dim)
            # The original encoder must stay untouched for the tile-parallel fallback.
            unsharded_after = vae._encode(pixels)
        # Like the decoder, the copy is bound to its group: a new one must fail loudly rather
        # than keep exchanging halos on the group it was built for.
        other_group = dist.new_group(list(range(world_size)))
        try:
            wan_spatial_shard.install_wan_spatial_shard_encode(vae, other_group, split_dim=split_dim)
            rejects_new_group = False
        except ValueError as exc:
            rejects_new_group = "different process group" in str(exc)
        sharded_encoder = vae.__dict__["_vllm_omni_wan_spatial_shard_encoder"]
        shared = {id(p) for p in vae.encoder.parameters()}
        return_dict[rank] = {
            "shape": tuple(sharded.shape),
            "reference_shape": tuple(reference.shape),
            "max_abs_diff": (sharded - reference).abs().max().item(),
            "repeat_equal": torch.equal(sharded, repeated),
            "original_unchanged": torch.equal(unsharded_after, reference),
            "state_keys_unchanged": list(vae.state_dict()) == state_keys,
            "params_shared": all(id(p) in shared for p in sharded_encoder.parameters()),
            "rejects_new_group": rejects_new_group,
        }
    finally:
        dist.destroy_process_group()


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    "world_size, kind, split_dim, shape",
    [
        (2, "wan2.1", "width", (1, 3, 9, 48, 64)),
        (4, "wan2.1", "height", (1, 3, 5, 64, 40)),
        (2, "wan2.2", "width", (1, 3, 5, 32, 64)),
    ],
)
@pytest.mark.parametrize("all_gather_halo", [False, True], ids=["p2p_halo", "all_gather_halo"])
def test_spatial_shard_encode_matches_untiled_encode(world_size, kind, split_dim, shape, all_gather_halo):
    return_dict = mp.get_context("spawn").Manager().dict()
    port = str(get_open_port())
    mp.spawn(
        _spatial_shard_encode_cpu_worker,
        args=(world_size, kind, split_dim, shape, all_gather_halo, port, return_dict),
        nprocs=world_size,
        join=True,
    )

    for rank in range(world_size):
        result = return_dict[rank]
        assert result["shape"] == result["reference_shape"]
        assert result["max_abs_diff"] < 1e-10, f"rank {rank}: {result['max_abs_diff']}"
        assert result["repeat_equal"]
        assert result["original_unchanged"]
        assert result["state_keys_unchanged"]
        assert result["params_shared"]
        assert result["rejects_new_group"]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    "split_dim, shape, world_size, expected",
    [
        ("width", (1, 3, 5, 48, 128), 8, True),  # 128 % (8 ranks * 2**3 downsamples) == 0
        ("height", (1, 3, 5, 720, 64), 8, False),  # 720 % 64 != 0: shards turn odd before a stride-2 conv
        ("height", (1, 3, 5, 48, 64), 1, False),
    ],
)
def test_can_spatial_shard_encode_requires_stride_aligned_shards(split_dim, shape, world_size, expected):
    vae = _tiny_wan_vae("wan2.1")

    assert (
        wan_spatial_shard.can_spatial_shard_encode(vae, torch.zeros(shape), split_dim=split_dim, world_size=world_size)
        is expected
    )


def _encode_gate_vae(monkeypatch: pytest.MonkeyPatch, *, mode: str, parallel_size: int = 2):
    monkeypatch.setattr(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan.dist.get_world_size",
        lambda group=None: 2,
    )
    vae = DistributedAutoencoderKLWan.__new__(DistributedAutoencoderKLWan)
    vae.distributed_executor = SimpleNamespace(group=object(), parallel_size=parallel_size, parallel_mode=mode)
    vae.is_distributed_enabled = lambda: True
    tiny = _tiny_wan_vae("wan2.1")
    # Bypass nn.Module.__setattr__: the gate tests skip Module.__init__.
    object.__setattr__(vae, "encoder", tiny.encoder)
    object.__setattr__(vae, "quant_conv", tiny.quant_conv)
    # The gate also checks Diffusers' encode-cache protocol and cross-checks the downsample count
    # against the config, so carry both over from the real VAE. ConfigMixin.config is a read-only
    # view of _internal_dict; tests that need other values overwrite it after calling this.
    object.__setattr__(vae, "clear_cache", tiny.clear_cache)
    object.__setattr__(vae, "_cached_conv_counts", tiny._cached_conv_counts)
    object.__setattr__(
        vae,
        "_internal_dict",
        SimpleNamespace(patch_size=tiny.config.patch_size, scale_factor_spatial=tiny.config.scale_factor_spatial),
    )
    return vae


@pytest.mark.core_model
@pytest.mark.cpu
def test_encode_dispatches_to_spatial_shard_without_tiling(monkeypatch: pytest.MonkeyPatch):
    vae = _encode_gate_vae(monkeypatch, mode="spatial_shard_width")
    # ConfigMixin.config is a read-only view of _internal_dict.
    object.__setattr__(vae, "_internal_dict", SimpleNamespace(patch_size=None, scale_factor_spatial=8))
    vae.use_tiling = False
    calls = []
    # The parent _encode installs the attention alignment first; the sharded path must too, before
    # the encoder copy is built from the encoder.
    object.__setattr__(vae, "_install_attention_alignment", lambda: calls.append("align"))

    def record(vae, x, *, group, split_dim):
        calls.append(split_dim)
        return x

    monkeypatch.setattr(wan_spatial_shard, "spatial_shard_encode", record)

    x = torch.zeros((1, 3, 5, 16, 32))
    assert DistributedAutoencoderKLWan._encode(vae, x) is x
    assert calls == ["align", "width"]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    "shape, expected",
    [
        ((1, 3, 5, 16, 64), True),  # 64 raw = 32 patchified columns, 32 % (2 ranks * stride 8) == 0
        ((1, 3, 5, 16, 48), False),  # 24 patchified columns: not stride-aligned
        ((1, 3, 5, 15, 64), False),  # odd height cannot be patchified at all
    ],
)
def test_spatial_shard_encode_gate_reads_the_unpatchified_input(monkeypatch: pytest.MonkeyPatch, shape, expected):
    """For a patchified VAE the gate decides on the raw input, so a decline never runs ``patchify``."""
    vae = _encode_gate_vae(monkeypatch, mode="spatial_shard_width")
    # Wan2.2 TI2V layout: patch 2, spatial compression 16 -> encoder stride 8 on the patchified input.
    object.__setattr__(vae, "_internal_dict", SimpleNamespace(patch_size=2, scale_factor_spatial=16))
    vae.use_tiling = False
    object.__setattr__(vae, "_install_attention_alignment", lambda: None)
    patchified = []

    def record_patchify(x, patch_size):
        patchified.append(patch_size)
        return x

    monkeypatch.setattr("vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan.patchify", record_patchify)
    monkeypatch.setattr(wan_spatial_shard, "spatial_shard_encode", lambda vae, x, *, group, split_dim: "sharded")
    monkeypatch.setattr(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan.OmniAutoencoderKLWan._encode",
        lambda self, x: "regular",
    )

    x = torch.zeros(shape)
    assert vae._spatial_shard_encode_enabled(x) is expected
    assert DistributedAutoencoderKLWan._encode(vae, x) == ("sharded" if expected else "regular")
    assert patchified == ([2] if expected else [])


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    "mode, parallel_size, shape",
    [
        ("tile", 2, (1, 3, 5, 16, 32)),
        ("spatial_shard_width", 1, (1, 3, 5, 16, 32)),  # partial VAE group
        ("spatial_shard_height", 2, (1, 3, 5, 24, 32)),  # 24 rows cannot split into stride-aligned halves
    ],
)
def test_spatial_shard_encode_gate_falls_back(monkeypatch: pytest.MonkeyPatch, mode, parallel_size, shape):
    vae = _encode_gate_vae(monkeypatch, mode=mode, parallel_size=parallel_size)

    assert vae._spatial_shard_encode_enabled(torch.zeros(shape)) is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_can_spatial_shard_encode_requires_a_pointwise_quant_conv():
    """A k>1 quant_conv would read across a strip boundary; the gate has to decline it."""
    vae = _tiny_wan_vae("wan2.1")
    x = torch.zeros((1, 3, 5, 48, 128))
    assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim="width", world_size=8) is True

    object.__setattr__(vae.quant_conv, "kernel_size", (1, 3, 3))
    assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim="width", world_size=8) is False


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("kind", ["wan2.1", "wan2.2"])
def test_can_spatial_shard_encode_cross_checks_the_downsample_count(kind):
    """The counted stride must agree with the config; encode has no trim backstop if it is wrong."""
    vae = _tiny_wan_vae(kind)
    x = torch.zeros((1, 3, 5, 48, 128))
    if vae.config.patch_size is not None:
        from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

        x = patchify(x, patch_size=vae.config.patch_size)
    assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim="width", world_size=2) is True
    assert wan_spatial_shard._encoder_shard_stride(vae, vae.encoder) == 8

    # A config that implies a different spatial compression than the modules say must decline.
    vae.register_to_config(scale_factor_spatial=32)
    assert wan_spatial_shard._encoder_shard_stride(vae, vae.encoder) is None
    assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim="width", world_size=2) is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_can_spatial_shard_encode_requires_the_diffusers_cache_contract():
    """A changed Diffusers encode-cache protocol must decline at the gate, not IndexError mid-loop."""
    vae = _tiny_wan_vae("wan2.1")
    x = torch.zeros((1, 3, 5, 48, 128))
    assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim="width", world_size=2) is True

    # clear_cache() sizes _enc_feat_map from this count, and every halo conv consumes one slot.
    counts = dict(vae._cached_conv_counts)
    vae._cached_conv_counts = {**counts, "encoder": counts["encoder"] + 1}
    assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim="width", world_size=2) is False

    vae._cached_conv_counts = counts
    assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim="width", world_size=2) is True
    del vae._cached_conv_counts
    assert wan_spatial_shard.can_spatial_shard_encode(vae, x, split_dim="width", world_size=2) is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_encode_keeps_the_regular_path_for_a_4d_input(monkeypatch: pytest.MonkeyPatch):
    """A 4D input must not reach ``patchify``, which assumes the 5D video layout."""
    vae = _encode_gate_vae(monkeypatch, mode="spatial_shard_width")
    object.__setattr__(vae, "_internal_dict", SimpleNamespace(patch_size=2, scale_factor_spatial=16))
    vae.use_tiling = False
    monkeypatch.setattr(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan.patchify",
        lambda x, patch_size: pytest.fail("patchify ran on a 4D input"),
    )
    monkeypatch.setattr(
        wan_spatial_shard,
        "spatial_shard_encode",
        lambda vae, x, *, group, split_dim: pytest.fail("sharded encode took a 4D input"),
    )
    sentinel = object()
    # The regular path is whatever OmniAutoencoderKLWan._encode does; it needs a fully built
    # nn.Module (attention alignment walks named_modules), which this gate VAE is not.
    monkeypatch.setattr(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan.OmniAutoencoderKLWan._encode",
        lambda self, x: sentinel,
    )

    assert DistributedAutoencoderKLWan._encode(vae, torch.zeros((1, 3, 16, 32))) is sentinel


@pytest.mark.core_model
@pytest.mark.cpu
def test_spatial_shard_encode_gate_defers_to_encoder_fast_path(monkeypatch: pytest.MonkeyPatch):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import ENCODER_REPORT_ATTR, WanVaeFastPathReport

    vae = _encode_gate_vae(monkeypatch, mode="spatial_shard_width")
    x = torch.zeros((1, 3, 5, 16, 32))
    assert vae._spatial_shard_encode_enabled(x) is True

    setattr(vae, ENCODER_REPORT_ATTR, WanVaeFastPathReport(level="lossless", installed=True))
    assert vae._spatial_shard_encode_enabled(x) is False


# =============================================================================
# Multi-GPU numerical-correctness test (nightly Diffusion Test group, H100 x2)
#
# Spawns a small process group and verifies that spatial_shard_height/spatial_shard_width decode match
# a single-process (non-distributed) reference decode of the same latent within
# tolerance. Requires >= 2 accelerator devices and downloads a Wan VAE.
# =============================================================================

_SPATIAL_SHARD_MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
_SPATIAL_SHARD_SUBFOLDER = "vae"
_SPATIAL_SHARD_WORLD_SIZE = 2
_SPATIAL_SHARD_LATENT_FRAMES = 5
_SPATIAL_SHARD_LATENT_HEIGHT = 60
_SPATIAL_SHARD_LATENT_WIDTH = 104
_SPATIAL_SHARD_TOLERANCE = 3e-2


def _spatial_shard_decode_worker(rank: int, split_dim: str, return_dict, master_port: str) -> None:
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = master_port
    device = current_omni_platform.get_torch_device(rank)
    current_omni_platform.set_device(device)
    dtype = torch.float32

    backend = current_omni_platform.dist_backend
    init_distributed_environment(world_size=_SPATIAL_SHARD_WORLD_SIZE, rank=rank, local_rank=rank, backend=backend)
    initialize_model_parallel(
        sequence_parallel_size=_SPATIAL_SHARD_WORLD_SIZE, ulysses_degree=_SPATIAL_SHARD_WORLD_SIZE, backend=backend
    )

    try:
        vae = DistributedAutoencoderKLWan.from_pretrained(
            _SPATIAL_SHARD_MODEL, subfolder=_SPATIAL_SHARD_SUBFOLDER, torch_dtype=dtype
        )
        vae.to(device=device, dtype=dtype)
        vae.eval()

        generator = torch.Generator(device=device).manual_seed(0)
        latents = torch.randn(
            (
                1,
                vae.config.z_dim,
                _SPATIAL_SHARD_LATENT_FRAMES,
                _SPATIAL_SHARD_LATENT_HEIGHT,
                _SPATIAL_SHARD_LATENT_WIDTH,
            ),
            generator=generator,
            device=device,
            dtype=dtype,
        )

        with torch.inference_mode():
            # Ground-truth reference: standard non-parallel, untiled decode (computed identically on
            # every rank). Tiling must be OFF so neither the tile-parallel nor the single-GPU tiled
            # path is exercised; otherwise we would be comparing SP against tiled decode.
            vae.use_tiling = False
            vae.set_parallel_size(1, mode="tile")
            reference = vae.decode(latents, return_dict=False)[0].float()

            # Check the actual decoder split so a fallback cannot compare the reference to itself.
            vae.use_tiling = True
            vae.set_parallel_size(_SPATIAL_SHARD_WORLD_SIZE, mode=f"spatial_shard_{split_dim}")
            sharded = vae.decode(latents, return_dict=False)[0].float()
            assert getattr(vae, "_vllm_omni_wan_spatial_shard_split_dim", None) == split_dim

        # Only rank 0 assembles the full decoded sample (matching broadcast_result=False);
        # non-zero ranks return an empty placeholder, so the comparison runs on rank 0 only.
        if rank == 0:
            diff = (sharded - reference).abs()
            return_dict["max_abs_diff"] = diff.max().item()
            return_dict["mean_abs_diff"] = diff.mean().item()
            return_dict["shape"] = tuple(sharded.shape)
    finally:
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


_STREAMING_SHARD_CHUNKS = 3


def _streaming_shard_worker(rank: int, return_dict, master_port: str) -> None:
    """Sharded streaming decode with every rank keeping the frame, against an unsharded streaming reference.

    Two sessions are interleaved chunk by chunk, so the per-session temporal cache
    and the halo exchange are exercised across successive calls, then one session
    is reset and must reproduce its opening chunk. Every rank checks every chunk.
    """
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_model_parallel,
        get_sp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.experimental.ar_diffusion.streaming_decode import WanStreamingDecoder

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = master_port
    device = current_omni_platform.get_torch_device(rank)
    current_omni_platform.set_device(device)
    dtype = torch.float32
    backend = current_omni_platform.dist_backend
    init_distributed_environment(world_size=_SPATIAL_SHARD_WORLD_SIZE, rank=rank, local_rank=rank, backend=backend)
    initialize_model_parallel(
        sequence_parallel_size=_SPATIAL_SHARD_WORLD_SIZE, ulysses_degree=_SPATIAL_SHARD_WORLD_SIZE, backend=backend
    )
    # VLLM_OMNI_TEST_WAN_VAE may point at a local diffusers checkpoint (with or
    # without a ``vae`` subfolder) for machines without hub access.
    model = os.environ.get("VLLM_OMNI_TEST_WAN_VAE", _SPATIAL_SHARD_MODEL)
    local_vae_only = os.path.isdir(model) and not os.path.isdir(os.path.join(model, "vae"))
    load = {"torch_dtype": dtype} if local_vae_only else {"subfolder": _SPATIAL_SHARD_SUBFOLDER, "torch_dtype": dtype}
    try:
        reference_vae = DistributedAutoencoderKLWan.from_pretrained(model, **load).to(device=device, dtype=dtype).eval()
        sharded_vae = DistributedAutoencoderKLWan.from_pretrained(model, **load).to(device=device, dtype=dtype).eval()
        wan_spatial_shard.install_wan_spatial_shard_decode(
            sharded_vae, get_sp_group().device_group, split_dim="width", dst=None
        )
        reference = WanStreamingDecoder(reference_vae, bytes_per_pixel_fp32=1.0)
        sharded = WanStreamingDecoder(sharded_vae, bytes_per_pixel_fp32=1.0)

        generator = torch.Generator(device=device).manual_seed(0)
        # Width 104 latents = 832 px: not divisible by two ranks' halo-padded shards without padding.
        shape = (1, reference_vae.config.z_dim, 1, _SPATIAL_SHARD_LATENT_HEIGHT, _SPATIAL_SHARD_LATENT_WIDTH)
        chunks = {
            name: [
                torch.randn(shape, generator=generator, device=device, dtype=dtype)
                for _ in range(_STREAMING_SHARD_CHUNKS)
            ]
            for name in ("a", "b")
        }
        max_diff = 0.0
        with torch.inference_mode():
            ref_states = {name: reference.new_decode_state(name) for name in chunks}
            shard_states = {name: sharded.new_decode_state(name) for name in chunks}
            for index in range(_STREAMING_SHARD_CHUNKS):
                for name in ("a", "b"):
                    expected = reference.decode_chunk(chunks[name][index], ref_states[name]).float()
                    got = sharded.decode_chunk(chunks[name][index], shard_states[name]).float()
                    if got.shape != expected.shape:
                        raise AssertionError(
                            f"rank {rank} {name}[{index}]: {tuple(got.shape)} != {tuple(expected.shape)}"
                        )
                    max_diff = max(max_diff, (got - expected).abs().max().item())
            # Reset session a: a fresh state must reproduce its opening chunk, on this rank too.
            shard_states["a"].release()
            ref_states["a"].release()
            shard_states["a"] = sharded.new_decode_state("a")
            ref_states["a"] = reference.new_decode_state("a")
            expected = reference.decode_chunk(chunks["a"][0], ref_states["a"]).float()
            got = sharded.decode_chunk(chunks["a"][0], shard_states["a"]).float()
            max_diff = max(max_diff, (got - expected).abs().max().item())
        return_dict[f"max_abs_diff_rank{rank}"] = max_diff
        return_dict[f"shape_rank{rank}"] = tuple(got.shape)
    finally:
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.full_model
@pytest.mark.diffusion
@pytest.mark.parallel
@hardware_test(res={"cuda": ["H100", "B200"], "rocm": "MI325"}, num_cards=_SPATIAL_SHARD_WORLD_SIZE)
def test_streaming_shard_decode_matches_unsharded_streaming_on_every_rank():
    manager = mp.get_context("spawn").Manager()
    return_dict = manager.dict()
    mp.spawn(_streaming_shard_worker, args=(return_dict, "29510"), nprocs=_SPATIAL_SHARD_WORLD_SIZE, join=True)

    for rank in range(_SPATIAL_SHARD_WORLD_SIZE):
        assert f"max_abs_diff_rank{rank}" in return_dict, f"rank {rank} did not report"
        diff = return_dict[f"max_abs_diff_rank{rank}"]
        shape = return_dict[f"shape_rank{rank}"]
        print(f"streaming shard rank {rank}: max_abs_diff={diff:.6e} shape={shape}")
        assert shape[-1] == _SPATIAL_SHARD_LATENT_WIDTH * 8 and shape[-2] == _SPATIAL_SHARD_LATENT_HEIGHT * 8
        assert diff <= _SPATIAL_SHARD_TOLERANCE, f"rank {rank}: {diff} exceeds {_SPATIAL_SHARD_TOLERANCE}"


@pytest.mark.full_model
@pytest.mark.diffusion
@pytest.mark.parallel
@hardware_test(res={"cuda": ["H100", "B200"], "rocm": "MI325"}, num_cards=_SPATIAL_SHARD_WORLD_SIZE)
@pytest.mark.parametrize("split_dim", ["height", "width"])
def test_spatial_shard_decode_matches_reference(split_dim: str):
    manager = mp.get_context("spawn").Manager()
    return_dict = manager.dict()
    # Use a per-split-dim port to avoid collisions across parametrized runs.
    master_port = str(29500 + (1 if split_dim == "width" else 0))

    mp.spawn(
        _spatial_shard_decode_worker,
        args=(split_dim, return_dict, master_port),
        nprocs=_SPATIAL_SHARD_WORLD_SIZE,
        join=True,
    )

    assert "max_abs_diff" in return_dict, "rank 0 did not report a result"
    max_abs_diff = return_dict["max_abs_diff"]
    mean_abs_diff = return_dict["mean_abs_diff"]
    print(
        f"spatial_shard_{split_dim} vs reference: max_abs_diff={max_abs_diff:.6e} "
        f"mean_abs_diff={mean_abs_diff:.6e} shape={return_dict.get('shape')}"
    )
    assert max_abs_diff <= _SPATIAL_SHARD_TOLERANCE, (
        f"spatial_shard_{split_dim} max_abs_diff {max_abs_diff} exceeds {_SPATIAL_SHARD_TOLERANCE}"
    )
    assert mean_abs_diff <= _SPATIAL_SHARD_TOLERANCE, (
        f"spatial_shard_{split_dim} mean_abs_diff {mean_abs_diff} exceeds {_SPATIAL_SHARD_TOLERANCE}"
    )


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("mode", "auto_tiling"),
    [("tile", True), ("spatial_shard_height", False), ("spatial_shard_width", False)],
)
def test_registry_auto_enables_vae_tiling_only_for_tile_mode(monkeypatch, mocker, mode, auto_tiling):
    """Spatial-shard decode is full-frame, so loading must not force VAE tiling on it."""
    from torch import nn

    from vllm_omni.diffusion import registry
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import DistributedVaeExecutor

    vae = DistributedAutoencoderKLWan(base_dim=8, z_dim=4, dim_mult=[1, 2], num_res_blocks=1, attn_scales=[]).eval()
    vae.distributed_executor = mocker.Mock(spec=DistributedVaeExecutor)

    class Pipeline(nn.Module):
        def __init__(self, od_config):
            super().__init__()
            self.vae = vae

    monkeypatch.setattr(registry.DiffusionModelRegistry, "_try_load_model_cls", lambda _: Pipeline)
    config = OmniDiffusionConfig(
        model_class_name="test_wan_vae_tiling",
        parallel_config=DiffusionParallelConfig(
            tensor_parallel_size=2, vae_patch_parallel_size=2, vae_parallel_mode=mode
        ),
        vae_use_tiling=False,
        vae_fast_path="off",
    )
    model = registry.initialize_model(config)
    assert config.vae_use_tiling is auto_tiling
    assert model.vae.use_tiling is auto_tiling
    vae.distributed_executor.set_parallel_size.assert_called_once_with(2, mode=mode)


# Sharded encode is exact by construction, so it is held far tighter than the decode tolerance:
# measured max_abs_diff is ~3.2e-6 (fp32, real weights) against the untiled reference, and the fp64
# CPU tests assert < 1e-10. 3e-2 would not catch a seam or boundary regression here.
_SPATIAL_SHARD_ENCODE_TOLERANCE = 1e-4
_SPATIAL_SHARD_ENCODE_FRAMES = 17
_SPATIAL_SHARD_ENCODE_HEIGHT = 480
_SPATIAL_SHARD_ENCODE_WIDTH = 832


def _spatial_shard_encode_worker(rank: int, split_dim: str, return_dict, master_port: str) -> None:
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = master_port
    device = current_omni_platform.get_torch_device(rank)
    current_omni_platform.set_device(device)
    dtype = torch.float32

    backend = current_omni_platform.dist_backend
    init_distributed_environment(world_size=_SPATIAL_SHARD_WORLD_SIZE, rank=rank, local_rank=rank, backend=backend)
    initialize_model_parallel(
        sequence_parallel_size=_SPATIAL_SHARD_WORLD_SIZE, ulysses_degree=_SPATIAL_SHARD_WORLD_SIZE, backend=backend
    )
    model = os.environ.get("VLLM_OMNI_TEST_WAN_VAE", _SPATIAL_SHARD_MODEL)
    local_vae_only = os.path.isdir(model) and not os.path.isdir(os.path.join(model, "vae"))
    load = {"torch_dtype": dtype} if local_vae_only else {"subfolder": _SPATIAL_SHARD_SUBFOLDER, "torch_dtype": dtype}
    try:
        vae = DistributedAutoencoderKLWan.from_pretrained(model, **load).to(device=device, dtype=dtype).eval()
        generator = torch.Generator(device=device).manual_seed(0)
        pixels = torch.rand(
            (1, 3, _SPATIAL_SHARD_ENCODE_FRAMES, _SPATIAL_SHARD_ENCODE_HEIGHT, _SPATIAL_SHARD_ENCODE_WIDTH),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        pixels = pixels * 2 - 1

        with torch.inference_mode():
            vae.use_tiling = False
            vae.set_parallel_size(1, mode="tile")
            reference = vae.encode(pixels).latent_dist.mode().float()

            # Spatial-shard modes do not enable native tiling (see the registry test above).
            vae.set_parallel_size(_SPATIAL_SHARD_WORLD_SIZE, mode=f"spatial_shard_{split_dim}")
            assert vae._spatial_shard_encode_enabled(pixels)
            sharded = vae.encode(pixels).latent_dist.mode().float()

        # Encode results are needed by every rank, so every rank checks its copy.
        diff = (sharded - reference).abs()
        return_dict[f"max_abs_diff_rank{rank}"] = diff.max().item()
        return_dict[f"mean_abs_diff_rank{rank}"] = diff.mean().item()
    finally:
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.full_model
@pytest.mark.diffusion
@pytest.mark.parallel
@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=_SPATIAL_SHARD_WORLD_SIZE)
@pytest.mark.parametrize("split_dim", ["height", "width"])
def test_spatial_shard_encode_matches_untiled_reference(split_dim: str):
    manager = mp.get_context("spawn").Manager()
    return_dict = manager.dict()
    master_port = str(29520 + (1 if split_dim == "width" else 0))

    mp.spawn(
        _spatial_shard_encode_worker,
        args=(split_dim, return_dict, master_port),
        nprocs=_SPATIAL_SHARD_WORLD_SIZE,
        join=True,
    )

    for rank in range(_SPATIAL_SHARD_WORLD_SIZE):
        assert f"max_abs_diff_rank{rank}" in return_dict, f"rank {rank} did not report"
        max_abs_diff = return_dict[f"max_abs_diff_rank{rank}"]
        print(
            f"spatial_shard_{split_dim} encode rank {rank}: max_abs_diff={max_abs_diff:.6e} "
            f"mean_abs_diff={return_dict[f'mean_abs_diff_rank{rank}']:.6e}"
        )
        assert max_abs_diff <= _SPATIAL_SHARD_ENCODE_TOLERANCE, (
            f"rank {rank}: spatial_shard_{split_dim} encode max_abs_diff {max_abs_diff} exceeds "
            f"{_SPATIAL_SHARD_ENCODE_TOLERANCE}"
        )
