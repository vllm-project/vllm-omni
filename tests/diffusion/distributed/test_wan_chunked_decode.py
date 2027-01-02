# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from diffusers.models.autoencoders import AutoencoderKLWan

from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    DistributedAutoencoderKLWan,
    OmniAutoencoderKLWan,
)
from vllm_omni.diffusion.models.interface import supports_chunked_vae_decode

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def vae():
    # Real causal convolutions and caches, with small random weights for CPU CI.
    return OmniAutoencoderKLWan(
        base_dim=4,
        z_dim=2,
        dim_mult=[1, 2],
        num_res_blocks=1,
        temperal_downsample=[True],
        scale_factor_spatial=2,
        scale_factor_temporal=2,
    ).eval()


@pytest.mark.parametrize("patch_size", [None, 2])
@pytest.mark.parametrize("return_dict", [False, True])
@torch.no_grad()
def test_chunked_decode_matches_diffusers(vae, patch_size, return_dict):
    if patch_size is not None:
        vae = OmniAutoencoderKLWan.from_config(vae.config, patch_size=patch_size, out_channels=12).eval()
    z = torch.randn(1, 2, 3, 2, 2)
    expected = AutoencoderKLWan._decode(vae, z).sample
    actual = vae.decode(z, return_dict=return_dict)
    torch.testing.assert_close(actual.sample if return_dict else actual[0], expected, rtol=0, atol=0)
    chunks: list[torch.Tensor] = []
    assert supports_chunked_vae_decode(vae)
    assert not supports_chunked_vae_decode(object())
    assert vae.decode_with_chunks(z, on_chunk=chunks.append) is None
    assert [chunk.shape[2] for chunk in chunks] == [1, 2, 2]
    torch.testing.assert_close(torch.cat(chunks, dim=2), expected, rtol=0, atol=0)
    assert all(entry is None for entry in vae._feat_map)


@torch.no_grad()
def test_slicing_and_forward_hooks(vae):
    z = torch.randn(2, 2, 2, 2, 2)
    vae.enable_slicing()
    batches = []
    handle = vae.post_quant_conv.register_forward_pre_hook(lambda module, args: batches.append(args[0].shape[0]))
    vae._hf_hook = SimpleNamespace(pre_forward=Mock())
    try:
        assert vae.decode(z).sample.shape[0] == 2
        assert batches == [1, 1]
        vae._hf_hook.pre_forward.assert_called_once_with(vae)
        batches.clear()
        with pytest.raises(ValueError, match="use_slicing"):
            vae.decode_with_chunks(z, on_chunk=Mock())
        assert batches == []
        vae._hf_hook.pre_forward.reset_mock()
        vae.decode_with_chunks(z[:1], on_chunk=Mock())
        assert batches == [1]
        vae._hf_hook.pre_forward.assert_called_once_with(vae)
    finally:
        handle.remove()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("dst", [0, 1, None])
@pytest.mark.parametrize("fast_path", [False, True])
@pytest.mark.parametrize("return_dict", [False, True])
@torch.no_grad()
def test_small_decode_after_spatial_install(vae, monkeypatch, rank, dst, fast_path, return_dict):
    from vllm_omni.diffusion.distributed.autoencoders import autoencoder_kl_wan as wan

    z = torch.randn(1, 2, 3, 2, 2)
    expected = vae.decode(z).sample
    vae.enable_tiling()
    group = object()
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (rank, 2))
    monkeypatch.setattr(wan.dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(wan_spatial_shard, "_patch_decoder_modules", lambda *args: None)
    monkeypatch.setattr(wan_spatial_shard, "split_for_parallel_decode", lambda x, **kwargs: (x, x.shape[-2]))
    gathers = []
    produce_output = dst is None or rank == dst

    def gather(x, **kwargs):
        gathers.append(x.shape)
        return x if produce_output else x.new_zeros(0)

    monkeypatch.setattr(wan_spatial_shard, "gather_and_trim_extent", gather)
    wan_spatial_shard.install_wan_spatial_shard_decode(vae, group, dst=dst)
    monkeypatch.setattr(wan, "is_installed", lambda vae: fast_path)
    actual = vae.decode(z, return_dict=return_dict)
    actual = actual.sample if return_dict else actual[0]
    assert len(gathers) == z.shape[2]
    if produce_output:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        assert actual.shape == (0,)
    assert all(entry is None for entry in vae._feat_map)
    gathers.clear()
    chunks: list[torch.Tensor] = []
    vae.decode_with_chunks(z, on_chunk=chunks.append)
    assert len(gathers) == z.shape[2]
    if produce_output:
        torch.testing.assert_close(torch.cat(chunks, dim=2), expected, rtol=0, atol=0)
    else:
        assert chunks == []


@torch.no_grad()
def test_callback_failure_drains_and_clears_cache(vae):
    z = torch.randn(1, 2, 4, 2, 2)
    decoded = Mock(return_value=None)
    handle = vae.decoder.register_forward_hook(lambda *args: decoded())
    error = RuntimeError("consumer failed")
    callback = Mock(side_effect=error)
    try:
        with pytest.raises(RuntimeError, match="consumer failed") as exc:
            vae.decode_with_chunks(z, on_chunk=callback)
        assert exc.value is error
        assert callback.call_count == 1
        assert decoded.call_count == z.shape[2]
        assert all(entry is None for entry in vae._feat_map)
    finally:
        handle.remove()
    # The same instance can decode again after the failure.
    chunks: list[torch.Tensor] = []
    vae.decode_with_chunks(z, on_chunk=chunks.append)
    torch.testing.assert_close(torch.cat(chunks, 2), vae.decode(z).sample, rtol=0, atol=0)


def test_chunked_decode_rejects_spatial_tiling(vae):
    vae.enable_tiling(tile_sample_min_height=2, tile_sample_min_width=2)
    with pytest.raises(ValueError, match="spatial tiling"):
        vae.decode_with_chunks(torch.zeros(1, 2, 2, 2, 2), on_chunk=Mock())


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("fail_callback", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 4])
def test_spatial_callback_ownership_and_bounded_retention(monkeypatch, rank, fail_callback, chunk_size):
    # Isolate the temporal loop from halo kernels; weakrefs detect retention of
    # decoded GPU-sized tensors even after the consumer has failed.
    monkeypatch.setattr(wan_spatial_shard, "install_wan_spatial_shard_decode", lambda *args, **kwargs: None)
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (rank, 2))
    references: list[weakref.ReferenceType[torch.Tensor]] = []

    def decode(x, **kwargs):
        assert sum(ref() is not None for ref in references) <= 1
        chunk = x.clone()
        references.append(weakref.ref(chunk))
        return chunk

    decoder = torch.nn.Module()
    decoder.forward = decode
    vae = SimpleNamespace(
        config=SimpleNamespace(patch_size=None),
        clear_cache=Mock(),
        post_quant_conv=lambda z: z,
        decoder=decoder,
        _feat_map=[],
    )
    callback = Mock(side_effect=RuntimeError("consumer failed") if fail_callback else None)
    z = torch.zeros(1, 3, 6, 2, 2)
    if rank == 0 and fail_callback:
        with pytest.raises(RuntimeError, match="consumer failed"):
            wan_spatial_shard.spatial_shard_decode(
                vae, z, group=None, on_chunk=callback, temporal_chunk_size=chunk_size
            )
    else:
        assert (
            wan_spatial_shard.spatial_shard_decode(
                vae, z, group=None, on_chunk=callback, temporal_chunk_size=chunk_size
            )
            is None
        )
    expected_chunks = 1 + (z.shape[2] - 1 + chunk_size - 1) // chunk_size
    assert len(references) == expected_chunks
    assert callback.call_count == (0 if rank else 1 if fail_callback else expected_chunks)
    assert vae.clear_cache.call_count == 2


@pytest.mark.parametrize("rank", [0, 1])
@torch.no_grad()
def test_distributed_small_latent_callback_ownership(vae, monkeypatch, rank):
    vae.is_distributed_enabled = lambda: True
    vae.distributed_executor = SimpleNamespace(group=None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda **kwargs: rank)
    callback = Mock()
    vae.decode_with_chunks(torch.zeros(1, 2, 2, 2, 2), on_chunk=callback)
    assert callback.call_count == (2 if rank == 0 else 0)


@pytest.mark.parametrize(
    "level,world_size,override,expected",
    [
        ("off", 4, None, 1),
        ("lossless", 2, None, 1),
        ("channels_last", 2, None, 2),
        ("channels_last", 4, None, 4),
        ("channels_last", 8, None, 4),
        ("channels_last", 8, 8, 8),
        ("channels_last", 16, None, 4),
        ("off", 4, 2, 2),
        ("lossless", 4, 4, 4),
    ],
)
def test_spatial_automatic_chunk_size(monkeypatch, level, world_size, override, expected):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import REPORT_ATTR, WanVaeFastPathReport

    # Exercise the frame loop after deferred installation, including overrides.
    def install(vae, *args, **kwargs):
        setattr(vae, REPORT_ATTR, WanVaeFastPathReport(level=level, installed=level != "off"))

    monkeypatch.setattr(wan_spatial_shard, "install_wan_spatial_shard_decode", install)
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (0, world_size))
    chunks = []
    decoder = torch.nn.Module()
    decoder.forward = lambda x, **kwargs: x
    vae = SimpleNamespace(
        config=SimpleNamespace(patch_size=None),
        clear_cache=Mock(),
        post_quant_conv=lambda z: z,
        decoder=decoder,
        _feat_map=[],
    )
    wan_spatial_shard.spatial_shard_decode(
        vae,
        torch.zeros(1, 3, 10, 2, 2),
        group=None,
        on_chunk=lambda x: chunks.append(x.shape[2]),
        temporal_chunk_size=override,
    )
    assert chunks == [1, *[min(expected, 10 - i) for i in range(1, 10, expected)]]


def _bare_distributed_vae(monkeypatch, *, mode, use_tiling, world_size=2):
    vae = DistributedAutoencoderKLWan.__new__(DistributedAutoencoderKLWan)
    torch.nn.Module.__init__(vae)
    vae.use_tiling = use_tiling
    vae.use_slicing = False
    vae.tile_sample_min_height = vae.tile_sample_min_width = 2
    vae.spatial_compression_ratio = 2
    vae.distributed_executor = SimpleNamespace(group=None, parallel_mode=mode, parallel_size=2, execute=Mock())
    monkeypatch.setattr(vae, "is_distributed_enabled", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kwargs: world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda **kwargs: 0)
    return vae


@pytest.mark.parametrize("use_tiling", [True, False])
@pytest.mark.parametrize("mode", ["spatial_shard_height", "spatial_shard_width"])
@pytest.mark.parametrize("temporal_chunk_size", [None, 1, 4])
@pytest.mark.parametrize("latent_extent", [1, 2, 3])
def test_decode_forwards_spatial_temporal_chunk_override(
    monkeypatch, mode, use_tiling, temporal_chunk_size, latent_extent
):
    vae = _bare_distributed_vae(monkeypatch, mode=mode, use_tiling=use_tiling)
    vae.spatial_temporal_chunk_size = temporal_chunk_size
    # Exercise spatial dispatch below, at, and above the native tiling threshold.
    vae.tile_sample_min_height = vae.tile_sample_min_width = 4
    z = torch.zeros(1, 2, 6, latent_extent, latent_extent)
    sample = torch.ones(1, 3, 6, 4, 4)
    decode = Mock(return_value=SimpleNamespace(sample=sample))
    monkeypatch.setattr(wan_spatial_shard, "spatial_shard_decode", decode)

    # Exercise the public non-streaming entry point, which dispatches before tiled_decode.
    assert vae.decode(z).sample is sample

    decode.assert_called_once_with(
        vae,
        z,
        group=None,
        return_dict=True,
        split_dim=mode.removeprefix("spatial_shard_"),
        temporal_chunk_size=temporal_chunk_size,
    )


@pytest.mark.parametrize("use_tiling", [True, False])
@pytest.mark.parametrize("mode", ["spatial_shard_height", "spatial_shard_width", "tile"])
@pytest.mark.parametrize("latent_extent", [1, 2, 3])
def test_distributed_chunked_routing(monkeypatch, mode, use_tiling, latent_extent):
    # use_tiling=False is a fresh serving instance: the registry no longer forces tiling for spatial_shard_*.
    vae = _bare_distributed_vae(monkeypatch, mode=mode, use_tiling=use_tiling)
    decode = Mock()
    monkeypatch.setattr(wan_spatial_shard, "spatial_shard_decode", decode)
    temporal = Mock()
    monkeypatch.setattr(vae, "_decode_temporal", temporal)
    callback = Mock()
    vae.tile_sample_min_height = vae.tile_sample_min_width = 4
    z = torch.zeros(1, 2, 2, latent_extent, latent_extent)
    if mode == "tile" and use_tiling and latent_extent > 2:
        with pytest.raises(ValueError, match="require spatial-shard"):
            vae.decode_with_chunks(z, on_chunk=callback)
        decode.assert_not_called()
    elif mode == "tile":
        assert vae.decode_with_chunks(z, on_chunk=callback) is None
        decode.assert_not_called()
        temporal.assert_called_once_with(z, on_chunk=callback)
    else:
        assert vae.decode_with_chunks(z, on_chunk=callback) is None
        decode.assert_called_once_with(
            vae,
            z,
            group=None,
            return_dict=True,
            split_dim=mode.removeprefix("spatial_shard_"),
            on_chunk=callback,
            temporal_chunk_size=None,
        )
        temporal.assert_not_called()


@pytest.mark.parametrize("large", [True, False])
@pytest.mark.parametrize("mode", ["spatial_shard_height", "spatial_shard_width"])
def test_partial_vae_group_decode_falls_back_to_tile_parallel(monkeypatch, mode, large):
    # vae_patch_parallel_size=2 inside a 4-rank DiT group cannot shard; without native tiling a
    # large latent must still take the tile-parallel executor rather than a full decode per rank.
    vae = _bare_distributed_vae(monkeypatch, mode=mode, use_tiling=False, world_size=4)
    decode = Mock()
    monkeypatch.setattr(wan_spatial_shard, "spatial_shard_decode", decode)
    temporal = Mock()
    monkeypatch.setattr(vae, "_decode_temporal", temporal)
    merged = torch.ones(1, 3, 1, 4, 4)
    vae.distributed_executor.execute.return_value = merged
    z = torch.zeros(1, 2, 1, 2, 2) if large else torch.zeros(1, 2, 1, 1, 1)

    out = vae._decode(z, return_dict=False)

    decode.assert_not_called()
    if large:
        vae.distributed_executor.execute.assert_called_once()
        assert out[0] is merged
        temporal.assert_not_called()
    else:
        vae.distributed_executor.execute.assert_not_called()
        temporal.assert_called_once_with(z, return_dict=False)


@pytest.mark.parametrize("patch_size", [None, 2])
@pytest.mark.parametrize("return_dict", [False, True])
@torch.no_grad()
def test_decode_temporal_keep_cache_uses_fast_path_and_matches_reference(vae, monkeypatch, patch_size, return_dict):
    from vllm_omni.diffusion.distributed.autoencoders import autoencoder_kl_wan as wan_mod
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import decode_frames, install_wan_vae_fastpath

    if patch_size is not None:
        vae = OmniAutoencoderKLWan.from_config(vae.config, patch_size=patch_size, out_channels=12).eval()
    z = torch.randn(1, 2, 5, 2, 2)
    expected = AutoencoderKLWan._decode(vae, z).sample

    report = install_wan_vae_fastpath(vae, level="lossless")
    assert report.installed

    calls: list[tuple[bool, bool, int]] = []

    def spy_decode_frames(model, latents, *, keep_cache: bool = False, first_chunk: bool = True):
        calls.append((keep_cache, first_chunk, latents.shape[2]))
        return decode_frames(model, latents, keep_cache=keep_cache, first_chunk=first_chunk)

    monkeypatch.setattr(wan_mod, "decode_frames", spy_decode_frames)

    for _ in range(2):
        vae.clear_cache()
        windows = []
        for idx, span in enumerate((slice(0, 2), slice(2, 4), slice(4, 5))):
            out = vae._decode_temporal(
                z[:, :, span],
                keep_cache=True,
                first_chunk=(idx == 0),
                return_dict=return_dict,
            )
            sample = out.sample if return_dict else out[0]
            windows.append(sample)
            assert any(entry is not None for entry in vae._feat_map)
        assert [w.shape[2] for w in windows] == [3, 4, 2]
        assert torch.equal(torch.cat(windows, dim=2), expected)

    assert calls == [(True, True, 2), (True, False, 2), (True, False, 1)] * 2


@pytest.mark.parametrize("keep_cache", [False, True])
@torch.no_grad()
def test_decode_frames_error_preserves_or_clears_cache_by_mode(vae, monkeypatch, keep_cache):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import decode_frames

    vae.clear_cache()
    _ = vae._decode_temporal(torch.randn(1, 2, 1, 2, 2), keep_cache=True, first_chunk=True, return_dict=False)
    assert any(entry is not None for entry in vae._feat_map)

    def boom(*_args, **_kwargs):
        raise RuntimeError("decoder boom")

    monkeypatch.setattr(vae.decoder, "forward", boom)
    with pytest.raises(RuntimeError, match="decoder boom"):
        decode_frames(vae, torch.randn(1, 2, 1, 2, 2), keep_cache=keep_cache, first_chunk=False)

    has_cached = any(entry is not None for entry in vae._feat_map)
    assert has_cached is keep_cache
