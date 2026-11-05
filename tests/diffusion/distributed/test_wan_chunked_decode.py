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
@pytest.mark.parametrize("fast_path", [False, True])
@pytest.mark.parametrize("return_dict", [False, True])
@torch.no_grad()
def test_small_decode_after_spatial_install(vae, monkeypatch, rank, fast_path, return_dict):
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
    produce_output = rank == 0

    def gather(x, **kwargs):
        gathers.append(x.shape)
        return x if produce_output else x.new_zeros(0)

    monkeypatch.setattr(wan_spatial_shard, "gather_and_trim_extent", gather)
    wan_spatial_shard.install_wan_spatial_shard_decode(vae, group)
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
    chunks = []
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

    vae = SimpleNamespace(
        config=SimpleNamespace(patch_size=None),
        clear_cache=Mock(),
        post_quant_conv=lambda z: z,
        decoder=decode,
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
        ("channels_last", 8, None, 8),
        ("channels_last", 16, None, 8),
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
    vae = SimpleNamespace(
        config=SimpleNamespace(patch_size=None),
        clear_cache=Mock(),
        post_quant_conv=lambda z: z,
        decoder=lambda x, **kwargs: x,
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


@pytest.mark.parametrize("mode", ["spatial_shard_height", "spatial_shard_width", "tile"])
def test_distributed_chunked_routing(monkeypatch, mode):
    vae = DistributedAutoencoderKLWan.__new__(DistributedAutoencoderKLWan)
    torch.nn.Module.__init__(vae)
    vae.use_tiling = True
    vae.use_slicing = False
    vae.tile_sample_min_height = vae.tile_sample_min_width = 2
    vae.spatial_compression_ratio = 2
    vae.distributed_executor = SimpleNamespace(group=None, parallel_mode=mode, parallel_size=2)
    monkeypatch.setattr(vae, "is_distributed_enabled", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kwargs: 2)
    decode = Mock()
    monkeypatch.setattr(wan_spatial_shard, "spatial_shard_decode", decode)
    callback = Mock()
    z = torch.zeros(1, 2, 2, 2, 2)
    if mode == "tile":
        with pytest.raises(ValueError, match="require spatial-shard"):
            vae.decode_with_chunks(z, on_chunk=callback)
        decode.assert_not_called()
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


def test_registry_configures_wan_spatial_temporal_chunk_size(monkeypatch, mocker):
    from torch import nn

    from vllm_omni.diffusion import registry
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import DistributedVaeExecutor

    vae = DistributedAutoencoderKLWan.__new__(DistributedAutoencoderKLWan)
    nn.Module.__init__(vae)
    vae.distributed_executor = mocker.Mock(spec=DistributedVaeExecutor)

    class Pipeline(nn.Module):
        def __init__(self, od_config):
            super().__init__()
            self.vae = vae

    monkeypatch.setattr(registry.DiffusionModelRegistry, "_try_load_model_cls", lambda _: Pipeline)
    monkeypatch.setattr(registry, "_apply_wan_vae_fastpath_if_enabled", lambda *args: None)
    config = OmniDiffusionConfig(
        model_class_name="test_wan_vae",
        vae_fast_path="off",
        vae_spatial_temporal_chunk_size=2,
        parallel_config=DiffusionParallelConfig(vae_patch_parallel_size=2, vae_parallel_mode="spatial_shard_width"),
    )
    assert registry.initialize_model(config).vae.spatial_temporal_chunk_size == 2
    vae.distributed_executor.set_parallel_size.assert_called_once_with(2, mode="spatial_shard_width")


@pytest.mark.parametrize("split_dim", ["height", "width"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("chunk_size", [None, 4])
@pytest.mark.parametrize("api", ["tuple", "dict", "chunks"])
@torch.no_grad()
def test_spatial_decode_batches_below_tile_threshold(vae, monkeypatch, split_dim, rank, chunk_size, api):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
        install_wan_vae_fastpath,
        is_installed,
    )

    distributed = DistributedAutoencoderKLWan.from_config(vae.config).eval()
    distributed.load_state_dict(vae.state_dict())
    distributed.enable_tiling(tile_sample_min_height=8, tile_sample_min_width=8)
    distributed.distributed_executor = SimpleNamespace(
        group=object(), parallel_size=2, parallel_mode=f"spatial_shard_{split_dim}"
    )
    distributed.is_distributed_enabled = lambda: True
    distributed.spatial_temporal_chunk_size = chunk_size
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kwargs: 2)
    monkeypatch.setattr(wan_spatial_shard, "_rank_world", lambda group: (rank, 2))
    # Keep the real VAE, fast-path installer, temporal schedule and cache logic;
    # isolate communication so this regression executes in the CPU CI job.
    monkeypatch.setattr(wan_spatial_shard, "_patch_decoder_modules", lambda *args: None)
    monkeypatch.setattr(wan_spatial_shard, "split_for_parallel_decode", lambda x, **kwargs: (x, x.shape[-2]))
    monkeypatch.setattr(
        wan_spatial_shard, "gather_and_trim_extent", lambda x, **kwargs: x if rank == 0 else x.new_zeros(0)
    )
    assert not install_wan_vae_fastpath(distributed, level="channels_last").installed

    calls = []
    handle = distributed.decoder.register_forward_pre_hook(lambda module, args: calls.append(args[0].shape[2]))
    try:
        # Cold small request, exact boundary, large request, then small again.
        for extent in (2, 4, 5, 2):
            z = torch.randn(1, 2, 6, extent, extent)
            expected = vae.decode(z).sample
            calls.clear()
            if api == "chunks":
                chunks = []
                distributed.decode_with_chunks(z, on_chunk=chunks.append)
                actual = torch.cat(chunks, dim=2) if rank == 0 else z.new_zeros(0)
                if rank != 0:
                    assert chunks == []
            else:
                result = distributed.decode(z, return_dict=api == "dict")
                actual = result.sample if api == "dict" else result[0]
            assert calls == ([1, 2, 2, 1] if chunk_size is None else [1, 4, 1])
            assert is_installed(distributed)
            assert all(entry is None for entry in distributed._feat_map)
            if rank == 0:
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
            else:
                assert actual.shape == (0,)
    finally:
        handle.remove()


@pytest.mark.parametrize(
    "mode,tiling,parallel_size",
    [
        ("tile", True, 2),
        ("spatial_shard_width", False, 2),
        ("spatial_shard_width", True, 1),
        ("spatial_shard_width", True, 4),
    ],
)
@torch.no_grad()
def test_small_decode_preserves_non_spatial_dispatch(vae, monkeypatch, mode, tiling, parallel_size):
    distributed = DistributedAutoencoderKLWan.from_config(vae.config).eval()
    distributed.load_state_dict(vae.state_dict())
    distributed.use_tiling = tiling
    distributed.distributed_executor = SimpleNamespace(group=None, parallel_size=parallel_size, parallel_mode=mode)
    distributed.is_distributed_enabled = lambda: tiling and parallel_size > 1
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kwargs: 2)
    z = torch.randn(1, 2, 3, 2, 2)
    monkeypatch.setattr(distributed, "tiled_decode", Mock(side_effect=AssertionError("unexpected tiled decode")))
    torch.testing.assert_close(distributed.decode(z).sample, vae.decode(z).sample, rtol=0, atol=0)
