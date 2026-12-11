# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan,
)
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan_video_15 import (
    DistributedAutoencoderKLHunyuanVideo15,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
@pytest.mark.parametrize("benchmark", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_cuda_vae_benchmark_is_scoped(monkeypatch, benchmark, fail):
    from vllm_omni.diffusion.models.hunyuan_image3.layers.nvidia import autoencoder_blocks

    def native_group_norm_silu(x, weight, bias, num_groups, eps):
        return torch.nn.functional.silu(torch.nn.functional.group_norm(x, num_groups, weight, bias, eps))

    monkeypatch.setattr(autoencoder_blocks, "fused_group_norm_silu", native_group_norm_silu)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", not benchmark)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    before = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    block = autoencoder_blocks.ResnetBlock(32, 32)
    assert block.cudnn_benchmark is False
    block.cudnn_benchmark = benchmark
    observed = []

    def record_policy(module, inputs):
        observed.append((torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic))

    block.conv1.register_forward_pre_hook(record_policy)
    block.conv2.register_forward_pre_hook(record_policy)
    if fail:

        def raise_on_conv(x):
            raise RuntimeError("controlled convolution failure")

        monkeypatch.setattr(block.conv1, "forward", raise_on_conv)
        with pytest.raises(RuntimeError, match="controlled convolution failure"):
            block(torch.randn(1, 32, 1, 2, 2))
    else:
        assert block(torch.randn(1, 32, 1, 2, 2)).shape == (1, 32, 1, 2, 2)
    assert observed == [(benchmark, True)] * (1 if fail else 2)
    assert (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) == before


class _TileCodec:
    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., ::2, ::2] + 20

    def decoder(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(x, scale_factor=(1, 2, 2), mode="nearest") + 10


class _DummyDistributedAutoencoderKLHunyuan(_TileCodec, DistributedAutoencoderKLHunyuan):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.tile_latent_min_size = 4
        self.tile_sample_min_size = 8
        self.use_spatial_tiling = False


class _DummyDistributedAutoencoderKLHunyuanVideo15(_TileCodec, DistributedAutoencoderKLHunyuanVideo15):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.tile_latent_min_height, self.tile_latent_min_width = 4, 8
        self.tile_sample_min_height, self.tile_sample_min_width = 8, 16


@pytest.mark.cpu
def test_hunyuan_vae_use_tiling_aliases_spatial_tiling():
    # Verify use_tiling property maps to use_spatial_tiling.
    vae = _DummyDistributedAutoencoderKLHunyuan()

    assert not vae.use_tiling

    vae.use_tiling = True

    assert vae.use_spatial_tiling


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu),
        pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"})),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("method", "dim", "extent"), [("blend_h", -1, 96), ("blend_v", -2, 6), ("blend_t", -3, 3), ("blend_h", -1, 0)]
)
def test_hunyuan_vae_blend_matches_scalar_loop(device, dtype, method, dim, extent):
    if device == "cuda" and not current_omni_platform.is_cuda():
        pytest.skip("Requires CUDA")

    # Non-contiguous views of padded tiles, including a clipped vertical edge.
    vae = _DummyDistributedAutoencoderKLHunyuan()
    generator = torch.Generator().manual_seed(42)
    tiles = torch.randn(2, 1, 3, 4, 8, 103, generator=generator, dtype=dtype)
    a, b = tiles.to(device)[..., :98]
    if dim == -2:
        b = b[..., :5, :]
    expected = b.clone()
    length = min(a.size(dim), b.size(dim), extent)
    for i in range(length):
        previous = a.select(dim, i - length)
        current = expected.select(dim, i)
        current.copy_(previous * (1 - i / length) + current * (i / length))

    result = getattr(vae, method)(a, b, extent)
    assert result is b
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("vae_type", "latent_width"),
    [(_DummyDistributedAutoencoderKLHunyuan, 6), (_DummyDistributedAutoencoderKLHunyuanVideo15, 12)],
)
@pytest.mark.parametrize("encode", [False, True], ids=["decode", "encode"])
@pytest.mark.parametrize("overlap", [0.0, 0.25])
def test_hunyuan_tiles_match_full_frame(vae_type, latent_width, encode, overlap):
    vae = vae_type()
    vae.tile_overlap_factor = overlap
    height, width = (12, 2 * latent_width) if encode else (6, latent_width)
    x = torch.arange(3 * height * width, dtype=vae.dtype).reshape(1, 1, 3, height, width)
    if encode:
        tasks, spec = vae.encode_tile_split(x)
        tiles = {task.grid_coord: vae.encode_tile_exec(task) for task in tasks}
        merge = getattr(vae, "encode_tile_merge", vae.tile_merge)
        expected = vae.encoder(x)
    else:
        tasks, spec = vae.tile_split(x)
        tiles = {task.grid_coord: vae.tile_exec(task) for task in tasks}
        merge = vae.tile_merge
        expected = vae.decoder(x)

    if vae_type is _DummyDistributedAutoencoderKLHunyuan:
        out_min = vae.tile_latent_min_size if encode else vae.tile_sample_min_size
        blend = int(out_min * overlap)
        expected_tile_spec = {"blend_extent": blend, "row_limit": out_min - blend}
    else:
        out_h, out_w = (
            (vae.tile_latent_min_height, vae.tile_latent_min_width)
            if encode
            else (vae.tile_sample_min_height, vae.tile_sample_min_width)
        )
        blend_h, blend_w = int(out_h * overlap), int(out_w * overlap)
        expected_tile_spec = {
            "blend_height": blend_h,
            "blend_width": blend_w,
            "row_limit_height": out_h - blend_h,
            "row_limit_width": out_w - blend_w,
        }

    assert spec.split_dims == (3, 4) and spec.grid_shape == (2, 2)
    assert spec.tile_spec == expected_tile_spec
    assert spec.output_dtype == x.dtype and len(tasks) == 4
    torch.testing.assert_close(merge(tiles, spec), expected, rtol=0, atol=0)


@pytest.mark.cpu
def test_hunyuan_video15_encode_blends_tile_seams():
    vae = _DummyDistributedAutoencoderKLHunyuanVideo15()
    vae.tile_overlap_factor = 0.25
    tasks, spec = vae.encode_tile_split(torch.zeros(1, 1, 1, 12, 24))
    assert spec.grid_shape == (2, 2)

    tiles = {task.grid_coord: vae.encode_tile_exec(task) + 4 * task.tile_id for task in tasks}
    output = vae.tile_merge(tiles, spec)

    top = torch.tensor([20.0] * 7 + [22.0] + [24.0] * 4)
    crossing = torch.tensor([20.0] * 7 + [21.0] + [24.0] * 4)
    expected = torch.stack([top] * 3 + [crossing] + [top + 8] * 2)
    torch.testing.assert_close(output, expected[None, None, None], rtol=0, atol=0)
