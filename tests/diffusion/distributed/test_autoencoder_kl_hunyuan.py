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


class _DummyDistributedAutoencoderKLHunyuan(DistributedAutoencoderKLHunyuan):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.tile_latent_min_size = 8
        self.tile_sample_min_size = 8
        self.tile_overlap_factor = 0.25
        self.use_spatial_tiling = False

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def decoder(self, x: torch.Tensor) -> torch.Tensor:
        return x + 10

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        return x + 20


class _DummyDistributedAutoencoderKLHunyuanVideo15(DistributedAutoencoderKLHunyuanVideo15):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.tile_sample_min_height = 8
        self.tile_sample_min_width = 12
        self.tile_latent_min_height = 8
        self.tile_latent_min_width = 12
        self.tile_overlap_factor = 0.25
        self.use_tiling = False

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def decoder(self, x: torch.Tensor) -> torch.Tensor:
        return x + 10

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        return x + 20

    def blend_v(self, _a: torch.Tensor, b: torch.Tensor, _blend_extent: int) -> torch.Tensor:
        return b

    def blend_h(self, _a: torch.Tensor, b: torch.Tensor, _blend_extent: int) -> torch.Tensor:
        return b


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
def test_hunyuan_vae_decode_tiles_round_trip():
    # Validate decode tile split/exec/merge returns expected reconstructed tensor.
    vae = _DummyDistributedAutoencoderKLHunyuan()
    z = torch.arange(144, dtype=torch.float32).reshape(1, 1, 1, 12, 12)

    tile_tasks, grid_spec = vae.tile_split(z)
    decoded_tiles = {task.grid_coord: vae.tile_exec(task) for task in tile_tasks}
    output = vae.tile_merge(decoded_tiles, grid_spec)

    assert grid_spec.split_dims == (3, 4)
    assert grid_spec.grid_shape == (2, 2)
    assert grid_spec.tile_spec == {"blend_extent": 2, "row_limit": 6}
    assert len(tile_tasks) == 4
    assert torch.equal(output, z + 10)


@pytest.mark.cpu
def test_hunyuan_vae_encode_tiles_round_trip():
    # Validate encode tile split/exec/merge returns expected latent tensor.
    vae = _DummyDistributedAutoencoderKLHunyuan()
    x = torch.arange(144, dtype=torch.float32).reshape(1, 1, 1, 12, 12)

    tile_tasks, grid_spec = vae.encode_tile_split(x)
    encoded_tiles = {task.grid_coord: vae.encode_tile_exec(task) for task in tile_tasks}
    output = vae.encode_tile_merge(encoded_tiles, grid_spec)

    assert grid_spec.split_dims == (3, 4)
    assert grid_spec.grid_shape == (2, 2)
    assert grid_spec.tile_spec == {"blend_extent": 2, "row_limit": 6}
    assert len(tile_tasks) == 4
    assert torch.equal(output, x + 20)


@pytest.mark.cpu
def test_hunyuan_video15_vae_decode_tiles_round_trip():
    vae = _DummyDistributedAutoencoderKLHunyuanVideo15()
    z = torch.arange(192, dtype=torch.float32).reshape(1, 1, 1, 12, 16)

    tile_tasks, grid_spec = vae.tile_split(z)
    decoded_tiles = {task.grid_coord: vae.tile_exec(task) for task in tile_tasks}
    output = vae.tile_merge(decoded_tiles, grid_spec)

    assert grid_spec.split_dims == (3, 4)
    assert grid_spec.grid_shape == (2, 2)
    assert grid_spec.tile_spec == {
        "blend_height": 2,
        "blend_width": 3,
        "row_limit_height": 6,
        "row_limit_width": 9,
    }
    assert len(tile_tasks) == 4
    assert torch.equal(output, z + 10)


@pytest.mark.cpu
def test_hunyuan_video15_vae_encode_tiles_round_trip():
    vae = _DummyDistributedAutoencoderKLHunyuanVideo15()
    x = torch.arange(192, dtype=torch.float32).reshape(1, 1, 1, 12, 16)

    tile_tasks, grid_spec = vae.encode_tile_split(x)
    encoded_tiles = {task.grid_coord: vae.encode_tile_exec(task) for task in tile_tasks}
    output = vae.tile_merge(encoded_tiles, grid_spec)

    assert grid_spec.split_dims == (3, 4)
    assert grid_spec.grid_shape == (2, 2)
    assert grid_spec.tile_spec == {
        "blend_height": 2,
        "blend_width": 3,
        "row_limit_height": 6,
        "row_limit_width": 9,
    }
    assert len(tile_tasks) == 4
    assert torch.equal(output, x + 20)
