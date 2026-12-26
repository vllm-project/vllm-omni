# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the Vidu S3 W4A8 tile candidates and weight expansion."""

from __future__ import annotations

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import W4A8_TILES, _prune_w4a8_tiles, expand_w4a8_weight
from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import (
    GROUPED_TILES,
    _prune_grouped_tiles,
    expert_tile_rows,
    expert_tuning_rows,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _tile(config) -> tuple[int, ...]:
    kwargs = config.kwargs
    return (kwargs.get("BLOCK_M", 0), kwargs["BLOCK_N"], kwargs["BLOCK_K"], config.num_warps, config.num_stages)


needs_triton = pytest.mark.skipif(not HAS_TRITON, reason="tile candidates are triton.Config objects")


@needs_triton
@pytest.mark.parametrize(
    ("rows", "padded_k", "previous"),
    [
        (4096, 4096, (64, 128, 128, 8, 3)),
        (1024, 4096, (64, 128, 128, 8, 3)),
        (64, 1024, (64, 64, 128, 4, 3)),
        (64, 4096, (32, 64, 128, 4, 3)),
        (32, 4096, (16, 64, 128, 4, 3)),
        (256, 128, (64, 128, 64, 8, 3)),
    ],
)
def test_w4a8_tiles_keep_the_previous_choice(rows: int, padded_k: int, previous: tuple[int, ...]) -> None:
    """Tuning starts from the old hand-written tile and never offers an invalid one."""
    kept = [_tile(config) for config in _prune_w4a8_tiles(W4A8_TILES, {"ROW_BUCKET": rows, "PADDED_K": padded_k})]
    assert previous in kept
    for block_m, _, block_k, _, _ in kept:
        assert block_m <= max(16, rows)
        assert block_k <= padded_k
        assert not block_k == padded_k == 128


@needs_triton
@pytest.mark.parametrize("padded_k", [128, 512, 4096])
def test_grouped_tiles_skip_the_single_step_k_loop(padded_k: int) -> None:
    kept = [_tile(config) for config in _prune_grouped_tiles(GROUPED_TILES, {"PADDED_K": padded_k})]
    assert (0, 64, 64, 4, 3) in kept
    if padded_k > 128:
        assert (0, 64, 128, 4, 3) in kept
    else:
        assert all(block_k == 64 for _, _, block_k, _, _ in kept)


def _grouped_key(rows: int, experts: int) -> tuple[int, int]:
    return 1 << (rows - 1).bit_length(), expert_tile_rows(rows, experts)


@pytest.mark.parametrize(("limit", "experts"), [(1, 8), (100, 8), (4608 * 8, 256), (20000, 256)])
def test_expert_tuning_rows_reach_every_autotune_key(limit: int, experts: int) -> None:
    """Warm-up rows must cover the (row bucket, BLOCK_M) key of every routed row count up to the limit."""
    tuned = expert_tuning_rows(limit, experts)
    tuned_keys = {_grouped_key(rows, experts) for rows in tuned}
    assert len(tuned_keys) == len(tuned)
    assert {_grouped_key(rows, experts) for rows in range(1, limit + 1)} <= tuned_keys


def test_expand_w4a8_weight_follows_the_packed_kernel_addressing() -> None:
    """Each INT8 value is the nibble the packed kernel reads for (n, k), signed and scaled by its group."""
    n, padded_k = 5, 256
    generator = torch.Generator().manual_seed(0)
    weight = torch.randint(0, 256, (n, padded_k // 2), generator=generator, dtype=torch.uint8)
    group_scale = torch.randint(0, 256, (n, padded_k // 16), generator=generator, dtype=torch.uint8)
    expected = torch.empty((n, padded_k), dtype=torch.int8)
    for row in range(n):
        for k in range(padded_k):
            byte = int(weight[row, (k // 128) * 64 + k % 64])
            nibble = (byte >> (((k % 128) // 64) * 4)) & 15
            magnitude = (nibble & 7) * int(group_scale[row, k // 16])
            value = -magnitude if nibble & 8 else magnitude
            # Narrowing keeps the low byte, like the kernel's int32 -> int8 cast.
            expected[row, k] = (value + 128) % 256 - 128
    assert torch.equal(expand_w4a8_weight(weight, group_scale), expected)


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 0), (12, 0)])
def test_editing_fc2_row_buckets(monkeypatch, capability):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import utils as vidu_utils
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    platform = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda index: capability)
    monkeypatch.setattr(vidu_utils, "current_omni_platform", platform)
    device = torch.device("cuda:1")
    rows = (516, 576, 768, 1024, 1032, 1152, 1536, 2048)
    default = [1024] * 4 + [2048] * 4
    split = [576, 576, 1024, 1024, 1152, 1152, 1536, 2048]
    assert [gemm._dense_row_bucket(m, 24576, device) for m in rows] == (split if capability == (12, 0) else default)
    assert [gemm._dense_row_bucket(m, 4096, device) for m in rows] == default
    platform.is_cuda = lambda: False
    assert [gemm._dense_row_bucket(m, 24576, device) for m in rows] == default


@needs_triton
def test_sm120_candidates_and_fallbacks(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import utils as vidu_utils
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    platform = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda index: (12, 0) if index else (8, 6))
    monkeypatch.setattr(vidu_utils, "current_omni_platform", platform)
    args = dict(QUANTIZED=SimpleNamespace(device=torch.device("cuda:1")), ROW_BUCKET=1024, PADDED_K=4096)
    assert {_tile(c) for c in _prune_w4a8_tiles(W4A8_TILES, args)} == {
        (16, 128, 128, 4, 4),
        (64, 64, 64, 4, 3),
        (128, 128, 128, 8, 3),
        (128, 256, 64, 8, 3),
    }
    assert {_tile(c) for c in _prune_grouped_tiles(GROUPED_TILES, args)} == {(0, 64, 64, 4, 3), (0, 128, 64, 4, 4)}
    configs = [*gemm.INT8_TILES, gemm._SM120_INT8_BASELINE]
    tuned = gemm._prune_int8_tiles(configs, args)
    assert len(tuned) == 4 and gemm._SM120_INT8_BASELINE in tuned
    for rows in (1, 16, 32, 64, 128):
        for k in (128, 512, 4096):
            kept = _prune_w4a8_tiles(W4A8_TILES, dict(args, ROW_BUCKET=rows, PADDED_K=k))
            assert kept and all(c.kwargs["BLOCK_K"] < k for c in kept)
    args["QUANTIZED"] = SimpleNamespace(device=torch.device("cuda:0"))
    assert _prune_w4a8_tiles(W4A8_TILES, args) == W4A8_TILES
    assert _prune_grouped_tiles(GROUPED_TILES, args) == GROUPED_TILES
    assert gemm._prune_int8_tiles(configs, args) == gemm.INT8_TILES


@needs_triton
def test_sm80_pro_tiles_and_editing_buckets(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import utils as vidu_utils
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    platform = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda index: (8, 0))
    monkeypatch.setattr(vidu_utils, "current_omni_platform", platform)
    device = torch.device("cuda:0")
    args = dict(QUANTIZED=SimpleNamespace(device=device), ROW_BUCKET=512, PADDED_K=4096)
    assert {_tile(c) for c in _prune_w4a8_tiles(W4A8_TILES, args)} == {
        (16, 128, 128, 4, 4),
        (32, 128, 128, 4, 3),
        (64, 64, 64, 4, 3),
        (64, 128, 128, 4, 4),
        (64, 256, 128, 8, 3),
        (128, 256, 64, 8, 3),
    }
    assert {_tile(c) for c in _prune_grouped_tiles(GROUPED_TILES, args)} == {(0, 128, 128, 4, 3), (0, 128, 64, 4, 4)}
    configs = [*gemm.INT8_TILES, gemm._SM120_INT8_BASELINE]
    tuned = gemm._prune_int8_tiles(configs, args)
    assert {(c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.num_warps, c.num_stages) for c in tuned} == {
        (128, 64, 4, 3),
        (64, 128, 4, 3),
        (64, 64, 4, 4),
    }
    caption = dict(args, ROW_BUCKET=128, N=4096, PADDED_K=1024)
    assert [_tile(c) for c in _prune_w4a8_tiles(W4A8_TILES, caption)] == [(64, 128, 128, 4, 4)]
    rows = (256, 257, 320, 321, 384, 385, 512)
    assert [gemm._dense_row_bucket(m, 24576, device) for m in rows] == [256, 320, 320, 384, 384, 512, 512]
    assert gemm._dense_row_bucket(288, 4096, device) == 512
    platform.is_cuda = lambda: False
    assert gemm._dense_row_bucket(288, 24576, device) == 512
    assert _prune_w4a8_tiles(W4A8_TILES, args) == W4A8_TILES
    assert _prune_grouped_tiles(GROUPED_TILES, args) == GROUPED_TILES
    assert gemm._prune_int8_tiles(configs, args) == gemm.INT8_TILES


@needs_triton
def test_hopper_pro_gemm_tiles(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import utils as vidu_utils
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    device = torch.device("cuda:0")
    platform = SimpleNamespace(is_cuda=lambda: True, is_rocm=lambda: False, get_device_capability=lambda index: (9, 0))
    monkeypatch.setattr(vidu_utils, "current_omni_platform", platform)
    monkeypatch.setattr(gemm, "current_omni_platform", platform)
    args = dict(QUANTIZED=SimpleNamespace(device=device), ROW_BUCKET=512, N=4096, PADDED_K=24576)
    assert {_tile(c) for c in _prune_w4a8_tiles(W4A8_TILES, args)} == {
        (16, 128, 128, 4, 4),
        (64, 128, 128, 4, 4),
        (128, 256, 64, 8, 3),
    }
    assert gemm._dense_row_bucket(448, 24576, device) == 448
    assert gemm._dense_row_bucket(449, 24576, device) == 512
    assert gemm._dense_row_bucket(448, 4096, device) == 512
    for n, k in ((512, 4096), (4096, 512)):
        for bm, expected in ((32, (0, 128, 64, 4, 4)), (64, (0, 128, 128, 4, 3))):
            grouped = dict(args, N=n, PADDED_K=k, BLOCK_M=bm)
            assert [_tile(c) for c in _prune_grouped_tiles(GROUPED_TILES, grouped)] == [expected]
    assert _prune_grouped_tiles(GROUPED_TILES, dict(grouped, BLOCK_M=16)) == GROUPED_TILES
    assert _prune_grouped_tiles(GROUPED_TILES, dict(grouped, N=1024)) == GROUPED_TILES

    assert gemm._int8_tile(1032, 21760, 128, device) == (64, 128, 128, 4, 3, 0)
    assert gemm._int8_tile(1032, 21760, 128, device, 4096) == (64, 128, 128, 4, 3, 0)
    assert gemm._int8_tile(1032, 4096, 64, device, 10880) == (64, 64, 64, 4, 4, 0)
    assert gemm._int8_tile(2048, 4096, 64, device, 10880) == (128, 64, 64, 4, 3, 0)
    assert gemm._int8_tile(4128, 4096, 64, device, 10880) == (128, 64, 64, 4, 3, 0)
    assert gemm._int8_tile(1032, 4096, 64, device, 4096) == (64, 128, 64, 4, 3, 0)
    assert gemm._int8_tile(25, 21760, 128, device, 4096) == (16, 64, 128, 4, 3, 0)


def test_warm_up_gemm_tiles_visits_packed_shapes_once(monkeypatch):
    """Exercise the real warm-up loop with shape-only activations and CPU weights."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone
    from vllm_omni.diffusion.models.vidu_s3 import utils as vidu_utils
    from vllm_omni.diffusion.models.vidu_s3.layers import GroupedW4A8Linear, W4A8Linear

    model = moe_backbone.ViduS3MoEBackbone.__new__(moe_backbone.ViduS3MoEBackbone)
    torch.nn.Module.__init__(model)
    model.device, model.dtype = torch.device("cuda"), torch.bfloat16
    model.add_module("fc2", W4A8Linear(24576, 16))
    model.add_module("duplicate", W4A8Linear(24576, 16))
    projection = W4A8Linear(128, 16)
    projection.use_int8_weight()
    model.add_module("projection", projection)
    moe = moe_backbone.MoE(hidden=128, experts=4, expert_hidden=256, top_k=2)
    model.add_module("moe", moe)
    platform = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda index: (9, 0))
    monkeypatch.setattr(vidu_utils, "current_omni_platform", platform)
    tensors = SimpleNamespace(
        uint8=torch.uint8,
        int32=torch.int32,
        randn=lambda *shape, **kwargs: torch.empty(shape, device="meta", dtype=kwargs["dtype"]),
        randint=lambda high, shape, **kwargs: torch.empty(shape, device="meta", dtype=kwargs["dtype"]),
    )
    monkeypatch.setattr(moe_backbone, "torch", tensors)
    monkeypatch.setattr(moe_backbone, "dispatch", lambda indices, experts: (indices.shape, experts))
    dense_rows: list[int] = []
    grouped: list[tuple[int, int]] = []

    def dense_forward(layer, x):
        assert layer.weight.dtype == torch.uint8 and x.shape[1] == 24576
        dense_rows.append(len(x))

    def grouped_forward(layer, x, routing):
        assert routing == ((len(x), 1), 4)
        grouped.append((layer.in_features, len(x)))

    monkeypatch.setattr(W4A8Linear, "forward", dense_forward)
    monkeypatch.setattr(GroupedW4A8Linear, "forward", grouped_forward)
    model.warm_up_gemm_tiles(dense_rows=512, expert_tokens=128)
    expected = [1, 2, 4, 8]
    for bucket in (16, 32, 64, 128, 256, 448, 512):
        expected.extend((bucket, bucket - 1))
    assert dense_rows == expected
    assert grouped == [(k, rows) for k in (128, 256) for rows in expert_tuning_rows(256, 4)]

    model.use_int8_expert_weights()
    grouped.clear()
    model.warm_up_gemm_tiles(dense_rows=512, expert_tokens=128)
    assert not grouped
    assert dense_rows == expected * 2


def test_ascend_g16_cache_loads_column_sharded_tp4_x_qkv(tmp_path, monkeypatch):
    """Read a legacy rank-major G16 cache using the current Pro attention layout."""
    import hashlib
    import json
    import sys
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone
    from vllm_omni.platforms.npu.models.vidu_s3 import load_native_w4_cache

    monkeypatch.setattr(moe_backbone, "build_vidu_attention", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(moe_backbone.dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(moe_backbone.dist, "get_rank", lambda group: 2)
    attention = moe_backbone.MoEAttention(128, 4, 1, avatar=True, last=False, tp_group=object())
    assert attention.x_qkv.tp_partition == "column"
    assert attention.x_qkv.weight.shape == (96, 64)

    index = tmp_path / "model.safetensors.index.json"
    index.write_text("{}")
    cache = tmp_path / "ascend_g16"
    cache.mkdir()
    packed = torch.arange(4 * 128 * 12, dtype=torch.int32).view(4, 128, 12)
    packed.numpy().tofile(cache / "x_qkv.weight.i32")
    entry = {
        "checkpoint_shape": [4, 96, 64],
        "vendor_shape": [4, 128, 12],
        "filename": "x_qkv.weight.i32",
        "max_group_scale": 15,
    }
    manifest = {
        "schema": 1,
        "source_index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "weights": {"x_qkv.weight": entry},
    }
    (cache / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda d: "Ascend910B4")),
    )
    load_native_w4_cache(attention, index, tp_rank=2, tp_size=4, device=SimpleNamespace(type="npu"))
    assert attention.x_qkv.weight.dtype == torch.int32
    assert torch.equal(attention.x_qkv.weight, packed[2:3])
