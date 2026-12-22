# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU round trips for chunked weight storage, including quantization scales."""

import pytest
import torch
from torch import nn

from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.offloader import chunked_transport
from vllm_omni.diffusion.offloader import distributed_layerwise_backend as dist_backend
from vllm_omni.diffusion.offloader.chunked_transport import WeightLayout, build_part_manifest, pack_local_shard
from vllm_omni.diffusion.offloader.tensor_utils import (
    flatten_physical_storage,
    physical_storage_numel,
    restore_tensor_storage,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("chunk_bytes", [32, 64])
@pytest.mark.parametrize("layout", list(WeightLayout))
def test_chunk_roundtrip_preserves_scalars_strides_and_padding(mocker, world_size, chunk_bytes, layout):
    # Offset slice with holes: logical flattening loses the stride, while
    # uninitialized physical holes would make transmitted bytes nondeterministic.
    backing = torch.arange(100, dtype=torch.float32)
    sliced = backing[3:63:3].reshape(4, 5)
    weight = torch.arange(48, dtype=torch.float32).reshape(6, 8).t().to(torch.float8_e4m3fn)
    broadcast = torch.arange(5, dtype=torch.float32).unsqueeze(0).expand(4, 5)
    specs = [
        ("weight", weight, False),
        ("weight_scale", nn.Parameter(torch.tensor(0.25), requires_grad=False), False),
        ("input_scale", torch.tensor(0.5), True),
        ("strided_buffer", sliced, True),
        ("broadcast_buffer", broadcast, True),
        ("empty_buffer", torch.empty(0), True),
    ]
    manifests = [
        build_part_manifest(
            specs,
            block_id=0,
            part_id="test",
            weight_shard_size=world_size,
            weight_shard_rank=rank,
            chunk_size_bytes=chunk_bytes,
            alignment_bytes=4,
            layout=layout,
        )
        for rank in range(world_size)
    ]
    flatten = mocker.spy(chunked_transport, "flatten_physical_storage")
    shards = []
    for manifest in manifests:
        flatten.reset_mock()
        shards.append(pack_local_shard(specs, manifest))
        # A transposed weight spanning multiple chunks must be repacked only once.
        assert sum(call.args[0] is weight for call in flatten.call_args_list) == 1
    assert len({manifest.digest for manifest in manifests}) == 1

    names = {meta.name for dm in manifests[0].dtypes for meta in dm.tensors}
    assert names == {name for name, _, _ in specs}
    restored = {}
    for dm in manifests[0].dtypes:
        full = torch.empty(dm.padded_numel, dtype=dm.dtype)
        for chunk in dm.chunks:
            for rank in range(world_size):
                begin = chunk.full_offset + rank * chunk.local_numel
                full[begin : begin + chunk.local_numel].copy_(
                    shards[rank][dm.dtype][chunk.cpu_offset : chunk.cpu_offset + chunk.local_numel]
                )
            padding = full[chunk.full_offset + chunk.valid_numel : chunk.full_offset + chunk.padded_numel]
            assert torch.count_nonzero(padding.float()) == 0
        for meta in dm.tensors:
            restored[meta.name] = torch.as_strided(
                full[meta.offset : meta.offset + meta.numel],
                meta.shape,
                meta.stride,
            )
            if meta.name == "strided_buffer":
                physical = full[meta.offset : meta.offset + meta.numel]
                assert torch.count_nonzero(physical[1::3]) == 0
                assert torch.count_nonzero(physical[2::3]) == 0
            elif meta.name == "broadcast_buffer":
                assert meta.numel == 5

    for name, expected, _ in specs:
        actual = restored[name]
        assert actual.shape == expected.shape
        assert actual.stride() == expected.stride()
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)


def test_chunk_manifest_uses_physical_storage_helpers():
    backing = torch.arange(12, dtype=torch.float32)
    sliced = backing[1:10:2]
    scalar = torch.tensor(3.0)
    specs = [
        ("sliced", sliced, True),
        ("scale", scalar, False),
    ]
    manifest = build_part_manifest(
        specs,
        block_id=0,
        part_id="helpers",
        weight_shard_size=2,
        weight_shard_rank=0,
        chunk_size_bytes=64,
        alignment_bytes=4,
    )
    by_name = {meta.name: meta for dm in manifest.dtypes for meta in dm.tensors}
    assert by_name["scale"].shape == ()
    assert by_name["scale"].stride == ()
    assert by_name["scale"].numel == 1
    assert by_name["sliced"].numel == physical_storage_numel(sliced)
    packed = pack_local_shard(specs, manifest)[torch.float32]
    assert packed[0].item() == pytest.approx(sliced.reshape(-1)[0].item())
    torch.testing.assert_close(
        flatten_physical_storage(sliced),
        sliced.new_tensor([1.0, 0.0, 3.0, 0.0, 5.0, 0.0, 7.0, 0.0, 9.0]),
    )


def test_physical_storage_helpers_handle_broadcast_stride_zero():
    base = torch.arange(8, dtype=torch.bfloat16)
    expanded = base.unsqueeze(0).expand(4, 8)
    assert expanded.stride() == (0, 1)

    flat = flatten_physical_storage(expanded)
    assert flat.numel() == physical_storage_numel(expanded) == 8
    reconstructed = torch.as_strided(flat, size=expanded.shape, stride=expanded.stride())
    assert torch.equal(reconstructed, expanded)

    target = torch.empty(0, dtype=torch.bfloat16)
    restore_tensor_storage(target, expanded, device="cpu")
    assert target.shape == expanded.shape
    assert target.stride() == (0, 1)
    assert target.data_ptr() != expanded.data_ptr()
    assert torch.equal(target, expanded)

    # Scalar expanded across all dimensions: stride == (0, 0)
    scalar_expanded = torch.tensor(3.5, dtype=torch.float32).expand(3, 4)
    flat_scalar = flatten_physical_storage(scalar_expanded)
    assert flat_scalar.numel() == 1
    target_scalar = torch.empty(0, dtype=torch.float32)
    restore_tensor_storage(target_scalar, scalar_expanded, device="cpu")
    assert target_scalar.shape == (3, 4)
    assert target_scalar.stride() == (0, 0)
    assert torch.equal(target_scalar, scalar_expanded)

    # Middle-dimension broadcast: shape == (2, 3, 4), stride == (4, 0, 1)
    mid_expanded = torch.arange(8, dtype=torch.float32).reshape(2, 1, 4).expand(2, 3, 4)
    assert mid_expanded.stride() == (4, 0, 1)
    flat_mid = flatten_physical_storage(mid_expanded)
    assert flat_mid.numel() == physical_storage_numel(mid_expanded) == 8
    target_mid = torch.empty(0, dtype=torch.float32)
    restore_tensor_storage(target_mid, mid_expanded, device="cpu")
    assert target_mid.shape == (2, 3, 4)
    assert target_mid.stride() == (4, 0, 1)
    assert target_mid.data_ptr() != mid_expanded.data_ptr()
    assert torch.equal(target_mid, mid_expanded)

    # Empty expanded tensor and non-broadcast strided slice keep working
    empty_expanded = torch.empty((1, 0), dtype=torch.float32).expand(4, 0)
    assert flatten_physical_storage(empty_expanded).numel() == 0
    target_empty = torch.empty(0, dtype=torch.float32)
    restore_tensor_storage(target_empty, empty_expanded, device="cpu")
    assert target_empty.shape == (4, 0)
    assert target_empty.stride() == empty_expanded.stride()

    strided_slice = torch.arange(12, dtype=torch.float32)[1:10:2]
    target_slice = torch.empty(0, dtype=torch.float32)
    restore_tensor_storage(target_slice, strided_slice, device="cpu")
    assert target_slice.shape == strided_slice.shape
    assert target_slice.stride() == strided_slice.stride()
    assert target_slice.data_ptr() != strided_slice.data_ptr()
    assert torch.equal(target_slice, strided_slice)


def test_mmap_pack_and_copy_handle_broadcast_stride_zero():
    expanded = torch.arange(8, dtype=torch.bfloat16).unsqueeze(0).expand(4, 8)
    scalar_expanded = torch.tensor(3.5, dtype=torch.float32).expand(3, 4)
    cpu_sources, metadata = dist_backend.DistributedLayerwiseOffloadHook._collect_mmap_sources(
        {},
        {"expanded": expanded, "scalar_expanded": scalar_expanded},
        None,
        None,
    )
    assert metadata[torch.bfloat16][0]["numel"] == 8
    assert metadata[torch.bfloat16][0]["stride"] == (0, 1)
    assert metadata[torch.float32][0]["numel"] == 1
    assert metadata[torch.float32][0]["stride"] == (0, 0)

    slot_buffers = {
        dtype: torch.zeros(sum(meta["numel"] for meta in metas), dtype=dtype) for dtype, metas in metadata.items()
    }
    staged = dist_backend.DistributedLayerwiseOffloadHook._pack_mmap_sources(cpu_sources, metadata, slot_buffers)
    for expected, dtype in ((expanded, torch.bfloat16), (scalar_expanded, torch.float32)):
        meta = metadata[dtype][0]
        reconstructed = torch.as_strided(
            staged[dtype][meta["offset"] : meta["offset"] + meta["numel"]],
            size=meta["shape"],
            stride=meta["stride"],
        )
        assert reconstructed.stride() == expected.stride()
        assert torch.equal(reconstructed, expected)

    device_buffers = {
        dtype: torch.zeros(sum(meta["numel"] for meta in metas), dtype=dtype) for dtype, metas in metadata.items()
    }
    dist_backend.DistributedLayerwiseOffloadHook._copy_mmap_sources_to_device(
        cpu_sources, metadata, device_buffers, non_blocking=False
    )
    for expected, dtype in ((expanded, torch.bfloat16), (scalar_expanded, torch.float32)):
        meta = metadata[dtype][0]
        reconstructed = torch.as_strided(
            device_buffers[dtype][meta["offset"] : meta["offset"] + meta["numel"]],
            size=meta["shape"],
            stride=meta["stride"],
        )
        assert reconstructed.stride() == expected.stride()
        assert torch.equal(reconstructed, expected)


@pytest.mark.cuda
def test_mmap_copy_pinned_stride_zero_sources_non_blocking():
    if not dist_backend.current_omni_platform.is_available() or dist_backend.current_omni_platform.device_type == "cpu":
        pytest.skip("accelerator device is required")

    device = torch.device(dist_backend.current_omni_platform.device_type)
    device_mod = torch.get_device_module(device)
    expanded = torch.arange(4, dtype=torch.bfloat16).pin_memory().unsqueeze(0).expand(3, 4)
    scalar_expanded = torch.tensor(3.5, dtype=torch.float32).pin_memory().expand(2, 2)
    assert expanded.is_pinned()
    assert scalar_expanded.is_pinned()

    cpu_sources, metadata = dist_backend.DistributedLayerwiseOffloadHook._collect_mmap_sources(
        {},
        {"expanded": expanded, "scalar_expanded": scalar_expanded},
        None,
        None,
    )
    device_buffers = {
        dtype: torch.zeros(sum(meta["numel"] for meta in metas), dtype=dtype, device=device)
        for dtype, metas in metadata.items()
    }
    copy_stream = device_mod.Stream(device=device)
    with device_mod.stream(copy_stream):
        dist_backend.DistributedLayerwiseOffloadHook._copy_mmap_sources_to_device(
            cpu_sources, metadata, device_buffers, non_blocking=True
        )
    copy_stream.synchronize()

    for expected, dtype in ((expanded, torch.bfloat16), (scalar_expanded, torch.float32)):
        meta = metadata[dtype][0]
        reconstructed = torch.as_strided(
            device_buffers[dtype][meta["offset"] : meta["offset"] + meta["numel"]],
            size=meta["shape"],
            stride=meta["stride"],
        )
        assert reconstructed.shape == expected.shape
        assert reconstructed.stride() == expected.stride()
        assert torch.equal(reconstructed.cpu(), expected)


@pytest.mark.parametrize("kind", ["parameter", "buffer"])
@pytest.mark.parametrize("change", ["dtype", "shape", "stride"])
def test_chunked_hook_validates_transformed_metadata(monkeypatch, kind, change):
    patch_offload_runtime(monkeypatch, dist_backend.current_omni_platform)
    block = nn.Module()
    values = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    if kind == "parameter":
        block.register_parameter("weight", nn.Parameter(values.clone()))
    else:
        block.register_buffer("weight", values.clone())
    transforms = {
        "dtype": lambda tensor: tensor.to(torch.float64),
        "shape": lambda tensor: tensor.reshape(2, 8),
        "stride": lambda tensor: tensor.t(),
    }
    hook = dist_backend.DistributedLayerwiseOffloadHook(
        next_block=block,
        device=torch.device("cpu"),
        dp_group=object(),
        dp_size=2,
        rank=0,
        pin_memory=False,
        tensor_transforms={id(block.weight): transforms[change]},
    )
    if change == "stride":
        hook.initialize_hook(nn.Module())
        assert hook.metadata[torch.float32][0]["shape"] == values.shape
        assert hook.metadata[torch.float32][0]["stride"] == values.t().stride()
    else:
        with pytest.raises(ValueError, match="chunked weight transform changed tensor metadata for 'weight'"):
            hook.initialize_hook(nn.Module())
        # Rejected transforms must fail before the original weights are cleared.
        torch.testing.assert_close(block.weight, values)
