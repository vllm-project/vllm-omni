# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run inside npu run with torchrun --nproc-per-node=<allocated> -m pytest -q <this file>.

Opt-in exchange benchmark (requires the production symmetric-memory dependencies)::

    npu run --gpus 2 --timeout 20m -- env VLLM_RUN_NPU_BENCHMARK=1 \
        NPU_SHMEM_SYMMETRIC_SIZE=4294967296 \
        torchrun --standalone --nproc-per-node=2 -m pytest -s -q \
        tests/diffusion/distributed/test_ulysses_symmetric_memory_npu.py -k benchmark

Use the same card count for npu run and torchrun; 2/4/8 ranks divide every shape.
Pytest -k can also select dtype/layout IDs, for example 'benchmark and bfloat16
and packed'. Times include fresh output allocation, staging, communication and
layout conversion, without projection/attention. Positive reduction means faster.
S is the local input length; reverse input is [B, WORLD*S, H/WORLD, D].
JUnit properties retain raw samples; when exporting, use a distinct XML path in
each torchrun worker to avoid overwrites, with -o junit_family=legacy.
"""

import json
import math
import os
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from vllm.triton_utils import tl, triton

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.distributed.errors import DistributedExecutionError
from vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu import _tile_offsets

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=2)]

_BENCHMARK_SHAPES = [
    (1, 1024, 16, 64),
    (2, 1024, 16, 64),
    (1, 4096, 32, 128),
    (2, 4096, 32, 128),
    (1, 16384, 32, 128),
    (2, 16384, 32, 128),
]


@triton.jit
def _probe_tile_offsets(indices, result, seq: tl.constexpr, reverse: tl.constexpr, interleave: tl.constexpr):
    # Runtime int32 inputs reproduce program_id/arange's initial width.
    rank = tl.load(indices)
    batch = tl.load(indices + 1)
    peer = tl.load(indices + 2)
    tile = tl.load(indices + 3)
    base, src, dst, mask = _tile_offsets(
        rank, 2, seq, 16384, reverse, 1, 32, batch, peer, tile, 32768 if interleave == 3 else 0, interleave
    )
    c = tl.arange(0, 32)[None, :]
    tl.store(result + c, base)
    tl.store(result + 32 + c, src)
    tl.store(result + 64 + c, dst)
    tl.store(result + 96 + c, mask.to(tl.int64))


@pytest.fixture(scope="module")
def npu_world():
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(minutes=5))
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif("LOCAL_RANK" not in os.environ, reason="Requires a scheduled multi-NPU torchrun job")
@pytest.mark.parametrize(
    "seq, reverse, interleave, coords, expected",
    [
        (65537, False, 1, (1, 0, 1, 65535), (16384, 2147450880, 2147483648)),
        (65537, False, 1, (1, 0, 1, 65536), (16384, 2147483648, 2147500032)),
        (65537, False, 1, (1, 1, 1, 0), (2147532800, 0, 3221274624)),
        (32769, False, 3, (1, 0, 1, 21846), (49152, 2147549184, 894812160)),
        (32769, False, 3, (1, 1, 1, 0), (3221372928, 0, 1610661888)),
        (65537, True, 1, (1, 0, 1, 65536), (1073758208, 1073741824, 2147500032)),
        (65537, True, 1, (1, 1, 1, 0), (3221274624, 0, 2147532800)),
    ],
)
def test_production_tile_offsets_above_int32(npu_world, seq, reverse, interleave, coords, expected):
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    indices = torch.tensor(coords, device=device, dtype=torch.int32)
    result = torch.empty((4, 32), device=device, dtype=torch.int64)
    # Exercise the production address calculation without allocating multi-GiB
    # buffers or dereferencing the old kernel's wrapped negative addresses.
    _probe_tile_offsets[(1,)](indices, result, seq, reverse, interleave)
    actual = result.cpu()
    base, src, dst = expected
    assert torch.equal(actual[0], torch.full((32,), base, dtype=torch.int64))
    assert torch.equal(actual[1], torch.arange(src, src + 32))
    assert torch.equal(actual[2], torch.arange(dst, dst + 32))
    assert actual[3].eq(1).all(), "The overflowing row is valid, so masking cannot prevent the invalid access"


@pytest.mark.skipif("LOCAL_RANK" not in os.environ, reason="Requires a scheduled multi-NPU torchrun job")
def test_production_symmetric_memory_initializes_with_memfabric(npu_world):
    # MemFabric loads HYBM helpers globally. SHMEM must initialize its own
    # device state even when those identically named helpers are loaded first.
    pytest.importorskip("memfabric_hybrid")
    from vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu import NPUUlyssesSymmetricMemory

    workspace = NPUUlyssesSymmetricMemory(4096)
    workspace.close()


@pytest.mark.skipif("LOCAL_RANK" not in os.environ, reason="Requires a scheduled multi-NPU torchrun job")
@pytest.mark.parametrize("layout", ["contiguous", "packed"])
def test_production_symmetric_memory_matches_hccl(npu_world, layout):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
    from vllm_omni.diffusion.distributed.a2a_permute import (
        clear_a2a_permute_workspaces,
        ulysses_o_rev,
        ulysses_qkv_fwd_group,
    )
    from vllm_omni.diffusion.distributed.comm import SeqAllToAll4D

    local_rank = int(os.environ["LOCAL_RANK"])
    world = dist.get_world_size()
    assert world > 1
    group = SimpleNamespace(
        ulysses_group=dist.group.WORLD,
        ulysses_world_size=dist.get_world_size(),
        ulysses_rank=dist.get_rank(),
        ring_world_size=1,
        allgather_world_size=1,
    )
    strategies = [
        UlyssesParallelAttention(group, 2, 1, use_sync, ulysses_a2a_permute=True) for use_sync in (False, True)
    ]
    device = torch.device("npu", local_rank)
    torch.manual_seed(6340 + dist.get_rank())

    def divisible_heads(target):
        return ((target + world - 1) // world) * world

    def assert_bitwise(actual, expected):
        equal = torch.equal(actual.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))
        failed = torch.tensor(int(not equal), device=device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        assert failed.item() == 0, "Symmetric memory/HCCL output differs on at least one rank"

    try:
        with torch.inference_mode():
            # Separate contiguous tensors and packed strided views, GQA,
            # workspace growth, then a smaller request reusing that allocation.
            for batch, seq, heads, kv_heads, dim in [
                (1, 0, divisible_heads(32), divisible_heads(8), 128),  # Hunyuan CFG prefill: joint text only.
                (2, 17, divisible_heads(8), divisible_heads(8), 32),
                (1, 48, divisible_heads(16), divisible_heads(8), 64),
                (1, 513, divisible_heads(30), divisible_heads(30), 128),  # Z-Image's non-power-of-two heads.
                (2, 513, divisible_heads(24), divisible_heads(24), 128),  # Qwen-Image, including a tail tile.
                (1, 9440, divisible_heads(56), divisible_heads(56), 128),
                (1, 0, divisible_heads(32), divisible_heads(8), 128),
                (2, 17, divisible_heads(8), divisible_heads(8), 32),
            ]:
                for strategy in strategies:
                    packed = torch.randn(batch, seq, 3, heads, dim, device=device, dtype=torch.bfloat16)
                    query, key, value = packed.unbind(2)
                    key, value = key[:, :, :kv_heads], value[:, :, :kv_heads]
                    if layout == "contiguous":
                        query, key, value = (tensor.contiguous() for tensor in (query, key, value))
                    metadata = AttentionMetadata(extra={"gate_compress": query})
                    q, k, v, metadata, context = strategy.pre_attention(query, key, value, metadata)
                    for actual, source in zip((q, k, v), (query, key, value)):
                        assert_bitwise(actual, SeqAllToAll4D.apply(dist.group.WORLD, source, 2, 1, False))
                    assert_bitwise(metadata.extra["gate_compress"], q)
                    output = strategy.post_attention(q, context)
                    assert_bitwise(output, query)
                    assert_bitwise(output, SeqAllToAll4D.apply(dist.group.WORLD, q, 1, 2, False))

            # Queue exchanges back-to-back without host synchronization, with
            # one rank arriving late. Compare all supported dtypes to HCCL.
            for index, dtype in enumerate((torch.bfloat16, torch.float16, torch.float32)):
                heads = divisible_heads(8)
                kv_heads = divisible_heads(4)
                packed = torch.randn(1, 17, 3, heads, 32, device=device, dtype=dtype)
                query, key, value = packed.unbind(2)
                key, value = key[:, :, :kv_heads], value[:, :, :kv_heads]
                if layout == "contiguous":
                    query, key, value = (tensor.contiguous() for tensor in (query, key, value))
                expected_qkv = tuple(
                    SeqAllToAll4D.apply(dist.group.WORLD, tensor, 2, 1, False) for tensor in (query, key, value)
                )
                attention_output = torch.randn(1, 17 * world, heads // world, 32, device=device, dtype=dtype)
                expected_reverse = SeqAllToAll4D.apply(dist.group.WORLD, attention_output, 1, 2, False)
                if index == 0 and dist.get_rank() == world - 1:
                    torch.npu.synchronize()
                    time.sleep(0.05)
                actual_qkv = ulysses_qkv_fwd_group(query, key, value, dist.group.WORLD.group_name, world)
                actual_reverse = ulysses_o_rev(attention_output, dist.group.WORLD.group_name, world)
                for actual, expected in zip((*actual_qkv, actual_reverse), (*expected_qkv, expected_reverse)):
                    assert_bitwise(actual, expected)

            other_stream = torch.npu.Stream(device=device)
            with torch.npu.stream(other_stream):
                with pytest.raises(RuntimeError, match="single NPU stream"):
                    ulysses_qkv_fwd_group(query, key, value, dist.group.WORLD.group_name, world)
            try:
                torch.npu.set_device((local_rank + 1) % world)
                with pytest.raises(RuntimeError, match="original NPU device"):
                    ulysses_qkv_fwd_group(query, key, value, dist.group.WORLD.group_name, world)
            finally:
                torch.npu.set_device(local_rank)
    finally:
        clear_a2a_permute_workspaces()


@dataclass(slots=True)
class _SubgroupSPContext:
    ulysses_group: dist.ProcessGroup
    ulysses_world_size: int
    ulysses_rank: int
    ring_world_size: int = 1
    allgather_world_size: int = 1
    allgather_group: dist.ProcessGroup | None = None
    allgather_rank: int = 0
    world_size: int = 1
    rank_in_group: int = 0
    all_gather: Callable[..., torch.Tensor] | None = None


@pytest.mark.skipif("LOCAL_RANK" not in os.environ, reason="Requires a scheduled multi-NPU torchrun job")
@pytest.mark.parametrize("topology", ["contiguous", "strided"])
@pytest.mark.parametrize("layout", ["contiguous", "packed", "mixed"])
def test_production_symmetric_memory_subgroups(npu_world, topology, layout):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
    from vllm_omni.diffusion.distributed.a2a_permute import (
        clear_a2a_permute_workspaces,
        ulysses_o_rev,
        ulysses_qkv_fwd_group,
    )
    from vllm_omni.diffusion.distributed.comm import SeqAllToAll4D
    from vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu import NPUUlyssesSymmetricMemory

    world = dist.get_world_size()
    if world < 4 or world % 2 != 0:
        pytest.skip("Subgroup test requires an even WORLD size >= 4")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    device = torch.device("npu", local_rank)
    half = world // 2
    if topology == "contiguous":
        rank_lists = [list(range(0, half)), list(range(half, world))]
    else:
        rank_lists = [list(range(0, world, 2)), list(range(1, world, 2))]

    groups = [dist.new_group(r) for r in rank_lists]
    sub_pg = groups[0] if rank in rank_lists[0] else groups[1]
    sub_rank = dist.get_rank(sub_pg)
    is_slow_group = rank in rank_lists[0]

    sp_group = _SubgroupSPContext(
        ulysses_group=sub_pg,
        ulysses_world_size=half,
        ulysses_rank=sub_rank,
    )
    strategy = UlyssesParallelAttention(sp_group, 2, 1, False, ulysses_a2a_permute=True)
    torch.manual_seed(7340 + rank)

    def divisible_heads(target):
        return ((target + half - 1) // half) * half

    def assert_bitwise(actual, expected):
        equal = torch.equal(actual.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))
        failed = torch.tensor(int(not equal), device=device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=sub_pg)
        assert failed.item() == 0, f"{topology}/{layout}: subgroup symmetric memory/HCCL output differs"

    try:
        with torch.inference_mode():
            if layout == "contiguous":
                direct_requested = (1 << 20) if is_slow_group else (2 << 20)
                direct_ws = NPUUlyssesSymmetricMemory(direct_requested, group=sub_pg)
                try:
                    size_mismatch = int(
                        direct_ws.capacity_bytes != (2 << 20) or direct_ws.allocation.numel() != (2 << 20)
                    )
                    size_failed = torch.tensor(size_mismatch, device=device)
                    dist.all_reduce(size_failed, op=dist.ReduceOp.MAX)
                    assert size_failed.item() == 0, (
                        f"{topology}: direct subgroup capacity mismatch "
                        f"(capacity={direct_ws.capacity_bytes}, alloc={direct_ws.allocation.numel()})"
                    )
                    direct_x = torch.randn(1, 16, divisible_heads(8), 64, device=device, dtype=torch.bfloat16)
                    direct_actual = direct_ws(direct_x)
                    direct_expected = SeqAllToAll4D.apply(sub_pg, direct_x, 2, 1, False)
                    direct_equal = torch.equal(
                        direct_actual.cpu().contiguous().view(torch.uint8),
                        direct_expected.cpu().contiguous().view(torch.uint8),
                    )
                    parity_failed = torch.tensor(int(not direct_equal), device=device)
                    dist.all_reduce(parity_failed, op=dist.ReduceOp.MAX)
                    assert parity_failed.item() == 0, (
                        f"{topology}: direct subgroup symmetric memory/HCCL output differs"
                    )
                finally:
                    direct_ws.close()
                dist.barrier()

            asym_seq = 4096 if is_slow_group else 64
            asym_heads = divisible_heads(24) if is_slow_group else divisible_heads(16)
            asym_dim = 128 if is_slow_group else 64
            asym_packed = torch.randn(1, asym_seq, 3, asym_heads, asym_dim, device=device, dtype=torch.bfloat16)
            asym_q, asym_k, asym_v = asym_packed.unbind(2)
            if layout == "contiguous" or (layout == "mixed" and sub_rank % 2 == 1):
                asym_q, asym_k, asym_v = (t.contiguous() for t in (asym_q, asym_k, asym_v))
            asym_out = ulysses_qkv_fwd_group(asym_q, asym_k, asym_v, sub_pg.group_name, half)
            for actual, source in zip(asym_out, (asym_q, asym_k, asym_v)):
                assert_bitwise(actual, SeqAllToAll4D.apply(sub_pg, source, 2, 1, False))
            from vllm_omni.diffusion.distributed import ulysses_symmetric_memory_npu as npu_symm

            init_ws = npu_symm._WORKSPACES[(device, sub_pg.group_name)]
            assert init_ws.capacity_bytes == 128 << 20
            clear_a2a_permute_workspaces()
            dist.barrier()

            for idx, (batch, seq, heads, kv_heads, dim) in enumerate(
                [
                    (1, 0, divisible_heads(16), divisible_heads(8), 64),
                    (2, 17, divisible_heads(8), divisible_heads(8), 32),
                    (1, 64, divisible_heads(16), divisible_heads(8), 64),
                    (1, 513, divisible_heads(24), divisible_heads(24), 128),
                    (2, 17, divisible_heads(8), divisible_heads(8), 32),
                ]
            ):
                packed = torch.randn(batch, seq, 3, heads, dim, device=device, dtype=torch.bfloat16)
                query, key, value = packed.unbind(2)
                key, value = key[:, :, :kv_heads], value[:, :, :kv_heads]
                if layout == "contiguous" or (layout == "mixed" and (sub_rank + idx) % 2 == 1):
                    query, key, value = (t.contiguous() for t in (query, key, value))
                metadata = AttentionMetadata(extra={"gate_compress": query})
                q, k, v, metadata, context = strategy.pre_attention(query, key, value, metadata)
                for actual, source in zip((q, k, v), (query, key, value)):
                    assert_bitwise(actual, SeqAllToAll4D.apply(sub_pg, source, 2, 1, False))
                assert_bitwise(metadata.extra["gate_compress"], q)
                output = strategy.post_attention(q, context)
                assert_bitwise(output, query)

            warm_ws = npu_symm._WORKSPACES[(device, sub_pg.group_name)]
            assert warm_ws.capacity_bytes == 64 << 20
            fallback_calls = 0
            real_fallback = npu_symm._fallback_subgroup_exchange

            def counting_fallback(*args, **kwargs):
                nonlocal fallback_calls
                fallback_calls += 1
                return real_fallback(*args, **kwargs)

            npu_symm._fallback_subgroup_exchange = counting_fallback
            try:
                over_seq = 4096 if is_slow_group else 513
                over_heads = divisible_heads(24)
                over_packed = torch.randn(1, over_seq, 3, over_heads, 128, device=device, dtype=torch.bfloat16)
                over_q, over_k, over_v = over_packed.unbind(2)
                if layout == "contiguous" or (layout == "mixed" and sub_rank % 2 == 1):
                    over_q, over_k, over_v = (t.contiguous() for t in (over_q, over_k, over_v))
                over_out = ulysses_qkv_fwd_group(over_q, over_k, over_v, sub_pg.group_name, half)
                for actual, source in zip(over_out, (over_q, over_k, over_v)):
                    assert_bitwise(actual, SeqAllToAll4D.apply(sub_pg, source, 2, 1, False))
                peer_marker = torch.tensor([over_seq], device=device, dtype=torch.int64)
                gathered_markers = [torch.empty_like(peer_marker) for _ in range(world)]
                dist.all_gather(gathered_markers, peer_marker)
                assert {int(m.item()) for m in gathered_markers} == {4096, 513}
                assert fallback_calls == (1 if is_slow_group else 0)
                assert npu_symm._WORKSPACES[(device, sub_pg.group_name)] is warm_ws
                assert warm_ws.capacity_bytes == 64 << 20

                over_rev_large = divisible_heads(36864)
                over_rev_small = divisible_heads(1024)
                over_rev_seq = over_rev_large if is_slow_group else over_rev_small
                over_rev = torch.randn(1, over_rev_seq, 8, 128, device=device, dtype=torch.bfloat16)
                over_rev_out = ulysses_o_rev(over_rev, sub_pg.group_name, half)
                assert_bitwise(over_rev_out, SeqAllToAll4D.apply(sub_pg, over_rev, 1, 2, False))
                rev_marker = torch.tensor([over_rev_seq], device=device, dtype=torch.int64)
                gathered_rev_markers = [torch.empty_like(rev_marker) for _ in range(world)]
                dist.all_gather(gathered_rev_markers, rev_marker)
                assert {int(m.item()) for m in gathered_rev_markers} == {over_rev_large, over_rev_small}
                assert fallback_calls == (2 if is_slow_group else 0)
                assert npu_symm._WORKSPACES[(device, sub_pg.group_name)] is warm_ws
                assert warm_ws.capacity_bytes == 64 << 20

                heads = divisible_heads(8)
                kv_heads = divisible_heads(4)
                packed = torch.randn(1, 32, 3, heads, 64, device=device, dtype=torch.bfloat16)
                query, key, value = packed.unbind(2)
                key, value = key[:, :, :kv_heads], value[:, :, :kv_heads]
                if layout == "contiguous":
                    query, key, value = (t.contiguous() for t in (query, key, value))
                expected_qkv = tuple(SeqAllToAll4D.apply(sub_pg, t, 2, 1, False) for t in (query, key, value))
                attn_out = torch.randn(1, 32 * half, heads // half, 64, device=device, dtype=torch.bfloat16)
                expected_rev = SeqAllToAll4D.apply(sub_pg, attn_out, 1, 2, False)

                post_over_qkv = ulysses_qkv_fwd_group(query, key, value, sub_pg.group_name, half)
                post_over_rev = ulysses_o_rev(attn_out, sub_pg.group_name, half)
                assert fallback_calls == (2 if is_slow_group else 0)
                assert npu_symm._WORKSPACES[(device, sub_pg.group_name)] is warm_ws
                for actual, expected in zip((*post_over_qkv, post_over_rev), (*expected_qkv, expected_rev)):
                    assert_bitwise(actual, expected)
            finally:
                npu_symm._fallback_subgroup_exchange = real_fallback
            store = dist.distributed_c10d._get_default_store()
            done_key = f"npu_symm_subgroup_iso_{topology}_{layout}_{world}_done"
            dist.barrier()
            torch.npu.synchronize()
            timed_out = 0
            if is_slow_group:
                if sub_rank == half - 1:
                    try:
                        store.wait([done_key], timedelta(seconds=5))
                    except RuntimeError:
                        timed_out = 1
                actual_qkv = ulysses_qkv_fwd_group(query, key, value, sub_pg.group_name, half)
                actual_rev = ulysses_o_rev(attn_out, sub_pg.group_name, half)
            else:
                for _ in range(10):
                    actual_qkv = ulysses_qkv_fwd_group(query, key, value, sub_pg.group_name, half)
                    actual_rev = ulysses_o_rev(attn_out, sub_pg.group_name, half)
                torch.npu.synchronize()
                if sub_rank == 0:
                    store.set(done_key, "1")
            any_timeout = torch.tensor(timed_out, device=device, dtype=torch.int64)
            dist.all_reduce(any_timeout, op=dist.ReduceOp.MAX)
            assert any_timeout.item() == 0, "Fast subgroup stalled waiting for delayed subgroup"
            for actual, expected in zip((*actual_qkv, actual_rev), (*expected_qkv, expected_rev)):
                assert_bitwise(actual, expected)

            if topology == "contiguous" and layout == "contiguous":
                bad_ranks = [0, 1, 3]
                bad_pg = dist.new_group(bad_ranks)
                try:
                    if rank in bad_ranks:
                        with pytest.raises(ValueError, match="constant-stride"):
                            NPUUlyssesSymmetricMemory(4096, group=bad_pg)
                        with pytest.raises(ValueError, match="constant-stride"):
                            ulysses_qkv_fwd_group(query, key, value, bad_pg.group_name, len(bad_ranks))
                    dist.barrier()
                finally:
                    if bad_pg is not dist.GroupMember.NON_GROUP_MEMBER:
                        dist.destroy_process_group(bad_pg)
    finally:
        clear_a2a_permute_workspaces()
        if not isinstance(sys.exc_info()[1], DistributedExecutionError):
            dist.barrier()
            for g in groups:
                if g is not dist.GroupMember.NON_GROUP_MEMBER:
                    dist.destroy_process_group(g)


@pytest.mark.skipif("LOCAL_RANK" not in os.environ, reason="Requires a scheduled multi-NPU torchrun job")
def test_production_symmetric_memory_ulysses_allgather_kv(npu_world):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.parallel.ulysses_allgather import UlyssesAllGatherKVParallelAttention
    from vllm_omni.diffusion.distributed.a2a_permute import clear_a2a_permute_workspaces
    from vllm_omni.diffusion.distributed.parallel_state import build_ulysses_allgather_rank_groups

    world = dist.get_world_size()
    if world < 4 or world % 2 != 0:
        pytest.skip("Ulysses x AllGather-KV test requires an even WORLD size >= 4")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    device = torch.device("npu", local_rank)
    ulysses_degree = world // 2
    allgather_degree = 2
    u_rank_lists, a_rank_lists = build_ulysses_allgather_rank_groups(
        [list(range(world))], ulysses_degree, allgather_degree
    )
    u_groups = [dist.new_group(r) for r in u_rank_lists]
    a_groups = [dist.new_group(r) for r in a_rank_lists]
    u_pg = next(g for g, r in zip(u_groups, u_rank_lists) if rank in r)
    a_pg = next(g for g, r in zip(a_groups, a_rank_lists) if rank in r)

    def _all_gather(tensor: torch.Tensor, dim: int = -1, group=None) -> torch.Tensor:
        target = a_pg if group is None else group
        size = dist.get_world_size(target)
        gathered = [torch.empty_like(tensor.contiguous()) for _ in range(size)]
        dist.all_gather(gathered, tensor.contiguous(), group=target)
        return torch.cat(gathered, dim=dim)

    sp_group = _SubgroupSPContext(
        ulysses_group=u_pg,
        ulysses_world_size=ulysses_degree,
        ulysses_rank=dist.get_rank(u_pg),
        allgather_group=a_pg,
        allgather_world_size=allgather_degree,
        allgather_rank=dist.get_rank(a_pg),
        world_size=world,
        rank_in_group=rank,
        all_gather=_all_gather,
    )
    symm_strategy = UlyssesAllGatherKVParallelAttention(
        sp_group=sp_group, scatter_idx=2, gather_idx=1, use_sync=False, ulysses_a2a_permute=True
    )
    hccl_strategy = UlyssesAllGatherKVParallelAttention(
        sp_group=sp_group, scatter_idx=2, gather_idx=1, use_sync=False, ulysses_a2a_permute=False
    )

    torch.manual_seed(8340 + rank)
    heads = ((16 + ulysses_degree - 1) // ulysses_degree) * ulysses_degree
    kv_heads = ((8 + ulysses_degree - 1) // ulysses_degree) * ulysses_degree
    q = torch.randn(1, 32, heads, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 32, kv_heads, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 32, kv_heads, 64, device=device, dtype=torch.bfloat16)
    jq = torch.randn(1, 8, heads, 64, device=device, dtype=torch.bfloat16)
    jk = torch.randn(1, 8, kv_heads, 64, device=device, dtype=torch.bfloat16)
    jv = torch.randn(1, 8, kv_heads, 64, device=device, dtype=torch.bfloat16)

    def assert_bitwise(actual, expected):
        equal = torch.equal(actual.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))
        failed = torch.tensor(int(not equal), device=device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        assert failed.item() == 0, "Ulysses x AllGather-KV symmetric memory/HCCL output differs"

    try:
        with torch.inference_mode():
            meta_symm = AttentionMetadata(joint_query=jq, joint_key=jk, joint_value=jv, joint_strategy="front")
            meta_hccl = AttentionMetadata(joint_query=jq, joint_key=jk, joint_value=jv, joint_strategy="front")
            sq, sk, sv, _, sctx = symm_strategy.pre_attention(q, k, v, meta_symm)
            hq, hk, hv, _, hctx = hccl_strategy.pre_attention(q, k, v, meta_hccl)
            for actual, expected in zip((sq, sk, sv), (hq, hk, hv)):
                assert_bitwise(actual, expected)
            s_out = symm_strategy.post_attention(sq, sctx)
            h_out = hccl_strategy.post_attention(hq, hctx)
            assert_bitwise(s_out, h_out)
    finally:
        clear_a2a_permute_workspaces()
        dist.barrier()
        for g in (*u_groups, *a_groups):
            if g is not dist.GroupMember.NON_GROUP_MEMBER:
                dist.destroy_process_group(g)


@pytest.fixture(scope="module")
def symmetric_memory_benchmark_workspace(npu_world):
    from vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu import NPUUlyssesSymmetricMemory

    workspace = None
    subgroups: list[dist.ProcessGroup] = []
    try:
        world = dist.get_world_size()
        rank = dist.get_rank()
        topology = os.environ.get("VLLM_NPU_BENCHMARK_TOPOLOGY", "world")
        if topology == "world":
            target_group = dist.group.WORLD
        elif topology in ("contiguous", "strided"):
            if world < 4 or world % 2 != 0:
                pytest.skip("Subgroup benchmark requires an even WORLD size >= 4")
            half = world // 2
            rank_lists = (
                [list(range(0, half)), list(range(half, world))]
                if topology == "contiguous"
                else [list(range(0, world, 2)), list(range(1, world, 2))]
            )
            subgroups = [dist.new_group(r) for r in rank_lists]
            target_group = subgroups[0] if rank in rank_lists[0] else subgroups[1]
        else:
            raise ValueError(f"Unsupported VLLM_NPU_BENCHMARK_TOPOLOGY={topology!r}")
        group_world = dist.get_world_size(target_group)
        if group_world < 2 or any(heads % group_world for _, _, heads, _ in _BENCHMARK_SHAPES):
            pytest.skip("Group size must divide every benchmark head count and be greater than one")
        # Reserve for the largest grouped QKV case, including FP32.
        workspace = NPUUlyssesSymmetricMemory(
            3 * max(math.prod(shape) for shape in _BENCHMARK_SHAPES) * 4,
            group=target_group,
        )
        if rank == 0:
            print(
                f"\nExchange latency (topology={topology}, world={world}, group={group_world}, "
                f"ranks={list(workspace.group_ranks)}, team={workspace._team}): ms, mean ± sample SD of 6 segment "
                "means per backend; 5 warmups, 3 ABBA blocks, 10 exchanges per segment, slowest rank. "
                "Profiler disabled; positive reduction means faster.\n"
                "| GROUP | dtype | layout | local [B,S,H,D] | operation | HCCL ms | symmetric memory ms | reduction |\n"
                "| ---: | --- | --- | --- | --- | ---: | ---: | ---: |",
                flush=True,
            )
        yield workspace
    finally:
        if workspace is not None:
            workspace.close()
        if subgroups:
            dist.barrier()
            for g in subgroups:
                if g is not dist.GroupMember.NON_GROUP_MEMBER:
                    dist.destroy_process_group(g)


def _benchmark_exchange_pair(hccl, symmetric_memory, device):
    operations = (hccl, symmetric_memory)
    for operation in operations:
        for _ in range(5):
            operation()
        torch.npu.synchronize()
    samples: tuple[list[float], list[float]] = ([], [])
    for _ in range(3):
        for index in (0, 1, 1, 0):
            dist.barrier()
            torch.npu.synchronize()
            started = time.perf_counter()
            for _ in range(10):
                operation_result = operations[index]()
                # Both backends allocate owned outputs; release them equally.
                del operation_result
            torch.npu.synchronize()
            elapsed = torch.tensor((time.perf_counter() - started) * 1000 / 10, device=device, dtype=torch.float32)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            samples[index].append(elapsed.item())
    return samples


@pytest.mark.benchmark
@pytest.mark.skipif(
    "LOCAL_RANK" not in os.environ or os.environ.get("VLLM_RUN_NPU_BENCHMARK") != "1",
    reason="Opt-in: VLLM_RUN_NPU_BENCHMARK=1 in a scheduled multi-NPU torchrun job",
)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32], ids=lambda dtype: str(dtype).split(".")[-1]
)
@pytest.mark.parametrize("layout", ["contiguous", "packed"])
@pytest.mark.parametrize("shape", _BENCHMARK_SHAPES, ids=lambda shape: "x".join(map(str, shape)))
def test_symmetric_memory_benchmark(shape, dtype, layout, symmetric_memory_benchmark_workspace, record_property):
    from vllm_omni.diffusion.distributed.comm import all_to_all_4D

    workspace = symmetric_memory_benchmark_workspace
    group = workspace.group
    group_world = workspace.world
    rank = dist.get_rank()
    topology = os.environ.get("VLLM_NPU_BENCHMARK_TOPOLOGY", "world")
    device = torch.device("npu", torch.npu.current_device())
    batch, seq, heads, dim = shape
    with torch.inference_mode():
        torch.manual_seed(6340 + rank)
        packed = torch.randn(batch, seq, 3, heads, dim, device=device, dtype=dtype)
        qkv = tuple(tensor.contiguous() if layout == "contiguous" else tensor for tensor in packed.unbind(2))
        attention_output = torch.randn(batch, seq * group_world, heads // group_world, dim, device=device, dtype=dtype)

        def hccl_qkv():
            return tuple(all_to_all_4D(tensor, 2, 1, group=group) for tensor in qkv)

        def fused_qkv():
            return workspace.qkv(*qkv)

        def hccl_o():
            return all_to_all_4D(attention_output, 1, 2, group=group)

        def fused_o():
            return workspace(attention_output, reverse=True)

        operations = {
            "q_forward": (lambda: all_to_all_4D(qkv[0], 2, 1, group=group), lambda: workspace(qkv[0])),
            "qkv_forward": (hccl_qkv, fused_qkv),
            "o_reverse": (hccl_o, fused_o),
            "qkv_and_o": (lambda: (*hccl_qkv(), hccl_o()), lambda: (*fused_qkv(), fused_o())),
        }
        for name, (hccl, fused) in operations.items():
            expected, actual = hccl(), fused()
            expected = (expected,) if isinstance(expected, torch.Tensor) else expected
            actual = (actual,) if isinstance(actual, torch.Tensor) else actual
            equal = all(torch.equal(a.view(torch.uint8), e.view(torch.uint8)) for a, e in zip(actual, expected))
            failed = torch.tensor(int(not equal), device=device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            assert failed.item() == 0, f"{name}: symmetric memory/HCCL outputs differ"
            del expected, actual
            hccl_samples, fused_samples = _benchmark_exchange_pair(hccl, fused, device)
            hccl_ms, fused_ms = statistics.mean(hccl_samples), statistics.mean(fused_samples)
            reduction = (hccl_ms - fused_ms) / hccl_ms * 100
            if rank == 0:
                print(
                    f"| {group_world} | {dtype} | {layout} | {list(shape)} | {name} | "
                    f"{hccl_ms:.4f} ± {statistics.stdev(hccl_samples):.4f} | "
                    f"{fused_ms:.4f} ± {statistics.stdev(fused_samples):.4f} | {reduction:+.1f}% |",
                    flush=True,
                )
                record_property(
                    name,
                    json.dumps(
                        dict(
                            world=dist.get_world_size(),
                            group_world=group_world,
                            topology=topology,
                            group_ranks=list(workspace.group_ranks),
                            team=workspace._team,
                            shape=shape,
                            dtype=str(dtype),
                            layout=layout,
                            qkv_stride=qkv[0].stride(),
                            soc=torch.npu.get_device_name(device),
                            torch_version=str(torch.__version__),
                            hccl_segment_ms=hccl_samples,
                            symmetric_memory_segment_ms=fused_samples,
                            reduction_percent=reduction,
                        )
                    ),
                )
