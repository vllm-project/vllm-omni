# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real packed FlashAttention with pure head partitions on two/four ranks."""

import pytest
import torch
import torch.distributed as dist

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.parallel.head_overlap.head_policy import HeadPolicy, Trial, tensor_spec
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    get_sp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model]


def _worker(rank, init_method, world):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy
    from vllm_omni.diffusion.distributed import a2a_permute

    device = torch.device("cuda", rank)
    current_omni_platform.set_device(device)
    init_distributed_environment(world_size=world, rank=rank, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=world, ulysses_degree=world)
    try:
        group = get_sp_group()
        native = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)
        policy = HeadPolicy(group.cpu_group, 132)
        heads, dim = 56, 128
        local_heads = heads // world
        widths: tuple[tuple[int, ...], ...] = tuple((h, local_heads - h) for h in range(1, local_heads // 2 + 1))
        widths += ((1, local_heads - 2, 1), (4, local_heads - 8, 4))
        impl = FlashAttentionImpl(num_heads=local_heads, head_size=dim, softmax_scale=dim**-0.5, causal=False)
        checks, exact = 0, 0
        with torch.inference_mode():
            for rows in (128, 257, 1032):
                total, valid = rows * world, rows * world - 17
                cu = torch.tensor([0, valid, total], dtype=torch.int32, device=device)
                md = AttentionMetadata(
                    packed_padding=PackedPaddingMetadata(valid, valid, cu[:2], cu[:2]),
                    extra=dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=valid, max_seqlen_k=valid),
                )
                torch.manual_seed(101 + rank)
                packed = torch.randn(1, rows, 3, heads, dim, device=device, dtype=torch.bfloat16)
                inputs = packed.unbind(2)
                key = (world, tuple(map(tensor_spec, inputs)), (), None, None, dim**-0.5, False, (valid, valid))
                plans, _, reconnect = policy._prepare(
                    key, Trial(widths[0], alternatives=widths[1:]), device, group.ulysses_group
                )
                if reconnect:
                    policy.workspace.connect()
                for plan in plans:
                    plan.handle, plan.peer_base = policy.workspace.handle, policy.workspace.peer_base
                    plan.bind_flags()

                def kernel(q, k, v):
                    return impl.forward_cuda(q, k, v, md)

                qq, kk, vv, _, ctx = native.pre_attention(*inputs, md)
                reference = native.post_attention(kernel(qq, kk, vv), ctx).clone()
                for plan in (*plans, *reversed(plans)):
                    actual = plan.run(*inputs, kernel).clone()
                    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=5e-3)
                    exact += int(torch.equal(actual, reference))
                    checks += 1
                    if plan.prepared_attention is not None:
                        prepared = plan.prepared_attention
                        for group_inputs, output in zip(plan.inputs, plan.attention_outputs, strict=True):
                            # Bindings preserve the canonical documents and a
                            # single reduction even for narrow head groups.
                            expected = prepared.function(
                                *(x.flatten(0, 1) for x in group_inputs),
                                cu_seqlens_q=prepared.cu,
                                cu_seqlens_k=prepared.cu,
                                max_seqlen_q=valid,
                                max_seqlen_k=valid,
                                causal=False,
                                softmax_scale=dim**-0.5,
                                num_splits=1,
                                **prepared.version,
                            )
                            if isinstance(expected, tuple):
                                expected = expected[0]
                            torch.testing.assert_close(output.flatten(0, 1), expected, rtol=0, atol=0)
                # Padding is a separate document, never a valid key for real rows.
                local_valid = max(0, min(rows, valid - rank * rows))
                packed[:, local_valid:] *= 10
                changed = plans[0].run(*packed.unbind(2), kernel)
                torch.testing.assert_close(changed[:, :local_valid], reference[:, :local_valid], rtol=1e-2, atol=5e-3)
                dist.barrier(group=group.cpu_group)
            _check_full_size_reduction(group, device, rank, world)
        print(f"packed overlap world={world} rank={rank}: {checks} comparisons, {exact} bit-exact", flush=True)
    finally:
        head_policy.clear()
        a2a_permute.clear_a2a_permute_workspaces()
        destroy_distributed_env()


def _check_full_size_reduction(group, device, rank, world):
    """Narrow trials must not change the full-head H3 reduction on real shapes."""
    native = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)
    policy = HeadPolicy(group.cpu_group, 132)
    heads, dim = 56, 128
    local_heads = heads // world
    impl = FlashAttentionImpl(num_heads=local_heads, head_size=dim, softmax_scale=dim**-0.5, causal=False)
    widths = (2, local_heads - 4, 2)
    for rows, padding in ((2064, 19), (3096, 28)):
        total, valid = rows * world, rows * world - padding
        cu = torch.tensor([0, valid, total], dtype=torch.int32, device=device)
        md = AttentionMetadata(
            packed_padding=PackedPaddingMetadata(valid, valid, cu[:2], cu[:2]),
            extra=dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=valid, max_seqlen_k=valid),
        )
        torch.manual_seed(307 + rank)
        packed = torch.randn(1, rows, 3, heads, dim, device=device, dtype=torch.bfloat16)
        q, k, v = packed.unbind(2)
        inputs = q.contiguous(), k.contiguous(), v
        key = (world, tuple(map(tensor_spec, inputs)), (), None, None, dim**-0.5, False, (valid, valid))
        plans, _, reconnect = policy._prepare(key, Trial(widths), device, group.ulysses_group)
        if reconnect:
            policy.workspace.connect()
        plan = plans[0]
        plan.handle, plan.peer_base = policy.workspace.handle, policy.workspace.peer_base
        plan.bind_flags()

        def kernel(q, k, v):
            return impl.forward_cuda(q, k, v, md)

        qq, kk, vv, _, ctx = native.pre_attention(*inputs, md)
        reference = native.post_attention(kernel(qq, kk, vv), ctx).clone()
        actual = plan.run(*inputs, kernel)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        assert plan.direct_output == (world == 2)
        if world == 2:
            assert policy.workspace.packed_output is None
            assert plan.output.is_contiguous()
        # Graph replays must not consume stale peer signals or cached rows.
        # Keep source strides fixed while changing both real and padding data.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = plan.run(*inputs, kernel).clone()
        for scale in (0.5, -1.0):
            for value in inputs:
                value.mul_(scale)
            qq, kk, vv, _, ctx = native.pre_attention(*inputs, md)
            reference = native.post_attention(kernel(qq, kk, vv), ctx).clone()
            graph.replay()
            torch.testing.assert_close(captured, reference, rtol=0, atol=0)
            eager = plan.run(*inputs, kernel)
            torch.testing.assert_close(eager, reference, rtol=0, atol=0)


@pytest.mark.parametrize(
    "world",
    [
        pytest.param(2, marks=hardware_marks(res={"cuda": "H100"}, num_cards=2)),
        pytest.param(4, marks=hardware_marks(res={"cuda": "H100"}, num_cards=4)),
    ],
)
def test_packed_flash_attention_head_partitions(tmp_path, world):
    if torch.accelerator.device_count() < world:
        pytest.skip(f"Requires {world} scheduler-allocated GPUs")
    torch.multiprocessing.spawn(_worker, args=(f"file://{tmp_path / 'rendezvous'}", world), nprocs=world)
