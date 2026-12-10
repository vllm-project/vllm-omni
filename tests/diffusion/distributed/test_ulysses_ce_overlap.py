# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Copy-engine head-chunk overlap against plain copy-engine Ulysses, bit for bit.

Run through the shared GPU scheduler with fresh worker processes.
"""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    get_sp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "H100"}, num_cards=2)]


def _attention(q, k, v):
    # One head per call, so results do not depend on how many heads a call groups.
    heads = [
        F.scaled_dot_product_attention(*(x[:, :, h : h + 1].transpose(1, 2) for x in (q, k, v))).transpose(1, 2)
        for h in range(q.shape[2])
    ]
    return torch.cat(heads, dim=2)


def _check_uneven(group, device, rank):
    from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import CEOverlapUlysses

    plan = CEOverlapUlysses(group.ulysses_group, device=device)
    s, h, d = 127, 16, 64
    torch.manual_seed(31)
    prefix = tuple(torch.randn(1, 19, h, d, device=device, dtype=torch.bfloat16) for _ in range(2))
    torch.manual_seed(101 + rank)
    packed = torch.randn(1, s, 3, h, d, device=device, dtype=torch.bfloat16)
    inputs = packed.unbind(2)
    peers = [torch.empty_like(packed) for _ in range(2)]
    dist.all_gather(peers, packed, group=group.ulysses_group)
    q, k, v = torch.cat(peers, dim=1).unbind(2)
    for front in (False, True):
        kv = [torch.cat((p, x) if front else (x, p), dim=1) for p, x in zip(prefix, (k, v))]
        expected = _attention(q, *kv)[:, rank * s : (rank + 1) * s]
        prepared = []
        for widths in ((1, 7), (1, 6, 1), (2, 6), (2, 4, 2), (3, 5), (4, 4)):
            p = CEOverlapUlysses(group.ulysses_group, device=device)
            p._configure(s, h, d, widths, packed.dtype, prefix=prefix[0].shape[1], front=front)
            prepared.append(p)
        for plan in (*prepared, *reversed(prepared)):
            assert plan.tail == 0
            actual = plan.run(*inputs, _attention, joint_kv=prefix)
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=5e-3)

    static = torch.empty_like(packed)
    static.copy_(packed)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = plan.run(*static.unbind(2), _attention, joint_kv=prefix).clone()
    for scale in (0.5, 2.0, -1.0):
        static.copy_(packed * scale)
        graph.replay()
        kv = [torch.cat((p, x * scale), dim=1) for p, x in zip(prefix, (k, v))]
        expected = _attention(q * scale, *kv)[:, rank * s : (rank + 1) * s]
        torch.testing.assert_close(captured, expected, rtol=1e-2, atol=5e-3)
        if rank == 0:
            with torch.cuda.stream(plan.t_in[1]):
                torch.cuda._sleep(1000000)
        eager = plan.run(*static.unbind(2), _attention, joint_kv=prefix).clone()
        static.fill_(0)
        torch.testing.assert_close(eager, expected, rtol=1e-2, atol=5e-3)

    offset = plan._epoch_offset(plan.max_chunks)
    length = 4 * plan.n * (plan.max_chunks + 2)
    plan.alloc[offset : offset + length].view(torch.int32).fill_(-16)
    torch.accelerator.synchronize()
    dist.barrier(group=group.cpu_group)
    plan.epoch[0] = 0xFFFFFFF0
    for index in range(20):
        scale = (1.0, 0.5, -1.0)[index % 3]
        kv = [torch.cat((p, x * scale), dim=1) for p, x in zip(prefix, (k, v))]
        expected = _attention(q * scale, *kv)[:, rank * s : (rank + 1) * s]
        actual = plan.run(*(packed * scale).unbind(2), _attention, joint_kv=prefix)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=5e-3)
    assert plan.epoch[0] == 5


def _worker(rank, init_method, world_size=2):
    from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap
    from vllm_omni.diffusion.distributed import a2a_permute

    device = torch.device("cuda", rank)
    current_omni_platform.set_device(device)
    init_distributed_environment(world_size=world_size, rank=rank, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=world_size, ulysses_degree=world_size)
    try:
        group = get_sp_group()
        strategy = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)
        torch.manual_seed(1234 + rank)
        checks = 0
        with torch.inference_mode():
            # MiniMax-H3's head layout (56 heads of 128) scaled down in sequence length. Mixed shapes share one
            # grow-only runner: smaller shapes reuse it, a longer sequence or more chunks grow it.
            shapes = ((384, 56, 1), (384, 56, 2), (384, 56, 7), (256, 56, 7), (384, 16, 4), (512, 56, 2))
            for seq, heads, chunks in shapes:
                for step in range(3):
                    q, k, v = (torch.randn(1, seq, heads, 128, device=device, dtype=torch.bfloat16) for _ in range(3))
                    gq, gk, gv, _, ctx = strategy.pre_attention(q, k, v, None)
                    expected = strategy.post_attention(_attention(gq, gk, gv), ctx).clone()
                    actual = ulysses_ce_overlap.run_ulysses_ce_overlap(
                        group.ulysses_group, q, k, v, _attention, chunks=chunks
                    )
                    torch.testing.assert_close(
                        actual, expected, rtol=0, atol=0, msg=lambda m: f"{seq=} {heads=} {chunks=}: {m}"
                    )
                    checks += 1
            _check_uneven(group, device, rank)
            _check_local_failure_keeps_existing_plan(group, device, rank)
            _check_joint_query(group, device, rank)
            _check_prepared_prefix(group, device, rank)
            assert len(ulysses_ce_overlap._RUNNERS) == 1
            print(f"CE overlap rank={rank}: {checks} bit-exact checks passed", flush=True)
    finally:
        a2a_permute.clear_a2a_permute_workspaces()
        assert not ulysses_ce_overlap._RUNNERS
        destroy_distributed_env()


def test_ce_overlap_matches_plain_ulysses(tmp_path):
    if torch.accelerator.device_count() < 2:
        pytest.skip("Requires two scheduler-allocated NVLink GPUs")
    torch.multiprocessing.spawn(_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)


def _check_joint_query(group, device, rank):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.utils.fa import dense_flash_attn_func_for
    from vllm_omni.diffusion.attention.backends.utils.piecewise_attn import piecewise_attn

    strategy = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)
    dense = dense_flash_attn_func_for(torch.bfloat16)
    assert dense is not None
    s, h, d = 127, 16, 64
    torch.manual_seed(500 + rank)
    packed = torch.randn(1, s, 3, h, d, device=device, dtype=torch.bfloat16)
    inputs = packed.unbind(2)
    for front in (False, True):
        for piecewise in (False, True):
            torch.manual_seed(97)
            qrows, krows = (19, 19) if piecewise else (11, 19)
            joint = tuple(
                torch.randn(1, rows, h, d, device=device, dtype=torch.bfloat16) for rows in (qrows, krows, krows)
            )
            spans = [[(3, 19), (19, 19 + 2 * s)]] if piecewise else None
            md = AttentionMetadata(
                joint_query=joint[0],
                joint_key=joint[1],
                joint_value=joint[2],
                joint_strategy="front" if front else "rear",
                full_attn_spans=spans,
            )

            def kernel(q, k, v):
                if piecewise:
                    return piecewise_attn(q, k, v, spans, d**-0.5, dense)
                out = dense(q, k, v, causal=False, softmax_scale=d**-0.5)
                return out[0] if isinstance(out, tuple) else out

            q, k, v, _, ctx = strategy.pre_attention(*inputs, md)
            expected = strategy.post_attention(kernel(q, k, v), ctx).clone()
            from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import CEOverlapUlysses

            for widths in ((1, 7), (3, 5), (4, 4)):
                plan = CEOverlapUlysses(group.ulysses_group, device=device)
                plan._configure(s, h, d, widths, packed.dtype, prefix=krows, query_prefix=qrows, front=front)
                for scale in (1.0, 0.5, -1.0):
                    scaled_inputs = (packed * scale).unbind(2)
                    scaled_joint = tuple(x * scale for x in joint)
                    md = AttentionMetadata(
                        joint_query=scaled_joint[0],
                        joint_key=scaled_joint[1],
                        joint_value=scaled_joint[2],
                        joint_strategy="front" if front else "rear",
                        full_attn_spans=spans,
                    )
                    q, k, v, _, ctx = strategy.pre_attention(*scaled_inputs, md)
                    expected = strategy.post_attention(kernel(q, k, v), ctx).clone()
                    actual = plan.run(*scaled_inputs, kernel, joint_query=scaled_joint[0], joint_kv=scaled_joint[1:])
                    torch.testing.assert_close(
                        actual,
                        expected,
                        rtol=0,
                        atol=0,
                        msg=lambda m: f"{front=} {piecewise=} {plan.widths=} {scale=}: {m}",
                    )


def _check_prepared_prefix(group, device, rank):
    from functools import partial

    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
    from vllm_omni.diffusion.attention.backends.utils.fa import flash_attn_varlen_func
    from vllm_omni.diffusion.attention.backends.utils.piecewise_attn import piecewise_attn
    from vllm_omni.diffusion.attention.parallel.head_overlap import prepared as hp

    s, h, d, prefix = 4608, 16, 128, 4055
    torch.manual_seed(109)
    joint = torch.randn(1, prefix, 3, h, d, dtype=torch.bfloat16, device=device)
    torch.manual_seed(223 + rank)
    packed = torch.randn(1, s, 3, h, d, dtype=torch.bfloat16, device=device)
    spans = [[(8, 4040), (4055, 13271)]]
    strategy = UlyssesParallelAttention(group, 2, 1, False, ulysses_a2a_permute=True)
    signature = (
        2,
        tuple(hp.tensor_spec(x) for x in packed.unbind(2)),
        tuple(hp.tensor_spec(x) for x in joint.unbind(2)),
        "front",
        None,
        d**-0.5,
        True,
        ("piecewise", tuple(tuple(tuple(span) for span in row) for row in spans)),
    )
    choices = ((1, 7), (3, 5), (4, 4), (2, 4, 2))
    plans = [hp.prepare_plan(signature, widths, device, group.ulysses_group, group.cpu_group) for widths in choices]
    function = partial(FlashAttentionImpl._flash_varlen_wrapper, attn_func=flash_attn_varlen_func)

    def attention(q, k, v):
        return piecewise_attn(q, k, v, spans, d**-0.5, function)

    for scale in (1.0, 0.5, -1.0):
        inputs = (packed * scale).unbind(2)
        jq, jk, jv = (joint * scale).unbind(2)
        md = AttentionMetadata(
            joint_query=jq, joint_key=jk, joint_value=jv, joint_strategy="front", full_attn_spans=spans
        )
        q, k, v, _, context = strategy.pre_attention(*inputs, md)
        expected = strategy.post_attention(attention(q, k, v), context).clone()
        for plan in plans:
            actual = plan.run(*inputs, attention, joint_query=jq, joint_kv=(jk, jv))
            torch.testing.assert_close(
                actual, expected, rtol=0, atol=0, msg=lambda message: f"{scale=} {plan.widths=}: {message}"
            )


def _check_local_failure_keeps_existing_plan(group, device, rank):
    from vllm_omni.diffusion.attention.parallel.head_overlap import prepared as hp
    from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import CEOverlapUlysses, PreparationError

    inputs = tuple(torch.randn(1, 128, 16, 128, device=device, dtype=torch.bfloat16) for _ in range(3))
    key = (2, tuple(map(hp.tensor_spec, inputs)), (), None, None, 128**-0.5, False, None)
    plan = hp.prepare_plan(key, (8,), device, group.ulysses_group, group.cpu_group)
    expected = plan.run(*inputs, None).clone()
    configure = CEOverlapUlysses._configure

    def fail_one(self, *args, **kwargs):
        if rank == 1:
            raise torch.OutOfMemoryError("injected local plan allocation failure")
        return configure(self, *args, **kwargs)

    from unittest.mock import patch

    with patch.object(CEOverlapUlysses, "_configure", fail_one):
        with pytest.raises(PreparationError, match="injected local plan allocation failure"):
            hp.prepare_plan(key, (4, 4), device, group.ulysses_group, group.cpu_group)
    torch.testing.assert_close(plan.run(*inputs, None), expected, rtol=0, atol=0)
    replacement = hp.prepare_plan(key, (4, 4), device, group.ulysses_group, group.cpu_group)
    torch.testing.assert_close(replacement.run(*inputs, None), expected, rtol=1e-2, atol=5e-3)
