# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA-only regression test for the AR-Diffusion paged KV write op.

Split out of ``test_kv_cache.py``: that module is swept into CI's
``core_model and cpu`` job via a module-level ``pytest.mark.cpu``, and
``hardware_test(..., num_cards=1)`` adds no ``skipif`` guard for a missing
GPU, so this test was being collected (and would fail to import a CUDA
device) on CPU-only runners. Keeping it in its own, non-``cpu`` module means
it is only ever collected by a job that explicitly selects ``cuda`` for this
path -- none does yet, so for now this is intentionally not wired into any
CI job.
"""

import pytest
import torch
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

from tests.helpers.kv_groups import full_attention_group
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.diffusion_kv.block_cache import DiffusionKVBlockBackend
from vllm_omni.diffusion.diffusion_kv.layout import DiffusionKVBlockLayout
from vllm_omni.diffusion.diffusion_kv.layout import build_kv_cache_tensor as build_diffusion_kv_cache_tensor

BLOCK = 16

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_real_paged_write_op_does_not_clone_the_pool_on_cuda():
    """Check the real mutation schema with multiple layers sharing K and V pools.

    The CPU test compiles a stand-in with the same ``mutates_args`` contract,
    because the real op needs a device and an attention kernel. That leaves
    one thing unverified: whether Triton codegen reinplaces the same way,
    which is the path the reported regression was observed on.

    This does not call the real op directly: ``ar_diffusion_paged_write_attn``
    runs FlashAttention's paged ``flash_attn_varlen_func`` internally, and
    compiling that under ``fullgraph=True`` can fail for reasons that have
    nothing to do with cloning (a missing kernel for this toy shape, a graph
    break, or an autotune illegal-memory-access on the control pool). Instead
    this registers a second stand-in that copies the real op's full argument
    list and ``mutates_args`` declaration -- so reinplace sees the identical
    contract the real op presents -- but skips straight to the pool writes,
    the same way the real op's own implementation does before it calls
    attention. That isolates "does Inductor clone this schema on CUDA" from
    "does FlashAttention compile", which is a separate, already-covered
    concern.

    Note the pools passed here are the flat views, since that is what the op
    takes -- it indexes them by slot and unflattens internally.
    """
    import re

    from torch._inductor import config as inductor_config
    from torch._inductor.utils import run_and_get_code

    device = torch.device("cuda")
    num_blocks, num_layers, heads, dim, num_tokens = 8, 4, 4, 64, 8
    pool_numel = num_blocks * BLOCK * heads * dim
    # The size a genuine clone would produce: K and V pool-sized allocations,
    # coalesced into one buffer the way `auto_functionalized_v2` was cloning
    # them before this PR's fix. Matching this exact size (rather than "any
    # allocation at least as large as one pool") avoids false positives from
    # unrelated workspace/scratch buffers Inductor may emit in that range.
    clone_numel = 2 * pool_numel

    if "write" not in dir(getattr(torch.ops, "test_kv_pool_clone_schema", object())):

        @torch.library.custom_op("test_kv_pool_clone_schema::write", mutates_args=("key_pool", "value_pool"))
        def _write(
            query: torch.Tensor,
            k_curr: torch.Tensor,
            v_curr: torch.Tensor,
            k_act: torch.Tensor | None,
            v_act: torch.Tensor | None,
            key_pool: torch.Tensor,
            value_pool: torch.Tensor,
            block_size: int,
            video_slots: torch.Tensor,
            action_slots: torch.Tensor,
            block_table: torch.Tensor,
            query_start_loc: torch.Tensor,
            seq_lens: torch.Tensor,
            max_query_len: int,
            max_seq_len: int,
            softmax_scale: float,
        ) -> torch.Tensor:
            # Same pool-write side effect as `_paged_write_attn_impl`, minus
            # the `ar_diffusion_paged_attention` call -- that is the part
            # this test is not trying to exercise.
            key_pool[video_slots] = k_curr.to(key_pool.dtype)
            value_pool[video_slots] = v_curr.to(value_pool.dtype)
            if k_act is not None and v_act is not None and k_act.shape[0] > 0:
                key_pool[action_slots] = k_act.to(key_pool.dtype)
                value_pool[action_slots] = v_act.to(value_pool.dtype)
            return query * 2

        @_write.register_fake
        def _(
            query,
            k_curr,
            v_curr,
            k_act,
            v_act,
            key_pool,
            value_pool,
            block_size,
            video_slots,
            action_slots,
            block_table,
            query_start_loc,
            seq_lens,
            max_query_len,
            max_seq_len,
            softmax_scale,
        ):
            return torch.empty_like(query)

    class _Holder(torch.nn.Module):
        def __init__(self, key_flats, value_flats):
            super().__init__()
            self.key_names = []
            self.value_names = []
            for index, (key_flat, value_flat) in enumerate(zip(key_flats, value_flats, strict=True)):
                key_name = f"key_flat_{index}"
                value_name = f"value_flat_{index}"
                self.register_buffer(key_name, key_flat)
                self.register_buffer(value_name, value_flat)
                self.key_names.append(key_name)
                self.value_names.append(value_name)

        def forward(self, query, k_curr, v_curr, video_slots, action_slots, block_table, query_start_loc, seq_lens):
            outputs = []
            for index, key_name in enumerate(self.key_names):
                outputs.append(
                    torch.ops.test_kv_pool_clone_schema.write(
                        query,
                        k_curr[index],
                        v_curr[index],
                        None,
                        None,
                        getattr(self, key_name),
                        getattr(self, self.value_names[index]),
                        BLOCK,
                        video_slots,
                        action_slots,
                        block_table,
                        query_start_loc,
                        seq_lens,
                        num_tokens,
                        num_tokens,
                        dim**-0.5,
                    )
                )
            return torch.stack(outputs)

    def compiled_pool_allocations(key_flats, value_flats) -> list[int]:
        args = (
            torch.randn(num_tokens, heads, dim, dtype=torch.bfloat16, device=device),
            torch.stack(
                [
                    torch.full((num_tokens, heads, dim), index + 2, dtype=torch.bfloat16, device=device)
                    for index in range(len(key_flats))
                ]
            ),
            torch.stack(
                [
                    torch.full((num_tokens, heads, dim), index + 4, dtype=torch.bfloat16, device=device)
                    for index in range(len(key_flats))
                ]
            ),
            torch.arange(num_tokens, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.arange(num_blocks, device=device, dtype=torch.int32).unsqueeze(0),
            torch.tensor([0, num_tokens], device=device, dtype=torch.int32),
            torch.tensor([num_tokens], device=device, dtype=torch.int32),
        )
        torch._dynamo.reset()
        # See the CPU test: inductor's cache outlives torch._dynamo.reset().
        compiled = torch.compile(_Holder(key_flats, value_flats), backend="inductor", fullgraph=True)
        with inductor_config.patch(force_disable_caches=True):
            _, codes = run_and_get_code(compiled, *args)
        sizes = []
        for shape in re.findall(r"empty_strided_cuda\(\(([\d, ]*?)\)", "\n".join(codes)):
            dims = [int(part) for part in shape.replace(" ", "").strip(",").split(",") if part]
            numel = 1
            for dim_size in dims:
                numel *= dim_size
            if dims and numel >= pool_numel:
                sizes.append(numel)
        result = compiled(*args)
        expected = torch.stack([args[0] * 2 for _ in key_flats])
        assert torch.equal(result, expected)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_result = compiled(*args)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(graph_result, expected)
        args[1].add_(3)
        args[2].sub_(2)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(graph_result, expected)
        for index, (key_flat, value_flat) in enumerate(zip(key_flats, value_flats, strict=True)):
            torch.testing.assert_close(key_flat[:num_tokens], args[1][index], rtol=0, atol=0)
            torch.testing.assert_close(value_flat[:num_tokens], args[2][index], rtol=0, atol=0)
        return sizes

    # Positive control: one allocation, K and V as its two halves. This must
    # produce an allocation of exactly `clone_numel` -- that is the clone
    # signature the assertion below checks for, not "no allocation this big".
    shared = torch.empty(2, num_blocks * BLOCK, heads, dim, dtype=torch.bfloat16, device=device)
    control = compiled_pool_allocations([shared[0]], [shared[1]])
    assert clone_numel in control, (
        f"the shared layout produced no {clone_numel}-element allocation ({control}), so this test can no "
        "longer tell the two layouts apart -- inductor's codegen or the detector changed"
    )

    layer_names = [f"layer_{index}" for index in range(num_layers)]
    spec = AttentionSpec(block_size=BLOCK, num_kv_heads=heads, head_size=dim, dtype=torch.bfloat16)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[build_diffusion_kv_cache_tensor(spec, num_blocks, layer_names)],
        kv_cache_groups=[full_attention_group(layer_names, spec)],
    )
    backend = DiffusionKVBlockBackend()
    backend.initialize_block_cache(
        DiffusionKVBlockLayout(
            num_layers=num_layers,
            num_blocks=num_blocks,
            tokens_per_block=BLOCK,
            num_heads=heads,
            head_dim=dim,
        ),
        kv_cache_config=kv_cache_config,
        dtype=torch.bfloat16,
        device=device,
    )
    assert backend.block_cache is not None
    cache = backend.block_cache
    assert len({pool.untyped_storage().data_ptr() for pool in cache.key_pools}) == 1
    assert len({pool.untyped_storage().data_ptr() for pool in cache.value_pools}) == 1
    assert cache.key_backing.untyped_storage().data_ptr() != cache.value_backing.untyped_storage().data_ptr()
    shared_layers = compiled_pool_allocations(cache.key_pools, cache.value_pools)
    assert not shared_layers, (
        "the compiled graph allocates a pool-sized buffer while K/V layer views share their separate backing "
        f"tensors: {shared_layers} (the K/V aliasing control saw {control})"
    )
    for index, (key_flat, value_flat) in enumerate(zip(cache.key_pools, cache.value_pools, strict=True)):
        assert torch.equal(key_flat[:num_tokens], torch.full_like(key_flat[:num_tokens], index + 5))
        assert torch.equal(value_flat[:num_tokens], torch.full_like(value_flat[:num_tokens], index + 2))
