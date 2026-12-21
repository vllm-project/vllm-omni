# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise tail isolation, physical page reuse and bounded allocation on Ascend."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec
from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVCache, ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.c8 import C8Pages, page_bytes

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


@pytest.fixture
def device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    return torch.device("npu", 0)


def test_c8_bounded_pool_and_release(device):
    cache = ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, npu_c8=True, chunk_size=64, window_chunks=3, gpu_memory_fraction=1.0),
        num_layers=1,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        block_size=64,
        max_model_len=4096,
        available_bytes=64 << 20,
        device=device,
        kv_branches=(ARDiffusionKVBranchSpec(name="main", local_index=0),),
        session_capacity=1,
    )
    allocated = sum(x.nbytes for x in cache.c8_pages[0].buffers)
    assert allocated == (cache.num_blocks_total + 1) * page_bytes(2)
    assert allocated < cache.memory_budget_bytes
    owner = cache.begin_request("first")
    tail = torch.zeros((3, 2, 128), device=device, dtype=torch.bfloat16)
    owner.c8_tails[0] = (tail, tail)
    cache.release_history(owner)
    assert not owner.c8_tails


def test_c8_incremental_matches_rebuilt_pages(device):
    generator = torch.Generator().manual_seed(10254)

    def rows(n):
        return torch.randn(n, 2, 128, dtype=torch.bfloat16, generator=generator).to(device)

    pool = C8Pages(12, 2, device)
    reference = C8Pages(12, 2, device)
    ids = [7, 3, 1, 9, 2, 8, 6, 4, 0, 10, 5, 11]
    dense_table = torch.arange(12, dtype=torch.int32, device=device)[None]
    for _ in range(2):
        tails = {}
        k, v = rows(0), rows(0)
        for n in (31, 1, 31, 1, 65, 95, 128, 64):
            if len(k) >= 320:
                k, v = k[64:], v[64:]
                ids.append(ids.pop(0))
            table = torch.tensor([ids], dtype=torch.int32, device=device)
            for commit in (False, False, True):
                q, x, y = rows(n), rows(n), rows(n)
                a, b = torch.cat((k, x)), torch.cat((v, y))
                visible = ids[: (len(k) + 63) // 64]
                saved = [z[visible].clone() for z in pool.buffers] if visible and not commit else []
                out = pool.run(q, x, y, table, len(a), 128**-0.5, commit, tails, 0)
                full = reference.run(torch.cat((k, q)), a, b, dense_table, len(a), 128**-0.5, True, {}, 0)
                assert torch.equal(out.cpu(), full[-n:].cpu())
                assert torch.isfinite(out.cpu()).all()
                for index, old in enumerate(saved):
                    assert torch.equal(pool.buffers[index][visible].cpu(), old.cpu())
                if commit:
                    k, v = a, b
