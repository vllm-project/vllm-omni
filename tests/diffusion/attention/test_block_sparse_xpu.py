# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import pytest
import torch

from tests.helpers.block_sparse import pinned_subblock_reference, selected_attention_reference
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
from vllm_omni.diffusion.attention.backends.xpu_block_sparse import XPUBlockSparseSDPAAdapter
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.block_selection.subblock_topk import SubBlockTopK
from vllm_omni.diffusion.attention.block_sparse import BlockSparseAttention
from vllm_omni.diffusion.data import BlockSparseAttentionSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
    pytest.skip("XPU is unavailable", allow_module_level=True)

pytest.importorskip("auto_round_kernel", reason="auto-round-lib is unavailable")


def _inputs(q_len, kv_len, heads, kv_heads, head_size, dtype=torch.bfloat16):
    generator = torch.Generator(device="xpu").manual_seed(17)
    q = torch.randn(1, q_len, heads, head_size, device="xpu", dtype=dtype, generator=generator)
    k = torch.randn(1, kv_len, kv_heads, head_size, device="xpu", dtype=dtype, generator=generator)
    v = torch.randn(1, kv_len, kv_heads, head_size, device="xpu", dtype=dtype, generator=generator)
    return q, k, v


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "block_size,q_len,kv_len,heads,kv_heads,head_size",
    [
        ((256, 64), 512, 1024, 4, 2, 128),
        ((256, 64), 300, 577, 4, 1, 128),
        ((64, 64), 129, 577, 4, 2, 128),
        ((64, 64), 200, 320, 4, 4, 64),
    ],
)
@torch.inference_mode()
def test_ark_adapter_matches_selected_reference(block_size, q_len, kv_len, heads, kv_heads, head_size, dtype):
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    q, k, v = _inputs(q_len, kv_len, heads, kv_heads, head_size, dtype=dtype)
    scale = head_size**-0.5

    selector = SubBlockTopK({"target_sparsity": 0.5})
    selector.prepare(block_size, head_size, q.device)
    selection = selector.select(q, k, scale, 0)
    expected = selected_attention_reference(q, k, v, selection, scale, block_size)

    adapter = XPUBlockSparseSDPAAdapter()
    adapter.prepare("auto", head_size, heads, kv_heads, q.device, block_size)
    actual = adapter.execute(q, k, v, selection, scale, block_size)

    assert actual.shape == (*q.shape[:-1], v.shape[-1])
    assert actual.dtype == q.dtype and actual.device == q.device and actual.is_contiguous()
    torch.testing.assert_close(actual.float(), expected, atol=0.008, rtol=0.02)


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@pytest.mark.parametrize("block_size", [(64, 64), (256, 64)])
@torch.inference_mode()
def test_subblock_selector_matches_pinned_reference(block_size):
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    q, k, _ = _inputs(516, 1089, heads=4, kv_heads=2, head_size=128)
    scale = 128**-0.5
    for sparsity, prefix in ((0.5, 0), (0.75, 65)):
        selector = SubBlockTopK({"target_sparsity": sparsity})
        selector.prepare(block_size, 128, q.device)
        actual = selector.select(q, k, scale, prefix)
        expected_scores, expected = pinned_subblock_reference(q, k, scale, sparsity, prefix, block_size)
        torch.testing.assert_close(actual.counts, expected.counts)
        torch.testing.assert_close(actual.indices, expected.indices)
        del expected_scores


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@torch.inference_mode()
def test_shared_router_forward_xpu_matches_selected_reference():
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    q, k, v = _inputs(300, 577, heads=4, kv_heads=2, head_size=128)
    scale = 128**-0.5
    block_size = (256, 64)
    spec = BlockSparseAttentionSpec(
        name="block_sparse",
        config={
            "block_size": list(block_size),
            "selection": {"name": "block_topk", "config": {"target_sparsity": 0.5}},
            "backend": {"require": "TORCH_SDPA", "implementation": "auto"},
        },
    )
    adapter_cls = SDPABackend.get_block_sparse_adapter()
    assert adapter_cls is XPUBlockSparseSDPAAdapter
    impl = BlockSparseAttention(4, 2, 128, scale, False, "BSHD", spec, adapter=adapter_cls())

    selection = impl.selector.select(q, k, scale, 0)
    expected = selected_attention_reference(q, k, v, selection, scale, block_size)
    actual = impl.forward_xpu(q, k, v)

    assert actual.shape == q.shape
    torch.testing.assert_close(actual.float(), expected, atol=0.008, rtol=0.02)


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@torch.inference_mode()
def test_ark_adapter_compiles_fullgraph():
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    q, k, v = _inputs(300, 577, heads=4, kv_heads=2, head_size=128)
    scale = 128**-0.5
    block_size = (256, 64)
    selector = SubBlockTopK({"target_sparsity": 0.5})
    selector.prepare(block_size, 128, q.device)
    selection = selector.select(q, k, scale, 0)

    adapter = XPUBlockSparseSDPAAdapter()
    adapter.prepare("auto", 128, 4, 2, q.device, block_size)
    eager = adapter.execute(q, k, v, selection, scale, block_size)
    compiled = torch.compile(adapter.execute, fullgraph=True)
    torch.testing.assert_close(compiled(q, k, v, selection, scale, block_size), eager, atol=0, rtol=0)


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@torch.inference_mode()
def test_ark_adapter_rejects_unsupported_geometry():
    q96, _, _ = _inputs(128, 256, heads=2, kv_heads=2, head_size=96)
    adapter = XPUBlockSparseSDPAAdapter()
    with pytest.raises(ValueError, match="head_dim"):
        adapter.prepare("auto", 96, 2, 2, q96.device, (64, 64))
    with pytest.raises(ValueError, match="block_size"):
        adapter.prepare("auto", 128, 2, 2, q96.device, (128, 64))

    q, k, v = _inputs(128, 256, heads=2, kv_heads=2, head_size=128)
    adapter.prepare("auto", 128, 2, 2, q.device, (64, 64))
    with pytest.raises(ValueError, match="int32"):
        adapter.execute(q, k, v, _bad_selection(q), 128**-0.5, (64, 64))


def _bad_selection(q):
    from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection

    indices = torch.zeros(1, q.shape[2], math.ceil(q.shape[1] / 64), 4, device=q.device, dtype=torch.int64)
    counts = torch.full((1, q.shape[2], math.ceil(q.shape[1] / 64)), 4, device=q.device, dtype=torch.int32)
    return BlockSelection(indices, counts)


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@torch.inference_mode()
def test_ark_adapter_reads_updated_counts():
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    q, k, v = _inputs(300, 577, heads=4, kv_heads=2, head_size=128)
    scale = 128**-0.5
    block_size = (256, 64)
    selector = SubBlockTopK({"target_sparsity": 0.5})
    selector.prepare(block_size, 128, q.device)
    selection = selector.select(q, k, scale, 0)

    adapter = XPUBlockSparseSDPAAdapter()
    adapter.prepare("auto", 128, 4, 2, q.device, block_size)
    first = adapter.execute(q, k, v, selection, scale, block_size)

    updated = BlockSelection(selection.indices, torch.full_like(selection.counts, selection.indices.shape[-1]))
    expected = selected_attention_reference(q, k, v, updated, scale, block_size)
    second = adapter.execute(q, k, v, updated, scale, block_size)
    torch.testing.assert_close(second.float(), expected, atol=0.008, rtol=0.02)
    torch.testing.assert_close(adapter.execute(q, k, v, selection, scale, block_size), first, atol=0, rtol=0)


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@torch.inference_mode()
def test_shared_router_forward_xpu_packed_padding():
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    real_length = 1089
    total_length = 1152
    q, k, v = _inputs(total_length, total_length, heads=4, kv_heads=2, head_size=128)
    scale = 128**-0.5
    block_size = (256, 64)
    spec = BlockSparseAttentionSpec(
        name="block_sparse",
        config={
            "block_size": list(block_size),
            "selection": {"name": "block_topk", "config": {"target_sparsity": 0.5}},
            "backend": {"require": "TORCH_SDPA", "implementation": "auto"},
        },
    )
    impl = BlockSparseAttention(4, 2, 128, scale, False, "BSHD", spec, adapter=SDPABackend.get_block_sparse_adapter()())
    cu = torch.tensor([0, real_length], dtype=torch.int32, device=q.device)
    metadata = AttentionMetadata(packed_padding=PackedPaddingMetadata(real_length, real_length, cu, cu.clone()))

    selection = impl.selector.select(q[:, :real_length], k[:, :real_length], scale, 0)
    expected = selected_attention_reference(
        q[:, :real_length], k[:, :real_length], v[:, :real_length], selection, scale, block_size
    )
    actual = impl.forward_xpu(q, k, v, metadata)
    torch.testing.assert_close(actual[:, :real_length].float(), expected, atol=0.008, rtol=0.02)
    assert torch.count_nonzero(actual[:, real_length:]) == 0
