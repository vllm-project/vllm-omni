# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import pytest
import torch

from tests.helpers.block_sparse import selected_attention_reference
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.bsa_attn import BSAAttentionBackend, DeepKLOXBSAAdapter
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.block_selection.subblock_topk import SubBlockTopK
from vllm_omni.diffusion.attention.block_sparse import BlockSparseAttention
from vllm_omni.diffusion.data import BlockSparseAttentionSpec
from vllm_omni.platforms.xpu import utils as xpu_utils

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
    pytest.skip("XPU is unavailable", allow_module_level=True)

if not xpu_utils.is_xe3p():
    pytest.skip("DeepKLOX BSA requires an Xe3P (CRI) XPU", allow_module_level=True)

pytest.importorskip("deepklox", reason="deepklox is unavailable")


def _inputs(q_len, kv_len, heads=4, head_size=128, dtype=torch.bfloat16):
    generator = torch.Generator(device="xpu").manual_seed(17)
    q = torch.randn(1, q_len, heads, head_size, device="xpu", dtype=dtype, generator=generator)
    k = torch.randn(1, kv_len, heads, head_size, device="xpu", dtype=dtype, generator=generator)
    v = torch.randn(1, kv_len, heads, head_size, device="xpu", dtype=dtype, generator=generator)
    return q, k, v


def _cosine(actual, expected):
    return torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)


def _assert_close_for_precision(actual, expected, block_size):
    if block_size[0] == 64:
        assert float(_cosine(actual, expected)) > 0.99
        torch.testing.assert_close(actual.float(), expected, atol=0.2, rtol=0.1)
    else:
        torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.03)


@hardware_test(res={"xpu": "Xe3P"}, num_cards=1)
@pytest.mark.parametrize("block_size", [(64, 64), (128, 128)])
@torch.inference_mode()
def test_bsa_adapter_matches_selected_reference(block_size):
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    q, k, v = _inputs(300, 577)
    scale = 128**-0.5
    selector = SubBlockTopK({"target_sparsity": 0.5})
    selector.prepare(block_size, 128, q.device)
    selection = selector.select(q, k, scale, 0)
    expected = selected_attention_reference(q, k, v, selection, scale, block_size)

    adapter = DeepKLOXBSAAdapter()
    adapter.prepare("auto", 128, 4, 4, q.device, block_size)
    actual = adapter.execute(q, k, v, selection, scale, block_size)

    assert actual.shape == (*q.shape[:-1], v.shape[-1])
    assert actual.dtype == q.dtype and actual.device == q.device and actual.is_contiguous()
    _assert_close_for_precision(actual, expected, block_size)


@hardware_test(res={"xpu": "Xe3P"}, num_cards=1)
@pytest.mark.parametrize("block_size", [(64, 64), (128, 128)])
@torch.inference_mode()
def test_bsa_adapter_variable_counts_and_tails(block_size):
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    q, k, v = _inputs(300, 577)
    scale = 128**-0.5
    q_blocks = math.ceil(q.shape[1] / block_size[0])
    indices = torch.arange(2, dtype=torch.int32, device=q.device).view(1, 1, 1, 2)
    indices = indices.expand(1, q.shape[2], q_blocks, 2).contiguous()
    counts = torch.ones((1, q.shape[2], q_blocks), dtype=torch.int32, device=q.device)
    counts[:, :, ::2] = 2
    selection = BlockSelection(indices, counts)
    expected = selected_attention_reference(q, k, v, selection, scale, block_size)

    adapter = DeepKLOXBSAAdapter()
    adapter.prepare("auto", 128, 4, 4, q.device, block_size)
    actual = adapter.execute(q, k, v, selection, scale, block_size)
    _assert_close_for_precision(actual, expected, block_size)

    updated = BlockSelection(indices, torch.full_like(counts, counts.amax()))
    actual_updated = adapter.execute(q, k, v, updated, scale, block_size)
    expected_updated = selected_attention_reference(q, k, v, updated, scale, block_size)
    _assert_close_for_precision(actual_updated, expected_updated, block_size)
    assert not torch.equal(actual, actual_updated)


@hardware_test(res={"xpu": "Xe3P"}, num_cards=1)
@pytest.mark.parametrize("block_size", [(64, 64), (128, 128)])
@torch.inference_mode()
def test_bsa_shared_router_forward_with_packed_padding(block_size):
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    real_length = 300
    total_length = 384
    q, k, v = _inputs(total_length, total_length)
    scale = 128**-0.5
    spec = BlockSparseAttentionSpec(
        name="block_sparse",
        config={
            "block_size": list(block_size),
            "selection": {"name": "block_topk", "config": {"target_sparsity": 0.5}},
            "backend": {"require": "BSA_ATTN", "implementation": "auto"},
        },
    )
    adapter_cls = BSAAttentionBackend.get_block_sparse_adapter()
    impl = BlockSparseAttention(4, 4, 128, scale, False, "BSHD", spec, adapter=adapter_cls())
    cu = torch.tensor([0, real_length], dtype=torch.int32, device=q.device)
    metadata = AttentionMetadata(packed_padding=PackedPaddingMetadata(real_length, real_length, cu, cu.clone()))

    selection = impl.selector.select(q[:, :real_length], k[:, :real_length], scale, 0)
    expected = selected_attention_reference(
        q[:, :real_length], k[:, :real_length], v[:, :real_length], selection, scale, block_size
    )
    actual = impl.forward_xpu(q, k, v, metadata)
    assert actual.shape == q.shape
    _assert_close_for_precision(actual[:, :real_length], expected, block_size)
    assert torch.count_nonzero(actual[:, real_length:]) == 0


@hardware_test(res={"xpu": "Xe3P"}, num_cards=1)
@pytest.mark.parametrize("block_size", [(64, 64), (128, 128)])
@torch.inference_mode()
def test_bsa_adapter_compiles_fullgraph(block_size):
    torch.manual_seed(0)
    torch.xpu.manual_seed(0)
    q, k, v = _inputs(300, 577)
    scale = 128**-0.5
    selector = SubBlockTopK({"target_sparsity": 0.5})
    selector.prepare(block_size, 128, q.device)
    selection = selector.select(q, k, scale, 0)
    adapter = DeepKLOXBSAAdapter()
    adapter.prepare("auto", 128, 4, 4, q.device, block_size)

    eager = adapter.execute(q, k, v, selection, scale, block_size)
    compiled = torch.compile(adapter.execute, fullgraph=True)
    compiled_out = compiled(q, k, v, selection, scale, block_size)
    torch.testing.assert_close(compiled_out, eager, atol=0, rtol=0)


@hardware_test(res={"xpu": "Xe3P"}, num_cards=1)
@torch.inference_mode()
def test_bsa_adapter_rejects_unsupported_geometry():
    q, k, v = _inputs(300, 577)
    scale = 128**-0.5
    selector = SubBlockTopK({"target_sparsity": 0.5})
    selector.prepare((64, 64), 128, q.device)
    selection = selector.select(q, k, scale, 0)

    adapter = DeepKLOXBSAAdapter()
    with pytest.raises(ValueError, match="MHA only"):
        adapter.prepare("auto", 128, 4, 2, q.device, (64, 64))
    with pytest.raises(ValueError, match="head_dim"):
        adapter.prepare("auto", 96, 4, 4, q.device, (64, 64))
    with pytest.raises(ValueError, match="block_size"):
        adapter.prepare("auto", 128, 4, 4, q.device, (256, 64))
    adapter.prepare("auto", 128, 4, 4, q.device, (64, 64))
    with pytest.raises(ValueError, match="BF16"):
        adapter.execute(q.half(), k.half(), v.half(), selection, scale, (64, 64))
    with pytest.raises(ValueError, match="custom softmax scale"):
        adapter.execute(q, k, v, selection, 0.5, (64, 64))
    with pytest.raises(ValueError, match="batch size 1"):
        adapter.execute(q.repeat(2, 1, 1, 1), k.repeat(2, 1, 1, 1), v.repeat(2, 1, 1, 1), selection, scale, (64, 64))
