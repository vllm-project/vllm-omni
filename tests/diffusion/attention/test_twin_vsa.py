# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionMetadata,
    PackedPaddingMetadata,
    VideoTokenLayout,
    VideoTokenSpan,
)
from vllm_omni.diffusion.attention.backends.fastvideo_vsa import FastVideoVSABackend, FastVideoVSAImpl
from vllm_omni.diffusion.attention.ops import twin_vsa
from vllm_omni.diffusion.attention.ops.block_sparse import block_sparse_attn_bshd, resolve_block_sparse_provider
from vllm_omni.diffusion.data import AttentionSpec
from vllm_omni.diffusion.models.minimax_h3.attention.fastvideo_h3 import MiniMaxH3VSAImpl
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def clear_cache():
    resolve_block_sparse_provider.cache_clear()
    yield
    resolve_block_sparse_provider.cache_clear()


@pytest.mark.cpu
def test_twin_vsa_is_explicit_and_tile64_only():
    spec = AttentionSpec(backend="FASTVIDEO_VSA", fastvideo_vsa_provider="twinvsa")
    assert spec.backend_kwargs()["provider"] == "twinvsa"
    with pytest.raises(ValueError, match="FastH3"):
        FastVideoVSAImpl(num_heads=2, head_size=128, softmax_scale=128**-0.5, backend_kwargs=spec.backend_kwargs())
    with pytest.raises(ValueError, match="Sage"):
        AttentionSpec(backend="FASTVIDEO_VSA", fastvideo_vsa_provider="twinvsa", fastvideo_vsa_precision="sage")
    with pytest.raises(ValueError, match="MP31"):
        resolve_block_sparse_provider("twinvsa", "bf16", torch.device("cpu"), torch.bfloat16, 128)
    with pytest.raises(ValueError, match="64-token"):
        resolve_block_sparse_provider("twinvsa", "bf16", torch.device("cpu"), torch.bfloat16, 128, 128)


@pytest.mark.cpu
def test_twin_vsa_checks_operand_device_and_dependency(monkeypatch):
    device = Mock(type="musa", index=3)
    capability = Mock(return_value=(3, 0))
    monkeypatch.setattr(current_omni_platform, "get_device_capability", capability)
    with pytest.raises(ValueError, match="MP31"):
        twin_vsa.require_twin_vsa(device)
    capability.assert_called_once_with(3)
    capability.return_value = (3, 1)
    monkeypatch.setitem(sys.modules, "mate.twin_vsa", None)
    with pytest.raises(ImportError, match="Install MATE"):
        twin_vsa.require_twin_vsa(device)


@pytest.mark.cpu
def test_musa_dense_forward_excludes_packed_padding(monkeypatch):
    for platform in ("is_cuda", "is_rocm", "is_npu", "is_xpu"):
        monkeypatch.setattr(current_omni_platform, platform, lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_musa", lambda: True)
    monkeypatch.setitem(sys.modules, "mate.twin_vsa", None)
    FastVideoVSABackend.validate_available()
    assert FastVideoVSABackend.supports_packed_mask_free()
    impl = MiniMaxH3VSAImpl(num_heads=2, head_size=128, softmax_scale=128**-0.5)
    bounds = torch.tensor([0, 2], dtype=torch.int32)
    metadata = AttentionMetadata(
        packed_padding=PackedPaddingMetadata(q_length=2, kv_length=2, cu_seqlens_q=bounds, cu_seqlens_k=bounds)
    )
    q = torch.ones(1, 4, 2, 128, dtype=torch.bfloat16)
    key = torch.zeros_like(q)
    value = torch.arange(4, dtype=q.dtype).view(1, 4, 1, 1).expand_as(q).contiguous()
    key[:, 2:] = 100
    value[:, 2:] = -100
    expected = torch.nn.functional.scaled_dot_product_attention(*(x[:, :2].transpose(1, 2) for x in (q, key, value)))
    out = impl.forward(q, key, value, metadata)
    torch.testing.assert_close(out[:, :2], expected.transpose(1, 2))
    assert not out[:, 2:].any()


@pytest.mark.cpu
def test_h3_twin_vsa_rebuilds_routes_and_restores_padding(monkeypatch):
    masks = []

    def run(q, k, v, mask, sizes):
        assert all(t.is_contiguous() and t.shape == (2, 192, 128) for t in (q, k, v))
        assert sizes.tolist() == [5, 64, 64]
        assert mask.dtype == torch.bool and mask.shape == (2, 3, 3)
        assert mask[:, 0].all() and mask[:, :, 0].all()
        masks.append(mask)
        return v

    module = ModuleType("mate.twin_vsa")
    monkeypatch.setattr(module, "twin_vsa", run, raising=False)
    monkeypatch.setitem(sys.modules, "mate.twin_vsa", module)
    monkeypatch.setattr(twin_vsa, "require_twin_vsa", lambda device: None)
    monkeypatch.setattr(current_omni_platform, "is_musa", lambda: True)
    impl = MiniMaxH3VSAImpl(
        num_heads=2, head_size=128, softmax_scale=128**-0.5, backend_kwargs={"provider": "twinvsa", "topk": 1}
    )
    bounds = torch.tensor([0, 133], dtype=torch.int32)
    metadata = AttentionMetadata(
        packed_padding=PackedPaddingMetadata(q_length=133, kv_length=133, cu_seqlens_q=bounds, cu_seqlens_k=bounds),
        extra={"vsa_h3_prefix_segments": (5,)},
        video_layout=VideoTokenLayout(
            used_len=133, video_spans=(VideoTokenSpan(start=5, latent_grid=(4, 4, 8), role="target"),)
        ),
    )
    q = torch.ones(1, 192, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    k[:, 5:133].view(1, 4, 4, 8, 2, 128)[:, :, :, :4] = 1
    v = torch.randn_like(q)
    for key in (k, -k):
        out = impl.forward_musa(q, key, v, metadata)
        assert torch.equal(out[:, :133], v[:, :133])
        assert not out[:, 133:].any()
    assert masks[0][:, 1:, 1].all() and masks[1][:, 1:, 2].all()
    assert all(m[:, 1:, 1:].sum() == 4 for m in masks)

    def failed(*args):
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(module, "twin_vsa", failed)
    with pytest.raises(RuntimeError, match="kernel failed"):
        impl.forward_musa(q, k, v, metadata)


@pytest.mark.parametrize("device", [pytest.param("musa", marks=hardware_marks(res={"musa": "S5000"}, num_cards=1))])
def test_twin_vsa_against_masked_attention(device):
    pytest.importorskip("mate.twin_vsa")
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 192, 2, 128, dtype=torch.bfloat16) for _ in range(3)]
    sizes = torch.tensor([5, 64, 37], dtype=torch.int32)
    mask = torch.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=torch.bool).expand(1, 2, 3, 3).contiguous()
    valid = (torch.arange(64) < sizes[:, None]).flatten()
    for routing in (mask, ~mask):
        actual = block_sparse_attn_bshd(
            q.to(device),
            k.to(device),
            v.to(device),
            routing.to(device),
            sizes.to(device),
            128**-0.5,
            provider="twinvsa",
        )
        allowed = routing.repeat_interleave(64, dim=-2).repeat_interleave(64, dim=-1) & valid
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(), attn_mask=allowed
        )
        torch.testing.assert_close(
            actual.cpu().float()[:, valid], expected.transpose(1, 2)[:, valid], atol=0.01, rtol=0.01
        )


@pytest.mark.parametrize("device", [pytest.param("musa", marks=hardware_marks(res={"musa": "S5000"}, num_cards=1))])
def test_h3_twin_vsa_device_replans_with_dense_prefix(device):
    pytest.importorskip("mate.twin_vsa")
    prefix = 69
    length = prefix + 128
    bounds = torch.tensor([0, length], dtype=torch.int32, device=device)
    metadata = AttentionMetadata(
        packed_padding=PackedPaddingMetadata(
            q_length=length, kv_length=length, cu_seqlens_q=bounds, cu_seqlens_k=bounds
        ),
        extra={"vsa_h3_prefix_segments": (5, 64)},
        video_layout=VideoTokenLayout(
            used_len=length, video_spans=(VideoTokenSpan(start=prefix, latent_grid=(4, 4, 8), role="target"),)
        ),
    )
    impl = MiniMaxH3VSAImpl(
        num_heads=2,
        head_size=128,
        softmax_scale=128**-0.5,
        backend_kwargs={"provider": "twinvsa", "topk": 1, "fallback_on_error": False},
    )
    q = torch.ones(1, 256, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    # Reversing the sign switches the selected 4x4x4 video tile.
    k[:, prefix:length].view(1, 4, 4, 8, 2, 128)[:, :, :, :4] = 0.25
    v = torch.randn(q.shape, generator=torch.Generator().manual_seed(318), dtype=q.dtype)
    v[:, length:] = -100
    for sign in (1, -1):
        key = sign * k
        actual = impl.forward_musa(q.to(device), key.to(device), v.to(device), metadata).cpu().float()
        keep = torch.ones(length, length, dtype=torch.bool)
        keep[prefix:, prefix:] = (torch.arange(128) % 8 < 4) == (sign == 1)
        reference = torch.nn.functional.scaled_dot_product_attention(
            *(t[:, :length].float().transpose(1, 2) for t in (q, key, v)), attn_mask=keep
        )
        torch.testing.assert_close(actual[:, :length], reference.transpose(1, 2), atol=0.01, rtol=0.01)
        assert not actual[:, length:].count_nonzero()
