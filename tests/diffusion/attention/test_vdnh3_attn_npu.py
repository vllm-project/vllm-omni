# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""VDN-H3 window attention tests.

The reference is an independent dense mask over the documented window, so a
passing result checks the BSND execution, not just that the kernel ran.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.vdnh3_attn import (
    VDNAttentionBackend,
    VDNAttentionImpl,
    VDNLayout,
)
from vllm_omni.diffusion.models.minimax_h3.npu import vdn_npu

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_npu():
        pytest.skip("requires an NPU")
    return current_omni_platform.get_torch_device()


def _window(anchor_frames: str = "both", *, chunk: int = 2, radius: int = 1) -> VDNLayout:
    return VDNLayout(
        used=50,
        text_len=4,
        video_start=8,
        num_frames=6,
        frame_height=2,
        frame_width=3,
        chunk=chunk,
        radius=radius,
        anchor_frames=anchor_frames,
    )


def _masked_reference(query, key, value, window: VDNLayout, scale: float) -> torch.Tensor:
    used = window.used
    frame = torch.full((used,), -1)
    frame[window.video_start : window.video_end] = torch.arange(window.num_frames).repeat_interleave(
        window.tokens_per_frame
    )
    bounds = torch.tensor(window.window_bounds())
    q_frame, k_frame = frame[:, None], frame[None, :]
    lo, hi = bounds[q_frame.clamp(min=0), 0], bounds[q_frame.clamp(min=0), 1]
    keep = (q_frame < 0) | (k_frame < 0) | ((k_frame >= lo) & (k_frame <= hi))
    for anchor in window.dense_row_frames:
        keep |= q_frame == anchor
    for anchor in window.dense_column_frames:
        keep |= k_frame == anchor
    out = F.scaled_dot_product_attention(
        query[:, :used].transpose(1, 2).float(),
        key[:, :used].transpose(1, 2).float(),
        value[:, :used].transpose(1, 2).float(),
        attn_mask=keep,
        scale=scale,
    ).transpose(1, 2)
    full = torch.zeros_like(query, dtype=torch.float32)
    full[:, :used] = out
    return full


def _impl(heads: int = 2, head_dim: int = 16) -> VDNAttentionImpl:
    return VDNAttentionImpl(num_heads=heads, head_size=head_dim, softmax_scale=head_dim**-0.5)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_backend_declares_npu_and_validates():
    from vllm_omni.platforms import current_omni_platform

    assert "npu" in VDNAttentionBackend.supported_platforms
    VDNAttentionBackend.validate_available()
    # Explicit selection must pass the platform's own gate, not just ours.
    current_omni_platform.validate_diffusion_attn_backend("VDNH3_ATTN")


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.parametrize("anchor_frames", ["none", "columns", "rows", "both"])
@pytest.mark.parametrize(("chunk", "radius"), [(2, 1), (0, 1)])
def test_forward_npu_window_matches_dense_mask(npu_device, anchor_frames, chunk, radius):
    torch.manual_seed(0)
    window = _window(anchor_frames, chunk=chunk, radius=radius)
    padded = window.used + 3
    q, k, v = (torch.randn(1, padded, 2, 16) for _ in range(3))
    impl = _impl()
    out = impl.forward_npu(
        q.to(npu_device).bfloat16(),
        k.to(npu_device).bfloat16(),
        v.to(npu_device).bfloat16(),
        AttentionMetadata(extra={"vdn_window": window}),
    )
    expected = _masked_reference(q, k, v, window, impl.softmax_scale)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    torch.testing.assert_close(out.cpu().float()[:, : window.used], expected[:, : window.used], rtol=2e-2, atol=2e-2)
    assert torch.all(out[:, window.used :] == 0)
    assert torch.isfinite(out).all()


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_forward_npu_without_window_delegates(monkeypatch):
    impl = _impl()
    sentinel = torch.empty(1, 20, 2, 16)
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", lambda self, q, k, v, metadata=None: sentinel)
    q = torch.randn(1, 20, 2, 16)
    assert impl.forward_npu(q, q, q, AttentionMetadata()) is sentinel


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_window_attention_matches_dense_mask(npu_device):
    torch.manual_seed(0)
    window = _window()
    heads, head_dim = 2, 16
    q, k, v = (
        torch.randn(1, window.used + 2, heads, head_dim, dtype=torch.bfloat16, device=npu_device) for _ in range(3)
    )
    out = vdn_npu.window_attention_npu(q, k, v, window, head_dim**-0.5)
    dense = _masked_reference(q.cpu(), k.cpu(), v.cpu(), window, head_dim**-0.5)
    torch.testing.assert_close(out.cpu().float()[:, : window.used], dense[:, : window.used], rtol=2e-2, atol=2e-2)
    assert torch.all(out[:, window.used :] == 0)
