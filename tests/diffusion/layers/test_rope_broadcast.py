# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Shared and per-request position-table regression tests for RotaryEmbedding.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from vllm_omni.diffusion.layers.rope import (
    RotaryEmbedding,
    RotaryEmbeddingWan,
    apply_rotary_emb_torch,
    apply_rotary_emb_torch_npu,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_inputs(
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    cos_batch: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate x, cos, sin tensors for RoPE testing.

    Args:
        batch: Batch dimension of x.
        seq_len: Sequence length.
        num_heads: Number of attention heads.
        head_dim: Head dimension (must be even).
        cos_batch: Batch dimension of cos/sin. Defaults to batch if None.
        dtype: Data type for the tensors.
    """
    if cos_batch is None:
        cos_batch = batch

    torch.manual_seed(42)
    x = torch.randn(batch, seq_len, num_heads, head_dim, dtype=dtype)
    cos = torch.randn(cos_batch, seq_len, head_dim // 2, dtype=dtype)
    sin = torch.randn(cos_batch, seq_len, head_dim // 2, dtype=dtype)
    return x, cos, sin


class TestRotaryEmbeddingNativeShapeRegression:
    """Regression tests for forward_native shape handling (#8e297d81)."""

    @pytest.fixture
    def rope_neox(self) -> RotaryEmbedding:
        """NeoX-style (non-interleaved) RoPE."""
        return RotaryEmbedding(is_neox_style=True)

    @pytest.fixture
    def rope_gptj(self) -> RotaryEmbedding:
        """GPT-J style (interleaved) RoPE."""
        return RotaryEmbedding(is_neox_style=False)

    # ── 2D cos/sin (no batch dim) ──────────────────────────────────────

    def test_2d_cos_sin_unchanged(self, rope_neox: RotaryEmbedding) -> None:
        """2D cos/sin [S, D/2] pass through unchanged (no-op path)."""
        x, cos, sin = _make_inputs(batch=2, seq_len=16, num_heads=8, head_dim=64, cos_batch=2)
        # Manually drop batch dim to create 2D cos/sin
        cos_2d = cos[0]
        sin_2d = sin[0]
        assert cos_2d.dim() == 2
        output = rope_neox.forward_native(x, cos_2d, sin_2d)
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    # ── 3D cos/sin — preserve per-request angles ─────────────────────

    @pytest.mark.parametrize("backend", ["native", "cuda", "hip", "musa"])
    @pytest.mark.parametrize("half_head_dim", [False, True])
    @pytest.mark.parametrize("interleaved", [False, True])
    def test_3d_cos_sin_matches_individual_rows(
        self, monkeypatch: pytest.MonkeyPatch, backend: str, half_head_dim: bool, interleaved: bool
    ) -> None:
        rope = RotaryEmbedding(is_neox_style=not interleaved, half_head_dim=half_head_dim)
        x, angles, _ = _make_inputs(batch=2, seq_len=16, num_heads=8, head_dim=64)
        cos, sin = angles.cos(), angles.sin()
        if not half_head_dim:
            if interleaved:
                cos, sin = cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1)
            else:
                cos, sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)

        def reject_fused(*args, **kwargs):
            pytest.fail("Per-request tables must not enter the shared-table fused kernel")

        monkeypatch.setattr(rope, "apply_rotary_emb_flash_attn", reject_fused)
        monkeypatch.setattr(rope, "apply_rotary_emb_vllm_flash_attn", reject_fused)
        output = getattr(rope, f"forward_{backend}")(x, cos, sin)
        expected = torch.cat([rope.forward_native(x[i : i + 1], cos[i], sin[i]) for i in range(len(x))])
        torch.testing.assert_close(output, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("interleaved", [False, True])
    def test_3d_cos_identical_to_2d(self, interleaved: bool) -> None:
        """3D cos/sin with identical batch slices == 2D cos/sin result."""
        rope = RotaryEmbedding(is_neox_style=not interleaved)
        B, S, H, D = 2, 16, 8, 64
        x = torch.randn(B, S, H, D)
        cos_2d = torch.randn(S, D // 2)
        sin_2d = torch.randn(S, D // 2)

        # 3D variant: expand the same 2D data across batch
        cos_3d = cos_2d.unsqueeze(0).expand(B, -1, -1)
        sin_3d = sin_2d.unsqueeze(0).expand(B, -1, -1)

        out_2d = rope.forward_native(x, cos_2d, sin_2d)
        out_3d = rope.forward_native(x, cos_3d, sin_3d)

        torch.testing.assert_close(out_3d, out_2d, atol=0, rtol=0)

    # ── Batch size mismatch — the regression scenario ─────────────────

    @pytest.mark.parametrize(
        "x_batch,cos_batch",
        [
            (1, 2),  # Must not expand the activation batch.
            (2, 4),
            (4, 2),  # CFG row order must be supplied explicitly.
        ],
    )
    def test_batch_size_mismatch_regression(
        self,
        rope_neox: RotaryEmbedding,
        x_batch: int,
        cos_batch: int,
    ) -> None:
        """Incompatible batch sizes must not silently discard position rows."""
        x, cos, sin = _make_inputs(batch=x_batch, seq_len=16, num_heads=8, head_dim=64, cos_batch=cos_batch)
        with pytest.raises(ValueError, match="cos/sin batch size"):
            rope_neox.forward_native(x, cos, sin)

    # ── Batch consistency — all elements get same rotation ────────────

    def test_2d_cos_broadcasts_identically_across_batch(self, rope_neox: RotaryEmbedding) -> None:
        """With 2D cos, identical x slices → identical output slices."""
        B, S, H, D = 4, 16, 8, 64
        x_template = torch.randn(1, S, H, D)
        x = x_template.expand(B, -1, -1, -1)  # all batch elements identical
        cos = torch.randn(S, D // 2)
        sin = torch.randn(S, D // 2)

        output = rope_neox.forward_native(x, cos, sin)

        # All output batch slices must be identical
        for i in range(1, B):
            torch.testing.assert_close(output[i], output[0], atol=0, rtol=0)

    def test_3d_identical_cos_broadcasts_identically_across_batch(self, rope_neox: RotaryEmbedding) -> None:
        """With 3D cos (identical slices), identical x → identical output."""
        B, S, H, D = 4, 16, 8, 64
        x_template = torch.randn(1, S, H, D)
        x = x_template.expand(B, -1, -1, -1)
        cos = torch.randn(1, S, D // 2).expand(B, -1, -1)
        sin = torch.randn(1, S, D // 2).expand(B, -1, -1)

        output = rope_neox.forward_native(x, cos, sin)

        for i in range(1, B):
            torch.testing.assert_close(output[i], output[0], atol=0, rtol=0)

    # ── Output shape / dtype invariants ───────────────────────────────

    def test_output_shape_preserved(self, rope_neox: RotaryEmbedding) -> None:
        """Output shape must match input shape for all cos/sin dimensionalities."""
        B, S, H, D = 2, 32, 4, 128
        x = torch.randn(B, S, H, D)

        # 2D cos/sin
        cos_2d = torch.randn(S, D // 2)
        sin_2d = torch.randn(S, D // 2)
        assert rope_neox.forward_native(x, cos_2d, sin_2d).shape == (B, S, H, D)

        # 3D cos/sin, matching batch
        cos_3d = torch.randn(B, S, D // 2)
        sin_3d = torch.randn(B, S, D // 2)
        assert rope_neox.forward_native(x, cos_3d, sin_3d).shape == (B, S, H, D)

        # 3D cos/sin, different batch
        cos_3d_1 = torch.randn(1, S, D // 2)
        sin_3d_1 = torch.randn(1, S, D // 2)
        assert rope_neox.forward_native(x, cos_3d_1, sin_3d_1).shape == (B, S, H, D)

    def test_output_dtype_preserved(self, rope_neox: RotaryEmbedding) -> None:
        """Output dtype must match input dtype."""
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            x, cos, sin = _make_inputs(batch=2, seq_len=16, num_heads=8, head_dim=64, dtype=dtype)
            output = rope_neox.forward_native(x, cos, sin)
            assert output.dtype == dtype, f"dtype mismatch: {output.dtype} != {dtype}"

    def test_output_no_nan_inf(
        self,
        rope_neox: RotaryEmbedding,
        rope_gptj: RotaryEmbedding,
    ) -> None:
        """Output must be finite for both RoPE styles."""
        for rope in (rope_neox, rope_gptj):
            x, cos, sin = _make_inputs(batch=2, seq_len=32, num_heads=4, head_dim=64)
            output = rope.forward_native(x, cos, sin)
            assert not torch.isnan(output).any(), f"NaN in {rope}"
            assert not torch.isinf(output).any(), f"Inf in {rope}"

    def test_output_contiguous(self, rope_neox: RotaryEmbedding) -> None:
        """Output should be contiguous."""
        x, cos, sin = _make_inputs(batch=2, seq_len=16, num_heads=8, head_dim=64)
        output = rope_neox.forward_native(x, cos, sin)
        assert output.is_contiguous()

    # ── CFG-style doubled batch ───────────────────────────────────────

    def test_cfg_style_doubled_batch(self, rope_neox: RotaryEmbedding) -> None:
        """CFG position rows follow the explicit cond/uncond activation order."""
        B, S, H, D = 2, 16, 8, 64
        # Simulate CFG: x has 2× batch (cond + uncond concatenated)
        x = torch.randn(B * 2, S, H, D)
        # Repeat the request tables in the same cond/uncond order as x.
        cos = torch.randn(B, S, D // 2)
        sin = torch.randn(B, S, D // 2)
        cos, sin = torch.cat((cos, cos)), torch.cat((sin, sin))

        output = rope_neox.forward_native(x, cos, sin)
        assert output.shape == (B * 2, S, H, D)

    # ── RotaryEmbeddingWan forward_native is unchanged ────────────────

    def test_wan_forward_native_unchanged(self) -> None:
        """RotaryEmbeddingWan.forward_native still uses its own implementation
        (unflatten + stack + flatten) and should not crash with 3D cos/sin."""
        from vllm_omni.diffusion.layers.rope import RotaryEmbeddingWan

        rope = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=True)
        B, S, H, D = 2, 16, 8, 64
        x = torch.randn(B, S, H, D)
        cos = torch.randn(B, S, 1, D // 2)
        sin = torch.randn(B, S, 1, D // 2)

        output = rope.forward_native(x, cos, sin)
        assert output.shape == x.shape
        assert not torch.isnan(output).any()

    # ── RotaryEmbeddingWan 2D kernel-facing cos/sin ───────────────────

    def test_wan_forward_native_2d_cos_sin_layout(self) -> None:
        """Wan's _rotary_embedding and its SP hook hand forward_native 2D
        (seq_len, rope_dim) cos/sin — the layout the CUDA and MindIE kernels
        face. The native path must broadcast it over (B, S, H, D) instead of
        aligning it with the wrong axis (SP shards the sequence, not the
        heads), matching the manually expanded 4D form bit for bit."""
        rope = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=True)
        B, S, H, D = 2, 16, 8, 64
        x = torch.randn(B, S, H, D)
        cos = torch.randn(S, D // 2)
        sin = torch.randn(S, D // 2)

        output_2d = rope.forward_native(x, cos, sin)
        assert output_2d.shape == x.shape
        assert not torch.isnan(output_2d).any()

        expanded = (cos.unsqueeze(0).unsqueeze(2), sin.unsqueeze(0).unsqueeze(2))
        output_expanded = rope.forward_native(x, *expanded)
        assert torch.equal(output_2d, output_expanded)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("singleton_batch", [False, True])
def test_shared_tables_keep_fused_path(monkeypatch: pytest.MonkeyPatch, backend: str, singleton_batch: bool) -> None:
    rope = RotaryEmbedding(is_neox_style=True)
    x, cos, sin = _make_inputs(batch=2, seq_len=5, num_heads=2, head_dim=8, cos_batch=1)
    if not singleton_batch:
        cos, sin = cos[0], sin[0]
    calls = []

    def fused(x, cos, sin, interleaved):
        assert cos.dim() == sin.dim() == 2
        calls.append(True)
        return apply_rotary_emb_torch(x, cos, sin, interleaved)

    monkeypatch.setattr(rope, "apply_rotary_emb_flash_attn", fused)
    monkeypatch.setattr(rope, "apply_rotary_emb_vllm_flash_attn", fused)
    output = getattr(rope, f"forward_{backend}")(x, cos, sin)
    torch.testing.assert_close(output, rope.forward_native(x, cos, sin), atol=0, rtol=0)
    assert calls == [True]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_batched_fallback_preserves_activation_dtype(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    rope = RotaryEmbedding(is_neox_style=True)
    x, cos, sin = _make_inputs(batch=2, seq_len=5, num_heads=2, head_dim=8)
    x = x.bfloat16()

    def reject_fused(*args, **kwargs):
        pytest.fail("Per-request tables must use the batched fallback")

    monkeypatch.setattr(rope, "apply_rotary_emb_flash_attn", reject_fused)
    monkeypatch.setattr(rope, "apply_rotary_emb_vllm_flash_attn", reject_fused)
    output = getattr(rope, f"forward_{backend}")(x, cos, sin)
    assert output.dtype == x.dtype
    torch.testing.assert_close(output, rope.forward_native(x, cos, sin).to(x.dtype), atol=0, rtol=0)


def test_cuda_paths_fall_back_without_vendored_rotary_kernel() -> None:
    """Source/CPU installs need not contain the wheel-vendored CUDA kernel."""
    x = torch.randn(1, 5, 2, 8)

    rope = RotaryEmbedding(is_neox_style=True)
    rope.apply_rotary_emb_vllm_flash_attn = None
    output = rope.forward_cuda(x, torch.randn(5, 4), torch.randn(5, 4))
    assert output.shape == x.shape

    wan_rope = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=True)
    wan_rope.apply_rotary_emb_vllm_flash_attn = None
    output = wan_rope.forward_cuda(
        x,
        torch.randn(1, 5, 1, 4),
        torch.randn(1, 5, 1, 4),
    )
    assert output.shape == x.shape


def test_torch_npu_full_dim_rope_keeps_h3_cos_sin_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """H3 passes complete rotary dims to the fused kernel instead of the CUDA half-dim layout."""
    captured: dict[str, object] = {}

    def npu_rotary_mul(x, cos, sin, mode=None):
        captured.update(x=x, cos=cos, sin=sin, mode=mode)
        return x

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rotary_mul=npu_rotary_mul),
    )
    x = torch.randn(11, 3, 96, dtype=torch.bfloat16)
    cos = torch.randn(11, 96, dtype=torch.bfloat16)
    sin = torch.randn(11, 96, dtype=torch.bfloat16)

    apply_rotary_emb_torch_npu(x, cos, sin, interleaved=False, half_head_dim=False)

    # A 2D (S, D) table is lifted to (1, S, 1, D) so it broadcasts against
    # the kernel's BSND axes; values pass through unchanged.
    assert isinstance(captured["cos"], torch.Tensor)
    assert isinstance(captured["sin"], torch.Tensor)
    assert captured["cos"].shape == (1, 11, 1, 96)
    assert torch.equal(captured["cos"].reshape(cos.shape), cos)
    assert torch.equal(captured["sin"].reshape(sin.shape), sin)
    assert captured["mode"] is None


def test_torch_npu_rope_normalizes_4d_wan_angles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wan passes shared angles as (1, S, 1, D/2); the kernel path keeps them.

    Regression guard for the E2E failure where a 4-D table reached the
    interleaved expansion and crashed the unsqueeze/expand chain.
    """
    captured: dict[str, object] = {}

    def npu_rotary_mul(x, cos, sin, mode=None):
        captured.update(x=x, cos=cos, sin=sin, mode=mode)
        return x

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rotary_mul=npu_rotary_mul),
    )
    B, S, H, D = 2, 11, 3, 96
    x = torch.randn(B, S, H, D, dtype=torch.bfloat16)
    angles = torch.randn(1, S, 1, D // 2)
    cos = angles.cos().to(torch.bfloat16)
    sin = angles.sin().to(torch.bfloat16)

    apply_rotary_emb_torch_npu(x, cos, sin, interleaved=True, half_head_dim=True)

    assert isinstance(captured["x"], torch.Tensor)
    assert isinstance(captured["cos"], torch.Tensor)
    assert captured["x"].shape == (B, S, H, D)
    # The (S, D/2) table is interleave-expanded to (1, S, 1, D).
    assert captured["cos"].shape == (1, S, 1, D)
    assert captured["mode"] == "interleave"


def test_torch_npu_rope_restores_3d_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fused rotary kernel only accepts 4D ``x``."""
    captured: dict[str, torch.Tensor] = {}

    def npu_rotary_mul(x, cos, sin, mode=None):
        # Mirror the kernel's own input guard.
        assert x.dim() == 4, f"npu_rotary_mul requires 4D x, got {x.dim()}"
        captured.update(x=x)
        return x

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rotary_mul=npu_rotary_mul),
    )

    S, H, D = 11, 3, 96
    x = torch.randn(S, H, D, dtype=torch.bfloat16)
    cos = torch.randn(S, D, dtype=torch.bfloat16)
    sin = torch.randn(S, D, dtype=torch.bfloat16)

    actual = apply_rotary_emb_torch_npu(x, cos, sin, interleaved=False, half_head_dim=False)

    assert captured["x"].shape == (1, S, H, D)
    assert actual.shape == (S, H, D)
    torch.testing.assert_close(actual, x, atol=0, rtol=0)


def test_torch_npu_rope_keeps_hunyuan_batch_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    """HunyuanImage3 passes a (B, S, D/2) table with B > 1 (CFG batch).

    Regression guard for the NPU CI failure where the old flatten merged
    batch into the sequence axis ((B*S, D/2) -> (1, B*S, 1, D)), which the
    fused kernel rejects against a (B, S, H, D) activation with 561103.
    Each batch element must be rotated with its own angles.
    """

    def npu_rotary_mul(x, cos, sin, mode=None):
        captured.update(x=x, cos=cos, sin=sin, mode=mode)
        half = x.shape[-1] // 2
        return torch.cat(
            (
                x[..., :half] * cos[..., :half] - x[..., half:] * sin[..., :half],
                x[..., half:] * cos[..., half:] + x[..., :half] * sin[..., half:],
            ),
            dim=-1,
        )

    captured: dict[str, object] = {}
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rotary_mul=npu_rotary_mul),
    )
    B, S, H, D = 2, 11, 3, 96
    x = torch.randn(B, S, H, D, dtype=torch.bfloat16)
    angles = torch.randn(B, S, D // 2)  # batch-specific angles
    cos = angles.cos().to(torch.bfloat16)
    sin = angles.sin().to(torch.bfloat16)

    actual = apply_rotary_emb_torch_npu(x, cos, sin, interleaved=False, half_head_dim=True)

    # The batch axis survives: (B, S, D/2) -> (B, S, 1, D), never (1, B*S, ...).
    assert isinstance(captured["cos"], torch.Tensor)
    assert captured["cos"].shape == (B, S, 1, D)
    assert captured["mode"] is None

    cos_half = cos.unsqueeze(2)
    sin_half = sin.unsqueeze(2)
    x1, x2 = x[..., : D // 2], x[..., D // 2 :]
    expected = torch.cat(
        (x1 * cos_half - x2 * sin_half, x2 * cos_half + x1 * sin_half),
        dim=-1,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_torch_npu_rope_rejects_non_broadcastable_batch_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    """A (B, S, D/2) table whose batch axis matches neither 1 nor x's batch
    has no kernel broadcast contract; the helper must fail fast instead of
    silently merging batch into the sequence axis like the old flatten did."""
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rotary_mul=lambda *a, **k: a[0]),
    )
    x = torch.randn(2, 11, 3, 96, dtype=torch.bfloat16)
    cos = torch.randn(3, 11, 48, dtype=torch.bfloat16)
    sin = torch.randn(3, 11, 48, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="leading axis 3"):
        apply_rotary_emb_torch_npu(x, cos, sin, interleaved=False, half_head_dim=True)
