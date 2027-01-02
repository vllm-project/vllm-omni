# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Shape broadcasting regression tests for RotaryEmbedding.forward_native.

Covers the batch-dimension shape mismatch fix: forward_native now strips the
batch dim from 3D cos/sin before applying RoPE, consistent with forward_cuda,
forward_hip, and apply_rotary_emb_torch_npu paths.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
from einops import repeat

import vllm_omni.diffusion.layers.rope as rope
from vllm_omni.diffusion.layers.rope import (
    RotaryEmbedding,
    RotaryEmbeddingWan,
    apply_rotary_emb_torch,
    apply_rotary_emb_torch_npu,
    rotate_half,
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

    # ── 3D cos/sin — batch-dim stripping ──────────────────────────────

    @pytest.mark.parametrize("cos_batch", [1, 2, 4])
    def test_3d_cos_sin_no_error(self, rope_neox: RotaryEmbedding, cos_batch: int) -> None:
        """3D cos/sin with batch dim should not raise errors."""
        x, cos, sin = _make_inputs(batch=2, seq_len=16, num_heads=8, head_dim=64, cos_batch=cos_batch)
        output = rope_neox.forward_native(x, cos, sin)
        assert output.shape == x.shape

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
            (2, 1),  # cos has fewer batch elements
            (1, 2),  # cos has more batch elements (takes [0])
            (4, 1),  # large x batch, single cos
        ],
    )
    def test_batch_size_mismatch_regression(
        self,
        rope_neox: RotaryEmbedding,
        x_batch: int,
        cos_batch: int,
    ) -> None:
        """forward_native works when cos batch dim differs from x batch dim.

        This is the exact regression scenario — before the fix, a 3D cos/sin
        with a different batch size than x would cause a shape mismatch error
        inside apply_rotary_emb_torch during broadcast.
        """
        x, cos, sin = _make_inputs(batch=x_batch, seq_len=16, num_heads=8, head_dim=64, cos_batch=cos_batch)
        output = rope_neox.forward_native(x, cos, sin)
        assert output.shape == x.shape
        assert output.dtype == x.dtype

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
        for rope_layer in (rope_neox, rope_gptj):
            x, cos, sin = _make_inputs(batch=2, seq_len=32, num_heads=4, head_dim=64)
            output = rope_layer.forward_native(x, cos, sin)
            assert not torch.isnan(output).any(), f"NaN in {rope_layer}"
            assert not torch.isinf(output).any(), f"Inf in {rope_layer}"

    def test_output_contiguous(self, rope_neox: RotaryEmbedding) -> None:
        """Output should be contiguous."""
        x, cos, sin = _make_inputs(batch=2, seq_len=16, num_heads=8, head_dim=64)
        output = rope_neox.forward_native(x, cos, sin)
        assert output.is_contiguous()

    # ── CFG-style doubled batch ───────────────────────────────────────

    def test_cfg_style_doubled_batch(self, rope_neox: RotaryEmbedding) -> None:
        """CFG (classifier-free guidance) doubles batch — cos may have
        original batch size while x has 2× batch."""
        B, S, H, D = 2, 16, 8, 64
        # Simulate CFG: x has 2× batch (cond + uncond concatenated)
        x = torch.randn(B * 2, S, H, D)
        # cos/sin only have the original batch
        cos = torch.randn(B, S, D // 2)
        sin = torch.randn(B, S, D // 2)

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


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("batch,seq,heads,dim,rotary", [(1, 128, 8, 64, 64), (3, 7, 2, 12, 12), (2, 5, 3, 16, 8)])
def test_cpu_rope_matches_repeat(monkeypatch: pytest.MonkeyPatch, interleaved, batch, seq, heads, dim, rotary):
    rng = torch.Generator().manual_seed(13180)
    x = torch.randn(batch, seq, heads, dim, generator=rng)
    cos, sin = torch.randn(2, seq, rotary // 2, generator=rng)
    pattern = "s d -> s 1 (d 2)" if interleaved else "s d -> s 1 (2 d)"
    part = x[..., :rotary]
    rotated = part * repeat(cos, pattern) + rotate_half(part, interleaved) * repeat(sin, pattern)
    expected = torch.cat((rotated, x[..., rotary:]), dim=-1)

    calls = 0
    original_repeat = rope.repeat

    def tracked_repeat(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_repeat(*args, **kwargs)

    monkeypatch.setattr(rope, "repeat", tracked_repeat)
    actual = apply_rotary_emb_torch(x, cos, sin, interleaved)

    assert torch.equal(actual, expected)
    assert calls == (2 if seq == 0 or rotary != dim else 0)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize(
    "batch,seq,heads,dim,rotary",
    [
        (1, 1, 1, 32, 32),
        (2, 7, 8, 64, 64),
        (4, 32, 16, 80, 80),
        (1, 512, 8, 96, 96),
        (2, 1024, 8, 128, 128),
        (1, 2048, 8, 64, 64),
        (2, 16, 4, 64, 32),
        (1, 0, 4, 64, 64),
    ],
)
def test_cpu_rope_extended_shapes_match_repeat(
    monkeypatch: pytest.MonkeyPatch, interleaved: bool, batch: int, seq: int, heads: int, dim: int, rotary: int
) -> None:
    rng = torch.Generator().manual_seed(13180)
    x = torch.randn(batch, seq, heads, dim, generator=rng)
    cos, sin = torch.randn(2, seq, rotary // 2, generator=rng)
    x_orig, cos_orig, sin_orig = x.clone(), cos.clone(), sin.clone()

    pattern = "s d -> s 1 (d 2)" if interleaved else "s d -> s 1 (2 d)"
    part = x[..., :rotary]
    rotated = part * repeat(cos, pattern) + rotate_half(part, interleaved) * repeat(sin, pattern)
    expected = torch.cat((rotated, x[..., rotary:]), dim=-1)

    calls = 0
    original_repeat = rope.repeat

    def tracked_repeat(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_repeat(*args, **kwargs)

    monkeypatch.setattr(rope, "repeat", tracked_repeat)
    actual = apply_rotary_emb_torch(x, cos, sin, interleaved)

    assert torch.equal(actual, expected)
    assert calls == (2 if seq == 0 or rotary != dim else 0)
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert actual.is_contiguous()
    assert torch.equal(x, x_orig)
    assert torch.equal(cos, cos_orig)
    assert torch.equal(sin, sin_orig)


@pytest.mark.parametrize("interleaved", [False, True])
def test_cpu_rope_special_values_match_repeat(interleaved: bool) -> None:
    vals = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan"), 1e-40, -1e-40, 3.4e38, -3.4e38],
        dtype=torch.float32,
    )
    a_grid, b_grid = torch.meshgrid(vals, vals, indexing="ij")
    a_flat, b_flat = a_grid.reshape(-1), b_grid.reshape(-1)
    seq = a_flat.numel() * a_flat.numel()
    x = (
        torch.stack([a_flat.repeat_interleave(len(a_flat)), b_flat.repeat_interleave(len(a_flat))], dim=-1)
        .reshape(1, seq, 1, 2)
        .contiguous()
    )
    cos = a_flat.repeat(len(a_flat)).reshape(seq, 1).contiguous()
    sin = b_flat.repeat(len(a_flat)).reshape(seq, 1).contiguous()

    pattern = "s d -> s 1 (d 2)" if interleaved else "s d -> s 1 (2 d)"
    expected = x * repeat(cos, pattern) + rotate_half(x, interleaved) * repeat(sin, pattern)
    actual = apply_rotary_emb_torch(x, cos, sin, interleaved)

    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    non_nan = ~torch.isnan(expected)
    assert torch.equal(actual[non_nan], expected[non_nan])
    assert torch.equal(torch.signbit(actual[non_nan]), torch.signbit(expected[non_nan]))


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("case", ["grad", "non_contig", "fp16", "bf16", "odd_offset", "odd_singleton_stride"])
def test_cpu_rope_fallbacks_exercise_repeat(monkeypatch: pytest.MonkeyPatch, interleaved: bool, case: str) -> None:
    rng = torch.Generator().manual_seed(13180)
    dtype = torch.float16 if case == "fp16" else torch.bfloat16 if case == "bf16" else torch.float32
    x = torch.randn(2, 8, 4, 32, generator=rng, dtype=dtype)
    cos, sin = torch.randn(2, 8, 16, generator=rng, dtype=dtype)
    if case == "grad":
        x.requires_grad_(True)
    elif case == "non_contig":
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    elif case == "odd_offset":
        x = torch.empty(x.numel() + 1, dtype=x.dtype)[1:].view_as(x)
        x.normal_(generator=rng)
    elif case == "odd_singleton_stride":
        x = torch.empty_strided((2, 8, 1, 32), (256, 32, 33, 1), dtype=x.dtype)
        x.normal_(generator=rng)

    calls = 0
    original_repeat = rope.repeat

    def tracked_repeat(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_repeat(*args, **kwargs)

    monkeypatch.setattr(rope, "repeat", tracked_repeat)
    out = apply_rotary_emb_torch(x, cos, sin, interleaved)

    assert calls == (0 if case.startswith("odd_") and not interleaved else 2)
    assert out.shape == x.shape
    assert out.dtype == dtype
    if case == "grad":
        out.sum().backward()
        assert x.grad is not None and x.grad.shape == x.shape


@pytest.mark.parametrize("interleaved", [False, True])
def test_cpu_rope_forward_mode_ad(interleaved: bool) -> None:
    x = torch.randn(1, 3, 2, 8, dtype=torch.float32)
    tangent = torch.randn_like(x)
    cos, sin = torch.randn(2, 3, 4, dtype=torch.float32)

    def apply(x_value: torch.Tensor) -> torch.Tensor:
        return apply_rotary_emb_torch(x_value, cos, sin, interleaved)

    actual, actual_tangent = torch.func.jvp(apply, (x,), (tangent,))
    pattern = "s d -> s 1 (d 2)" if interleaved else "s d -> s 1 (2 d)"
    expected = x * repeat(cos, pattern) + rotate_half(x, interleaved) * repeat(sin, pattern)
    expected_tangent = tangent * repeat(cos, pattern) + rotate_half(tangent, interleaved) * repeat(sin, pattern)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_tangent, expected_tangent)
