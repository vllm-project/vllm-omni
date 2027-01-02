# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare the single architecture to an independent dense capture-time reference."""

from __future__ import annotations

import math

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import AttentionConfig
from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import (
    MaskItem,
    MultiviewAttentionContext,
    MultiviewFlexMetadata,
    MultiviewLayout,
    PaddedAttentionGeometry,
    _make_pair_allowed,
    build_multiview_block_mask,
    build_multiview_flex_metadata,
    generation_attention_backend,
    maskless_kernel_override,
    padded_multiview_flex_attention,
    validate_multiview_backend,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _pair_predicate(metadata: MultiviewFlexMetadata, q_index: torch.Tensor, kv_index: torch.Tensor) -> torch.Tensor:
    pair_allowed = _make_pair_allowed(
        metadata.query_vectors(), metadata.key_vectors(), metadata.cross_view_past_window_seconds
    )
    return pair_allowed(q_index, kv_index)


def _layout(window: float = 0.4, backend: str = "triton") -> MultiviewLayout:
    return MultiviewLayout(
        items=(
            MaskItem((10, 1, 2), 2, is_control=True, seconds_per_frame=0.2),
            MaskItem((10, 1, 2), 2, seconds_per_frame=0.2),
            MaskItem((11, 1, 1), 1, view_offset=2, is_control=True, is_lidar=True, seconds_per_frame=0.1),
            MaskItem((11, 1, 1), 1, view_offset=2, is_lidar=True, seconds_per_frame=0.1),
        ),
        cross_view_past_window_seconds=window,
        caption_lengths=(2, 3),
        max_und_tokens=64,
        backend=backend,
    )


def _dense_reference(layout: MultiviewLayout, geometry: PaddedAttentionGeometry) -> torch.Tensor:
    # Construct records from sensor geometry, without consulting production token metadata.
    # A record is (real, control, text, sensor, capture_time); None marks padding.
    keys: list[tuple[bool, bool, bool, int, float] | None] = []
    for view, length in enumerate(layout.caption_lengths):
        keys.extend([(True, False, True, view, 0.0)] * length)
    keys.extend([None] * (geometry.padded_und_len - len(keys)))
    queries: list[tuple[bool, bool, bool, int, float] | None] = []
    for item in layout.items:
        for view in range(item.num_views):
            for frame in range(item.token_shape[0] // item.num_views):
                queries.extend(
                    [
                        (
                            True,
                            item.is_control,
                            False,
                            -2 if item.is_lidar else item.view_offset + view,
                            frame * item.seconds_per_frame,
                        )
                    ]
                    * (item.token_shape[1] * item.token_shape[2])
                )
    queries.extend([None] * (geometry.padded_q_len - len(queries)))
    keys.extend(queries)
    expected = torch.zeros(len(queries), len(keys), dtype=torch.bool)
    for qi, q in enumerate(queries):
        for ki, k in enumerate(keys):
            if q is None or k is None:
                allowed = q is None and k is None
            elif k[2]:
                allowed = q[3] == -2 or q[3] == k[3]
            elif q[3] == k[3]:
                allowed = True  # All same-sensor target and control edges span the clip.
            else:
                allowed = not q[1] and not k[1] and -1e-4 <= q[4] - k[4] <= layout.cross_view_past_window_seconds + 1e-4
            expected[qi, ki] = allowed
    return expected


@pytest.mark.cpu
@pytest.mark.parametrize("window", [0.0, 0.4, 0.40001])
def test_attention_pairs_match_independent_dense_reference(window: float) -> None:
    layout = _layout(window)
    geometry = PaddedAttentionGeometry(layout.gen_tokens, 64, 5, 64)
    metadata = build_multiview_flex_metadata(layout, geometry, "cpu")
    actual = _pair_predicate(metadata, torch.arange(64)[:, None], torch.arange(128)[None, :])
    expected = _dense_reference(layout, geometry)
    torch.testing.assert_close(actual, expected)
    assert metadata.timestamp.dtype == torch.float32
    mask = build_multiview_block_mask(metadata)
    torch.testing.assert_close(
        mask.mask_mod(torch.tensor(0), torch.tensor(0), torch.arange(64)[:, None], torch.arange(128)[None, :]), expected
    )
    # Both cross-view boundaries are inclusive; future keys are excluded, while
    # same-view future keys and same-view controls remain unrestricted.
    if window == 0.4:
        query = geometry.padded_und_len + 20 + 4  # camera 0 target, t=0.4
        other_target = geometry.padded_und_len + 20 + 10  # camera 1 target, t=0
        assert actual[query - 64, other_target]
        assert actual[query - 64, other_target + 4]  # t=0.4 upper boundary
        assert not actual[query - 64, other_target + 6]  # t=0.6 future cross-view
        assert actual[query - 64, query + 4]  # t=0.8 same-view future
        assert actual[query - 64, geometry.padded_und_len + 8]  # same-view future control
        assert not actual[: layout.gen_tokens, 5:64].any()  # text padding
        assert not actual[: layout.gen_tokens, 64 + layout.gen_tokens :].any()  # GEN padding


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("camera_rate", "lidar_rate", "lidar_frame", "visible"),
    [
        (0.20004, 0.1, 0, True),  # oldest key lies 8e-5 beyond the nominal past bound
        (0.20006, 0.1, 0, False),
        (0.2, 0.10002, 4, True),  # key lies 8e-5 beyond the nominal current-time bound
        (0.2, 0.10003, 4, False),
    ],
)
def test_capture_time_tolerance_at_both_boundaries(
    camera_rate: float, lidar_rate: float, lidar_frame: int, visible: bool
) -> None:
    layout = MultiviewLayout(
        items=(
            MaskItem((3, 1, 1), 1, seconds_per_frame=camera_rate),
            MaskItem((5, 1, 1), 1, view_offset=1, is_lidar=True, seconds_per_frame=lidar_rate),
        ),
        cross_view_past_window_seconds=0.4,
        caption_lengths=(2,),
        max_und_tokens=64,
    )
    metadata = build_multiview_flex_metadata(layout, PaddedAttentionGeometry(8, 64, 2, 64), "cpu")
    visible_pair = _pair_predicate(metadata, torch.tensor(2), torch.tensor(64 + 3 + lidar_frame))
    assert bool(visible_pair) is visible


@pytest.mark.cpu
@pytest.mark.parametrize("backend", ["fa4", "unknown", "", "flex"])
def test_backend_validation_rejects_unknown_backends(backend: str) -> None:
    with pytest.raises(ValueError, match="backend must be one of"):
        validate_multiview_backend(backend)


@pytest.mark.cpu
def test_backend_validation_accepts_runtime_backends() -> None:
    assert [validate_multiview_backend(name) for name in ("maskless", "triton")] == ["maskless", "triton"]
    with pytest.raises(RuntimeError, match="no sparse block geometry"):
        _ = _layout(backend="maskless").block_sizes


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("config", "backend", "source", "kernel"),
    [
        ({}, None, None, None),
        ({"default": {"backend": "FLASH_ATTN"}}, "FLASH_ATTN", "attention_config.default", None),
        ({"default": {"backend": "SAGE_ATTN"}}, "SAGE_ATTN", "attention_config.default", "sage"),
        ({"default": {"backend": "sage_attn"}}, "SAGE_ATTN", "attention_config.default", "sage"),
        (
            {"per_role": {"self": {"backend": "SAGE_ATTN"}}},
            "SAGE_ATTN",
            "attention_config.per_role['self'] (role_category fallback)",
            "sage",
        ),
        (
            {"per_role": {"cosmos3.gen": {"backend": "SAGE_ATTN"}}},
            "SAGE_ATTN",
            "attention_config.per_role['cosmos3.gen']",
            "sage",
        ),
        ({"per_role": {"cosmos3.und": {"backend": "SAGE_ATTN"}}}, None, None, None),
        (
            {"default": {"backend": "SAGE_ATTN"}, "per_role": {"cosmos3.gen": {"backend": "FLASH_ATTN"}}},
            "FLASH_ATTN",
            "attention_config.per_role['cosmos3.gen']",
            None,
        ),
        ({"presets": {"sage": {"backend": "SAGE_ATTN"}}, "layout": {"default": "sage"}}, None, None, None),
    ],
)
def test_generation_attention_backend_selects_the_maskless_kernel(
    config: dict, backend: str | None, source: str | None, kernel: str | None
) -> None:
    attention_config = AttentionConfig(**config)
    assert generation_attention_backend(attention_config) == (backend, source)
    assert maskless_kernel_override(attention_config) == kernel


@pytest.mark.cpu
def test_generation_attention_backend_without_attention_config() -> None:
    assert generation_attention_backend(None) == (None, None)
    assert maskless_kernel_override(None) is None


def _numerical_comparison(device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(37)
    layout = _layout()
    q_block, kv_block = layout.block_sizes
    q_len = math.ceil(layout.gen_tokens / q_block) * q_block
    und_len = math.ceil(layout.max_und_tokens / kv_block) * kv_block
    geometry = PaddedAttentionGeometry(layout.gen_tokens, q_len, 5, und_len)
    q = torch.randn(1, layout.gen_tokens, 4, 128, device=device, dtype=dtype)
    k = torch.randn(1, layout.gen_tokens, 2, 128, device=device, dtype=dtype)
    v = torch.randn_like(k)
    ku = torch.randn(1, 5, 2, 128, device=device, dtype=dtype)
    vu = torch.randn_like(ku)
    keys, values = torch.cat([ku, k], dim=1), torch.cat([vu, v], dim=1)
    dense_mask = _dense_reference(layout, geometry)[: layout.gen_tokens]
    dense_mask = torch.cat([dense_mask[:, :5], dense_mask[:, und_len : und_len + layout.gen_tokens]], dim=1).to(device)
    scores = q.float().transpose(1, 2) @ keys.float().repeat_interleave(2, dim=2).transpose(1, 2).transpose(-1, -2)
    scores = scores / math.sqrt(128)
    scores.masked_fill_(~dense_mask, -float("inf"))
    expected = (scores.softmax(-1) @ values.float().repeat_interleave(2, dim=2).transpose(1, 2)).transpose(1, 2)
    context = MultiviewAttentionContext(layout, {})
    actual = padded_multiview_flex_attention(q, k, v, ku, vu, context)
    torch.testing.assert_close(
        actual.float(),
        expected,
        rtol=0.02 if dtype == torch.bfloat16 else 1e-5,
        atol=0.01 if dtype == torch.bfloat16 else 1e-5,
    )


@pytest.mark.cpu
def test_triton_attention_numerically_matches_dense_on_cpu() -> None:
    _numerical_comparison("cpu", torch.float32)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA numerical comparison")
def test_cuda_attention_numerically_matches_dense() -> None:
    # Triton's production entrypoint compiles the dynamic-shape Flex kernel.
    _numerical_comparison("cuda", torch.bfloat16)
