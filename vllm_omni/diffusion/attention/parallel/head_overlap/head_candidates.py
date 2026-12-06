# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Conservative dense layouts and pure head partitions for real-layer trials."""

import math

import torch

_PACKED_FIELDS = frozenset(("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"))
# These are head-independent producer hints ignored by CUDA packed FlashAttention.
# State-bearing reference-cache, gate, mask and quantization extras remain excluded.
_PACKED_HINTS = frozenset(
    (
        "valid_kv_length",
        "npu_attn_varlen",
        "laser_input_scale",
        "vsa_h3_tile_size",
        "vsa_h3_ref_policy",
        "vsa_h3_ref_keep_rate",
        "vsa_h3_sparsity",
    )
)


def _packed_padding_eligible(metadata, rows):
    padding, extra = metadata.packed_padding, metadata.extra
    if not _PACKED_FIELDS <= extra.keys() or extra.keys() - _PACKED_FIELDS - _PACKED_HINTS:
        return False
    if not (
        type(padding.q_length) is int
        and type(padding.kv_length) is int
        and 0 < padding.q_length == padding.kv_length <= rows
        and extra["max_seqlen_q"] == padding.q_length
        and extra["max_seqlen_k"] == padding.kv_length
        and extra.get("valid_kv_length", padding.kv_length) == padding.kv_length
        and all(x is None for x in (metadata.joint_query, metadata.joint_key, metadata.joint_value))
    ):
        return False
    # The producer supplies canonical [0, valid] views of the complete
    # [real, pad] document boundaries. Heads are independent; retain the
    # original cu_seqlens and varlen dispatcher for every partition.
    for key, view in (("cu_seqlens_q", padding.cu_seqlens_q), ("cu_seqlens_k", padding.cu_seqlens_k)):
        cu = extra[key]
        if not (
            isinstance(cu, torch.Tensor)
            and isinstance(view, torch.Tensor)
            and cu.ndim == view.ndim == 1
            and cu.numel() == (2 if padding.q_length == rows else 3)
            and view.numel() == 2
            and cu.dtype == view.dtype == torch.int32
            and cu.is_contiguous()
            and view.is_contiguous()
            and cu.device == view.device
            and cu.data_ptr() == view.data_ptr()
        ):
            return False
    return True


def eligible(kernel, metadata, distributed_rows):
    owner = getattr(kernel, "__self__", None)
    if owner is None or getattr(owner, "causal", None) is not False or not hasattr(owner, "effective_attention"):
        return False
    _, backend, _ = owner.effective_attention()
    if backend is None or backend.get_name() != "FLASH_ATTN":
        return False
    if metadata is None:
        return True
    if any(
        x is not None
        for x in (
            metadata.query_ranges,
            metadata.cross_query_mask,
        )
    ):
        return False
    if metadata.full_attn_spans is not None:
        joint = metadata.joint_query, metadata.joint_key, metadata.joint_value
        if (
            any(x is None or x.ndim != 4 for x in joint)
            or joint[0].shape[1] != joint[1].shape[1]
            or joint[1].shape != joint[2].shape
            or metadata.packed_padding is not None
            or metadata.video_layout is not None
            or metadata.extra
            or metadata.joint_attn_mask is not None
            or (metadata.attn_mask is not None and metadata.attn_mask.ndim != 4)
        ):
            return False
        rows = distributed_rows + joint[0].shape[1]
        spans = metadata.full_attn_spans
        if len(spans) != 1:
            return False
        previous = 0
        for start, end in spans[0]:
            if type(start) is not int or type(end) is not int or not previous <= start < end <= rows:
                return False
            previous = end
        return True  # Keep the backend's original head-independent piecewise kernel.
    if metadata.attn_mask is not None or metadata.joint_attn_mask is not None:
        return False
    if metadata.packed_padding is not None:
        return _packed_padding_eligible(metadata, distributed_rows)
    layout = metadata.video_layout
    if layout is None:
        if metadata.extra:
            return False
    else:
        # Dense FA3 ignores grid geometry. Only admit a single fully occupied
        # video grid; masks, packed rows and sparse backends keep their routes.
        grid = metadata.extra.get("vsa_dit_seq_shape")
        if (
            layout.prefix_len != 0
            or layout.video_spans
            or layout.used_len != distributed_rows
            or layout.latent_grid is None
            or math.prod(layout.latent_grid) != distributed_rows
            or len(metadata.extra) != 1
            or type(grid) is not tuple
            or any(type(dim) is not int for dim in grid)
            or grid != layout.latent_grid
            or metadata.joint_query is not None
        ):
            return False
    return (
        metadata.attn_mask is None
        and metadata.joint_attn_mask is None
        and metadata.full_attn_spans is None
        and metadata.query_ranges is None
        and metadata.packed_padding is None
        and metadata.cross_query_mask is None
    )


def estimated_waves(widths, rows, sms):
    """SM90 candidate-generation estimate, not an observed kernel launch grid."""
    tiles = math.ceil(rows / 128)
    return sum(math.ceil(tiles * width / sms) for width in widths)


def candidates(heads, rows, sms):
    """Rank two efficient head pairs and two bounded three-group partitions.

    Three groups reduce the exposed final return. Keep just two wave-efficient
    edge sizes alongside the least and most balanced minimum-wave pairs.
    This bounds exploration without depending on particular model shapes.
    The wave estimate generates candidates; real complete-core costs decide.
    """
    if heads < 2 or heads > 32 or estimated_waves((heads,), rows, sms) < 2:
        return ()
    pairs = [(small, heads - small) for small in range(1, heads // 2 + 1)]
    waves = min(estimated_waves(parts, rows, sms) for parts in pairs)
    pairs = [parts for parts in pairs if estimated_waves(parts, rows, sms) == waves]
    pairs = list(dict.fromkeys((pairs[0], pairs[-1])))
    triples = [(edge, heads - 2 * edge, edge) for edge in range(1, heads // 3 + 1)]
    triples.sort(key=lambda parts: (estimated_waves(parts, rows, sms), parts[0]))
    if len(triples) > 1:
        first, last = max(triples[0][0], triples[1][0]), min(triples[0][0], triples[1][0])
        asymmetric = (first, heads - first - last, last)
        # A longer leading calculation can cover the next Q/K/V input while
        # a shorter final group exposes less return traffic. Keep a symmetric
        # control and replace only one candidate, without adding wave cost.
        if estimated_waves(asymmetric, rows, sms) <= estimated_waves(triples[1], rows, sms):
            triples[1] = asymmetric
    # Equal-shape Q/K/V input traffic is three times the output traffic.
    # This estimates exposed endpoints only, not measured CE bandwidth or
    # whether the leading group's computation can cover the following input.
    ordered: list[tuple[int, ...]] = sorted(
        [*pairs, *triples[:2]],
        key=lambda parts: (estimated_waves(parts, rows, sms), 3 * parts[0] + parts[-1], len(parts)),
    )
    # A two-candidate layer budget must not spend both slots on one pipeline
    # depth when another depth has the same estimated compute cost. Real core
    # measurements, rather than the endpoint estimate, resolve that tie.
    waves = estimated_waves(ordered[0], rows, sms)
    alternative = next(
        (p for p in ordered[1:] if len(p) != len(ordered[0]) and estimated_waves(p, rows, sms) == waves), None
    )
    if alternative is not None:
        ordered.remove(alternative)
        ordered.insert(1, alternative)
    return tuple(ordered)
