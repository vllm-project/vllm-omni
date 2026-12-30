# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Utility helpers for KV cache manipulation, TP routing, and merge/slice."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger

from .initialization import compute_connector_zmq_port

logger = init_logger(__name__)

LayerKV = torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor]

# Layout kinds returned by ``resolve_layer_kv_layout``.  Every accepted layout
# exposes K/V views with four dimensions and a known paged-block axis.
LAYOUT_PAIR = "pair"
LAYOUT_PACKED_4D = "packed4d"
LAYOUT_STACKED_DIM0 = "stacked_dim0"
LAYOUT_STACKED_DIM1 = "stacked_dim1"
LAYOUT_STACKED_DIM0_HEAD_MAJOR = "stacked_dim0_head_major"
LAYOUT_STACKED_DIM1_HEAD_MAJOR = "stacked_dim1_head_major"
LAYOUT_DIM2_4D = "dim2_4d"
LAYOUT_DIM2_5D = "dim2_5d"
LAYOUT_STACKED = "stacked"

# KVCacheLayout spellings that place H (the KV-head axis) before N
# (the block-size axis).  ``HND`` is vLLM's legacy alias for ``LBHNC``.
_HEAD_MAJOR_KV_CACHE_LAYOUTS = frozenset({"HND", "LBHNC", "BLHNC"})
# Head-axis position in the original 5-D tensor for each head-major form.
_HEAD_MAJOR_HEAD_AXIS = {
    LAYOUT_STACKED_DIM0_HEAD_MAJOR: 2,
    LAYOUT_STACKED_DIM1_HEAD_MAJOR: 2,
    LAYOUT_DIM2_5D: 1,
}


def _normalize_kv_cache_layout_name(layout: Any) -> str | None:
    name = getattr(layout, "name", layout)
    if not isinstance(name, str):
        return None
    name = name.strip().upper()
    return name or None


def get_kv_cache_layout_name(cache_config: Any) -> str | None:
    """Return the resolved ``CacheConfig.kv_cache_layout`` name, if any."""
    if cache_config is None:
        return None
    layout = getattr(cache_config, "kv_cache_layout", None)
    if layout is None:
        getter = getattr(cache_config, "get_resolved_kv_cache_layout", None)
        if callable(getter):
            try:
                layout = getter()
            except ValueError:
                return None
    return _normalize_kv_cache_layout_name(layout)


def get_local_kv_head_count(model_config: Any, vllm_config: Any) -> int | None:
    """Return this rank's local KV-head count for the configured model."""
    if model_config is None or vllm_config is None:
        return None
    parallel_config = getattr(vllm_config, "parallel_config", None)
    getter = getattr(model_config, "get_num_kv_heads", None)
    if parallel_config is None or not callable(getter):
        return None
    try:
        head_count = getter(parallel_config)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None
    if isinstance(head_count, int) and head_count > 0:
        return head_count
    return None


@dataclass(frozen=True)
class LayerKVLayout:
    """Normalized, writable K/V views and the paged-block dimension.

    Strict resolution always yields 4-D views. The backward-compatible
    non-strict path may return lower-rank views for legacy layouts.
    """

    kind: str
    key_blocks: torch.Tensor
    value_blocks: torch.Tensor
    block_axis: int


# Per-sample KV for SamplingParams.n > 1 into a diffusion stage, for a sending
# stage that opts in with ``omni_kv_config["per_sample_kv"]``: the stage pool
# gives each sample its own global request id, so the AR runner sends each
# sample's KV under its own key, and the orchestrator gives the diffusion
# request the sample count to receive.
PER_SAMPLE_KV_CONFIG_KEY = "per_sample_kv"
PER_SAMPLE_KV_COUNT_KEY = "omni_per_sample_kv_count"


def per_sample_kv_request_id(request_id: str, index: int) -> str:
    """KV transfer key (global request id) of sample ``index`` of request ``request_id``."""
    return f"{request_id}-sample{index}"


def per_sample_kv_count(sampling_params: Any) -> int:
    """Number of per-sample KV caches a diffusion request receives (1: a single KV)."""
    extra_args = getattr(sampling_params, "extra_args", None) or {}
    return int(extra_args.get(PER_SAMPLE_KV_COUNT_KEY, 1))


# ------------------------------------------------------------------ #
#  TP Topology
# ------------------------------------------------------------------ #


@dataclass(frozen=True)
class KVTPTopology:
    """Immutable descriptor for a KV-transfer parallel mapping.

    Captures sender/receiver parallel sizes and the local rank within
    that parallel dimension.  Works for any divisible parallel dimension
    (TP, SP, Ring Attention).
    """

    source_tp_size: int
    target_tp_size: int
    local_rank: int

    def __post_init__(self) -> None:
        if self.source_tp_size <= 0 or self.target_tp_size <= 0:
            raise ValueError(
                f"Parallel sizes must be positive: "
                f"source_tp_size={self.source_tp_size}, target_tp_size={self.target_tp_size}"
            )
        if self.local_rank < 0:
            raise ValueError(f"local_rank must be non-negative, got {self.local_rank}")

    @property
    def is_heterogeneous(self) -> bool:
        return self.source_tp_size != self.target_tp_size

    @property
    def ratio(self) -> int:
        """Larger parallel size divided by smaller. Always >= 1."""
        return max(self.source_tp_size, self.target_tp_size) // min(self.source_tp_size, self.target_tp_size)


# ------------------------------------------------------------------ #
#  Runtime TP detection
# ------------------------------------------------------------------ #


def get_local_tp_rank() -> int:
    """Return the TP-local rank of this worker process.

    Uses ``get_tensor_model_parallel_rank()`` which returns the rank
    within the TP group only, not the stage-global rank.
    """
    try:
        return get_tensor_model_parallel_rank()
    except Exception:
        logger.debug("TP parallel state not initialized, falling back to LOCAL_RANK env", exc_info=True)
    try:
        return int(os.environ.get("LOCAL_RANK", "0"))
    except (ValueError, TypeError):
        return 0


def get_tp_world_size() -> int:
    """Return the TP world size (tensor-parallel dimension only).

    Uses ``get_tensor_model_parallel_world_size()`` so that
    cfg_parallel, SP, PP etc. are not included in the count.
    """
    try:
        return get_tensor_model_parallel_world_size()
    except Exception:
        logger.debug("TP parallel state not initialized, defaulting world_size=1", exc_info=True)
    return 1


def get_omni_replica_id() -> int:
    """Return the Omni replica id for this worker process."""
    try:
        replica_id = int(os.environ.get("VLLM_OMNI_REPLICA_ID", "0"))
    except (ValueError, TypeError):
        return 0
    return max(replica_id, 0)


# ------------------------------------------------------------------ #
#  ZMQ port computation
# ------------------------------------------------------------------ #


def kv_zmq_port(
    base_port: int,
    from_stage: int,
    local_rank: int = 0,
    replica_id: int | None = None,
) -> int:
    """Compute the ZMQ port for a KV-transfer connector.

    Each Omni replica and TP rank gets its own port so multi-replica or
    TP > 1 deployments do not cause ``EADDRINUSE`` when multiple sender
    workers bind on the same host. The formula is backward-compatible:
    replica 0 / rank 0 produces the previous ``base + OFFSET + stage`` port.

    """
    replica = get_omni_replica_id() if replica_id is None else max(int(replica_id), 0)
    return compute_connector_zmq_port(
        base_port,
        purpose="kv_transfer",
        from_stage=from_stage,
        local_rank=local_rank,
        replica_id=replica,
    )


# ------------------------------------------------------------------ #
#  TP topology validation and rank routing
# ------------------------------------------------------------------ #


def validate_kv_tp_topology(topo: KVTPTopology) -> None:
    """Reject heterogeneous TP mappings that cannot be routed losslessly."""
    larger = max(topo.source_tp_size, topo.target_tp_size)
    smaller = min(topo.source_tp_size, topo.target_tp_size)
    if larger % smaller != 0:
        raise ValueError(
            f"KV TP mapping must be divisible: "
            f"source_tp_size={topo.source_tp_size}, "
            f"target_tp_size={topo.target_tp_size}"
        )


def get_kv_target_ranks(topo: KVTPTopology) -> list[int]:
    """Which remote ranks this local rank sends KV shards to (send side)."""
    validate_kv_tp_topology(topo)
    if topo.source_tp_size == topo.target_tp_size:
        return [topo.local_rank]
    if topo.source_tp_size > topo.target_tp_size:
        return [topo.local_rank // (topo.source_tp_size // topo.target_tp_size)]
    ratio = topo.target_tp_size // topo.source_tp_size
    return [topo.local_rank * ratio + i for i in range(ratio)]


def get_kv_source_ranks(topo: KVTPTopology) -> list[int]:
    """Which remote ranks this local rank receives KV shards from (recv side)."""
    validate_kv_tp_topology(topo)
    if topo.source_tp_size == topo.target_tp_size:
        return [topo.local_rank]
    if topo.source_tp_size > topo.target_tp_size:
        ratio = topo.source_tp_size // topo.target_tp_size
        return [topo.local_rank * ratio + i for i in range(ratio)]
    return [topo.local_rank // (topo.target_tp_size // topo.source_tp_size)]


# ------------------------------------------------------------------ #
#  Rank-aware connector key building
# ------------------------------------------------------------------ #


def get_kv_connector_key(
    req_id: str,
    from_stage: int | str,
    chunk_id: int,
    from_rank: int,
    to_rank: int,
) -> str:
    """Build connector key that includes rank info for KV transfers.

    Format matches PR #2677: ``{req_id}_{from_stage}_{chunk_id}_{from_rank}_{to_rank}``
    """
    return f"{req_id}_{from_stage}_{chunk_id}_{from_rank}_{to_rank}"


def build_rank_aware_send_keys(
    request_id: str,
    from_stage: str,
    to_stage: str,
    topo: KVTPTopology,
    hook: Callable | None = None,
) -> list[str]:
    """Build send-side connector keys, checking injectable hook first."""
    if callable(hook):
        keys = list(hook(request_id, from_stage, to_stage))
        if keys:
            return keys
    if topo.source_tp_size <= 1 and topo.target_tp_size <= 1:
        return [f"omni_{from_stage}_to_{to_stage}_kv_cache_{request_id}"]
    target_ranks = get_kv_target_ranks(topo)
    return [get_kv_connector_key(request_id, from_stage, 0, topo.local_rank, r) for r in target_ranks]


def build_rank_aware_recv_keys(
    request_id: str,
    from_stage: str,
    to_stage: str,
    topo: KVTPTopology,
    hook: Callable | None = None,
) -> list[tuple[str, int | None]]:
    """Build recv-side connector keys with sender rank info.

    Returns a list of ``(key, from_rank)`` tuples.  ``from_rank`` is
    ``None`` when TP <= 1 (single sender, no per-rank routing needed).
    For TP > 1, ``from_rank`` identifies which sender rank owns the
    key so that the connector can route metadata queries to the
    correct endpoint.
    """
    if callable(hook):
        raw = list(hook(request_id, from_stage, to_stage))
        if raw:
            if isinstance(raw[0], tuple):
                return raw
            # Hook returned plain strings (e.g. OmniConnectorModelRunnerMixin.
            # get_rank_aware_kv_keys). Reconstruct from_rank from topology so
            # Mooncake connector can route metadata queries to the correct
            # sender endpoint in heterogeneous TP.
            # TODO: have the mixin return (key, from_rank) tuples directly
            # to avoid this indirect reconstruction.
            source_ranks = get_kv_source_ranks(topo)
            if len(raw) == len(source_ranks):
                return list(zip(raw, source_ranks))
            return [(k, None) for k in raw]
    if topo.source_tp_size <= 1 and topo.target_tp_size <= 1:
        return [(f"omni_{from_stage}_to_{to_stage}_kv_cache_{request_id}", None)]
    source_ranks = get_kv_source_ranks(topo)
    return [(get_kv_connector_key(request_id, from_stage, 0, r, topo.local_rank), r) for r in source_ranks]


# ------------------------------------------------------------------ #
#  KV tensor head slicing (heterogeneous TP)
# ------------------------------------------------------------------ #


def slice_kv_tensor_heads(
    tensor: torch.Tensor | None,
    offset_in_shard: int,
    num_slices: int,
) -> torch.Tensor | None:
    """Slice one KV tensor along its head dimension (dim 1)."""
    if tensor is None:
        return None
    if not isinstance(tensor, torch.Tensor):
        return tensor
    if tensor.dim() < 2:
        raise ValueError(f"Expected KV tensor with a head dimension, got shape={tuple(tensor.shape)}")
    if num_slices <= 0:
        raise ValueError(f"num_slices must be > 0, got {num_slices}")
    if not (0 <= offset_in_shard < num_slices):
        raise ValueError(f"offset_in_shard must be in [0, {num_slices}), got {offset_in_shard}")

    heads_in_shard = tensor.shape[1]
    if heads_in_shard % num_slices != 0:
        raise ValueError(
            "KV head count must be divisible for heterogeneous TP slicing: "
            f"heads_in_shard={heads_in_shard}, num_slices={num_slices}"
        )

    heads_per_slice = heads_in_shard // num_slices
    start = offset_in_shard * heads_per_slice
    end = start + heads_per_slice
    return tensor[:, start:end, ...].contiguous()


def slice_layer_blocks(
    layer_blocks: dict[str, Any],
    offset_in_shard: int,
    num_slices: int,
) -> dict[str, list[torch.Tensor | None]]:
    """Slice all KV layers for one logical receiver rank."""
    sliced_blocks: dict[str, list[torch.Tensor | None]] = {}
    for cache_name in ("key_cache", "value_cache"):
        cache_list = layer_blocks.get(cache_name, [])
        sliced_blocks[cache_name] = [
            slice_kv_tensor_heads(tensor, offset_in_shard, num_slices) for tensor in cache_list
        ]
    return sliced_blocks


# ------------------------------------------------------------------ #
#  Multi-rank merge and receiver-side slice
# ------------------------------------------------------------------ #


def merge_received_rank_shards(
    payloads: list[dict[str, Any]],
    merger: Callable | None = None,
) -> dict[str, Any] | None:
    """Merge multiple source-rank KV shards for one target rank.

    When *merger* is provided (injectable hook), it is called directly.
    Otherwise the default merges along the head dimension (dim 1).
    """
    if callable(merger):
        return merger(payloads)
    if not payloads:
        return None
    if len(payloads) == 1:
        return payloads[0]

    base_payload = payloads[0]
    if not isinstance(base_payload, dict) or "layer_blocks" not in base_payload:
        return base_payload

    merged: dict[str, Any] = {
        "request_id": base_payload.get("request_id"),
        "block_ids": list(base_payload.get("block_ids", [])),
        "metadata": dict(base_payload.get("metadata", {})),
    }
    merged_layer_blocks: dict[str, list[torch.Tensor | None]] = {}

    for cache_name in ("key_cache", "value_cache"):
        cache_lists = [payload.get("layer_blocks", {}).get(cache_name, []) for payload in payloads]
        num_layers = max((len(cache_list) for cache_list in cache_lists), default=0)
        merged_cache: list[torch.Tensor | None] = []

        for layer_idx in range(num_layers):
            layer_tensors = [
                cache_list[layer_idx]
                for cache_list in cache_lists
                if layer_idx < len(cache_list) and cache_list[layer_idx] is not None
            ]
            if not layer_tensors:
                merged_cache.append(None)
            elif len(layer_tensors) == 1 or not isinstance(layer_tensors[0], torch.Tensor):
                merged_cache.append(layer_tensors[0])
            else:
                merged_cache.append(torch.cat(layer_tensors, dim=1).contiguous())

        merged_layer_blocks[cache_name] = merged_cache

    merged["layer_blocks"] = merged_layer_blocks
    return merged


def slice_received_rank_shard(
    payload: dict[str, Any] | None,
    topo: KVTPTopology,
    slicer: Callable | None = None,
) -> dict[str, Any] | None:
    """Optionally slice a received payload to extract this rank's portion.

    Used when ``to_tp > from_tp``: the sender sent full heads and each
    receiver rank slices out its own subset.
    """
    if callable(slicer):
        return slicer(payload)
    if not payload or topo.target_tp_size <= topo.source_tp_size or "layer_blocks" not in payload:
        return payload

    metadata = payload.get("metadata", {})
    slice_metadata = metadata.get("tp_head_slice") if isinstance(metadata, dict) else None
    if isinstance(slice_metadata, dict) and slice_metadata.get("applied"):
        tagged_rank = slice_metadata.get("target_rank")
        if tagged_rank is not None and tagged_rank != topo.local_rank:
            logger.warning(
                "Received pre-sliced KV payload for unexpected target rank: expected=%s got=%s",
                topo.local_rank,
                tagged_rank,
            )
        return payload

    ratio = topo.target_tp_size // topo.source_tp_size
    offset_in_sender = topo.local_rank % ratio
    updated_metadata = dict(metadata) if isinstance(metadata, dict) else {}
    updated_metadata["tp_head_slice"] = {
        "applied": True,
        "side": "receiver",
        "target_rank": topo.local_rank,
        "from_tp": topo.source_tp_size,
        "to_tp": topo.target_tp_size,
        "offset_in_shard": offset_in_sender,
        "num_slices": ratio,
    }
    return {
        "request_id": payload.get("request_id"),
        "layer_blocks": slice_layer_blocks(payload["layer_blocks"], offset_in_sender, ratio),
        "block_ids": list(payload.get("block_ids", [])),
        "metadata": updated_metadata,
    }


def _pair_block_axis(key_blocks: torch.Tensor, block_size: int | None) -> int:
    if block_size is None:
        return 1
    head_axis_matches = key_blocks.shape[1] == block_size
    block_axis_matches = key_blocks.shape[2] == block_size
    if head_axis_matches and block_axis_matches:
        # Canonical vLLM pair layout is [nb, block_size, H, D]; prefer it
        # when H equals block_size and the shape alone cannot distinguish.
        return 1
    if head_axis_matches:
        return 1
    if block_axis_matches:
        return 2
    return 1


def _resolve_legacy_layer_kv_layout(
    layer_kv: LayerKV,
    *,
    req_id: str,
    layer_idx: int,
    block_size: int | None,
) -> LayerKVLayout | None:
    """Resolve the layouts accepted by the pre-PR normalizer.

    This path deliberately keeps the old precedence and does not require
    four-dimensional views.  Existing Omni models use these layouts; only the
    Hunyuan PD path opts into the stricter resolver.
    """
    if isinstance(layer_kv, torch.Tensor):
        if (
            layer_kv.ndim == 4
            and block_size is not None
            and layer_kv.shape[2] == block_size
            and layer_kv.shape[-1] % 2 == 0
        ):
            head_dim = layer_kv.shape[-1] // 2
            key_blocks, value_blocks = layer_kv.transpose(1, 2).split(head_dim, dim=-1)
            return LayerKVLayout(LAYOUT_PACKED_4D, key_blocks, value_blocks, 1)
        if layer_kv.ndim >= 3 and layer_kv.shape[0] == 2:
            return LayerKVLayout(LAYOUT_STACKED, layer_kv[0], layer_kv[1], 1)
        if layer_kv.ndim >= 3 and layer_kv.shape[1] == 2:
            return LayerKVLayout(LAYOUT_STACKED, layer_kv[:, 0], layer_kv[:, 1], 1)
        return None
    if isinstance(layer_kv, (tuple, list)):
        if len(layer_kv) != 2:
            return None
        key_blocks, value_blocks = layer_kv
        if (
            not isinstance(key_blocks, torch.Tensor)
            or not isinstance(value_blocks, torch.Tensor)
            or key_blocks.ndim < 2
            or value_blocks.ndim < 2
        ):
            return None
        block_axis = _pair_block_axis(key_blocks, block_size) if key_blocks.ndim == 4 else 1
        return LayerKVLayout(LAYOUT_PAIR, key_blocks, value_blocks, block_axis)
    return None


def resolve_layer_kv_layout(
    layer_kv: LayerKV,
    *,
    req_id: str = "",
    layer_idx: int = -1,
    block_size: int | None = None,
    strict: bool = True,
    kv_cache_layout: str | None = None,
    num_kv_heads: int | None = None,
    _quiet: bool = False,
) -> LayerKVLayout | None:
    """Resolve a paged KV cache into writable K/V views and its block axis.

    This is the single source of truth for the strict Hunyuan PD extraction and
    receive-side write-back.  With ``strict=True`` (the default), accepted
    layouts always produce four-dimensional K/V views so the block dimension is
    unambiguous:

    * packed 4-D ``[nb, H, bs, 2*D]`` (requires ``block_size`` to match dim 2);
    * stacked 5-D ``[2, nb, bs, H, D]`` or ``[nb, 2, bs, H, D]``;
    * Ascend dim-2 5-D ``[nb, H, 2, bs, D]``;
    * Ascend dim-2 4-D ``[nb, H, 2, D]`` only when ``block_size == 1`` (there is
      no block-size dimension; it maps to ``[nb, 1, H, D]`` K/V views);
    * a tuple/list ``(K, V)`` of 4-D tensors.

    When ``kv_cache_layout`` is a head-major layout (``HND``/``LBHNC``/``BLHNC``),
    the resolver also accepts head-major 5-D forms ``[2, nb, H, bs, D]``,
    ``[nb, 2, H, bs, D]``, and ``[nb, H, 2, bs, D]`` and fixes K/V pair block
    axis to 2. The layout name does not identify which axis is K/V, so when a
    head-major shape matches more than one of those forms the optional
    ``num_kv_heads`` (the rank-local KV-head count) selects the form whose head
    axis matches. If more than one interpretation remains (for example
    ``[2, 2, 2, bs, D]`` with two local KV heads), the shape is rejected rather
    than guessed. Callers that know the physical layout should pass it; when
    omitted, the historical shape-only interpretation is retained for
    compatibility with existing NHD/dim-2 callers.

    A raw dim-2 4-D tensor with ``block_size != 1`` has no block-size dimension
    and is rejected; its shape overlaps packed 4-D when ``block_size == 2``.
    Five-dimensional shapes that match more than one K/V or block axis
    interpretation are rejected instead of defaulting to an axis.  K/V pairs
    retain the canonical ``[nb, block_size, H, D]`` block axis when ``H`` and
    ``block_size`` overlap.  The received KV writer must therefore only accept
    layouts that this helper accepts.

    ``strict=False`` preserves the layouts accepted by the pre-PR normalizer:
    legacy stacked tensors (including 3-D/4-D), packed 4-D, and K/V pairs of
    two or more dimensions. It does not try the strict parser first, so
    existing Omni KV callers keep their historical interpretation. The Hunyuan
    send/receive paths opt into ``strict=True``.
    """
    warn = logger.debug if _quiet else logger.warning
    layout_name = _normalize_kv_cache_layout_name(kv_cache_layout)
    head_major = layout_name in _HEAD_MAJOR_KV_CACHE_LAYOUTS
    if not strict:
        legacy_layout = _resolve_legacy_layer_kv_layout(
            layer_kv,
            req_id=req_id,
            layer_idx=layer_idx,
            block_size=block_size,
        )
        if legacy_layout is not None:
            return legacy_layout
        warn(
            "Layer %s for request %s has unsupported legacy KV shape %s",
            layer_idx,
            req_id,
            tuple(layer_kv.shape) if isinstance(layer_kv, torch.Tensor) else type(layer_kv).__name__,
        )
        return None

    if isinstance(layer_kv, torch.Tensor):
        ndim = layer_kv.ndim
        if ndim == 4:
            if block_size is not None and layer_kv.shape[2] == block_size and layer_kv.shape[-1] % 2 == 0:
                if block_size == 2 and layer_kv.shape[2] == 2:
                    warn(
                        "Layer %s for request %s has ambiguous 4-D KV shape %s with "
                        "block_size=2 (packed vs dim-2); refusing to guess",
                        layer_idx,
                        req_id,
                        tuple(layer_kv.shape),
                    )
                    return None
                head_dim = layer_kv.shape[-1] // 2
                key_blocks, value_blocks = layer_kv.transpose(1, 2).split(head_dim, dim=-1)
                kind, block_axis = LAYOUT_PACKED_4D, 1
            elif block_size == 1 and layer_kv.shape[2] == 2:
                # There is no block-size dimension. With block_size=1 the
                # original block axis is dim 0; the normalized K/V views gain a
                # singleton block-size dim, so their block axis is 1.
                key_blocks = layer_kv[:, :, 0, :].unsqueeze(1)
                value_blocks = layer_kv[:, :, 1, :].unsqueeze(1)
                kind, block_axis = LAYOUT_DIM2_4D, 1
            elif layer_kv.shape[2] == 2:
                warn(
                    "Layer %s for request %s has unsupported dim-2 4-D KV shape %s; "
                    "a paged block-size dimension is required (only block_size=1 is supported)",
                    layer_idx,
                    req_id,
                    tuple(layer_kv.shape),
                )
                return None
            else:
                warn(
                    "Layer %s for request %s has invalid 4-D KV shape %s: expected packed [nb, H, bs, 2*D]",
                    layer_idx,
                    req_id,
                    tuple(layer_kv.shape),
                )
                return None
        elif ndim == 5:
            candidates: list[tuple[str, torch.Tensor, torch.Tensor, int, int]] = []
            if head_major:
                # The cache layout fixes the physical order but not whether K/V
                # is the leading or a middle axis.  Accept only head-major
                # interpretations and reject shapes where both remain possible
                # after optional head-count filtering (for example
                # [2, 2, 2, bs, D] with H=2), rather than letting the dim-2 NHD
                # heuristic silently select the wrong block axis.
                if layer_kv.shape[0] == 2:
                    candidates.append(
                        (
                            LAYOUT_STACKED_DIM0_HEAD_MAJOR,
                            layer_kv[0],
                            layer_kv[1],
                            2,
                            3,
                        )
                    )
                if layer_kv.shape[1] == 2:
                    candidates.append(
                        (
                            LAYOUT_STACKED_DIM1_HEAD_MAJOR,
                            layer_kv[:, 0],
                            layer_kv[:, 1],
                            2,
                            3,
                        )
                    )
                if layer_kv.shape[2] == 2:
                    candidates.append(
                        (
                            LAYOUT_DIM2_5D,
                            layer_kv[:, :, 0, :],
                            layer_kv[:, :, 1, :],
                            2,
                            3,
                        )
                    )
            else:
                if layer_kv.shape[0] == 2:
                    candidates.append((LAYOUT_STACKED_DIM0, layer_kv[0], layer_kv[1], 1, 2))
                if layer_kv.shape[1] == 2:
                    candidates.append((LAYOUT_STACKED_DIM1, layer_kv[:, 0], layer_kv[:, 1], 1, 2))
                if layer_kv.shape[2] == 2:
                    candidates.append(
                        (
                            LAYOUT_DIM2_5D,
                            layer_kv[:, :, 0, :],
                            layer_kv[:, :, 1, :],
                            2,
                            3,
                        )
                    )
            if block_size is not None:
                candidates = [candidate for candidate in candidates if layer_kv.shape[candidate[4]] == block_size]
            if head_major and len(candidates) > 1 and num_kv_heads is not None:
                candidates = [
                    candidate
                    for candidate in candidates
                    if layer_kv.shape[_HEAD_MAJOR_HEAD_AXIS[candidate[0]]] == num_kv_heads
                ]
            if len(candidates) != 1:
                warn(
                    "Layer %s for request %s has unsupported or ambiguous 5-D KV shape %s with "
                    "block_size=%s layout=%s; refusing to guess",
                    layer_idx,
                    req_id,
                    tuple(layer_kv.shape),
                    block_size,
                    layout_name,
                )
                return None
            kind, key_blocks, value_blocks, block_axis, _ = candidates[0]
        else:
            warn(
                "Layer %s for request %s has unsupported stacked KV shape %s",
                layer_idx,
                req_id,
                tuple(layer_kv.shape),
            )
            return None
    elif isinstance(layer_kv, (tuple, list)):
        if len(layer_kv) != 2:
            warn(f"Layer {layer_idx} for request {req_id} has KV pair length {len(layer_kv)} (expected 2)")
            return None
        key_blocks, value_blocks = layer_kv
        if not isinstance(key_blocks, torch.Tensor) or not isinstance(value_blocks, torch.Tensor):
            warn(f"Layer {layer_idx} for request {req_id} has non-tensor KV pair entries")
            return None
        kind = LAYOUT_PAIR
        if key_blocks.ndim != 4 or value_blocks.ndim != 4:
            warn(
                "Layer %s for request %s has unsupported pair KV shapes key=%s value=%s; expected 4-D paged blocks",
                layer_idx,
                req_id,
                tuple(key_blocks.shape),
                tuple(value_blocks.shape),
            )
            return None
        if head_major:
            if block_size is not None and key_blocks.shape[2] != block_size:
                warn(
                    "Layer %s for request %s has head-major KV pair shape %s with "
                    "block_axis=2 but block_size=%s; refusing to guess",
                    layer_idx,
                    req_id,
                    tuple(key_blocks.shape),
                    block_size,
                )
                return None
            block_axis = 2
        else:
            block_axis = _pair_block_axis(key_blocks, block_size)
    else:
        warn(f"Layer {layer_idx} for request {req_id} has unsupported KV type {type(layer_kv).__name__}")
        return None

    if key_blocks.ndim != 4 or value_blocks.ndim != 4:
        warn(
            "Layer %s for request %s has unsupported normalized KV shapes key=%s value=%s",
            layer_idx,
            req_id,
            tuple(key_blocks.shape),
            tuple(value_blocks.shape),
        )
        return None
    return LayerKVLayout(kind, key_blocks, value_blocks, block_axis)


def normalize_layer_kv(
    layer_kv: LayerKV,
    *,
    req_id: str = "",
    layer_idx: int = -1,
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Normalize one layer KV cache to a ``(key_blocks, value_blocks)`` tuple.

    In vLLM, different attention backends return paged-attention KV blocks
    with different layouts.  For example:

    * **FlashAttention** (``vllm/v1/attention/backends/flash_attn.py``)
      returns shape ``(2, num_blocks, block_size, num_kv_heads, head_size)``
      – the key/value dimension is at **dim 0**.
    * **FlashInfer** (``vllm/v1/attention/backends/flashinfer.py``)
      returns shape ``(num_blocks, 2, block_size, num_kv_heads, head_size)``
      – the key/value dimension is at **dim 1**.

    This utility handles both layouts (and the tuple case) so that
    downstream code can work with any backend.

    Supported layouts:

    * **Stacked tensor** ``[2, num_blocks, block_size, n_heads, head_dim]`` –
      dim-0 selects key / value.
    * **Stacked tensor** ``[num_blocks, 2, block_size, n_heads, head_dim]`` –
      dim-1 selects key / value.
    * **Packed tensor** ``[num_blocks, n_heads, block_size, 2 * head_dim]`` –
      vLLM >= 0.23 FlashAttention packs K and V into the last (content)
      dimension.  Only recognized when *block_size* is provided and matches
      dim 2, to avoid misreading other 4-D layouts.
    * **Tuple** ``(key_tensor, value_tensor)`` – returned as-is after
      validation.

    Args:
        layer_kv: The raw KV cache (tensor or tuple) for the layer.
        req_id: Request ID used only for diagnostic log messages.
        layer_idx: Layer index used only for diagnostic log messages.
        block_size: The paged-attention block size, required to recognize
            the packed 4-D layout.

    Returns:
        ``(key_blocks, value_blocks)`` if *layer_kv* is valid, ``None``
        otherwise.
    """
    if isinstance(layer_kv, torch.Tensor):
        if (
            layer_kv.ndim == 4
            and block_size is not None
            and layer_kv.shape[2] == block_size
            and layer_kv.shape[-1] % 2 == 0
        ):
            # vLLM >= 0.23 FlashAttention layout: (num_blocks, n_heads,
            # block_size, 2 * head_dim).  Unpack the same way
            # FlashAttentionImpl does: move block_size before heads, then
            # split the content dim into the K and V halves.  Checked before
            # the stacked layouts (which are 5-D in practice) so that a
            # 2-KV-head packed tensor is not misread as a dim-1 stack.
            head_dim = layer_kv.shape[-1] // 2
            key_blocks, value_blocks = layer_kv.transpose(1, 2).split(head_dim, dim=-1)
        elif layer_kv.ndim >= 3 and layer_kv.shape[0] == 2:
            key_blocks = layer_kv[0]
            value_blocks = layer_kv[1]
        elif layer_kv.ndim >= 3 and layer_kv.shape[1] == 2:
            key_blocks = layer_kv[:, 0]
            value_blocks = layer_kv[:, 1]
        else:
            logger.warning(
                f"Layer {layer_idx} for request {req_id} has invalid stacked KV shape: "
                f"expected [2, ...], [..., 2, ...] at dim 0/1, or packed "
                f"[num_blocks, n_heads, block_size, 2*head_dim], got {tuple(layer_kv.shape)}"
            )
            return None
    elif isinstance(layer_kv, tuple):
        if len(layer_kv) != 2:
            logger.warning(f"Layer {layer_idx} for request {req_id} has KV pair length {len(layer_kv)} (expected 2)")
            return None
        key_blocks, value_blocks = layer_kv
        if not isinstance(key_blocks, torch.Tensor) or not isinstance(value_blocks, torch.Tensor):
            logger.warning(f"Layer {layer_idx} for request {req_id} has non-tensor KV pair entries")
            return None
    else:
        logger.warning(f"Layer {layer_idx} for request {req_id} has unsupported KV type {type(layer_kv).__name__}")
        return None

    # ensure key/value blocks are at least 2D for block indexing
    if key_blocks.ndim < 2 or value_blocks.ndim < 2:
        logger.warning(
            f"Layer {layer_idx} for request {req_id} has invalid KV block shape: "
            f"got key={tuple(key_blocks.shape)} value={tuple(value_blocks.shape)}"
        )
        return None

    return key_blocks, value_blocks
