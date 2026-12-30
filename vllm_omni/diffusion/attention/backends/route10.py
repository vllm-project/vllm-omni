# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""H3 pre-Ulysses routing. Make the decision against the real layer metadata."""

import os
import warnings
from collections.abc import Sequence
from copy import copy
from functools import cache

import torch
import torch.distributed as dist

from .dense07 import dense_mode, log, reason, switch
from .int8_ulysses import attend, transport
from .quant_abi import ContractError

_WIRE_MODES = ("qk8_all", "pv8", "both")


def requested(layer):
    return hasattr(layer, "dense07_layer") and dense_mode() in _WIRE_MODES


def _defer(info, reason_code, *, strict=False):
    log("ulysses10_skip", layer=info.get("dense07_layer"), step=info.get("dense07_step"), reason=reason_code)
    if strict:
        if os.environ.get("H3_ABI_STRICT") == "1":
            raise ContractError(reason_code)
        warnings.warn("INT8 Ulysses declined dense layer: " + reason_code, RuntimeWarning)


def _route(layer, metadata):
    impl, backend, spec = layer.effective_attention()
    name = backend.get_name() if backend else None
    if name == "RAINFUSION_ATTN":
        if impl._resolve_plan(metadata) is not None:
            return None, "sparse"
        impl = impl.dense_fallback
    elif name != "FLASH_ATTN":
        return None, "backend"
    layer._assert_metadata_compatible(metadata, backend=backend, spec=spec)
    return impl, None


def _packed_views(x, total, n):
    view = x[:, : 7 * 128].view(1, -1, 7, 128)
    logical = view[:, :1].expand(1, total, 7, 128)
    return logical, logical[:, :n]


def candidate(layer, metadata, x, table, total, *, packed_views=None):
    from ..parallel.ulysses import UlyssesParallelAttention, get_ulysses_mode

    extra = metadata.extra
    impl, why = _route(layer, metadata)
    if why:
        return None, why
    if getattr(layer, "_has_custom_attention", False):
        return None, "custom_attention"
    if extra.get("dense07_block"):
        return None, extra["dense07_block"]
    if layer.is_paged_kv_active() or layer._effective_kv_cache_dtype() not in (None, "auto", "float"):
        return None, "cache_policy"
    if (
        metadata.attn_mask is not None
        or metadata.full_attn_spans is not None
        or any(
            getattr(metadata, attr, None) is not None
            for attr in ("joint_query", "joint_key", "joint_value", "joint_attn_mask")
        )
        or extra.get("minimax_h3_reference_kv_post_parallel") is not None
    ):
        return None, "mask_or_reference"
    if os.getenv("MINDIE_SD_FA_TYPE") != "ascend_laser_attention" or not extra.get("npu_attn_varlen") or impl.causal:
        return None, "laser_route"
    strategy = layer._get_active_parallel_strategy()
    if (
        not isinstance(strategy, UlyssesParallelAttention)
        or layer.use_ring
        or get_ulysses_mode(default="strict") != "strict"
        or (strategy._scatter_idx, strategy._gather_idx) != (2, 1)
    ):
        return None, "parallel_strategy"
    pg = strategy._ulysses_pg
    if dist.get_world_size(pg) != 8 or total != x.size(0) * 8 or x.size(0) < 128:
        return None, "unequal_shards"
    if x.ndim != 2 or x.shape[1] != 56 * 384 or table is None:
        return None, "projection"
    n = extra["max_seqlen_q"]
    if (
        not 7 * x.size(0) < n <= total <= 131072
        or n != extra["max_seqlen_k"]
        or not x.is_contiguous()
        or table.shape != (x.size(0), 96)
    ):
        return None, "geometry"
    logical, valid = packed_views() if packed_views is not None else _packed_views(x, total, n)
    if impl._resolve_packed_seq_npu(logical, logical, extra) is None:
        return None, "packed_metadata"
    why = reason(extra["dense07_layer"], logical, valid, valid, n, impl.softmax_scale, extra)
    if why:
        return None, why
    if x.device.type != "npu" or table.dtype != torch.bfloat16 or table.device != x.device:
        return None, "projection_device_or_dtype"
    return strategy, None


def _check_ranks(group, status):
    device = status.device
    decisions = torch.empty((dist.get_world_size(group), len(status)), dtype=status.dtype, device=device)
    dist.all_gather_into_tensor(decisions, status[None], group=group)
    if not bool((decisions == decisions[0:1]).all()):
        raise ContractError("ulysses_rank_disagreement")


def verify_switches(module, device):
    """Check the startup configuration once, including ranks taking the BF16 path."""
    if not dist.is_initialized():
        return
    active = module.attention._get_active_parallel_strategy()
    if active.name != "ulysses" or not active.enabled or module.attention.use_ring:
        return
    group = active._ulysses_pg
    if getattr(module, "_checked_quant_group", None) is group:
        return
    projection = switch("PROJECTION")
    status = torch.tensor(
        [
            -1 if projection is None else int(projection),
            int(bool(switch("QK"))),
            int(bool(switch("PV"))),
        ],
        dtype=torch.int32,
        device=device,
    )
    _check_ranks(group, status)
    module._checked_quant_group = group


def agree(group, device, extra, reason_code, rows, length):
    """Check the per-layer route before ranks enter different payload collectives."""
    dense = reason_code is None
    status = torch.tensor(
        [
            int(dense),
            int(reason_code == "sparse"),
            int(reason_code == "disabled"),
            int(os.getenv("H3_ABI_STRICT") == "1"),
            extra["dense07_layer"],
            extra.get("dense07_step") or 0,
            rows,
            length,
            extra["max_seqlen_q"],
            int(extra.get("dense07_mode") in ("qk8_all", "both")),
            int(extra.get("dense07_mode") in ("pv8", "both")),
        ],
        dtype=torch.int32,
        device=device,
    )
    _check_ranks(group, status)


def agree_step(group, device, extra, rows, total, routes, *, row_major=False):
    """One fixed-width vote, including layers Cache-DiT may skip on this step."""
    if len(routes) != 50:
        raise ContractError("ulysses_step_layers")
    step = extra.get("dense07_step")
    # Match the legacy vote width even if a rank cannot build the plan.
    # The first field tags a step vote (legacy sends a boolean here).
    status = [
        -1 if step is None else -2 - step,
        extra["dense07_layer"],
        rows,
        total,
        extra["max_seqlen_q"],
        _WIRE_MODES.index(extra["dense07_mode"]),
        int(row_major) | (int(os.getenv("H3_ABI_STRICT") == "1") << 1),
    ]
    # Include the deferred positions in the vote. Four 26-bit words keep
    # this message the same width as the per-layer fallback.
    for start in range(0, len(routes), 13):
        word = 0
        for route in routes[start : start + 13]:
            word = (word << 2) | ("dynamic", "dense", "sparse", "deferred").index(route)
        status.append(word)
    _check_ranks(group, torch.tensor(status, dtype=torch.int32, device=device))


class StepRoutes:
    """One transformer invocation only. Never reuse decisions across requests or steps."""

    def __init__(self, layers, *, cache_edges=None):
        self.layers = tuple(layers)
        self.middle = range(0)
        if cache_edges is not None:
            front, back = cache_edges
            if 0 < front < len(self.layers) - back <= len(self.layers):
                self.middle = range(front, len(self.layers) - back)
        self.routes = None
        self.row_major = False

    @staticmethod
    def _resolve(module, metadata, x, table, total, group, packed_views):
        # Only ordinary H3 self-attention layers share the packed request geometry.
        if (
            module.vdn is not None
            or module.to_gate_compress is not None
            or module.enrc_partitions != 1
            or getattr(module, "sla_module", None) is not None
            or (module.num_heads, module.num_kv_heads, module.head_dim) != (56, 56, 128)
        ):
            return "dynamic"
        layer = module.attention
        strategy = layer._get_active_parallel_strategy()
        if not strategy.enabled or getattr(strategy, "_ulysses_pg", None) is not group or layer.use_ring:
            return "dynamic"
        local = copy(metadata)
        local.extra = dict(metadata.extra, dense07_layer=module.dense07_layer)
        _, why = candidate(layer, local, x, table, total, packed_views=packed_views)
        if why == "sparse":
            return "sparse"
        return "dense" if why is None else "dynamic"

    def check(self, module, metadata, x, table, total, group, why):
        extra = metadata.extra
        index = extra["dense07_layer"]
        key = (group, x.device, len(x), total, extra["max_seqlen_q"], extra.get("dense07_step"), extra["dense07_mode"])
        if self.layers[index] is not module or (self.routes is not None and self.key != key):
            raise ContractError("ulysses_step_changed")
        if self.routes is None or self.routes[index] == "deferred":
            # The first real projection supplies the shape and the real packed metadata.
            # Only metadata is read from the other blocks: DLO may not have loaded weights.
            # Share metadata-only views within this vote. A sparse-only vote
            # never needs them. Do not pin the first projection on the plan.
            @cache
            def packed_views():
                return _packed_views(x, total, extra["max_seqlen_q"])

            # Cache-DiT decides after the front blocks. Plan the tail now
            # and resolve the middle only if a middle block actually runs.
            if self.routes is None:
                pending: Sequence[int] = range(len(self.layers))
                if self.middle and index not in self.middle:
                    pending = (*range(self.middle.start), *range(self.middle.stop, len(self.layers)))
                updated = ["deferred"] * len(self.layers)
            else:
                pending = self.middle
                updated = list(self.routes)
            for i in pending:
                updated[i] = self._resolve(self.layers[i], metadata, x, table, total, group, packed_views)
            routes = tuple(updated)
            encoder = _encoder()
            self.row_major = extra["dense07_mode"] == "both" and callable(getattr(encoder, "encode_rows", None))
            if encoder is None:
                routes = tuple("dynamic" if route == "dense" else route for route in routes)
            if why == "projection_contract":
                routes = ("dynamic",) * len(routes)
            agree_step(group, x.device, extra, len(x), total, routes, row_major=self.row_major)
            self.key = key
            self.routes = routes
            log(
                "ulysses_step",
                step=extra.get("dense07_step"),
                dense=routes.count("dense"),
                sparse=routes.count("sparse"),
                deferred=routes.count("deferred"),
                row_major=self.row_major,
            )
        route = self.routes[index]
        if route == "dynamic":
            agree(group, x.device, extra, why, len(x), total)
        elif route != ("dense" if why is None else why):
            # Never silently select a different collective after the group vote.
            raise ContractError("ulysses_route_changed")

    def sparse(self, module):
        if self.routes is None:
            return False
        index = module.dense07_layer
        if self.layers[index] is not module:
            raise ContractError("ulysses_step_changed")
        return self.routes[index] == "sparse"


def _encoder():
    try:
        from mindiesd import laser_ulysses
    except ImportError:
        return None
    return laser_ulysses if hasattr(laser_ulysses, "encode_shards") else None


def try_dense(module, metadata, x, table, total, *, step_routes=None):
    extra = metadata.extra
    layer = extra["dense07_layer"]
    step = extra.get("dense07_step")
    from ..parallel.ulysses import _UlyssesCtx

    mode = extra.get("dense07_mode")
    ready = mode in _WIRE_MODES
    strategy, why = (None, "disabled")
    if ready:
        strategy, why = candidate(module.attention, metadata, x, table, total)
        if not why and _encoder() is None:
            why = "missing_ulysses_encoder"

    wq, wk = module.q_norm.weight, module.k_norm.weight
    eps = module.q_norm.variance_epsilon
    if (
        module.num_heads != 56
        or module.num_kv_heads != 56
        or module.head_dim != 128
        or eps <= 0
        or module.k_norm.variance_epsilon != eps
        or any(w.shape != (128,) or w.dtype != x.dtype or w.device != x.device for w in (wq, wk))
    ):
        why = why or "projection_contract"
    active = module.attention._get_active_parallel_strategy()
    if active.name == "ulysses" and active.enabled and not module.attention.use_ring:
        if step_routes is None:
            agree(active._ulysses_pg, x.device, extra, why, len(x), total)
        else:
            step_routes.check(module, metadata, x, table, total, active._ulysses_pg, why)
    if why:
        _defer(extra, why, strict=why not in ("sparse", "disabled"))
        return None
    if strategy is None:
        raise ContractError("ulysses_strategy")
    pg = strategy._ulysses_pg
    items = transport(
        x,
        wq.contiguous(),
        wk.contiguous(),
        table.contiguous(),
        eps,
        extra["max_seqlen_q"],
        pg,
        mode=mode,
        row_major=step_routes is not None and step_routes.row_major,
        normalize=module._normalize_projection if mode == "pv8" else None,
    )
    payload_types = [str(t.dtype) for t in items]
    log(
        "post_rope",
        layer=layer,
        step=step,
        rank_in_group=dist.get_rank(pg),
        shape=[len(x), 56, 128],
        dtype=payload_types,
        producer="laser_ulysses",
    )
    log(
        "ulysses10_rx",
        layer=layer,
        step=step,
        rank_in_group=dist.get_rank(pg),
        shape=list(items[0].data.shape),
        code=str(items[0].dtype),
        mode=mode,
        dtypes=payload_types,
        scales=[list(t.scale.shape) if t.scale is not None else None for t in items],
        scale_dtype="torch.float32",
    )
    result = attend(items, total, layer, step)
    ctx = _UlyssesCtx(name=strategy.name, ulysses_pg=pg, scatter_idx=2, gather_idx=1, use_sync=strategy._use_sync)
    output = strategy.post_attention(result, ctx)
    if output.shape != (1, x.size(0), 56, 128) or output.dtype != torch.bfloat16 or output.device != x.device:
        raise ContractError("ulysses_reverse")
    return output.squeeze(0)
