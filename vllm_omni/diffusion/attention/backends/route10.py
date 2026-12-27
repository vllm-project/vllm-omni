# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""H3 pre-Ulysses routing. Make the decision against the real layer metadata."""

import os
import warnings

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


def candidate(layer, metadata, x, table, total):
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
    view = x[:, : 7 * 128].view(1, -1, 7, 128)
    logical = view[:, :1].expand(1, total, 7, 128)
    if impl._resolve_packed_seq_npu(logical, logical, extra) is None:
        return None, "packed_metadata"
    why = reason(extra["dense07_layer"], logical, logical[:, :n], logical[:, :n], n, impl.softmax_scale, extra)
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


def try_dense(module, metadata, x, table, total):
    extra = metadata.extra
    layer = extra["dense07_layer"]
    step = extra.get("dense07_step")
    from ..parallel.ulysses import _UlyssesCtx

    mode = extra.get("dense07_mode")
    ready = mode in _WIRE_MODES
    strategy, why = (None, "disabled")
    if ready:
        strategy, why = candidate(module.attention, metadata, x, table, total)
        if not why:
            try:
                from mindiesd import laser_ulysses
            except ImportError:
                laser_ulysses = None
            if not hasattr(laser_ulysses, "encode_shards"):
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
        agree(active._ulysses_pg, x.device, extra, why, len(x), total)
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
