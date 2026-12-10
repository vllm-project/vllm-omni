# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Static metadata selection over a startup-calibrated, rank-shared cost model.

No real-layer probes, events, timing reports or request agreement. Resource
preparation is collective only on a new layout, before capture. Cached plans
include actual KV lengths and strides; they are not a resolution-only winner
cache. None from the selector means one group in the SAME CE executor.
"""

import math
from dataclasses import replace
from weakref import WeakSet

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from ..ulysses_ce_overlap import PreparationError
from .head_select import HeadPlan, LayoutFacts, PolicyFacts, select
from .prepared import prepare_plan as prepare_plan
from .prepared import tensor_spec as tensor_spec

_PACKED_FIELDS = frozenset(("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"))
_PACKED_HINTS = frozenset(
    (
        "valid_kv_length",
        "npu_attn_varlen",
        "laser_input_scale",
        "vsa_h3_tile_size",
        "vsa_h3_ref_policy",
        "vsa_h3_ref_keep_rate",
        "vsa_h3_sparsity",
        "protected_kv_prefix",
    )
)


def _packed_padding_eligible(metadata, rows):
    padding, extra = metadata.packed_padding, metadata.extra
    if not _PACKED_FIELDS <= extra.keys() or extra.keys() - _PACKED_FIELDS - _PACKED_HINTS:
        return False
    protected_prefix = extra.get("protected_kv_prefix", 0)
    if type(protected_prefix) is not int or protected_prefix != 0:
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
        return True
    if metadata.attn_mask is not None or metadata.joint_attn_mask is not None:
        return False
    if metadata.packed_padding is not None:
        return _packed_padding_eligible(metadata, distributed_rows)
    layout = metadata.video_layout
    if layout is None:
        if metadata.extra:
            return False
    else:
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


logger = init_logger(__name__)
_OWNERS: WeakSet["HeadPolicy"] = WeakSet()
_MAX_LAYOUTS = 16


def clear():
    from vllm_omni.diffusion.graph import invalidate_denoise_graphs

    invalidate_denoise_graphs("releasing static Ulysses plans")
    for policy in list(_OWNERS):
        if policy.invalidate_graphs is not None:
            policy.invalidate_graphs()
        if policy.layouts:
            torch.accelerator.synchronize()
        policy.layouts.clear()


class HeadPolicy:
    """One immutable decision and stable allocation per admitted layout.

    All layers in a component share these resources. The bounded cache never
    reuses live graph addresses. At capacity it retires graphs before releasing
    allocations, then prepares the new layout. Selection never requires a hit.
    """

    def __init__(self, group, profiles, policy=PolicyFacts(max_prefix_rows=8192)):
        self.group, self.profiles, self.policy = group, profiles, policy
        self.layouts = {}
        self.invalidate_graphs = None
        _OWNERS.add(self)

    def choose(self, facts):
        cost = self.profiles.get((facts.d, facts.variant))
        return select(facts, cost, self.policy) if cost is not None else HeadPlan(None, "no calibrated profile")

    def try_run(self, strategy, layer, q, k, v, md):
        if q.ndim != 4 or q.shape[0] != 1 or not q.is_cuda or q.dtype != torch.bfloat16:
            return None
        world = strategy._sp_group.ulysses_world_size
        if (
            world < 2
            or q.shape[1] == 0
            or q.shape[2] % world
            or q.shape != k.shape
            or q.shape != v.shape
            or any(
                x.dtype != q.dtype
                or x.device != q.device
                or x.stride(3) != 1
                or x.stride(2) != x.shape[3]
                or x.stride(1) < x.shape[2] * x.shape[3]
                for x in (q, k, v)
            )
        ):
            return None
        md = layer._with_kv_cache_dtype(md)
        if not eligible(layer._run_local_attention, md, q.shape[1] * world):
            return None
        joint: tuple = ()
        if md is not None and any(x is not None for x in (md.joint_query, md.joint_key, md.joint_value)):
            joint = md.joint_query, md.joint_key, md.joint_value
            if (
                any(
                    x is None
                    or x.ndim != 4
                    or x.shape[0] != 1
                    or x.shape[2:] != q.shape[2:]
                    or x.dtype != q.dtype
                    or x.device != q.device
                    or x.stride(3) != 1
                    or x.stride(2) != q.shape[3]
                    for x in joint
                )
                or joint[1].shape != joint[2].shape
                or md.joint_strategy not in ("front", "rear")
            ):
                return None
        placement = md.joint_strategy if joint else None
        grid = md.video_layout.latent_grid if md is not None and md.video_layout else None
        packed = md.packed_padding if md is not None else None
        packing = (packed.q_length, packed.kv_length) if packed is not None else None
        if md is not None and md.full_attn_spans is not None:
            packing = ("piecewise", tuple(tuple(tuple(span) for span in row) for row in md.full_attn_spans))
        signature = (
            world,
            tuple(tensor_spec(x) for x in (q, k, v)),
            tuple(tensor_spec(x) for x in joint),
            placement,
            grid,
            layer.softmax_scale,
            layer.borrow_ulysses_output,
            packing,
        )
        if signature not in self.layouts:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Ulysses layout was not prepared before graph capture")
            if len(self.layouts) >= _MAX_LAYOUTS:
                from vllm_omni.diffusion.graph import invalidate_denoise_graphs

                invalidate_denoise_graphs("static Ulysses workspace capacity")
                if self.invalidate_graphs is not None:
                    self.invalidate_graphs()
                torch.accelerator.synchronize()
                self.layouts.clear()
            prefix = joint[1].shape[1] if joint else 0
            query_prefix = joint[0].shape[1] if joint else 0
            rows = packed.q_length if packed is not None else world * q.shape[1]
            variant = "prefix_kv" if prefix else "packed_dense" if packed is not None else "dense"
            facts = LayoutFacts(
                world,
                strategy._sp_group.ulysses_rank,
                q.shape[2],
                q.shape[3],
                "bfloat16",
                rows,
                rows + prefix,
                prefix_rows=prefix,
                variant=variant,
                local_rows=q.shape[1],
                query_prefix_rows=query_prefix,
                direct_output=world == 2 and packed is not None,
            )
            decision = self.choose(facts)
            widths = decision.widths or (q.shape[2] // world,)
            try:
                plan = prepare_plan(signature, widths, q.device, strategy._ulysses_pg, self.group)
            except PreparationError as exc:
                logger.warning("Static Ulysses preparation unavailable: %s", exc)
                plan = None
            self.layouts[signature] = plan
            logger.info(
                "Static Ulysses: n=%s Q=%s KV=%s prefix_q=%s heads=%s widths=%s reason=%s",
                world,
                rows,
                rows + prefix,
                query_prefix,
                q.shape[2],
                widths,
                decision.reason,
            )
        plan = self.layouts[signature]
        if plan is None:
            return None
        metadata = replace(md, joint_query=None, joint_key=None, joint_value=None) if joint else md
        out = plan.run(
            q,
            k,
            v,
            lambda a, b, c: layer._run_local_attention(a, b, c, metadata),
            joint_kv=joint[1:] if plan.prefix else (),
            joint_query=joint[0] if plan.query_prefix else None,
        )
        return out if layer.borrow_ulysses_output else out.clone()


def configure_head_overlap(pipeline):
    """Attach shared state to a component's normal attention strategies at model load."""
    from vllm_omni.diffusion.attention.backends.utils.fa import dense_flash_attn_func_for
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_cuda() or torch.version.hip is not None:
        return
    props = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
    backend = getattr(dense_flash_attn_func_for(torch.bfloat16), "__module__", None)
    group = get_sp_group().cpu_group
    signature = (props.name, props.major, props.minor, props.multi_processor_count, backend)
    peers = [None] * dist.get_world_size(group)
    dist.all_gather_object(peers, signature, group=group)
    reason = None
    if any(peer != signature for peer in peers):
        reason = "SP ranks report different GPU/backend signatures"
    elif props.major != 9:
        reason = f"compute capability {props.major}.{props.minor} is not SM90"
    elif backend != "fa3_fwd_interface":
        reason = f"dense attention backend is {backend!r}, not 'fa3_fwd_interface'"
    if reason is not None:
        logger.warning("ulysses_overlap_chunks=auto is unavailable (%s); keeping native Ulysses attention", reason)
        return
    from .fa3_warmup import calibrate_profiles

    components = []
    dimensions: set[int] = set()
    for name in getattr(pipeline, "_dit_modules", ("transformer", "transformer_2")):
        module = getattr(pipeline, name, None)
        if module is None:
            continue
        enabled = [
            (key, layer, getattr(layer, "parallel_strategy", None))
            for key, layer in module.named_modules()
            if getattr(getattr(layer, "parallel_strategy", None), "auto_head_overlap", False)
        ]
        if enabled:
            components.append((module, enabled))
            dimensions.update(layer.head_size for _, layer, _ in enabled)
    if not components:
        return
    profiles = calibrate_profiles(get_sp_group().ulysses_group, group, props, sorted(dimensions))
    policies = []
    for module, enabled in components:
        policy = HeadPolicy(group, profiles)
        decode = getattr(module, "_decode_graph_manager", None)
        if decode is not None:
            policy.invalidate_graphs = decode.invalidate_graphs
        for name, layer, strategy in enabled:
            assert strategy is not None
            strategy.head_policy = policy
        policies.append(policy)
    pipeline._head_overlap_policies = tuple(policies)
    logger.info("Static Ulysses policy: startup calibration complete; metadata-only selection, no online trials")
