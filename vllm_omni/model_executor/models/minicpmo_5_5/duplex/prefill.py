# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay short, fixed-layout Qwen3.5 duplex prefills after Canvas and encoder preparation."""

from collections import Counter
from copy import copy
from dataclasses import dataclass, fields, is_dataclass, replace

import torch
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.logger import init_logger
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_omni.platforms.interface import pause_gc_during_capture

from ..graphs import UnitGraphs

logger = init_logger(__name__)


def _gdn_prefill_eligible(group: GDNAttentionMetadata, batch: int, tokens: int) -> bool:
    return not (
        group.num_prefills != batch
        or group.num_prefill_tokens != tokens
        or group.num_decodes
        or getattr(group, "num_decode_tokens", 0)
        or group.num_spec_decodes
        or getattr(group, "num_spec_decode_tokens", 0)
        or group.checkpoint is not None
        or getattr(group, "flashinfer_checkpoint_plan", None) is not None
        or group.aiter_prefill_metadata is not None
        or group.write_pos_d is not None
        or getattr(group, "is_flush_d", None) is not None
        or getattr(group, "replayssm_seq_lens_d", None) is not None
    )


def _eligible_prefill(groups, tokens, lengths=()):
    flash = next((g for g in groups if isinstance(g, FlashAttentionMetadata)), None)
    if flash is None or not 1 < flash.max_query_len <= 256:
        return False
    batch = flash.seq_lens.numel()
    if not 1 <= batch <= 8:
        return False
    if batch * flash.max_query_len != tokens:
        if len(lengths) != batch or min(lengths) <= 1 or sum(lengths) != tokens or max(lengths) != flash.max_query_len:
            return False
    has_gdn = False
    for group in groups:
        if getattr(group, "num_actual_tokens", None) != tokens:
            return False
        if isinstance(group, GDNAttentionMetadata):
            has_gdn = True
            if (
                not _gdn_prefill_eligible(group, batch, tokens)
                or getattr(group, "non_spec_query_lens_cpu", None) is not None
            ):
                return False
        elif isinstance(group, FlashAttentionMetadata):
            if (
                group.causal is not True
                or group.max_query_len != flash.max_query_len
                or getattr(group, "max_dcp_context_kv_len", None) not in (None, 0)
                or group.dcp_context_kv_lens is not None
                or group.mm_prefix_query_range_tensor is not None
                or getattr(group, "rswa_prefix_lens", None) is not None
                or getattr(group, "rswa_window", None) is not None
                or getattr(group, "rswa_window_tensor", None) is not None
            ):
                return False
        else:
            return False
    return has_gdn


_NPU_PREFILL_GRAPH_LIMIT = 24


@dataclass
class _NPUPrefillEntry:
    graph: object
    static_buffers: tuple[torch.Tensor, ...]
    static_meta: dict[str, object]
    ascend_layers: tuple[str, ...]
    output: torch.Tensor


def _iter_attr_items(obj):
    """Yield ``(name, value)`` across both declared dataclass fields and dynamic ``__dict__`` attrs."""
    seen: set[str] = set()
    if is_dataclass(obj):
        for f in fields(obj):
            seen.add(f.name)
            yield f.name, getattr(obj, f.name)
    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict):
        for name in sorted(obj_dict):
            if name not in seen:
                yield name, obj_dict[name]


def _collect_npu_tensors(obj, index_fn, *, skip_fields: frozenset[str] = frozenset()):
    """Collect NPU tensor fields from a dataclass tree (including dynamic attrs)."""
    spec = []
    for name, val in _iter_attr_items(obj):
        if name in skip_fields:
            continue
        if isinstance(val, torch.Tensor):
            if val.device.type == "npu":
                spec.append((name, "tensor", index_fn(val)))
        elif is_dataclass(val):
            sub_spec = _collect_npu_tensors(val, index_fn)
            if sub_spec:
                spec.append((name, "dc", sub_spec))
    return tuple(spec)


def _rebuild_with_static(obj, spec, static_tensors, *, extra_updates: dict | None = None):
    if not spec and not extra_updates:
        return obj
    cloned = copy(obj)
    for name, kind, payload in spec:
        if kind == "tensor":
            setattr(cloned, name, static_tensors[payload])
        else:
            setattr(cloned, name, _rebuild_with_static(getattr(obj, name), payload, static_tensors))
    if extra_updates:
        for name, val in extra_updates.items():
            setattr(cloned, name, val)
    return cloned


def _flatten_state_tensors(obj, out: list[torch.Tensor], seen: set[int]) -> None:
    if isinstance(obj, torch.Tensor):
        if id(obj) not in seen:
            seen.add(id(obj))
            out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _flatten_state_tensors(item, out, seen)


def _snapshot_gdn_states(meta: dict[str, object], virtual_engine: int, indices: torch.Tensor):
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    fwd_ctx = cfg.compilation_config.static_forward_context if cfg is not None else {}
    idx = indices.long()
    seen: set[int] = set()
    tensors: list[torch.Tensor] = []
    for layer_name, group in meta.items():
        if not isinstance(group, GDNAttentionMetadata):
            continue
        layer = fwd_ctx.get(layer_name)
        kv = getattr(layer, "kv_cache", None) if layer is not None else None
        if kv is None:
            continue
        entry = (
            kv[virtual_engine]
            if isinstance(kv, (list, tuple))
            and virtual_engine < len(kv)
            and isinstance(kv[virtual_engine], (list, tuple))
            else kv
        )
        _flatten_state_tensors(entry, tensors, seen)
    saved = [(t, t.index_select(0, idx).clone()) for t in tensors]
    return idx, saved


def _restore_gdn_states(idx: torch.Tensor, saved) -> None:
    for cache_tensor, backup in saved:
        cache_tensor.index_copy_(0, idx, backup)


class _NPUPrefillGraphs:
    """Capture and replay hybrid Qwen3.5 duplex prefills via Ascend UpdatableGraph.

    GDN layers run inside the captured graph with fixed per-request query lengths
    while the 10 full-attention layers update their growing KV sequence lengths
    per replay via ``UpdatableGraph`` + ``FIAParamProvider``.
    """

    def __init__(self, limit: int = _NPU_PREFILL_GRAPH_LIMIT) -> None:
        self.limit = limit
        self._graphs: dict[object, _NPUPrefillEntry] = {}
        self._seen: Counter = Counter()
        self._pool = None
        self._capture_stream = None
        self._update_stream = None
        self._disabled = False
        self._verified = False

    def run(self, model, embeds, positions, seq_token_counts=None):
        if self._disabled or embeds is None or embeds.device.type != "npu" or len(embeds) <= 1:
            return None
        if not hasattr(torch, "npu") or not hasattr(torch.npu, "graph_pool_handle"):
            return None
        if torch.npu.is_current_stream_capturing():
            return None

        try:
            from vllm_ascend.ascend_forward_context import _EXTRA_CTX
            from vllm_ascend.attention.attention_v1 import AscendAttentionState, AscendMetadata
            from vllm_ascend.compilation.updatable_graph import ContextSource, UpdatableGraph
        except ImportError:
            self._disabled = True
            return None

        ctx = get_forward_context()
        meta = ctx.attn_metadata
        slots = ctx.slot_mapping
        if (
            not isinstance(meta, dict)
            or not isinstance(slots, dict)
            or ctx.dp_metadata is not None
            or ctx.ubatch_slices is not None
        ):
            return None

        groups = list({id(g): g for g in meta.values()}.values())
        ascend = next((g for g in groups if isinstance(g, AscendMetadata)), None)
        if ascend is None:
            return None
        qsl = getattr(ascend, "actual_seq_lengths_q", None)
        if not isinstance(qsl, list) or not qsl:
            return None
        batch = len(qsl)
        tokens = len(embeds)
        if not 1 <= batch <= 8 or qsl[-1] != tokens:
            return None
        lengths = tuple(int(qsl[i]) - (int(qsl[i - 1]) if i else 0) for i in range(batch))
        if min(lengths) <= 1 or max(lengths) > 128 or len(set(lengths)) != 1:
            return None
        if seq_token_counts is not None and tuple(int(x) for x in seq_token_counts) != lengths:
            return None

        has_gdn = False
        gdn_groups = []
        for group in groups:
            if getattr(group, "num_actual_tokens", None) != tokens:
                return None
            if isinstance(group, AscendMetadata):
                if (
                    group.causal is not True
                    or group.attn_state
                    not in (AscendAttentionState.ChunkedPrefill, AscendAttentionState.PrefillCacheHit)
                    or group.num_prefills != batch
                    or group.num_decodes != 0
                    or group.num_decode_tokens != 0
                    or group.actual_seq_lengths_q != qsl
                    or group.pcp_partitioned
                    or group.diffusion_causal is not None
                    or group.block_tables is None
                    or group.slot_mapping is None
                    or group.attn_mask is None
                ):
                    return None
            elif isinstance(group, GDNAttentionMetadata):
                has_gdn = True
                gdn_groups.append(group)
                pref_meta = getattr(group, "non_spec_prefill_metadata", None)
                chunk_meta = getattr(pref_meta, "chunk", None) if pref_meta is not None else None
                if (
                    not _gdn_prefill_eligible(group, batch, tokens)
                    or getattr(group, "non_spec_decode_metadata", None) is not None
                    or getattr(group, "spec_decode_metadata", None) is not None
                    or getattr(group, "prefill_state_indices", None) is None
                    or pref_meta is None
                    or chunk_meta is None
                    or getattr(chunk_meta, "cu_seqlens_host", None) is None
                    or getattr(chunk_meta, "chunk_indices_chunk64_host", None) is None
                    or getattr(chunk_meta, "keep_meta", None) is not None
                    or getattr(chunk_meta, "head_sharded_pcp", False)
                    or getattr(chunk_meta, "num_decodes", 0) != 0
                ):
                    return None
            else:
                return None
        if not has_gdn:
            return None

        buffers: dict[int, tuple[int, torch.Tensor]] = {}

        def index(tensor: torch.Tensor) -> int:
            return buffers.setdefault(id(tensor), (len(buffers), tensor))[0]

        embeds_id = index(embeds)
        positions_id = index(positions)
        group_specs = []
        mask_ptrs = []
        gdn_host_sigs = []
        for group in groups:
            if isinstance(group, AscendMetadata):
                mask_ptrs.append((group.attn_mask.data_ptr(), tuple(group.attn_mask.shape)))
                group_specs.append(_collect_npu_tensors(group, index, skip_fields=frozenset({"attn_mask"})))
            else:
                chunk_meta = group.non_spec_prefill_metadata.chunk
                gdn_host_sigs.append(
                    (
                        tuple(chunk_meta.cu_seqlens_host),
                        tuple(chunk_meta.chunk_indices_chunk32_host)
                        if chunk_meta.chunk_indices_chunk32_host is not None
                        else None,
                        tuple(chunk_meta.chunk_indices_chunk64_host),
                    )
                )
                group_specs.append(_collect_npu_tensors(group, index))

        slot_ids = {
            name: index(t) for name, t in slots.items() if isinstance(t, torch.Tensor) and t.device.type == "npu"
        }
        if len(slot_ids) != len(slots):
            return None
        pad_id = index(ctx.is_padding) if ctx.is_padding is not None else None
        if pad_id is not None and ctx.is_padding.device.type != "npu":
            return None

        ordered_live = [t for _, t in buffers.values()]
        tensor_sigs = tuple((tuple(t.shape), t.dtype) for t in ordered_live)
        layer_groups = {id(group): i for i, group in enumerate(groups)}
        layout = tuple((name, layer_groups[id(group)]) for name, group in meta.items())
        ascend_layers = tuple(name for name, group in meta.items() if isinstance(group, AscendMetadata))
        ve = int(getattr(ctx, "virtual_engine", 0) or 0)
        key = (
            embeds.device,
            ve,
            lengths,
            layout,
            tuple(slot_ids.items()),
            pad_id,
            tuple(mask_ptrs),
            tuple(gdn_host_sigs),
            tuple(group_specs),
            tensor_sigs,
        )

        entry = self._graphs.get(key)
        if entry is not None:
            for sbuf, live in zip(entry.static_buffers, ordered_live, strict=True):
                sbuf.copy_(live)
            return self._replay(entry, meta, ContextSource)

        if len(self._graphs) >= self.limit:
            return None
        if len(self._seen) >= 256:
            self._seen.clear()
        self._seen[key] += 1
        if self._seen[key] < 3:
            return None

        device = embeds.device
        current_stream = torch.npu.current_stream(device)
        if self._pool is None:
            self._pool = torch.npu.graph_pool_handle()
            self._capture_stream = torch.npu.Stream(device=device)
            self._update_stream = torch.npu.Stream(device=device)

        static_buffers = tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in ordered_live)
        for sbuf, live in zip(static_buffers, ordered_live, strict=True):
            sbuf.copy_(live)

        static_groups = []
        for group, spec in zip(groups, group_specs, strict=True):
            extra = {"attn_state": AscendAttentionState.ChunkedPrefill} if isinstance(group, AscendMetadata) else None
            static_groups.append(_rebuild_with_static(group, spec, static_buffers, extra_updates=extra))
        static_meta = {name: static_groups[gi] for name, gi in layout}
        static_slots = {name: static_buffers[i] for name, i in slot_ids.items()}
        static_pad = static_buffers[pad_id] if pad_id is not None else None
        static_ctx = copy(ctx)
        static_ctx.attn_metadata = static_meta
        static_ctx.slot_mapping = static_slots
        static_ctx.is_padding = static_pad
        static_embeds = static_buffers[embeds_id]
        static_positions = static_buffers[positions_id]

        def run_static():
            with override_forward_context(static_ctx):
                return model(input_ids=None, positions=static_positions, inputs_embeds=static_embeds)

        all_state_idx = torch.unique(torch.cat([g.prefill_state_indices.reshape(-1) for g in gdn_groups]))
        all_state_idx = all_state_idx[all_state_idx >= 0]
        if all_state_idx.numel() == 0:
            return None
        idx_long, pre_state = _snapshot_gdn_states(meta, ve, all_state_idx)
        if not pre_state:
            logger.warning_once("MiniCPM-o 5.5 NPU prefill graphs skipped: no live GDN state tensors found")
            return None
        graph = UpdatableGraph()
        prev_capturing = getattr(_EXTRA_CTX, "capturing", False)

        def _reset_graph(g: object) -> None:
            if hasattr(g, "reset"):
                try:
                    g.reset()
                except Exception:
                    pass

        try:
            self._capture_stream.wait_stream(current_stream)
            with torch.npu.stream(self._capture_stream):
                _EXTRA_CTX.capturing = False
                run_static()
            current_stream.wait_stream(self._capture_stream)
            _restore_gdn_states(idx_long, pre_state)

            self._capture_stream.wait_stream(current_stream)
            with pause_gc_during_capture(), torch.npu.graph(graph, pool=self._pool, stream=self._capture_stream):
                try:
                    _EXTRA_CTX.capturing = True
                    static_out = run_static()
                finally:
                    _EXTRA_CTX.capturing = prev_capturing
            current_stream.wait_stream(self._capture_stream)
            _restore_gdn_states(idx_long, pre_state)
        except Exception as exc:
            _EXTRA_CTX.capturing = prev_capturing
            current_stream.wait_stream(self._capture_stream)
            _reset_graph(graph)
            _restore_gdn_states(idx_long, pre_state)
            self._disabled = True
            logger.warning("Disabling MiniCPM-o 5.5 NPU prefill graphs after capture error: %s", exc, exc_info=True)
            return None

        entry = _NPUPrefillEntry(
            graph=graph,
            static_buffers=static_buffers,
            static_meta=static_meta,
            ascend_layers=ascend_layers,
            output=static_out,
        )

        if not self._verified:
            try:
                graph_out = self._replay(entry, meta, ContextSource, stream=current_stream)
            except Exception as exc:
                _reset_graph(graph)
                _restore_gdn_states(idx_long, pre_state)
                self._disabled = True
                logger.warning(
                    "Disabling MiniCPM-o 5.5 NPU prefill graphs after verification replay error: %s",
                    exc,
                    exc_info=True,
                )
                return None
            _restore_gdn_states(idx_long, pre_state)
            ref_out = model(input_ids=None, positions=positions, inputs_embeds=embeds)
            max_diff = float((graph_out.float() - ref_out.float()).abs().max().item())
            if not torch.allclose(graph_out.float(), ref_out.float(), atol=0.15, rtol=0.05):
                logger.warning(
                    "Disabling MiniCPM-o 5.5 NPU prefill graphs after parity mismatch: lengths=%s max_diff=%.4f",
                    lengths,
                    max_diff,
                )
                _reset_graph(graph)
                self._disabled = True
                return ref_out
            self._verified = True
            self._graphs[key] = entry
            logger.info(
                "Captured and verified MiniCPM-o 5.5 NPU prefill graph "
                "lengths=%s tasks=%d gdn_tensors=%d max_diff=%.5f (%d/%d)",
                lengths,
                len(graph.tasks),
                len(pre_state),
                max_diff,
                len(self._graphs),
                self.limit,
            )
            return ref_out

        self._graphs[key] = entry
        logger.info(
            "Captured MiniCPM-o 5.5 NPU prefill graph lengths=%s tasks=%d (%d/%d)",
            lengths,
            len(graph.tasks),
            len(self._graphs),
            self.limit,
        )
        return self._replay(entry, meta, ContextSource, stream=current_stream)

    def _replay(self, entry: _NPUPrefillEntry, meta: dict[str, object], context_source_cls, *, stream=None):
        live_update_meta = {
            name: _rebuild_with_static(
                entry.static_meta[name], (), (), extra_updates={"seq_lens_list": meta[name].seq_lens_list}
            )
            for name in entry.ascend_layers
        }
        resolved = entry.graph.resolve_tasks(context_source_cls(live_update_meta))
        self._update_stream.wait_stream(stream if stream is not None else torch.npu.current_stream())
        entry.graph.replay()
        entry.graph.update(self._update_stream, resolved)
        return entry.output.clone()


class PrefillGraphs:
    """Specialize to a batch layout, never to a request, context length, or cache slot."""

    def __init__(self, max_model_len):
        self.max_model_len = max_model_len
        self.graphs = UnitGraphs("hybrid prefill", 24)
        self._npu: _NPUPrefillGraphs | None = None

    def run(self, model, embeds, positions, seq_token_counts=None):
        if embeds is not None and embeds.device.type == "npu":
            if self._npu is None:
                self._npu = _NPUPrefillGraphs()
            return self._npu.run(model, embeds, positions, seq_token_counts)
        if embeds is None or not embeds.is_cuda or len(embeds) <= 1 or torch.cuda.is_current_stream_capturing():
            return None
        ctx = get_forward_context()
        meta = ctx.attn_metadata
        slots = ctx.slot_mapping
        if (
            not isinstance(meta, dict)
            or not isinstance(slots, dict)
            or ctx.dp_metadata is not None
            or ctx.ubatch_slices is not None
        ):
            return None
        groups = list({id(g): g for g in meta.values()}.values())
        lengths = tuple(seq_token_counts) if seq_token_counts is not None else ()
        if not _eligible_prefill(groups, len(embeds), lengths):
            return None
        if not lengths:
            flash = next(g for g in groups if isinstance(g, FlashAttentionMetadata))
            lengths = (flash.max_query_len,) * flash.seq_lens.numel()

        buffers = {}

        def index(tensor):
            return buffers.setdefault(id(tensor), (len(buffers), tensor))[0]

        binding = []
        for group in groups:
            binding.append(
                {
                    f.name: index(t)
                    for f in fields(group)
                    if f.name != "scheduler_metadata" and isinstance(t := getattr(group, f.name), torch.Tensor)
                }
            )
        slot_ids = {name: index(t) for name, t in slots.items()}
        pad_id = index(ctx.is_padding) if ctx.is_padding is not None else None
        if any(not t.is_cuda for _, t in buffers.values()):
            return None
        layer_groups = {id(group): i for i, group in enumerate(groups)}
        layout = {name: layer_groups[id(group)] for name, group in meta.items()}
        bindings = tuple(tuple(b.items()) for b in binding)
        key = (lengths, tuple(layout.items()), tuple(slot_ids.items()), pad_id, bindings)

        def forward(x, pos, *args):
            static = []
            for group, indices in zip(groups, binding, strict=True):
                updates = {name: args[i] for name, i in indices.items()}
                if isinstance(group, FlashAttentionMetadata):
                    updates.update(max_seq_len=self.max_model_len, max_num_splits=1, scheduler_metadata=None)
                elif group.nums_dict is not None:
                    updates["nums_dict"] = {
                        n: dict(
                            info,
                            batch_ptr=updates["batch_ptr"],
                            token_chunk_offset_ptr=updates["token_chunk_offset_ptr"],
                        )
                        for n, info in group.nums_dict.items()
                    }
                static.append(replace(group, **updates))
            current = replace(
                ctx,
                attn_metadata={name: static[i] for name, i in layout.items()},
                slot_mapping={name: args[i] for name, i in slot_ids.items()},
                is_padding=args[pad_id] if pad_id is not None else None,
            )
            with override_forward_context(current):
                return (model(input_ids=None, positions=pos, inputs_embeds=x),)

        return self.graphs.run(key, forward, embeds, positions, *(t for _, t in buffers.values()))[0]
