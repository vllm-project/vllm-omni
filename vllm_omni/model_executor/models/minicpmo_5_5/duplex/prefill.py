# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay short, fixed-layout Qwen3.5 duplex prefills after Canvas and encoder preparation."""

from dataclasses import fields, replace

import torch
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from ..graphs import UnitGraphs


def _eligible_prefill(groups, tokens, lengths=(), *, talker=False):
    flash = next((g for g in groups if isinstance(g, FlashAttentionMetadata)), None)
    if flash is None or not 1 < flash.max_query_len <= 256:
        return False
    batch = flash.seq_lens.numel()
    if not 1 <= batch <= 8:
        return False
    if talker:
        if any(getattr(g, "use_cascade", False) or getattr(g, "local_attn_metadata", None) is not None for g in groups):
            return False
        if tokens > 64 or not lengths or len(lengths) != batch or min(lengths) < 1:
            return False
        if sum(lengths) != tokens or max(lengths) != flash.max_query_len:
            return False
    elif batch * flash.max_query_len != tokens:
        if len(lengths) != batch or min(lengths) <= 1 or sum(lengths) != tokens or max(lengths) != flash.max_query_len:
            return False
    has_gdn = False
    for group in groups:
        if getattr(group, "num_actual_tokens", None) != tokens:
            return False
        if isinstance(group, GDNAttentionMetadata):
            has_gdn = True
            if (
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
    return not has_gdn if talker else has_gdn


class PrefillGraphs:
    """Specialize to a batch layout, never to a request, context length, or cache slot."""

    def __init__(self, max_model_len, *, talker=False):
        self.talker = talker
        self.max_model_len = max_model_len
        self.graphs = UnitGraphs("Talker prefill" if talker else "hybrid prefill", 24)

    def run(self, model, embeds, positions, seq_token_counts=None):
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
        if not _eligible_prefill(groups, len(embeds), lengths, talker=self.talker):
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

        if self.talker:
            caches = [getattr(ctx.no_compile_layers.get(name), "kv_cache", None) for name in meta]
            if not all(isinstance(cache, torch.Tensor) and cache.is_cuda for cache in caches):
                return None
            key += (tuple(cache.data_ptr() for cache in caches),)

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
                if self.talker:
                    return (model(input_ids=None, positions=pos, intermediate_tensors=None, inputs_embeds=x),)
                return (model(input_ids=None, positions=pos, inputs_embeds=x),)

        return self.graphs.run(key, forward, embeds, positions, *(t for _, t in buffers.values()))[0]
