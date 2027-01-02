# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bucketed NPU graphs for MiniCPM-o Talker prefill."""

from copy import copy

import torch
from torch.utils._pytree import tree_leaves, tree_map
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, get_forward_context
from vllm.logger import init_logger
from vllm_ascend.attention.attention_v1 import AscendAttentionState

from vllm_omni.platforms.npu.attention.static_shape_backend import OmniStaticShapeAttentionBackendImpl

logger = init_logger(__name__)
TALKER_MAX_PREFILL_TOKENS = 64
PREFILL_CAPTURE_FREE_BYTES = 6 * 1024**3


class PrefillGraph:
    def __init__(
        self,
        runner,
        model,
        embeds,
        positions,
        metadata,
        layers,
        *,
        bucket: int,
    ):
        size = bucket
        self.embeds = embeds.new_zeros((size, *embeds.shape[1:]))
        self.positions = positions.new_zeros(size)
        self.slot_groups = {}
        self.layer_slot_group = {}
        self.kv = []
        self.metadata = {}
        groups_by_address = {}
        self.padding_rows = torch.arange(1, size + 1, device=positions.device, dtype=torch.int32)
        for name, layer_metadata in metadata.items():
            impl = getattr(layers.get(name), "impl", None)
            if not isinstance(impl, OmniStaticShapeAttentionBackendImpl) or impl.use_bnsd_kv_cache:
                raise ValueError("Prefill graph requires native TND and paged KV")
            if impl.sinks is not None or impl.sliding_window is not None or impl.kv_sharing_target_layer_name:
                raise ValueError("Prefill graph cannot write this attention layer")
            for cache in (impl.key_cache, impl.value_cache):
                if cache is None or cache.ndim != 4 or not cache.is_contiguous():
                    raise ValueError("Prefill graph requires contiguous KV")
                self.kv.append((name, cache.flatten(0, 1)))
            slots = layer_metadata.slot_mapping
            address = slots.data_ptr()
            if address not in groups_by_address:
                groups_by_address[address] = name
                self.slot_groups[name] = slots.new_empty(size)
            group_name = groups_by_address[address]
            self.layer_slot_group[name] = group_name
            static = copy(layer_metadata)
            static.slot_mapping = self.slot_groups[group_name]
            static.talker_prefill_exact = True
            static.static_shape_prefill_bucket = size
            static.actual_seq_lengths_q = [size]
            static.num_actual_tokens = size
            self.metadata[name] = static
        self.bind(embeds, positions, metadata)

        def call_model():
            return model(
                input_ids=None,
                positions=self.positions,
                inputs_embeds=self.embeds,
                intermediate_tensors=None,
            )

        def forward():
            with runner._forward_context(
                self.metadata,
                runner.vllm_config,
                num_tokens=size,
                num_actual_tokens=size,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=BatchDescriptor(num_tokens=size),
                skip_compiled=True,
            ):
                return call_model()

        current = torch.npu.current_stream()
        # Use one expandable-pool stream per runner across prefill shapes.
        warmup = runner._prefill_graph_warmup_stream
        warmup.wait_stream(current)
        try:
            with torch.npu.stream(warmup):
                forward()
        finally:
            current.wait_stream(warmup)
        self.graph = torch.npu.NPUGraph()
        if not hasattr(runner, "_prefill_capture_pool"):
            runner._prefill_capture_pool = torch.npu.graph_pool_handle()
        # Graphs replay serially on this worker. The caller snapshots live outputs.
        with torch.npu.graph(self.graph, pool=runner._prefill_capture_pool, stream=warmup):
            self.hidden = forward()
        self.replays = 0
        logger.info("[talker-prefill-graph] captured tokens=%d", size)

    def bind(self, embeds, positions, metadata):
        size = embeds.shape[0]
        self.embeds[:size].copy_(embeds)
        self.positions[:size].copy_(positions)
        for layer_name, group_name in self.layer_slot_group.items():
            if metadata[layer_name].slot_mapping.data_ptr() != metadata[group_name].slot_mapping.data_ptr():
                raise ValueError("Prefill KV slot groups changed since graph capture")
        for name, slots in self.slot_groups.items():
            live_slots = metadata[name].slot_mapping
            slots[:size].copy_(live_slots)
            if size < slots.numel():
                # Eligibility guarantees the tail stays inside the request's last KV page.
                torch.add(self.padding_rows[: slots.numel() - size], live_slots[-1], out=slots[size:])


def _read_indices(metadata):
    slots_by_address = {}
    indices = {}
    for name, layer in metadata.items():
        address = layer.slot_mapping.data_ptr()
        if address not in slots_by_address:
            slots_by_address[address] = layer.slot_mapping.long()
        indices[name] = slots_by_address[address]
    return indices


def _kv_rows(kv, indices):
    return [cache.index_select(0, indices[name]) for name, cache in kv]


def _talker_bucket_fits_kv(metadata, layers, size, bucket):
    for name, layer_metadata in metadata.items():
        if getattr(layer_metadata, "seq_lens_list", None) != [size]:
            return False
        impl = getattr(layers.get(name), "impl", None)
        if (
            not isinstance(impl, OmniStaticShapeAttentionBackendImpl)
            or impl.key_cache is None
            or impl.key_cache.ndim != 4
        ):
            return False
        page_size = impl.key_cache.shape[1]
        if (size - 1) // page_size != (bucket - 1) // page_size:
            return False
    return True


def talker_prefill_bucket(size: int) -> int | None:
    """Select the smallest supported bucket that holds the request."""
    if 7 <= size <= TALKER_MAX_PREFILL_TOKENS:
        return ((size + 31) // 32) * 32
    return None


def _supports_prefill_graph(metadata, size):
    # FA3 uses per-request page tables and scheduler tensors that bind() does
    # not refresh. Require explicit no-cache metadata before capturing or replaying.
    first = next(iter(metadata.values()))
    return all(
        getattr(m, "attn_state", None) == AscendAttentionState.PrefillNoCache
        and m.causal
        and getattr(m, "actual_seq_lengths_q", None) == [size]
        and m.num_actual_tokens == size
        and m.slot_mapping.shape == (size,)
        and hasattr(m, "attn_mask")
        and m.attn_mask is first.attn_mask
        for m in metadata.values()
    )


def run_prefill(runner, model_inputs, batch, desc):
    size = batch.num_tokens
    bucket = talker_prefill_bucket(size)
    if batch.num_reqs != 1 or bucket is None:
        return None
    if bucket in getattr(runner, "_disabled_prefill_buckets", ()):
        return None
    if (
        not batch.has_prefill
        or batch.is_dummy
        or desc.cg_mode != CUDAGraphMode.NONE
        or runner.lora_config is not None
        or runner.use_aux_hidden_state_outputs
        or model_inputs.get("intermediate_tensors") is not None
    ):
        return None
    context = get_forward_context()
    metadata = runner.model_state.attn_metadata
    if isinstance(metadata, list) and len(metadata) == 1:
        metadata = metadata[0]
    if not isinstance(metadata, dict) or not metadata:
        return None
    if not isinstance(context.slot_mapping, dict):
        return None
    if batch.num_tokens_after_padding != size or not _supports_prefill_graph(metadata, size):
        return None
    infos = model_inputs["model_intermediate_buffer"]
    if len(infos) != 1 or not isinstance(infos[0], dict) or infos[0].get("native_duplex"):
        return None
    duplex = infos[0].get("duplex")
    if isinstance(duplex, dict) and duplex.get("data_plane") is True:
        return None
    return _replay(runner, model_inputs, metadata, size, bucket)


def _replay(runner, model_inputs, metadata, size, bucket):
    context = get_forward_context()
    embeds, positions = model_inputs.get("inputs_embeds"), model_inputs.get("positions")
    if embeds is None or embeds.dtype != torch.bfloat16 or positions is None or positions.shape != (size,):
        return None

    talker = getattr(runner.model, "talker", runner.model)
    talker._flush_deferred_cleanup()
    model = talker.tts_model
    layers = runner.vllm_config.compilation_config.static_forward_context
    if not _talker_bucket_fits_kv(metadata, layers, size, bucket):
        return None
    graphs = getattr(runner, "_exact_prefill_graphs", None)
    if graphs is None:
        runner._prefill_graph_warmup_stream = torch.npu.Stream()
        graphs = runner._exact_prefill_graphs = {}
        runner._exact_prefill_passed = set()
        runner._disabled_prefill_buckets = set()
    qualified = size in getattr(runner, "_exact_prefill_passed", ())
    try:
        graph = graphs.get(bucket)
        if graph is None:
            if torch.npu.mem_get_info()[0] < PREFILL_CAPTURE_FREE_BYTES:
                logger.info_once("[talker-prefill-graph] remaining device memory below capture budget")
                return None
            graph = graphs[bucket] = PrefillGraph(
                runner,
                model,
                embeds,
                positions,
                metadata,
                layers,
                bucket=bucket,
            )
        else:
            if any(x.attn_mask is not metadata[name].attn_mask for name, x in graph.metadata.items()):
                return None
            graph.bind(embeds, positions, metadata)
        graph.graph.replay()
    except (RuntimeError, ValueError, TypeError, AttributeError):
        runner._disabled_prefill_buckets.add(bucket)
        logger.exception("[talker-prefill-graph] capture or replay failed")
        return None
    live_hidden = tree_map(lambda tensor: tensor[:size], graph.hidden)
    if qualified:
        graph.replays += 1
        if graph.replays == 1:
            logger.info("[talker-prefill-graph] active replay tokens=%d", size)
        # Later replays overwrite the graph buffer while callers can still hold this output.
        return tree_map(torch.clone, live_hidden)
    slot_indices = _read_indices(metadata)
    captured_kv = _kv_rows(graph.kv, slot_indices)
    previous = context.skip_compiled
    context.skip_compiled = True
    try:
        expected = runner.model(**model_inputs)
    finally:
        context.skip_compiled = previous
    actual_leaves, expected_leaves = tree_leaves(live_hidden), tree_leaves(expected)
    hidden_match = len(actual_leaves) == len(expected_leaves) and all(
        torch.equal(actual, baseline) for actual, baseline in zip(actual_leaves, expected_leaves, strict=True)
    )
    kv_match = all(
        torch.equal(old, cache.index_select(0, slot_indices[name]))
        for (name, cache), old in zip(graph.kv, captured_kv, strict=True)
    )
    logger.info(
        "[talker-prefill-graph] shadow tokens=%d hidden=%s kv=%s leaves=%d",
        size,
        hidden_match,
        kv_match,
        len(actual_leaves),
    )
    if hidden_match and kv_match:
        runner._exact_prefill_passed.add(size)
    else:
        runner._disabled_prefill_buckets.add(bucket)
        logger.warning("[talker-prefill-graph] shadow discrepancy for %d tokens", size)
    return expected
