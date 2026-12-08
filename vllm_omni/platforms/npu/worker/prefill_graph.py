# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Raw NPU graphs for single-request MiniCPM-o prefill."""

from copy import copy
from pathlib import Path

import torch
from torch.utils._pytree import tree_leaves, tree_map
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, get_forward_context, override_forward_context
from vllm.logger import init_logger
from vllm_ascend.attention.attention_v1 import AscendAttentionState

from vllm_omni.model_executor.models.minicpmo_4_5.config import TALKER_STARTUP_PREFIX, THINKER_STARTUP_PREFIX
from vllm_omni.platforms.npu.attention.static_shape_backend import OmniStaticShapeAttentionBackendImpl

logger = init_logger(__name__)
THINKER_STARTUP_LENGTHS = range(128, 161)
TALKER_STARTUP_LENGTHS = range(7, 24)
TALKER_LIVE_BUCKETS = (32, 64)
PREFILL_CAPTURE_FREE_BYTES = 6 * 1024**3


class PrefillGraph:
    def __init__(
        self,
        runner,
        model,
        embeds,
        positions,
        input_ids,
        metadata,
        layers,
        *,
        thinker=False,
        bucket=None,
    ):
        size = embeds.shape[0] if bucket is None else bucket
        if bucket is None:
            self.embeds = torch.empty_like(embeds)
            self.positions = torch.empty_like(positions)
        else:
            self.embeds = embeds.new_zeros((size, *embeds.shape[1:]))
            self.positions = positions.new_zeros(size)
        self.input_ids = torch.empty_like(input_ids) if input_ids is not None else None
        self.slot_groups = {}
        self.layer_slot_group = {}
        self.kv = []
        self.metadata = {}
        groups_by_address = {}
        self.padding_rows = None
        if bucket is not None:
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
                self.slot_groups[name] = torch.empty_like(slots) if bucket is None else slots.new_empty(size)
            group_name = groups_by_address[address]
            self.layer_slot_group[name] = group_name
            static = copy(layer_metadata)
            static.slot_mapping = self.slot_groups[group_name]
            if not thinker:
                static.talker_prefill_exact = True
                static.static_shape_prefill_bucket = size
                if bucket is not None:
                    static.actual_seq_lengths_q = [size]
                    static.num_actual_tokens = size
            self.metadata[name] = static
        self.bind(embeds, positions, input_ids, metadata)

        def call_model():
            return model(
                input_ids=self.input_ids,
                positions=self.positions,
                inputs_embeds=self.embeds,
                intermediate_tensors=None,
            )

        live_context = get_forward_context() if thinker else None
        if live_context is not None:
            static_context = copy(live_context)
            if isinstance(live_context.attn_metadata, list):
                static_context.attn_metadata = [{**live_context.attn_metadata[0], **self.metadata}]
            else:
                static_context.attn_metadata = {**live_context.attn_metadata, **self.metadata}
            static_slots = {name: entry.slot_mapping for name, entry in self.metadata.items()}
            static_context.slot_mapping = {**live_context.slot_mapping, **static_slots}
            self.skip_compiled = static_context.skip_compiled

        def forward():
            if live_context is not None:
                with override_forward_context(static_context):
                    return call_model()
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
        logger.info("[%s-prefill-graph] captured tokens=%d", "thinker" if thinker else "talker", size)

    def bind(self, embeds, positions, input_ids, metadata):
        size = embeds.shape[0]
        if self.input_ids is not None:
            self.input_ids.copy_(input_ids)
        if self.padding_rows is None:
            self.embeds.copy_(embeds)
            self.positions.copy_(positions)
        else:
            self.embeds[:size].copy_(embeds)
            self.positions[:size].copy_(positions)
        for layer_name, group_name in self.layer_slot_group.items():
            if metadata[layer_name].slot_mapping.data_ptr() != metadata[group_name].slot_mapping.data_ptr():
                raise ValueError("Prefill KV slot groups changed since graph capture")
        for name, slots in self.slot_groups.items():
            live_slots = metadata[name].slot_mapping
            if self.padding_rows is None:
                slots.copy_(live_slots)
            else:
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
        if layer_metadata.seq_lens_list != [size]:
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


def run_prefill(runner, model_inputs, batch, desc, *, startup_path, thinker=False, qualify_on_request=False):
    size = batch.num_tokens
    bucket = None
    lengths = THINKER_STARTUP_LENGTHS if thinker else TALKER_STARTUP_LENGTHS
    if not thinker and qualify_on_request and not startup_path and 7 <= size <= TALKER_LIVE_BUCKETS[-1]:
        bucket = TALKER_LIVE_BUCKETS[0] if size <= TALKER_LIVE_BUCKETS[0] else TALKER_LIVE_BUCKETS[1]
    if batch.num_reqs != 1 or (bucket is None and size not in lengths):
        return None
    disabled_buckets = getattr(runner, "_disabled_prefill_buckets", ())
    if bucket is not None and bucket in disabled_buckets:
        return None
    prefix = THINKER_STARTUP_PREFIX if thinker else TALKER_STARTUP_PREFIX
    startup = bool(startup_path and batch.req_ids[0].startswith(prefix) and Path(startup_path).is_file())
    qualified = batch.num_tokens in getattr(runner, "_exact_prefill_passed", ())
    live_qualification = qualify_on_request and not qualified
    if not (startup or qualified or live_qualification):
        return None
    if (
        not batch.has_prefill
        or batch.is_dummy
        or desc.cg_mode != CUDAGraphMode.NONE
        or runner.lora_config is not None
        or (not thinker and runner.use_aux_hidden_state_outputs)
        or getattr(runner, "_exact_prefill_disabled", False)
        or model_inputs.get("intermediate_tensors") is not None
    ):
        return None
    metadata = get_forward_context().attn_metadata if thinker else runner.model_state.attn_metadata
    if isinstance(metadata, list) and len(metadata) == 1:
        metadata = metadata[0]
    if not isinstance(metadata, dict) or not metadata:
        return None
    if not isinstance(get_forward_context().slot_mapping, dict):
        return None
    if thinker:
        target_layers = getattr(runner, "_thinker_prefill_target_attention", None)
        if target_layers is None:
            from vllm.model_executor.layers.attention import Attention

            target_layers = runner._thinker_prefill_target_attention = {
                layer.layer_name for layer in runner.model.modules() if isinstance(layer, Attention)
            }
        if not target_layers or not target_layers.issubset(metadata):
            return None
        metadata = {name: layer for name, layer in metadata.items() if name in target_layers}
    first = next(iter(metadata.values()))
    if (
        batch.num_tokens_after_padding != size
        or first.slot_mapping.shape != (size,)
        or not all(
            m.attn_state == AscendAttentionState.PrefillNoCache
            and m.causal
            and m.actual_seq_lengths_q == [size]
            and m.num_actual_tokens == size
            and m.slot_mapping.shape == (size,)
            and m.attn_mask is first.attn_mask
            for m in metadata.values()
        )
    ):
        return None
    infos = model_inputs["model_intermediate_buffer"]
    if len(infos) != 1 or not isinstance(infos[0], dict) or infos[0].get("native_duplex"):
        return None
    duplex = infos[0].get("duplex")
    if isinstance(duplex, dict) and duplex.get("data_plane") is True:
        return None
    embeds, positions = model_inputs.get("inputs_embeds"), model_inputs.get("positions")
    if embeds is None or embeds.dtype != torch.bfloat16 or positions is None or positions.shape != (size,):
        return None

    if thinker:
        input_ids = model_inputs.get("input_ids")
        if input_ids is None or input_ids.shape != (size,):
            return None
        model = runner.model
    else:
        talker = getattr(runner.model, "talker", runner.model)
        talker._flush_deferred_cleanup()
        model = talker.tts_model
        input_ids = None
    stage = "thinker" if thinker else "talker"
    layers = runner.vllm_config.compilation_config.static_forward_context
    if bucket is not None and not _talker_bucket_fits_kv(metadata, layers, size, bucket):
        return None
    graphs = getattr(runner, "_exact_prefill_graphs", None)
    if graphs is None:
        runner._prefill_graph_warmup_stream = torch.npu.Stream()
        graphs = runner._exact_prefill_graphs = {}
        runner._exact_prefill_passed = set()
        runner._disabled_prefill_buckets = set()
    try:
        graph_size = size if bucket is None else bucket
        graph = graphs.get(graph_size)
        if graph is None:
            if torch.npu.mem_get_info()[0] < PREFILL_CAPTURE_FREE_BYTES:
                logger.info_once("[%s-prefill-startup] remaining device memory below capture budget", stage)
                return None
            graph = graphs[graph_size] = PrefillGraph(
                runner,
                model,
                embeds,
                positions,
                input_ids,
                metadata,
                layers,
                thinker=thinker,
                bucket=bucket,
            )
        else:
            if thinker and graph.skip_compiled != get_forward_context().skip_compiled:
                return None
            if any(x.attn_mask is not metadata[name].attn_mask for name, x in graph.metadata.items()):
                return None
            graph.bind(embeds, positions, input_ids, metadata)
        graph.graph.replay()
    except (RuntimeError, ValueError, TypeError, AttributeError):
        if bucket is None:
            runner._exact_prefill_disabled = True
        else:
            runner._disabled_prefill_buckets.add(bucket)
        logger.exception("[%s-prefill-graph] capture or replay failed", stage)
        return None
    live_hidden = graph.hidden if bucket is None else tree_map(lambda tensor: tensor[:size], graph.hidden)
    if not (startup or live_qualification):
        graph.replays += 1
        if graph.replays == 1:
            logger.info("[%s-prefill-graph] active replay tokens=%d", stage, size)
        # A later request can replay the same exact-length graph while
        # output materialization still owns this step's hidden tensor.
        return tree_map(torch.clone, live_hidden)
    slot_indices = _read_indices(metadata)
    captured_kv = _kv_rows(graph.kv, slot_indices)
    expected = runner.model(**model_inputs)
    actual_leaves, expected_leaves = tree_leaves(live_hidden), tree_leaves(expected)
    hidden_match = len(actual_leaves) == len(expected_leaves) and all(
        torch.equal(actual, baseline) for actual, baseline in zip(actual_leaves, expected_leaves, strict=True)
    )
    kv_match = all(
        torch.equal(old, cache.index_select(0, slot_indices[name]))
        for (name, cache), old in zip(graph.kv, captured_kv, strict=True)
    )
    logger.info(
        "[%s-prefill-graph] shadow tokens=%d hidden=%s kv=%s leaves=%d",
        stage,
        size,
        hidden_match,
        kv_match,
        len(actual_leaves),
    )
    if hidden_match and kv_match:
        runner._exact_prefill_passed.add(size)
        if live_qualification:
            logger.info("[%s-prefill-graph] qualified live req=%s tokens=%d", stage, batch.req_ids[0], size)
    else:
        if bucket is None:
            runner._exact_prefill_disabled = True
        else:
            runner._disabled_prefill_buckets.add(bucket)
        logger.warning("[%s-prefill-graph] shadow discrepancy", stage)
    return expected
