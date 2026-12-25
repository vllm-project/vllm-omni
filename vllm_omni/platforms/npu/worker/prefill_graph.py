# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Raw NPU graphs for single-request MiniCPM-o prefill."""

from contextlib import contextmanager
from copy import copy

import torch
from torch.utils._pytree import tree_leaves, tree_map
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, get_forward_context, override_forward_context
from vllm.logger import init_logger
from vllm_ascend.attention.attention_v1 import AscendAttentionState

from vllm_omni.platforms.npu.attention.static_shape_backend import OmniStaticShapeAttentionBackendImpl

logger = init_logger(__name__)
THINKER_PREFILL_LENGTHS = range(128, 161)
PREFIX_PAGE = 128
CACHED_QUERY_LENGTHS = range(2, 33)
TALKER_MAX_PREFILL_TOKENS = 64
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
        self.block_table = None
        first = next(iter(metadata.values()), None)
        if thinker and first is not None and getattr(first, "attn_state", None) == AscendAttentionState.ChunkedPrefill:
            self.block_table = torch.empty_like(first.block_tables)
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
            if self.block_table is not None:
                static.block_tables = self.block_table
                static.qfa_metadata_cache = {}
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
        if self.block_table is not None:
            table = next(iter(metadata.values())).block_tables
            if table.shape != self.block_table.shape or table.dtype != self.block_table.dtype:
                raise ValueError("Cached prefill block table layout changed")
            self.block_table.copy_(table)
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


def _supports_cached_query(metadata, size):
    """Only replay the same host-side lengths and attention path used during capture."""
    first = next(iter(metadata.values()))
    table = getattr(first, "block_tables", None)
    if table is None or table.ndim != 2 or table.shape[0] != 1 or table.shape[1] < 2:
        return False
    if table.dtype != torch.int32 or getattr(first, "attn_mask", None) is None:
        return False
    decode = size <= 16
    for m in metadata.values():
        if (
            getattr(m, "attn_state", None) != AscendAttentionState.ChunkedPrefill
            or not m.causal
            or m.attn_mask is not first.attn_mask
            or m.actual_seq_lengths_q != [size]
            or m.num_actual_tokens != size
            or getattr(m, "max_query_len", None) != size
            or getattr(m, "seq_lens_list", None) != [PREFIX_PAGE + size]
            or (m.num_prefills, m.num_decodes, m.num_decode_tokens)
            != (int(not decode), int(decode), size if decode else 0)
            or m.slot_mapping.shape != (size,)
            or not m.slot_mapping.is_contiguous()
            or getattr(m, "block_tables", None) is None
            or m.block_tables.data_ptr() != table.data_ptr()
            or m.block_tables.shape != table.shape
            or m.block_tables.device != m.slot_mapping.device
            or getattr(m, "uses_pcp_sharded_layout", False)
            or getattr(m, "diffusion_causal", None) is not None
        ):
            return False
    return True


def _thinker_layers(runner):
    names = getattr(runner, "_thinker_prefill_target_attention", None)
    if names is None:
        from vllm.model_executor.layers.attention import Attention

        names = runner._thinker_prefill_target_attention = {
            layer.layer_name for layer in runner.model.modules() if isinstance(layer, Attention)
        }
    return names


def run_prefill(runner, model_inputs, batch, desc, *, thinker=False):
    size = batch.num_tokens
    bucket = None if thinker else talker_prefill_bucket(size)
    cached = thinker and size in CACHED_QUERY_LENGTHS
    # A failed cached size stays on the ordinary path until the graph state resets.
    if cached and getattr(runner, "_exact_prefill_graphs", None) is not None:
        failed = getattr(runner, "_exact_prefill_failed", None)
        if isinstance(failed, set) and size in failed:
            return None
    # Startup qualification requires one rank. Lazy cached capture must not let
    # ranks diverge on a rank-local memory check before any collective runs.
    if cached and not runner._thinker_prefill_single_rank():
        return None
    supported = (cached or size in THINKER_PREFILL_LENGTHS) if thinker else bucket is not None
    if batch.num_reqs != 1 or not supported:
        return None
    if bucket is not None and bucket in getattr(runner, "_disabled_prefill_buckets", ()):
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
    context = get_forward_context()
    metadata = context.attn_metadata if thinker else runner.model_state.attn_metadata
    if isinstance(metadata, list) and len(metadata) == 1:
        metadata = metadata[0]
    if not isinstance(metadata, dict) or not metadata:
        return None
    if not isinstance(context.slot_mapping, dict):
        return None
    if thinker:
        target_layers = _thinker_layers(runner)
        if not target_layers or not target_layers.issubset(metadata):
            return None
        metadata = {name: layer for name, layer in metadata.items() if name in target_layers}
    supports = _supports_cached_query if cached else _supports_prefill_graph
    if batch.num_tokens_after_padding != size or not supports(metadata, size):
        return None
    infos = model_inputs["model_intermediate_buffer"]
    if len(infos) != 1 or not isinstance(infos[0], dict) or infos[0].get("native_duplex"):
        return None
    duplex = infos[0].get("duplex")
    if isinstance(duplex, dict) and duplex.get("data_plane") is True:
        return None
    return _replay(runner, model_inputs, metadata, size, thinker, bucket)


def _failed_cached_sizes(runner):
    failed = getattr(runner, "_exact_prefill_failed", None)
    if not isinstance(failed, set):
        failed = runner._exact_prefill_failed = set()
    return failed


def _replay(runner, model_inputs, metadata, size, thinker, bucket):
    context = get_forward_context()
    qualified = size in getattr(runner, "_exact_prefill_passed", ())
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
        runner._exact_prefill_failed = set()
    try:
        graph_size = size if bucket is None else bucket
        graph = graphs.get(graph_size)
        if graph is None:
            if torch.npu.mem_get_info()[0] < PREFILL_CAPTURE_FREE_BYTES:
                logger.info_once("[%s-prefill-graph] remaining device memory below capture budget", stage)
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
            if thinker and graph.skip_compiled != context.skip_compiled:
                return None
            if any(x.attn_mask is not metadata[name].attn_mask for name, x in graph.metadata.items()):
                return None
            graph.bind(embeds, positions, input_ids, metadata)
        graph.graph.replay()
    except (RuntimeError, ValueError, TypeError, AttributeError):
        if thinker and size in CACHED_QUERY_LENGTHS:
            graphs.pop(size, None)
            runner._exact_prefill_passed.discard(size)
            _failed_cached_sizes(runner).add(size)
        elif bucket is None:
            runner._exact_prefill_disabled = True
        else:
            runner._disabled_prefill_buckets.add(bucket)
        logger.exception("[%s-prefill-graph] capture or replay failed", stage)
        return None
    live_hidden = graph.hidden if bucket is None else tree_map(lambda tensor: tensor[:size], graph.hidden)
    if qualified:
        graph.replays += 1
        if graph.replays == 1:
            logger.info("[%s-prefill-graph] active replay tokens=%d", stage, size)
        # Later replays overwrite the graph buffer while callers can still hold this output.
        return tree_map(torch.clone, live_hidden)
    slot_indices = _read_indices(metadata)
    captured_kv = _kv_rows(graph.kv, slot_indices)
    if thinker:
        expected = runner.model(**model_inputs)
    else:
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
        "[%s-prefill-graph] shadow tokens=%d hidden=%s kv=%s leaves=%d",
        stage,
        size,
        hidden_match,
        kv_match,
        len(actual_leaves),
    )
    if hidden_match and kv_match:
        runner._exact_prefill_passed.add(size)
    else:
        if thinker and size in CACHED_QUERY_LENGTHS:
            graphs.pop(size, None)
            _failed_cached_sizes(runner).add(size)
        elif bucket is None:
            runner._exact_prefill_disabled = True
        else:
            runner._disabled_prefill_buckets.add(bucket)
        logger.warning("[%s-prefill-graph] shadow discrepancy for %d tokens", stage, size)
    return expected


@contextmanager
def _scratch_pages(caches):
    pages = [cache[1:3] for cache in caches]
    saved = [page.clone() for page in pages]
    try:
        yield
    finally:
        for page, original in zip(pages, saved, strict=True):
            page.copy_(original)


def _capture_shape(runner, context, names, template, table, size):
    device = table.device
    m = copy(template)
    m.attn_state = AscendAttentionState.PrefillNoCache
    m.num_actual_tokens = m.max_query_len = size
    m.num_decodes = 0
    m.num_prefills = 1
    m.num_decode_tokens = 0
    m.seq_lens_list = [size]
    m.seq_lens = m.seq_lens_cpu = torch.tensor(m.seq_lens_list, dtype=torch.int32, device="cpu")
    m.seq_lens_device = m.seq_lens_gpu = m.seq_lens.to(device)
    m.query_start_loc = m.query_start_loc_gpu = torch.tensor([0, size], device=device, dtype=torch.int32)
    m.actual_seq_lengths_q = [size]
    m.causal = True
    m.qfa_metadata_cache = {}
    m.static_shape_decode_step = False
    m.block_tables = table
    positions = torch.arange(size, device=device)
    m.slot_mapping = positions.int() + PREFIX_PAGE
    metadata = dict.fromkeys(names, m)
    local = copy(context)
    local.attn_metadata = [metadata] if isinstance(context.attn_metadata, list) else metadata
    local.slot_mapping = dict.fromkeys(names, m.slot_mapping)
    local.batch_descriptor = BatchDescriptor(num_tokens=size)
    local.skip_compiled = False
    inputs = dict(
        input_ids=torch.ones(size, device=device, dtype=torch.int32),
        positions=positions,
        inputs_embeds=torch.full(
            (size, runner.model_config.get_hidden_size()), 0.02, device=device, dtype=torch.bfloat16
        ),
        model_intermediate_buffer=[{}],
    )
    with override_forward_context(local):
        _replay(runner, inputs, metadata, size, True, None)


def capture_thinker_prefills(runner):
    """Use the dummy forward's mask and paged KV layout before serving starts."""
    context = get_forward_context()
    layers = context.attn_metadata
    if isinstance(layers, list) and len(layers) == 1:
        layers = layers[0]
    names = _thinker_layers(runner)
    if not names or not isinstance(layers, dict) or not names.issubset(layers):
        return
    template = layers[next(iter(names))]
    blocks = getattr(template, "block_tables", None)
    if (
        blocks is None
        or blocks.dtype != torch.int32
        or blocks.ndim != 2
        or blocks.shape[1] < 2
        or getattr(template, "attn_mask", None) is None
    ):
        return
    caches = []
    static = runner.vllm_config.compilation_config.static_forward_context
    for name in names:
        impl = getattr(static.get(name), "impl", None)
        if not isinstance(impl, OmniStaticShapeAttentionBackendImpl) or impl.use_bnsd_kv_cache:
            return
        for cache in (impl.key_cache, impl.value_cache):
            if cache is None or cache.ndim != 4 or cache.shape[0] < 3 or cache.shape[1] != PREFIX_PAGE:
                return
            caches.append(cache)
    if torch.npu.mem_get_info()[0] < PREFILL_CAPTURE_FREE_BYTES:
        return
    table = blocks.new_zeros((1, blocks.shape[1]))
    table[0, :2] = table.new_tensor([1, 2])
    with _scratch_pages(caches):
        for size in THINKER_PREFILL_LENGTHS:
            try:
                _capture_shape(runner, context, names, template, table, size)
            except (RuntimeError, ValueError, TypeError, AttributeError, AssertionError, IndexError):
                runner._exact_prefill_disabled = True
                getattr(runner, "_exact_prefill_graphs", {}).clear()
                getattr(runner, "_exact_prefill_passed", set()).clear()
                getattr(runner, "_exact_prefill_failed", set()).clear()
                logger.exception("Disabling Thinker prefill graphs after qualification failed at %d tokens", size)
                return
            if size not in getattr(runner, "_exact_prefill_passed", ()):
                return
