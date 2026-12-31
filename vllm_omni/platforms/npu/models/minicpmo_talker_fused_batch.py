# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One Ascend graph for a short-context multi-request Talker K-step."""

import torch
from vllm.logger import init_logger

from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
    HISTORY_WINDOW,
    _native_duplex_output_metadata,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.platforms.npu import is_a5
from vllm_omni.platforms.npu.attention import static_shape_decode
from vllm_omni.platforms.npu.models.minicpmo_talker_batched_decode import CompactGraph
from vllm_omni.platforms.npu.models.minicpmo_talker_context import scheduled_length
from vllm_omni.platforms.npu.models.minicpmo_talker_fused_decode import (
    CAPACITY,
    WIDTH,
    commit_request,
    prepare_request,
    sampling_inputs,
    summarize,
)
from vllm_omni.platforms.npu.worker.talker_fused_sampling import (
    make_device_sampler,
    make_full_vocab_device_sampler,
)
from vllm_omni.utils.device_copy import index_to_device

logger = init_logger(__name__)

_A5_FUSED_ROW_BUCKETS = (8, 16, 32, 48, 64)
_A5_FUSED_CAPACITIES = (512, 1024)
_A5_DUPLEX_FUSED_ROW_BUCKETS = (1, 2, 4, 8, 16)
_A5_DUPLEX_FUSED_CAPACITIES = (512, 1024, 2048)
_A5_FUSED_GRAPH_LIMIT = len(_A5_FUSED_ROW_BUCKETS) * len(_A5_FUSED_CAPACITIES)
_A5_DUPLEX_FUSED_GRAPH_LIMIT = len(_A5_DUPLEX_FUSED_ROW_BUCKETS) * len(_A5_DUPLEX_FUSED_CAPACITIES)


class BatchedTalkerGraph(CompactGraph):
    def __init__(
        self,
        runner,
        talker,
        first,
        metadata,
        embeds,
        positions,
        rows,
        params,
        *,
        width: int = WIDTH,
        capacity: int = CAPACITY,
        use_wide_projections: bool = True,
        full_vocab: bool = False,
    ):
        self.width = int(width)
        super().__init__(
            runner,
            talker,
            first,
            metadata,
            embeds,
            positions,
            rows,
            capacity,
            rows * self.width,
            use_wide_projections=use_wide_projections,
        )
        self.initial_embed = torch.empty_like(self.embed)
        self.step_positions = self.positions.new_empty((self.width, rows))
        self.step_slots = self.slots.new_empty((self.width, rows))
        self.history = self.slots.new_empty((rows, HISTORY_WINDOW), dtype=torch.long)
        self.uniforms = embeds.new_empty((self.width, rows), dtype=torch.float32)
        self.window = self.lengths.new_empty((3, rows))
        self.active = self.slots.new_ones((rows,), dtype=torch.bool)
        # Keep inputs and outputs outside the pool shared by the batch sizes.
        self.packed = self.slots.new_empty((self.width, rows, 4), dtype=torch.long)
        self.hidden_frames = embeds.new_empty((self.width, rows, embeds.shape[-1]))
        self.eos = talker._codec_eos_id
        temperature, top_k, top_p, _, penalty = params[3:8]
        if full_vocab:
            self.sample = make_full_vocab_device_sampler(self.eos, temperature, penalty, embeds.device)
        else:
            self.sample = make_device_sampler(self.eos, temperature, top_k, top_p, penalty, embeds.device)
        self.qualified = False

    def bind_step(self, first, embeds, positions, requests):
        active_rows = len(requests)
        rows = self.rows
        w = self.width
        end = active_rows * w
        self.prepare_step(first, w, active_rows)
        self.initial_embed[:active_rows].copy_(embeds[0:end:w])
        self.step_positions[:, :active_rows].copy_(positions[:end].view(active_rows, w).t())
        self.step_slots[:, :active_rows].copy_(first.slot_mapping[:end].view(active_rows, w).t())
        self.active[:active_rows].fill_(True)
        if active_rows < rows:
            self.initial_embed[active_rows:].zero_()
            self.step_positions[:, active_rows:].zero_()
            self.step_slots[:, active_rows:].fill_(-1)
            self.first_length[active_rows:].fill_(1)
            self.active[active_rows:].fill_(False)
        history, uniforms, window = zip(*(sampling_inputs(self.model, live, width=w) for live in requests), strict=True)
        if active_rows < rows:
            pad = rows - active_rows
            history = (*history, *([-1] * HISTORY_WINDOW for _ in range(pad)))
            uniforms = (*uniforms, *([0.5] * w for _ in range(pad)))
            window = (*window, *((0, 0, 1) for _ in range(pad)))
        pairs = [
            (self.history, history),
            (self.uniforms, tuple(zip(*uniforms, strict=True))),
            (self.window, tuple(zip(*window, strict=True))),
        ]
        for target, values in pairs:
            target.copy_(torch.tensor(values, dtype=target.dtype, pin_memory=True), non_blocking=True)

    def snapshot_kv(self, active_rows: int | None = None):
        n = self.rows if active_rows is None else active_rows
        slots = self.step_slots[:, :n].t().reshape(-1).long()
        return slots, [cache.index_select(0, slots) for cache in self.kv]

    def restore_kv(self, saved):
        slots, originals = saved
        for cache, original in zip(self.kv, originals, strict=True):
            cache.index_copy_(0, slots, original)

    def forward_step(self):
        embeds, history, active = self.initial_embed, self.history, self.active
        step_start, min_tokens, max_tokens = self.window.unbind()
        w = self.width
        for frame in range(w):
            self.embed.copy_(embeds)
            self.positions.copy_(self.step_positions[frame])
            self.slots.copy_(self.step_slots[frame])
            torch.add(self.first_length, frame, out=self.lengths)
            hidden = super().forward()
            logits = self.model.head_code[0](hidden).float()
            step = step_start + frame
            token, guard = self.sample(logits, history, step < min_tokens, self.uniforms[frame])
            stop = ~active | (token == self.eos) | (step + 1 >= max_tokens)
            emit = ~stop
            self.packed[frame].copy_(torch.stack((token, emit.long(), stop.long(), (guard & active).long()), dim=-1))
            self.hidden_frames[frame].copy_(hidden)
            if frame + 1 < w:
                history = torch.where(emit[:, None], torch.cat((history[:, 1:], token[:, None]), dim=1), history)
                embeds = self.model.emb_code[0](token)
                active = emit

    def capture(self, saved):
        runner = self.runner
        current = torch.npu.current_stream()
        warmup = runner._talker_fused_batch_warmup
        warmup.wait_stream(current)
        try:
            with torch.npu.stream(warmup):
                self.forward_step()
        finally:
            current.wait_stream(warmup)
        self.restore_kv(saved)
        graph = torch.npu.NPUGraph()
        capture_stream = runner._talker_fused_batch_capture_stream
        capture_stream.wait_stream(current)
        try:
            with torch.npu.graph(graph, pool=runner._talker_fused_batch_pool, stream=capture_stream):
                self.forward_step()
        finally:
            current.wait_stream(capture_stream)
        # The first qualification replay must start from the original KV.
        self.restore_kv(saved)
        self.graph = graph
        logger.info("[talker-fused-batch] captured rows=%d frames=%d capacity=%d", self.rows, self.width, self.capacity)


def commit_batch(talker, requests, hidden_frames, packed_device, packed, samples, *, width: int = WIDTH):
    rows = len(requests)
    hidden = hidden_frames[:, :rows].transpose(0, 1).reshape(rows * width, -1)
    ids = getattr(talker, "_host_sample_device_ids", None)
    if not isinstance(ids, torch.Tensor) or ids.device != hidden.device:
        vocab_size = getattr(talker, "_num_audio_tokens", None)
        if not isinstance(vocab_size, int):
            head = getattr(talker, "head_code", None)
            vocab_size = (
                int(head[0].out_features) if head is not None else int(getattr(talker, "_codec_eos_id", 6561)) + 1
            )
        talker._host_sample_device_ids = torch.arange(vocab_size, dtype=torch.long, device=hidden.device)
    if not isinstance(getattr(talker, "_request_codec_history", None), dict):
        talker._request_codec_history = {}
    row_continue, row_stop, flag_false, flag_true, _ = talker._step_constants(hidden)
    stop_mask = packed_device[:, :rows, 2].t().reshape(-1, 1).bool()
    talker.set_batch_stop_logits(torch.where(stop_mask, row_stop, row_continue))
    deltas, finished, valids = [], [], []
    for live, frames, (codes, stops, _, draws) in zip(requests, packed, samples, strict=True):
        deltas.append(commit_request(talker, live, frames, codes, stops[-1], draws))
        finished.append(flag_true if stops[-1] else flag_false)
        valids.append(torch.ones(len(codes), dtype=torch.bool))
    infos = [live.info for live in requests]
    meta_outputs: dict = {
        "finished": finished,
        "codec_frame_valid": valids,
        **talker._live_output_meta(infos),
    }
    if any(isinstance(info, dict) and info.get("native_duplex") for info in infos):
        meta_outputs.update(_native_duplex_output_metadata(infos))
    return OmniOutput(
        text_hidden_states=hidden,
        multimodal_outputs={
            "codes": {"audio": deltas},
            "meta": meta_outputs,
        },
    )


def check_shadow(talker, reference, samples, graph, slots, optimized_kv):
    output = reference.multimodal_outputs
    expected_codes = [delta.reshape(-1).tolist() for delta in output["codes"]["audio"]]
    expected_finished = [bool(flag.item()) for flag in output["meta"]["finished"]]
    expected_stops = talker.batch_stop_logits.argmax(dim=-1).bool().cpu().reshape(graph.rows, WIDTH).tolist()
    codes_ok = [codes for codes, _, _, _ in samples] == expected_codes
    stops_ok = [stops for _, stops, _, _ in samples] == expected_stops
    stops_ok &= [stops[-1] for _, stops, _, _ in samples] == expected_finished
    kv_matches = [
        cache.index_select(0, slots).eq(value).all() for cache, value in zip(graph.kv, optimized_kv, strict=True)
    ]
    kv_ok = bool(torch.stack(kv_matches).all().item())
    checks = {"codec": codes_ok, "stops": stops_ok, "kv": kv_ok}
    failed = [name for name, matched in checks.items() if not matched]
    if failed:
        logger.warning(
            "[talker-fused-batch] qualification failed rows=%d mismatch=%s; disabling fused replay for this batch size",
            graph.rows,
            ",".join(failed),
        )
        return False
    logger.info(
        "[talker-fused-batch] qualification rows=%d codec=%s stops=%s kv=%s", graph.rows, codes_ok, stops_ok, kv_ok
    )
    return True


def _log_graph_memory(graphs):
    try:
        stats = torch.npu.memory_stats()
        logger.info(
            "[talker-fused-batch] qualified_rows=%s worker_peak_allocated_bytes=%d worker_peak_reserved_bytes=%d",
            sorted(rows for rows, graph in graphs.items() if graph is not None and graph.qualified),
            stats["allocated_bytes.all.peak"],
            stats["reserved_bytes.all.peak"],
        )
    except (AttributeError, KeyError, RuntimeError):
        logger.warning_once("[talker-fused-batch] NPU allocator peak memory statistics unavailable")


def _run_a5_fused_step(runner, batch_desc, model_inputs, batch, run_model):
    """Run all 16 Talker K-step frames in one bucketed NPUGraph on Ascend 950."""

    def baseline():
        return runner._run_kstep_frames(model_inputs, batch, run_model=run_model)

    if getattr(runner, "_talker_fused_a5_disabled", False):
        return baseline()
    rows = batch.num_reqs
    spans = runner.model_state._request_token_spans(batch)
    widths = [int(e) - int(s) for s, e in spans]
    width = widths[0] if widths and len(set(widths)) == 1 else 0
    if width not in (13, WIDTH):
        return baseline()
    infos = model_inputs.get("model_intermediate_buffer") or []
    is_duplex = any(isinstance(info, dict) and info.get("native_duplex") for info in infos)
    row_buckets = _A5_DUPLEX_FUSED_ROW_BUCKETS if is_duplex else _A5_FUSED_ROW_BUCKETS
    capacities = _A5_DUPLEX_FUSED_CAPACITIES if is_duplex else _A5_FUSED_CAPACITIES
    graph_limit = _A5_DUPLEX_FUSED_GRAPH_LIMIT if is_duplex else _A5_FUSED_GRAPH_LIMIT
    size = rows * width
    parallel = runner.vllm_config.parallel_config
    length = scheduled_length(batch, rows, width)
    max_capacity = capacities[-1]
    if (
        not 1 <= rows <= row_buckets[-1]
        or (batch_desc.num_reqs is not None and batch_desc.num_reqs < rows)
        or batch_desc.num_tokens < size
        or batch.has_prefill
        or length is None
        or length > max_capacity
        or runner.use_aux_hidden_state_outputs
        or model_inputs.get("intermediate_tensors") is not None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or spans != [(i, i + width) for i in range(0, size, width)]
    ):
        return baseline()
    embeds, positions = model_inputs.get("inputs_embeds"), model_inputs.get("positions")
    metadata = runner.model_state.attn_metadata
    graph_rows = static_shape_decode.select_bucket(rows, row_buckets)
    capacity = static_shape_decode.select_bucket(length, capacities)
    if (
        len(infos) != rows
        or embeds is None
        or embeds.dtype != torch.bfloat16
        or embeds.shape[0] < max(size, graph_rows)
        or positions is None
        or positions.ndim != 1
        or positions.shape[0] < max(size, graph_rows)
        or not positions[:size].is_contiguous()
        or not isinstance(metadata, dict)
        or not metadata
    ):
        return baseline()
    first = next(iter(metadata.values()))
    block_size = runner.vllm_config.cache_config.block_size
    if (
        block_size != 128
        or getattr(first, "seq_lens_device", None) is None
        or first.seq_lens_device.numel() < rows
        or first.block_tables.shape[0] < rows
        or first.block_tables.shape[1] < capacity // block_size
        or first.slot_mapping.ndim != 1
        or first.slot_mapping.numel() < max(size, graph_rows)
        or not all(
            getattr(meta, "seq_lens_device", None) is first.seq_lens_device
            and meta.block_tables is first.block_tables
            and meta.slot_mapping is first.slot_mapping
            for meta in metadata.values()
        )
    ):
        return baseline()
    talker = getattr(runner.model, "talker", runner.model)
    requests = []
    for row, info in enumerate(infos):
        live = prepare_request(talker, info, row, allow_full_vocab=True, allow_native_duplex=is_duplex)
        if live is None:
            return baseline()
        if not is_duplex:
            duplex = info.get("duplex")
            if isinstance(duplex, dict) and duplex.get("data_plane") is True:
                return baseline()
        requests.append(live)
    ref_params = requests[0].sampler["params"]
    temp, penalty = float(ref_params[3]), float(ref_params[7])
    if any(
        float(live.sampler["params"][3]) != temp or float(live.sampler["params"][7]) != penalty for live in requests
    ):
        return baseline()

    key = (width, graph_rows, capacity, temp, penalty)
    graphs = getattr(runner, "_talker_fused_a5_graphs", None)
    graph = graphs.get(key) if graphs is not None else None
    if graphs is not None and graph is None and (key in graphs or len(graphs) >= graph_limit):
        return baseline()
    if graph is not None and tuple(graph.metadata) != tuple(metadata):
        return baseline()

    saved = None
    wide_ref = None
    try:
        if graphs is None:
            graphs = runner._talker_fused_a5_graphs = {}
            runner._talker_fused_batch_warmup = torch.npu.Stream()
            runner._talker_fused_batch_capture_stream = torch.npu.Stream()
            runner._talker_fused_batch_pool = torch.npu.graph_pool_handle()
        if graph is None:
            graph = BatchedTalkerGraph(
                runner,
                talker,
                first,
                metadata,
                embeds,
                positions,
                graph_rows,
                ref_params,
                width=width,
                capacity=capacity,
                use_wide_projections=False,
                full_vocab=True,
            )
            graphs[key] = graph
        need_verify = not getattr(runner, "_talker_fused_a5_verified", False)
        graph.bind_step(first, embeds, positions, requests)
        if graph.graph is None:
            saved = graph.snapshot_kv(rows)
            if need_verify:
                wide_ref = run_model()[0:size:width].clone()
                graph.restore_kv(saved)
            graph.capture(saved)
            if not need_verify:
                graph.qualified = True
        assert graph.graph is not None
        graph.graph.replay()
        if need_verify and wide_ref is not None:
            actual_f0 = graph.hidden_frames[0, :rows]
            if not torch.allclose(actual_f0.float(), wide_ref.float(), atol=0.2, rtol=0.05):
                logger.warning(
                    "[talker-fused-batch] A5 frame-0 parity mismatch rows=%d bucket=%d cap=%d; disabling fused batch",
                    rows,
                    graph_rows,
                    capacity,
                )
                graph.restore_kv(saved)
                runner._talker_fused_a5_disabled = True
                return baseline()
            graph.qualified = True
            runner._talker_fused_a5_verified = True
            logger.info(
                "[talker-fused-batch] A5 fused graph verified rows=%d bucket=%d cap=%d frames=%d",
                rows,
                graph_rows,
                capacity,
                width,
            )
        packed = graph.packed[:, :rows, :].cpu().transpose(0, 1).tolist()
        samples = [summarize(frames) for frames in packed]
    except (RuntimeError, TypeError, ValueError, AttributeError):
        if graphs is not None:
            graphs[key] = None
        logger.exception("[talker-fused-batch] A5 capture or replay failed rows=%d bucket=%d", rows, graph_rows)
        if graph is not None and saved is not None:
            graph.restore_kv(saved)
        return baseline()

    result = commit_batch(talker, requests, graph.hidden_frames, graph.packed, packed, samples, width=width)
    runner._kstep_ran_last = True
    logger.info_once(
        "[talker-fused-batch] active A5 replay rows=%d bucket=%d cap=%d frames=%d",
        rows,
        graph_rows,
        capacity,
        width,
    )
    return result


def run_fused_batch_step(runner, batch_desc, model_inputs, batch, run_model):
    if is_a5():
        return _run_a5_fused_step(runner, batch_desc, model_inputs, batch, run_model)

    def baseline():
        return runner._run_kstep_frames(model_inputs, batch, run_model=run_model)

    rows = batch.num_reqs
    size = rows * WIDTH
    parallel = runner.vllm_config.parallel_config
    length = scheduled_length(batch, rows, WIDTH)
    if (
        batch_desc.num_reqs != rows
        or batch_desc.num_tokens != size
        or batch.has_prefill
        or length is None
        or length > CAPACITY
        or runner.use_aux_hidden_state_outputs
        or model_inputs.get("intermediate_tensors") is not None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or runner.model_state._request_token_spans(batch) != [(i, i + WIDTH) for i in range(0, size, WIDTH)]
    ):
        return baseline()
    graphs = getattr(runner, "_talker_fused_batch_graphs", None)
    graph = None
    if graphs is not None and rows in graphs:
        graph = graphs[rows]
        if graph is None:
            return baseline()
    infos = model_inputs.get("model_intermediate_buffer") or []
    embeds, positions = model_inputs.get("inputs_embeds"), model_inputs.get("positions")
    metadata = runner.model_state.attn_metadata
    if (
        len(infos) != rows
        or embeds is None
        or embeds.dtype != torch.bfloat16
        or embeds.shape[0] != size
        or positions is None
        or positions.shape != (size,)
        or not positions.is_contiguous()
        or not isinstance(metadata, dict)
        or not metadata
        or (graph is not None and tuple(graph.metadata) != tuple(metadata))
    ):
        return baseline()
    first = next(iter(metadata.values()))
    block_size = runner.vllm_config.cache_config.block_size
    if (
        block_size != 128
        or getattr(first, "seq_lens_device", None) is None
        or first.seq_lens_device.numel() != rows
        or first.block_tables.shape[0] != rows
        or first.block_tables.shape[1] < CAPACITY // block_size
        or first.slot_mapping.ndim != 1
        or first.slot_mapping.numel() < size
        or not all(
            getattr(meta, "seq_lens_device", None) is first.seq_lens_device
            and meta.block_tables is first.block_tables
            and meta.slot_mapping is first.slot_mapping
            for meta in metadata.values()
        )
    ):
        return baseline()
    talker = getattr(runner.model, "talker", runner.model)
    requests = []
    for row, info in enumerate(infos):
        live = prepare_request(talker, info, row)
        if live is None:
            return baseline()
        duplex = info.get("duplex")
        if isinstance(duplex, dict) and duplex.get("data_plane") is True:
            return baseline()
        requests.append(live)

    saved = None
    try:
        if graphs is None:
            graphs = runner._talker_fused_batch_graphs = {}
            runner._talker_fused_batch_warmup = torch.npu.Stream()
            runner._talker_fused_batch_capture_stream = torch.npu.Stream()
            runner._talker_fused_batch_pool = torch.npu.graph_pool_handle()
        if graph is None:
            graph = BatchedTalkerGraph(
                runner, talker, first, metadata, embeds, positions, rows, requests[0].sampler["params"]
            )
            graphs[rows] = graph
        graph.bind_step(first, embeds, positions, requests)
        if not graph.qualified:
            saved = graph.snapshot_kv()
            if graph.graph is None:
                graph.capture(saved)
        assert graph.graph is not None
        graph.graph.replay()
        packed = graph.packed.cpu().transpose(0, 1).tolist()
        samples = [summarize(frames) for frames in packed]
        guarded = any(guard for _, _, guard, _ in samples)
        if saved is not None and not guarded:
            # The scheduler keeps each prefix through its first stop query.
            indices = [row * WIDTH + frame for row, (_, _, _, draws) in enumerate(samples) for frame in range(draws)]
            slots = saved[0]
            slots = slots.index_select(0, index_to_device(indices, slots.device))
            optimized_kv = [cache.index_select(0, slots) for cache in graph.kv]
    except (RuntimeError, TypeError, ValueError, AttributeError):
        graphs[rows] = None
        logger.exception("[talker-fused-batch] capture or replay failed rows=%d", rows)
        if graph is not None and saved is not None:
            graph.restore_kv(saved)
        return baseline()

    if saved is not None:
        graph.restore_kv(saved)
    if guarded:
        # Host state advances on commit. The baseline reuses the reserved KV.
        logger.info_once("[talker-fused-batch] numeric fallback rows=%d", rows)
        return baseline()
    if saved is not None:
        result = baseline()
        if check_shadow(talker, result, samples, graph, slots, optimized_kv):
            graph.qualified = True
            _log_graph_memory(graphs)
        else:
            graphs[rows] = None
        return result
    result = commit_batch(talker, requests, graph.hidden_frames, graph.packed, packed, samples)
    runner._kstep_ran_last = True
    logger.info_once("[talker-fused-batch] active replay rows=%d frames=%d", rows, WIDTH)
    return result
