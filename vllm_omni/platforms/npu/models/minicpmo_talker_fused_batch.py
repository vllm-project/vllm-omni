# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One Ascend graph for a short-context multi-request Talker K-step."""

from collections.abc import Mapping

import torch
from vllm.logger import init_logger

from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import HISTORY_WINDOW
from vllm_omni.model_executor.models.output_templates import OmniOutput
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
from vllm_omni.platforms.npu.worker.talker_fused_sampling import make_device_sampler
from vllm_omni.utils.device_copy import index_to_device

logger = init_logger(__name__)


class BatchedTalkerGraph(CompactGraph):
    def __init__(self, runner, talker, first, metadata, embeds, positions, rows, params):
        super().__init__(runner, talker, first, metadata, embeds, positions, rows, CAPACITY, rows * WIDTH)
        self.initial_embed = torch.empty_like(self.embed)
        self.step_positions = self.positions.new_empty((WIDTH, rows))
        self.step_slots = self.slots.new_empty((WIDTH, rows))
        self.history = self.slots.new_empty((rows, HISTORY_WINDOW), dtype=torch.long)
        self.uniforms = embeds.new_empty((WIDTH, rows), dtype=torch.float32)
        self.window = self.lengths.new_empty((3, rows))
        self.active = self.slots.new_ones((rows,), dtype=torch.bool)
        # Keep inputs and outputs outside the pool shared by the batch sizes.
        self.packed = self.slots.new_empty((WIDTH, rows, 4), dtype=torch.long)
        self.hidden_frames = embeds.new_empty((WIDTH, rows, embeds.shape[-1]))
        self.eos = talker._codec_eos_id
        self.params = params
        temperature, top_k, top_p, _, penalty = params[3:8]
        self.sample = make_device_sampler(self.eos, temperature, top_k, top_p, penalty, embeds.device)
        self.qualified = False
        self.qualified_rows: set[int] = set()
        self.rejected_rows: set[int] = set()

    def bind_step(self, first, embeds, positions, requests):
        active_rows = len(requests)
        self.prepare_step(first, WIDTH, active_rows)
        end = active_rows * WIDTH
        self.initial_embed[:active_rows].copy_(embeds[:end:WIDTH])
        self.step_positions[:, :active_rows].copy_(positions[:end].view(active_rows, WIDTH).t())
        self.step_slots[:, :active_rows].copy_(first.slot_mapping[:end].view(active_rows, WIDTH).t())
        self.active[:active_rows].fill_(True)
        history, uniforms, window = zip(*(sampling_inputs(self.model, live) for live in requests), strict=True)
        for target, values in (
            (self.history[:active_rows], history),
            (self.uniforms[:, :active_rows], tuple(zip(*uniforms, strict=True))),
            (self.window[:, :active_rows], tuple(zip(*window, strict=True))),
        ):
            target.copy_(torch.tensor(values, dtype=target.dtype, pin_memory=True), non_blocking=True)
        if active_rows < self.rows:
            self.initial_embed[active_rows:].zero_()
            self.step_positions[:, active_rows:].zero_()
            self.step_slots[:, active_rows:].fill_(-1)
            self.first_length[active_rows:].fill_(1)
            self.active[active_rows:].fill_(False)
            self.history[active_rows:].zero_()
            self.uniforms[:, active_rows:].fill_(0.5)
            self.window[:, active_rows:].zero_()

    def snapshot_kv(self, active_rows: int | None = None):
        count = self.rows if active_rows is None else active_rows
        slots = self.step_slots[:, :count].t().reshape(-1).long()
        return slots, [cache.index_select(0, slots) for cache in self.kv]

    def restore_kv(self, saved):
        slots, originals = saved
        for cache, original in zip(self.kv, originals, strict=True):
            cache.index_copy_(0, slots, original)

    def forward_step(self):
        embeds, history, active = self.initial_embed, self.history, self.active
        step_start, min_tokens, max_tokens = self.window.unbind()
        for frame in range(WIDTH):
            if self.rows > 8:
                torch.add(self.projection_lane_bases, frame, out=self.projection_lanes)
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
            if frame + 1 < WIDTH:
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
        logger.info("[talker-fused-batch] captured rows=%d frames=%d capacity=%d", self.rows, WIDTH, self.capacity)


def commit_batch(talker, requests, hidden_frames, packed_device, packed, samples):
    rows = len(requests)
    hidden = hidden_frames.transpose(0, 1).reshape(rows * WIDTH, -1)
    row_continue, row_stop, flag_false, flag_true, _ = talker._step_constants(hidden)
    stop_mask = packed_device[:, :, 2].t().reshape(-1, 1).bool()
    talker.set_batch_stop_logits(torch.where(stop_mask, row_stop, row_continue))
    deltas, finished, valids = [], [], []
    for live, frames, (codes, stops, _, draws) in zip(requests, packed, samples, strict=True):
        deltas.append(commit_request(talker, live, frames, codes, stops[-1], draws))
        finished.append(flag_true if stops[-1] else flag_false)
        valids.append(torch.ones(len(codes), dtype=torch.bool))
    return OmniOutput(
        text_hidden_states=hidden,
        multimodal_outputs={
            "codes": {"audio": deltas},
            "meta": {"finished": finished, "codec_frame_valid": valids},
        },
    )


def check_shadow(talker, reference, samples, graph, slots, optimized_kv, *, untouched_ok: bool = True):
    output = reference.multimodal_outputs
    rows = len(samples)
    expected_codes = [delta.reshape(-1).tolist() for delta in output["codes"]["audio"]]
    expected_finished = [bool(flag.item()) for flag in output["meta"]["finished"]]
    expected_stops = talker.batch_stop_logits.argmax(dim=-1).bool().cpu().reshape(rows, WIDTH).tolist()
    codes_ok = [codes for codes, _, _, _ in samples] == expected_codes
    stops_ok = [stops for _, stops, _, _ in samples] == expected_stops
    stops_ok &= [stops[-1] for _, stops, _, _ in samples] == expected_finished
    kv_matches = [
        cache.index_select(0, slots).eq(value).all() for cache, value in zip(graph.kv, optimized_kv, strict=True)
    ]
    kv_ok = bool(torch.stack(kv_matches).all().item()) and untouched_ok
    checks = {"codec": codes_ok, "stops": stops_ok, "kv": kv_ok}
    failed = [name for name, matched in checks.items() if not matched]
    if failed:
        if rows != graph.rows:
            logger.warning(
                "[talker-fused-batch] padded qualification failed rows=%d bucket=%d mismatch=%s; "
                "disabling padded fused replay for this active width",
                rows,
                graph.rows,
                ",".join(failed),
            )
        else:
            logger.warning(
                "[talker-fused-batch] qualification failed rows=%d mismatch=%s; "
                "disabling fused replay for this batch size",
                rows,
                ",".join(failed),
            )
        return False
    if rows != graph.rows:
        logger.info(
            "[talker-fused-batch] padded qualification rows=%d bucket=%d codec=%s stops=%s kv=%s",
            rows,
            graph.rows,
            codes_ok,
            stops_ok,
            kv_ok,
        )
    else:
        logger.info(
            "[talker-fused-batch] qualification rows=%d codec=%s stops=%s kv=%s", rows, codes_ok, stops_ok, kv_ok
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


def _width_qualified(graph, rows: int) -> bool:
    if not graph.qualified:
        return False
    graph_rows = getattr(graph, "rows", None)
    if not isinstance(graph_rows, int) or rows == graph_rows:
        return True
    qualified_rows = getattr(graph, "qualified_rows", None)
    return isinstance(qualified_rows, set) and rows in qualified_rows


def _resolve_bucket_rows(runner, rows: int) -> int | None:
    options = getattr(runner.vllm_config, "additional_config", None)
    if not isinstance(options, Mapping):
        return rows
    buckets = options.get("fused_batch_buckets")
    if not isinstance(buckets, (list, tuple)) or not buckets:
        return rows
    valid = sorted({int(b) for b in buckets if isinstance(b, int) and not isinstance(b, bool) and 2 <= b <= 16})
    return next((b for b in valid if b >= rows), None)


def run_fused_batch_step(runner, batch_desc, model_inputs, batch, run_model):
    def baseline():
        return runner._run_kstep_frames(model_inputs, batch, run_model=run_model)

    rows = batch.num_reqs
    bucket_rows = _resolve_bucket_rows(runner, rows)
    if bucket_rows is None:
        return baseline()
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
    if graphs is not None and bucket_rows in graphs:
        graph = graphs[bucket_rows]
        if graph is None:
            return baseline()
        rejected_rows = getattr(graph, "rejected_rows", None)
        if isinstance(rejected_rows, set) and rows in rejected_rows:
            return baseline()
    if (graph is None or not graph.qualified) and rows != bucket_rows:
        # Capture and initial exact-width shadow qualification require exact bucket width.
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
    first_sampler = getattr(requests[0], "sampler", None)
    batch_params = first_sampler.get("params") if isinstance(first_sampler, dict) else None
    if batch_params is not None:
        if any(
            not isinstance(getattr(live, "sampler", None), dict) or live.sampler.get("params") != batch_params
            for live in requests[1:]
        ):
            return baseline()
        if graph is not None and getattr(graph, "params", batch_params) != batch_params:
            return baseline()

    saved = None
    sentinel_slot: int | None = None
    sentinel_before: list[torch.Tensor] | None = None
    untouched_ok = True
    try:
        if graphs is None:
            graphs = runner._talker_fused_batch_graphs = {}
            runner._talker_fused_batch_warmup = torch.npu.Stream()
            runner._talker_fused_batch_capture_stream = torch.npu.Stream()
            runner._talker_fused_batch_pool = torch.npu.graph_pool_handle()
        if graph is None:
            graph = BatchedTalkerGraph(runner, talker, first, metadata, embeds, positions, bucket_rows, batch_params)
            graphs[bucket_rows] = graph
        graph.bind_step(first, embeds, positions, requests)
        if not _width_qualified(graph, rows):
            saved = graph.snapshot_kv(rows)
            if rows < bucket_rows and graph.kv:
                candidate_slot = graph.kv[0].shape[0] - 1
                if not bool((saved[0] == candidate_slot).any().item()):
                    sentinel_slot = candidate_slot
                    sentinel_before = [cache[sentinel_slot].clone() for cache in graph.kv]
            if graph.graph is None:
                graph.capture(saved)
        assert graph.graph is not None
        graph.graph.replay()
        packed = graph.packed[:, :rows].cpu().transpose(0, 1).tolist()
        samples = [summarize(frames) for frames in packed]
        guarded = any(guard for _, _, guard, _ in samples)
        if saved is not None and not guarded:
            # The scheduler keeps each prefix through its first stop query.
            indices = [row * WIDTH + frame for row, (_, _, _, draws) in enumerate(samples) for frame in range(draws)]
            slots = saved[0]
            slots = slots.index_select(0, index_to_device(indices, slots.device))
            optimized_kv = [cache.index_select(0, slots) for cache in graph.kv]
            if sentinel_slot is not None and sentinel_before is not None:
                untouched_matches = [
                    cache[sentinel_slot].eq(before).all()
                    for cache, before in zip(graph.kv, sentinel_before, strict=True)
                ]
                untouched_ok = bool(torch.stack(untouched_matches).all().item())
    except (RuntimeError, TypeError, ValueError, AttributeError):
        if rows != bucket_rows and graph is not None and hasattr(graph, "rejected_rows"):
            graph.rejected_rows.add(rows)
        else:
            graphs[bucket_rows] = None
        logger.exception("[talker-fused-batch] capture or replay failed rows=%d bucket=%d", rows, bucket_rows)
        if graph is not None and saved is not None:
            graph.restore_kv(saved)
            if sentinel_slot is not None and sentinel_before is not None:
                for cache, before in zip(graph.kv, sentinel_before, strict=True):
                    cache[sentinel_slot].copy_(before)
        return baseline()

    if saved is not None:
        graph.restore_kv(saved)
        if sentinel_slot is not None and sentinel_before is not None and not untouched_ok:
            for cache, before in zip(graph.kv, sentinel_before, strict=True):
                cache[sentinel_slot].copy_(before)
    if guarded:
        # Host state advances on commit. The baseline reuses the reserved KV.
        logger.info_once("[talker-fused-batch] numeric fallback rows=%d", rows)
        return baseline()
    if saved is not None:
        result = baseline()
        if check_shadow(talker, result, samples, graph, slots, optimized_kv, untouched_ok=untouched_ok):
            if rows == bucket_rows:
                graph.qualified = True
                if hasattr(graph, "qualified_rows"):
                    graph.qualified_rows.add(rows)
                _log_graph_memory(graphs)
            elif hasattr(graph, "qualified_rows"):
                graph.qualified_rows.add(rows)
        elif rows == bucket_rows:
            graphs[bucket_rows] = None
        elif hasattr(graph, "rejected_rows"):
            graph.rejected_rows.add(rows)
        return result
    hidden_frames = graph.hidden_frames if rows == bucket_rows else graph.hidden_frames[:, :rows]
    packed_device = graph.packed if rows == bucket_rows else graph.packed[:, :rows]
    result = commit_batch(talker, requests, hidden_frames, packed_device, packed, samples)
    runner._kstep_ran_last = True
    logger.info_once("[talker-fused-batch] active replay rows=%d bucket=%d frames=%d", rows, bucket_rows, WIDTH)
    return result
