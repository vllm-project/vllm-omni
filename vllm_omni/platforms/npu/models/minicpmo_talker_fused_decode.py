# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in one-request Talker graph for Model Runner V2."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import torch
import torch_npu  # noqa: F401 -- registers torch.npu on Ascend
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor
from vllm.logger import init_logger
from vllm_ascend.attention.attention_v1 import AscendAttentionState

from vllm_omni.model_executor.models.minicpmo_4_5.config import has_colocated_npu_duplex_placement
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
    HISTORY_WINDOW,
    _codec_int_param,
    _native_duplex_output_metadata,
    _request_key,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.platforms.npu.attention import static_shape_decode
from vllm_omni.platforms.npu.attention.static_shape_backend import OmniStaticShapeAttentionBackendImpl
from vllm_omni.platforms.npu.models.minicpmo_talker_context import (
    SHORT_CONTEXT,
    hybrid_enabled,
    scheduled_length,
    split_turn_enabled,
)
from vllm_omni.platforms.npu.worker.talker_fused_sampling import make_device_sampler

logger = init_logger(__name__)
WIDTH = 16
CAPACITY = SHORT_CONTEXT


@dataclass
class LiveRequest:
    info: dict
    request_id: str
    state: dict
    sampler: dict


@dataclass
class LiveStep(LiveRequest):
    embeds: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    lengths: torch.Tensor
    blocks: torch.Tensor
    metadata: dict


def _supported_fused_params(params, eos: int) -> bool:
    if not isinstance(params, tuple) or len(params) != 11:
        return False
    (
        stop_ids,
        eos_id,
        min_stop_ids,
        temp,
        top_k,
        top_p,
        min_p,
        penalty,
        freq_penalty,
        pres_penalty,
        ignore_eos,
    ) = params
    if (
        stop_ids != (eos,)
        or eos_id != eos
        or min_stop_ids not in ((), (eos,))
        or temp <= 0.0
        or min_p != 0.0
        or penalty < 1.0
        or freq_penalty != 0.0
        or pres_penalty != 0.0
        or ignore_eos is not False
    ):
        return False
    return (top_k == 100 and 0.0 < top_p < 1.0) or (top_k <= 0 and top_p == 1.0)


def prepare_request(talker, info, row, *, runner=None):
    if not isinstance(info, dict) or info.get("_omni_is_prefill"):
        return None
    if info.get("native_duplex"):
        if (
            runner is None
            or runner.vllm_config.model_config.enforce_eager
            or not has_colocated_npu_duplex_placement(getattr(runner.vllm_config, "additional_config", None) or {})
        ):
            return None
        talker._flush_deferred_cleanup()
    request_id = _request_key(info, row)
    state = talker._request_audio_states.get(request_id)
    sampler = getattr(talker, "_request_host_codec_states", {}).get(request_id)
    if not state or not sampler or not sampler.get("history"):
        logger.info_once("[talker-fused-decode] host sampling history unavailable at step entry")
        return None
    eos = talker._codec_eos_id
    if (
        state.get("finished")
        or state.get("turn_end_drain")
        or state.get("codec_repetition_detection")
        or sampler.get("finished")
        or sampler["step"] != state["step"]
        or not _supported_fused_params(sampler.get("params"), eos)
    ):
        logger.info_once(
            "[talker-fused-decode] request gate: model_step=%s sampler_step=%s settings=%s",
            state.get("step"),
            sampler.get("step"),
            sampler.get("params"),
        )
        return None
    if info.get("_omni_finished") or request_id in talker._deferred_cleanup_ids:
        return None
    return LiveRequest(info, request_id, state, sampler)


def prepare_step(runner, talker, batch_desc, model_inputs, batch):
    if (
        batch.num_reqs != 1
        or batch_desc.num_reqs != 1
        or batch_desc.num_tokens != WIDTH
        or batch.has_prefill
        or runner.use_aux_hidden_state_outputs
        or model_inputs.get("intermediate_tensors") is not None
    ):
        return None
    infos = model_inputs.get("model_intermediate_buffer", ())
    if len(infos) != 1:
        return None
    live = prepare_request(talker, infos[0], 0, runner=runner)
    if live is None:
        return None
    metadata = runner.model_state.attn_metadata
    if not isinstance(metadata, dict) or not metadata:
        return None
    first = next(iter(metadata.values()))
    if not hasattr(first, "seq_lens_device"):
        logger.info_once("[talker-fused-decode] static length tensor unavailable")
        return None
    if not all(
        getattr(m, "seq_lens_device", None) is first.seq_lens_device
        and m.block_tables is first.block_tables
        and m.slot_mapping is first.slot_mapping
        for m in metadata.values()
    ):
        logger.info_once("[talker-fused-decode] layer metadata uses multiple cache groups")
        return None
    blocks, slots, lengths = first.block_tables, first.slot_mapping, first.seq_lens_device
    block_size = runner.vllm_config.cache_config.block_size
    if (
        blocks.shape[0] != 1
        or blocks.shape[1] * block_size < CAPACITY
        or slots.ndim != 1
        or slots.numel() < WIDTH
        or lengths.numel() != 1
    ):
        logger.info_once(
            "[talker-fused-decode] metadata gate: blocks=%s slots=%s lengths=%s",
            blocks.shape,
            slots.shape,
            lengths.shape,
        )
        return None
    embeds, positions = model_inputs.get("inputs_embeds"), model_inputs.get("positions")
    if embeds is None or positions is None or positions.ndim != 1 or embeds.dtype != torch.bfloat16:
        return None
    return LiveStep(
        live.info, live.request_id, live.state, live.sampler, embeds, positions, slots, lengths, blocks, metadata
    )


def sampling_inputs(talker, live):
    history = live.sampler["history"][-HISTORY_WINDOW:]
    history = [-1] * (HISTORY_WINDOW - len(history)) + history
    rng = random.Random(0)
    rng.setstate(live.sampler["generator"].getstate())
    uniforms = [rng.random() for _ in range(WIDTH)]
    window = (
        live.state["step"],
        _codec_int_param(live.state, "min_tokens", talker._codec_min_tokens),
        _codec_int_param(live.state, "max_tokens", talker._codec_max_tokens),
    )
    return history, uniforms, window


class TalkerFusedGraph:
    def __init__(self, runner, talker, live, *, capacity=CAPACITY):
        self.runner = runner
        self.capacity = capacity
        self.talker = talker
        self.eos = talker._codec_eos_id
        self.native_checks = 0
        self.native_failed = False
        device = live.embeds.device
        self.embeds = torch.empty_like(live.embeds[:1])
        self.positions = torch.empty_like(live.positions[:WIDTH])
        self.slots = torch.empty_like(live.slots[:WIDTH])
        self.lengths = torch.empty_like(live.lengths)
        block_size = runner.vllm_config.cache_config.block_size
        self.blocks = torch.empty_like(live.blocks[:, : capacity // block_size])
        self.offsets = torch.arange(1 - WIDTH, 1, dtype=self.lengths.dtype, device=device)
        self.history = torch.empty((1, HISTORY_WINDOW), dtype=torch.long, device=device)
        self.uniforms = torch.empty(WIDTH, dtype=torch.float32, device=device)
        self.window = torch.empty(3, dtype=torch.int32, device=device)
        self.frame_indices = torch.arange(WIDTH, dtype=torch.int32, device=device)
        self.active = torch.ones(1, dtype=torch.bool, device=device)
        self.bias = torch.empty(
            (1, talker._tts_config.num_attention_heads, 1, capacity), dtype=live.embeds.dtype, device=device
        )
        self.lse = torch.empty(1, dtype=live.embeds.dtype, device=device)
        sampler_cfg = getattr(live, "sampler", None)
        params = sampler_cfg.get("params") if isinstance(sampler_cfg, dict) else None
        if isinstance(params, tuple) and len(params) == 11:
            temperature, top_k, top_p, _, penalty = params[3:8]
        else:
            temperature, top_k, top_p, penalty = 0.8, 100, 0.8, 1.05
        self.params = params
        self.sampler = make_device_sampler(self.eos, temperature, top_k, top_p, penalty, device)
        self.metadata = []
        self.kv = []
        self.layer_names = tuple(live.metadata)
        no_compile_layers = runner.vllm_config.compilation_config.static_forward_context
        for name in live.metadata:
            layer = no_compile_layers.get(name)
            impl = getattr(layer, "impl", None)
            if not isinstance(impl, OmniStaticShapeAttentionBackendImpl) or not impl.supports_tnd_pse_shift:
                raise ValueError(f"Talker fused decode requires static FIA on {name}")
            for cache in (impl.key_cache, impl.value_cache):
                if cache is None or cache.ndim != 4 or not cache.is_contiguous():
                    raise ValueError(f"Talker fused decode requires contiguous paged KV on {name}")
                self.kv.append(cache.flatten(0, 1))
        first = next(iter(live.metadata.values()))
        for frame in range(WIDTH):
            metadata = copy.copy(first)
            metadata.num_actual_tokens = metadata.num_decode_tokens = 1
            metadata.num_decodes, metadata.num_prefills = 1, 0
            metadata.attn_state = AscendAttentionState.DecodeOnly
            metadata.slot_mapping = self.slots[frame : frame + 1]
            metadata.block_tables = self.blocks
            metadata.talker_fused_frame = (self.bias, self.lse, capacity)
            self.metadata.append(dict.fromkeys(live.metadata, metadata))
        self.graph = None
        self.qualified: bool | None = None
        self.native_attempts = 0
        self.desc = BatchDescriptor(num_tokens=1)

    def bind(self, live):
        self.embeds.copy_(live.embeds[:1])
        self.positions.copy_(live.positions[:WIDTH])
        self.slots.copy_(live.slots[:WIDTH])
        self.lengths.copy_(live.lengths)
        self.blocks.copy_(live.blocks[:, : self.blocks.shape[1]])
        history, uniforms, window = sampling_inputs(self.talker, live)
        self.history.copy_(torch.tensor([history], dtype=torch.long))
        self.uniforms.copy_(torch.tensor(uniforms, dtype=torch.float32))
        self.window.copy_(torch.tensor(window, dtype=torch.int32))

    def snapshot_kv(self):
        slots = self.slots.long()
        return slots, [cache.index_select(0, slots) for cache in self.kv]

    def restore_kv(self, saved):
        slots, rows = saved
        for cache, original in zip(self.kv, rows, strict=True):
            cache.index_copy_(0, slots, original)

    def forward(self, start=0, end=WIDTH, state=None):
        history, active, embeds = state if state is not None else (self.history, self.active, self.embeds)
        hidden_rows, outputs = [], []
        for frame in range(start, end):
            metadata = self.metadata[frame]
            static_shape_decode.emit_mask_refresh(
                self.bias, self.lengths + self.offsets[frame], self.bias.shape[1], self.capacity
            )
            with self.runner._forward_context(
                metadata,
                self.runner.vllm_config,
                num_tokens=1,
                num_actual_tokens=1,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=self.desc,
                skip_compiled=True,
            ):
                hidden = self.talker.tts_model(
                    input_ids=None,
                    positions=self.positions[frame : frame + 1],
                    intermediate_tensors=None,
                    inputs_embeds=embeds,
                )
            logits = self.talker.head_code[0](hidden).float()
            step = self.window[0] + self.frame_indices[frame]
            mask_eos = (step < self.window[1]).reshape(1)
            token, guard = self.sampler(logits, history, mask_eos, self.uniforms[frame : frame + 1])
            stop = ~active | (token == self.eos) | (step + 1 >= self.window[2])
            emit = ~stop
            outputs.append(torch.stack((token, emit.long(), stop.long(), (guard & active).long()), dim=-1))
            hidden_rows.append(hidden)
            history = torch.where(
                emit[:, None],
                torch.cat((history[:, 1:], token[:, None]), dim=1),
                history,
            )
            embeds = self.talker.emb_code[0](token)
            active = emit
        return torch.cat(hidden_rows), torch.cat(outputs), (history, active, embeds)

    def run(self):
        if self.graph is None:
            saved = self.snapshot_kv()
            current = torch.npu.current_stream()
            warmup = torch.npu.Stream()
            try:
                warmup.wait_stream(current)
                with torch.npu.stream(warmup):
                    self.forward()
                current.wait_stream(warmup)
                self.restore_kv(saved)
                graph = torch.npu.NPUGraph()
                midpoint = WIDTH // 2
                with torch.npu.graph(graph):
                    hidden, packed, state = self.forward(end=midpoint)
                self.midpoint_state = state
                self.second_graph = torch.npu.NPUGraph()
                with torch.npu.graph(self.second_graph):
                    self.second_hidden, self.second_packed, _ = self.forward(start=midpoint, state=state)
            finally:
                current.wait_stream(warmup)
                self.restore_kv(saved)
            self.graph, self.hidden, self.packed = graph, hidden, packed
            logger.info("[talker-fused-decode] captured %d frames, context capacity=%d", WIDTH, self.capacity)
        self.graph.replay()
        rows = self.packed.cpu().tolist()
        if rows[-1][2] or any(row[3] for row in rows):
            logger.info_once("[talker-fused-decode] first half early exit")
            hidden_rows = self.hidden[-1:].expand(WIDTH // 2, -1)
            return torch.cat((self.hidden, hidden_rows)), rows + [[self.eos, 0, 1, 0]] * (WIDTH // 2)
        self.second_graph.replay()
        return torch.cat((self.hidden, self.second_hidden)), rows + self.second_packed.cpu().tolist()


def summarize(packed):
    codes = [token for token, emit, _, _ in packed if emit]
    stops = [bool(stop) for _, _, stop, _ in packed]
    guard = any(flag for _, _, _, flag in packed)
    draws = len(codes) + int(any(stops))
    return codes, stops, guard, draws


def commit_request(talker, live, packed, codes, finished, draws):
    state, sampler = live.state, live.sampler
    for _ in range(draws):
        sampler["generator"].random()
    sampler["step"] += draws
    sampler["finished"] = finished
    sampler["history"].extend(codes)
    del sampler["history"][:-HISTORY_WINDOW]
    state["step"] = sampler["step"]
    state["finished"] = finished
    full_ids = state.get("codec_full_ids")
    if isinstance(full_ids, list):
        full_ids.extend(token for token, _, _, _ in packed[:draws])
    delta = torch.tensor(codes, dtype=torch.long).reshape(-1, 1)
    if codes:
        state["last_code"] = codes[-1]
        ids = talker._host_sample_device_ids
        state["_kstep_last_code"] = ids.narrow(0, codes[-1], 1)
        talker._request_codec_history.setdefault(live.request_id, []).extend(codes)
        prior_codes = state.get("codes")
        if not isinstance(prior_codes, torch.Tensor):
            prior_codes = delta.new_empty(0)
        state["codes"] = torch.cat((prior_codes.reshape(-1), delta.reshape(-1)))[-HISTORY_WINDOW:]
    live.info["audio_state"] = state
    token = packed[draws - 1][0]
    live.info["audio_codes"] = {
        "current": talker._host_sample_device_ids.narrow(0, token, 1),
        "accumulated": state["codes"],
    }
    return delta


def commit(talker, live, hidden, packed, codes, stops, draws):
    delta = commit_request(talker, live, packed, codes, stops[-1], draws)
    row_continue, row_stop, flag_false, flag_true, _ = talker._step_constants(hidden)
    talker.set_batch_stop_logits(torch.stack([row_stop if stop else row_continue for stop in stops]))
    return OmniOutput(
        text_hidden_states=hidden.clone(),
        multimodal_outputs={
            "codes": {"audio": [delta]},
            "meta": {
                "finished": [flag_true if stops[-1] else flag_false],
                "codec_frame_valid": [torch.ones(len(codes), dtype=torch.bool)],
            },
        },
    )


def check_shadow(talker, result, live, packed, kv, shadow_slots, graph):
    output = result.multimodal_outputs
    expected = output["codes"]["audio"][0].reshape(-1).tolist()
    codes, stops, guard, draws = summarize(packed)
    actual_stops = talker.batch_stop_logits.argmax(dim=-1).bool().cpu().tolist()
    last_finished = bool(output["meta"]["finished"][0].item())
    stop_match = stops == actual_stops and stops[-1] == last_finished
    # The wide loop speculatively writes all reserved rows. Compare the
    # prefix that scheduler can commit, including the query producing EOS.
    actual_kv = [cache.index_select(0, shadow_slots)[:draws] for cache in graph.kv]
    kv_max = torch.stack([(a - b[:draws]).abs().amax() for a, b in zip(actual_kv, kv, strict=True)])
    max_error = float(kv_max.max().item())
    logger.info(
        "[talker-fused-decode] shadow codes=%d match=%s stop_match=%s guard=%s kv_max_abs=%.6g req=%s",
        len(codes),
        codes == expected,
        stop_match,
        guard,
        max_error,
        live.request_id,
    )
    return codes == expected and stop_match and max_error == 0.0


def run_fused_step(runner, batch_desc, model_inputs, batch, run_model):
    def baseline():
        return runner._run_kstep_frames(model_inputs, batch, run_model=run_model)

    length = None
    if getattr(runner, "_talker_fused_disabled", False):
        return baseline()
    model_len = runner.model_config.max_model_len
    hybrid = hybrid_enabled(runner)
    if model_len != CAPACITY and not hybrid:
        return baseline()
    if hybrid and batch.num_reqs == 1:
        length = scheduled_length(batch, 1, WIDTH)
        if length is None or length > CAPACITY:
            return baseline()
    talker = getattr(runner.model, "talker", runner.model)
    live = prepare_step(runner, talker, batch_desc, model_inputs, batch)
    if live is None:
        return baseline()

    native = live.info.get("native_duplex") is True
    capacity = CAPACITY
    lengths = getattr(batch, "seq_lens_np", None)
    if lengths is not None and len(lengths) >= 1 and runner.vllm_config.cache_config.block_size == 128:
        length = int(lengths[0])
        if WIDTH <= length <= 256:
            capacity = 128 if length <= 128 and not split_turn_enabled(runner) else 256
    graphs = getattr(runner, "_talker_fused_graphs", None)
    if graphs is None:
        graphs = runner._talker_fused_graphs = {}
    graph = graphs.get(capacity)
    if graph is None:
        try:
            graph = graphs[capacity] = TalkerFusedGraph(runner, talker, live, capacity=capacity)
        except ValueError:
            runner._talker_fused_disabled = True
            graphs.clear()
            logger.exception("[talker-fused-decode] graph setup declined")
            return baseline()
    if graph.qualified is False and not native:
        return baseline()
    native_checks = getattr(graph, "native_checks", 0)
    if native and getattr(graph, "native_failed", False):
        return baseline()
    if native:
        shadow = native_checks < 2
        if shadow and graph.native_attempts >= 16:
            return baseline()
    else:
        shadow = graph.qualified is None
    live_sampler = getattr(live, "sampler", None)
    live_params = live_sampler.get("params") if isinstance(live_sampler, dict) else None
    graph_params = getattr(graph, "params", None)
    if tuple(live.metadata) != graph.layer_names or (
        live_params is not None and isinstance(graph_params, tuple) and live_params != graph_params
    ):
        return baseline()
    if native and shadow:
        graph.native_attempts += 1
        logger.info_once("[talker-native-shadow] eligible 16-frame duplex decode reached")
    graph.bind(live)
    # Native guard and replay failures must undo speculative KV writes before fallback.
    saved = graph.snapshot_kv() if shadow or native else None
    try:
        hidden, packed = graph.run()
        codes, stops, guard, draws = summarize(packed)
        if shadow:
            assert saved is not None
            slots = saved[0]
            shadow_kv = [cache.index_select(0, slots) for cache in graph.kv]
    except (RuntimeError, TypeError, AttributeError):
        runner._talker_fused_disabled = True
        graphs.clear()
        logger.exception("[talker-fused-decode] capture or replay failed")
        if saved is not None:
            graph.restore_kv(saved)
        return baseline()
    if not shadow:
        if guard:
            logger.info("[talker-fused-decode] numeric fallback req=%s", live.request_id)
            if native:
                assert saved is not None
                graph.restore_kv(saved)
            return baseline()
        metadata = _native_duplex_output_metadata([live.info]) if native else None
        result = commit(talker, live, hidden, packed, codes, stops, draws)
        if metadata is not None:
            result.multimodal_outputs["meta"].update(metadata)
            logger.debug("[talker-native-fused] committed ordinary step: codes=%d capacity=%d", len(codes), capacity)
        runner._kstep_ran_last = True
        return result
    graph.restore_kv(saved)
    result = baseline()
    ok = check_shadow(talker, result, live, packed, shadow_kv, slots, graph)
    if native:
        logger.debug("[talker-native-shadow] parity=%s guard=%s capacity=%d", ok, guard, capacity)
        if not guard:
            if ok:
                graph.native_checks = native_checks + 1
            else:
                graph.native_failed = True
        return result
    if not guard:
        graph.qualified = ok
        if not ok:
            logger.warning("[talker-fused-decode] graph qualification failed")
    return result
