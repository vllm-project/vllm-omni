# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reuse the MiniCPM-o transport and reserve exactly one unsliced grid per frame."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import replace
from io import BytesIO

import pybase64
from pydantic import ValidationError
from vllm.logger import init_logger
from vllm.multimodal.image import open_image

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan, DuplexFence, DuplexOutputAction, DuplexOutputDecision
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError, reject_changed_runtime_value
from vllm_omni.model_executor.common.audio.pcm import PCM_F32LE_BYTES_PER_SAMPLE, decode_pcm_f32le_base64
from vllm_omni.model_executor.common.duplex.payload import payload_audio, payload_sample_count
from vllm_omni.model_executor.common.request_outputs import first_completion
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.epd import (
    ENCODER_LOOKAHEAD_CONFIG_KEY,
    validate_split_encoders_config,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.input import MiniCPMO45PcmAppendBuffer
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import (
    MiniCPMO45DuplexPlugin,
    _duplex_frames,
    build_duplex_data_plane_prompt,
    duplex_first_append_unit_count,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import APPEND_TEXT_TOKEN_IDS_KEY, MiniCPMO45DuplexPolicy
from vllm_omni.protocol.duplex import base64_decoded_size

from .config import OPTIONS_KEY, DuplexOptions
from .data_plane import MiniCPMO55DataPlane
from .geometry import frame_grid, vision_embedding_count
from .tools import CONTEXT, EVENTS, TOOLS, ToolProtocol, tool_definitions

logger = init_logger(__name__)

_AUDIO_UNIT_SAMPLES = 16000
_EPD_AUDIO_CACHE_BUCKETS = (250, 500, 750, 900, *range(950, 1401, 50))
_DEFAULT_DUPLEX_STAGE_MEMORY = {"llm": 0.91, "tts": 0.25, "code2wav": 0.58}
_EPD_STAGE_MEMORY = {"llm": 0.94, "tts": 0.15, "code2wav": 0.40}
_DEFAULT_DUPLEX_MAX_BATCHED_TOKENS = 8192
_EPD_MAX_BATCHED_TOKENS = 2048
_DEFAULT_DUPLEX_MAX_MODEL_LEN = 98304
_EPD_MAX_MODEL_LEN = 32768
_EPD_MAX_PREFILL_ADMISSIONS = 2


def _mark_explicit_field(config: object, field_name: str) -> None:
    explicit = getattr(config, "_omni_explicit_fields", None)
    if isinstance(explicit, frozenset) and field_name not in explicit:
        object.__setattr__(config, "_omni_explicit_fields", explicit | {field_name})


def vision_slots(grid: tuple[int, int]) -> int:
    return vision_embedding_count(grid) + 2


def _grid_from_frame(frame: str) -> tuple[int, int]:
    with open_image(BytesIO(pybase64.b64decode(frame, validate=True))) as image:
        return frame_grid(*image.size)


def _parse_options(config: DuplexSessionConfig, defaults: Mapping[str, object]) -> DuplexOptions:
    if config.extra_body.get("realtime_tools") and (
        config.initial_user_text or config.extra_body.get("duplex_initial_user_text")
    ):
        raise DuplexRuntimeConfigError("MiniCPM-o 5.5 tools do not support initial_user_text")
    if config.extra_body.get("sliding_window_mode", "off") != "off":
        raise DuplexRuntimeConfigError(
            "MiniCPM-o 5.5 hybrid attention requires sliding_window_mode=off",
            code="unsupported_sliding_window",
        )
    values = dict(defaults)
    if config.max_tokens is not None:
        values["max_new_speak_tokens_per_chunk"] = config.max_tokens
    elif config.extra_body.get("realtime_tools"):
        values["max_new_speak_tokens_per_chunk"] = 24
    else:
        values.pop("max_new_speak_tokens_per_chunk", None)
    values.update({k: v for k, v in config.extra_body.items() if k in DuplexOptions.model_fields})
    for key in ("temperature", "top_k", "top_p"):
        value = getattr(config, key)
        if value is not None:
            values[key] = value
        elif key not in config.extra_body:
            values.pop(key, None)
    if config.extra_body.get("realtime_tools"):
        values.setdefault("temperature", 0.0)
    try:
        return DuplexOptions.model_validate(values)
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        raise DuplexRuntimeConfigError(f"{error['loc'][0]}: {error['msg']}") from exc


def _apply_options(runtime: dict, opts: DuplexOptions) -> dict:
    runtime[OPTIONS_KEY] = opts.model_dump()
    runtime["duplex_window_config"]["sliding_window_mode"] = "off"
    runtime.pop("duplex_boundary_token_ids", None)
    runtime.setdefault("duplex_stage_max_tokens", {})["0"] = opts.max_new_speak_tokens_per_chunk
    sampling = runtime.setdefault("duplex_stage_sampling_params", {}).setdefault("0", {})
    sampling.update(opts.model_dump(include={"temperature", "top_k", "top_p", "repetition_penalty"}))
    if TOOLS in runtime:
        runtime["duplex_stage_max_tokens"]["0"] += max(opts.listening_budget, opts.speaking_budget) + 5
    return runtime


class _MiniCPMO55PcmAppendBuffer(MiniCPMO45PcmAppendBuffer):
    _align_buffered_frames = True

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int):
        reservation = super().prepare_commit(operation_id=operation_id, chunk_period_ms=chunk_period_ms)
        payload = reservation.payload
        if payload and payload.get("audio"):
            size = reservation.byte_count - self.joint_frame_bytes(payload.get("video_frames"))
            unit = _AUDIO_UNIT_SAMPLES * PCM_F32LE_BYTES_PER_SAMPLE
            payload["unit_pcm_bytes"] = [min(unit, size - i) for i in range(0, size, unit)]
        return reservation

    def retained_audio_prefix(
        self, retained: dict[str, object], terminal: dict[str, object], *, has_prefixes: bool
    ) -> dict[str, object] | None:
        if retained.get("audio") and (
            has_prefixes or (terminal.get("audio") and (retained.get("video_frames") or terminal.get("video_frames")))
        ):
            return {**retained, "minicpmo_frame_prefix": True}
        return None

    def prepare_commit_prefix(self, *, operation_id: str, chunk_period_ms: int):
        prefix = super().prepare_commit_prefix(operation_id=operation_id, chunk_period_ms=chunk_period_ms)
        if prefix is not None or self._vision_queue or not self._frame_queue:
            return prefix
        unit_bytes = (self._sample_rate_hz or 16000) * chunk_period_ms // 1000 * PCM_F32LE_BYTES_PER_SAMPLE
        if len(self._buffer) > unit_bytes:
            prefix = self.prepare_backlog(operation_id=operation_id, chunk_period_ms=chunk_period_ms)
            if prefix is not None and prefix.payload is not None:
                prefix.payload["minicpmo_frame_prefix"] = True
            return prefix
        return None


class MiniCPMO55DuplexPlugin(MiniCPMO45DuplexPlugin):
    plugin_id = "minicpmo55"
    default_prompt_names = ("ref_audio_en.wav", "ref_audio_zh.wav")
    private_runtime_config_keys = MiniCPMO45DuplexPlugin.private_runtime_config_keys | {
        OPTIONS_KEY,
        TOOLS,
        EVENTS,
        CONTEXT,
    }

    def __init__(self, encode_audio):
        super().__init__(encode_audio)
        self.data_plane = MiniCPMO55DataPlane(encode_audio)
        self.protocol = None

    def create_session_state(self):
        return replace(super().create_session_state(), audio_buffer=_MiniCPMO55PcmAppendBuffer())

    def interruption_payload(self) -> dict[str, object] | None:
        return None

    def capabilities(self, *, max_sessions: int):
        return replace(
            super().capabilities(max_sessions=max_sessions),
            optional_input_modalities=frozenset({"audio", "video"}),
            supports_action_capture=False,
            tool_mode="declared",
            max_tools=None,
            function_call_output_continuation="next_observation",
            supports_chat_completions=False,
        )

    def action_capture_stage_ids(self) -> frozenset[int]:
        return frozenset()

    def configure_resolved_stages(self, stages, *, local_full_pipeline: bool) -> None:
        thinker = next((stage for stage in stages if stage.model_stage == "llm"), None)
        if thinker is None:
            return
        extra = dict(thinker.runtime_config.additional_config or {})
        split_encoders, lookahead = validate_split_encoders_config(extra)
        if not split_encoders:
            return
        if (
            thinker.parallel_config.tensor_parallel_size != 1
            or thinker.parallel_config.pipeline_parallel_size != 1
            or thinker.parallel_config.data_parallel_size != 1
            or thinker.runtime_config.num_replicas != 1
        ):
            raise ValueError("MiniCPM-o 5.5 split encoding requires a single-replica TP=1 Thinker")
        early = extra.get("minicpmo_duplex_early_cpu_preprocessing") is True
        async_scheduling = bool(thinker.scheduler_config.async_scheduling)
        if lookahead is True:
            if async_scheduling:
                raise ValueError("MiniCPM-o encoder lookahead requires synchronous scheduling")
            if not early:
                raise ValueError("MiniCPM-o encoder lookahead requires minicpmo_duplex_early_cpu_preprocessing")
        elif lookahead is None:
            extra[ENCODER_LOOKAHEAD_CONFIG_KEY] = early and not async_scheduling
        overridden = getattr(thinker, "cli_overridden_fields", frozenset())
        if (thinker.runtime_config.devices or "").strip() == "0" and "devices" not in overridden:
            thinker.runtime_config.devices = None
        if (
            extra.get("minicpmo_duplex_max_prefill_admissions", 1) == 1
            and "additional_config.minicpmo_duplex_max_prefill_admissions" not in overridden
        ):
            extra["minicpmo_duplex_max_prefill_admissions"] = _EPD_MAX_PREFILL_ADMISSIONS
        thinker.runtime_config.additional_config = extra
        hf_overrides = dict(thinker.model_config.hf_overrides or {})
        hf_overrides.setdefault("duplex_audio_encoder_cuda_graph_cache_buckets", list(_EPD_AUDIO_CACHE_BUCKETS))
        thinker.model_config.hf_overrides = hf_overrides
        sched = thinker.scheduler_config
        if (
            sched.max_num_batched_tokens == _DEFAULT_DUPLEX_MAX_BATCHED_TOKENS
            and "max_num_batched_tokens" not in overridden
            and (sched.max_num_seqs or 0) <= _EPD_MAX_BATCHED_TOKENS
        ):
            sched.max_num_batched_tokens = _EPD_MAX_BATCHED_TOKENS
            sched.max_num_encoder_input_tokens = _EPD_MAX_BATCHED_TOKENS
            sched.encoder_cache_size = _EPD_MAX_BATCHED_TOKENS
            _mark_explicit_field(sched, "max_num_batched_tokens")
        if sched.max_model_len == _DEFAULT_DUPLEX_MAX_MODEL_LEN and "max_model_len" not in overridden:
            sched.max_model_len = _EPD_MAX_MODEL_LEN
            _mark_explicit_field(sched, "max_model_len")
        for stage in stages:
            role = stage.model_stage
            if role not in _EPD_STAGE_MEMORY:
                continue
            if role != "llm" and (not local_full_pipeline or (stage.runtime_config.devices or "").strip() != "1"):
                continue
            stage_overridden = getattr(stage, "cli_overridden_fields", frozenset())
            if (
                stage.cache_config.gpu_memory_utilization == _DEFAULT_DUPLEX_STAGE_MEMORY[role]
                and "gpu_memory_utilization" not in stage_overridden
            ):
                stage.cache_config.gpu_memory_utilization = _EPD_STAGE_MEMORY[role]
                _mark_explicit_field(stage.cache_config, "gpu_memory_utilization")
        logger.info(
            "MiniCPM-o 5.5 E/PD split enabled: Stage 0 devices=%s, lookahead=%s, "
            "max_prefill_admissions=%s, max_model_len=%s, max_num_batched_tokens=%s",
            thinker.runtime_config.devices,
            extra.get(ENCODER_LOOKAHEAD_CONFIG_KEY),
            extra.get("minicpmo_duplex_max_prefill_admissions"),
            sched.max_model_len,
            sched.max_num_batched_tokens,
        )

    async def prepare_runtime_config(self, config, *, model_config=None):
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "downsample_mode", "16x") != "16x":
            raise ValueError("MiniCPM-o 5.5 duplex requires 16x downsampling")
        defaults = {"slot_protocol": getattr(hf_config, "duplex_slot_protocol", True)}
        opts = _parse_options(config, defaults)
        if config.extra_body.get("realtime_tools") and not opts.slot_protocol:
            raise DuplexRuntimeConfigError("Function calling requires the slot protocol")
        runtime = await super().prepare_runtime_config(config, model_config=model_config)
        return _apply_options(runtime, opts)

    async def _prepare_first_append_context(
        self, runtime, *, config, model_config, tokenizer, initial_user_text, ref_sample_count
    ):
        tools = config.extra_body.get("realtime_tools")
        if not tools:
            return await super()._prepare_first_append_context(
                runtime,
                config=config,
                model_config=model_config,
                tokenizer=tokenizer,
                initial_user_text=initial_user_text,
                ref_sample_count=ref_sample_count,
            )
        if tokenizer is None:
            raise DuplexRuntimeConfigError("MiniCPM-o tools require a tokenizer")
        if self.protocol is None:
            async with self._tokenizer_lock:
                if self.protocol is None:
                    self.protocol = await asyncio.to_thread(ToolProtocol.from_model, tokenizer, model_config)
        definitions = tool_definitions(tools)
        before, after = await asyncio.to_thread(
            self.protocol.context,
            definitions,
            config.extra_body.get("agent_prefix", ""),
            config.instructions or "",
            ref_sample_count is not None,
        )
        runtime[CONTEXT] = [before, after]
        runtime[TOOLS] = definitions
        runtime["duplex_first_append_context_tokens"] = (
            len(before) + len(after) + MiniCPMO45DuplexPolicy.audio_token_count(ref_sample_count or 0)
        )
        runtime["duplex_stage_sampling_params"]["0"]["stop_token_ids"] = [self.protocol.stop]

    def runtime_config_for_update(self, config, current):
        tools = tool_definitions(config.extra_body.get("realtime_tools") or [])
        reject_changed_runtime_value(
            tools,
            current.get(TOOLS, []),
            message="Tools are fixed at session creation",
            code="tools_update_unsupported",
        )
        opts = _parse_options(config, current[OPTIONS_KEY])
        reject_changed_runtime_value(
            opts.slot_protocol,
            current[OPTIONS_KEY]["slot_protocol"],
            message="slot_protocol cannot change during a duplex session",
            code="slot_protocol_update_unsupported",
        )
        runtime = super().runtime_config_for_update(config, current)
        return _apply_options(runtime, opts)

    def split_committed_audio(
        self, payload: dict[str, object], runtime_config: Mapping[str, object]
    ) -> tuple[Sequence[dict[str, object]], dict[str, object]]:
        audio = payload_audio(payload)
        if TOOLS not in runtime_config or payload.get("format") != "pcm_f32le" or not isinstance(audio, str):
            return (), payload
        unit_bytes = _AUDIO_UNIT_SAMPLES * PCM_F32LE_BYTES_PER_SAMPLE
        if (base64_decoded_size(audio) or 0) <= unit_bytes:
            return (), payload
        raw = decode_pcm_f32le_base64(audio, check_finite=False)
        units = []
        unit_pcm_bytes = payload.get("unit_pcm_bytes")
        for start in range(0, len(raw), unit_bytes):
            chunk = raw[start : start + unit_bytes].ljust(unit_bytes, b"\0")
            part = {**payload, "audio": pybase64.b64encode(chunk).decode("ascii")}
            part.pop("data", None)
            if isinstance(unit_pcm_bytes, list):
                part["unit_pcm_bytes"] = [unit_pcm_bytes[len(units)]]
            if start:
                part.pop("first_audio_window", None)
                part.pop("video_frames", None)
                part.pop("transcript", None)
            if start + unit_bytes < len(raw):
                part.pop("final", None)
                part.pop("realtime_item_id", None)
                part.pop("committed_audio_segments", None)
            units.append(part)
        return units[:-1], units[-1]

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        opts = runtime_config[OPTIONS_KEY]
        frames = _duplex_frames(payload)
        grids = [_grid_from_frame(frame) for frame in frames]
        if isinstance(payload, dict):
            payload = {**payload, "frame_grids": grids}
            payload.pop("unit_pcm_bytes", None)
            if payload.pop("minicpmo_frame_prefix", False) and TOOLS not in runtime_config:
                self.data_plane.note_frame_prefix(request_id)
        delta = 0
        if opts["slot_protocol"]:
            samples = payload_sample_count(payload) or 0
            if TOOLS in runtime_config and samples > _AUDIO_UNIT_SAMPLES:
                raise DuplexRuntimeConfigError("Each MiniCPM-o tool append requires a single audio unit")
            first_audio = seq <= 1 or (isinstance(payload, dict) and payload.get("first_audio_window"))
            units = (
                (duplex_first_append_unit_count(payload) or 1)
                if first_audio
                else max(1, samples // _AUDIO_UNIT_SAMPLES)
            )
            delta += 1 + int(seq > 1 and TOOLS not in runtime_config)
            if frames:
                delta += 2
            if payload_audio(payload) is not None:
                delta += 2 * units
        events = runtime_config.get(EVENTS, [])
        if TOOLS in runtime_config:
            self.data_plane.start_tool_stream(fence.session_id, request_id, self.protocol, runtime_config[TOOLS], final)
            if events:
                runtime_config = {**runtime_config, APPEND_TEXT_TOKEN_IDS_KEY: self.protocol.events(events)}
        prompt = build_duplex_data_plane_prompt(
            request_id=request_id,
            fence=fence,
            session_config=session_config,
            runtime_config=runtime_config,
            seq=seq,
            turn_seq=turn_seq,
            payload=payload,
            final=final,
            vision_tokens=sum(map(vision_slots, grids)),
            extra_tokens=delta,
            force_listen=seq <= opts["force_listen_count"],
        )
        if events:
            prompt[EVENTS] = events
        return DuplexAppendPlan(prompt=prompt)

    def runtime_patch_for_submitted_prompt(self, prompt):
        events = prompt.pop(EVENTS, None)
        return {EVENTS: events} if events else None

    def reconcile_submitted_runtime(self, current, updated):
        sent = updated[EVENTS]
        return {**current, EVENTS: [e for e in current.get(EVENTS, ()) if e not in sent]}

    def parse_function_call(self, model_result):
        return model_result.get("function_call")

    def note_published_function_call(self, runtime_config, *, call_id, history_len, source_id=None):
        return {**runtime_config, EVENTS: [*runtime_config.get(EVENTS, ()), {"call_id": call_id}]}

    def runtime_config_for_function_output(self, config, current, item, *, history_len=None):
        output = item.get("output")
        if not isinstance(output, str):
            raise DuplexRuntimeConfigError("Tool output must be a string", code="invalid_function_call_output")
        event = {"call_id": item["call_id"], "output": output}
        return {**current, EVENTS: [*current.get(EVENTS, ()), event]}

    def retire_pending_function_output(self, config, current):
        return {**current, EVENTS: []} if current.get(EVENTS) else None

    def project_intermediate_output(self, *, stage_id, output, context):
        if output.request_id in self.data_plane.streams:
            return stage_id == 0 and context.segment_finished
        return super().project_intermediate_output(stage_id=stage_id, output=output, context=context)

    def decide_output(self, *, stage_id, output, segment_finished, segment_token_ids, **kwargs):
        if stage_id == 0 and output.request_id in self.data_plane.streams:
            if not segment_finished:
                return None
            completion = first_completion(output)
            ids = max(
                (
                    segment_token_ids,
                    getattr(completion, "cumulative_token_ids", None) or (),
                    getattr(completion, "token_ids", None) or (),
                ),
                key=len,
            )
            unit = self.protocol.parse_unit(ids)
            if unit and (unit.model_listen or unit.empty_spoken):
                return DuplexOutputDecision(
                    action=DuplexOutputAction.DIRECT_RESPONSE,
                    metadata={
                        "duplex_direct_response": True,
                        "duplex_native_decision": "listen",
                        "model_listen": unit.model_listen,
                    },
                )
            return None
        return super().decide_output(
            stage_id=stage_id,
            output=output,
            segment_finished=segment_finished,
            segment_token_ids=segment_token_ids,
            **kwargs,
        )
