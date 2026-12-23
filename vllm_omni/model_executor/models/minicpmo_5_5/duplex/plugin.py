# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reuse the MiniCPM-o transport and reserve exactly one unsliced grid per frame."""

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from io import BytesIO
from math import sqrt

import pybase64
from PIL import Image
from pydantic import ValidationError

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan, DuplexFence, DuplexOutputAction, DuplexOutputDecision
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError, reject_changed_runtime_value
from vllm_omni.model_executor.common.duplex.payload import payload_audio
from vllm_omni.model_executor.common.request_outputs import first_completion
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import (
    MiniCPMO45DuplexPlugin,
    _duplex_frames,
    _duplex_pcm_sample_count,
    build_duplex_data_plane_prompt,
    duplex_first_append_unit_count,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import APPEND_TEXT_TOKEN_IDS_KEY, MiniCPMO45DuplexPolicy

from .config import OPTIONS_KEY, DuplexOptions
from .data_plane import MiniCPMO55DataPlane
from .tools import CONTEXT, EVENTS, TOOLS, ToolProtocol, tool_definitions


def frame_grid(width: int, height: int) -> tuple[int, int]:
    """Patch grid after the 448px area resize and both 2x2 merges."""
    if min(width, height) <= 0:
        raise ValueError("Frame dimensions must be positive")
    ratio = width / height
    h = int(448 / sqrt(ratio))
    w = int(h * ratio)
    return max(1, round(h / 56)) * 4, max(1, round(w / 56)) * 4


def vision_slots(grid: tuple[int, int]) -> int:
    h, w = grid
    return (h // 4) * (w // 4) + 2


def _grid_from_frame(frame: str) -> tuple[int, int]:
    with Image.open(BytesIO(pybase64.b64decode(frame, validate=True))) as image:
        return frame_grid(*image.size)


def _parse_options(config: DuplexSessionConfig, defaults: Mapping[str, object]) -> DuplexOptions:
    if config.extra_body.get("sliding_window_mode", "off") != "off":
        raise DuplexRuntimeConfigError(
            "MiniCPM-o 5.5 hybrid attention requires sliding_window_mode=off",
            code="unsupported_sliding_window",
        )
    values = dict(defaults)
    if config.temperature is not None:
        values["temperature"] = config.temperature
    if config.max_tokens is not None:
        values["max_new_speak_tokens_per_chunk"] = config.max_tokens
    values.update({k: v for k, v in config.extra_body.items() if k in DuplexOptions.model_fields})
    for key, value in (("top_k", config.top_k), ("top_p", config.top_p)):
        if value is not None:
            values[key] = value
        elif key not in config.extra_body:
            values.pop(key, None)
    try:
        return DuplexOptions.model_validate(values)
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        raise DuplexRuntimeConfigError(f"{error['loc'][0]}: {error['msg']}") from exc


def _apply_options(runtime: dict, opts: DuplexOptions) -> dict:
    runtime[OPTIONS_KEY] = opts.model_dump()
    runtime["duplex_window_config"]["sliding_window_mode"] = "off"
    runtime.setdefault("duplex_stage_max_tokens", {})["0"] = opts.max_new_speak_tokens_per_chunk
    sampling = runtime.setdefault("duplex_stage_sampling_params", {}).setdefault("0", {})
    sampling.update(opts.model_dump(include={"temperature", "top_k", "top_p", "repetition_penalty"}))
    if TOOLS in runtime:
        # One forced chunk boundary, two slot delimiters, budget marker and final stop.
        runtime["duplex_stage_max_tokens"]["0"] += max(opts.listening_budget, opts.speaking_budget) + 5
    return runtime


class MiniCPMO55DuplexPlugin(MiniCPMO45DuplexPlugin):
    plugin_id = "minicpmo55"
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

    async def prepare_runtime_config(self, config, *, model_config=None):
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "downsample_mode", "16x") != "16x":
            raise ValueError("MiniCPM-o 5.5 duplex requires 16x downsampling")
        tools = config.extra_body.get("realtime_tools")
        defaults = {"slot_protocol": getattr(hf_config, "duplex_slot_protocol", True)}
        if tools:
            defaults.update(max_new_speak_tokens_per_chunk=24, temperature=0.0)
        opts = _parse_options(config, defaults)
        runtime = await super().prepare_runtime_config(config, model_config=model_config)
        if tools:
            if not opts.slot_protocol:
                raise DuplexRuntimeConfigError("Function calling requires the slot protocol")
            tokenizer = await self._tokenizer_for(model_config)
            if tokenizer is None:
                raise DuplexRuntimeConfigError("MiniCPM-o tools require a tokenizer")
            if self.protocol is None:
                self.protocol = await asyncio.to_thread(ToolProtocol.from_model, tokenizer, model_config)
            definitions = tool_definitions(tools)
            ref = runtime.get("ref_audio_data")
            before, after = await asyncio.to_thread(
                self.protocol.context,
                definitions,
                config.extra_body.get("agent_prefix", ""),
                config.instructions or "",
                bool(ref),
            )
            samples = len(pybase64.b64decode(ref)) // 4 if ref else 0
            runtime[CONTEXT] = [before, after]
            runtime[TOOLS] = definitions
            runtime["duplex_first_append_context_tokens"] = (
                len(before) + len(after) + MiniCPMO45DuplexPolicy.audio_token_count(samples)
            )
            runtime["duplex_stage_sampling_params"]["0"]["stop_token_ids"] = [self.protocol.stop]
        return _apply_options(runtime, opts)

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
        delta = 0
        if opts["slot_protocol"]:
            first_audio = seq <= 1 or (isinstance(payload, dict) and payload.get("first_audio_window"))
            units = (
                (duplex_first_append_unit_count(payload) or 1)
                if first_audio
                else max(1, (_duplex_pcm_sample_count(payload) or 0) // 16000)
            )
            delta += units + int(seq > 1 and TOOLS not in runtime_config)
            if frames:
                delta += 2
            if payload_audio(payload) is not None:
                delta += 2 * units
        events = runtime_config.get(EVENTS, [])
        if TOOLS in runtime_config:
            self.data_plane.start_tool_stream(fence.session_id, request_id, self.protocol, runtime_config[TOOLS])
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
        # Consume only events included in this accepted append. A result
        # arriving while Stage 0 was submitting still belongs to the next unit.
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
            # The final engine poll may carry just the stop token. Read the
            # decision from this unit in the cumulative completion instead.
            completion = first_completion(output)
            ids = max(
                (
                    segment_token_ids,
                    getattr(completion, "cumulative_token_ids", None) or (),
                    getattr(completion, "token_ids", None) or (),
                ),
                key=len,
            )
            start = len(ids) - 1
            while start > 0 and ids[start - 1] != self.protocol.stop:
                start -= 1
            if ids and ids[start] == self.protocol.listen:
                return DuplexOutputDecision(
                    action=DuplexOutputAction.DIRECT_RESPONSE,
                    metadata={"duplex_direct_response": True, "duplex_native_decision": "listen", "model_listen": True},
                )
            return None
        return super().decide_output(
            stage_id=stage_id,
            output=output,
            segment_finished=segment_finished,
            segment_token_ids=segment_token_ids,
            **kwargs,
        )
