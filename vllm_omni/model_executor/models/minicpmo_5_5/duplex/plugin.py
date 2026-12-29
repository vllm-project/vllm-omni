# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reuse the MiniCPM-o transport and reserve exactly one unsliced grid per frame."""

import asyncio
import math
import stat
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from threading import Lock

import pybase64
from PIL import Image
from pydantic import ValidationError
from vllm.multimodal.image import open_image

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan, DuplexFence, DuplexOutputAction, DuplexOutputDecision
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError, reject_changed_runtime_value
from vllm_omni.model_executor.common.audio.pcm import PCM_F32LE_BYTES_PER_SAMPLE, decode_pcm_f32le_base64
from vllm_omni.model_executor.common.duplex.payload import payload_audio, payload_sample_count
from vllm_omni.model_executor.common.request_outputs import first_completion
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

_AUDIO_UNIT_SAMPLES = 16000


def vision_slots(grid: tuple[int, int]) -> int:
    return vision_embedding_count(grid) + 2


def _jpeg_size_fast(raw: bytes) -> tuple[int, int] | None:
    """Handle ordinary 8-bit JPEG headers. Delegate unusual metadata and errors to Pillow."""
    if not raw.startswith(b"\xff\xd8\xff") or not raw.endswith(b"\xff\xd9"):
        return None
    pos = 2
    size = None
    while pos < len(raw) and raw[pos] == 0xFF:
        while pos < len(raw) and raw[pos] == 0xFF:
            pos += 1
        if pos + 3 > len(raw):
            return None
        marker = raw[pos]
        pos += 1
        length = int.from_bytes(raw[pos : pos + 2], "big")
        end = pos + length
        if length < 2 or end > len(raw):
            return None
        if marker in (0xC0, 0xC1, 0xC2):
            if size is not None or length < 8 or raw[pos + 2] != 8:
                return None
            channels = raw[pos + 7]
            if channels not in (1, 3) or length != 8 + 3 * channels:
                return None
            height = int.from_bytes(raw[pos + 3 : pos + 5], "big")
            width = int.from_bytes(raw[pos + 5 : pos + 7], "big")
            if (
                not width
                or not height
                or (Image.MAX_IMAGE_PIXELS is not None and width * height > Image.MAX_IMAGE_PIXELS)
            ):
                return None
            size = (width, height)
        elif marker == 0xDA:
            # Pillow reads through the first scan header. Never interpret
            # stuffed bytes or restart markers inside the entropy stream.
            if length < 6 or length != 6 + 2 * raw[pos + 2] or end >= len(raw) - 2:
                return None
            return size
        elif marker == 0xDB:
            # Pillow rejects truncated quantization tables even after SOF.
            table = pos + 2
            while table < end:
                table += 1 + (128 if raw[table] >> 4 else 64)
            if table != end:
                return None
        elif marker == 0xE0:
            if length != 16 or raw[pos + 2 : pos + 7] != b"JFIF\x00":
                return None
        elif marker not in (0xC4, 0xDD, 0xFE):
            # This includes EXIF, MPO, hierarchical and arithmetic coding.
            return None
        pos = end
    return None


def _grid_from_frame(frame: str) -> tuple[int, int]:
    raw = pybase64.b64decode(frame, validate=True)
    size = _jpeg_size_fast(raw)
    if size is not None:
        return frame_grid(*size)
    with open_image(BytesIO(raw)) as image:
        return frame_grid(*image.size)


def _read_bundled_ref_audio_uri(path: str) -> str:
    encoded = pybase64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


_FileVersion = tuple[int, int, int, int, int]
_CACHE_LOCK = Lock()


def _bundled_ref_target(model_ref: str) -> tuple[Path, _FileVersion] | None:
    """Resolve the active bundled fallback reference (en before zh) while HT audio is absent."""
    assets = Path(model_ref) / "assets"
    if (assets / "HT_ref_audio.wav").is_file():
        return None
    for name in ("ref_audio_en.wav", "ref_audio_zh.wav"):
        candidate = assets / name
        try:
            info = candidate.stat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            return candidate, (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size)
    return None


@dataclass
class _BundledRefFlight:
    task: asyncio.Task[str]
    waiters: int = 0


async def _bundled_zh_ref(
    model_ref: str,
    cache: dict[str, tuple[_FileVersion, str]],
    inflight: dict[tuple[int, str, _FileVersion], _BundledRefFlight] | None = None,
) -> str | None:
    """Read on a worker thread with single-flight coalescing and version validation."""
    loop_id = id(asyncio.get_running_loop())
    if inflight is None:
        inflight = {}
    for _ in range(2):
        target = _bundled_ref_target(model_ref)
        with _CACHE_LOCK:
            if target is None:
                cache.pop(model_ref, None)
                return None
            ref_path, version = target
            cached = cache.get(model_ref)
            if cached is not None and cached[0] == version:
                return cached[1]
        fkey = (loop_id, model_ref, version)
        flight = inflight.get(fkey)
        if flight is None:
            task = asyncio.create_task(asyncio.to_thread(_read_bundled_ref_audio_uri, str(ref_path)))
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            flight = inflight[fkey] = _BundledRefFlight(task)
        flight.waiters += 1
        try:
            uri = await asyncio.shield(flight.task)
        except FileNotFoundError:
            if inflight.get(fkey) is flight:
                del inflight[fkey]
            continue
        finally:
            flight.waiters -= 1
            if flight.waiters == 0:
                if inflight.get(fkey) is flight:
                    del inflight[fkey]
                if not flight.task.done():
                    flight.task.cancel()
        after = _bundled_ref_target(model_ref)
        if after is None or after[1] != version:
            continue
        with _CACHE_LOCK:
            existing = cache.get(model_ref)
            if existing is not cached:
                if existing is not None and existing[0] == version:
                    return existing[1]
                continue
            if len(cache) >= 8 and model_ref not in cache:
                cache.pop(next(iter(cache)))
            cache[model_ref] = (version, uri)
        return uri
    if _bundled_ref_target(model_ref) is None:
        return None
    raise DuplexRuntimeConfigError("Bundled reference audio changed during read")


_PARSED_OPTIONS_CACHE: OrderedDict[
    tuple[tuple[str, object], ...],
    tuple[DuplexOptions, dict[str, object], dict[str, object]],
] = OrderedDict()
_PARSED_OPTIONS_CACHE_MAX = 64
_SAMPLING_OPT_FIELDS = frozenset({"temperature", "top_k", "top_p", "repetition_penalty"})


def _options_cache_key(values: Mapping[str, object]) -> tuple[tuple[str, object], ...] | None:
    items: list[tuple[str, object]] = []
    for k, v in values.items():
        if type(k) is not str:
            return None
        vt = type(v)
        if v is None or vt is str or vt is int or vt is bool:
            items.append((k, (vt, v)))
        elif vt is float and not math.isnan(v):
            items.append((k, (float, v, math.copysign(1.0, v))))
        else:
            return None
    items.sort(key=lambda pair: pair[0])
    return tuple(items)


def _parse_options_bundle(
    config: DuplexSessionConfig, defaults: Mapping[str, object]
) -> tuple[DuplexOptions, dict[str, object], dict[str, object]]:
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
    cache_key = _options_cache_key(values)
    if cache_key is not None:
        with _CACHE_LOCK:
            cached = _PARSED_OPTIONS_CACHE.get(cache_key)
            if cached is not None:
                _PARSED_OPTIONS_CACHE.move_to_end(cache_key)
        if cached is not None:
            opts, full_dump, sampling_dump = cached
            return opts.model_copy(), full_dump.copy(), sampling_dump.copy()
    try:
        opts = DuplexOptions.model_validate(values)
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        raise DuplexRuntimeConfigError(f"{error['loc'][0]}: {error['msg']}") from exc
    full_dump = opts.model_dump()
    sampling_dump = {k: v for k, v in full_dump.items() if k in _SAMPLING_OPT_FIELDS}
    if cache_key is not None:
        with _CACHE_LOCK:
            _PARSED_OPTIONS_CACHE[cache_key] = (opts.model_copy(), full_dump.copy(), sampling_dump.copy())
            if len(_PARSED_OPTIONS_CACHE) > _PARSED_OPTIONS_CACHE_MAX:
                _PARSED_OPTIONS_CACHE.popitem(last=False)
    return opts, full_dump, sampling_dump


def _parse_options(config: DuplexSessionConfig, defaults: Mapping[str, object]) -> DuplexOptions:
    return _parse_options_bundle(config, defaults)[0]


def _apply_options(
    runtime: dict,
    opts: DuplexOptions,
    *,
    full_dump: Mapping[str, object] | None = None,
    sampling_dump: Mapping[str, object] | None = None,
) -> dict:
    runtime[OPTIONS_KEY] = dict(full_dump) if full_dump is not None else opts.model_dump()
    runtime["duplex_window_config"]["sliding_window_mode"] = "off"
    runtime.pop("duplex_boundary_token_ids", None)
    runtime.setdefault("duplex_stage_max_tokens", {})["0"] = opts.max_new_speak_tokens_per_chunk
    sampling = runtime.setdefault("duplex_stage_sampling_params", {}).setdefault("0", {})
    sampling.update(sampling_dump if sampling_dump is not None else opts.model_dump(include=_SAMPLING_OPT_FIELDS))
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
    cache_sampling_params_across_sessions = True
    _uses_vision_tile_pixels = False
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
        self._bundled_zh_ref_cache: dict[str, tuple[_FileVersion, str]] = {}
        self._bundled_zh_ref_inflight: dict[tuple[int, str, _FileVersion], _BundledRefFlight] = {}
        self._capabilities_cache: dict[int, DuplexCapabilities] = {}
        self.prefers_stage0_unit_pacing = True

    def create_session_state(self):
        return replace(super().create_session_state(), audio_buffer=_MiniCPMO55PcmAppendBuffer())

    def interruption_payload(self) -> dict[str, object] | None:
        return None

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        """Return a private capability set, including both mutable policy lists."""
        cacheable = type(self) is MiniCPMO55DuplexPlugin and type(max_sessions) is int
        cached = self._capabilities_cache.get(max_sessions) if cacheable else None
        if cached is not None:
            return self._copy_capabilities(cached)
        caps = replace(
            super().capabilities(max_sessions=max_sessions),
            optional_input_modalities=frozenset({"audio", "video"}),
            supports_action_capture=False,
            tool_mode="declared",
            max_tools=None,
            function_call_output_continuation="next_observation",
            supports_chat_completions=False,
        )
        if cacheable and len(self._capabilities_cache) < 16:
            self._capabilities_cache[max_sessions] = self._copy_capabilities(caps)
        return caps

    @staticmethod
    def _copy_capabilities(template: DuplexCapabilities) -> DuplexCapabilities:
        caps = copy(template)
        caps.adapter_patterns = template.adapter_patterns.copy()
        caps.signal_sources = template.signal_sources.copy()
        return caps

    def action_capture_stage_ids(self) -> frozenset[int]:
        return frozenset()

    async def prepare_runtime_config(self, config, *, model_config=None):
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "downsample_mode", "16x") != "16x":
            raise ValueError("MiniCPM-o 5.5 duplex requires 16x downsampling")
        defaults = {"slot_protocol": getattr(hf_config, "duplex_slot_protocol", True)}
        opts, opts_full_dump, opts_sampling_dump = _parse_options_bundle(config, defaults)
        if config.extra_body.get("realtime_tools") and not opts.slot_protocol:
            raise DuplexRuntimeConfigError("Function calling requires the slot protocol")
        used_bundled_zh_ref = False
        if (
            config.ref_audio is None
            and "ref_audio" not in config.extra_body
            and "tts_ref_audio" not in config.extra_body
            and model_config is not None
            and "audio" in self.deployment_capabilities(max_sessions=1).resolve_output_modalities(config.modalities)
        ):
            model_ref = getattr(model_config, "model", None)
            if isinstance(model_ref, str) and model_ref:
                uri = await _bundled_zh_ref(model_ref, self._bundled_zh_ref_cache, self._bundled_zh_ref_inflight)
                if uri is not None:
                    config = replace(config, ref_audio=uri)
                    used_bundled_zh_ref = True
        runtime = await super().prepare_runtime_config(config, model_config=model_config)
        if used_bundled_zh_ref:
            runtime["duplex_default_reference"] = True
        return _apply_options(runtime, opts, full_dump=opts_full_dump, sampling_dump=opts_sampling_dump)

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
        is_raw = isinstance(audio, (bytes, bytearray, memoryview))
        if (
            TOOLS not in runtime_config
            or payload.get("format") != "pcm_f32le"
            or not (is_raw or isinstance(audio, str))
        ):
            return (), payload
        unit_bytes = _AUDIO_UNIT_SAMPLES * PCM_F32LE_BYTES_PER_SAMPLE
        if is_raw:
            raw = bytes(audio)
            if len(raw) <= unit_bytes:
                return (), payload
        else:
            assert isinstance(audio, str)
            if (base64_decoded_size(audio) or 0) <= unit_bytes:
                return (), payload
            raw = decode_pcm_f32le_base64(audio, check_finite=False)
        units = []
        unit_pcm_bytes = payload.get("unit_pcm_bytes")
        for start in range(0, len(raw), unit_bytes):
            chunk = raw[start : start + unit_bytes].ljust(unit_bytes, b"\0")
            part = {**payload, "audio": chunk if is_raw else pybase64.b64encode(chunk).decode("ascii")}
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
        sample_count = payload_sample_count(payload)
        delta = 0
        if opts["slot_protocol"]:
            samples = payload_sample_count(payload) or 0
            if TOOLS in runtime_config and samples > _AUDIO_UNIT_SAMPLES:
                raise DuplexRuntimeConfigError("Each MiniCPM-o tool append requires a single audio unit")
            first_audio = seq <= 1 or (isinstance(payload, dict) and payload.get("first_audio_window"))
            units = (
                (duplex_first_append_unit_count(payload, sample_count=sample_count) or 1)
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
            sample_count=sample_count,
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
