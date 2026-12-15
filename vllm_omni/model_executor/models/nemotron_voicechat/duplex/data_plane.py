# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Output projection for Nemotron VoiceChat's independent channels."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from vllm.logger import init_logger

from vllm_omni.engine.duplex.contracts import (
    duplex_resource_request_belongs_to_session,
)
from vllm_omni.engine.duplex.plugin import DuplexDataPlane, EncodeAudio
from vllm_omni.model_executor.models.nemotron_voicechat.runtime_info import FAST_PATH_CALL, FAST_PATH_RESPONSE
from vllm_omni.outputs.duplex import (
    get_duplex_output_decision,
)

logger = init_logger(__name__)

# The codec's idle noise is about 2.5e-5 RMS. Require both a finished sentence
# and 1.6 s of near-silent rendered audio; PAD alone can occur during speech.
_SPEECH_END_SILENCE_FRAMES = 20
_SPEECH_END_RMS = 1e-4


@dataclass(frozen=True, slots=True)
class NemotronVoiceChatDataPlaneContext:
    epoch: int = 0
    turn_id: int = 0
    auto_responds: bool = True
    response_format: str = "wav"
    speed: float | None = None
    modalities: tuple[str, ...] = ("text", "audio")


@dataclass(slots=True)
class _RequestState:
    text_frames: int = 0
    audio_frames: int = 0
    suppressed_audio_frames: set[int] = field(default_factory=set)
    pending_speech_end_frames: list[int] = field(default_factory=list)
    function_active: bool = False
    function_tokens: list[int] = field(default_factory=list)
    function_call_id: str | None = None
    terminal: bool = False
    last_content_frame: int = 0
    completed_through_frame: int = 0
    pad_frames: int = 0
    sentence_finished: bool = False
    quiet_audio_frames: int = 0
    last_voice_frame: int = 0
    speech_started_frame: int | None = None
    first_speech_text_frame: int | None = None
    silence_completed: bool = False
    function_response_generation: int = 0
    tool_pending: bool = False
    tool_drained_generation: int = 0
    tool_calls_pending: bool = False
    tool_response_frame: int | None = None
    tool_reply_content_frame: int | None = None


def _coerce_ints(value: object) -> list[int]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        value = value.reshape(-1).tolist()
    if isinstance(value, int):
        return [value]
    if not isinstance(value, list | tuple):
        return []
    values: list[int] = []
    for item in value:
        if isinstance(item, torch.Tensor):
            if item.numel() != 1:
                continue
            item = item.item()
        elif isinstance(item, np.generic):
            item = item.item()
        try:
            values.append(int(item))
        except (TypeError, ValueError):
            continue
    return values


def _unwrap(output: object) -> tuple[object, object | None, int | None]:
    stage_id = getattr(output, "stage_id", None)
    inner = getattr(output, "request_output", None)
    if inner is not None and inner is not output:
        output = inner
    outputs = getattr(output, "outputs", None)
    completion = outputs[0] if isinstance(outputs, list) and outputs else None
    if stage_id is None:
        stage_id = getattr(output, "stage_id", None)
    return output, completion, int(stage_id) if isinstance(stage_id, int) else None


def _multimodal(output: object, completion: object | None) -> dict[str, object]:
    decision = get_duplex_output_decision(output)
    metadata = getattr(decision, "metadata", None)
    if isinstance(metadata, Mapping):
        return dict(metadata)
    for candidate in (
        getattr(output, "multimodal_output", None),
        getattr(completion, "multimodal_output", None) if completion is not None else None,
    ):
        if isinstance(candidate, Mapping):
            return dict(candidate)
    return {}


def _audio_value(metadata: Mapping[str, object]) -> object | None:
    value = next((metadata[key] for key in ("audio", "model_outputs", "latent") if key in metadata), None)
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def _sample_rate(metadata: Mapping[str, object]) -> int:
    value = metadata.get("sr", metadata.get("sample_rate_hz", 22050))
    if isinstance(value, list) and value:
        value = value[0]
    if hasattr(value, "item"):
        value = value.item()
    return int(value) if isinstance(value, int | float) else 22050


def _audio_samples(audio: object | None) -> int:
    if audio is None:
        return 0
    if isinstance(audio, torch.Tensor):
        return int(audio.numel())
    try:
        return int(np.asarray(audio, dtype=np.float32).size)
    except (TypeError, ValueError):
        return 0


def _speech_end_event(request_id: str) -> dict[str, object]:
    return {
        "stage_role": "tts",
        "is_listen": False,
        "data_plane_request_id": request_id,
        "text": "",
        "end_of_turn": True,
    }


def _observe_speech_audio(
    state: _RequestState, audio: object, sample_rate: int, first_frame: int, frame_count: int
) -> None:
    """Measure complete codec frames before filtering their timeline positions."""
    samples_per_frame = max(1, round(sample_rate * 0.08))
    if _audio_samples(audio) != frame_count * samples_per_frame:
        state.quiet_audio_frames = 0
        return
    if isinstance(audio, torch.Tensor):
        frames = audio.detach().float().reshape(frame_count, samples_per_frame)
        quiet = (frames.square().mean(dim=1) <= _SPEECH_END_RMS**2).tolist()
    else:
        frames = np.asarray(audio, dtype=np.float32).reshape(frame_count, samples_per_frame)
        quiet = (np.mean(np.square(frames), axis=1) <= _SPEECH_END_RMS**2).tolist()
    for offset, is_quiet in enumerate(quiet):
        frame = first_frame + offset
        if frame in state.suppressed_audio_frames:
            state.quiet_audio_frames = 0
        elif is_quiet:
            state.quiet_audio_frames += 1
        else:
            state.quiet_audio_frames = 0
            state.last_voice_frame = frame
            if state.speech_started_frame is None:
                state.speech_started_frame = frame


def _rendered_speech_frames(state: _RequestState) -> int:
    """Count codec frames after subtracting only codec warm-up lag.

    Stage 0 and Stage 2 share a cumulative frame timeline. A reply may follow
    listening PAD frames, so counting from the first audible codec frame would
    subtract those listening frames as though they were warm-up lag. Pair the
    first audible codec frame with the first non-PAD text frame and subtract
    only the lag between those two boundaries.
    """
    if state.speech_started_frame is None or state.first_speech_text_frame is None:
        return 0
    lag = max(0, state.speech_started_frame - state.first_speech_text_frame)
    return state.audio_frames - lag


class NemotronVoiceChatDataPlaneSession(DuplexDataPlane):
    """Join frame-locked text/function outputs with Stage-2 audio."""

    def __init__(self, encode_audio: EncodeAudio) -> None:
        self._encode_audio = encode_audio
        self._requests: dict[str, _RequestState] = {}
        self._tokenizer = None
        self._tokenizer_ref: str | None = None
        self._special_ids: dict[str, int] | None = None

    def configure_runtime(self, runtime_config: Mapping[str, object], *, tokenizer: Any | None = None) -> None:
        """Install the serving-resolved tokenizer contract as the sole truth.

        The data plane instance is engine-scoped (one per loaded plugin) while
        :meth:`configure_runtime` runs once per session open. The contract is a
        function of the checkpoint, so reconfiguration must be idempotent — a
        second session that resolves a *different* contract indicates a server
        bug or a mixed deployment and is rejected in the open path.
        """
        try:
            special_ids = {
                "bos": int(runtime_config["nvc_text_bos_id"]),
                "eos": int(runtime_config["nvc_text_eos_id"]),
                "pad": int(runtime_config["nvc_text_pad_id"]),
                "sotc": int(runtime_config["nvc_function_sotc_id"]),
                "eotc": int(runtime_config["nvc_function_eotc_id"]),
            }
            if "nvc_function_eotr_id" in runtime_config:
                special_ids["eotr"] = int(runtime_config["nvc_function_eotr_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Nemotron VoiceChat data plane requires resolved special-token ids") from exc
        tokenizer_ref = runtime_config.get("nvc_tokenizer_ref")
        if not isinstance(tokenizer_ref, str) or not tokenizer_ref:
            raise ValueError("Nemotron VoiceChat data plane requires nvc_tokenizer_ref")
        if self._special_ids is not None and (self._special_ids != special_ids or self._tokenizer_ref != tokenizer_ref):
            raise ValueError(
                "Nemotron VoiceChat data plane is engine-scoped: a later session resolved a "
                f"different token contract ({self._tokenizer_ref!r} -> {tokenizer_ref!r})"
            )
        self._special_ids = special_ids
        self._tokenizer_ref = tokenizer_ref
        if tokenizer is not None:
            self._tokenizer = tokenizer

    def begin_request(self, request_id: str) -> None:
        self._requests.setdefault(request_id, _RequestState()).terminal = False

    def is_terminal(self, request_id: str | None) -> bool:
        return bool(request_id and self._requests.get(request_id) and self._requests[request_id].terminal)

    def tool_input_mode(
        self, request_id: str | None, runtime_config: Mapping[str, object], *, pending_calls: bool
    ) -> str:
        state = self._requests.get(request_id or "")
        if state is None:
            return "input"
        state.tool_calls_pending = pending_calls
        if state.function_active:
            return "call"
        if not state.tool_pending:
            return "input"
        generation = int(runtime_config.get("nvc_function_response_generation", 0))
        if generation <= state.tool_drained_generation:
            if pending_calls:
                return "wait"
            if state.tool_response_frame is None:
                # Registration can refuse a projected call, or abandonment
                # can settle without injecting a replacement result.
                state.tool_pending = False
                return "input"
        return "reply"

    @staticmethod
    def _finish_tool_reply(state: _RequestState, completed_frame: int) -> None:
        # An earlier acknowledgement can finish draining after EOTR. Only a
        # boundary covering content produced after this result releases input.
        content = state.tool_reply_content_frame
        if not state.tool_calls_pending and content is not None and completed_frame >= content:
            state.tool_pending = False
            state.tool_response_frame = None
            state.tool_reply_content_frame = None

    def mark_terminal(self, request_id: str) -> None:
        self._requests.setdefault(request_id, _RequestState()).terminal = True

    def close_stream(self, request_id: str) -> None:
        self._requests.pop(request_id, None)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        if active_request_id:
            self._requests.pop(active_request_id, None)
        for request_id in tuple(self._requests):
            if duplex_resource_request_belongs_to_session(request_id, session_id):
                self._requests.pop(request_id, None)

    def _ids(self) -> dict[str, int]:
        if self._special_ids is None:
            raise RuntimeError("Nemotron VoiceChat data plane was used before runtime configuration")
        return self._special_ids

    def _decode(self, token_ids: list[int]) -> str:
        """Decode token ids on the projection path; the tokenizer must already be installed.

        ``configure_runtime`` (called from the plugin's ``prepare_runtime_config`` during
        session open, off the event loop) is the only place a tokenizer is loaded.
        """
        if not token_ids:
            return ""
        tokenizer = self._tokenizer
        if tokenizer is None:
            raise RuntimeError("Nemotron VoiceChat data plane was used before runtime configuration")
        return str(tokenizer.decode(token_ids, skip_special_tokens=True))

    def project(
        self,
        result: object,
        *,
        context: NemotronVoiceChatDataPlaneContext | None = None,
    ) -> Iterator[dict[str, object]]:
        if not isinstance(result, dict):
            return
        outputs = result.get("data_plane_outputs")
        if not isinstance(outputs, list):
            return
        for output in outputs:
            yield from self.project_output(output, context=context)

    def project_output(
        self,
        output: object,
        *,
        context: NemotronVoiceChatDataPlaneContext | None = None,
    ) -> Iterator[dict[str, object]]:
        context = context or NemotronVoiceChatDataPlaneContext()
        outer = output
        output, completion, stage_id = _unwrap(output)
        request_id = getattr(output, "request_id", None) or getattr(outer, "request_id", None)
        request_id = str(request_id) if request_id is not None else ""
        state = self._requests.setdefault(request_id, _RequestState())
        metadata = _multimodal(outer, completion)
        modalities = {modality.lower() for modality in context.modalities}
        wants_text = "text" in modalities
        wants_audio = "audio" in modalities
        if stage_id == 0 or "nvc_text_token_ids" in metadata:
            ids = self._ids()
            generations = _coerce_ints(metadata.get("nvc_function_response_consumed_generation"))
            if generations:
                state.function_response_generation = max(state.function_response_generation, generations[-1])
            text_ids = _coerce_ints(metadata.get("nvc_text_token_ids"))
            if not text_ids and completion is not None:
                text_ids = _coerce_ints(
                    getattr(completion, "token_ids", None) or getattr(completion, "cumulative_token_ids", None)
                )
            for token_id in text_ids[-1:]:
                state.text_frames += 1
                state.pad_frames = state.pad_frames + 1 if token_id == ids["pad"] else 0
                if state.first_speech_text_frame is None and token_id != ids["pad"]:
                    state.first_speech_text_frame = state.text_frames
                # Bind suppression to the originating acoustic frame, not to
                # the session's current call state when the codec catches up.
                fast_path = _coerce_ints(metadata.get("nvc_function_fast_path"))[-1:]
                if fast_path in ([FAST_PATH_CALL], [FAST_PATH_RESPONSE]):
                    state.suppressed_audio_frames.add(state.text_frames)
                if token_id == ids["eos"]:
                    if state.silence_completed:
                        # A late native EOS must not finish the same speech
                        # twice or reopen it with the codec's idle frame.
                        state.suppressed_audio_frames.add(state.text_frames)
                    elif _rendered_speech_frames(state) >= state.text_frames:
                        state.completed_through_frame = state.text_frames
                        self._finish_tool_reply(state, state.text_frames)
                        yield _speech_end_event(request_id)
                    else:
                        state.pending_speech_end_frames.append(state.text_frames)
                elif token_id == ids["pad"]:
                    if state.silence_completed:
                        state.suppressed_audio_frames.add(state.text_frames)
                    yield {
                        "stage_role": "llm",
                        "is_listen": True,
                        "model_listen": True,
                        "listen_source": "model_listen",
                        "data_plane_request_id": request_id,
                        "end_of_turn": False,
                    }
                elif token_id == ids["bos"]:
                    state.silence_completed = False
                    state.sentence_finished = False
                else:
                    text = self._decode([token_id])
                    if text.strip():
                        state.silence_completed = False
                        state.last_content_frame = state.text_frames
                        state.sentence_finished = text.rstrip().endswith((".", "!", "?"))
                        if (
                            state.tool_response_frame is not None
                            and state.text_frames > state.tool_response_frame
                            and state.tool_reply_content_frame is None
                        ):
                            state.tool_reply_content_frame = state.text_frames
                    if text and wants_text:
                        yield {
                            "stage_role": "llm",
                            "is_listen": False,
                            "data_plane_request_id": request_id,
                            "text": text,
                            "end_of_turn": False,
                        }

            for function_id in _coerce_ints(metadata.get("nvc_function_token"))[-1:]:
                yield from self._project_function_token(
                    function_id,
                    state=state,
                    request_id=request_id,
                    ids=ids,
                )
            return

        audio = _audio_value(metadata)
        sample_rate = _sample_rate(metadata)
        sample_count = _audio_samples(audio)
        audio_chunk_complete = sample_count > 0
        if audio_chunk_complete:
            # A native-duplex Stage-2 segment can contain one or more 80 ms
            # codec frames.  Count them against the frame-locked Stage-0 text
            # channel. The long-lived codec request deliberately keeps
            # ``finished=False`` across scheduler wakes; a non-empty decoded
            # chunk, not request lifetime, is the audio-coverage signal.
            duration_ms = sample_count * 1000 / max(1, sample_rate)
            frame_count = max(1, round(duration_ms / 80))
            # The causal codec preserves per-request acoustic order; Stage 0
            # and Stage 2 can be arbitrarily far apart on that same timeline.
            first_frame = state.audio_frames + 1
            state.audio_frames += frame_count
            _observe_speech_audio(state, audio, sample_rate, first_frame, frame_count)
            suppressed = state.suppressed_audio_frames.intersection(range(first_frame, state.audio_frames + 1))
            if suppressed:
                audio = audio.reshape(-1) if isinstance(audio, torch.Tensor) else np.asarray(audio).reshape(-1)
                samples_per_frame = max(1, round(sample_rate * 0.08))
                kept = [
                    audio[offset * samples_per_frame : (offset + 1) * samples_per_frame]
                    for offset in range(frame_count)
                    if first_frame + offset not in suppressed
                ]
                if not kept:
                    audio = None
                elif isinstance(audio, torch.Tensor):
                    audio = torch.cat(kept)
                else:
                    audio = np.concatenate(kept)
                state.suppressed_audio_frames.difference_update(suppressed)
                sample_count = _audio_samples(audio)
        encoded = (
            self._encode_audio(audio, sample_rate, context.response_format, context.speed)
            if wants_audio and audio is not None
            else None
        )
        end_of_turn = bool(
            state.pending_speech_end_frames and _rendered_speech_frames(state) >= state.pending_speech_end_frames[0]
        )
        if end_of_turn:
            state.completed_through_frame = state.pending_speech_end_frames.pop(0)
        elif (
            audio_chunk_complete
            and context.auto_responds
            and not state.pending_speech_end_frames
            and not state.function_active
            and state.sentence_finished
            and state.last_content_frame > state.completed_through_frame
            and state.last_voice_frame >= state.last_content_frame
            and state.audio_frames >= state.last_content_frame
            and state.pad_frames >= _SPEECH_END_SILENCE_FRAMES
            and state.quiet_audio_frames >= _SPEECH_END_SILENCE_FRAMES
        ):
            end_of_turn = True
            state.completed_through_frame = state.text_frames
            state.silence_completed = True
            # Stage 0 can already be ahead of this codec frame. Retire that
            # known PAD tail as well as future idle frames, without losing the
            # frame accounting used by the next utterance or native EOS.
            state.suppressed_audio_frames.update(range(state.audio_frames + 1, state.text_frames + 1))
        if end_of_turn:
            self._finish_tool_reply(state, state.completed_through_frame)
        if encoded:
            yield {
                "stage_role": "tts",
                "is_listen": False,
                "data_plane_request_id": request_id,
                "text": "",
                "audio_data": encoded,
                "audio_format": context.response_format,
                "sample_rate_hz": sample_rate,
                "audio_duration_ms": round(sample_count * 1000 / max(1, sample_rate)),
                "audio_text_mark": True,
                "end_of_turn": end_of_turn,
            }
        elif end_of_turn:
            yield _speech_end_event(request_id)

    def _project_function_token(
        self,
        token_id: int,
        *,
        state: _RequestState,
        request_id: str,
        ids: Mapping[str, int],
    ) -> Iterator[dict[str, object]]:
        if token_id == ids.get("eotr") and state.tool_pending:
            state.tool_drained_generation = state.function_response_generation
            state.tool_response_frame = state.text_frames
            state.tool_reply_content_frame = None
            return
        if token_id == ids["sotc"]:
            state.function_active = True
            state.function_tokens.clear()
            state.function_call_id = f"call_{uuid4().hex}"
            return
        if token_id == ids["eotc"] and state.function_active:
            state.function_active = False
            raw = self._decode(state.function_tokens)
            state.function_tokens.clear()
            try:
                calls = self._parse_calls(raw)
            except ValueError as exc:
                state.function_call_id = None
                yield {
                    "stage_role": "function",
                    "data_plane_request_id": request_id,
                    "error_code": "nemotron_function_call_parse_error",
                    "error": str(exc),
                }
                return
            if calls:
                state.tool_pending = True
                state.tool_drained_generation = state.function_response_generation
                state.tool_response_frame = None
                state.tool_reply_content_frame = None
            for index, call in enumerate(calls):
                yield {
                    "stage_role": "function",
                    "data_plane_request_id": request_id,
                    "function_call": True,
                    "call_id": (
                        state.function_call_id if index == 0 and state.function_call_id else f"call_{uuid4().hex}"
                    ),
                    "name": str(call["name"]),
                    "arguments": (
                        call.get("arguments")
                        if isinstance(call.get("arguments"), str)
                        else json.dumps(call.get("arguments", {}), separators=(",", ":"))
                    ),
                }
            state.function_call_id = None
            return
        if state.function_active and token_id != ids["pad"]:
            state.function_tokens.append(token_id)

    @staticmethod
    def _parse_calls(value: str) -> list[dict[str, object]]:
        text = value.strip()
        if "<TOOLCALL>" in text:
            text = text.split("<TOOLCALL>", 1)[1]
        if "</TOOLCALL>" in text:
            text = text.split("</TOOLCALL>", 1)[0]
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("Nemotron VoiceChat produced malformed function-call JSON") from exc
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("Nemotron VoiceChat function-call payload must be a non-empty object or list")
        calls: list[dict[str, object]] = []
        for item in parsed:
            if not isinstance(item, dict):
                raise ValueError("Nemotron VoiceChat function-call entries must be objects")
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Nemotron VoiceChat function-call entries require a non-empty name")
            arguments = item.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    decoded_arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ValueError("Nemotron VoiceChat function-call arguments contain malformed JSON") from exc
                if not isinstance(decoded_arguments, dict):
                    raise ValueError("Nemotron VoiceChat function-call arguments must encode a JSON object")
            elif not isinstance(arguments, dict):
                raise ValueError("Nemotron VoiceChat function-call arguments must be a JSON object")
            calls.append({"name": name.strip(), "arguments": arguments})
        return calls


__all__ = [
    "NemotronVoiceChatDataPlaneContext",
    "NemotronVoiceChatDataPlaneSession",
]
