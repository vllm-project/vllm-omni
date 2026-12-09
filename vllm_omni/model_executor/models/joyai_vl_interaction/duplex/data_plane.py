# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Completed JoyAI actions and Code2Wav audio on the unified duplex event stream."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from time import monotonic

import numpy as np
from vllm.logger import init_logger

from vllm_omni.engine.duplex.contracts import duplex_resource_request_belongs_to_session
from vllm_omni.engine.duplex.plugin import DefaultDuplexModelSessionState, DuplexDataPlane, DuplexDataPlaneContext
from vllm_omni.engine.duplex.visual_memory import (
    EncodedVisualImage,
    VisualMemory,
    VisualMemorySource,
)
from vllm_omni.model_executor.common.request_outputs import sample_rate_hz
from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.delegation import (
    DELEGATION_TOOL_NAME,
    delegation_arguments,
)
from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.input import JoyAIFrameBuffer
from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.memory import (
    RECENT_MESSAGES,
    SUMMARY_CHUNK_MESSAGES,
    JoyAISummaryMemory,
)
from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.output_parser import Action, ParsedAction, parse_action
from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.sentence_tts import (
    spoken_text_ready,
)
from vllm_omni.sample_rate import MissingSampleRateError

logger = init_logger(__name__)


@dataclass(frozen=True)
class ResponseReference:
    item_id: str
    time_s: float
    source_frame_id: int


@dataclass(frozen=True)
class QueryReference:
    # None identifies initial_user_text, which has no conversation item.
    item_id: str | None
    text_digest: str
    time_s: float
    first_frame_id: int
    responses: tuple[ResponseReference, ...] = ()


@dataclass(frozen=True)
class WorkingObservation:
    """Accepted visual input order; frame pixels and played answers have other owners."""

    request_id: str
    frame_ids: tuple[int, ...]
    query: str
    query_index: int = -1
    silent: bool = False
    query_item_id: str | None = None
    history_anchor_item_ids: tuple[str, ...] = ()
    response_item_id: str | None = None
    transcript_item_id: str | None = None
    user_item_sources: tuple[tuple[str, int], ...] = ()


@dataclass
class JoyAISessionState(DefaultDuplexModelSessionState):
    audio_buffer: JoyAIFrameBuffer = field(default_factory=JoyAIFrameBuffer)
    frames: list[str] = field(default_factory=list)
    conversation_images: tuple[str, ...] = ()
    last_response_text: str = ""
    memory: JoyAISummaryMemory = field(default_factory=JoyAISummaryMemory)
    visual_memory: VisualMemory = field(default_factory=VisualMemory)
    visual_source: VisualMemorySource | None = None
    observations: list[WorkingObservation] = field(default_factory=list)
    queries: list[QueryReference] = field(default_factory=list)
    closed_frame_id: int = -1


def advance_chunk(*, current: object, spoken: bool, has_camera: bool) -> tuple[str, bool]:
    """Return the ``(chunk id, spoken)`` pair the next observation belongs to.

    JoyAI answers the goal of the current chunk and keeps that answer as the
    goal until the chunk closes. The chunk closes when a reply of it stored
    text and the next observation arrives with a new camera frame: that is the
    same point at which the retained-answer deduplication lets a reply be
    repeated.

    The pair lives in the session runtime config, not on a plugin-level slot:
    one plugin instance serves every session of a deployment, so a shared slot
    would let one session advance another session's chunk.
    """
    chunk = current if isinstance(current, str) and current else "chunk-0"
    if not spoken or not has_camera:
        return chunk, spoken
    index = chunk.removeprefix("chunk-")
    next_index = int(index) + 1 if index.isdigit() else 1
    return f"chunk-{next_index}", False


@dataclass
class Observation:
    state: JoyAISessionState | None = None
    frames: list[str] = field(default_factory=list)
    conversation_images: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ("text", "audio")
    previous_response: str = ""
    new_frames: list[tuple[EncodedVisualImage, int]] = field(default_factory=list)
    frame_time_s: float = 0.0
    query: str = ""
    query_index: int = -1
    query_item_id: str | None = None
    history_anchor_item_ids: tuple[str, ...] = ()
    visual_generation: int = 0
    delegation_tools: bool = False
    chunk_id: str | None = None
    text_sent: bool = False
    audio_sent: bool = False
    text_emitted: str = ""
    # Cumulative action text. DELTA sampling gives each output only the new
    # piece and attaches ``cumulative_text`` at finish, so the projector owns
    # the running buffer that ``</response>`` and the spoken text are read from.
    raw_text: str = ""
    absorbed_key: tuple[object, ...] | None = None
    stage0_outputs: int = 0
    stage0_first_at: float = 0.0
    begin_at: float = 0.0
    call_sent: bool = False
    response_text: str = ""
    query_reference: QueryReference | None = None
    response_frame_id: int = -1
    response_time_s: float = 0.0
    transcript_item_id: str | None = None
    user_item_sources: tuple[tuple[str, int], ...] = ()

    def absorb(self, output: object) -> tuple[str, bool]:
        """Fold one stage output into the cumulative action text.

        DELTA sampling gives each output only the new piece while
        ``cumulative_token_ids`` keeps growing; CUMULATIVE/FINAL_ONLY carry the
        whole text. Idempotent per output, so ``decide_output`` and the
        projector can both fold the same output.
        """
        finished = bool(getattr(output, "finished", False))
        completion = next(iter(getattr(output, "outputs", None) or ()), None)
        cumulative_text = getattr(completion, "cumulative_text", None)
        if not (isinstance(cumulative_text, str) and cumulative_text):
            cumulative_text = None
        piece = cumulative_text or getattr(completion, "text", "")
        piece = piece if isinstance(piece, str) else ""
        cumulative_ids = getattr(completion, "cumulative_token_ids", None)
        token_ids = getattr(completion, "token_ids", None)
        key = (
            len(cumulative_ids) if isinstance(cumulative_ids, list) else None,
            len(token_ids) if isinstance(token_ids, list) else None,
            len(piece),
            piece[:16],
        )
        if key == self.absorbed_key:
            return self.raw_text, finished
        self.absorbed_key = key
        if cumulative_text is not None:
            # The finish delta carries the whole text, not an increment.
            self.raw_text = cumulative_text
            return self.raw_text, finished
        is_delta = (
            isinstance(cumulative_ids, list) and isinstance(token_ids, list) and len(cumulative_ids) > len(token_ids)
        )
        if is_delta:
            self.raw_text = self.raw_text + piece
        elif piece:
            self.raw_text = piece
        return self.raw_text, finished

    def parse(self, output: object) -> ParsedAction:
        raw, _ = self.absorb(output)
        return parse_action(raw)

    def is_repeat(self, action: ParsedAction) -> bool:
        return action.action is Action.RESPONSE and action.text == self.previous_response


class JoyAIDataPlane(DuplexDataPlane):
    joyai_stage_id = 0
    audio_stage_id = 2

    def __init__(self, encode_audio: Callable[..., str]) -> None:
        self.encode_audio = encode_audio
        self.requests: dict[str, Observation] = {}

    def begin_request(self, request_id: str) -> None:
        observation = self.requests.setdefault(request_id, Observation())
        observation.begin_at = monotonic()

    def is_terminal(self, request_id: str | None) -> bool:
        return request_id is not None and request_id not in self.requests

    def mark_terminal(self, request_id: str) -> None:
        self.requests.pop(request_id, None)

    def close_stream(self, request_id: str) -> None:
        self.requests.pop(request_id, None)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        for request_id in list(self.requests):
            if duplex_resource_request_belongs_to_session(request_id, session_id):
                self.close_stream(request_id)

    def project(self, result: object, *, context: DuplexDataPlaneContext | None = None) -> Iterator[dict[str, object]]:
        if not isinstance(result, dict):
            return
        context = context or DuplexDataPlaneContext()
        for output in result.get("data_plane_outputs", ()):
            request_id = output.request_id
            observation = self.requests.get(request_id)
            if observation is None:
                continue
            stage_id = output.stage_id
            event = {
                "supported": True,
                "data_plane_request_id": request_id,
                "model_turn_id": context.active_response_turn_id
                if context.active_response_turn_id is not None
                else context.turn_id,
                "text": "",
                "audio_data": "",
                "audio_format": context.response_format,
                "end_of_turn": False,
            }
            if stage_id == self.joyai_stage_id:
                raw, finished = observation.absorb(output)
                now = monotonic()
                if not observation.stage0_outputs:
                    observation.stage0_first_at = now
                observation.stage0_outputs += 1
                logger.debug(
                    "[JoyAI] stage0 out n=%d begin+%dms span=%dms raw_len=%d finished=%s",
                    observation.stage0_outputs,
                    int((now - observation.begin_at) * 1000) if observation.begin_at else -1,
                    int((now - observation.stage0_first_at) * 1000),
                    len(raw),
                    finished,
                )
                # Mid-generation only a ready action may be shown; at finish the
                # silence/delegation terminal paths still have to run.
                if not finished and not spoken_text_ready(raw, finished=False):
                    continue
                action = observation.parse(output)
                if observation.delegation_tools and action.action is Action.DELEGATE:
                    # The call is one result of its own: the recognised call
                    # short-circuits the rest of this output, so a spoken note
                    # is projected separately and may still enter TTS.
                    yield from self._project_delegation(observation, action, event, context, finished=finished)
                    continue
                if observation.text_sent:
                    continue
                if action.action is Action.DELEGATE:
                    observation.text_sent = True
                    event.update(
                        error_code="unsupported_tool_call",
                        error="JoyAI delegation requires the session to declare the delegate tool",
                        end_of_turn=True,
                    )
                    # A turn that ends at JoyAI never reaches the Talker, so nothing feeds the
                    # Code2Wav request async-chunk prewarmed at submit; abort it.
                    event["abort_data_plane_request"] = True
                    yield event
                    continue
                if action.action is Action.SILENCE or (finished and (not action.text or observation.is_repeat(action))):
                    observation.text_sent = True
                    # Match JoyVLPolicy: genuine silence resets deduplication;
                    # suppressing a repeat keeps the last spoken response.
                    if observation.state is not None and not observation.is_repeat(action):
                        observation.state.last_response_text = ""
                    # Keep the model's silent decision next to its accepted
                    # visual input. Spoken Q&A continues to come exclusively
                    # from the Session's playback-committed conversation.
                    if (
                        observation.state is not None
                        and observation.visual_generation == observation.state.visual_memory.generation
                    ):
                        observation.state.observations = [
                            replace(item, silent=True) if item.request_id == request_id else item
                            for item in observation.state.observations
                        ]
                    # A completed observation, not a resumable LISTEN unit:
                    # the ordinary terminal path advances the turn identity.
                    event["end_of_turn"] = True
                    # A turn that ends at JoyAI never reaches the Talker, so nothing feeds the
                    # Code2Wav request async-chunk prewarmed at submit; abort it.
                    event["abort_data_plane_request"] = True
                    yield event
                    continue
                spoken = action.text
                emitted = observation.text_emitted
                delta = spoken[len(emitted) :] if spoken.startswith(emitted) else spoken
                if not delta and not finished:
                    continue
                if not finished and observation.previous_response and observation.previous_response.startswith(spoken):
                    # Still a prefix of the previous answer: it may finish as a
                    # repeat, which the turn suppresses. Do not type it yet.
                    continue
                observation.text_emitted = spoken
                if finished:
                    observation.text_sent = True
                observation.response_text = spoken
                if (
                    observation.state is not None
                    and observation.visual_generation == observation.state.visual_memory.generation
                    and context.active_response_id is not None
                ):
                    # Resolve only the Session's committed portion when a
                    # later prompt is built; generated speech may be unheard.
                    observation.state.observations = [
                        replace(item, response_item_id=f"item_{context.active_response_id}")
                        if item.request_id == request_id
                        else item
                        for item in observation.state.observations
                    ]
                    if finished and observation.query_reference is not None:
                        # Streaming deltas used to append this once per token.
                        # The query window is 16 slots; copies of the current
                        # answer would evict earlier replies and be rendered
                        # repeatedly in ``_archived_qa_prefix``.
                        item_id = f"item_{context.active_response_id}"
                        response = ResponseReference(
                            item_id,
                            observation.response_time_s,
                            observation.response_frame_id,
                        )
                        queries: list[QueryReference] = []
                        for query in observation.state.queries:
                            if (query.item_id, query.text_digest) != (
                                observation.query_reference.item_id,
                                observation.query_reference.text_digest,
                            ):
                                queries.append(query)
                                continue
                            if any(item.item_id == item_id for item in query.responses):
                                queries.append(query)
                                continue
                            queries.append(
                                replace(
                                    query,
                                    responses=(*query.responses, response)[
                                        -(RECENT_MESSAGES + SUMMARY_CHUNK_MESSAGES) :
                                    ],
                                )
                            )
                        observation.state.queries = queries
                event["text"] = delta
                if finished:
                    event["model_context_text"] = spoken
                event["text_requires_complete_audio"] = "audio" in context.modalities
                if finished and "audio" not in observation.modalities:
                    event["end_of_turn"] = True
                    if observation.state is not None:
                        observation.state.last_response_text = spoken
                # A turn that ends at JoyAI never reaches the Talker, so nothing feeds the
                # Code2Wav request async-chunk prewarmed at submit; abort it.
                event["abort_data_plane_request"] = event["end_of_turn"]
                yield event
            elif stage_id == self.audio_stage_id:
                completion = next(iter(output.outputs or ()), None)
                mm = output.multimodal_output or getattr(completion, "multimodal_output", None) or {}
                audio = mm.get("audio") if isinstance(mm, Mapping) else None
                if audio is None and not output.finished:
                    continue
                rate = sample_rate_hz(mm) if isinstance(mm, Mapping) else None
                chunks = [] if audio is None else audio if isinstance(audio, (list, tuple)) else [audio]
                arrays = [
                    np.asarray(
                        chunk.detach().float().cpu().numpy() if hasattr(chunk, "detach") else chunk, dtype=np.float32
                    ).reshape(-1)
                    for chunk in chunks
                ]
                samples = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.float32)
                # Streamed (DELTA) outputs carry only new samples; the final one may be empty.
                # Sentence TTS keeps Code2Wav open across Talker stops; finished is the
                # close_only sentinel and is therefore the duplex turn end.
                observation.audio_sent |= bool(samples.size)
                if output.finished and not observation.audio_sent:
                    event.update(
                        error_code="missing_audio", error="JoyAI Code2Wav completed without audio", end_of_turn=True
                    )
                    yield event
                    continue
                if not output.finished and not samples.size:
                    continue
                if output.finished and observation.state is not None:
                    observation.state.last_response_text = observation.response_text
                has_audio = bool(samples.size) and "audio" in context.modalities
                if has_audio and rate is None:
                    # Zero-audio sparse steps legally carry no rate; audio without one is a producer bug.
                    raise MissingSampleRateError(
                        "JoyAI duplex audio carried no sample rate; the model must emit 'sr' on its multimodal output"
                    )
                event.update(
                    audio_data=self.encode_audio(samples, rate, context.response_format, context.speed)
                    if has_audio
                    else "",
                    sample_rate_hz=rate,
                    audio_duration_ms=samples.size * 1000 / rate if has_audio else 0.0,
                    audio_complete=bool(output.finished),
                    text_requires_complete_audio="audio" in context.modalities,
                    end_of_turn=bool(output.finished),
                )
                yield event

    def _project_delegation(
        self,
        observation: Observation,
        action: ParsedAction,
        event: dict[str, object],
        context: DuplexDataPlaneContext,
        *,
        finished: bool,
    ) -> Iterator[dict[str, object]]:
        """Project a delegated action as streamed note deltas, then one call.

        ``</delegation>`` can appear before the question is finished. Publishing
        the call then would set ``call_sent`` on an empty or partial question,
        so later tokens never reach the solver. Mid-generation only the spoken
        note is shown; the call is published at finish. The shared call handler
        returns before the response lifecycle, so a note-free call still owes
        the observation an empty terminal. A note that was already fully
        streamed owes the same lifecycle event even when the finish delta is
        empty: otherwise a text-only session never emits ``response.done``.
        """
        spoken = action.text or ""
        emitted = observation.text_emitted
        delta = spoken[len(emitted) :] if spoken.startswith(emitted) else spoken
        audio = "audio" in context.modalities

        def spoken_note() -> dict[str, object]:
            item = dict(event)
            item.update(
                text=delta,
                model_context_text=spoken,
                # The call already ended the turn; only a text-only observation
                # has no audio stage left to produce the terminal.
                end_of_turn=not audio,
                # Without this the session would commit the note as spoken history
                # when its audio never completed, e.g. a cancel between projection
                # and the first Code2Wav output.
                text_requires_complete_audio=audio,
                # A note that ends the turn here skips the Talker: free the prewarmed Code2Wav request.
                abort_data_plane_request=not audio,
            )
            return item

        if not finished:
            if observation.call_sent or not delta:
                return
            observation.text_emitted = spoken
            observation.response_text = spoken
            note_event = dict(event)
            note_event.update(
                text=delta,
                end_of_turn=False,
                text_requires_complete_audio=audio,
                abort_data_plane_request=False,
            )
            yield note_event
            return
        if observation.call_sent:
            return
        arguments = delegation_arguments(action)
        observation.call_sent = True
        observation.text_sent = True
        observation.response_text = spoken
        if delta:
            observation.text_emitted = spoken
        if arguments is None:
            # Nothing to hand over: the note is an ordinary observation and no
            # call is exposed.
            if not spoken:
                note_event = dict(event)
                note_event.update(
                    text="",
                    model_context_text="",
                    end_of_turn=True,
                    text_requires_complete_audio=False,
                    abort_data_plane_request=True,
                )
                yield note_event
                return
            # Streamed notes still need the finish lifecycle when there is no
            # new delta; ``spoken_note`` keeps audio from aborting Code2Wav.
            yield spoken_note()
            return
        call_event = dict(event)
        call_event["end_of_turn"] = True
        call_event["joyai_function_call"] = {
            "call_id": f"call_{uuid.uuid4().hex}",
            "name": DELEGATION_TOOL_NAME,
            "arguments": arguments,
        }
        yield call_event
        if spoken:
            yield spoken_note()
            return
        # A note-free call still ends its observation. The call result above is
        # published, but nothing else of this output will produce a terminal.
        terminal_event = dict(event)
        terminal_event.update(
            text="",
            model_context_text="",
            end_of_turn=True,
            text_requires_complete_audio=False,
            # No note means no Talker: free the prewarmed Code2Wav request.
            abort_data_plane_request=True,
        )
        yield terminal_event
