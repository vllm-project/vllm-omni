# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Turn-priority scheduler policy for MiniCPM-o 5.5 duplex (no sliding-window replay)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from vllm.v1.request import RequestStatus

from vllm_omni.model_executor.common.duplex.payload import payload_audio
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
    duplex_continuation_priority,
    duplex_prefer_decode,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request, StreamingUpdate

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
    from vllm_omni.core.sched.window_policy import WindowOperation

TURN_TOKEN_IDS_KEY = "minicpmo55_turn_token_ids"


def _advance_turn_state(
    ended: bool,
    pending_speech: bool,
    tokens: Iterable[int],
    *,
    speak: int,
    turn_eos: int,
    spoken_end: int | None = None,
) -> tuple[bool, bool]:
    for token in tokens:
        if spoken_end is not None and token == spoken_end:
            break
        if token == speak:
            ended = False
            pending_speech = False
        elif token == turn_eos:
            ended = True
            pending_speech = False
    return ended, pending_speech


class MiniCPMO55SchedulerPolicy:
    """Track MiniCPM-o 5.5 turn state for continuation prioritization without KV windowing."""

    def release_session(self, session_id: str) -> None:
        del session_id

    def superseded_by(self, request: Request, live: Mapping[str, Request]) -> list[str]:
        del request, live
        return []

    def prepare_admission(self, request: Request, max_prompt_len: int) -> int | None:
        del request, max_prompt_len
        return None

    def before_finish(self, requests: Mapping[str, Request], request_ids: Iterable[str], *, aborted: bool) -> None:
        del requests, request_ids, aborted

    def before_book(self, requests: Mapping[str, Request], output: SchedulerOutput) -> None:
        del requests, output

    def on_schedule(self, requests: Mapping[str, Request], output: SchedulerOutput) -> list[WindowOperation]:
        del requests, output
        return []

    @staticmethod
    def _record_segment(request: Request, tokens: Iterable[int]) -> None:
        info = getattr(request, "model_intermediate_buffer", None)
        duplex = info.get("duplex") if isinstance(info, dict) else None
        if not isinstance(duplex, dict) or not duplex.get("data_plane"):
            return
        cfg = duplex.get("runtime_config")
        ids = cfg.get(TURN_TOKEN_IDS_KEY) if isinstance(cfg, dict) else None
        if not isinstance(ids, dict):
            return
        speak, turn_eos = ids.get("speak"), ids.get("turn_eos")
        if type(speak) is not int or type(turn_eos) is not int:
            return
        seq = duplex.get("seq")
        prior = getattr(request, "_minicpmo55_settled_turn", None)
        payload = duplex.get("payload") or {}
        if prior is None or prior[0] != seq:
            if prior is None:
                seeded = bool(cfg.get("initial_user_text"))
                ended, pending_speech = not seeded, seeded
            else:
                _, ended, pending_speech = prior
            if (
                payload.get("is_speech") is True
                or payload.get("open_assistant_turn") is True
                or (payload.get("video_frames") and payload_audio(payload) is None)
            ):
                pending_speech = True
            request._minicpmo55_turn_at_start = (ended, pending_speech)
        ended, pending_speech = request._minicpmo55_turn_at_start
        spoken_end = ids.get("spoken_end")
        ended, pending_speech = _advance_turn_state(
            ended,
            pending_speech,
            tokens,
            speak=speak,
            turn_eos=turn_eos,
            spoken_end=spoken_end if type(spoken_end) is int else None,
        )
        request._minicpmo55_settled_turn = (seq, ended, pending_speech)

    @classmethod
    def observe_progress(cls, request: Request) -> None:
        settled = min(request.num_computed_tokens - request.num_in_flight_tokens, request.num_tokens)
        if settled < request.num_prompt_tokens:
            return
        generated = request._all_token_ids[request.num_prompt_tokens :]
        if request.is_finished() or request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            accepted = generated
        else:
            consumed = min(len(generated), max(0, settled - request.num_prompt_tokens))
            accepted = generated[:consumed]
        cls._record_segment(request, accepted)

    @classmethod
    def prepare_append(
        cls,
        scheduler: OmniARScheduler,
        request: Request,
        update: StreamingUpdate,
        *,
        segment_output_ids: list[int],
        completed_terminator: int | None,
    ) -> int | None:
        del scheduler, update
        tokens = [*segment_output_ids, completed_terminator] if completed_terminator is not None else segment_output_ids
        cls._record_segment(request, tokens)
        return None

    @staticmethod
    def continuation_priority(request: Request) -> tuple[int, float] | None:
        settled = getattr(request, "_minicpmo55_settled_turn", None)
        if settled is not None:
            _, ended, pending_speech = settled
            return duplex_continuation_priority(
                request,
                current_turn_ended=ended,
                pending_speech_context=pending_speech,
            )
        return duplex_continuation_priority(request)

    @classmethod
    def prefer_decode(cls, running: int, ready: Iterable[Request]) -> bool:
        return duplex_prefer_decode(cls.continuation_priority, running, ready)
