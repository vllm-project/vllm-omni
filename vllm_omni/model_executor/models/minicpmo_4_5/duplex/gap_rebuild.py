# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Rebuild a trimmed Stage-0 window in the pause after an answer instead of before one.

A trim that cannot move whole KV pages rebuilds the retained window: one prefill of every kept row. The base policy
runs it in front of the unit that crossed the high watermark, so that unit's answer waits for it.
:class:`MiniCPMO45GapWindowPolicy` answers that unit with the long context first, and drops the same units as soon as
the session is parked. The rebuild stops one row short of the prompt's last token, which waits for the next unit as it
does after any answer, so nothing is sampled and nothing is reported.

Which units go and which rows stay is the base policy's decision in both cases. Only the time of the rebuild differs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from vllm_omni.core.sched.window_policy import WindowOperation, duplex_window_replay_enabled
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
    MiniCPMO45SchedulerWindowPolicy,
    duplex_stage0_session_id,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import (
    basic_window_eviction,
    record_window_eviction,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request, StreamingUpdate

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler


def _duplex_of(owner: object) -> dict:
    info = getattr(owner, "model_intermediate_buffer", None)
    duplex = info.get("duplex") if isinstance(info, dict) else None
    return duplex if isinstance(duplex, dict) else {}


class MiniCPMO45GapWindowPolicy(MiniCPMO45SchedulerWindowPolicy):
    """The MiniCPM-o 4.5 window policy with rebuilds moved to the pause after the answer."""

    def __init__(self) -> None:
        super().__init__()
        self._trims: list[WindowOperation] = []

    def _deferrable_length(self, scheduler: OmniARScheduler, request: Request, update: StreamingUpdate) -> int:
        """The longest prompt that still leaves room for a full answer, or 0 when the trim cannot wait.

        It cannot when the unit recomputes every row anyway after a preemption, when an earlier trim is still due
        because this unit was queued before the last answer ended, and for rows ``apply_deferred_trim`` does not
        carry: scored spans, tool results and Sage's audio markers. With prefix caching, cached pages could cover
        the whole rebuild and leave it nothing to run.
        """
        duplex = _duplex_of(update)
        runtime = duplex.get("runtime_config") or {}
        window = runtime.get("duplex_window_config") or {}
        if (
            not duplex_window_replay_enabled(update.model_intermediate_buffer)
            or request.num_computed_tokens == 0
            or getattr(request, "_minicpmo45_trim_due", False)
            or window.get("basic_dual_span")
            or runtime.get("duplex_preserve_tool_frames")
            or runtime.get("duplex_wrap_unit_audio_markers")
            or getattr(request, "_duplex_archived_tool_lengths", None)
            or any(unit.get("tool_lengths") for unit in getattr(request, "_minicpmo45_window_units", ()))
            or getattr(getattr(scheduler, "cache_config", None), "enable_prefix_caching", False)
            or getattr(scheduler, "connector", None) is not None
        ):
            return 0
        answer = getattr(update.sampling_params, "max_tokens", None)
        if answer is None:
            return 0
        return int(scheduler.max_model_len) - scheduler._streaming_sample_room() - int(answer)

    def apply_deferred_trim(self, request: Request) -> tuple[int, int] | None:
        """Drop the units the base policy would have dropped with this unit, and tell the worker.

        While the worker has not seen the unit, the plan travels with it. Afterwards it is a window operation of the
        next step. The buffer is replaced, not edited: the transport may still hold it.
        """
        if not getattr(request, "_minicpmo45_trim_due", False):
            return None
        request._minicpmo45_trim_due = False
        duplex = dict(_duplex_of(request))
        runtime = duplex["runtime_config"]
        units = request._minicpmo45_window_units
        drop, rows = basic_window_eviction(units, request.num_prompt_tokens, runtime["duplex_window_config"]) or (0, 0)
        if not drop:
            return None
        floor = duplex.get("playback_rollback_floor_seq")
        plan: dict[str, Any] = {
            "replace": True,
            "mode": "basic",
            "drop_units": drop,
            "dropped_tokens": rows,
            "previous_token_ids": [],
            "previous_marker_token_ids": [],
            "replacement_prompt_len": request.num_prompt_tokens - rows,
        }
        record_window_eviction(request, units[:drop], duplex["seq"] if floor is None else floor, [])
        request._minicpmo45_window_units = units[drop:]
        request._minicpmo45_window_open_start -= rows
        duplex["open_input_start"] = request._minicpmo45_window_open_start
        if getattr(request, "_minicpmo45_window_snapshot", None) is not None:
            duplex["stage0_window"] = {**duplex["stage0_window"], **plan}
        else:
            settled = getattr(request, "_minicpmo45_settled", None)
            if settled is not None and settled["seq"] == duplex["seq"]:
                request._minicpmo45_settled = {
                    **settled,
                    "units": settled["units"][drop:],
                    "start": settled["start"] - rows,
                }
            if floor is not None:
                plan["playback_rollback_floor_seq"] = floor
            session_id = duplex_stage0_session_id(request.request_id) or ""
            self._trims.append(WindowOperation("trim", session_id, request.request_id, plan=plan))
        request.model_intermediate_buffer = {**request.model_intermediate_buffer, "duplex": duplex}
        return int(runtime["duplex_first_append_context_tokens"]), rows

    def on_schedule(self, requests: Mapping[str, Request], output: SchedulerOutput) -> list[WindowOperation]:
        """Trims go first, so a session that ends in this step leaves the window its trim already cut."""
        trims, self._trims = self._trims, []
        return [*trims, *super().on_schedule(requests, output)]
