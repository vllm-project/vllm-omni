# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional stage-owned policy for streaming request windows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request, StreamingUpdate

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler


def duplex_window_replay_enabled(intermediate_buffer: object) -> bool:
    """Respect a model's server-owned opt-out without disabling in-request trimming."""
    duplex = intermediate_buffer.get("duplex") if isinstance(intermediate_buffer, dict) else None
    return not isinstance(duplex, dict) or duplex.get("session_window_replay") is not False


class WindowCut(NamedTuple):
    """A settled input range and the generated/closing tokens to replay after it."""

    seq: int
    start: int
    rows: int
    accepted_ids: tuple[int, ...]
    trailing_ids: tuple[int, ...]


class WindowOperation(NamedTuple):
    """An ordered worker instruction, applied before finished-request cleanup.

    Keep captures a finished request. Restore binds its accepted cut to an
    identified successor. Hand and drop deliver or expire a bounded offer.
    Trim applies a plan to the window of a live request before the step that rebuilds it.
    """

    kind: Literal["keep", "hand", "drop", "restore", "trim"]
    session_id: str
    request_id: str = ""
    cut: WindowCut | None = None
    source_request_id: str = ""
    plan: dict[str, Any] | None = None


class SchedulerWindowPolicy(Protocol):
    def release_session(self, session_id: str) -> None:
        """Release retained request windows on logical session teardown."""
        ...

    def superseded_by(self, request: Request, live: Mapping[str, Request]) -> list[str]:
        """Identify older response epochs fenced by this admission."""
        ...

    def prepare_admission(self, request: Request, max_prompt_len: int) -> int | None:
        """Prepare the initial prefill, or return its required length if it cannot fit."""
        ...

    def observe_progress(self, request: Request) -> None:
        """Observe settled model inputs and accepted samples before segment rollover."""
        ...

    def prepare_append(
        self,
        scheduler: OmniARScheduler,
        request: Request,
        update: StreamingUpdate,
        *,
        segment_output_ids: list[int],
        completed_terminator: int | None,
    ) -> int | None:
        """Prepare the append, returning the projected length if it replaces the prompt."""
        ...

    def apply_deferred_trim(self, request: Request) -> tuple[int, int] | None:
        """Apply a trim that ``prepare_append`` put off: the first row to drop and how many, or None.

        The policy updates its own records and the worker's. The scheduler then removes the rows from the request's
        tokens, frees its pages and recomputes the rest. It asks for a request that it has just parked, or that
        waits for KV pages. A policy that never puts a trim off can leave this method out.
        """
        ...

    def before_finish(self, requests: Mapping[str, Request], request_ids: Iterable[str], *, aborted: bool) -> None:
        """Observe live requests before upstream releases them."""
        ...

    def before_book(self, requests: Mapping[str, Request], output: SchedulerOutput) -> None:
        """Commit snapshots for the final scheduled spans before upstream books them."""
        ...

    def on_schedule(self, requests: Mapping[str, Request], output: SchedulerOutput) -> list[WindowOperation]:
        """Return this dispatch's worker operations in application order, including finish-only steps."""
        ...
