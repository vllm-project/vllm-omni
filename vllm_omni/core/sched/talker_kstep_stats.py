# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in, scheduler-local accounting for the MiniCPM-o Talker."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass
class TalkerKStepStats:
    """Count dispatch widths, not emitted codec codes (which can stop early)."""

    interval: int
    steps: int = 0
    frames: int = 0
    dynamic_single: int = 0
    fallbacks: Counter[str] = field(default_factory=Counter)
    paths: Counter[str] = field(default_factory=Counter)
    cleared: dict[str, str] = field(default_factory=dict)
    context_limited: set[str] = field(default_factory=set)

    def reset_guard(self) -> None:
        self.cleared.clear()
        self.context_limited.clear()

    def _record_single(self, output: SchedulerOutput, requests: Mapping[str, Request], rewrite: str | None) -> bool:
        single = prefill = wide = limited = False
        cleared = None
        for rid, n in output.num_scheduled_tokens.items():
            req = requests[rid]
            if req.num_computed_tokens < len(req.prompt_token_ids or ()):
                prefill = True
                continue
            cleared = cleared or self.cleared.get(rid)
            limited |= rid in self.context_limited
            single |= n == 1
            wide |= n > 1
        if not single:
            return False
        if rewrite == "dynamic_single" and not prefill and not wide:
            self.dynamic_single += 1
            return True

        post = rewrite if rewrite != "dynamic_single" else None
        if cleared:
            path = f"pre_clear+{post}" if post else "pre_clear"
        else:
            path = post or "no_change"
        self.paths[path] += 1
        if prefill:
            reason = "mixed_prefill"
        elif limited:
            reason = "context_limit"
        elif wide:
            reason = "span_mismatch"
        else:
            reason = cleared or ("span_mismatch" if post else "no_drafts")
        self.fallbacks[reason] += 1
        return True

    def record(self, output: SchedulerOutput, requests: Mapping[str, Request], rewrite: str | None) -> None:
        drafts = output.scheduled_spec_decode_tokens
        if drafts:
            width = 1 + len(next(iter(drafts.values())))
        else:
            width = 1 if self._record_single(output, requests, rewrite) else 0
        self.reset_guard()
        if not width:
            return

        self.steps += 1
        self.frames += width
        if self.steps % self.interval == 0:
            logger.info(
                "[kstep] decode_steps=%d scheduled_frames=%d frames_per_step=%.3f "
                "dynamic_single=%d fallbacks=%s paths=%s",
                self.steps,
                self.frames,
                self.frames / self.steps,
                self.dynamic_single,
                dict(self.fallbacks),
                dict(self.paths),
            )
