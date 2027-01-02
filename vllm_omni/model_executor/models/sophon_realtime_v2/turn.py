# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Turn-taking of Sophon-Realtime v2: a pure state machine, with no network and no event loop.

The session feeds 16 kHz mono float32 audio and the answers to the turn question; the policy returns actions for the
session to carry out, in order. Every reply the policy decides on is a plain dict (the reply record); the session
attaches its own task to it and calls reply_done(record) when the reply ends. The policy keeps record["released"],
["gen"], ["frames"], ["t_rel"], ["wait"], ["why_rel"] and ["merged"]; the session may set record["sent"] (seconds of
reply audio sent, used only when merge_t <= 0) and record["said"] (what the reply has said so far).

Actions (tuples, the first element is the kind):
  ("speech_started",)                 the user started speaking
  ("start", record)                   prepare a reply for the current utterance; it is not released yet
  ("stop", record, why)               cancel a reply (why: resumed | stale | barge_in | new_response | side | ...)
  ("ask", threshold, gen, frames)     ask the turn question on these frames; call answer(...) with the result
  ("release", record, why)            the turn is judged finished: the reply may speak
  ("drop_short", why, speech_ms)      a short sound over a playing reply was ignored
  ("long_voice", gen, speech_ms)      the user has spoken for max(barge_ms, 200) ms in this utterance (every voiced
  frame from then on)
  ("ask_side", gen, frames, said)     side gate: a voice over a playing reply reached barge_ms; ask the turn question
  now and call answer_side(...); the barge-in waits
  ("resume", record, cut)             side gate: the utterance was side talk or a backchannel over the reply it cut;
  record is a new, released reply that goes on from where cut["r"] stopped

Side gate (side_gate, off by default; needs the six-option turn question, whose answers give ps = P(side talk or
background)): a voice over a playing reply is put to the turn question at barge_ms before it stops the reply, and an
utterance judged side talk or a backchannel is dropped, never answered; a reply it cut goes on from where it stopped
(side_resume, within 15 s).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE_HZ = 16000
# 20 ms at 16 kHz
FRAME_SAMPLES = 320
FRAME_MS = 20.0
# Frames of audio kept before an utterance's onset
PRE_ROLL_FRAMES = 30
# A cut reply that side talk or a backchannel interrupted goes on within this many seconds
RESUME_WINDOW_S = 15.0
# The most frames an utterance keeps when a premature reply is merged back into it
MAX_MERGED_FRAMES = 6000

Record = dict[str, object]
Action = tuple[object, ...]


@dataclass(kw_only=True)
class TurnConfig:
    """Turn-taking parameters: seconds unless named in ms; thresholds are P(finished) from the turn question."""

    vad_min: float = 0.012
    vad_k: float = 3.5
    onset_frames: int = 5
    barge_ms: float = 450.0
    spec_at: float = 0.2
    spec_short: float = 0.05
    spec_min: float = 0.3
    long_s: float = 6.0
    checks: list[float] = field(default_factory=lambda: [0.2, 0.35, 0.5, 0.8, 1.3, 2.0])
    thresholds: list[float] = field(default_factory=lambda: [0.8, 0.7, 0.55, 0.4, 0.3, 0.2])
    fallback: float = 1.4
    merge_t: float = 2.0
    merge_s: float = 8.0
    side_gate: bool = False
    side_thr: float = 0.5
    side_thr_idle: float = 0.9
    side_resume: bool = True
    bc_drop: bool = True
    side_idle: bool = True


class TurnPolicy:
    def __init__(
        self,
        config: TurnConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.c = config or TurnConfig()
        self.now = clock
        self.noise = 0.003
        self.voiced = 0
        self.in_utt = False
        self.utt: list[np.ndarray] = []
        self.pre: list[np.ndarray] = []
        self.speech_ms = 0.0
        self.sil_ms = 0.0
        self.next_check = 0
        self.gen = 0
        self.asking = False
        self.reply: Record | None = None
        self.pend: Record | None = None
        self.rem = np.zeros(0, np.float32)
        self.t_sil = 0.0
        self.max_pf = 0.0
        # The generation and P(finished) of the newest answered turn question
        self.answered: tuple[int, float] = (-1, 0.0)
        self.side_utt = False
        self.side_asked = False
        self.side_wait = False
        self.cut: Record | None = None
        self.side_why: str | None = None

    # ---- session -> policy
    # ----------------------------------------------------------------------------------------------
    def feed(self, x: np.ndarray) -> list[Action]:
        """x: float32 samples at 16 kHz. Returns the actions for this audio, in order."""
        c = self.c
        out: list[Action] = []
        x = np.concatenate([self.rem, x])
        n = len(x) // FRAME_SAMPLES
        self.rem = x[n * FRAME_SAMPLES :]
        for k in range(n):
            f = x[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES]
            rms = float(np.sqrt(np.mean(f * f) + 1e-12))
            voiced = rms > max(c.vad_min, c.vad_k * self.noise)
            if not self.in_utt:
                self.listen_idle(f, rms, voiced, out)
                continue
            self.utt.append(f)
            if voiced:
                self.on_voice(out)
            else:
                if self.sil_ms == 0:
                    self.t_sil = self.now()
                self.sil_ms += FRAME_MS
            if self.speech_ms < 120:
                if self.sil_ms > 600:
                    self.in_utt = False
                    self.voiced = 0
                    self.pend = None
                continue
            sil = self.sil_ms / 1000
            spec_after = c.spec_at if self.speech_ms >= c.long_s * 1000 else c.spec_short
            if self.reply is None and sil >= spec_after and self.speech_ms >= c.spec_min * 1000:
                self.start(out)
            if not self.asking and self.next_check < len(c.checks) and sil >= c.checks[self.next_check]:
                threshold = c.thresholds[self.next_check]
                self.next_check += 1
                self.asking = True
                out.append(("ask", threshold, self.gen, list(self.utt)))
            if sil >= c.fallback:
                self.release(out, "fallback")
        return out

    def listen_idle(self, f: np.ndarray, rms: float, voiced: bool, out: list[Action]) -> None:
        """A frame outside an utterance: it may open one, or it updates the noise floor."""
        c = self.c
        self.pre.append(f)
        self.pre = self.pre[-PRE_ROLL_FRAMES:]
        if not voiced:
            self.voiced = 0
            self.noise = 0.98 * self.noise + 0.02 * min(rms, 0.05)
            return
        self.voiced += 1
        if self.voiced < c.onset_frames:
            return
        self.in_utt = True
        self.utt = list(self.pre)
        self.pre = []
        self.speech_ms = 60.0
        self.sil_ms = 0.0
        self.next_check = 0
        self.gen += 1
        self.max_pf = 0.0
        self.pend = None
        self.side_utt = False
        self.side_asked = False
        self.side_wait = False
        self.cut = None
        self.side_why = None
        is_playing = self.reply is not None and bool(self.reply.get("released"))
        if is_playing and c.barge_ms > 0:
            # Barge in only once the voice lasts barge_ms; speech_started is held back too.
            self.pend = self.reply
        else:
            out.append(("speech_started",))
            if is_playing:
                self.barge(out)

    def on_voice(self, out: list[Action]) -> None:
        """A voiced frame inside an utterance."""
        c = self.c
        if self.sil_ms > 0:
            self.gen += 1
            if self.reply is not None and not self.reply.get("released"):
                self.stop(out, "resumed")
        self.speech_ms += FRAME_MS
        self.sil_ms = 0.0
        self.next_check = 0
        if self.speech_ms >= max(c.barge_ms, 200.0):
            # The session stops a verbatim say the user talks over.
            out.append(("long_voice", self.gen, self.speech_ms))
        is_barge_due = self.pend is not None and self.speech_ms >= c.barge_ms
        if is_barge_due and c.side_gate and not self.side_asked:
            # Side gate: ask first; the barge-in waits for the answer (answer_side).
            self.side_asked = True
            self.side_wait = True
            said = str(self.pend.get("said") or "")
            out.append(("ask_side", self.gen, list(self.utt), said))
        if is_barge_due and not self.side_wait:
            out.append(("speech_started",))
            if self.reply is self.pend:
                self.barge(out)
            self.pend = None

    def answer(
        self,
        p: float | None,
        pb: float,
        threshold: float,
        gen: int,
        ps: float = 0.0,
        answered_before: bool = True,
    ) -> list[Action]:
        """The turn question came back: p = P(finished), pb = P(backchannel), ps = P(side talk), 0 with the four-option
        question; p is None if it failed. answered_before: the session has an answered turn (the side gate never
        drops a first turn)."""
        self.asking = False
        out: list[Action] = []
        c = self.c
        if p is None:
            return out
        self.max_pf = max(self.max_pf, p)
        self.answered = (gen, p)
        if c.side_gate and gen == self.gen and self.in_utt:
            # This utterance came over a reply.
            is_over = self.cut is not None or (self.reply is not None and bool(self.reply.get("released")))
            if is_over:
                is_side = ps >= c.side_thr
            else:
                is_side = c.side_idle and ps >= c.side_thr_idle and answered_before
            if ps > p and is_side:
                self.side_utt = True
                self.side_why = "side"
            if c.bc_drop and is_over and pb >= c.side_thr and pb > p and pb > ps:
                self.side_utt = True
                self.side_why = "backchannel"
            if self.side_utt and c.side_resume:
                self.side_resume(out)
                return out
        if gen == self.gen and self.in_utt and p >= threshold:
            self.release(out, "model")
        return out

    def answer_side(self, p: float | None, ps: float, gen: int) -> list[Action]:
        """The early side-gate question (ask_side) came back.

        p is None if it failed, and then the barge-in goes ahead.
        """
        out: list[Action] = []
        if gen != self.gen or not self.side_wait:
            return out
        self.side_wait = False
        if p is not None and ps >= self.c.side_thr and ps > p:
            self.side_utt = True
            self.side_why = "side_early"
            self.pend = None
        if self.pend is not None and self.speech_ms >= self.c.barge_ms:
            out.append(("speech_started",))
            if self.reply is self.pend:
                self.barge(out)
            self.pend = None
        return out

    def finished_now(self) -> float | None:
        """P(finished) from the newest turn question about the quiet the user is in now; None while none has been
        answered."""
        gen, p = self.answered
        return p if gen == self.gen and self.in_utt else None

    def release_now(self, why: str) -> list[Action]:
        """The client ends the turn (a commit, or response.create while the user speaks)."""
        out: list[Action] = []
        self.release(out, why)
        return out

    def start_external(self, record: Record) -> list[Action]:
        """A reply that bypasses turn-taking (response.create): record is already released."""
        out: list[Action] = []
        self.stop(out, "new_response")
        self.reply = record
        return out

    def cancel(self, why: str) -> list[Action]:
        out: list[Action] = []
        self.stop(out, why)
        return out

    def uncommitted_samples(self) -> int:
        """Samples of the user's audio not yet in a released turn: the utterance being heard and the part of a frame not
        yet listened to."""
        frames = self.utt if self.in_utt else []
        return sum(len(frame) for frame in frames) + len(self.rem)

    def clear(self) -> list[Action]:
        """The client clears its input buffer: the utterance not yet released is dropped, with the reply begun on it;
        answers to the turn questions already asked about it are ignored."""
        out: list[Action] = []
        if self.reply is not None and not self.reply.get("released"):
            self.stop(out, "input_cleared")
        # A new generation: the pending answers no longer match.
        self.gen += 1
        self.asking = False
        self.pend = None
        self.max_pf = 0.0
        self.side_utt = False
        self.side_asked = False
        self.side_wait = False
        self.side_why = None
        self.pre = []
        self.rem = np.zeros(0, np.float32)
        self.end_utterance()
        return out

    def reply_done(self, record: Record) -> None:
        if self.reply is record:
            self.reply = None

    def frames(self) -> list[np.ndarray]:
        return list(self.utt)

    # ---- internals
    # ------------------------------------------------------------------------------------------------------
    def stop(self, out: list[Action], why: str) -> None:
        record = self.reply
        self.reply = None
        if record is not None:
            out.append(("stop", record, why))

    def start(self, out: list[Action]) -> None:
        record: Record = dict(released=False, gen=self.gen, frames0=list(self.utt), t0=self.now())
        self.reply = record
        out.append(("start", record))

    def barge(self, out: list[Action]) -> None:
        """The user talks over the reply. Right after the turn was taken, what they said before belongs to THIS
        utterance: the reply is merged back."""
        c = self.c
        record = self.reply
        if record is None:
            return
        if c.merge_t > 0:
            is_premature = self.now() - float(record.get("t_rel", 0)) < c.merge_t
        else:
            is_premature = float(record.get("sent", 0.0)) < c.merge_s
        frames = record.get("frames")
        if is_premature and frames:
            self.utt = (list(frames) + self.utt)[-MAX_MERGED_FRAMES:]
            record["merged"] = True
            self.speech_ms += FRAME_MS * len(frames)
        if c.side_gate and c.side_resume and record.get("released") and not record.get("merged"):
            self.cut = dict(r=record, t=self.now())
        self.stop(out, "barge_in")

    def release(self, out: list[Action], why: str) -> None:
        c = self.c
        if not self.in_utt:
            return
        if c.side_gate and self.side_utt:
            if c.side_resume:
                self.side_resume(out)
            else:
                self.drop(out, "side_gate")
            return
        if self.pend is not None:
            if self.reply is self.pend and self.speech_ms < c.barge_ms:
                self.drop(out, why)
                return
            # The reply ended meanwhile: an ordinary new turn.
            self.pend = None
            out.append(("speech_started",))
        if self.reply is None or self.reply["gen"] != self.gen:
            if self.reply is not None:
                self.stop(out, "stale")
            self.start(out)
        record = self.reply
        assert record is not None
        record["frames"] = list(self.utt)
        record["released"] = True
        record["why_rel"] = why
        record["t_rel"] = self.now()
        record["wait"] = round(float(record["t_rel"]) - self.t_sil, 3)
        out.append(("release", record, why))
        self.end_utterance()

    def drop(self, out: list[Action], why: str) -> None:
        out.append(("drop_short", why, self.speech_ms))
        self.pend = None
        self.end_utterance()

    def end_utterance(self) -> None:
        self.in_utt = False
        self.voiced = 0
        self.utt = []
        self.speech_ms = 0.0
        self.sil_ms = 0.0
        self.next_check = 0

    def side_resume(self, out: list[Action]) -> None:
        cut, self.cut = self.cut, None
        if self.reply is not None and not self.reply.get("released"):
            self.stop(out, "side")
        self.drop(out, "side_gate")
        cut_reply = (cut or {}).get("r") or {}
        said = str(cut_reply.get("said", "")) if isinstance(cut_reply, Mapping) else ""
        if not (cut and self.now() - float(cut["t"]) < RESUME_WINDOW_S and said.strip() and self.reply is None):
            return
        now = self.now()
        record: Record = dict(
            released=True,
            gen=self.gen,
            resume_said=said,
            frames=[],
            why_rel="side_resume",
            t0=now,
            t_rel=now,
            wait=0.0,
        )
        self.reply = record
        out.append(("resume", record, cut))
