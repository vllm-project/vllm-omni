# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Server-owned speech query and index contract for the duplex window."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
from threading import BoundedSemaphore
from time import perf_counter
from typing import Protocol

import pybase64 as base64

logger = logging.getLogger(__name__)
_MAX_QUERY_SECONDS = 120
_PREVIEW = ThreadPoolExecutor(max_workers=1, thread_name_prefix="duplex-query-preview")
_PREVIEW_SLOT = BoundedSemaphore(1)


@dataclass(frozen=True, slots=True)
class HistoryMedia:
    """One completed unit, on the session media clock before model padding."""

    seq: int
    start_ms: float
    end_ms: float
    has_audio: bool
    has_video: bool


@dataclass(frozen=True, slots=True)
class IndexedHistory:
    media: HistoryMedia
    feature: object


@dataclass(frozen=True, slots=True)
class VoiceQuery:
    """Ordered input PCM at the model input sample rate, without model padding."""

    sample_rate_hz: int
    pcm_f32le: bytes


@dataclass(frozen=True, slots=True)
class VoiceMatches:
    scores: tuple[tuple[int, float | None, float | None], ...] = ()
    restore_opening: bool = False


class VoiceRetriever(Protocol):
    """One instance per Stage-0 request, constructed from server configuration.

    Both calls run synchronously at the window planner. Implementations should
    return compact index features with bounded processing time. The window
    owns feature retention, so providers should not keep copies of the media
    or their own unbounded per-unit state. A query may return None to skip ranking.
    """

    def index(self, media: HistoryMedia, pcm_f32le: bytes, frames: tuple[str, ...]) -> object: ...

    def query(self, voice: VoiceQuery, candidates: tuple[IndexedHistory, ...]) -> VoiceMatches | None: ...


def _pcm(payload: Mapping[str, object]) -> tuple[bytes, int]:
    rate = payload.get("sample_rate_hz")
    count = payload.get("real_audio_samples")
    audio = payload.get("audio")
    if payload.get("format") != "pcm_f32le" or not isinstance(rate, int) or rate <= 0:
        return b"", 16000
    if not isinstance(count, int) or count <= 0 or not isinstance(audio, str):
        return b"", rate
    return base64.b64decode(audio)[: count * 4], rate


class VoiceHistory:
    def __init__(self, provider_path: str):
        self.provider: VoiceRetriever | None = None
        try:
            module, _, name = provider_path.rpartition(".")
            self.provider = getattr(import_module(module), name)()
        except Exception:
            logger.exception("Could not initialize MiniCPM-o duplex voice retriever")
        self.media_end_ms = 0.0
        self.turn: list[bytes] = []
        self.turn_bytes = 0
        self.turn_rate = 0
        self.query_invalid = False
        self.input_generation = None
        self.last_reset_seq = None
        self.question_started = False
        self.preview: Future | None = None
        self.preview_samples = 0
        self.online_query = None

    def adopt(self, units: list[dict]) -> None:
        """Keep completed media aligned when the window adopts a new stage request."""
        for unit in units:
            entry = unit.get("voice_history")
            if entry is None:
                continue
            media = replace(entry.media, seq=unit["append_seq"])
            unit["voice_history"] = replace(entry, media=media)
            self.media_end_ms = max(self.media_end_ms, media.end_ms)

    def _reset_turn(self) -> None:
        if self.preview is not None:
            self.preview.cancel()
        self.preview = None
        self.preview_samples = 0
        self.online_query = None
        self.turn.clear()
        self.turn_bytes = self.turn_rate = 0
        self.query_invalid = False
        self.question_started = False

    def _apply_input_boundary(self, payload: Mapping[str, object], seq: object) -> None:
        generation = payload.get("voice_input_generation")
        if generation != self.input_generation or (payload.get("voice_query_reset") and seq != self.last_reset_seq):
            self._reset_turn()
            self.input_generation = generation
            self.last_reset_seq = seq

    def _observe_voice(self, payload: Mapping[str, object], pcm: bytes, rate: int) -> None:
        for start, end, speech in payload.get("voice_query_spans", ()):
            chunk = pcm[start * 4 : end * 4]
            if not chunk or self.query_invalid or (not self.turn and not speech):
                continue
            if self.turn_rate not in (0, rate) or self.turn_bytes + len(chunk) > _MAX_QUERY_SECONDS * rate * 4:
                self._reset_turn()
                self.query_invalid = True
                break
            self.turn_rate = rate
            self.turn_bytes += len(chunk)
            self.turn.append(chunk)

    def observe(self, duplex: dict, unit: dict) -> None:
        payload = duplex.get("payload")
        if not isinstance(payload, dict):
            return
        pcm, rate = _pcm(payload)
        frames = tuple(payload.get("video_frames") or ())
        start = self.media_end_ms
        self.media_end_ms += len(pcm) * 250 / rate
        if frames and not pcm and isinstance(timestamp := payload.get("audio_end_ms"), int):
            start = self.media_end_ms = max(self.media_end_ms, timestamp)
        if pcm or frames:
            media = HistoryMedia(unit["append_seq"], start, self.media_end_ms, bool(pcm), bool(frames))
            feature = None
            if self.provider is not None:
                try:
                    feature = self.provider.index(media, pcm, frames)
                except Exception:
                    logger.exception("MiniCPM-o duplex voice index failed for unit %d", media.seq)
            unit["voice_history"] = IndexedHistory(media, feature)
        if not duplex.get("final"):
            self._apply_input_boundary(payload, duplex.get("seq"))
            self._observe_voice(payload, pcm, rate)

    @staticmethod
    def _trace_units(units: list[dict], archive: dict) -> tuple[list[tuple], list[tuple]]:
        active = [
            (entry.media.seq, entry.media.start_ms, entry.media.end_ms, unit.get("route", "av"))
            for unit in units
            if (entry := unit.get("voice_history")) is not None
        ]
        stored = [
            (entry.media.seq, entry.media.start_ms, entry.media.end_ms, entry.media.has_video, entry.media.has_audio)
            for unit in archive.values()
            if (entry := unit.get("voice_history")) is not None
        ]
        return active, stored

    def note_question_start(self, duplex: dict, archive: dict, units: list[dict]) -> None:
        """Capture the window before its first microphone speech append."""
        payload = duplex.get("payload")
        if not isinstance(payload, dict):
            return
        self._apply_input_boundary(payload, duplex.get("seq"))
        if self.question_started or not any(speech for _, _, speech in payload.get("voice_query_spans", ())):
            return
        self.question_started = True
        if logger.isEnabledFor(logging.DEBUG):
            active, stored = self._trace_units(units, archive)
            logger.debug(
                "MiniCPM-o voice start session=%s seq=%s active=%s archive=%s",
                duplex.get("session_id"),
                duplex.get("seq"),
                active,
                stored,
            )

    @staticmethod
    def _available(archive: dict) -> tuple[IndexedHistory, ...]:
        return tuple(unit["voice_history"] for unit in archive.values() if "voice_history" in unit)

    def prepare(self, archive: dict) -> None:
        """Speculate on an immutable speech prefix without delaying appends."""
        stream = getattr(self.provider, "start_query", None)
        online = callable(stream)
        prepare = getattr(self.provider, "prepare", None)
        samples = self.turn_bytes // 4
        interval = self.turn_rate if online else 4 * self.turn_rate
        if (
            (not online and not callable(prepare))
            or not self.turn_rate
            or samples - self.preview_samples < interval
            or (self.preview is not None and not self.preview.done())
        ):
            return
        candidates = self._available(archive)
        if not candidates or not _PREVIEW_SLOT.acquire(blocking=False):
            return
        try:
            if online:
                if self.online_query is None:
                    self.online_query = stream()
                prepare = self.online_query.prepare
            prefix = VoiceQuery(self.turn_rate, b"".join(self.turn))
            preview = _PREVIEW.submit(prepare, prefix, candidates)
        except RuntimeError:
            _PREVIEW_SLOT.release()
            logger.exception("Could not schedule MiniCPM-o duplex voice preview")
            return
        except BaseException:
            _PREVIEW_SLOT.release()
            raise
        preview.add_done_callback(lambda _: _PREVIEW_SLOT.release())
        self.preview = preview
        self.preview_samples = samples

    def finish(self, duplex: dict, archive: dict, units: list[dict]) -> VoiceMatches:
        payload = duplex.get("payload")
        started = perf_counter()
        if isinstance(payload, dict):
            pcm, rate = _pcm(payload)
            self._apply_input_boundary(payload, duplex.get("seq"))
            self._observe_voice(payload, pcm, rate)
        candidates = self._available(archive)
        scores = {}
        restore_opening = False
        rank_ms = 0.0
        if not candidates:
            status = "no_archive"
        elif self.provider is None:
            status = "no_provider"
        elif not self.turn:
            status = "invalid_voice" if self.query_invalid else "no_voice"
        else:
            try:
                query = VoiceQuery(self.turn_rate, b"".join(self.turn))
                rank_started = perf_counter()
                stream = getattr(self.provider, "start_query", None)
                if self.online_query is None and callable(stream):
                    self.online_query = stream()
                confirm = getattr(self.online_query or self.provider, "confirm", None)
                prepared = (
                    self.preview.result()
                    if self.preview is not None
                    and self.preview.done()
                    and not self.preview.cancelled()
                    and self.preview.exception() is None
                    else None
                )
                frontend = payload.get("server_voice_query") if isinstance(payload, dict) else None
                from_text = getattr(self.provider, "query_transcript", None)
                prepared_text = frontend.get("text") if isinstance(frontend, dict) else None
                exact_frontend = (
                    isinstance(prepared_text, str)
                    and len(prepared_text) <= 8192
                    and frontend.get("sample_rate") == query.sample_rate_hz
                    and frontend.get("pcm_sha256") == sha256(query.pcm_f32le).hexdigest()
                )
                if exact_frontend and callable(from_text):
                    result = from_text(prepared_text, candidates)
                else:
                    result = (
                        confirm(query, candidates, prepared)
                        if callable(confirm)
                        else self.provider.query(query, candidates)
                    )
                rank_ms = (perf_counter() - rank_started) * 1000
                status = "skipped" if result is None else "miss"
                if result is not None:
                    indexed = {entry.media.seq: entry.media for entry in candidates}
                    for seq, video, audio in result.scores:
                        if (media := indexed.get(seq)) is None:
                            continue
                        video = video if media.has_video and video is not None and math.isfinite(video) else None
                        audio = audio if media.has_audio and audio is not None and math.isfinite(audio) else None
                        if video is not None or audio is not None:
                            scores[seq] = (video, audio)
                    if scores:
                        status = "hit"
                        restore_opening = result.restore_opening
            except Exception:
                logger.exception("MiniCPM-o duplex voice query failed")
                status = "error"
                scores.clear()
        if logger.isEnabledFor(logging.DEBUG):
            active, stored = self._trace_units(units, archive)
            ranked = sorted(
                scores.items(), key=lambda item: max(score for score in item[1] if score is not None), reverse=True
            )
            logger.debug(
                "MiniCPM-o voice query session=%s seq=%s status=%s samples=%d query_ms=%.3f rank_ms=%.3f "
                "active=%s archive=%s matches=%s",
                duplex.get("session_id"),
                duplex.get("seq"),
                status,
                self.turn_bytes // 4,
                (perf_counter() - started) * 1000,
                rank_ms,
                active,
                stored,
                ranked,
            )
        self._reset_turn()
        return VoiceMatches(tuple((seq, *score) for seq, score in scores.items()), restore_opening)
