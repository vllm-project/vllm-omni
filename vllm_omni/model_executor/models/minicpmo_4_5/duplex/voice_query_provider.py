# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional CLIP and CLAP provider for native duplex audio queries."""

import io
import os
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal
from weakref import WeakValueDictionary

import numpy as np
import pybase64 as base64
import regex as re
import torch
from PIL import Image
from scipy.signal import resample_poly
from torch.nn.functional import normalize
from vllm.logger import init_logger

from .media_index import IndexItem, MediaIndexWorker
from .voice_asr import OnlineSpeech
from .voice_retrieval import VoiceMatches

logger = init_logger(__name__)


def pooled(value):
    return value if isinstance(value, torch.Tensor) else value.pooler_output


class SemanticEncoder:
    def __init__(self, models, query_device="cpu"):
        from transformers import ClapModel, ClapProcessor, CLIPModel, CLIPProcessor

        self.query_device = torch.device(query_device)
        self.clip_processor = CLIPProcessor.from_pretrained(models / "clip", local_files_only=True)
        self.clap_processor = ClapProcessor.from_pretrained(models / "clap", local_files_only=True)
        self.clip = CLIPModel.from_pretrained(models / "clip", local_files_only=True, use_safetensors=True).eval()
        self.clap = ClapModel.from_pretrained(models / "clap", local_files_only=True, use_safetensors=True).eval()
        if self.query_device.type != "cpu":
            for model in (self.clip, self.clap):
                model.text_model.to(self.query_device)
                model.text_projection.to(self.query_device)

    @torch.inference_mode()
    def visual_embeddings(self, frames: list[str]):
        decoded = []
        for frame in frames:
            with Image.open(io.BytesIO(base64.b64decode(frame))) as img:
                decoded.append(img.convert("RGB"))
        batch = self.clip_processor(images=decoded, return_tensors="pt")
        return normalize(pooled(self.clip.get_image_features(**batch)).float()).cpu().numpy()

    @torch.inference_mode()
    def sound_embeddings(self, audio: list[np.ndarray]):
        batch = self.clap_processor(
            audio=audio,
            sampling_rate=48000,
            padding="repeatpad",
            truncation="rand_trunc",
            return_tensors="pt",
        )
        return normalize(pooled(self.clap.get_audio_features(**batch)).float()).cpu().numpy()

    @torch.inference_mode()
    def text_embeddings(self, question):
        clip_input = self.clip_processor(text=[question], padding=True, truncation=True, return_tensors="pt").to(
            self.query_device
        )
        clap_input = self.clap_processor(text=[question], padding=True, truncation=True, return_tensors="pt").to(
            self.query_device
        )
        clip = normalize(pooled(self.clip.get_text_features(**clip_input)).float()).cpu().numpy()[0]
        clap = normalize(pooled(self.clap.get_text_features(**clap_input)).float()).cpu().numpy()[0]
        return clip, clap


_CHOICES = re.compile(r"\bChoices\b|(?:^|\s)[A-E]\s*[.:)]\s", re.I)
_OPENING = re.compile(r"\b(?:at the (?:very )?beginning|opening|at the start|first scene)\b", re.I)


@dataclass
class Features:
    vision: object
    audio: list


@dataclass(frozen=True)
class Prepared:
    text: str
    vectors: tuple


@lru_cache(maxsize=1)
def _media_encoder():
    return SemanticEncoder(Path(os.environ["VLLM_OMNI_MINICPM_DUPLEX_SEMANTIC_MODELS"]))


@lru_cache(maxsize=1)
def _text_encoder():
    device = os.environ.get("VLLM_OMNI_MINICPM_DUPLEX_QUERY_DEVICE", "cpu")
    return SemanticEncoder(Path(os.environ["VLLM_OMNI_MINICPM_DUPLEX_SEMANTIC_MODELS"]), device)


class OnlineQuery:
    def __init__(self, provider):
        self.provider = provider
        self.speech = None
        self.lock = Lock()
        self.closed = False
        self.text = ""
        self.vectors = ()
        self.last_candidate_ids = ()
        self.preview = None

    def _advance(self, voice):
        if self.speech is None:
            self.speech = OnlineSpeech()
        offset = self.speech.samples * 4
        return self.speech.advance(voice.pcm_f32le[offset:], voice.sample_rate_hz)

    def _rank(self, transcript, candidates):
        text = _query_text(transcript.lower())
        same_text = text == self.text
        if not same_text:
            self.text = text
            self.vectors = _text_encoder().text_embeddings(text) if text else ()
        ids = tuple(
            (
                id(candidate),
                bool(candidate.feature and candidate.feature.audio),
                tuple(item.result.done() for item in self.provider._tasks(candidate.feature)),
            )
            for candidate in candidates
        )
        if self.preview is not None and same_text and ids == self.last_candidate_ids:
            return self.preview, True
        self.last_candidate_ids = ids
        self.preview = self.provider._rank(Prepared(text, self.vectors), candidates)
        return self.preview, False

    def prepare(self, voice, candidates):
        started = perf_counter()
        with self.lock:
            if self.closed:
                return
            transcript = self._advance(voice)
            self._rank(transcript, candidates)
        logger.debug(
            "Voice semantic preview samples=%d candidates=%d time_ms=%.3f",
            len(voice.pcm_f32le) // 4,
            len(candidates),
            (perf_counter() - started) * 1000,
        )

    def confirm(self, voice, candidates):
        self.provider._flush()
        started = perf_counter()
        with self.lock:
            waited_ms = (perf_counter() - started) * 1000
            self.closed = True
            prefix = self.speech.samples if self.speech is not None else 0
            advancing = perf_counter()
            self._advance(voice)
            advanced = perf_counter()
            transcript = self.speech.finish()
            flushed = perf_counter()
            ranked, reused = self._rank(transcript, candidates)
            ranked_at = perf_counter()
        logger.debug(
            "Voice semantic final samples=%d reused=%d prefix_samples=%d stream_wait_ms=%.3f "
            "advance_ms=%.3f flush_ms=%.3f projection_and_rank_ms=%.3f",
            len(voice.pcm_f32le) // 4,
            reused,
            prefix,
            waited_ms,
            (advanced - advancing) * 1000,
            (flushed - advanced) * 1000,
            (ranked_at - flushed) * 1000,
        )
        return ranked


def _encode_index_batch(items: list[IndexItem]) -> list[object]:
    if items[0].kind == "vision":
        frames = [item.payload for item in items if isinstance(item.payload, str)]
        if len(frames) != len(items):
            raise TypeError("Visual index requires base64-encoded frames")
        return list(_media_encoder().visual_embeddings(frames))
    active = []
    audio = []
    for i, item in enumerate(items):
        if not isinstance(item.payload, bytes):
            raise TypeError("Audio index requires PCM bytes")
        segment = np.frombuffer(item.payload, dtype="<i2").astype(np.float32) / 32768.0
        if np.max(np.abs(segment), initial=0) >= 1e-4:
            active.append(i)
            audio.append(resample_poly(segment, 3, 1))
    outputs: list[object] = [None] * len(items)
    if audio:
        for i, vector in zip(active, _media_encoder().sound_embeddings(audio), strict=True):
            outputs[i] = vector
    return outputs


@lru_cache(maxsize=1)
def _index_worker():
    return MediaIndexWorker(_encode_index_batch)


def _index_value(feature):
    if not isinstance(feature, IndexItem):
        return feature
    if feature.result.done() and feature.result.exception() is None:
        return feature.result.result()
    return None


def _query_text(text):
    parts = _CHOICES.split(text, maxsplit=1)
    # Spoken choices can distract retrieval. The model still receives the full waveform.
    query = parts[0].strip()
    if "?" in query:
        query = query.split("?", 1)[0] + "?"
    return query


class OnlineVoiceRetriever:
    def __init__(self):
        self._audio = []
        self._block = []
        self._items: WeakValueDictionary[tuple[str, bytes], IndexItem] = WeakValueDictionary()

    def _defer(self, kind: Literal["vision", "audio"], payload: str | bytes) -> IndexItem:
        raw = payload.encode("ascii") if isinstance(payload, str) else payload
        key = (kind, sha256(raw).digest())
        if (existing := self._items.get(key)) is not None:
            return existing
        item = IndexItem(kind, payload, len(payload))
        self._items[key] = item
        return item

    @staticmethod
    def _tasks(features):
        if not isinstance(features, Features):
            return ()
        return tuple(item for item in (features.vision, *features.audio) if isinstance(item, IndexItem))

    def advance_index(self, archive, prefix):
        rows = [entry.feature for entry in archive]
        rows.extend(entry.feature for unit in prefix if (entry := unit.get("voice_history")) is not None)
        items = dict.fromkeys(item for row in rows for item in self._tasks(row) if not item.submitted)
        if items:
            worker = _index_worker()
            for item in items:
                if not worker.push(item):
                    break

    def settle_index(self, candidates, session_id):
        items = dict.fromkeys(item for entry in candidates for item in self._tasks(entry.feature))
        pending = [item for item in items if not item.result.done()]
        started = perf_counter()
        deadline = started + 1.0
        if pending:
            worker = _index_worker()
            for item in reversed(pending):
                worker.push(item, urgent=True)
            while pending and (remaining := deadline - perf_counter()) > 0:
                waiting = [item.result for item in pending if worker.push(item)]
                interval = min(remaining, 0.010)
                if waiting:
                    wait(waiting, timeout=interval, return_when=FIRST_COMPLETED)
                else:
                    worker.wait_for_slot(interval)
                pending = [item for item in pending if not item.result.done()]
        logger.debug(
            "Duplex index wait session=%s candidates=%d jobs=%d pending=%d failed=%d wait_ms=%.3f",
            session_id,
            len(candidates),
            len(items),
            len(pending),
            sum(item.result.done() and item.result.exception() is not None for item in items),
            (perf_counter() - started) * 1000,
        )
        return tuple(
            replace(
                entry,
                feature=Features(
                    _index_value(feature.vision),
                    [_index_value(item) for item in feature.audio],
                ),
            )
            if isinstance(feature := entry.feature, Features)
            else entry
            for entry in candidates
        )

    def _flush(self):
        if self._audio:
            self._block.append(self._defer("audio", b"".join(self._audio)))
        self._audio = []
        self._block = []

    def index(self, media, pcm_f32le, frames):
        if not frames:
            self._flush()
            return None
        features = Features(self._defer("vision", frames[0]), self._block)
        seconds = np.frombuffer(pcm_f32le, dtype="<f4")
        pcm16 = np.rint(np.clip(seconds, -1.0, 32767.0 / 32768.0) * 32768).astype("<i2")
        unit = pcm16[:16000].tobytes().ljust(32000, b"\0")
        self._audio.append(unit)
        if len(self._audio) == 4:
            self._flush()
        return features

    @staticmethod
    def _rank(prepared, candidates):
        if not prepared.vectors:
            return VoiceMatches()
        visual_query, audio_query = prepared.vectors
        scores = []
        for candidate in candidates:
            features = candidate.feature
            if not isinstance(features, Features):
                continue
            vision = _index_value(features.vision)
            audio = _index_value(features.audio[0]) if features.audio else None
            if vision is None and audio is None:
                continue
            scores.append(
                (
                    candidate.media.seq,
                    float(vision @ visual_query) if vision is not None else None,
                    float(audio @ audio_query) if audio is not None else None,
                )
            )
        return VoiceMatches(tuple(scores), restore_opening=bool(_OPENING.search(prepared.text)))

    def start_query(self):
        return OnlineQuery(self)

    def query_transcript(self, transcript, candidates):
        started = perf_counter()
        text = _query_text(transcript.lower())
        vectors = _text_encoder().text_embeddings(text) if text else ()
        result = self._rank(Prepared(text, vectors), candidates)
        logger.debug(
            "Voice ingress candidate count=%d projection_and_rank_ms=%.3f",
            len(result.scores),
            (perf_counter() - started) * 1000,
        )
        return result

    def query(self, voice, candidates):
        return self.start_query().confirm(voice, candidates)
