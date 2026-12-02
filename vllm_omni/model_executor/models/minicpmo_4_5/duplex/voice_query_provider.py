# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional CLIP and CLAP provider for native duplex audio queries."""

import io
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import pybase64 as base64
import regex as re
import torch
from PIL import Image
from scipy.signal import resample_poly
from torch.nn.functional import normalize
from vllm.logger import init_logger

from .voice_asr import OnlineSpeech
from .voice_retrieval import VoiceMatches

logger = init_logger(__name__)


def pooled(value):
    return value if isinstance(value, torch.Tensor) else value.pooler_output


class SemanticEncoder:
    def __init__(self, models, device):
        from transformers import ClapModel, ClapProcessor, CLIPModel, CLIPProcessor

        self.device = device
        self.clip_processor = CLIPProcessor.from_pretrained(models / "clip", local_files_only=True)
        self.clap_processor = ClapProcessor.from_pretrained(models / "clap", local_files_only=True)
        self.clip = (
            CLIPModel.from_pretrained(models / "clip", local_files_only=True, use_safetensors=True).eval().to(device)
        )
        self.clap = (
            ClapModel.from_pretrained(models / "clap", local_files_only=True, use_safetensors=True).eval().to(device)
        )

    @torch.inference_mode()
    def visual_embeddings(self, images):
        batches = []
        for start in range(0, len(images), 32):
            decoded = []
            for part in images[start : start + 32]:
                with Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))) as img:
                    decoded.append(img.convert("RGB"))
            batch = self.clip_processor(images=decoded, return_tensors="pt").to(self.device)
            batches.append(normalize(pooled(self.clip.get_image_features(**batch)).float()).cpu().numpy())
        return np.concatenate(batches, axis=0)

    @torch.inference_mode()
    def audio_embeddings(self, pcm, frame_count):
        # Use non-overlapping 4 s segments to provide acoustic context for CLAP.
        # The last segment ends at the original question boundary.
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        audio = []
        frame_to_chunk = np.full(frame_count, -1, dtype=np.int32)
        for start in range(0, frame_count, 4):
            end = min(start + 4, frame_count)
            segment = samples[start * 16000 : end * 16000]
            if np.max(np.abs(segment), initial=0) < 1e-4:
                continue
            frame_to_chunk[start:end] = len(audio)
            audio.append(resample_poly(segment, 3, 1))
        batches = []
        for start in range(0, len(audio), 8):
            processor_out = self.clap_processor(
                audio=audio[start : start + 8],
                sampling_rate=48000,
                padding="repeatpad",
                truncation="rand_trunc",
                return_tensors="pt",
            ).to(self.device)
            batches.append(normalize(pooled(self.clap.get_audio_features(**processor_out)).float()).cpu().numpy())
        return np.concatenate(batches, axis=0) if batches else np.empty((0, 512), dtype=np.float32), frame_to_chunk

    @torch.inference_mode()
    def text_embeddings(self, question):
        clip_input = self.clip_processor(text=[question], padding=True, truncation=True, return_tensors="pt").to(
            self.device
        )
        clap_input = self.clap_processor(text=[question], padding=True, truncation=True, return_tensors="pt").to(
            self.device
        )
        clip = normalize(pooled(self.clip.get_text_features(**clip_input)).float()).cpu().numpy()[0]
        clap = normalize(pooled(self.clap.get_text_features(**clap_input)).float()).cpu().numpy()[0]
        return clip, clap


class SplitSemanticEncoder(SemanticEncoder):
    def __init__(self, models, query_device):
        super().__init__(models, "cpu")
        self.query_device = torch.device(query_device)
        for model in (self.clip, self.clap):
            model.text_model.to(self.query_device)
            model.text_projection.to(self.query_device)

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
    return SemanticEncoder(Path(os.environ["VLLM_OMNI_MINICPM_DUPLEX_SEMANTIC_MODELS"]), "cpu")


@lru_cache(maxsize=1)
def _text_encoder():
    device = os.environ.get("VLLM_OMNI_MINICPM_DUPLEX_QUERY_DEVICE", "cpu")
    return SplitSemanticEncoder(Path(os.environ["VLLM_OMNI_MINICPM_DUPLEX_SEMANTIC_MODELS"]), device)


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
        ids = tuple((id(candidate), bool(candidate.feature and candidate.feature.audio)) for candidate in candidates)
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

    def confirm(self, voice, candidates, _prepared):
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


@lru_cache(maxsize=768)
def _image_feature(frame):
    return _media_encoder().visual_embeddings([{"image_url": {"url": f"data:image/jpeg;base64,{frame}"}}])[0]


@lru_cache(maxsize=256)
def _audio_feature(pcm, seconds):
    result, _ = _media_encoder().audio_embeddings(pcm, seconds)
    return result[0] if len(result) else None


def _query_text(text):
    parts = _CHOICES.split(text, maxsplit=1)
    # Dataset speech includes spoken answer choices. The Thinker still hears
    # the full unmodified waveform. Score the question for retrieval.
    query = parts[0].strip()
    if "?" in query:
        query = query.split("?", 1)[0] + "?"
    return query


class OnlineVoiceRetriever:
    def __init__(self):
        self._audio = []
        self._block = []

    def _flush(self):
        if self._audio:
            self._block.append(_audio_feature(b"".join(self._audio), len(self._audio)))
        self._audio = []
        self._block = []

    def index(self, media, pcm_f32le, frames):
        if not frames:
            self._flush()
            return None
        features = Features(_image_feature(frames[0]), self._block)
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
            audio = features.audio[0] if features.audio else None
            scores.append(
                (
                    candidate.media.seq,
                    float(features.vision @ visual_query),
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
        return self.start_query().confirm(voice, candidates, None)
