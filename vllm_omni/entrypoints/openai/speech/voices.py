# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import contextlib
import hashlib
import io
import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pybase64 as base64
import regex as re
import soundfile as sf
import torch
from fastapi import UploadFile
from filelock import AsyncFileLock
from vllm.logger import init_logger
from vllm.multimodal.media import AudioMediaIO

from vllm_omni.config.speech_cache import SpeechCacheConfig
from vllm_omni.entrypoints.openai.errors import InvalidPresetVoiceReferenceError, InvalidVoiceReferenceError
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest, RegisteredVoiceReference
from vllm_omni.entrypoints.openai.tts_adapters import TTSModelAdapter
from vllm_omni.utils.speaker_cache import get_speaker_cache

logger = init_logger(__name__)


# A shared speaker directory whose mtime is unchanged is trusted once a scan
# started this long after it, which covers coarse filesystem timestamp ticks.
_VOICE_DIR_SETTLE_NS = 50_000_000
_REF_AUDIO_MIN_DURATION = 1.0  # seconds
_REF_AUDIO_MAX_DURATION = 30.0  # seconds
# Models with no built-in speakers: an unknown voice name must be uploaded first.
_NO_BUILTIN_SPEAKER_LABELS = {
    "cosyvoice3": "CosyVoice3",
    "fish_tts": "Fish Speech",
    "audio8_tts": "Audio8 TTS",
    "omnivoice": "OmniVoice",
    "moss_tts_nano": "MOSS-TTS-Nano",
    "higgs_audio_v2": "Higgs-Audio V2",
    "higgs_audio_v3": "Higgs-Audio V3",
    "glm_tts": "GLM-TTS",
}


def _check_ref_audio_duration(duration: float) -> None:
    if duration < _REF_AUDIO_MIN_DURATION:
        raise ValueError(
            f"Reference audio too short ({duration:.1f}s). "
            f"At least {_REF_AUDIO_MIN_DURATION:.0f}s of clear speech is required."
        )
    if duration > _REF_AUDIO_MAX_DURATION:
        raise ValueError(
            f"Reference audio too long ({duration:.1f}s). "
            f"Maximum {_REF_AUDIO_MAX_DURATION:.0f}s supported — use a shorter clip."
        )


_DEFAULT_VOICE_NAME = "default"

# Voice upload MIME type by filename extension, used when the client sends no
# content type (e.g. ``requests`` with a bare file object) or a generic one.
_UPLOAD_MIME_BY_EXTENSION = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".mpeg": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".aac": "audio/aac",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
}
_UPLOAD_MIME_TYPES = frozenset(_UPLOAD_MIME_BY_EXTENSION.values())
# Other spellings browsers, OS MIME tables and Python's ``mimetypes`` use for
# the accepted formats (e.g. ``mimetypes`` maps ``.webm`` to ``video/webm``).
_UPLOAD_MIME_ALIASES = {
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/vnd.wave": "audio/wav",
    "audio/mp3": "audio/mpeg",
    "audio/x-mp3": "audio/mpeg",
    "audio/x-flac": "audio/flac",
    "audio/x-aac": "audio/aac",
    "video/webm": "audio/webm",
    "audio/x-m4a": "audio/mp4",
    "video/mp4": "audio/mp4",
}


def _is_non_soundfile_container(content: bytes) -> bool:
    """Whether *content* starts like AAC (ADTS), WebM/Matroska or MP4/M4A."""
    is_adts = len(content) >= 2 and content[0] == 0xFF and content[1] & 0xF6 == 0xF0
    return is_adts or content.startswith(b"\x1a\x45\xdf\xa3") or content[4:8] == b"ftyp"


def _sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent path traversal attacks.

    Only allows alphanumeric characters, underscores, hyphens, and dots.
    Replaces any other characters with underscores.
    """
    # Remove any path components
    filename = os.path.basename(filename)
    # Replace any non-alphanumeric, underscore, hyphen, or dot with underscore
    sanitized = re.sub(r"[^a-zA-Z0-9_.\-]", "_", filename)
    # Ensure filename is not empty
    if not sanitized:
        sanitized = "file"
    # Limit length to prevent potential issues
    if len(sanitized) > 255:
        sanitized = sanitized[:255]
    return sanitized


def _validate_speaker_name(name: str) -> str:
    """Trim and reject empty / path-separator / NUL / reserved voice names."""
    trimmed = (name or "").strip()
    if not trimmed or trimmed in (".", "..") or any(c in trimmed for c in "/\\\x00"):
        raise ValueError(f"Invalid voice name {name!r}: must be non-empty, no path separators or NUL")
    return trimmed


def _validate_path_within_directory(file_path: Path, directory: Path) -> bool:
    """Validate that file_path is within the specified directory.

    Prevents path traversal attacks by ensuring the resolved path
    is within the target directory.
    """
    try:
        # Resolve both paths to absolute paths
        file_path_resolved = file_path.resolve()
        directory_resolved = directory.resolve()
        # Check if file_path is within directory
        return directory_resolved in file_path_resolved.parents or directory_resolved == file_path_resolved
    except Exception:
        return False


class VoiceRegistryMixin:
    """Persist, discover and resolve voices shared by speech API workers."""

    speech_cache_config: SpeechCacheConfig
    _tts_model_type: str | None
    _adapter: TTSModelAdapter | None

    def _init_speaker_storage(self) -> None:
        """Initialize speaker storage + cache, restoring any persisted uploads."""
        speaker_samples_dir = os.environ.get("SPEAKER_SAMPLES_DIR", os.path.expanduser("~/.cache/vllm-omni/speakers"))
        self.uploaded_speakers_dir = Path(speaker_samples_dir).expanduser()
        self.uploaded_speakers_dir.mkdir(parents=True, exist_ok=True)
        _raw_cap = os.environ.get("SPEAKER_MAX_UPLOADED", "")
        try:
            self._max_uploaded_speakers = int(_raw_cap) if _raw_cap else 1000
        except ValueError:
            logger.warning("Invalid SPEAKER_MAX_UPLOADED=%r; using default 1000", _raw_cap)
            self._max_uploaded_speakers = 1000
        _policy = os.environ.get("VLLM_OMNI_SPEAKER_REGISTRATION_POLICY", "overwrite").lower()
        if _policy not in ("overwrite", "immutable"):
            raise ValueError(
                f"Invalid VLLM_OMNI_SPEAKER_REGISTRATION_POLICY={_policy!r}; expected 'overwrite' or 'immutable'."
            )
        self._registration_policy = _policy
        self.uploaded_speakers: dict[str, dict[str, Any]] = {}
        self._ref_audio_data_url_cache: dict[str, str] = {}
        self._ref_audio_resolve_cache: OrderedDict[str, tuple[np.ndarray, int, int, str]] = OrderedDict()
        self._ref_audio_resolve_cache_bytes = 0
        config = self.speech_cache_config
        self._ref_audio_resolve_cache_max_entries = config.resolve_max_entries
        self._ref_audio_resolve_cache_max_bytes = config.resolve_max_bytes
        logger.info("Speech cache configuration: %s", config)
        self._speaker_cache = get_speaker_cache(max_bytes=config.speaker_max_bytes)
        self._last_upload_ts = 0
        self._upload_lock = asyncio.Lock()
        # The speaker directory is the registry shared by every API process.
        # Per voice file: (inode, metadata or None when unreadable). Voice files
        # are never rewritten in place (each upload renames a new file in).
        self._voice_files: dict[str, tuple[int, dict[str, Any] | None]] = {}
        # Voices whose registry entry came from the directory, by file path.
        self._disk_voices: dict[str, str] = {}
        self._voice_dir_mtime_ns: int | None = None
        self._voice_scan_ns = 0
        self._voice_listing: list[tuple[str, int]] | None = None
        # Serializes voice registration across every API process sharing the directory.
        self._voice_file_lock = AsyncFileLock(str(self.uploaded_speakers_dir / ".voices.lock"))
        self._restore_uploaded_speakers()
        logger.info(
            "Speaker storage: dir=%s, max_speakers=%d, restored=%d",
            self.uploaded_speakers_dir,
            self._max_uploaded_speakers,
            len(self.uploaded_speakers),
        )

    def _next_upload_timestamp(self) -> int:
        ts = max(int(time.time()), self._last_upload_ts + 1)
        self._last_upload_ts = ts
        return ts

    _META_SCALAR_INT_KEYS: tuple[str, ...] = (
        "created_at",
        "file_size",
        "sample_rate",
        "embedding_dim",
    )

    @classmethod
    def _speaker_metadata_to_header(cls, speaker_data: dict[str, Any]) -> dict[str, str]:
        """Serialize a speaker_data dict into safetensors' ``dict[str, str]`` header."""
        header: dict[str, str] = {}
        for k, v in speaker_data.items():
            if v is None:
                continue
            # file_path is re-derived from the path on load; don't persist it.
            if k == "file_path":
                continue
            header[k] = str(v)
        return header

    @classmethod
    def _speaker_metadata_from_header(cls, header: dict[str, str], file_path: str) -> dict[str, Any]:
        """Reverse of :meth:`_speaker_metadata_to_header`: coerce ints back and re-inject file_path."""
        data: dict[str, Any] = dict(header)
        for k in cls._META_SCALAR_INT_KEYS:
            if k in data:
                try:
                    data[k] = int(data[k])
                except ValueError:
                    logger.warning(
                        "Speaker metadata %r in %s is not a valid int (got %r); leaving as string",
                        k,
                        file_path,
                        data[k],
                    )
        data["file_path"] = file_path
        return data

    def _restore_uploaded_speakers(self) -> None:
        """Rebuild the uploaded-voice registry from ``uploaded_speakers_dir``."""
        self._refresh_uploaded_speakers(force=True)
        if self.uploaded_speakers:
            logger.info(
                "Restored %d uploaded voice(s) from %s", len(self.uploaded_speakers), self.uploaded_speakers_dir
            )

    def _read_speaker_file(self, path: Path, safe_open: Any, size: int) -> dict[str, Any] | None:
        try:
            with safe_open(str(path), framework="pt") as f:
                header = dict(f.metadata() or {})
        except Exception as e:
            logger.warning("Could not read voice file %s: %s", path, e)
            return None
        voice_name_lower = header.get("voice_name_lower") or header.get("name", "").lower()
        if not voice_name_lower:
            logger.warning("Voice file %s has no voice name in metadata; skipping", path)
            return None
        speaker_data = self._speaker_metadata_from_header(header, str(path))
        speaker_data.setdefault("name", voice_name_lower)
        speaker_data.setdefault("file_size", size)
        speaker_data["voice_name_lower"] = voice_name_lower
        return speaker_data

    def _refresh_uploaded_speakers(self, *, force: bool = False) -> None:
        """Bring the uploaded-voice registry in line with ``uploaded_speakers_dir``.

        Every API process of a deployment registers voices in the same
        directory, so uploads and deletions handled by another process appear
        here as directory changes. An unchanged directory costs one ``stat``;
        a changed one costs one directory listing plus a header read per new
        voice file.
        """
        directory = getattr(self, "uploaded_speakers_dir", None)
        if directory is None:
            return
        try:
            mtime_ns = directory.stat().st_mtime_ns
        except OSError as e:
            logger.warning("Could not read speaker directory %s: %s", directory, e)
            return
        # Two changes within one filesystem timestamp tick share an mtime, so an
        # unchanged mtime is trusted only once a scan started after that tick.
        if (
            not force
            and mtime_ns == getattr(self, "_voice_dir_mtime_ns", None)
            and getattr(self, "_voice_scan_ns", 0) - mtime_ns > _VOICE_DIR_SETTLE_NS
        ):
            return
        self._voice_dir_mtime_ns = mtime_ns
        self._voice_scan_ns = time.time_ns()
        try:
            from safetensors import safe_open
        except ImportError:
            logger.warning("safetensors unavailable; uploaded voices will not persist across restarts")
            return

        try:
            entries = sorted(
                (entry.name, entry.inode())
                for entry in os.scandir(directory)
                if entry.name.endswith(".safetensors") and not entry.name.startswith(".")
            )
        except OSError as e:
            logger.warning("Could not list speaker directory %s: %s", directory, e)
            return
        if not force and entries == getattr(self, "_voice_listing", None):
            return
        self._voice_listing = entries
        known_files = getattr(self, "_voice_files", {})
        files: dict[str, tuple[int, dict[str, Any] | None]] = {}
        directory_str = str(directory)
        for name, inode in entries:
            key = os.path.join(directory_str, name)
            known = known_files.get(key)
            if known is not None and known[0] == inode:
                files[key] = known
                continue
            try:
                size = os.stat(key).st_size
            except OSError:
                continue  # removed by another process during the scan
            files[key] = (inode, self._read_speaker_file(Path(key), safe_open, size))
        self._voice_files = files

        latest: dict[str, dict[str, Any]] = {}
        for _inode, data in files.values():
            if data is None or self._is_builtin_voice_name(data["voice_name_lower"]):
                continue
            name = data["voice_name_lower"]
            if name not in latest or int(data.get("created_at", 0) or 0) >= int(latest[name].get("created_at", 0) or 0):
                latest[name] = data
        for name, path in getattr(self, "_disk_voices", {}).items():
            if latest.get(name, {}).get("file_path") == path:
                continue
            # Deleted or replaced through another API process.
            current = self.uploaded_speakers.get(name)
            if current is not None and current.get("file_path") == path:
                del self.uploaded_speakers[name]
            self._forget_voice_caches(name)
        for name, data in latest.items():
            current = self.uploaded_speakers.get(name)
            if current is None or current.get("file_path") != data["file_path"]:
                if current is not None:
                    self._forget_voice_caches(name)
                self.uploaded_speakers[name] = dict(data)
            self._last_upload_ts = max(self._last_upload_ts, int(data.get("created_at", 0) or 0))
        self._disk_voices = {name: data["file_path"] for name, data in latest.items()}

    def _remember_written_voice(self, voice_name_lower: str, file_path: Path, speaker_data: dict[str, Any]) -> None:
        """Record a voice file this process just wrote, so a refresh does not re-read it."""
        self._voice_files[str(file_path)] = (file_path.stat().st_ino, dict(speaker_data))
        self._voice_listing = None  # the next refresh rebuilds from the directory
        self._disk_voices[voice_name_lower] = str(file_path)

    def _forget_voice_caches(self, voice_name_lower: str) -> None:
        getattr(self, "_ref_audio_data_url_cache", {}).pop(voice_name_lower, None)
        speaker_cache = getattr(self, "_speaker_cache", None)
        if speaker_cache is not None:
            speaker_cache.clear(voice_name_lower)

    @contextlib.asynccontextmanager
    async def _voice_registry_lock(self):
        """Serialize voice registration in this process and across API processes.

        Holds the speaker directory's file lock and refreshes the registry, so
        upload caps, the registration policy and upload timestamps see every
        process's voices.
        """
        async with self._upload_lock, self._voice_file_lock:
            self._refresh_uploaded_speakers(force=True)
            yield

    @staticmethod
    def _save_voice_file(
        save_file: Any, tensors: dict[str, torch.Tensor], file_path: Path, metadata: dict[str, str]
    ) -> None:
        """Write a voice file under a temporary name and rename it into place.

        Other API processes scan the directory; they never see a partial file.
        """
        tmp_path = file_path.with_name(f".{file_path.name}.tmp")
        try:
            save_file(tensors, str(tmp_path), metadata=metadata)
            os.replace(tmp_path, file_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def _get_available_speakers(self) -> set[str]:
        """Return all built-in, precomputed, and runtime-uploaded speakers."""
        self._refresh_uploaded_speakers()
        available_speakers = set(self.uploaded_speakers)
        if self._adapter is not None:
            available_speakers.update(self._adapter.capabilities.supported_speakers)
            available_speakers.update(self._adapter.capabilities.precomputed_speakers)
        return available_speakers

    def _get_available_voices(self) -> set[str]:
        """Get all voice names accepted by the API, including the placeholder default."""
        return self._get_available_speakers() | {_DEFAULT_VOICE_NAME}

    def _voice_created_at(self, voice_lower: str) -> int:
        """Return the upload timestamp of an uploaded voice, or 0 for built-ins.

        Plumbed through to the model-side cache key so that delete + re-upload
        of the same name yields a fresh cache slot.
        """
        info = self.uploaded_speakers.get(voice_lower)
        return int(info.get("created_at", 0)) if info else 0

    def _load_uploaded_audio(self, voice_name: str) -> tuple[np.ndarray, int] | None:
        """Load decoded audio samples + sample rate from an uploaded voice's safetensors."""
        voice_name_lower = voice_name.lower()
        info = self.uploaded_speakers.get(voice_name_lower)
        if info is None or info.get("embedding_source") != "audio":
            return None
        file_path = Path(info["file_path"])
        if not file_path.exists():
            logger.warning("Voice file not found for %s: %s", voice_name, file_path)
            return None
        try:
            from safetensors import safe_open
        except ImportError:
            logger.error("The 'safetensors' package is required to load uploaded voices")
            return None
        try:
            with safe_open(str(file_path), framework="pt") as f:
                if "audio" not in f.keys():
                    return None
                samples = f.get_tensor("audio").numpy()
                sr = int((f.metadata() or {}).get("sample_rate", info.get("sample_rate", 0)))
        except Exception as e:
            logger.error("Could not load audio for voice %s: %s", voice_name, e)
            return None
        if sr <= 0:
            return None
        return samples, sr

    def _load_registered_reference(self, reference: RegisteredVoiceReference) -> tuple[np.ndarray, int]:
        """Load one captured generation without retaining a data URI or waveform.

        Keep the legacy WAV conversion on cache misses to preserve PCM16
        quantization. A missing/deleted generation fails instead of substituting
        a newer upload with the same name. Called off the event loop.
        """
        from safetensors import safe_open

        path = Path(reference.file_path)
        if not _validate_path_within_directory(path, self.uploaded_speakers_dir):
            raise ValueError("Invalid registered reference path")
        with safe_open(str(path), framework="pt") as f:
            metadata = f.metadata() or {}
            if int(metadata.get("created_at", 0)) != reference.created_at:
                raise ValueError("Registered reference generation changed")
            samples = f.get_tensor("audio").numpy()
            sr = int(metadata["sample_rate"])
        # Match _get_uploaded_audio_data's WAV subtype and the resolver's float32
        # channel mixing, without base64 serialization or any persistent copy.
        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV")
        buf.seek(0)
        waveform, sr = sf.read(buf, dtype="float32")
        waveform, sr, _, _ = self._finalize_fetched_ref_audio(waveform, sr)
        return waveform, sr

    def _get_uploaded_audio_data(self, voice_name: str) -> str | None:
        """Return a base64-encoded WAV data URL for an uploaded voice.

        Memoized so the WAV re-encode runs once per voice per process.
        """
        voice_name_lower = voice_name.lower()
        cached = self._ref_audio_data_url_cache.get(voice_name_lower)
        if cached is not None:
            return cached

        data = self._load_uploaded_audio(voice_name)
        if data is None:
            return None
        samples, sr = data
        try:
            buf = io.BytesIO()
            sf.write(buf, samples, sr, format="WAV")
            audio_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            data_url = f"data:audio/wav;base64,{audio_b64}"
        except Exception as e:
            logger.error("Could not encode voice %s as WAV: %s", voice_name, e)
            return None
        self._ref_audio_data_url_cache[voice_name_lower] = data_url
        return data_url

    def _get_uploaded_speaker_embedding(self, voice_name: str) -> list[float] | None:
        """Load a pre-computed speaker embedding from an uploaded voice's safetensors.

        Returns ``None`` if the voice has audio (not a direct embedding)."""
        voice_name_lower = voice_name.lower()
        info = self.uploaded_speakers.get(voice_name_lower)
        if info is None or info.get("embedding_source") != "direct":
            return None
        file_path = Path(info["file_path"])
        if not file_path.exists():
            logger.warning("Embedding file not found for voice %s: %s", voice_name, file_path)
            return None
        if not _validate_path_within_directory(file_path, self.uploaded_speakers_dir):
            logger.error("File path traversal detected for voice %s: %s", voice_name, file_path)
            return None
        try:
            from safetensors.torch import load_file
        except ImportError:
            logger.error("The 'safetensors' package is required to load speaker embeddings")
            return None
        try:
            tensors = load_file(str(file_path))
            if "speaker_embedding" not in tensors:
                logger.warning("Key 'speaker_embedding' missing in %s", file_path)
                return None
            return tensors["speaker_embedding"].squeeze().tolist()
        except Exception as e:
            logger.error("Could not load embedding for voice %s: %s", voice_name, e)
            return None

    def _apply_uploaded_speaker(self, request: OpenAICreateSpeechRequest) -> str | None:
        """Resolve ``request.voice`` against uploaded speakers, mutating
        ``request.ref_audio`` / ``request.ref_text`` in place. Returns an
        error string if the voice is invalid, else ``None``.
        """
        if request.voice is None or request.ref_audio is not None:
            return None

        voice_lower = request.voice.lower()
        if voice_lower not in self.uploaded_speakers:
            label = _NO_BUILTIN_SPEAKER_LABELS.get(self._tts_model_type or "")
            if label is not None:
                return (
                    f"Unknown voice '{request.voice}'. {label} has no "
                    f"built-in speakers. Upload a voice first via "
                    f"POST /v1/audio/voices, or use ref_audio + ref_text."
                )
            return None

        speaker_info = self.uploaded_speakers[voice_lower]
        if speaker_info.get("embedding_source") == "direct":
            return (
                f"Uploaded voice '{request.voice}' uses a speaker embedding "
                f"(Qwen3-only). Re-upload with an audio file for this model."
            )

        audio_data = self._get_uploaded_audio_data(request.voice)
        if not audio_data:
            return f"Audio file for uploaded voice '{request.voice}' is missing"

        request.ref_audio = audio_data
        if not request.ref_text or not request.ref_text.strip():
            stored_ref_text = speaker_info.get("ref_text")
            if stored_ref_text:
                request.ref_text = stored_ref_text

        logger.info("Resolved uploaded voice '%s' for %s", voice_lower, self._tts_model_type)
        return None

    def _check_upload_cap(self) -> None:
        if len(self.uploaded_speakers) >= self._max_uploaded_speakers:
            raise ValueError(
                f"Uploaded voice limit reached ({self._max_uploaded_speakers}). "
                f"Delete an existing voice before registering a new one, or raise "
                f"the cap via SPEAKER_MAX_UPLOADED."
            )

    def _is_builtin_voice_name(self, voice_name_lower: str) -> bool:
        adapter = getattr(self, "_adapter", None)
        caps = adapter.capabilities if adapter is not None else None
        return caps is not None and (
            voice_name_lower in caps.supported_speakers or voice_name_lower in caps.precomputed_speakers
        )

    def _drop_shadowing_uploads(self) -> None:
        """Uploads are restored from disk before the adapter exists, so a name
        registered under a built-in speaker before the collision guard would
        keep shadowing it across restarts. Drop such entries from the registry;
        the file stays on disk for the operator to remove."""
        caps = self._adapter.capabilities if self._adapter is not None else None
        if caps is None:
            return
        for voice_name_lower in list(self.uploaded_speakers):
            if voice_name_lower in caps.supported_speakers or voice_name_lower in caps.precomputed_speakers:
                info = self.uploaded_speakers.pop(voice_name_lower)
                logger.warning(
                    "Uploaded voice %r shadows a built-in speaker and is ignored; remove %s to clear this warning.",
                    voice_name_lower,
                    info.get("file_path"),
                )

    def _check_registration_allowed(self, voice_name_lower: str, name: str) -> None:
        """Reject names that would shadow a built-in voice or, under the
        immutable policy, silently overwrite an existing upload."""
        caps = self._adapter.capabilities if self._adapter is not None else None
        if caps is not None and (
            voice_name_lower in caps.supported_speakers or voice_name_lower in caps.precomputed_speakers
        ):
            raise ValueError(
                f"Voice name '{name}' is reserved by a built-in speaker of this model; choose a different name."
            )
        if self._registration_policy == "immutable" and voice_name_lower in self.uploaded_speakers:
            raise ValueError(
                f"Voice '{name}' already exists and VLLM_OMNI_SPEAKER_REGISTRATION_POLICY is 'immutable'; "
                f"delete it first via DELETE /v1/audio/voices/{name}."
            )

    def _evict_existing_upload(self, voice_name_lower: str, name: str) -> None:
        """Drop an existing upload with this name so the caller can re-register it."""
        if voice_name_lower not in self.uploaded_speakers:
            return
        old = self.uploaded_speakers.pop(voice_name_lower)
        self._disk_voices.pop(voice_name_lower, None)
        self._ref_audio_data_url_cache.pop(voice_name_lower, None)
        old_path = old.get("file_path")
        if old_path:
            try:
                Path(old_path).unlink(missing_ok=True)
            except Exception as e:
                logger.warning("Failed to remove previous file for '%s': %s", name, e)
        self._speaker_cache.clear(voice_name_lower)
        logger.info("Speaker '%s' re-uploaded; previous cache and file overwritten", name)

    async def upload_voice(
        self,
        audio_file: UploadFile,
        consent: str,
        name: str,
        *,
        ref_text: str | None = None,
        speaker_description: str | None = None,
        model_preset_fingerprint: str | None = None,
    ) -> dict:
        """Upload a new voice sample."""
        name = _validate_speaker_name(name)
        # Normalize optional strings: treat whitespace-only as absent
        if ref_text is not None:
            ref_text = ref_text.strip() or None
        if speaker_description is not None:
            speaker_description = speaker_description.strip() or None
        # Validate file size (max 10MB)
        MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
        audio_file.file.seek(0, 2)  # Seek to end
        file_size = audio_file.file.tell()
        audio_file.file.seek(0)  # Reset to beginning

        if file_size > MAX_FILE_SIZE:
            raise ValueError(f"File size exceeds maximum limit of 10MB. Got {file_size} bytes.")

        # Normalize the declared type (drop parameters such as ";codecs=opus",
        # map aliases); detect it from the filename if it is missing or generic.
        mime_type = (audio_file.content_type or "").partition(";")[0].strip().lower()
        if mime_type in ("", "application/octet-stream"):
            mime_type = _UPLOAD_MIME_BY_EXTENSION.get(Path(audio_file.filename).suffix.lower(), "audio/wav")
        mime_type = _UPLOAD_MIME_ALIASES.get(mime_type, mime_type)

        if mime_type not in _UPLOAD_MIME_TYPES:
            raise ValueError(f"Unsupported MIME type: {mime_type}. Allowed: {sorted(_UPLOAD_MIME_TYPES)}")

        # Read content before acquiring the lock; decode happens inside.
        content = await audio_file.read()

        async with self._voice_registry_lock():
            voice_name_lower = name.lower()
            self._check_registration_allowed(voice_name_lower, name)
            if voice_name_lower not in self.uploaded_speakers:
                self._check_upload_cap()

            sanitized_name = _sanitize_filename(name)
            sanitized_consent = _sanitize_filename(consent)
            timestamp = self._next_upload_timestamp()
            file_suffix = Path(audio_file.filename).suffix
            file_ext = file_suffix[1:] if file_suffix and len(file_suffix) > 1 else "wav"
            sanitized_ext = _sanitize_filename(file_ext)
            if not sanitized_ext or sanitized_ext == "file":
                sanitized_ext = "wav"

            filename = f"{sanitized_name}_{sanitized_consent}_{timestamp}.safetensors"
            file_path = self.uploaded_speakers_dir / filename
            if not _validate_path_within_directory(file_path, self.uploaded_speakers_dir):
                raise ValueError("Invalid file path: potential path traversal attack detected")

            try:
                wav_np, sr = sf.read(io.BytesIO(content))
            except Exception as e:
                if not _is_non_soundfile_container(content):
                    raise ValueError(f"Could not decode audio file: {e}")
                try:
                    # Same vLLM loader as inline ref_audio for containers soundfile cannot read.
                    wav_np, sr = await asyncio.to_thread(AudioMediaIO().load_bytes, content)
                except Exception as exc:
                    raise ValueError(f"Could not decode audio file: {exc}")
            duration = len(wav_np) / sr if sr > 0 else 0.0
            _check_ref_audio_duration(duration)

            speaker_data: dict[str, Any] = {
                "name": name,
                "voice_name_lower": voice_name_lower,
                "consent": consent,
                "file_path": str(file_path),
                "created_at": timestamp,
                "mime_type": mime_type,
                "original_filename": audio_file.filename,
                "file_size": file_size,
                "sample_rate": int(sr),
                "ref_text": ref_text,
                "embedding_source": "audio",
            }
            if speaker_description:
                speaker_data["speaker_description"] = speaker_description
            if model_preset_fingerprint:
                speaker_data["model_preset_fingerprint"] = model_preset_fingerprint

            try:
                from safetensors.torch import save_file
            except ImportError as exc:
                raise ValueError("safetensors is required for voice upload") from exc
            try:
                audio_tensor = torch.from_numpy(np.asarray(wav_np, dtype=np.float32)).contiguous()
                self._save_voice_file(
                    save_file,
                    {"audio": audio_tensor},
                    file_path,
                    self._speaker_metadata_to_header(speaker_data),
                )
            except Exception as e:
                raise ValueError(f"Failed to save voice file: {e}")

            # Retire a previous upload only once its replacement is in place, so
            # other API processes never see the voice missing.
            self._evict_existing_upload(voice_name_lower, name)
            self.uploaded_speakers[voice_name_lower] = speaker_data
            self._remember_written_voice(voice_name_lower, file_path, speaker_data)

        logger.info("Uploaded new voice '%s' with consent ID '%s'", name, consent)

        # Return voice information without exposing the server file path
        result = {
            "name": name,
            "consent": consent,
            "created_at": timestamp,
            "mime_type": mime_type,
            "file_size": file_size,
        }
        if speaker_data.get("ref_text"):
            result["ref_text"] = speaker_data["ref_text"]
        if speaker_data.get("speaker_description"):
            result["speaker_description"] = speaker_data["speaker_description"]
        return result

    async def upload_voice_embedding(self, embedding_json: str, consent: str, name: str) -> dict:
        """Upload a voice from a pre-computed speaker embedding.

        Stores the embedding as a safetensors file and marks it immediately
        ready (no audio processing needed).

        Args:
            embedding_json: JSON-encoded list of floats (1024 or 2048 dim).
            consent: Consent recording ID.
            name: Name for the new voice.

        Returns:
            dict with voice information.
        """
        name = _validate_speaker_name(name)
        try:
            embedding = json.loads(embedding_json)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"'speaker_embedding' must be valid JSON: {exc}") from exc

        if not isinstance(embedding, list) or not embedding:
            raise ValueError("'speaker_embedding' must be a non-empty list of numbers")

        if len(embedding) > 4096:
            raise ValueError("'speaker_embedding' exceeds maximum length (4096 elements)")

        if not all(isinstance(x, (int, float)) for x in embedding):
            raise ValueError("'speaker_embedding' must contain only numeric values")

        if not all(math.isfinite(x) for x in embedding):
            raise ValueError("'speaker_embedding' values must be finite (no NaN or Inf)")

        emb_dim = len(embedding)
        dim_err = self._adapter.validate_tts_embedding_dim(emb_dim) if self._adapter is not None else None
        if dim_err is not None:
            raise ValueError(dim_err)

        async with self._voice_registry_lock():
            voice_name_lower = name.lower()
            self._check_registration_allowed(voice_name_lower, name)
            if voice_name_lower not in self.uploaded_speakers:
                self._check_upload_cap()

            sanitized_name = _sanitize_filename(name)
            sanitized_consent = _sanitize_filename(consent)
            timestamp = self._next_upload_timestamp()

            tensor = torch.tensor(embedding, dtype=torch.float32)
            filename = f"{sanitized_name}_{sanitized_consent}_{timestamp}.safetensors"
            file_path = self.uploaded_speakers_dir / filename
            if not _validate_path_within_directory(file_path, self.uploaded_speakers_dir):
                raise ValueError("Invalid file path: potential path traversal attack detected")

            speaker_data: dict[str, Any] = {
                "name": name,
                "voice_name_lower": voice_name_lower,
                "consent": consent,
                "file_path": str(file_path),
                "created_at": timestamp,
                "mime_type": "application/x-safetensors",
                "original_filename": filename,
                "embedding_source": "direct",
                "embedding_dim": emb_dim,
            }
            try:
                from safetensors.torch import save_file
            except ImportError as exc:
                raise ValueError("safetensors is required for embedding upload") from exc
            self._save_voice_file(
                save_file,
                {"speaker_embedding": tensor},
                file_path,
                self._speaker_metadata_to_header(speaker_data),
            )
            speaker_data["file_size"] = file_path.stat().st_size

            # Retire a previous upload only once its replacement is in place, so
            # other API processes never see the voice missing.
            self._evict_existing_upload(voice_name_lower, name)
            self.uploaded_speakers[voice_name_lower] = speaker_data
            self._remember_written_voice(voice_name_lower, file_path, speaker_data)

        logger.info("Uploaded voice '%s' from speaker embedding (%d-dim)", name, emb_dim)

        return {
            "name": name,
            "consent": consent,
            "created_at": timestamp,
            "embedding_source": "direct",
            "embedding_dim": emb_dim,
        }

    async def delete_voice(self, name: str):
        """
        Delete an uploaded voice.

        Args:
            name: Voice name to delete
        """
        async with self._voice_registry_lock():
            voice_name_lower = name.lower()
            built_in_speakers = self._get_available_voices() - set(self.uploaded_speakers)

            if voice_name_lower in built_in_speakers:
                err = f"Cannot delete built-in voice '{name}'"
                raise InvalidPresetVoiceReferenceError(err)

            if voice_name_lower not in self.uploaded_speakers:
                err = f"Voice '{name}' not found"
                raise InvalidVoiceReferenceError(err)

            speaker_info = self.uploaded_speakers.pop(voice_name_lower)
            self._disk_voices.pop(voice_name_lower, None)
            self._ref_audio_data_url_cache.pop(voice_name_lower, None)

            file_path = speaker_info.get("file_path")
            if file_path:
                try:
                    Path(file_path).unlink(missing_ok=True)
                except Exception as e:
                    logger.warning("Failed to delete audio file for '%s': %s", name, e)

            self._speaker_cache.clear(voice_name_lower)

        logger.info("Deleted voice '%s'", name)

    def _finalize_fetched_ref_audio(self, wav_np: np.ndarray, sr: int) -> tuple[np.ndarray, int, str, float]:
        wav_np = np.asarray(wav_np, dtype=np.float32)
        if wav_np.ndim > 1:
            wav_np = np.mean(wav_np, axis=-1)
        sr = int(sr)
        duration = len(wav_np) / sr if sr > 0 else 0.0
        _check_ref_audio_duration(duration)
        # Own the buffer: a view could retain a much larger decoded allocation.
        waveform = np.array(wav_np, dtype=np.float32, order="C", copy=True)
        artifact_key = self._make_ref_audio_artifact_cache_key(waveform, sr)
        return waveform, sr, artifact_key, duration

    @staticmethod
    def _make_ref_audio_artifact_cache_key(wav: np.ndarray, sr: int) -> str:
        wav_f32 = wav.astype(np.float32, copy=False).reshape(-1)
        h = hashlib.sha1()
        h.update(int(sr).to_bytes(4, byteorder="little", signed=False))
        h.update(int(wav_f32.size).to_bytes(8, byteorder="little", signed=False))
        h.update(wav_f32.tobytes(order="C"))
        return h.hexdigest()
