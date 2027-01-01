# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Strict batched codec-to-waveform stage for MiniCPM-o 4.5."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.utils.device_copy import to_device_nonblocking

from .code2wav.graphs import ResidentAttCache, _format_memory_delta, _memory_snapshot
from .code2wav.token2wav import (
    BatchedToken2Wav,
    BatchedToken2WavState,
    PromptFeatures,
    row_offset_signature,
    state_shape_signature,
)
from .code2wav.watchdog import Code2WavWatchdog
from .config import read_bool_flag, resolve_token2wav_trt_config, stage_connector_extra
from .handoff import TEXT_WITHOUT_AUDIO_KEY

if TYPE_CHECKING:
    from vllm_omni.core.sched.output import OmniRequestPrewarm

logger = init_logger(__name__)


_DEFAULT_PROMPT_WAV = Path("assets") / "HT_ref_audio.wav"
_FALLBACK_PROMPT_WAVS = (
    _DEFAULT_PROMPT_WAV,
    Path("system_ref_audio.wav"),
    Path("assets") / "system_ref_audio.wav",
)


@lru_cache(maxsize=8)
def _resolve_model_dir(model_ref: str, revision: str | None = None) -> str:
    """Resolve ``model_ref`` to a local directory containing the repo assets.

    ``model_config.model`` is a filesystem path in local deployments but a
    Hugging Face repo id in hub/CI deployments; the prompt-audio and
    token2wav asset lookups need a real directory either way.
    """
    if Path(model_ref).is_dir():
        return model_ref
    from vllm_omni.transformers_utils.repo_utils import hf_api

    return hf_api().snapshot_download(model_ref, revision=revision, allow_patterns=["assets/*"])


def _tf32_mode(extra: Mapping[str, Any]) -> str:
    """Ordinary TF32 for CFM DiT GEMMs (``"off"`` / ``"tf32"``).

    Enables ``allow_tf32`` on dense QKV/MLP and Triton ``input_precision="tf32"``
    dots. Not compensated TF32x3. ``token2wav_allow_tf32`` is the shipped YAML
    key; ``code2wav_allow_tf32`` and legacy env ``tf32x3`` / ``3xtf32`` alias it.
    Defaults to ``"tf32"`` unless explicitly disabled.

    Like the other stage booleans, an explicit ``null`` means "unset" and falls
    through to the alias and then to the default, and a value that is neither a
    boolean nor a known token raises instead of silently disabling TF32.
    """
    raw = os.environ.get("MINICPMO_CODE2WAV_TF32")
    value = raw if raw not in (None, "") else None
    if value is None:
        for key in ("token2wav_allow_tf32", "code2wav_allow_tf32"):
            candidate = extra.get(key)
            if candidate is not None:
                value = candidate
                break
    if value is None:
        return "tf32"
    if isinstance(value, bool):
        return "tf32" if value else "off"
    if isinstance(value, int) and value in (0, 1):
        return "tf32" if value else "off"
    if isinstance(value, str):
        token = value.strip().lower()
        if token in ("tf32", "tf32x3", "3xtf32", "flow", "1", "true", "yes"):
            return "tf32"
        if token in ("off", "0", "false", "no"):
            return "off"
    raise ValueError(f"token2wav_allow_tf32/MINICPMO_CODE2WAV_TF32 must be 'tf32'/'off' (or a boolean), got {value!r}")


@contextmanager
def _stage_matmul_policy(tf32_mode: str) -> Iterator[None]:
    """Apply this stage's TF32 matmul policy for the enclosed work.

    This stage owns the vocoder process. Restore its previous matmul
    policy after eager execution/capture. Explicitly disabling TF32 covers convolutions too.
    The idle prefetch runs the same preparation calls as chunk 0, so it
    runs under the same policy.

    ``tf32_mode`` is resolved once in ``__init__`` and passed in, so this
    never re-reads the stage config or the env var per forward, and it only
    touches the CUDA matmul policy where that policy exists.
    """
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_cuda():
        yield
        return
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = tf32_mode != "off"
        if tf32_mode == "off":
            torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        if tf32_mode == "off":
            torch.backends.cudnn.allow_tf32 = previous_cudnn


def default_prompt_wav(model_path: str, prompt_names: tuple[str, ...] = ()) -> str:
    """Return the model-bundled MiniCPM / Sage-Interaction prompt WAV path."""
    base = Path(model_path)
    candidates = tuple(Path("assets") / name for name in prompt_names) or _FALLBACK_PROMPT_WAVS
    for rel in candidates:
        candidate = base / rel
        if candidate.is_file():
            return str(candidate)
    return str(base / candidates[0])


def _batch_error(reason: str, **details: Any) -> RuntimeError:
    payload = {"reason": reason, **details}
    return RuntimeError(f"MiniCPMO45Code2WavBatchError {json.dumps(payload, sort_keys=True)}")


_EMPTY_U8_CPU = torch.empty(0, dtype=torch.uint8)
_EMPTY_LONG_CPU = torch.empty(0, dtype=torch.long)


def _scalar(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    t = type(value)
    if t is int or t is bool or t is str or t is float:
        return value
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[0].item() if value.numel() else default
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return _scalar(value[0], default) if value else default
    return value


_REF_TARGET_SAMPLE_RATE = 24000
# Overridable per deployment via ``ref_audio_max_seconds``.
_REF_MAX_SECONDS = 6.0
# Channel ceiling for the optional (channels, samples) downmix guard.
_REF_MAX_CHANNELS = 8


@lru_cache(maxsize=8)
def _get_resampler(orig_freq: int, new_freq: int):
    """Cached anti-aliased resampler matching token2wav's own loader.

    ``torchaudio`` is imported lazily (it is not a hard runtime requirement of
    this model on every platform) and the transform is built once per rate pair
    instead of once per request, keeping it off the first-packet path.
    """
    import torchaudio

    return torchaudio.transforms.Resample(orig_freq=orig_freq, new_freq=new_freq)


def _read_reference_wav(path: str) -> tuple[Any, int]:
    """Read a WAV file for :func:`_normalize_reference`.

    ``soundfile`` returns ``(samples, channels)`` for multi-channel files
    while the normalizer expects ``(channels, samples)``. Without the
    transpose a stereo prompt looks like a huge channel count, the downmix
    guard rejects it, and the caller silently falls back to the raw file --
    a second L0 value for the same content.
    """
    waveform, sample_rate_hz = sf.read(path, dtype="float32", always_2d=False)
    if getattr(waveform, "ndim", 1) > 1:
        waveform = waveform.T
    return waveform, int(sample_rate_hz)


def load_default_prompt_audio(
    model_ref: str, revision: str | None = None, *, prompt_names: tuple[str, ...] = ()
) -> tuple[Any, int] | None:
    """Load the model-bundled prompt WAV, returning ``None`` when it is absent."""
    model_dir = _resolve_model_dir(model_ref, revision=revision)
    prompt_path = Path(default_prompt_wav(model_dir, prompt_names))
    if not prompt_path.is_file():
        return None
    return _read_reference_wav(str(prompt_path))


def _normalize_reference(
    ref_audio: Any,
    sample_rate_hz: int,
    *,
    max_seconds: float = _REF_MAX_SECONDS,
) -> tuple[torch.Tensor, int]:
    """Normalize a per-request reference waveform onto a shared grid.

    MiniCPM-o streaming uses the reference-audio length as the CFM attention
    cache origin (L0). Unnormalized references give every request a distinct
    L0, which explodes the CFM CUDA-graph cache key space (see #6628). Fold
    every reference onto the same sample rate and a fixed length (truncate
    long ones, zero-pad short ones) so L0 becomes one constant value.

    References longer than ``max_seconds`` are truncated with a warning;
    the window is configurable via ``ref_audio_max_seconds``.
    """
    tensor = torch.as_tensor(ref_audio, dtype=torch.float32)
    if tensor.dim() > 1:
        # (channels, samples) -> mono; plain reshape(-1) would interleave.
        # Upstream flattens request references to 1-D, so anything else is a
        # non-standard caller: reject layouts we cannot downmix unambiguously
        # instead of silently averaging the waveform away.
        if tensor.shape[0] > _REF_MAX_CHANNELS:
            raise ValueError(f"reference audio must be 1-D or (channels, samples); got shape {tuple(tensor.shape)}")
        tensor = tensor.mean(dim=0)
    waveform = tensor.reshape(-1).cpu().contiguous()
    if waveform.numel() == 0:
        # Keep the caller's "empty_ref_audio" error path intact: an empty
        # waveform must not be zero-padded into a valid-length reference.
        return waveform, _REF_TARGET_SAMPLE_RATE
    if sample_rate_hz != _REF_TARGET_SAMPLE_RATE:
        # Match token2wav's own loader (torchaudio, anti-aliased): it only
        # resamples when the stored rate differs, so this output is what the
        # model consumes.
        waveform = _get_resampler(sample_rate_hz, _REF_TARGET_SAMPLE_RATE)(waveform.view(1, -1)).view(-1).contiguous()
    max_samples = max(1, int(max_seconds * _REF_TARGET_SAMPLE_RATE))
    if waveform.numel() > max_samples:
        logger.warning(
            "Reference audio is %.2fs, truncating to the %.2fs window (set ``ref_audio_max_seconds`` to keep more).",
            waveform.numel() / _REF_TARGET_SAMPLE_RATE,
            max_seconds,
        )
        waveform = waveform[:max_samples].contiguous()
    elif waveform.numel() < max_samples:
        # Zero-pad short references so every request shares one L0; trailing
        # silence has minimal style impact (verified via E3 WER/SIM).
        waveform = torch.nn.functional.pad(waveform, (0, max_samples - waveform.numel()))
    return waveform, _REF_TARGET_SAMPLE_RATE


def reference_campplus_fbank_frames(max_seconds: float) -> int:
    """16 kHz CAM++ fbank length of one normalized reference window.

    Prompt preparation resamples the fixed 24 kHz window to 16 kHz and runs
    Kaldi fbank with a 25 ms window, a 10 ms shift, and ``snip_edges``. The
    CPU-reference TensorRT profile must cover this length before serving.
    """
    import torchaudio.compliance.kaldi as kaldi
    from vllm.multimodal.audio import AudioResampler

    samples_24k = max(1, int(max_seconds * _REF_TARGET_SAMPLE_RATE))
    waveform_16k = AudioResampler(target_sr=16000).resample(
        torch.zeros(samples_24k, dtype=torch.float32).numpy(),
        orig_sr=_REF_TARGET_SAMPLE_RATE,
    )
    features = kaldi.fbank(
        torch.from_numpy(waveform_16k).unsqueeze(0),
        num_mel_bins=80,
        dither=0,
        sample_frequency=16000,
    )
    return int(features.shape[0])


def _codec_tensor(value: Any, fallback: torch.Tensor, *, keep_on_cpu: bool = False) -> torch.Tensor:
    # Codec ids arrive from the connector as host data. A pageable host copy
    # would block the host once per request per step; stage them pinned unless
    # the model consumes host token lists directly (e.g. MiniCPM-o 5.5
    # CausalVocoder), where copying CPU -> CUDA -> .tolist() would force a
    # blocking D2H sync per request on every step.
    if isinstance(value, torch.Tensor):
        flat = value.reshape(-1).to(dtype=torch.long)
        if keep_on_cpu and flat.device.type == "cpu":
            return flat
        return to_device_nonblocking(flat, fallback.device)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        host = torch.as_tensor(value, dtype=torch.long).reshape(-1)
        if keep_on_cpu:
            return host
        return to_device_nonblocking(host, fallback.device)
    return fallback.reshape(-1).to(dtype=torch.long)


# Keys the runner stamps on every step regardless of stage input (see
# OmniGPUModelRunner._preprocess and the NPU _gather_runtime_additional_information
# override). A step carrying only these has no producer payload at all.
_RUNNER_STAMPED_KEYS = frozenset({"request_id", "req_id", "generated_len", "meta"})
_PRODUCER_META_KEYS = frozenset(
    {
        "cache_epoch",
        "chunk_seq",
        "code_flat_numel",
        "last_chunk",
        "prompt_cache_id",
        "prompt_wav",
        "ref_audio_sr",
    }
)


def _carries_stage_payload(info: Mapping[str, Any], meta: Mapping[str, Any]) -> bool:
    """Whether this step carries anything the Talker stage actually sent.

    Any real async-chunk payload brings producer metadata along, whether the
    transport delivers it nested under ``meta`` or as flattened ``meta.*`` keys.
    """
    codes = info.get("codes")
    if isinstance(codes, Mapping) and any(value is not None for value in codes.values()):
        return True
    if any(key not in _RUNNER_STAMPED_KEYS for key in info):
        return True
    return any(meta.get(key) is not None for key in _PRODUCER_META_KEYS)


@dataclass(frozen=True)
class _RequestState:
    cache_epoch: int
    chunk_seq: int
    prompt_cache_id: str
    prompt_wav: str
    token2wav: BatchedToken2WavState


@dataclass
class _RuntimePrompt:
    cache_id: str
    path: str
    # Request ids whose committed chunk-0 reference is this entry.
    owners: set[str]
    # Request ids whose idle-step prefetch pins this entry until their chunk 0
    # or finish. Kept apart from ``owners``: chunk 0 commits and releases
    # ownership only through ``_request_prompt_keys``, so a chunk-0 reference
    # that differs from the prefetched one must not leave the prefetched entry
    # owned by the request forever, and no request id can collide with a pin.
    pins: set[str] = field(default_factory=set)


# Placeholders queued for an idle-step prefetch at once; beyond this a request
# prepares its reference inline at chunk 0.
_MAX_QUEUED_PREFETCHES = 32


@dataclass
class _RefPrefetch:
    ref_audio: torch.Tensor
    sample_rate: int
    # Set once phase A (materialize + prepare_prompt) has run; the record then
    # stays queued only for phase B (``token2wav_ref_prefetch_setup``).
    entry: _RuntimePrompt | None = None


@dataclass(frozen=True)
class _WorkItem:
    output_index: int
    state_id: str
    request_id: str
    cache_epoch: int
    chunk_seq: int
    prompt_cache_id: str
    prompt_wav: str
    last_chunk: bool
    tokens: torch.Tensor
    previous: _RequestState | None
    runtime_prompt_key: str | None
    duplex_epoch: int
    duplex_turn_id: int
    segment_text_utf8: torch.Tensor
    tts_is_last_chunk: bool
    segment_end: bool
    turn_end: bool
    has_payload: bool = True
    text_without_audio: bool = False


def _slot_resident(item: _WorkItem) -> bool:
    if item.previous is None:
        return False
    return isinstance(item.previous.token2wav.flow_cache.get("estimator_att_cache"), ResidentAttCache)


def _u8_bytes_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Zero-allocation C memcmp via CPython memoryview for contiguous 1D uint8 views."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    nbytes = int(a.nbytes)
    if nbytes == 0:
        return True
    if a.dtype == np.uint8 and a.flags.c_contiguous and b.flags.c_contiguous:
        return memoryview(a).cast("B") == memoryview(b).cast("B")
    return bool(np.array_equal(a, b))


class MiniCPMO45Code2Wav(nn.Module):
    """LLM_GENERATION model with request-owned state and compatible batching."""

    default_prompt_names: tuple[str, ...] = ()
    input_modalities = "audio"
    have_multimodal_outputs = True
    enable_update_additional_information = True
    replace_runtime_additional_information = True
    requires_raw_input_tokens = True
    requires_request_ids = True
    requires_exact_input_shape = True
    mm_cpu_outputs_immutable = True
    _supports_raw_ref_prompt_cache = True
    _keep_codec_tokens_on_cpu = False
    has_preprocess = False
    has_postprocess = False

    # Returned CUDA payloads own their storage (including HiFT graph results).
    # Subsequent forwards/state updates never mutate it; the runner can retain
    # the tensors and copy to host without taking another device snapshot.
    owns_generation_output_storage = True

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        super().__init__()
        del prefix
        self.vllm_config = vllm_config
        self.model_path = str(vllm_config.model_config.model)
        self._model_revision = getattr(vllm_config.model_config, "revision", None)
        self.backend: BatchedToken2Wav | None = None
        self._watchdog = Code2WavWatchdog.from_environment()
        self._states: dict[str, _RequestState] = {}
        self._runtime_prompts: OrderedDict[str, _RuntimePrompt] = OrderedDict()
        self._request_prompt_keys: dict[str, str] = {}
        self._runtime_prompt_dir = tempfile.TemporaryDirectory(
            prefix="minicpmo45-runtime-prompts-",
        )
        from vllm_omni.platforms import current_omni_platform

        extra = self._extra_config()
        # Resolved on every platform so an invalid value fails at startup
        # instead of inside the first forward/prefetch (_stage_matmul_policy).
        self._tf32_mode = _tf32_mode(extra)
        self._runtime_prompt_cache_size = int(extra.get("token2wav_runtime_prompt_cache_size", 4))
        if self._runtime_prompt_cache_size < 0:
            raise ValueError("MiniCPM-o Code2Wav runtime prompt cache capacity must be >= 0")
        self._setup_cache_size = int(extra.get("token2wav_setup_cache_size", 1))
        if self._setup_cache_size < 0:
            raise ValueError("MiniCPM-o Code2Wav setup cache capacity must be >= 0")
        # Reference prefetch: the async-chunk placeholder reaches this stage
        # well before chunk 0, so idle steps can warm the same content-addressed
        # prompt caches that chunk 0 would otherwise fill inline. By default
        # only the prompt is warmed (phase A: materialize + prepare_prompt) and
        # chunk 0 still runs setup_batch inline. ``token2wav_ref_prefetch_setup``
        # also warms the batch-1 setup (phase B), a ~100 ms CFM pass that
        # competes with the thinker's decode on a shared GPU.
        self._ref_prefetch_enabled = read_bool_flag(extra, "token2wav_ref_prefetch", True)
        self._ref_prefetch_setup = read_bool_flag(extra, "token2wav_ref_prefetch_setup", False)
        self._ref_cpu_prefetch_workers = int(extra.get("token2wav_ref_cpu_prefetch_workers", 0))
        if self._ref_cpu_prefetch_workers < 0:
            raise ValueError("token2wav_ref_cpu_prefetch_workers must be >= 0")
        self._ref_prefetch_max_waiters = int(extra.get("token2wav_ref_prefetch_max_waiters", 1))
        if self._ref_prefetch_max_waiters < 1:
            raise ValueError("token2wav_ref_prefetch_max_waiters must be >= 1")
        self._prefetch_queue: OrderedDict[str, _RefPrefetch] = OrderedDict()
        self._prefetch_pins: dict[str, str] = {}
        self._prefetch_setup_holder: str | None = None
        # The holder's prompt features, to check its setup is still cached.
        self._prefetch_setup_features: PromptFeatures | None = None
        self._connector_config = {
            "token2wav_capture_reference_frontend": read_bool_flag(
                extra, "token2wav_capture_reference_frontend", False
            ),
            "flow_reference_max_codec_frames": int(extra.get("flow_reference_max_codec_frames", 0)),
            "flow_cuda_relative_sdpa": read_bool_flag(extra, "flow_cuda_relative_sdpa", False),
            "codec_chunk_frames": int(extra.get("codec_chunk_frames", 25)),
            "initial_codec_chunk_frames": int(extra.get("initial_codec_chunk_frames", 0)),
            "codec_left_context_frames": int(extra.get("codec_left_context_frames", 3)),
            "hift_max_lazy_graphs": int(extra.get("hift_max_lazy_graphs", 8)),
            "hift_graph_codec_chunk_frames": list(extra.get("hift_graph_codec_chunk_frames") or ()),
            "hift_graph_first_chunk_frames": list(extra.get("hift_graph_first_chunk_frames") or ()),
            "hift_graph_continuation_frames": list(extra.get("hift_graph_continuation_frames") or ()),
            "hift_graph_exact_batch_sizes": list(extra.get("hift_graph_exact_batch_sizes") or (1,)),
        }
        if "flow_cache_suffix_frames" in extra:
            self._connector_config["flow_cache_suffix_frames"] = extra["flow_cache_suffix_frames"]
        if self._connector_config["codec_chunk_frames"] <= 0 or self._connector_config["codec_left_context_frames"] < 0:
            raise ValueError(f"Invalid MiniCPM-o connector chunk configuration: {self._connector_config}")
        max_num_seqs = getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", None)
        raw_capture_batch_sizes = extra.get("hift_graph_capture_batch_sizes")
        # Default: powers of two below the scheduler's batch (capped at 32) and the cap itself.
        batch_cap = min(int(max_num_seqs), 32) if max_num_seqs else 32
        pow2 = [1 << i for i in range(batch_cap.bit_length()) if 1 << i < batch_cap] + [batch_cap]
        capture_batch_sizes = pow2 if raw_capture_batch_sizes is None else raw_capture_batch_sizes
        max_serial_batch = extra.get("max_serial_batch")
        max_serial_batch = 4 if max_serial_batch is None else int(max_serial_batch)
        self._hift_graph_config = {
            "enabled": read_bool_flag(extra, "enable_hift_graph", False),
            "capture_batch_sizes": capture_batch_sizes,
            "max_serial_batch": max_serial_batch,
        }
        enable_whole_euler = read_bool_flag(extra, "enable_whole_euler", True)
        max_graph_batch_raw = extra.get("max_graph_batch")
        max_graph_batch = int(max_graph_batch_raw) if max_graph_batch_raw is not None else None
        max_num_seqs = getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", None)
        micro_batch_size_raw = extra.get("micro_batch_size")
        if micro_batch_size_raw is not None:
            micro_batch_size = int(micro_batch_size_raw)
        else:
            # The Whole-Euler arena reserves one attention cache per micro-batch
            # row, so size it for the most requests this stage ever batches.
            micro_batch_size = min(int(max_num_seqs), max_graph_batch or 16) if max_num_seqs else None
        encoder_rows = extra.get("code2wav_encoder_graph_rows", 1)
        if isinstance(encoder_rows, (list, tuple)):
            encoder_rows = sorted({int(row) for row in encoder_rows})
        else:
            encoder_rows = list(range(1, int(encoder_rows) + 1))
        if not encoder_rows or any(row < 1 for row in encoder_rows):
            raise ValueError("MiniCPM-o code2wav_encoder_graph_rows must be positive")
        padded_history = int(extra.get("code2wav_encoder_padded_flow_history", 0))
        if padded_history < 0 or padded_history % 2:
            raise ValueError("code2wav_encoder_padded_flow_history must be zero or a positive even number")
        self._chunk_encoder_graph_config = {
            "padded_flow_history": padded_history,
            "padded_flow_continuations": os.getenv("VLLM_OMNI_REPLICA_ID", "0") == "0"
            and read_bool_flag(extra, "code2wav_encoder_padded_flow_continuations", False),
            "enabled": read_bool_flag(extra, "enable_code2wav_encoder_graph", False),
            "max_graphs": int(extra.get("code2wav_encoder_max_graphs", 8)),
            "capture_after": int(extra.get("code2wav_encoder_capture_after", 2)),
            "capture_after_precapture": read_bool_flag(extra, "code2wav_encoder_capture_after_precapture", False),
            "precapture_tails": read_bool_flag(extra, "code2wav_encoder_tail_precapture", False),
            "rows": [row for row in encoder_rows if not max_num_seqs or row <= int(max_num_seqs)],
        }
        max_companions_raw = extra.get("cfm_max_companions")
        if max_companions_raw is None:
            max_companions_raw = extra.get("max_companions")
        max_companions = 3 if max_companions_raw is None else int(max_companions_raw)
        if max_companions < 0:
            raise ValueError("MiniCPM-o cfm_max_companions must be >= 0")
        self._cfm_graph_config = {
            "enabled": read_bool_flag(extra, "enable_cfm_graph", False),
            "max_graphs": int(extra.get("cfm_max_graphs", 32)),
            "bucket_frames": int(extra.get("cfm_graph_bucket_frames", 0)),
            "capture_frames": extra.get("cfm_graph_capture_frames"),
            "offset_bucket_frames": int(extra.get("cfm_graph_offset_bucket_frames", 50)),
            "enable_whole_euler": enable_whole_euler,
            "max_serial_batch": max_serial_batch,
            "max_graph_batch": max_graph_batch,
            "micro_batch_size": micro_batch_size,
            "att_copy_max_bytes": int(extra.get("cfm_attention_copy_max_bytes", 0))
            if current_omni_platform.is_npu()
            else 0,
            "max_companions": max_companions,
            "pad_max_rows": extra.get("whole_euler_pad_max_rows"),
            # CUDA FP32 fusion respects the TF32 opt-out. CUDA/ROCm FP16 CFM
            # and NPU fusion do not depend on TF32. An explicit
            # ``cfm_fused_body`` overrides these defaults.
            "fused_body": read_bool_flag(
                extra,
                "cfm_fused_body",
                (current_omni_platform.is_cuda() and self._tf32_mode != "off")
                or (
                    (current_omni_platform.is_cuda() or current_omni_platform.is_rocm())
                    and (
                        read_bool_flag(extra, "token2wav_float16", False) or read_bool_flag(extra, "cfm_float16", False)
                    )
                )
                or current_omni_platform.is_npu(),
            ),
            "slot_pool": read_bool_flag(extra, "cfm_slot_pool", False),
            "row_offset_merge": read_bool_flag(extra, "cfm_row_offset_merge", False),
            # Keep one immutable prompt estimator-cache suffix per voice and
            # only a request-owned prefix in each state.
            "prompt_att_sharing": read_bool_flag(extra, "cfm_prompt_att_sharing", False),
            "segmented_att_copy_max_bytes": int(extra.get("cfm_attention_copy_max_bytes", 0))
            if current_omni_platform.is_npu()
            and os.getenv("VLLM_OMNI_REPLICA_ID") == "1"
            and read_bool_flag(extra, "secondary_vocoder_tight_memory", False)
            else 0,
        }
        # Exact-shape flow-encoder graphs (``FlowEncoderGraphs``, default off).
        # ``cfm_encoder_graph_rows`` is the largest row count or a list of counts.
        rows = extra.get("cfm_encoder_graph_rows", 8)
        rows = sorted({int(r) for r in rows}) if isinstance(rows, (list, tuple)) else list(range(1, int(rows) + 1))
        if any(r < 1 for r in rows):
            raise ValueError("MiniCPM-o cfm_encoder_graph_rows must be positive")
        self._encoder_graph_config = {
            "enabled": read_bool_flag(extra, "cfm_encoder_cuda_graph", False),
            "rows": [r for r in rows if not max_num_seqs or r <= int(max_num_seqs)],
            "token_widths": [int(w) for w in extra.get("cfm_encoder_graph_token_widths") or ()],
        }
        self._ref_max_seconds = float(extra.get("ref_audio_max_seconds", _REF_MAX_SECONDS))
        if self._ref_max_seconds <= 0:
            raise ValueError("MiniCPM-o Code2Wav ref_audio_max_seconds must be > 0")
        self._min_batch_size = int(extra.get("code2wav_min_batch_size", 1))
        if self._min_batch_size < 1:
            raise ValueError("MiniCPM-o Code2Wav code2wav_min_batch_size must be >= 1")
        self._warm_reference_tokenizer = read_bool_flag(extra, "token2wav_precapture_reference_tokenizer", False)
        self._ref_setup_batch_size = int(extra.get("ref_setup_batch_size", 1))
        if self._ref_setup_batch_size < 1:
            raise ValueError("ref_setup_batch_size must be positive")
        self._initial_batch_size = int(extra.get("code2wav_initial_batch_size", 0))
        if self._initial_batch_size < 0:
            raise ValueError("MiniCPM-o Code2Wav code2wav_initial_batch_size must be >= 0")
        if self._initial_batch_size and self._initial_batch_size < self._min_batch_size:
            raise ValueError("MiniCPM-o Code2Wav code2wav_initial_batch_size must be 0 or >= code2wav_min_batch_size")
        self._default_prompt_id = str(extra.get("prompt_cache_id", "HT_ref_audio"))
        self._prompt_wav_override = extra.get("prompt_wav")
        self._default_prompt_missing = False
        self._default_prompt_normalized: tuple[str, str] | None = None
        self._onset_merge = read_bool_flag(extra, "cfm_onset_merge", False)
        self._cross_turn_buckets = read_bool_flag(extra, "cfm_cross_turn_buckets", False)
        self._npu_cross_reference_batching = read_bool_flag(extra, "cfm_npu_cross_reference_batching", False)
        if self._npu_cross_reference_batching and self._min_batch_size != 1:
            logger.warning(
                "cfm_npu_cross_reference_batching requires code2wav_min_batch_size=1, but got %d; "
                "NPU cross-reference batching will remain inactive and existing dispatch will be used",
                self._min_batch_size,
            )
        # Merge the step's exact-shape buckets into one ragged solve: serving
        # steps hold one chunk per request, so per-bucket decoding would run CFM
        # once per row and never fill the wider graph buckets.
        self._cross_bucket_merge = read_bool_flag(extra, "cfm_cross_bucket_merge", False)
        self._cross_bucket_merge_limit = int(extra.get("cfm_cross_bucket_merge_limit", 0) or 0)
        self._row_offset_merge = self._cfm_graph_config["row_offset_merge"]
        self._precapture_empty_cache = read_bool_flag(extra, "cfm_precapture_empty_cache", False)

    @property
    def _default_prompt_wav(self) -> str:
        if self._prompt_wav_override is not None:
            return str(self._prompt_wav_override)
        return default_prompt_wav(self.model_path, self.default_prompt_names)

    def _normalized_default_prompt(self) -> tuple[str, str]:
        """Fold the shipped default prompt onto the request-reference grid.

        The shipped asset is 6.016 s and is loaded directly by token2wav, so a
        request without a reference would otherwise keep a second L0 value a
        couple of frames away from the normalized request references -- two
        graph-key families instead of one (both use ``ref_audio_max_seconds``).
        Returns ``(prompt_wav,
        prompt_cache_id)``; if the asset cannot be read, the shipped path is
        returned unchanged.
        """
        if self._default_prompt_normalized is not None:
            return self._default_prompt_normalized
        source = self._default_prompt_wav
        fallback = (source, self._default_prompt_id)
        try:
            waveform, sample_rate_hz = _read_reference_wav(source)
            normalized, target_sr = _normalize_reference(
                waveform,
                sample_rate_hz,
                max_seconds=self._ref_max_seconds,
            )
        except Exception:
            logger.warning("Could not normalize the default prompt %s; using it as-is", source)
            self._default_prompt_normalized = fallback
            return self._default_prompt_normalized
        if normalized.numel() == 0:
            self._default_prompt_normalized = fallback
            return self._default_prompt_normalized
        digest = sha256()
        digest.update(normalized.numpy().tobytes())
        digest.update(str(target_sr).encode())
        cache_id = f"default-ref-{digest.hexdigest()[:24]}-{target_sr}"
        path = Path(self._runtime_prompt_dir.name) / f"{cache_id}.wav"
        if not path.is_file():
            sf.write(path, normalized.numpy(), target_sr, format="WAV")
        logger.info("Default prompt normalized onto the %.2fs window: %s", self._ref_max_seconds, path)
        self._default_prompt_normalized = (str(path), cache_id)
        return self._default_prompt_normalized

    def _extra_config(self) -> dict[str, Any]:
        result = stage_connector_extra(self.vllm_config)
        if os.getenv("VLLM_OMNI_REPLICA_ID") == "1" and read_bool_flag(result, "secondary_vocoder_tight_memory", False):
            result.setdefault("cfm_attention_copy_max_bytes", 64 * 2**20)
            result["token2wav_setup_cache_size"] = 2
            result["token2wav_setup_host_cache_size"] = 64
            result["micro_batch_size"] = int(result.get("secondary_vocoder_micro_batch_size", 2))
        return result

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        return torch.zeros((input_ids.numel(), 1), device=input_ids.device, dtype=torch.float32)

    def compute_logits(self, hidden_states: Any, sampling_metadata: Any = None) -> None:
        return None

    def _prepare_reference(self, audio: Any, sample_rate: int) -> tuple[torch.Tensor, int]:
        return _normalize_reference(audio, sample_rate, max_seconds=self._ref_max_seconds)

    def _materialize_runtime_prompt(
        self,
        ref_audio: Any,
        sample_rate: Any,
    ) -> tuple[str, _RuntimePrompt]:
        sample_rate_hz = int(_scalar(sample_rate, 0))
        if sample_rate_hz <= 0:
            raise _batch_error("invalid_ref_audio_sample_rate", sample_rate=sample_rate_hz)

        raw_key: tuple[int, int, bytes, float] | None = None
        fast_bytes_key: tuple[int, int, float, bytes, bytes, bytes] | None = None
        raw_u8: np.ndarray | None = None
        can_use_raw_cache = (
            isinstance(ref_audio, torch.Tensor)
            and ref_audio.device.type == "cpu"
            and ref_audio.dtype == torch.float32
            and ref_audio.ndim == 1
            and ref_audio.is_contiguous()
            and ref_audio.numel() > 0
            and "_prepare_reference" not in vars(self)
            and (
                getattr(type(self), "_prepare_reference", None) is MiniCPMO45Code2Wav._prepare_reference
                or type(self).__dict__.get("_supports_raw_ref_prompt_cache") is True
            )
        )
        if can_use_raw_cache:
            n_elems = int(ref_audio.numel())
            ref_max_s = float(self._ref_max_seconds)
            raw_u8 = ref_audio.detach().numpy().view(np.uint8)
            nbytes = int(raw_u8.size)
            mid = nbytes >> 1
            fast_bytes_key = (
                sample_rate_hz,
                n_elems,
                ref_max_s,
                raw_u8[:64].tobytes(),
                raw_u8[mid : mid + 64].tobytes(),
                raw_u8[-64:].tobytes(),
            )
            fast_cache = getattr(self, "_raw_ref_bytes_fast_cache", None)
            if fast_cache is not None and fast_bytes_key in fast_cache:
                snap_u8, cached_key, cached_entry = fast_cache[fast_bytes_key]
                if (
                    self._runtime_prompts.get(cached_key) is cached_entry
                    and os.path.isfile(cached_entry.path)
                    and _u8_bytes_equal(raw_u8, snap_u8)
                ):
                    self._runtime_prompts.move_to_end(cached_key)
                    fast_cache.move_to_end(fast_bytes_key)
                    return cached_key, cached_entry
                if self._runtime_prompts.get(cached_key) is not cached_entry or not os.path.isfile(cached_entry.path):
                    fast_cache.pop(fast_bytes_key, None)
            raw_digest = sha256(raw_u8).digest()
            raw_key = (
                sample_rate_hz,
                n_elems,
                raw_digest,
                ref_max_s,
            )
            raw_cache = getattr(self, "_raw_ref_prompt_cache", None)
            if raw_cache is not None and raw_key in raw_cache:
                cached_key, cached_entry = raw_cache[raw_key]
                if self._runtime_prompts.get(cached_key) is cached_entry and os.path.isfile(cached_entry.path):
                    self._runtime_prompts.move_to_end(cached_key)
                    raw_cache.move_to_end(raw_key)
                    if fast_bytes_key is not None and raw_u8 is not None:
                        fast_cache = getattr(self, "_raw_ref_bytes_fast_cache", None)
                        if fast_cache is None:
                            fast_cache = self._raw_ref_bytes_fast_cache = OrderedDict()
                        fast_cache[fast_bytes_key] = (np.array(raw_u8, copy=True), cached_key, cached_entry)
                        fast_cache.move_to_end(fast_bytes_key)
                        max_fast = max(16, self._runtime_prompt_cache_size * 2)
                        while len(fast_cache) > max_fast:
                            fast_cache.popitem(last=False)
                    return cached_key, cached_entry
                raw_cache.pop(raw_key, None)

        waveform, sample_rate_hz = self._prepare_reference(ref_audio, sample_rate_hz)
        if waveform.numel() == 0:
            raise _batch_error("empty_ref_audio")
        samples = np.ascontiguousarray(waveform.numpy())
        if not np.isfinite(samples).all():
            raise _batch_error("non_finite_ref_audio")

        digest = sha256()
        digest.update(samples)
        digest.update(str(sample_rate_hz).encode())
        cache_key = digest.hexdigest()
        cache_id = f"runtime-ref-{cache_key[:24]}-{sample_rate_hz}"
        path = str(Path(self._runtime_prompt_dir.name) / f"minicpmo45_ref_{cache_key[:24]}_{sample_rate_hz}.wav")
        entry = self._runtime_prompts.get(cache_key)
        if entry is None:
            entry = _RuntimePrompt(cache_id=cache_id, path=path, owners=set())
            self._runtime_prompts[cache_key] = entry
        else:
            self._runtime_prompts.move_to_end(cache_key)
        prompt_path = Path(entry.path)
        if not prompt_path.is_file():
            with tempfile.NamedTemporaryFile(
                dir=prompt_path.parent,
                prefix=f".{prompt_path.stem}-",
                suffix=".wav",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
            try:
                _backend = getattr(self, "backend", None)
                _flow = _backend if isinstance(_backend, BatchedToken2Wav) else getattr(_backend, "_flow_backend", None)
                if isinstance(_flow, BatchedToken2Wav) and _flow.speech_window.is_cuda:
                    from vllm_omni.utils.audio import float32_to_pcm16_bytes
                    from vllm_omni.utils.pcm_wave import mono_pcm16_header

                    pcm = float32_to_pcm16_bytes(samples)
                    temporary_path.write_bytes(mono_pcm16_header(sample_rate_hz, len(pcm)) + pcm)
                else:
                    sf.write(temporary_path, samples, sample_rate_hz, format="WAV")
                os.replace(temporary_path, prompt_path)
            finally:
                temporary_path.unlink(missing_ok=True)
        if raw_key is not None:
            raw_cache = getattr(self, "_raw_ref_prompt_cache", None)
            if raw_cache is None:
                raw_cache = self._raw_ref_prompt_cache = OrderedDict()
            raw_cache[raw_key] = (cache_key, entry)
            raw_cache.move_to_end(raw_key)
            max_raw = max(16, self._runtime_prompt_cache_size * 2)
            while len(raw_cache) > max_raw:
                raw_cache.popitem(last=False)
            if fast_bytes_key is not None and raw_u8 is not None:
                fast_cache = getattr(self, "_raw_ref_bytes_fast_cache", None)
                if fast_cache is None:
                    fast_cache = self._raw_ref_bytes_fast_cache = OrderedDict()
                fast_cache[fast_bytes_key] = (np.array(raw_u8, copy=True), cache_key, entry)
                fast_cache.move_to_end(fast_bytes_key)
                while len(fast_cache) > max_raw:
                    fast_cache.popitem(last=False)
        return cache_key, entry

    def _resolve_prompt(
        self,
        state_id: str,
        info: Mapping[str, Any],
        meta: Mapping[str, Any],
        previous: _RequestState | None,
    ) -> tuple[str, str, str | None]:
        codes = info.get("codes")
        ref_audio = codes.get("ref") if isinstance(codes, Mapping) else None
        if ref_audio is not None:
            cache_key, entry = self._materialize_runtime_prompt(
                ref_audio,
                meta.get("ref_audio_sr"),
            )
            logger.debug(
                "MiniCPM-o Code2Wav selected runtime reference prompt_cache_id=%s prompt_wav=%s",
                entry.cache_id,
                entry.path,
            )
            return entry.cache_id, entry.path, cache_key

        if previous is not None:
            return previous.prompt_cache_id, previous.prompt_wav, self._request_prompt_keys.get(state_id)

        cache_key = self._request_prompt_keys.get(state_id)
        entry = self._runtime_prompts.get(cache_key) if cache_key is not None else None
        if entry is not None:
            return entry.cache_id, entry.path, cache_key

        default_wav, default_cache_id = self._normalized_default_prompt()
        meta_prompt_wav = _scalar(meta.get("prompt_wav"))
        meta_prompt_cache_id = _scalar(meta.get("prompt_cache_id"))
        if getattr(self, "_default_prompt_missing", False) and meta_prompt_wav is None and meta_prompt_cache_id is None:
            raise _batch_error(
                "missing_ref_audio",
                request_id=state_id,
                prompt_wav=default_wav,
            )
        return (
            str(default_cache_id if meta_prompt_cache_id is None else meta_prompt_cache_id),
            str(default_wav if meta_prompt_wav is None else meta_prompt_wav),
            None,
        )

    def _release_request_prompt(self, state_id: str) -> None:
        cache_key = self._request_prompt_keys.pop(state_id, None)
        entry = self._runtime_prompts.get(cache_key) if cache_key is not None else None
        if entry is None:
            return
        entry.owners.discard(state_id)
        self._trim_runtime_prompts()

    def _evict_runtime_prompt(self, cache_key: str, entry: _RuntimePrompt) -> None:
        if self.backend is not None:
            self.backend.evict_prompt(entry.cache_id, entry.path)
        Path(entry.path).unlink(missing_ok=True)
        self._runtime_prompts.pop(cache_key, None)
        raw_cache = getattr(self, "_raw_ref_prompt_cache", None)
        if raw_cache:
            for rk in [k for k, (ck, _) in raw_cache.items() if ck == cache_key]:
                raw_cache.pop(rk, None)
        fast_cache = getattr(self, "_raw_ref_bytes_fast_cache", None)
        if fast_cache:
            for fk in [k for k, (_, ck, _) in fast_cache.items() if ck == cache_key]:
                fast_cache.pop(fk, None)

    def _commit_runtime_prompt_owners(self, items: list[_WorkItem]) -> None:
        for item in items:
            cache_key = item.runtime_prompt_key
            if cache_key is None:
                continue
            previous_key = self._request_prompt_keys.get(item.state_id)
            entry = self._runtime_prompts.get(cache_key)
            if entry is None:
                continue
            if previous_key != cache_key:
                previous = self._runtime_prompts.get(previous_key) if previous_key is not None else None
                if previous is not None:
                    previous.owners.discard(item.state_id)
            entry.owners.add(item.state_id)
            self._request_prompt_keys[item.state_id] = cache_key
            self._runtime_prompts.move_to_end(cache_key)
        self._trim_runtime_prompts()

    def _trim_runtime_prompts(self) -> None:
        """Evict least-recent unowned references, never request-owned or prefetch-pinned state."""
        while len(self._runtime_prompts) > self._runtime_prompt_cache_size:
            victim = next(
                ((key, entry) for key, entry in self._runtime_prompts.items() if not entry.owners and not entry.pins),
                None,
            )
            if victim is None:
                return
            self._evict_runtime_prompt(*victim)

    @staticmethod
    def _split_segments(input_ids: torch.Tensor, counts: Any) -> list[torch.Tensor]:
        flat = input_ids.reshape(-1)
        if counts is None:
            return [flat]
        if not isinstance(counts, Sequence) or isinstance(counts, (str, bytes, bytearray)):
            raise _batch_error("invalid_seq_token_counts", value_type=type(counts).__name__)
        normalized = [int(value) for value in counts]
        if any(value < 0 for value in normalized):
            raise _batch_error("negative_seq_token_count", counts=normalized)
        if sum(normalized) != int(flat.numel()):
            raise _batch_error(
                "seq_token_count_mismatch",
                counts=normalized,
                total=int(flat.numel()),
            )
        return list(torch.split(flat, normalized))

    def _parse_item(
        self,
        index: int,
        state_id: str,
        segment: torch.Tensor,
        info: Mapping[str, Any],
    ) -> _WorkItem:
        meta = info.get("meta")
        if not isinstance(meta, Mapping):
            meta = info
        request_id = str(_scalar(meta.get("request_id"), _scalar(info.get("request_id"), "")))
        if not _carries_stage_payload(info, meta):
            # The producer attached nothing to this step, only the bookkeeping
            # the runner stamps on every request. The stage was scheduled on
            # the placeholder prompt that async-chunk pre-warm submits before
            # the first codec window arrives: those tokens are reserved slots,
            # not codec data, and one bogus frame is shorter than the vocoder's
            # lookahead window. Such a step carries no producer metadata at
            # all, so it cannot be held to the payload contract below either.
            return _WorkItem(
                output_index=index,
                state_id=state_id,
                request_id=request_id or state_id,
                cache_epoch=0,
                chunk_seq=0,
                prompt_cache_id=self._default_prompt_id,
                prompt_wav=self._default_prompt_wav,
                last_chunk=False,
                tokens=segment.new_empty(0, dtype=torch.long),
                previous=None,
                runtime_prompt_key=None,
                duplex_epoch=-1,
                duplex_turn_id=-1,
                segment_text_utf8=_EMPTY_U8_CPU,
                tts_is_last_chunk=False,
                segment_end=False,
                turn_end=False,
                has_payload=False,
            )
        if not request_id:
            raise _batch_error("missing_request_id", output_index=index)
        cache_epoch = int(_scalar(meta.get("cache_epoch"), 0))
        chunk_seq = int(_scalar(meta.get("chunk_seq"), 0))
        if cache_epoch < 0 or chunk_seq < 0:
            raise _batch_error(
                "negative_stream_position",
                request_id=request_id,
                cache_epoch=cache_epoch,
                chunk_seq=chunk_seq,
            )
        last_chunk = bool(_scalar(meta.get("last_chunk"), False))
        tts_is_last_chunk = bool(_scalar(meta.get("tts_is_last_chunk"), False))
        codes = info.get("codes")
        audio = codes.get("audio") if isinstance(codes, Mapping) else None
        keep_tokens_cpu = bool(getattr(self, "_keep_codec_tokens_on_cpu", False))
        tokens = _codec_tensor(audio, segment, keep_on_cpu=keep_tokens_cpu)
        if int(_scalar(meta.get("code_flat_numel"), tokens.numel())) == 0:
            # The generation scheduler reserves one placeholder token for an
            # empty terminal or segment-boundary chunk. The producer's
            # explicit length is the authority, so do not decode that
            # placeholder as codec data.
            tokens = _EMPTY_LONG_CPU if keep_tokens_cpu else segment.new_empty(0, dtype=torch.long)
        previous = self._states.get(state_id)
        if previous is None:
            if chunk_seq != 0:
                raise _batch_error(
                    "missing_state_for_chunk",
                    request_id=request_id,
                    cache_epoch=cache_epoch,
                    chunk_seq=chunk_seq,
                )
        elif cache_epoch < previous.cache_epoch:
            raise _batch_error(
                "stale_cache_epoch",
                request_id=request_id,
                expected=previous.cache_epoch,
                actual=cache_epoch,
            )
        elif cache_epoch > previous.cache_epoch:
            if chunk_seq != 0:
                raise _batch_error(
                    "new_epoch_requires_first_chunk",
                    request_id=request_id,
                    cache_epoch=cache_epoch,
                    chunk_seq=chunk_seq,
                )
            previous = None
        elif chunk_seq != previous.chunk_seq + 1:
            raise _batch_error(
                "stale_or_reordered_chunk",
                request_id=request_id,
                expected=previous.chunk_seq + 1,
                actual=chunk_seq,
            )
        prompt_cache_id, prompt_wav, runtime_prompt_key = self._resolve_prompt(
            state_id,
            info,
            meta,
            previous,
        )
        if previous is not None and prompt_cache_id != previous.prompt_cache_id:
            raise _batch_error(
                "prompt_changed_midstream",
                request_id=request_id,
                expected=previous.prompt_cache_id,
                actual=prompt_cache_id,
            )
        if previous is not None and prompt_wav != previous.prompt_wav:
            raise _batch_error(
                "prompt_changed_midstream",
                request_id=request_id,
                expected=previous.prompt_wav,
                actual=prompt_wav,
            )
        text_without_audio = bool(_scalar(meta.get(TEXT_WITHOUT_AUDIO_KEY), False))
        segment_text_utf8 = meta.get("llm_output_text_utf8")
        # On a non-final zero-code placeholder the bridge still owns the transcript.
        # Final unit-aligned chunks and text-only boundaries transfer it without codec frames.
        if not isinstance(segment_text_utf8, torch.Tensor) or (
            not tokens.numel() and not text_without_audio and not last_chunk
        ):
            segment_text_utf8 = _EMPTY_U8_CPU
        return _WorkItem(
            output_index=index,
            state_id=state_id,
            request_id=request_id,
            cache_epoch=cache_epoch,
            chunk_seq=chunk_seq,
            prompt_cache_id=prompt_cache_id,
            prompt_wav=prompt_wav,
            last_chunk=last_chunk,
            tokens=tokens,
            previous=previous,
            runtime_prompt_key=runtime_prompt_key,
            duplex_epoch=int(_scalar(meta.get("duplex_epoch"), -1)),
            duplex_turn_id=int(_scalar(meta.get("duplex_turn_id"), -1)),
            segment_text_utf8=segment_text_utf8,
            tts_is_last_chunk=tts_is_last_chunk,
            segment_end=bool(_scalar(meta.get("segment_end"), False)),
            turn_end=bool(_scalar(meta.get("turn_end"), False)),
            text_without_audio=text_without_audio,
        )

    @staticmethod
    def _bucket_key(
        item: _WorkItem,
        *,
        cross_turn: bool = False,
        row_offsets: bool = False,
        cross_reference: bool = False,
        npu_same_shape: bool = False,
        npu_mixed_history: bool = False,
    ) -> tuple[Any, ...]:
        cache_signature: Any
        if item.previous is None:
            cache_signature = ("uninitialized",)
        elif npu_same_shape:
            cache_signature = state_shape_signature(item.previous.token2wav)
        elif row_offsets and _slot_resident(item):
            # A slot-pool row keeps its cache lengths per row (``cfm_row_offset_merge``).
            cache_signature = ("row_offsets", row_offset_signature(item.previous.token2wav))
        elif cross_reference:
            # The ragged decoder keeps attention lengths and voice conditioning
            # per request. Different references need not split a compute batch.
            cache_signature = row_offset_signature(item.previous.token2wav)
        else:
            cache_signature = state_shape_signature(item.previous.token2wav)
        if npu_same_shape:
            # Fresh references are prepared independently before a second,
            # authoritative shape grouping. Do not infer their cache lengths
            # from reference identity or from normalized audio duration.
            cache_signature = (
                "npu_same_shape",
                (row_offset_signature(item.previous.token2wav) if item.previous is not None else ("uninitialized",))
                if npu_mixed_history
                else cache_signature,
                None if npu_mixed_history else tuple(item.tokens.shape),
                str(item.tokens.dtype),
                str(item.tokens.device),
                None if npu_mixed_history else item.last_chunk,
            )
        prompt = (None, None) if cross_reference or npu_same_shape else (item.prompt_cache_id, item.prompt_wav)
        if cross_turn:
            return (*prompt, cache_signature)
        return (*prompt, cache_signature, item.cache_epoch)

    def _npu_cross_reference_inactive_reason(self) -> str | None:
        """Share admission conditions with initialization diagnostics."""
        if not getattr(self, "_npu_cross_reference_batching", False):
            return "configuration switch is disabled"
        if self.backend is None:
            return "backend is unavailable"
        if getattr(self, "_min_batch_size", 1) != 1:
            return "code2wav_min_batch_size must be 1"
        wrapper = self.backend._whole_euler_graph_wrapper
        if wrapper is None:
            return "Whole-Euler wrapper is unavailable"
        if not wrapper.enabled:
            return "Whole-Euler graph is disabled"
        if wrapper.ragged_body is None:
            return "ragged Whole-Euler body is unavailable"
        if not self.backend._whole_euler_ragged_active():
            return "Whole-Euler ragged execution is inactive"
        if wrapper.device.type != "npu":
            return "wrapper device must be NPU"
        dtype = getattr(wrapper, "dtype", None)
        if dtype not in {torch.float32, torch.float16}:
            return "wrapper dtype must be FP32 or FP16"
        if getattr(wrapper, "att_slots", 0) != 0:
            return "attention slot pool must be disabled"
        if not getattr(self.backend, "_ragged_fused_body", False):
            return "fused ragged body is required"
        if getattr(self.backend, "_estimator_att_cache_dtype", None) != dtype:
            return "attention cache dtype must match the wrapper dtype"
        return None

    def _npu_cross_reference_active(self) -> bool:
        """Admit the fused Whole-Euler arena with matching precision."""
        return self._npu_cross_reference_inactive_reason() is None

    @staticmethod
    def _npu_same_shape_groups(
        items: list[_WorkItem],
        states: list[BatchedToken2WavState],
        features: PromptFeatures | list[PromptFeatures],
        *,
        cross_turn: bool,
        mixed_history: bool = False,
    ) -> list[list[int]]:
        """Partition prepared rows without reading tensor values or mixing histories."""
        groups: dict[tuple[Any, ...], list[int]] = {}
        for row, (item, state) in enumerate(zip(items, states, strict=True)):
            feature = features[row] if isinstance(features, list) else features
            # Match CUDA's row-offset compatibility: encoder attention histories
            # may differ, but CNN and HiFT cache shapes must remain compatible.
            caches = row_offset_signature(state) if mixed_history else state_shape_signature(state)
            devices = tuple(
                str(value.device)
                for cache in (state.flow_cache, state.hift_cache)
                for _, value in sorted(cache.items())
            )
            conditioning = tuple(
                (tuple(value.shape), str(value.dtype), str(value.device))
                for value in (feature.speech_tokens, feature.speaker_embedding, feature.mels)
            )
            if mixed_history:
                conditioning = tuple(
                    (
                        tuple(value.shape[:1]) + (None,) + tuple(value.shape[2:])
                        if index in (0, 2)
                        else tuple(value.shape),
                        str(value.dtype),
                        str(value.device),
                    )
                    for index, value in enumerate((feature.speech_tokens, feature.speaker_embedding, feature.mels))
                )
            signature = (
                caches,
                devices,
                conditioning,
                None if mixed_history else tuple(item.tokens.shape),
                str(item.tokens.dtype),
                str(item.tokens.device),
                None if mixed_history else item.last_chunk,
                None if cross_turn else item.cache_epoch,
            )
            groups.setdefault(signature, []).append(row)
        return list(groups.values())

    def _prepare_decode_batch(
        self, items: list[_WorkItem]
    ) -> tuple[list[BatchedToken2WavState], PromptFeatures | list[PromptFeatures]]:
        """Prepare each voice separately, then keep conditioning in request order."""
        prompts: dict[tuple[str, str], PromptFeatures] = {}
        fresh: dict[tuple[str, str], list[int]] = {}
        states = [item.previous.token2wav if item.previous is not None else None for item in items]
        features: list[PromptFeatures] = []
        if type(self.backend) is BatchedToken2Wav and self._ref_setup_batch_size > 1:
            self.backend.prepare_prompt_batch(
                [(item.prompt_cache_id, item.prompt_wav) for item in items], self._ref_setup_batch_size
            )
        for row, item in enumerate(items):
            key = (item.prompt_cache_id, item.prompt_wav)
            if key not in prompts:
                self._watchdog.phase(
                    "prepare/prompt",
                    {
                        "request_ids": [
                            candidate.request_id
                            for candidate in items
                            if (candidate.prompt_cache_id, candidate.prompt_wav) == key
                        ],
                        "batch_size": len(items),
                    },
                )
                prompts[key] = self.backend.prepare_prompt(*key)
            features.append(prompts[key])
            if states[row] is None:
                fresh.setdefault(key, []).append(row)
        if self._ref_setup_batch_size > 1 and fresh:
            keys = list(fresh)
            initial = self.backend.setup_prompts([prompts[key] for key in keys], self._ref_setup_batch_size)
            for key, state in zip(keys, initial, strict=True):
                for row in fresh[key]:
                    states[row] = state
            fresh = {}
        for key, rows in fresh.items():
            self._watchdog.phase(
                "setup/cfm",
                {
                    "request_ids": [items[row].request_id for row in rows],
                    "batch_size": len(rows),
                },
            )
            for row, state in zip(rows, self.backend.setup_batch(prompts[key], len(rows)), strict=True):
                states[row] = state
        if any(state is None for state in states):
            raise _batch_error("incomplete_setup")
        return cast(list[BatchedToken2WavState], states), features[0] if len(prompts) == 1 else features

    def _signature_groups(
        self, bucket: list[_WorkItem], states: list[BatchedToken2WavState], *, row_offsets: bool
    ) -> list[list[int]]:
        """A bucket's rows grouped by cache signature, for a bucket that cannot decode as one.

        With ``row_offsets``, slot-pool groups differing only in cache length stay one if the backend can solve it.
        """
        groups: dict[tuple[Any, ...], list[int]] = {}
        for row, state in enumerate(states):
            groups.setdefault(state_shape_signature(state), []).append(row)
        if not row_offsets:
            return list(groups.values())
        clusters: dict[tuple[Any, ...], list[list[int]]] = {}
        for signature, rows in groups.items():
            if _slot_resident(bucket[rows[0]]):
                signature = ("row_offsets", row_offset_signature(states[rows[0]]))
            clusters.setdefault(signature, []).append(rows)
        result: list[list[int]] = []
        for parts in clusters.values():
            rows = sorted(row for part in parts for row in part)
            if len(parts) > 1 and self.backend.can_merge_row_offsets(
                [states[row] for row in rows], [int(bucket[row].tokens.numel()) for row in rows]
            ):
                result.append(rows)
            else:
                result.extend(parts)
        return result

    def _decode_rows(
        self, items: list[_WorkItem], states: list[BatchedToken2WavState], features: Any, *, ragged: bool
    ) -> tuple[list[Any], list[Any]]:
        """Decode ``items`` together: ragged when asked to, or when their token counts or last-chunk flags differ."""
        tokens = [item.tokens for item in items]
        last_chunks = [item.last_chunk for item in items]
        if len(items) > 1 and self._npu_cross_reference_active():
            groups = self._npu_same_shape_groups(
                items,
                states,
                features,
                cross_turn=getattr(self, "_cross_turn_buckets", False),
                mixed_history=getattr(self, "_npu_cross_reference_batching", False),
            )
            if len(groups) != 1:
                raise _batch_error("npu_cross_reference_shape_mismatch")
            return self.backend.decode_ragged_batch(tokens, features, states, last_chunks=last_chunks)
        if (
            ragged
            or (isinstance(features, list) and self.backend._whole_euler_ragged_active())
            or len({state_shape_signature(state) for state in states}) > 1
            or len({int(t.numel()) for t in tokens}) > 1
            or len(set(last_chunks)) > 1
        ):
            if type(self.backend) is BatchedToken2Wav and tokens[0].is_cuda:
                wrapper = self.backend._whole_euler_graph_wrapper
                if self.backend._whole_euler_ragged_active() and len(items) > wrapper.max_graph_batch > 0:
                    audios, next_states = [], []
                    for start in range(0, len(items), wrapper.max_graph_batch):
                        end = start + wrapper.max_graph_batch
                        selected_features = features[start:end] if isinstance(features, list) else features
                        chunk, new_states = self.backend.decode_ragged_batch(
                            tokens[start:end],
                            selected_features,
                            states[start:end],
                            last_chunks=last_chunks[start:end],
                            discard_final=True,
                        )
                        audios.extend(chunk)
                        next_states.extend(new_states)
                    return audios, next_states
                return self.backend.decode_ragged_batch(
                    tokens, features, states, last_chunks=last_chunks, discard_final=True
                )
            return self.backend.decode_ragged_batch(tokens, features, states, last_chunks=last_chunks)
        return self.backend.decode_batch(torch.stack(tokens, dim=0), features, states, last_chunk=last_chunks[0])

    @staticmethod
    def _onset_group_key(key: tuple[Any, ...], *, cross_turn: bool = False) -> tuple[Any, ...]:
        """Keep turn epochs separate when merging onset and continuation rows."""
        if cross_turn:
            return key[:2]
        return (*key[:2], key[-1])

    def _iter_limited_batches(
        self,
        buckets: Iterable[list[_WorkItem]],
        *,
        maximum: int,
    ) -> Iterable[list[_WorkItem]]:
        for bucket in buckets:
            if not bucket:
                continue
            if not maximum:
                yield bucket
                continue
            batch_count = (len(bucket) + maximum - 1) // maximum
            if len(bucket) < batch_count * self._min_batch_size:
                raise _batch_error(
                    "initial_batch_partition_below_minimum",
                    size=len(bucket),
                    minimum=self._min_batch_size,
                    maximum=maximum,
                )
            batch_size, larger_batches = divmod(len(bucket), batch_count)
            start = 0
            for batch_index in range(batch_count):
                stop = start + batch_size + (batch_index < larger_batches)
                yield bucket[start:stop]
                start = stop

    def _iter_decode_batches(
        self,
        buckets: Iterable[list[_WorkItem]],
    ) -> Iterable[list[_WorkItem]]:
        for bucket in buckets:
            if not self._initial_batch_size:
                yield bucket
                continue
            initial = [item for item in bucket if item.chunk_seq <= 1]
            steady = [item for item in bucket if item.chunk_seq > 1]

            undersized = [
                {"wave": wave, "size": len(items)}
                for wave, items in (("initial", initial), ("steady", steady))
                if items and len(items) < self._min_batch_size
            ]
            if undersized:
                raise _batch_error(
                    "decode_wave_below_minimum",
                    minimum=self._min_batch_size,
                    waves=undersized,
                )
            yield from self._iter_limited_batches([initial], maximum=self._initial_batch_size)
            if steady:
                yield steady

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        details = {"batch_size": len(runtime_additional_information or ())}
        with self._watchdog.watch("forward/start", details), _stage_matmul_policy(self._tf32_mode):
            return self._forward_impl(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                runtime_additional_information,
                **kwargs,
            )

    @torch.inference_mode()
    def _forward_impl(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        del positions, intermediate_tensors, inputs_embeds
        self._watchdog.phase("forward/input_preparation")
        if getattr(self, "_precapture_pending", False) and self.backend is not None:
            try:
                self._precapture_default_prompt()
            finally:
                if getattr(self, "_precapture_empty_cache", False):
                    self._release_precapture_cache()
        ids = input_ids if isinstance(input_ids, torch.Tensor) else torch.empty(0, dtype=torch.long)
        segments = self._split_segments(ids, kwargs.get("seq_token_counts"))
        empty = torch.empty(0, dtype=torch.float32, device=ids.device)
        sample_rate = torch.tensor(24000, dtype=torch.int32)
        if not runtime_additional_information:
            count = len(segments)
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={
                    "model_outputs": [empty for _ in range(count)],
                    "sr": [sample_rate for _ in range(count)],
                },
            )
        if len(runtime_additional_information) != len(segments):
            raise _batch_error(
                "runtime_info_count_mismatch",
                segments=len(segments),
                runtime_infos=len(runtime_additional_information),
            )
        if self.backend is None:
            # load_format=dummy (CI core_model runs) skips model.load_weights()
            # entirely, but Token2wav's assets live beside the checkpoint rather
            # than in its weight iterator, so they still have to be loaded for
            # this stage to produce anything. Build them on first use, outside
            # inference mode so the parameters are ordinary tensors.
            logger.warning_once(
                "MiniCPM-o Code2Wav backend was not built during weight loading "
                "(load_format=%s); loading Token2wav assets now.",
                getattr(getattr(self.vllm_config, "load_config", None), "load_format", "unknown"),
            )
            self._watchdog.phase("forward/backend_build")
            with torch.inference_mode(False), torch.no_grad():
                self._build_backend()

        state_ids = kwargs.get("request_ids")
        if state_ids is None:
            state_ids = []
            for index, info in enumerate(runtime_additional_information):
                if not isinstance(info, Mapping):
                    state_ids.append(str(index))
                    continue
                meta = info.get("meta")
                source = meta if isinstance(meta, Mapping) else info
                state_ids.append(str(_scalar(source.get("request_id"), index)))
        if len(state_ids) != len(segments):
            raise _batch_error(
                "request_id_count_mismatch",
                segments=len(segments),
                request_ids=len(state_ids),
            )
        items: list[_WorkItem] = []
        try:
            for index, (state_id, segment, info) in enumerate(
                zip(state_ids, segments, runtime_additional_information, strict=True)
            ):
                if not isinstance(info, Mapping):
                    raise _batch_error(
                        "invalid_runtime_info",
                        output_index=index,
                        value_type=type(info).__name__,
                    )
                items.append(self._parse_item(index, str(state_id), segment, info))
        except Exception:
            self._trim_runtime_prompts()
            raise
        state_ids = [item.state_id for item in items]
        if len(state_ids) != len(set(state_ids)):
            self._trim_runtime_prompts()
            raise _batch_error("duplicate_request_in_forward", request_ids=state_ids)
        outputs = [empty for _ in segments]
        self._watchdog.phase(
            "forward/bucket_preparation",
            {
                "request_ids": [item.request_id for item in items],
                "batch_size": len(items),
                "codec_frames": [int(item.tokens.numel()) for item in items],
            },
        )
        pending = self._synthesize(items, outputs)
        return self._materialize_audio(items, outputs, pending, ids, sample_rate)

    def _synthesize(self, items: list[_WorkItem], outputs: list[torch.Tensor]) -> dict[str, _RequestState | None]:
        """Fill output slots and return the next streaming state for each request."""
        sentinels = [item for item in items if item.last_chunk and item.tokens.numel() == 0]
        segment_markers = [
            item for item in items if not item.last_chunk and item.tts_is_last_chunk and item.tokens.numel() == 0
        ]
        compute_items = [item for item in items if item.tokens.numel() > 0]
        invalid_empty = [
            item.request_id
            for item in items
            if item.has_payload and not item.last_chunk and not item.tts_is_last_chunk and item.tokens.numel() == 0
        ]
        if invalid_empty:
            self._trim_runtime_prompts()
            raise _batch_error("empty_nonfinal_chunk", request_ids=invalid_empty)

        cross_turn = getattr(self, "_cross_turn_buckets", False) is True
        row_offsets = getattr(self, "_row_offset_merge", False) is True
        # Without CUDA ragged Whole-Euler, keep exact reference/shape buckets
        # so mixed voices do not bypass the configured step graphs or TRT.
        cross_reference = (
            self.backend is not None
            and self.backend._whole_euler_ragged_active()
            and self.backend._whole_euler_graph_wrapper.device.type == "cuda"
        )
        # A single ready request cannot share CFM work. Keep its
        # original keys and dispatch without inspecting NPU capability.
        npu_same_shape = len(compute_items) > 1 and self._npu_cross_reference_active()
        buckets: dict[tuple[Any, ...], list[_WorkItem]] = {}
        mixed_history_options = (
            {"npu_mixed_history": True}
            if npu_same_shape and getattr(self, "_npu_cross_reference_batching", False)
            else {}
        )
        for item in compute_items:
            key = self._bucket_key(
                item,
                cross_turn=cross_turn,
                row_offsets=row_offsets,
                cross_reference=cross_reference,
                npu_same_shape=npu_same_shape,
                **mixed_history_options,
            )
            buckets.setdefault(key, []).append(item)
        undersized = [
            {
                "size": len(bucket),
                "request_ids": [item.request_id for item in bucket],
                "codec_len": int(bucket[0].tokens.numel()),
            }
            for bucket in buckets.values()
            if len(bucket) < self._min_batch_size
        ]
        if undersized:
            self._trim_runtime_prompts()
            raise _batch_error(
                "exact_shape_bucket_below_minimum",
                minimum=self._min_batch_size,
                buckets=undersized,
            )

        pending: dict[str, _RequestState | None] = {item.state_id: None for item in sentinels}
        pending.update(
            {
                item.state_id: _RequestState(
                    cache_epoch=item.cache_epoch,
                    chunk_seq=item.chunk_seq,
                    prompt_cache_id=item.prompt_cache_id,
                    prompt_wav=item.prompt_wav,
                    token2wav=item.previous.token2wav,
                )
                for item in segment_markers
                if item.previous is not None
            }
        )
        initial_marker_buckets: dict[tuple[str, str], list[_WorkItem]] = {}
        for item in segment_markers:
            if item.previous is None:
                initial_marker_buckets.setdefault(
                    (item.prompt_cache_id, item.prompt_wav),
                    [],
                ).append(item)
        for bucket in self._iter_limited_batches(
            initial_marker_buckets.values(),
            maximum=self._initial_batch_size,
        ):
            try:
                self._watchdog.phase(
                    "prepare/prompt",
                    {
                        "request_ids": [item.request_id for item in bucket],
                        "batch_size": len(bucket),
                    },
                )
                features = self.backend.prepare_prompt(
                    bucket[0].prompt_cache_id,
                    bucket[0].prompt_wav,
                )
                self._watchdog.phase(
                    "setup/cfm",
                    {
                        "request_ids": [item.request_id for item in bucket],
                        "batch_size": len(bucket),
                    },
                )
                states = self.backend.setup_batch(features, len(bucket))
            except Exception as exc:
                self._trim_runtime_prompts()
                if isinstance(exc, RuntimeError) and str(exc).startswith("MiniCPMO45Code2WavBatchError "):
                    raise
                raise _batch_error(
                    "backend_unsupported_or_failed",
                    request_ids=[item.request_id for item in bucket],
                    error_type=type(exc).__name__,
                    error=str(exc),
                ) from exc
            if len(states) != len(bucket):
                self._trim_runtime_prompts()
                raise _batch_error(
                    "backend_result_size_mismatch",
                    expected=len(bucket),
                    states=len(states),
                )
            for item, state in zip(bucket, states, strict=True):
                pending[item.state_id] = _RequestState(
                    cache_epoch=item.cache_epoch,
                    chunk_seq=item.chunk_seq,
                    prompt_cache_id=item.prompt_cache_id,
                    prompt_wav=item.prompt_wav,
                    token2wav=state,
                )
        decode_buckets: Iterable[list[_WorkItem]]
        if self._onset_merge and self.backend is not None and self.backend._whole_euler_ragged_active():
            # Offer a fresh onset and a continuation of one epoch, ready together, to ragged
            # Whole-Euler; other exact-shape buckets stay as they are.
            grouped: dict[tuple[Any, ...], list[list[_WorkItem]]] = {}
            for key, bucket in buckets.items():
                grouped.setdefault(self._onset_group_key(key, cross_turn=cross_turn), []).append(bucket)
            merged: list[list[_WorkItem]] = []
            for entries in grouped.values():
                combined = [item for bucket in entries for item in bucket]
                mixed = len({item.previous is None for item in combined}) > 1
                merged.extend([combined] if mixed else entries)
            decode_buckets = merged
        else:
            decode_buckets = buckets.values()
        merged_ragged = False
        if (
            self._cross_bucket_merge
            and self.backend is not None
            and self.backend._whole_euler_ragged_active()
            and len(buckets) > 1
        ):
            # One solve for the whole step: every row keeps its own caches and
            # reference, which is what the ragged Whole-Euler path supports.
            merge_items = [item for bucket in buckets.values() for item in bucket]
            merge_limit = self._cross_bucket_merge_limit or int(self._cfm_graph_config.get("max_graph_batch") or 0)
            if not merge_limit or len(merge_items) <= merge_limit:
                decode_buckets = [merge_items]
                merged_ragged = True
        for bucket in self._iter_decode_batches(decode_buckets):
            batch_size = len(bucket)
            try:
                self._watchdog.phase(
                    "decode/dispatch",
                    {
                        "request_ids": [item.request_id for item in bucket],
                        "batch_size": batch_size,
                        "codec_frames": [int(item.tokens.numel()) for item in bucket],
                    },
                )
                states, features = self._prepare_decode_batch(bucket)
                fresh = [item for item in bucket if item.previous is None]
                onset_mix = self._onset_merge and 0 < len(fresh) < batch_size
                onset_ready = onset_mix and self.backend.can_merge_state_shapes(
                    states, [int(item.tokens.numel()) for item in bucket]
                )
                row_groups: list[list[int]] | None = None
                offset_mix = False
                if npu_same_shape and batch_size > 1:
                    row_groups = self._npu_same_shape_groups(
                        bucket,
                        states,
                        features,
                        cross_turn=cross_turn,
                        mixed_history=getattr(self, "_npu_cross_reference_batching", False),
                    )
                elif merged_ragged and len(bucket) > 1:
                    # Keep the merged rows in one solve: re-splitting by cache
                    # signature is exactly what the merge removed.
                    offset_mix = True
                elif isinstance(features, list):
                    # Each reference has its own cache lengths and conditioning.
                    # The ragged path handles them in one solve.
                    pass
                elif onset_mix and not onset_ready:
                    # Cache layouts ragged Whole-Euler cannot take split back into signature buckets.
                    row_groups = self._signature_groups(bucket, states, row_offsets=row_offsets)
                elif row_offsets and not onset_ready and batch_size > 1:
                    groups = self._signature_groups(bucket, states, row_offsets=True)
                    if len(groups) > 1:
                        row_groups = groups
                    else:
                        # One decode, ragged when it holds rows of different cache lengths.
                        offset_mix = len({state_shape_signature(state) for state in states}) > 1
                if row_groups is None:
                    audios, next_states = self._decode_rows(bucket, states, features, ragged=onset_ready or offset_mix)
                else:
                    audios, next_states = [None] * batch_size, [None] * batch_size
                    for rows in row_groups:
                        group_states = [states[row] for row in rows]
                        group_features = features
                        if isinstance(features, list):
                            selected = [features[row] for row in rows]
                            group_features = (
                                selected[0] if len({feature.cache_key for feature in selected}) == 1 else selected
                            )
                        mixed = row_offsets and len({state_shape_signature(state) for state in group_states}) > 1
                        decoded = self._decode_rows(
                            [bucket[row] for row in rows], group_states, group_features, ragged=mixed
                        )
                        for row, audio, next_state in zip(rows, *decoded, strict=True):
                            audios[row], next_states[row] = audio, next_state
            except Exception as exc:
                self._trim_runtime_prompts()
                if isinstance(exc, RuntimeError) and str(exc).startswith("MiniCPMO45Code2WavBatchError "):
                    raise
                raise _batch_error(
                    "backend_unsupported_or_failed",
                    request_ids=[item.request_id for item in bucket],
                    error_type=type(exc).__name__,
                    error=str(exc),
                ) from exc
            if len(audios) != batch_size or len(next_states) != batch_size:
                self._trim_runtime_prompts()
                raise _batch_error(
                    "backend_result_size_mismatch",
                    expected=batch_size,
                    audios=len(audios),
                    states=len(next_states),
                )
            for item, audio, next_state in zip(bucket, audios, next_states, strict=True):
                outputs[item.output_index] = audio.reshape(-1).to(dtype=torch.float32)
                pending[item.state_id] = (
                    None
                    if item.last_chunk
                    else _RequestState(
                        cache_epoch=item.cache_epoch,
                        chunk_seq=item.chunk_seq,
                        prompt_cache_id=item.prompt_cache_id,
                        prompt_wav=item.prompt_wav,
                        token2wav=next_state,
                    )
                )

        return pending

    def _materialize_audio(
        self,
        items: list[_WorkItem],
        outputs: list[torch.Tensor],
        pending: dict[str, _RequestState | None],
        ids: torch.Tensor,
        sample_rate: torch.Tensor,
    ) -> OmniOutput:
        self._watchdog.phase(
            "forward/output_materialization",
            {
                "request_ids": [item.request_id for item in items],
                "batch_size": len(items),
                "audio_samples": [int(output.numel()) for output in outputs],
            },
        )
        self._commit_runtime_prompt_owners(items)
        # Only after the request committed its own reference can the prefetch
        # pin go; placeholder steps carry no reference and keep it.
        for item in items:
            if item.has_payload:
                self._drop_prefetch(item.state_id)
        for request_id, state in pending.items():
            if state is None:
                self._states.pop(request_id, None)
            else:
                self._states[request_id] = state

        def metadata(values, dtype):
            if ids.is_cuda and len(items) > 1:
                return torch.tensor(values, dtype=dtype, device="cpu")
            return [torch.tensor(value, dtype=dtype) for value in values]

        rates = (
            sample_rate.repeat(len(outputs))
            if ids.is_cuda and len(items) > 1
            else [sample_rate.clone() for _ in outputs]
        )
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "model_outputs": outputs,
                "sr": rates,
                "meta.duplex_epoch": metadata([item.duplex_epoch for item in items], torch.int32),
                "meta.duplex_turn_id": metadata([item.duplex_turn_id for item in items], torch.int32),
                "meta.llm_output_text_utf8": [
                    item.segment_text_utf8.clone() if item.segment_text_utf8.numel() else item.segment_text_utf8
                    for item in items
                ],
                "meta.tts_is_last_chunk": metadata([item.tts_is_last_chunk for item in items], torch.bool),
                "meta.duplex_audio_cache_epoch": metadata([item.cache_epoch for item in items], torch.int64),
                "meta.duplex_audio_chunk_seq": metadata([item.chunk_seq for item in items], torch.int64),
                "meta.segment_end": metadata([item.segment_end for item in items], torch.bool),
                "meta.turn_end": metadata([item.turn_end for item in items], torch.bool),
                f"meta.{TEXT_WITHOUT_AUDIO_KEY}": metadata([item.text_without_audio for item in items], torch.bool),
            },
        )

    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        for request_id in finished_req_ids:
            state_id = str(request_id)
            self._states.pop(state_id, None)
            self._release_request_prompt(state_id)
            self._drop_prefetch(state_id)

    def on_requests_added(self, prewarms: list[OmniRequestPrewarm]) -> None:
        """Queue reference prefetches for new async-chunk placeholders.

        By default only validates and enqueues; :meth:`run_idle_prefetch` does
        the work (plus setup with ``token2wav_ref_prefetch_setup``). Optional
        CPU workers materialize and pin references within the same pin budget.
        A bad payload is logged and skipped, never raised. The MRv2 GPU
        and NPU generation runners call this hook and
        :meth:`run_idle_prefetch`; runners without these optional hooks prepare
        the reference inline at chunk 0.
        """
        if not self._ref_prefetch_enabled or self.backend is None:
            return
        for prewarm in prewarms:
            state_id = str(prewarm.request_id)
            if (
                state_id in self._states
                or state_id in self._request_prompt_keys
                or state_id in self._prefetch_queue
                or state_id in self._prefetch_pins
            ):
                continue
            payload = prewarm.payload if isinstance(prewarm.payload, Mapping) else {}
            ref_audio = payload.get("ref_audio")
            sample_rate = payload.get("ref_audio_sr")
            if ref_audio is None:
                continue
            valid_ref = (
                isinstance(ref_audio, torch.Tensor)
                and ref_audio.dim() == 1
                and ref_audio.is_floating_point()
                and ref_audio.numel() > 0
            )
            valid_sr = isinstance(sample_rate, int) and not isinstance(sample_rate, bool) and sample_rate > 0
            if not (valid_ref and valid_sr):
                logger.warning(
                    "MiniCPM-o Code2Wav ignoring invalid reference prefetch payload for request %s",
                    state_id,
                )
                continue
            if len(self._prefetch_queue) >= _MAX_QUEUED_PREFETCHES:
                logger.debug(
                    "MiniCPM-o Code2Wav prefetch queue is full (%d); request %s prepares its reference at chunk 0",
                    _MAX_QUEUED_PREFETCHES,
                    state_id,
                )
                continue
            self._prefetch_queue[state_id] = _RefPrefetch(ref_audio=ref_audio, sample_rate=sample_rate)
            workers = getattr(self, "_ref_cpu_prefetch_workers", 0)
            if workers and ref_audio.device.type == "cpu":
                if not self._prefetch_pin_available(state_id):
                    continue
                try:
                    cache_key, entry = self._materialize_runtime_prompt(ref_audio, sample_rate)
                    entry.pins.add(state_id)
                    self._prefetch_pins[state_id] = cache_key
                    if not self.backend.prefetch_prompt_cpu(entry.cache_id, entry.path, workers):
                        self._drop_prefetch(state_id)
                        continue
                    self._trim_runtime_prompts()
                except Exception:
                    logger.exception("MiniCPM-o CPU reference prefetch failed for %s", state_id)
                    self._drop_prefetch(state_id)

    @torch.inference_mode()
    def run_idle_prefetch(self) -> bool:
        """Run one phase of a queued prefetch within the waiter limit.

        Returns whether a phase ran. The runner ignores the result; callers
        such as the unit tests use it to see which phase ran.

        Called by the runner only on a zero-token step that follows another,
        on the same thread as ``forward``: the cold reference work runs through
        the same calls chunk 0 makes, so chunk 0 runs its normal inline path
        and simply hits the warm caches. Phase A (materialize + prepare_prompt)
        runs only while no stream is live here, the waiter limit is respected
        and a pin is free; by default it then retires the record and chunk 0
        runs setup_batch inline. Only with ``token2wav_ref_prefetch_setup``
        does a later call run phase B (setup_batch).
        """
        if not self._ref_prefetch_enabled or self.backend is None or not self._prefetch_queue:
            return False
        # Busy gate: start no phase while another request's stream is live
        # here, since a phase would delay that request's next chunk if it
        # became ready meanwhile. This only protects Stage 2's own streams, not
        # other stages sharing the GPU. It also defers prefetch for as long as
        # a long-lived (e.g. duplex) session keeps state here. Records stay
        # queued; their own chunk 0 or finish still drops them as usual.
        if self._states:
            return False
        # Lone-waiter gate: start no phase while more than one reference is
        # queued. Several waiting placeholders (e.g. the initial burst at
        # C > 1) mean their thinker and talker work is starting on the stages
        # that share this GPU, and a phase would compete with it. This keeps
        # the prefetch to a lone request at low concurrency; the queued
        # records are dropped by their own chunk 0 or finish as usual.
        # Explicitly increasing the limit permits bounded concurrency
        # experiments; each idle call still runs at most one phase.
        if len(self._prefetch_queue) > self._ref_prefetch_max_waiters:
            return False
        state_id, record = next(iter(self._prefetch_queue.items()))
        with (
            self._watchdog.watch(
                "prefetch/start",
                {"request_ids": [state_id], "sample_rate": record.sample_rate},
            ),
            _stage_matmul_policy(self._tf32_mode),
        ):
            return self._run_prefetch_phase(state_id, record)

    def _prefetch_pin_available(self, state_id: str) -> bool:
        # An accepted CPU job already holds this request's pin. Its later idle
        # phase may reuse that pin even when the budget is full.
        return state_id in self._prefetch_pins or len(self._prefetch_pins) < max(1, self._runtime_prompt_cache_size)

    def _run_prefetch_phase(self, state_id: str, record: _RefPrefetch) -> bool:
        """Run the next phase of ``record``; see ``run_idle_prefetch``."""
        entry = record.entry
        try:
            if entry is None:
                # Cap outstanding pins at the runtime-prompt capacity, since
                # pinned entries are never trimmed. The record waits at the
                # head until a pin is released; its own chunk 0 or finish
                # still drops it as usual.
                if not self._prefetch_pin_available(state_id):
                    return False
                # Phase A. The pin keeps the entry (and with it the backend's
                # prompt features) alive until chunk 0 or finish releases it.
                self._watchdog.phase("prefetch/materialize_reference")
                cache_key, entry = self._materialize_runtime_prompt(record.ref_audio, record.sample_rate)
                entry.pins.add(state_id)
                self._prefetch_pins[state_id] = cache_key
                self._trim_runtime_prompts()
                self._watchdog.phase("prefetch/prepare_prompt")
                self.backend.prepare_prompt(entry.cache_id, entry.path)
                record.entry = entry
                if not self._ref_prefetch_setup:
                    # Prompt only: the record is done, and chunk 0 runs setup_batch inline.
                    del self._prefetch_queue[state_id]
                logger.debug("MiniCPM-o Code2Wav prefetched reference prompt %s for %s", entry.cache_id, state_id)
                return True
            # Phase B (``token2wav_ref_prefetch_setup`` only).
            self._prefetch_queue.pop(state_id)
            # Only the single-slot cache needs to reserve its setup until chunk 0.
            self._release_evicted_setup_holder()
            if self._setup_cache_size <= 0 or (self._setup_cache_size == 1 and self._prefetch_setup_holder is not None):
                return False
            self._watchdog.phase("prefetch/prepare_prompt")
            features = self.backend.prepare_prompt(entry.cache_id, entry.path)
            self._watchdog.phase("prefetch/setup_cfm")
            self.backend.setup_batch(features, 1)
            self._prefetch_setup_holder = state_id
            self._prefetch_setup_features = features
            logger.debug("MiniCPM-o Code2Wav prefetched setup for %s", state_id)
            return True
        except Exception:
            logger.warning(
                "MiniCPM-o Code2Wav reference prefetch failed for request %s; chunk 0 will prepare it inline",
                state_id,
                exc_info=True,
            )
            self._drop_prefetch(state_id)
            return True

    def _release_evicted_setup_holder(self) -> None:
        """Free the setup slot once the holder's prefetched setup is gone.

        Another request's chunk 0 builds its setup inline in the same LRU
        cache and can evict the holder's; the holder's chunk 0 then rebuilds
        it inline anyway, so keeping the slot would only block later
        placeholders until then.
        """
        features = self._prefetch_setup_features
        if self._prefetch_setup_holder is None or features is None or self.backend is None:
            return
        if not self.backend.has_cached_setup(features):
            self._prefetch_setup_holder = None
            self._prefetch_setup_features = None

    def _drop_prefetch(self, state_id: str) -> None:
        """Forget a request's prefetch and release its runtime-prompt pin."""
        queued = self._prefetch_queue.pop(state_id, None)
        cache_key = self._prefetch_pins.pop(state_id, None)
        if self._prefetch_setup_holder == state_id:
            self._prefetch_setup_holder = None
            self._prefetch_setup_features = None
        if queued is None and cache_key is None:
            return
        entry = self._runtime_prompts.get(cache_key) if cache_key is not None else None
        if entry is not None:
            entry.pins.discard(state_id)
        self._trim_runtime_prompts()

    def make_omni_output(self, model_outputs: Any, **_: Any) -> OmniOutput:
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        if isinstance(model_outputs, tuple) and len(model_outputs) == len(OmniOutput._fields):
            return OmniOutput(*model_outputs)
        raise TypeError(f"MiniCPMO45Code2Wav expected OmniOutput, got {type(model_outputs).__name__}")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        for _ in weights:
            pass
        self._build_backend()
        # Token2wav loads flow.pt and hift.pt inside its constructor instead of
        # from the parent MiniCPM checkpoint iterator. Report those registered
        # parameters as initialized so vLLM's strict loader audit does not
        # misclassify the independently loaded Stage-2 weights as missing.
        return {name for name, _ in self.named_parameters()}

    _token2wav_asset_dir = "token2wav"
    _original_hift = False

    def _build_backend(self) -> None:
        """Load the Token2wav assets that back this stage."""
        if self.backend is not None:
            return

        # In-tree adapter over StepAudio2Token2WavCore on every platform. It
        # matches the external `stepaudio2-minicpmo` Token2wav bit-for-bit on
        # CUDA (same cosyvoice2 flow/DiT modules and weights) while dropping
        # that package's hard-coded `.cuda()` calls, and auto-applies the
        # Ascend fixes (HiFT linear downsample, DiT mask expand, MATH SDPA)
        # on NPU.
        from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import (
            MiniCPMO45Token2wav as Token2wav,
        )
        from vllm_omni.platforms import current_omni_platform

        extra = self._extra_config()
        # Hub repo ids only need to become local directories once the vocoder
        # assets are actually read; unit tests construct this model with fake
        # paths and must not trigger a hub download (#5442).
        self.model_path = _resolve_model_dir(self.model_path, self._model_revision)
        prompt_path = Path(self._default_prompt_wav)
        self._default_prompt_missing = not prompt_path.is_file()
        if self._default_prompt_missing:
            if self._prompt_wav_override is not None:
                raise FileNotFoundError(f"MiniCPM-o Code2Wav prompt audio not found: {prompt_path}")
            logger.warning(
                "MiniCPM-o Code2Wav: bundled default prompt audio not found at %s; "
                "sessions must provide per-request ref_audio",
                prompt_path,
            )
        token2wav_path = Path(self.model_path) / "assets" / self._token2wav_asset_dir
        if not token2wav_path.is_dir():
            raise FileNotFoundError(f"MiniCPM-o Code2Wav assets not found: {token2wav_path}")
        # Token2wav runs in fp32, so without TF32 every flow-DiT GEMM runs on
        # SIMT cores. Ordinary TF32 uses SM80+ Tensor Cores for dense GEMMs and
        # Triton CFM attention dots. HiFT stays IEEE FP32.
        tf32_mode = self._tf32_mode if current_omni_platform.is_cuda() else "off"
        if tf32_mode != "off":
            logger.info("MiniCPM-o Code2Wav: ordinary TF32 enabled for CFM DiT GEMMs")
        use_float16 = read_bool_flag(extra, "token2wav_float16", False)
        previous_dtype = torch.get_default_dtype()
        try:
            # vLLM constructs bf16 models under a bf16 default-dtype context.
            # Token2wav contains fp32-only S3Tokenizer/HiFT modules, so build
            # its independent assets in their native precision.
            torch.set_default_dtype(torch.float32)
            token2wav = Token2wav(
                str(token2wav_path),
                float16=use_float16,
                original_hift=self._original_hift,
                n_timesteps=int(extra.get("token2wav_n_timesteps", 10)),
                # The batched backend builds its estimator caches itself and
                # never runs the upstream chunk path that owns these buffers.
                drop_upstream_chunk_att_buffers=read_bool_flag(extra, "cfm_drop_upstream_att_buffer", False),
            )
        finally:
            torch.set_default_dtype(previous_dtype)

        if "token2wav_cfg_rate" in extra:
            rate = float(extra["token2wav_cfg_rate"])
            if not math.isfinite(rate) or rate < 0:
                raise ValueError("token2wav_cfg_rate must be finite and nonnegative")
            token2wav.flow.decoder.inference_cfg_rate = rate

        trt_stepper = None
        # Parsed before the platform branches: a typo in a shared stage config
        # must fail at startup on every platform, not only where the toggle is
        # consumed (CUDA for TensorRT, NPU for the device speaker embedding).
        device_spk = read_bool_flag(
            extra, "token2wav_device_spk", current_omni_platform.is_cuda() or current_omni_platform.is_npu()
        )
        # An explicit stage key wins over its legacy MINICPMO_TOKEN2WAV_TRT* env
        # var (#6232). Keys are validated on every platform; the env vars are
        # read (and warn) only where they take effect.
        trt_config = resolve_token2wav_trt_config(extra, cuda=current_omni_platform.is_cuda())
        use_trt = trt_config.enabled
        cpu_reference_spk = read_bool_flag(extra, "token2wav_spk_cpu_reference", False)
        # The flag selects a CUDA speaker-only engine. Keep the previous path
        # when it cannot apply, including explicit overrides that predate it:
        # full DiT TensorRT and the CPU onnxruntime accuracy fallback.
        if cpu_reference_spk and not current_omni_platform.is_cuda():
            logger.info("MiniCPM-o Code2Wav: ignoring token2wav_spk_cpu_reference off CUDA")
            cpu_reference_spk = False
        elif cpu_reference_spk and use_trt:
            logger.info(
                "MiniCPM-o Code2Wav: ignoring token2wav_spk_cpu_reference because "
                "token2wav_trt or MINICPMO_TOKEN2WAV_TRT selects full DiT TensorRT"
            )
            cpu_reference_spk = False
        elif cpu_reference_spk and not device_spk:
            logger.info(
                "MiniCPM-o Code2Wav: ignoring token2wav_spk_cpu_reference because "
                "token2wav_device_spk=false selects the CPU onnxruntime fallback"
            )
            cpu_reference_spk = False
        elif cpu_reference_spk:
            try:
                import tensorrt  # noqa: F401
            except ImportError:
                logger.warning(
                    "MiniCPM-o Code2Wav: ignoring token2wav_spk_cpu_reference because "
                    "tensorrt is not installed; using the Torch speaker"
                )
                cpu_reference_spk = False
        # TensorRT is CUDA-only; other platforms ignore the toggle.
        if use_trt and current_omni_platform.is_cuda():
            from vllm_omni.model_executor.models.step_audio2.step_audio2_dit_trt import build_dit_trt_stepper

            dtype_name = trt_config.dtype
            trt_dtype = torch.float32 if dtype_name == "fp32" else torch.float16
            max_batch = int(extra.get("token2wav_trt_max_batch", 16))
            device = next(token2wav.flow.parameters()).device
            trt_stepper = build_dit_trt_stepper(
                token2wav.flow.decoder.estimator,
                device=device,
                dtype=trt_dtype,
                max_batch=max_batch,
                cache_dir=trt_config.cache_dir,
            )
            logger.info("MiniCPM-o Code2Wav: DiT estimator running on TensorRT (%s)", dtype_name)
            token2wav.enable_trt_spk_embedding()
            logger.info("MiniCPM-o Code2Wav: campplus speaker embedding running on TensorRT")
        elif cpu_reference_spk:
            from vllm_omni.model_executor.models.cosyvoice3.speaker_embedding_trt import _MAX_T, _MIN_T

            frames = reference_campplus_fbank_frames(self._ref_max_seconds)
            if frames < _MIN_T or frames > _MAX_T:
                raise ValueError(
                    "token2wav_spk_cpu_reference supports CAM++ TensorRT profiles of "
                    f"{_MIN_T}..{_MAX_T} fbank frames; ref_audio_max_seconds="
                    f"{self._ref_max_seconds} produces {frames} frames"
                )
            token2wav.enable_trt_spk_embedding(cpu_reference=True)
            logger.info("MiniCPM-o Code2Wav: CPU-reference campplus speaker embedding on TensorRT")
        elif device_spk:
            # CAM++ speaker embedding on device via torch (weights loaded from
            # the same campplus.onnx) — replaces the per-request CPU
            # onnxruntime run that blocks the host ~120-155ms per request.
            # "token2wav_device_spk": false in the stage extra config falls
            # back to the CPU onnxruntime path (accuracy triage).
            flow_parameter = next(token2wav.flow.parameters(), None)
            if flow_parameter is not None and flow_parameter.device.type != "cpu":
                token2wav.enable_device_spk_embedding(use_trt=False)
                logger.info("MiniCPM-o Code2Wav: campplus speaker embedding running on device (torch)")
            else:
                logger.warning(
                    "MiniCPM-o Code2Wav: token2wav_device_spk=true but %s; using CPU onnxruntime",
                    "flow has no parameters" if flow_parameter is None else "flow is on CPU",
                )
        else:
            logger.info(
                "MiniCPM-o Code2Wav: campplus speaker embedding falling back to CPU onnxruntime "
                "(token2wav_device_spk=false)"
            )
        if read_bool_flag(extra, "token2wav_spk_cuda_graph", False):
            if token2wav.enable_speaker_cuda_graph(self.vllm_config):
                logger.info("MiniCPM-o Code2Wav: exact-shape Torch speaker CUDA graphs enabled")
        if read_bool_flag(extra, "token2wav_s3_cuda_graph", False):
            if token2wav.enable_s3_cuda_graph(self.vllm_config):
                logger.info("MiniCPM-o Code2Wav: exact-shape S3 CUDA graphs enabled")
        if int(extra.get("token2wav_setup_host_cache_size", 0)):
            logger.info(
                "Code2Wav reference cache: host=%d device=%d replica=%s",
                int(extra["token2wav_setup_host_cache_size"]),
                self._setup_cache_size,
                os.getenv("VLLM_OMNI_REPLICA_ID", "0"),
            )
        if current_omni_platform.is_cuda() and read_bool_flag(extra, "hift_cuda_fp16_convolutions", False):
            token2wav.hift.enable_cuda_fp16_convolutions(
                channels_last_resblocks=read_bool_flag(extra, "hift_cuda_channels_last_resblocks", False)
            )
            logger.info("MiniCPM-o HiFT CUDA convolutions use FP16 with FP32 excitation and spectral synthesis")
        self.backend = BatchedToken2Wav(
            token2wav,
            trt_stepper=trt_stepper,
            connector_config=self._connector_config,
            hift_graph_config=self._hift_graph_config,
            cfm_graph_config=self._cfm_graph_config,
            chunk_encoder_graph_config=self._chunk_encoder_graph_config,
            bfloat16_attention_cache=read_bool_flag(extra, "code2wav_bfloat16_attention_cache", False),
            setup_cache_size=self._setup_cache_size,
            setup_host_cache_size=int(extra.get("token2wav_setup_host_cache_size", 0)),
            cfm_tf32=tf32_mode != "off",
            encoder_graph_config=self._encoder_graph_config,
            cfm_float16=read_bool_flag(extra, "cfm_float16", False),
            cfm_npu_float16=read_bool_flag(extra, "cfm_npu_float16", False),
            watchdog=self._watchdog,
        )
        wrapper = self.backend._whole_euler_graph_wrapper
        inactive_reason = self._npu_cross_reference_inactive_reason()
        if wrapper is not None:
            wrapper.npu_mixed_history = inactive_reason is None
        if self._npu_cross_reference_batching and (wrapper is None or not wrapper.npu_mixed_history):
            logger.warning(
                "NPU cross-reference CFM batching is inactive: requires NPU FP32 or FP16 fused Whole-Euler, "
                "matching attention caches, no slot pool and code2wav_min_batch_size=1; reason: %s",
                inactive_reason,
            )
        elif wrapper is not None and wrapper.npu_mixed_history:
            logger.info("NPU cross-reference CFM batching enabled (dtype=%s)", wrapper.dtype)
        # Deferred until the worker warmup hook (capture_auxiliary_graphs) or, on
        # runners without that hook, the first chunk that needs a graph. Capturing
        # under vLLM's weight load held GiBs, so the sweep must not run here.
        self._precapture_pending = read_bool_flag(extra, "cfm_graph_precapture", True)

    def capture_auxiliary_graphs(self) -> None:
        """Warm the graphs from the engine's warmup step, before the worker is ready.

        ``OmniGPUWorkerBase.compile_or_warm_up_model`` calls this right after the
        runner's own init work, i.e. weights loaded, profiling done, nothing
        served yet. If a dummy forward already fired the deferred sweep, this
        is a no-op. Otherwise, warmup avoids deferring the sweep to the first
        real request, which would stall every in-flight stream during capture.

        Capturing here rather than in ``load_weights`` also keeps the allocator
        layout the runner already uses: a sweep at weight-load time raises the
        reserved footprint by ~4 GiB on CUDA (measured), which is enough to OOM
        at concurrency 8.

        ``cfm_graph_precapture_at_init`` can turn it off. It stays on by default
        because the runner's own warmup has run by now, so capture reuses the
        allocator it warmed instead of
        raising the reserved footprint the way a weight-load-time sweep does.
        """
        if stage_connector_extra(self.vllm_config).get("cfm_graph_precapture_after_load") is not None:
            logger.warning_once(
                "MiniCPM-o Code2Wav: cfm_graph_precapture_after_load is ignored; "
                "the startup sweep is controlled by cfm_graph_precapture_at_init"
            )
        if not self._startup_sweep_enabled():
            return
        self._precapture_before_serve()

    def _startup_sweep_enabled(self) -> bool:
        """Resolve ``cfm_graph_precapture_at_init``, on unless disabled.

        The deferred sweep used to wait for a forward that stage 2 never runs, so
        runners without a warmup forward (Model Runner V2, Ascend) paid for the
        capture on their first real request. Only an explicit ``false`` opts out.
        """
        return read_bool_flag(stage_connector_extra(self.vllm_config), "cfm_graph_precapture_at_init", True)

    def _precapture_before_serve(self) -> None:
        """Run the precapture sweep once, under the context ``forward`` uses.

        Inference mode plus this stage's matmul policy, so a graph captured here
        replays the kernels the lazy path would have recorded.

        Per-graph failures are already handled inside ``_precapture_default_prompt``;
        a poisoned wrapper still fails startup there, so this must not catch it.
        """
        if not getattr(self, "_precapture_pending", False) or self.backend is None:
            return
        try:
            with torch.inference_mode(), _stage_matmul_policy(self._tf32_mode):
                self._precapture_default_prompt()
        finally:
            if getattr(self, "_precapture_empty_cache", False):
                try:
                    self._release_precapture_cache()
                except Exception:
                    # Never mask the sweep error this ``finally`` may run for.
                    logger.warning(
                        "MiniCPM-o Code2Wav: releasing the precapture cache failed",
                        exc_info=True,
                    )

    def _release_precapture_cache(self) -> None:
        """Return startup's unused cached allocator blocks to the driver (``cfm_precapture_empty_cache``).

        Live tensors, the slot pool and graph pools stay, so no later solve changes.

        Ascend needs ``torch.npu.empty_cache``: ``torch.accelerator.empty_cache``
        asserts "Allocator for npu is not a DeviceAllocator" on torch_npu, so
        reusing the CUDA path here would crash the stage instead of releasing
        memory. The CUDA branch keeps its own gate because ``torch.cuda`` is
        unavailable on hosts that never initialized it.
        """
        from vllm_omni.platforms import current_omni_platform

        if current_omni_platform.is_npu():
            # The log-only memory delta is a nicety, so it must not decide
            # whether the cache is released: a CPU-only torch build (CI runs
            # the CPU test suite) has no "npu" device type registered, and
            # ``torch.device("npu", ...)`` raises there. ``_memory_snapshot``
            # already returns None for anything it cannot read, so hand it the
            # device only when one can be constructed.
            try:
                npu_device = torch.device("npu", torch.npu.current_device())
            except (RuntimeError, TypeError):
                npu_device = None
            torch.npu.synchronize()
            before = _memory_snapshot(npu_device) if npu_device is not None else None
            torch.npu.empty_cache()
            after = _memory_snapshot(npu_device) if npu_device is not None else None
            delta = _format_memory_delta(before, after)
            logger.info("MiniCPM-o Code2Wav: emptied the allocator cache after precapture%s", delta)
            return
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            device = torch.device("cuda", torch.accelerator.current_device_index())
            torch.accelerator.synchronize(device)
            before = _memory_snapshot(device)
            torch.accelerator.empty_cache()
            delta = _format_memory_delta(before, _memory_snapshot(device))
            logger.info("MiniCPM-o Code2Wav: emptied the allocator cache after precapture%s", delta)

    def close(self) -> None:
        backend = getattr(self, "backend", None)
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    def _startup_batch_limit(self) -> int:
        """Limit parallel startup capture to the capacity of the selected stage."""
        from vllm_omni.platforms import current_omni_platform

        model = self.vllm_config.model_config
        if (
            not current_omni_platform.is_cuda()
            or getattr(model, "session_mode", None) != "turn"
            or not getattr(model, "supports_parallel_graph_warmup", False)
            or not self._startup_sweep_enabled()
        ):
            return 0
        scheduler = getattr(self.vllm_config, "scheduler_config", None)
        return int(getattr(scheduler, "max_num_seqs", 0) or 0)

    def _precapture_default_prompt(self) -> None:
        """Capture the HiFT, default-voice Whole-Euler and flow-encoder graphs before serving.

        Otherwise each graph is captured by the first chunk that needs it,
        stalling every stream for 1-2 s per graph.
        """
        self._precapture_pending = False
        backend = self.backend
        assert backend is not None
        started = time.perf_counter()

        def precapture(name: str, capture: Callable[[], int]) -> bool:
            try:
                captured = capture()
            except Exception:
                # Encoder capture failures poison their CUDA/NPU wrapper.
                # Fail startup rather than promise lazy capture and fail the
                # first user request with a restart-required error.
                if any(
                    getattr(getattr(backend, attr, None), "_failed", False)
                    for attr in (
                        "_encoder_graphs",
                        "_chunk_encoder_graph",
                        "_tail_encoder_graph",
                        "hift_graph_wrapper",
                        "_cfm_graph_wrapper",
                        "_whole_euler_graph_wrapper",
                    )
                ):
                    raise
                logger.warning("MiniCPM-o Code2Wav: %s precapture failed; graphs capture lazily", name, exc_info=True)
                return False
            if captured:
                elapsed = time.perf_counter() - started
                logger.info("MiniCPM-o Code2Wav: precaptured %d %s device graphs in %.1f s", captured, name, elapsed)
            return True

        precapture("HiFT", backend.precapture_hift)
        if getattr(self, "_default_prompt_missing", False):
            logger.info(
                "MiniCPM-o Code2Wav: no bundled default prompt audio; skipping default-voice graph precapture",
            )
            return
        prompt_wav, prompt_cache_id = self._normalized_default_prompt()
        try:
            features = backend.prepare_prompt(prompt_cache_id, prompt_wav)
        except Exception:
            logger.warning("MiniCPM-o Code2Wav: default prompt failed; graphs capture lazily", exc_info=True)
            return
        warm_cfm = partial(
            backend.precapture_whole_euler,
            features,
            setup_batch_limit=self._ref_setup_batch_size,
            startup_batch_limit=self._startup_batch_limit(),
        )
        if precapture("Whole-Euler", warm_cfm):
            precapture("flow encoder", partial(backend.precapture_flow_encoder, features))
        precapture(
            "chunk encoder",
            partial(backend.precapture_chunk_encoder, features, setup_batch_limit=self._ref_setup_batch_size),
        )
        if getattr(self, "_warm_reference_tokenizer", False):
            backend.warm_reference_tokenizer(
                samples=max(1, int(self._ref_max_seconds * _REF_TARGET_SAMPLE_RATE)),
                max_rows=self._ref_setup_batch_size,
            )
