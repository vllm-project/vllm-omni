# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Seed-TTS WER aligned with Bytedance ``seed-tts-eval`` / ``run_wer.py``.

Matches the published protocol (see Hugging Face dataset card and
https://github.com/zhaochenyang20/seed-tts-eval):

- **EN**: ``openai/whisper-large-v3`` via ``transformers``, audio resampled to **16 kHz**
  (same as ``run_wer.py``).
- **ZH**: ``funasr`` **paraformer-zh**, hypothesis converted with **zhconv** to zh-cn.
- **WER**: ``jiwer`` after punctuation stripping (``zhon.hanzi.punctuation`` + ``string.punctuation``,
  preserving ``'``) and EN lowercasing / ZH per-character spacing. Supports jiwer 3.x
  (``compute_measures``) and 4.x (``process_words``).

- **SIM** (speaker similarity proxy): cosine similarity of L2-normalized mean-pooled **WavLM**
  embeddings (reference prompt WAV vs. synthesized PCM), 16 kHz. Official ``cal_sim.sh`` uses
  UniSpeech ``verification_pair_list_v2.py`` with a **fine-tuned** WavLM SV checkpoint — set
  ``SEED_TTS_WAVLM_MODEL`` to another HF id if you need closer parity. Disable with
  ``SEED_TTS_SIM_EVAL=0``. Optional: ``SEED_TTS_SIM_DEVICE`` (e.g. ``cpu``) to avoid GPU
  issues when Whisper already uses CUDA; ``SEED_TTS_WAVLM_MIN_SAMPLES`` pads very short
  waveforms so the WavLM CNN front-end does not fail.

- **UTMOS** (predicted MOS from TorchScript): default ``balacoon/utmos`` → ``utmos.jit``
  (Sarulab-style demo export). Uses ``torch`` + ``huggingface_hub`` only. Aggregate metrics
  are over **all requests with captured PCM** (independent of ASR/WER). Non-finite scores are
  dropped and counted as failures. Override repo/file via ``SEED_TTS_UTMOS_HF_REPO`` /
  ``SEED_TTS_UTMOS_JIT_FILE``. The exported graph hardcodes ``cuda:0`` in 14 device
  constants. On CUDA those constants are rewritten onto the requested ``cuda:N`` in this
  process. On NPU a non-zero ordinal faults the traced graph, so scoring runs in a child
  process whose ``ASCEND_RT_VISIBLE_DEVICES`` is only that physical card and the constants
  are rewritten onto ``npu:0`` there. Set ``SEED_TTS_UTMOS_DEVICE``. When it is unset, a
  ``cuda:N`` or ``npu:N`` ``SEED_TTS_EVAL_DEVICE`` is reused; otherwise the scorer uses
  ``cuda:0``. Forward uses **float32** waveform in ``[-1, 1]`` (same as the WER resampled
  array) so tensor dtypes match JIT weights; using int16 triggers
  ``RuntimeError: input type and weight type should be same`` on common exports. Disable
  with ``SEED_TTS_UTMOS_EVAL=0``.

Enable with ``SEED_TTS_WER_EVAL=1`` or ``--seed-tts-wer-eval``. Install optional deps::

    pip install 'vllm-omni[dev]'

Env: ``SEED_TTS_EVAL_DEVICE`` (e.g. ``cuda:0``, ``cpu``); ``SEED_TTS_HF_WHISPER_MODEL``
defaults to ``openai/whisper-large-v3`` (override for debugging only). Set
``SEED_TTS_WER_SAVE_AUDIO_DIR`` to save the captured 24 kHz mono WAV used by
WER evaluation for each synthesized utterance.
Streaming PCM is decoded using the server's ``X-Audio-Sample-Rate`` /
``X-Audio-Channels`` response headers; ``VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE`` /
``VLLM_OMNI_BENCH_AUDIO_CHANNELS`` (default: 24 kHz mono) apply when a server
does not send them.
"""

from __future__ import annotations

import atexit
import io
import logging
import math
import multiprocessing
import os
import statistics
import string
import tempfile
import threading
import wave
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from vllm.benchmarks.datasets import SampleRequest

from vllm_omni.benchmarks.data_modules.seed_tts_dataset import SeedTTSSampleRequest
from vllm_omni.benchmarks.data_modules.utmos_jit import load_utmos_jit, serve_utmos_npu
from vllm_omni.metrics.definitions import stream_pcm_format_from_env

logger = logging.getLogger(__name__)

# Mirrors seed-tts-eval/run_wer.py
OFFICIAL_WHISPER_HF_ID = "openai/whisper-large-v3"
PARAFORMER_MODEL_ID = "paraformer-zh"

_lock = threading.Lock()
_device: str | None = None
_en_processor = None
_en_model = None
_zh_paraformer = None
_wavlm_model = None
_wavlm_processor = None
_wavlm_device: str | None = None
_utmos_model: Any | None = None
_utmos_device: str | None = None
_utmos_jit_load_failed = False
_utmos_forward_warned = False
# Sentinel: the JIT lives in ``_utmos_npu_proc``, not in this process.
_UTMOS_NPU_WORKER = object()
_utmos_npu_conn: Any | None = None
_utmos_npu_proc: Any | None = None


def pcm_s16le_mono_to_wav_bytes(pcm: bytes, *, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _safe_filename_part(value: Any, *, default: str = "item", max_len: int = 96) -> str:
    text = str(value or "").strip() or default
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in text)
    safe = safe.strip("._") or default
    return safe[:max_len]


def _save_seed_tts_eval_audio(
    pcm: bytes,
    *,
    output_dir: Path | None,
    index: int,
    utterance_id: Any,
    locale: str,
) -> str | None:
    if output_dir is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{index:05d}_{_safe_filename_part(utterance_id)}_{_safe_filename_part(locale)}"
    path = output_dir / f"{stem}.wav"
    path.write_bytes(pcm_s16le_mono_to_wav_bytes(pcm, sample_rate=24000))
    return str(path)


def _get_eval_device() -> str:
    explicit = os.environ.get("SEED_TTS_EVAL_DEVICE", "").strip()
    if explicit:
        return explicit
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda:0"

    # Ascend: ``torch.npu`` only exists once ``torch_npu`` has been imported, which does
    # not necessarily happen in the benchmark client process. Without this branch the
    # eval silently lands on CPU, where Whisper-large-v3 needs hours for a full Seed-TTS
    # run and the CI job is killed by its timeout instead of reporting a WER.
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu:0"

    return "cpu"


def _punctuation_all() -> str:
    from zhon.hanzi import punctuation

    return punctuation + string.punctuation


def _jiwer_wer(reference: str, hypothesis: str) -> float:
    """Word-level WER; strings are normalized like ``run_wer.process_one``.

    jiwer 4.x removed ``compute_measures`` (``ImportError``); fall back to ``process_words``.
    Empty references retain jiwer 4.x's insertion count with jiwer 3.x as well.
    """
    if not reference.strip():
        from jiwer import wer_default

        return float(sum(len(words) for words in wer_default(hypothesis)))

    try:
        from jiwer import compute_measures

        return float(compute_measures(reference, hypothesis)["wer"])
    except ImportError:
        import jiwer

        out = jiwer.process_words(reference, hypothesis)
        return float(out.wer)


def process_one_official(hypo: str, truth: str, lang: str) -> tuple[float, str, str]:
    """Same normalization + ``jiwer`` call as ``run_wer.process_one`` (hypo=ASR, truth=reference)."""
    raw_truth = truth
    raw_hypo = hypo
    truth_n = truth
    hypo_n = hypo
    for x in _punctuation_all():
        if x == "'":
            continue
        truth_n = truth_n.replace(x, "")
        hypo_n = hypo_n.replace(x, "")
    truth_n = truth_n.replace(" ", " ")
    hypo_n = hypo_n.replace(" ", " ")
    if lang == "zh":
        truth_n = " ".join([x for x in truth_n])
        hypo_n = " ".join([x for x in hypo_n])
    elif lang == "en":
        truth_n = truth_n.lower()
        hypo_n = hypo_n.lower()
    else:
        raise ValueError(f"unsupported lang {lang!r}")
    wer = _jiwer_wer(truth_n, hypo_n)
    return wer, raw_truth, raw_hypo


def _pcm_s16le_to_f32_16k(
    pcm: bytes,
    pcm_sample_rate: int | None = None,
    channels: int | None = None,
) -> np.ndarray:
    import scipy.signal

    if not pcm:
        return np.zeros(0, dtype=np.float32)
    if pcm_sample_rate is None or channels is None:
        env_sample_rate, env_channels = stream_pcm_format_from_env()
        if pcm_sample_rate is None:
            pcm_sample_rate = env_sample_rate
        if channels is None:
            channels = env_channels
    raw = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (len(raw) // channels) * channels
        if usable <= 0:
            return np.zeros(0, dtype=np.float32)
        raw = raw[:usable].reshape(-1, channels).mean(axis=1)
    target_len = int(len(raw) * 16000 / pcm_sample_rate)
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    return scipy.signal.resample(raw, target_len).astype(np.float32)


def _eval_submetric_enabled(env_name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(env_name, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return default


def _audio_path_to_f32_16k(path: str) -> np.ndarray:
    import scipy.signal
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1).astype(np.float32)
    if int(sr) == 16000:
        return mono
    target_len = max(1, int(len(mono) * 16000 / int(sr)))
    return scipy.signal.resample(mono, target_len).astype(np.float32)


def _ensure_wavlm_sim() -> None:
    global _wavlm_model, _wavlm_processor, _wavlm_device
    with _lock:
        if _wavlm_model is not None:
            return
        from transformers import AutoFeatureExtractor, AutoModel

        mid = os.environ.get("SEED_TTS_WAVLM_MODEL", "microsoft/wavlm-base-plus").strip() or "microsoft/wavlm-base-plus"
        _wavlm_device = os.environ.get("SEED_TTS_SIM_DEVICE", "").strip() or _get_eval_device()
        logger.warning(
            "Loading WavLM %r on %s for Seed-TTS SIM (embedding cosine; not identical to "
            "seed-tts-eval UniSpeech SV checkpoint).",
            mid,
            _wavlm_device,
        )
        _wavlm_processor = AutoFeatureExtractor.from_pretrained(mid)
        _wavlm_model = AutoModel.from_pretrained(mid).to(_wavlm_device)
        _wavlm_model.eval()


def _wavlm_prepare_waveform(wav: np.ndarray) -> np.ndarray:
    """Trim, pad to a minimum length WavLM/Wav2Vec2 CNN stack accepts, float32 mono."""
    max_sec = float(os.environ.get("SEED_TTS_WAVLM_MAX_SECONDS", "30"))
    cap = int(max_sec * 16000)
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(w) == 0:
        return w
    if len(w) > cap:
        w = w[:cap].copy()
    # Very short clips make the strided conv front-end fail (shape / empty time dim).
    min_samples = int(os.environ.get("SEED_TTS_WAVLM_MIN_SAMPLES", "4000"))
    if len(w) < min_samples:
        w = np.pad(w, (0, min_samples - len(w)), mode="constant")
    return w


def _wavlm_mean_embedding_f32_16k(wav: np.ndarray) -> np.ndarray | None:
    import torch

    _ensure_wavlm_sim()
    w = _wavlm_prepare_waveform(wav)
    if len(w) == 0:
        return None
    assert _wavlm_processor is not None and _wavlm_model is not None and _wavlm_device is not None
    # Single utterance: avoid padding=True (adds zeros that distort mean pooling). Still pass
    # attention_mask when the extractor provides it (sample-level; do not mix with hidden length).
    try:
        inputs = _wavlm_processor(
            w,
            sampling_rate=16000,
            return_tensors="pt",
            padding=False,
            return_attention_mask=True,
        )
    except TypeError:
        inputs = _wavlm_processor(
            w,
            sampling_rate=16000,
            return_tensors="pt",
            padding=False,
        )
    iv = inputs["input_values"].to(_wavlm_device)
    am = inputs.get("attention_mask")
    if am is not None:
        am = am.to(_wavlm_device)
    with torch.inference_mode():
        out = _wavlm_model(iv, attention_mask=am)
        h = out.last_hidden_state
        v = h.mean(dim=1).squeeze(0).float().cpu().numpy()
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-8:
        return None
    return (v / n).astype(np.float32)


def _cosine_similarity_unit_vectors(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _parse_utmos_accelerator(requested: str) -> tuple[str, int]:
    """Return ``("cuda"|"npu", index)`` for a scorer device string."""
    lowered = requested.strip().lower()
    for kind in ("cuda", "npu"):
        if lowered == kind:
            return kind, 0
        prefix = f"{kind}:"
        if not lowered.startswith(prefix):
            continue
        try:
            index = int(lowered.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Unsupported UTMOS device {requested!r}. Use cuda:N or npu:N.") from exc
        if index < 0:
            raise ValueError(f"Unsupported UTMOS device {requested!r}. Use cuda:N or npu:N.")
        return kind, index
    raise ValueError(f"UTMOS JIT cannot run on {requested!r}. Set SEED_TTS_UTMOS_DEVICE to cuda:N or npu:N.")


def _resolve_utmos_device(utmos_device: str, eval_device: str, cuda_visible: str | None) -> str:
    """Device string for the in-process UTMOS module.

    The exported graph hardcodes ``cuda:0``. CUDA rewrites those constants onto
    this device in-process. NPU does not: a non-zero ordinal faults, so the caller
    isolates the logical index onto one physical card and rewrites onto ``npu:0``
    in a child. ``cuda_visible=None`` means ``CUDA_VISIBLE_DEVICES`` is unset. An
    explicit empty mask hides every CUDA device and is rejected for a CUDA target;
    an NPU target does not consult that mask.
    """
    requested = utmos_device.strip()
    if not requested:
        eval_text = eval_device.strip()
        eval_lower = eval_text.lower()
        if eval_lower.startswith("cuda") or eval_lower.startswith("npu"):
            requested = eval_text
    if not requested:
        requested = "cuda:0"
    kind, index = _parse_utmos_accelerator(requested)
    if kind == "npu":
        return f"npu:{index}"
    if cuda_visible is None:
        return f"cuda:{index}"
    tokens = [part.strip() for part in cuda_visible.split(",") if part.strip()]
    if not tokens:
        raise ValueError(
            "CUDA_VISIBLE_DEVICES is set but empty, so UTMOS cannot select a GPU. "
            "Unset it or list the physical ids the scorer may use."
        )
    if index >= len(tokens):
        raise ValueError(f"CUDA device cuda:{index} is outside CUDA_VISIBLE_DEVICES={cuda_visible!r}.")
    return f"cuda:{index}"


def _utmos_npu_physical_id(index: int, ascend_visible: str | None) -> str:
    """Physical id for logical ``npu:index``.

    ``ascend_visible=None`` means ``ASCEND_RT_VISIBLE_DEVICES`` is unset, so the
    logical index is the physical id. An explicit empty mask hides every NPU.
    """
    if ascend_visible is None:
        return str(index)
    tokens = [part.strip() for part in ascend_visible.split(",") if part.strip()]
    if not tokens:
        raise ValueError(
            "ASCEND_RT_VISIBLE_DEVICES is set but empty, so UTMOS cannot select an NPU. "
            "Unset it or list the physical ids the scorer may use."
        )
    if index >= len(tokens):
        raise ValueError(f"NPU device npu:{index} is outside ASCEND_RT_VISIBLE_DEVICES={ascend_visible!r}.")
    return tokens[index]


def _stop_utmos_npu_worker() -> None:
    """Ask the child to exit before this process tears NPU down."""
    global _utmos_npu_conn, _utmos_npu_proc
    conn = _utmos_npu_conn
    proc = _utmos_npu_proc
    _utmos_npu_conn = None
    _utmos_npu_proc = None
    if conn is not None:
        try:
            conn.send(None)
        except (BrokenPipeError, EOFError, OSError):
            pass
    if proc is not None and proc.is_alive():
        proc.join(timeout=30)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)


atexit.register(_stop_utmos_npu_worker)


def _start_utmos_npu_worker(jit_path: str, physical_id: str) -> None:
    """Start the UTMOS child with only ``physical_id`` visible, then restore our mask.

    The child inherits the environment at ``Process.start``. Restoring the parent
    mask afterwards leaves Whisper and WavLM on the logical eval card.
    """
    global _utmos_npu_conn, _utmos_npu_proc, _utmos_model
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(
        target=serve_utmos_npu,
        args=(jit_path, child_conn),
        daemon=True,
        name="utmos-npu",
    )
    previous = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = physical_id
    try:
        proc.start()
    finally:
        if previous is None:
            os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        else:
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = previous
    child_conn.close()
    if not parent_conn.poll(300):
        proc.terminate()
        raise TimeoutError(f"UTMOS NPU worker on physical id {physical_id} did not become ready.")
    kind, payload = parent_conn.recv()
    if kind != "ready":
        proc.terminate()
        raise RuntimeError(f"UTMOS NPU worker on physical id {physical_id} failed to load: {payload}")
    _utmos_npu_conn = parent_conn
    _utmos_npu_proc = proc
    _utmos_model = _UTMOS_NPU_WORKER


def _ensure_utmos_jit_model() -> Any | None:
    """Load the UTMOS JIT once.

    CUDA stays in this process with constants rewritten onto ``cuda:N``. NPU
    starts :func:`serve_utmos_npu` on the one physical card selected by
    ``SEED_TTS_UTMOS_DEVICE``.
    """
    global _utmos_model, _utmos_device, _utmos_jit_load_failed
    with _lock:
        if _utmos_jit_load_failed:
            return None
        if _utmos_model is not None:
            return _utmos_model
        try:
            from vllm_omni.transformers_utils.repo_utils import hf_api

            device = _resolve_utmos_device(
                os.environ.get("SEED_TTS_UTMOS_DEVICE", ""),
                os.environ.get("SEED_TTS_EVAL_DEVICE", ""),
                os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
            repo = os.environ.get("SEED_TTS_UTMOS_HF_REPO", "balacoon/utmos").strip() or "balacoon/utmos"
            fname = os.environ.get("SEED_TTS_UTMOS_JIT_FILE", "utmos.jit").strip() or "utmos.jit"
            path = hf_api().hf_hub_download(repo_id=repo, filename=fname, repo_type="model")
            if device.startswith("npu"):
                physical_id = _utmos_npu_physical_id(
                    int(device.split(":", 1)[1]),
                    os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                )
                logger.warning(
                    "Loading UTMOS TorchScript from Hugging Face %r file %r in a child on physical NPU %s "
                    "(logical %s is npu:0 there; rewriting traced cuda:0)...",
                    repo,
                    fname,
                    physical_id,
                    device,
                )
                _start_utmos_npu_worker(path, physical_id)
            else:
                logger.warning(
                    "Loading UTMOS TorchScript from Hugging Face %r file %r onto %s "
                    "(rewriting traced cuda:0 device constants)...",
                    repo,
                    fname,
                    device,
                )
                _utmos_model = load_utmos_jit(path, device)
                _utmos_device = device
        except Exception as exc:
            logger.warning(
                "UTMOS JIT unavailable (set SEED_TTS_UTMOS_DEVICE to cuda:N or npu:N; check HF access): %s",
                exc,
            )
            _utmos_jit_load_failed = True
            return None
    return _utmos_model


def _disable_utmos_npu_worker() -> None:
    """Stop the worker and skip UTMOS for the rest of the run."""
    global _utmos_jit_load_failed, _utmos_model
    _stop_utmos_npu_worker()
    with _lock:
        _utmos_jit_load_failed = True
        _utmos_model = None


def _utmos_score_in_npu_worker(wav_f32: np.ndarray) -> float | None:
    """Send one waveform to the isolated NPU worker and return its MOS.

    A timeout leaves the reply in flight, so the next clip would read this
    clip's score. Any timeout or broken pipe therefore retires the worker.
    """
    conn = _utmos_npu_conn
    proc = _utmos_npu_proc
    if conn is None or proc is None or not proc.is_alive():
        _disable_utmos_npu_worker()
        raise RuntimeError("UTMOS NPU worker is not running.")
    try:
        conn.send(np.ascontiguousarray(wav_f32, dtype=np.float32))
        if not conn.poll(120):
            raise TimeoutError("UTMOS NPU worker timed out while scoring.")
        value = conn.recv()
    except (EOFError, OSError):
        _disable_utmos_npu_worker()
        raise
    if value is None:
        return None
    score = float(value)
    if not math.isfinite(score):
        return None
    return score


def _utmos_predict_f32_16k(wav_f32: np.ndarray) -> float | None:
    """MOS from the JIT; input is float32 mono @ 16 kHz in ``[-1, 1]``.

    ``balacoon/utmos`` demos sometimes use int16 numpy, but the exported ``.jit`` weights are
    float32; passing int16 tensors causes: "RuntimeError: ... input type and weight type
    should be same".
    """
    if len(wav_f32) == 0:
        return None
    model = _ensure_utmos_jit_model()
    if model is _UTMOS_NPU_WORKER:
        return _utmos_score_in_npu_worker(wav_f32)
    if model is None or _utmos_device is None:
        return None
    import torch

    audio = torch.from_numpy(np.ascontiguousarray(wav_f32, dtype=np.float32).copy()).unsqueeze(0)
    audio = audio.to(device=_utmos_device, dtype=torch.float32)
    with torch.no_grad():
        out = model(audio)
    value = float(out.reshape(-1)[0].item())
    if not math.isfinite(value):
        return None
    return value


def _ensure_en_asr() -> None:
    global _en_processor, _en_model, _device
    with _lock:
        if _en_processor is not None:
            return
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        _device = _get_eval_device()
        mid = os.environ.get("SEED_TTS_HF_WHISPER_MODEL", OFFICIAL_WHISPER_HF_ID).strip() or OFFICIAL_WHISPER_HF_ID
        logger.warning(
            "Loading Seed-TTS eval Whisper HF model %r on %s (one-time, seed-tts-eval protocol)...",
            mid,
            _device,
        )
        _en_processor = WhisperProcessor.from_pretrained(mid)
        # Force float32 weights/bias to match `_transcribe_en_f32_16k`'s fp32 protocol
        # and `WhisperProcessor`'s default fp32 ``input_features``. transformers >=5.x
        # honors ``model.config.torch_dtype`` in ``from_pretrained``, and
        # ``openai/whisper-large-v3`` ships ``torch_dtype: float16`` in its config —
        # without this override conv1 raises
        # ``RuntimeError: Input type (float) and bias type (c10::Half) should be the same``.
        _en_model = WhisperForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float32).to(_device)
        _en_model.eval()


def _ensure_zh_asr() -> None:
    global _zh_paraformer, _device
    with _lock:
        if _zh_paraformer is not None:
            return
        from funasr import AutoModel

        _device = _get_eval_device()
        logger.warning(
            "Loading Seed-TTS eval Paraformer %r on %s (one-time, seed-tts-eval protocol)...",
            PARAFORMER_MODEL_ID,
            _device,
        )
        try:
            _zh_paraformer = AutoModel(model=PARAFORMER_MODEL_ID, device=_device)
        except TypeError:
            _zh_paraformer = AutoModel(model=PARAFORMER_MODEL_ID)


def _transcribe_en_f32_16k(wav_f32: np.ndarray) -> str:
    import torch

    _ensure_en_asr()
    if len(wav_f32) == 0:
        return ""
    with _lock:
        assert _en_processor is not None and _en_model is not None and _device is not None
        # Whisper's default feature extraction truncates at 30 seconds. Keep
        # abnormal tails so WER evaluates the complete generated response.
        long_audio = len(wav_f32) > 30 * 16000
        processor_kwargs = {"truncation": False, "padding": "longest"} if long_audio else {}
        try:
            inputs = _en_processor(
                wav_f32,
                sampling_rate=16000,
                return_tensors="pt",
                return_attention_mask=True,
                **processor_kwargs,
            )
        except TypeError:
            inputs = _en_processor(wav_f32, sampling_rate=16000, return_tensors="pt", **processor_kwargs)
        input_features = inputs.input_features.to(_device)
        attention_mask = getattr(inputs, "attention_mask", None)
        if attention_mask is None and isinstance(inputs, dict):
            attention_mask = inputs.get("attention_mask")
        generate_kwargs: dict[str, Any] = {}
        if long_audio:
            generate_kwargs["return_timestamps"] = True
        if attention_mask is not None:
            generate_kwargs["attention_mask"] = attention_mask.to(_device)
        with torch.no_grad():
            try:
                prompt_kwargs = {"no_timestamps": False} if long_audio else {}
                forced = _en_processor.get_decoder_prompt_ids(language="english", task="transcribe", **prompt_kwargs)
                predicted_ids = _en_model.generate(input_features, forced_decoder_ids=forced, **generate_kwargs)
            except Exception:
                # English-only checkpoints (e.g. openai/whisper-tiny.en) reject the
                # ``language``/``task`` kwargs with ValueError. Only multilingual
                # checkpoints accept them, so retry without first.
                gen_kwargs = dict(generate_kwargs)
                gen_kwargs["language"] = "english"
                gen_kwargs["task"] = "transcribe"
                try:
                    predicted_ids = _en_model.generate(input_features, **gen_kwargs)
                except (ValueError, TypeError):
                    predicted_ids = _en_model.generate(input_features, **generate_kwargs)
        text = _en_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return (text or "").strip()


def _transcribe_zh_wav_path(wav_path: str) -> str:
    import zhconv

    _ensure_zh_asr()
    with _lock:
        assert _zh_paraformer is not None
        res = _zh_paraformer.generate(input=wav_path, batch_size_s=300)
    transcription = res[0]["text"] if res else ""
    return zhconv.convert(transcription, "zh-cn").strip()


def _transcribe_f32_16k(waveform: np.ndarray, language: str) -> str:
    if language == "en":
        return _transcribe_en_f32_16k(waveform)
    if language != "zh":
        raise ValueError(f"unsupported lang {language!r}")
    import soundfile as sf

    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(wav_path, waveform, 16000, subtype="PCM_16")
        return _transcribe_zh_wav_path(wav_path)
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass


def transcribe_wav(path: str | Path, language: str) -> str:
    """Transcribe a saved WAV using the Seed-TTS language-specific ASR."""
    import math

    import scipy.signal
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError("Empty audio")
    mono = audio.mean(axis=1)
    if sample_rate != 16000:
        divisor = math.gcd(sample_rate, 16000)
        mono = scipy.signal.resample_poly(mono, 16000 // divisor, sample_rate // divisor)
    return _transcribe_f32_16k(mono, language)


def _missing_deps_message(lang: str) -> str | None:
    try:
        import jiwer  # noqa: F401
        from zhon.hanzi import punctuation  # noqa: F401
    except ImportError as e:
        return f"Seed-TTS WER eval needs jiwer and zhon ({e!s}). Install: pip install 'vllm-omni[dev]'"
    try:
        import scipy.signal  # noqa: F401
        import soundfile  # noqa: F401
    except ImportError as e:
        return f"Seed-TTS WER eval needs scipy and soundfile ({e!s})."
    if lang == "en":
        try:
            import torch  # noqa: F401
            from transformers import WhisperForConditionalGeneration  # noqa: F401
        except ImportError as e:
            return f"English WER needs torch and transformers ({e!s}). Install: pip install 'vllm-omni[dev]'"
    else:
        try:
            import zhconv  # noqa: F401
            from funasr import AutoModel  # noqa: F401
        except ImportError as e:
            return f"Chinese WER needs funasr and zhconv ({e!s}). Install: pip install 'vllm-omni[dev]'"
    return None


def _expand_seed_tts_turn_outputs(
    input_requests: list[SeedTTSSampleRequest],
    outputs: list[Any],
) -> tuple[list[SeedTTSSampleRequest], list[Any]]:
    """Expand grouped Realtime sessions into one request/output pair per turn."""
    expanded_requests: list[SeedTTSSampleRequest] = []
    expanded_outputs: list[Any] = []
    for request, output in zip(input_requests, outputs, strict=True):
        turns = request.seed_tts_turns
        if not turns:
            expanded_requests.append(request)
            expanded_outputs.append(output)
            continue
        turn_pcm = getattr(output, "tts_turn_pcm_bytes", None)
        session_pcm = getattr(output, "tts_output_pcm_bytes", None)
        for turn_index, turn in enumerate(turns):
            turn_request = replace(
                request,
                seed_tts_utterance_id=turn.utterance_id,
                seed_tts_turns=(),
            )
            turn_request.prompt = turn.target_text
            expanded_requests.append(turn_request)
            turn_output = copy(output)
            if isinstance(turn_pcm, list) and turn_index < len(turn_pcm):
                turn_output.tts_output_pcm_bytes = turn_pcm[turn_index]
            elif len(turns) == 1:
                # openai-chat-omni Seed-TTS only fills the session-level PCM field.
                turn_output.tts_output_pcm_bytes = session_pcm
            else:
                turn_output.tts_output_pcm_bytes = None
            expanded_outputs.append(turn_output)
    return expanded_requests, expanded_outputs


def compute_seed_tts_wer_metrics(
    input_requests: list[SampleRequest],
    outputs: list[Any],
    *,
    include_per_item: bool = False,
) -> dict[str, Any] | None:
    """If all requests are :class:`SeedTTSSampleRequest`, run seed-tts-eval-style WER."""
    global _utmos_forward_warned
    if not input_requests or len(input_requests) != len(outputs):
        return None
    if not all(isinstance(r, SeedTTSSampleRequest) for r in input_requests):
        return None
    session_count = len(input_requests)
    input_requests, outputs = _expand_seed_tts_turn_outputs(input_requests, outputs)

    first = input_requests[0]
    assert isinstance(first, SeedTTSSampleRequest)
    lang = "zh" if (first.seed_tts_locale or "en").lower().startswith("zh") else "en"

    setup_err = _missing_deps_message(lang)
    if setup_err:
        logger.error("%s", setup_err)
        return {
            "seed_tts_eval_setup_error": setup_err,
            "seed_tts_eval_protocol": "seed-tts-eval",
            "seed_tts_content_evaluated": 0,
            "seed_tts_content_error_mean": None,
            "seed_tts_content_error_median": None,
            "seed_tts_request_failed": 0,
            "seed_tts_no_pcm": 0,
            "seed_tts_asr_failed": 0,
            "seed_tts_content_metric": "wer",
        }

    errs: list[float] = []
    items: list[dict[str, Any]] = []
    asr_failed = 0
    empty_audio = 0
    no_pcm = 0
    request_failed = 0
    sim_values: list[float] = []
    utmos_values: list[float] = []
    sim_failed = 0
    sim_skipped_no_ref = 0
    utmos_failed = 0
    utmos_on = _eval_submetric_enabled("SEED_TTS_UTMOS_EVAL", default=False)
    save_audio_raw = os.environ.get("SEED_TTS_WER_SAVE_AUDIO_DIR", "").strip()
    save_audio_dir = Path(save_audio_raw).expanduser() if save_audio_raw else None
    saved_audio = 0
    save_audio_failed = 0

    for index, (req, out) in enumerate(zip(input_requests, outputs, strict=True)):
        assert isinstance(req, SeedTTSSampleRequest)
        ref = req.prompt
        locale = req.seed_tts_locale or "en"
        row_lang = "zh" if locale.lower().startswith("zh") else "en"
        utmos_v: float | None = None
        audio_path: str | None = None

        if not out.success:
            request_failed += 1
            if include_per_item:
                items.append(
                    {
                        "utterance_id": req.seed_tts_utterance_id,
                        "locale": locale,
                        "error": "request_failed",
                        "detail": (out.error or "")[:500],
                    }
                )
            continue

        pcm = getattr(out, "tts_output_pcm_bytes", None)
        if not pcm:
            no_pcm += 1
            if include_per_item:
                items.append(
                    {
                        "utterance_id": req.seed_tts_utterance_id,
                        "locale": locale,
                        "error": "no_pcm",
                    }
                )
            continue
        try:
            audio_path = _save_seed_tts_eval_audio(
                pcm,
                output_dir=save_audio_dir,
                index=index,
                utterance_id=req.seed_tts_utterance_id,
                locale=locale,
            )
            if audio_path:
                saved_audio += 1
        except OSError as e:
            save_audio_failed += 1
            logger.warning(
                "Seed-TTS WER audio save failed for utterance=%s: %s",
                req.seed_tts_utterance_id,
                e,
            )

        # Request functions normalize ``tts_output_pcm_bytes`` to Seed-TTS WER
        # format before it reaches this evaluator: 24 kHz mono int16 PCM.
        # Do not apply the streamed-response env format here again; for MOSS
        # local that would reinterpret already-normalized 24 kHz mono audio as
        # 48 kHz stereo and corrupt ASR/WER.
        wav_16k = _pcm_s16le_to_f32_16k(pcm, pcm_sample_rate=24000, channels=1)
        if len(wav_16k) == 0:
            asr_failed += 1
            empty_audio += 1
            if include_per_item:
                items.append(
                    {
                        "utterance_id": req.seed_tts_utterance_id,
                        "locale": locale,
                        "error": "empty_audio",
                        "audio_path": audio_path,
                    }
                )
            continue

        # UTMOS scores synthesized audio only; do not gate on ASR/WER (those can fail independently).
        if utmos_on:
            try:
                utmos_v = _utmos_predict_f32_16k(wav_16k)
                if utmos_v is not None:
                    utmos_values.append(utmos_v)
                elif not _utmos_jit_load_failed:
                    utmos_failed += 1
            except Exception:
                if not _utmos_forward_warned:
                    _utmos_forward_warned = True
                    logger.warning(
                        "UTMOS JIT forward failed (first utterance=%s; set logging DEBUG for "
                        "full trace). Check sample rate (16 kHz), input shape, or "
                        "SEED_TTS_UTMOS_DEVICE.",
                        req.seed_tts_utterance_id,
                        exc_info=True,
                    )
                else:
                    logger.debug(
                        "UTMOS forward failed for %s",
                        req.seed_tts_utterance_id,
                        exc_info=True,
                    )
                utmos_failed += 1

        try:
            hyp = _transcribe_f32_16k(wav_16k, row_lang)
        except Exception as e:
            logger.exception("Seed-TTS ASR failed for %s", req.seed_tts_utterance_id)
            asr_failed += 1
            if include_per_item:
                items.append(
                    {
                        "utterance_id": req.seed_tts_utterance_id,
                        "locale": locale,
                        "error": "asr_exception",
                        "detail": str(e)[:500],
                        "audio_path": audio_path,
                    }
                )
            continue

        if not hyp:
            asr_failed += 1
            if include_per_item:
                items.append(
                    {
                        "utterance_id": req.seed_tts_utterance_id,
                        "locale": locale,
                        "error": "empty_asr",
                        "audio_path": audio_path,
                    }
                )
            continue

        try:
            wer, raw_truth, raw_hypo = process_one_official(hyp, ref, row_lang)
        except Exception as e:
            logger.warning("jiwer/normalize failed for %s: %s", req.seed_tts_utterance_id, e)
            asr_failed += 1
            if include_per_item:
                items.append(
                    {
                        "utterance_id": req.seed_tts_utterance_id,
                        "locale": locale,
                        "error": "wer_compute_failed",
                        "detail": str(e)[:500],
                        "audio_path": audio_path,
                    }
                )
            continue

        errs.append(wer)
        sim_v: float | None = None

        if _eval_submetric_enabled("SEED_TTS_SIM_EVAL", default=False):
            ref_path = getattr(req, "seed_tts_ref_wav_path", "") or ""
            if ref_path and os.path.isfile(ref_path):
                try:
                    ref_wav = _audio_path_to_f32_16k(ref_path)
                    e_ref = _wavlm_mean_embedding_f32_16k(ref_wav)
                    e_hyp = _wavlm_mean_embedding_f32_16k(wav_16k)
                    if e_ref is not None and e_hyp is not None:
                        sim_v = _cosine_similarity_unit_vectors(e_ref, e_hyp)
                        sim_values.append(sim_v)
                except Exception as e:
                    logger.warning(
                        "SIM embedding failed for utterance=%s: %s: %s",
                        req.seed_tts_utterance_id,
                        type(e).__name__,
                        e,
                    )
                    sim_failed += 1
            else:
                sim_skipped_no_ref += 1

        if include_per_item:
            row: dict[str, Any] = {
                "utterance_id": req.seed_tts_utterance_id,
                "locale": locale,
                "wer": wer,
                "reference_raw": raw_truth,
                "asr_raw": raw_hypo,
            }
            if audio_path:
                row["audio_path"] = audio_path
            if sim_v is not None:
                row["sim"] = sim_v
            if utmos_v is not None:
                row["utmos"] = utmos_v
            items.append(row)

    result: dict[str, Any] = {
        "seed_tts_eval_protocol": "seed-tts-eval",
        "seed_tts_session_count": session_count,
        "seed_tts_turn_count": len(input_requests),
        "seed_tts_content_evaluated": len(errs),
        "seed_tts_content_error_mean": statistics.fmean(errs) if errs else None,
        "seed_tts_content_error_median": statistics.median(errs) if errs else None,
        "seed_tts_request_failed": request_failed,
        "seed_tts_no_pcm": no_pcm,
        "seed_tts_asr_failed": asr_failed,
        "seed_tts_empty_audio": empty_audio,
        "seed_tts_content_metric": "wer",
        "seed_tts_sim_evaluated": len(sim_values),
        "seed_tts_sim_mean": statistics.fmean(sim_values) if sim_values else None,
        "seed_tts_sim_median": statistics.median(sim_values) if sim_values else None,
        "seed_tts_sim_failed": sim_failed,
        "seed_tts_sim_skipped_no_ref": sim_skipped_no_ref,
        "seed_tts_utmos_evaluated": len(utmos_values),
        "seed_tts_utmos_mean": statistics.fmean(utmos_values) if utmos_values else None,
        "seed_tts_utmos_median": statistics.median(utmos_values) if utmos_values else None,
        "seed_tts_utmos_failed": utmos_failed,
        "seed_tts_saved_audio": saved_audio,
        "seed_tts_save_audio_failed": save_audio_failed,
    }
    if save_audio_dir is not None:
        result["seed_tts_save_audio_dir"] = str(save_audio_dir)
    if include_per_item:
        result["seed_tts_wer_eval_items"] = items
    return result


def print_seed_tts_wer_summary(metrics: dict[str, Any]) -> None:
    setup = metrics.get("seed_tts_eval_setup_error")
    if setup:
        print("{s:{c}^{n}}".format(s=" Seed-TTS eval (seed-tts-eval protocol) ", n=50, c="="))
        print(setup)
        return

    ev = int(metrics.get("seed_tts_content_evaluated", 0) or 0)
    rf = int(metrics.get("seed_tts_request_failed", 0) or 0)
    npc = int(metrics.get("seed_tts_no_pcm", 0) or 0)
    af = int(metrics.get("seed_tts_asr_failed", 0) or 0)
    sim_ev = int(metrics.get("seed_tts_sim_evaluated", 0) or 0)
    ut_ev = int(metrics.get("seed_tts_utmos_evaluated", 0) or 0)
    if ev == 0 and rf == 0 and npc == 0 and af == 0 and sim_ev == 0 and ut_ev == 0:
        return
    print("{s:{c}^{n}}".format(s=" Seed-TTS eval (seed-tts-eval protocol) ", n=50, c="="))
    print("{:<40} {:<10}".format("Evaluated (WER, lower is better):", ev))
    mean = metrics.get("seed_tts_content_error_mean")
    if mean is not None:
        print("{:<40} {:<10.4f}".format("Mean WER:", float(mean)))
    med = metrics.get("seed_tts_content_error_median")
    if med is not None:
        print("{:<40} {:<10.4f}".format("Median WER:", float(med)))
    print("{:<40} {:<10}".format("Request failed:", metrics.get("seed_tts_request_failed", 0)))
    print("{:<40} {:<10}".format("No PCM captured:", metrics.get("seed_tts_no_pcm", 0)))
    print("{:<40} {:<10}".format("ASR / WER failed:", metrics.get("seed_tts_asr_failed", 0)))
    save_dir = metrics.get("seed_tts_save_audio_dir")
    if save_dir:
        print("{:<40} {:<10}".format("Saved eval WAVs:", metrics.get("seed_tts_saved_audio", 0)))
        print("{:<40} {}".format("Saved eval WAV dir:", save_dir))
        failed = int(metrics.get("seed_tts_save_audio_failed", 0) or 0)
        if failed:
            print("{:<40} {:<10}".format("Save eval WAV errors:", failed))
    if sim_ev or metrics.get("seed_tts_sim_skipped_no_ref") or metrics.get("seed_tts_sim_failed"):
        print("{:<40} {:<10}".format("SIM evaluated (higher ~ closer):", sim_ev))
        sm = metrics.get("seed_tts_sim_mean")
        if sm is not None:
            print("{:<40} {:<10.4f}".format("Mean SIM:", float(sm)))
        s_med = metrics.get("seed_tts_sim_median")
        if s_med is not None:
            print("{:<40} {:<10.4f}".format("Median SIM:", float(s_med)))
        print("{:<40} {:<10}".format("SIM skipped (no ref path):", metrics.get("seed_tts_sim_skipped_no_ref", 0)))
        print("{:<40} {:<10}".format("SIM embedding errors:", metrics.get("seed_tts_sim_failed", 0)))
    if ut_ev or metrics.get("seed_tts_utmos_failed"):
        print("{:<40} {:<10}".format("UTMOS evaluated (JIT MOS, higher better):", ut_ev))
        um = metrics.get("seed_tts_utmos_mean")
        if um is not None:
            print("{:<40} {:<10.4f}".format("Mean UTMOS:", float(um)))
        u_med = metrics.get("seed_tts_utmos_median")
        if u_med is not None:
            print("{:<40} {:<10.4f}".format("Median UTMOS:", float(u_med)))
        print("{:<40} {:<10}".format("UTMOS errors:", metrics.get("seed_tts_utmos_failed", 0)))
    print("=" * 50)
