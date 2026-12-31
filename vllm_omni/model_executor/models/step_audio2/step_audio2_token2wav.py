# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import io
import math
import os
import threading
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnxruntime
import s3tokenizer
import torch
import torch.nn as nn
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from hyperpyyaml import load_hyperpyyaml

try:
    from torch.nn.utils.parametrizations import weight_norm
except ImportError:
    from torch.nn.utils import weight_norm

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import WeightsMapper
from vllm.multimodal.audio import AudioResampler
from vllm.multimodal.media.audio import load_audio
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.models.cosyvoice3.code2wav_core.hifigan import HiFTGenerator
from vllm_omni.model_executor.models.cosyvoice3.utils import mel_spectrogram
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.step_audio2.step_audio2_constants import (
    DEFAULT_STREAM_CONFIG,
    DEFAULT_TOKEN2WAV_CONFIG,
    STEP_AUDIO2_DEFAULT_PROMPT_WAV,
    STREAM_SOURCE_CACHE_LEN,
)

logger = init_logger(__name__)


def _prepare_s3_quantize_graph_runtime() -> None:
    """Select graph-capturable ACLNN kernels before S3 quantize capture.

    Mirrors ``prepare_code2wav_graph_runtime`` (minicpmo_4_5_code2wav) and
    ``_prepare_moss_codec_graph_runtime``: the NPU platform keeps
    ``allow_internal_format`` on for quantized LLM kernels, but NPUGraph
    capture of the conv kernels requires it off, plus ``jit_compile=False``.
    Configure it right here, only when capture is actually enabled, so
    this path never relies on another stage having done it.
    """
    if os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
        raise RuntimeError(
            "S3 quantize NPUGraph capture is incompatible with "
            "ASCEND_LAUNCH_BLOCKING=1; unset it or set it to 0 before startup."
        )
    npu = torch.npu
    npu.config.allow_internal_format = False
    npu.set_compile_mode(jit_compile=False)
    logger.info("Configured S3 quantize NPUGraph runtime (allow_internal_format=False, jit_compile=False)")


# Long-audio boundary of s3tokenizer's quantize() (max_frames = 3000 in
# s3tokenizer/model.py). The short-audio path below must stay on the same side
# of that boundary as the library call, so this constant mirrors it; if the
# library changes its value, change this one with it.
_S3_MAX_FRAMES = 3000


def _h2d_async(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Staging-copy to pinned memory, then async H2D.

    A plain ``.to(device)`` on pageable memory is a synchronous copy: the host
    blocks until every kernel already queued on the stream finishes, which
    costs ~100ms per call when setup runs behind a c8 decode backlog. The
    pinned staging copy is pure host work; the device copy overlaps with
    whatever is already executing on the stream.
    """
    pinned = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    pinned.copy_(t)
    return pinned.to(device, non_blocking=True)


def _get_left_context_size(info: dict[str, Any]) -> Any | None:
    """Return the async-chunk marker from a nested metadata payload."""
    meta = info.get("meta")
    if not isinstance(meta, dict):
        return None
    return meta.get("left_context_size")


def fade_in_out(
    fade_in_mel: torch.Tensor,
    fade_out_mel: torch.Tensor,
    window: torch.Tensor,
) -> torch.Tensor:
    """Cross-fade two overlapping waveform segments using a Hamming window.

    The window is split in half: the first half ramps *up* (fade-in) and
    the second half ramps *down* (fade-out).  The overlap region of
    ``fade_in_mel`` is blended with the tail of ``fade_out_mel``.
    """
    mel_overlap_len = int(window.shape[0] / 2)
    fade_in_mel = fade_in_mel.clone()
    fade_in_mel[..., :mel_overlap_len] = (
        fade_in_mel[..., :mel_overlap_len] * window[:mel_overlap_len]
        + fade_out_mel[..., -mel_overlap_len:] * window[mel_overlap_len:]
    )
    return fade_in_mel


@dataclass
class _StreamState:
    """Per-request streaming state for concurrent Token2Wav sessions."""

    setup_done: bool = False
    stream_cache: dict | None = None
    hift_cache_dict: dict = field(default_factory=dict)
    finished: bool = False


class _ConvRNNF0Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = []
        for in_channels in [80, 512, 512, 512, 512]:
            layers.extend([weight_norm(nn.Conv1d(in_channels, 512, 3, padding=1)), nn.ELU()])
        self.condnet = nn.Sequential(*layers)
        self.classifier = nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.condnet(x).transpose(1, 2)).squeeze(-1).abs()


def drop_upstream_chunk_att_buffers(flow: nn.Module) -> int:
    """Drop upstream cosyvoice2's unused chunk-streaming ``att_cache_buffer`` tensors (~2.1 GiB); returns bytes freed.

    Only ``flow.setup_cache`` / ``flow.inference_chunk`` read them, and then
    fail instead of computing on a stand-in.
    """
    released = 0
    decoder = getattr(flow, "decoder", None)
    for module in (decoder, getattr(decoder, "estimator", None)):
        buffer = module._buffers.get("att_cache_buffer") if isinstance(module, nn.Module) else None
        if isinstance(buffer, torch.Tensor):
            released += buffer.numel() * buffer.element_size()
            del module._buffers["att_cache_buffer"]
    return released


def _build_hift() -> HiFTGenerator:
    return HiFTGenerator(
        sampling_rate=24000,
        upsample_rates=[8, 5, 3],
        upsample_kernel_sizes=[16, 11, 7],
        source_resblock_kernel_sizes=[7, 7, 11],
        source_resblock_dilation_sizes=[[1, 3, 5]] * 3,
        f0_predictor=_ConvRNNF0Predictor(),
    )


def _parse_bool_env(name: str) -> bool | None:
    """Parse an optional boolean environment variable (``1/true/yes/on`` vs ``0/false/no/off``)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {name}={raw!r}")


class _TrtDiTEstimatorAdapter(nn.Module):
    """Drop-in wrapper around CosyVoice2's DiT estimator backed by ``TrtDiTStepper``.

    Intercepts both ``forward_chunk`` (streaming) and ``forward`` (non-streaming)
    without patching the pip-installed ``cosyvoice2`` package. Falls back to the
    underlying torch estimator if an input exceeds the compiled TRT profile or
    carries a non-trivial padding mask.
    """

    def __init__(self, torch_estimator: nn.Module, trt_stepper: Any):
        super().__init__()
        self._torch_estimator = torch_estimator
        self._trt_stepper = trt_stepper
        self._fallback_warned = False
        self._cached_mask: torch.Tensor | None = None
        self._cached_mask_version: int = -1
        self._cached_mask_valid: bool = False

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._torch_estimator, name)

    def _within_profile(self, batch: int, chunk: int, cache_frames: int) -> bool:
        return (
            batch <= self._trt_stepper.max_batch
            and chunk <= self._trt_stepper.max_len
            and cache_frames <= self._trt_stepper.max_cache_len
        )

    def _warn_fallback_once(self, reason: str) -> None:
        if not self._fallback_warned:
            self._fallback_warned = True
            logger.warning("Step-Audio2 DiT TRT falling back to PyTorch estimator: %s", reason)

    def forward_chunk(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        cnn_cache: torch.Tensor | None = None,
        att_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = int(x.shape[0])
        chunk = int(x.shape[2])
        cache_frames = int(att_cache.shape[3]) if att_cache is not None else 0
        if not self._within_profile(batch, chunk, cache_frames):
            self._warn_fallback_once(
                f"forward_chunk shape (batch={batch}, chunk={chunk}, cache={cache_frames}) exceeds TRT profile"
            )
            return self._torch_estimator.forward_chunk(
                x=x,
                mu=mu,
                t=t,
                spks=spks,
                cond=cond,
                cnn_cache=cnn_cache,
                att_cache=att_cache,
            )
        out, new_cnn, new_att = self._trt_stepper.step(
            x=x,
            mu=mu,
            t=t,
            spks=spks,
            cond=cond,
            cnn_cache=cnn_cache,
            att_cache=att_cache,
        )
        return out.to(mu.dtype), new_cnn, new_att

    def reset_mask_cache(self) -> None:
        self._cached_mask = None
        self._cached_mask_version = -1
        self._cached_mask_valid = False

    def _mask_all_valid(self, mask: torch.Tensor) -> bool:
        if mask.is_inference():
            if mask is not self._cached_mask:
                self._cached_mask = mask
                self._cached_mask_version = -1
                self._cached_mask_valid = bool(mask.min().item() > 0)
            return self._cached_mask_valid

        mask_version = int(getattr(mask, "_version", -1))
        if mask is not self._cached_mask or mask_version != self._cached_mask_version:
            self._cached_mask = mask
            self._cached_mask_version = mask_version
            self._cached_mask_valid = bool(mask.min().item() > 0)
        return self._cached_mask_valid

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        mu: torch.Tensor,
        t: torch.Tensor,
        spks: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = int(x.shape[0])
        chunk = int(x.shape[2])
        can_use_trt = spks is not None and cond is not None and self._within_profile(batch, chunk, 0)
        if can_use_trt and mask is not None:
            can_use_trt = self._mask_all_valid(mask)
        if not can_use_trt:
            self._warn_fallback_once(
                f"forward shape (batch={batch}, chunk={chunk}) or mask incompatible with TRT profile"
            )
            return self._torch_estimator.forward(x, mask, mu, t, spks=spks, cond=cond)
        out, _, _ = self._trt_stepper.step(
            x=x,
            mu=mu,
            t=t,
            spks=spks,
            cond=cond,
            cnn_cache=None,
            att_cache=None,
        )
        return out.to(mu.dtype)


class StepAudio2Token2WavCore(nn.Module):
    """Core Token2Wav model - handles token to waveform conversion"""

    _hift_file: str = "hift.pt"

    def __init__(
        self,
        model_path: str,
        float16: bool = False,
        device: str = "cuda",
        n_timesteps: int = DEFAULT_TOKEN2WAV_CONFIG.n_timesteps,
        drop_upstream_chunk_att_buffers: bool = False,
        original_hift: bool = False,
    ):
        super().__init__()
        self._hift_file = "hift_original.pt" if original_hift else "hift.pt"
        self.model_path = model_path
        # A backend that never runs ``flow.setup_cache`` / ``flow.inference_chunk``
        # (MiniCPM-o's ``BatchedToken2Wav``) can drop their 2.1 GiB of buffers.
        self._drop_chunk_att_buffers = bool(drop_upstream_chunk_att_buffers)
        self.float16 = float16
        self.device = torch.device(device)
        self.n_timesteps = n_timesteps

        self._models_loaded = False
        self._audio_tokenizer = None
        self._spk_model = None
        self._flow = None
        self._hift = None
        self._trt_dit_config: dict[str, Any] | None = None
        self._trt_dit_stepper: Any = None
        # Private stream for the campplus forward (see _forward_spk_embedding).
        self._spk_stream = None
        self._spk_event = None
        # S3 quantize graph state (see _quantize_s3_graph): declared up front
        # so concurrent first calls share one lock/dict instead of each
        # creating their own outside any lock.
        self._s3_graphs: dict = {}
        self._s3_failed: set = set()
        self._s3_graph_lock = threading.Lock()
        self._s3_graph_done = None
        self._s3_cuda_graph: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None
        # Replay/eager counters, logged on capture and at milestones so a
        # benchmark log shows the realized replay rate per run.
        self._s3_replay_calls = 0
        self._s3_eager_calls = 0

        self.cache = {}

        # Streaming state (constants from centralised config)
        self.mel_cache_len = DEFAULT_STREAM_CONFIG.mel_cache_len
        self.source_cache_len = STREAM_SOURCE_CACHE_LEN
        self.speech_window: torch.Tensor | None = None  # created lazily on device

        # On Ascend the talker worker never routes through
        # ``NPUOmniPlatform.set_device``, so gate on ``current_omni_platform``
        # and apply the Token2Wav NPU patch here (idempotent) before
        # ``_ensure_models_loaded`` runs. Covers every
        # construction site (Step-Audio2 wrapper + MiniCPM-o facade): patched
        # ``_ensure_models_loaded`` replaces HiFT's failing linear downsample,
        # while patched ``forward`` expands CosyVoice DiT masks and forces
        # MATH SDPA (avoids FA 161001).
        from vllm_omni.platforms import current_omni_platform

        if current_omni_platform.is_npu():
            from vllm_omni.platforms.npu.models.step_audio2_token2wav import (
                apply_step_audio2_token2wav_npu_patch,
            )

            apply_step_audio2_token2wav_npu_patch()

    def _ensure_models_loaded(self):
        """Lazy load models on first use"""
        if self._models_loaded:
            return

        from vllm.logger import init_logger

        logger = init_logger(__name__)
        logger.info(f"Loading Token2Wav models from: {self.model_path}")

        self._audio_tokenizer = (
            s3tokenizer.load_model(f"{self.model_path}/speech_tokenizer_v2_25hz.onnx").to(self.device).eval()
        )
        # Cache the rotary table on device: AudioEncoderV2.forward does
        # ``self.freqs_cis.to(x.device)`` on every call — a pageable (synchronous)
        # H2D that blocks the host behind queued decode work. With the table
        # already on device that ``.to`` is a no-op.
        _enc = getattr(self._audio_tokenizer, "encoder", None)
        if _enc is not None and isinstance(getattr(_enc, "freqs_cis", None), torch.Tensor):
            _enc.freqs_cis = _enc.freqs_cis.to(self.device)

        with open(f"{self.model_path}/flow.yaml") as f:
            configs = load_hyperpyyaml(f)
        self._flow = configs["flow"]
        if self._drop_chunk_att_buffers:
            # Before ``.to(self.device)``: the buffers never reach the device.
            released = drop_upstream_chunk_att_buffers(self._flow)
            logger.info("Dropped the upstream flow chunk attention buffers (%.1f MiB)", released / 2**20)
        if self.float16 and self.device.type == "cuda":
            self._flow.half()
        elif self.float16:
            logger.warning(
                "Token2Wav float16 is only supported on CUDA; keeping Flow in float32 on device %s",
                self.device,
            )
        self._flow.load_state_dict(
            torch.load(f"{self.model_path}/flow.pt", map_location="cpu", weights_only=True), strict=True
        )
        self._flow.to(self.device).eval()
        if getattr(self, "_trt_dit_config", None) is not None:
            self._install_trt_dit_adapter()
        self._hift = _build_hift()

        hift_state_dict = {
            k.replace("generator.", ""): v
            for k, v in torch.load(
                f"{self.model_path}/{self._hift_file}", map_location="cpu", weights_only=True
            ).items()
        }
        self._hift.load_state_dict(hift_state_dict, strict=True)
        self._hift.to(self.device).eval()
        # Fold after loading and device placement so the normalized weight is
        # computed once instead of on every chunk. Folding rewrites
        # ``state_dict`` keys, so reloading the original checkpoint into this
        # instance is unsupported. ``CosyVoice3Code2Wav`` already does this;
        # MiniCPM-o and StepAudio2 reach HiFT through this core.
        folded = self._hift.remove_weight_norm()
        if folded:
            logger.info("Folded %d HiFT weight-norm layers", folded)
        else:
            logger.warning("HiFT generator had no weight-norm layers to fold; check config drift")

        self._models_loaded = True
        logger.info("Token2Wav models loaded successfully")

    @property
    def audio_tokenizer(self):
        """Lazy-loaded audio tokenizer"""
        self._ensure_models_loaded()
        return self._audio_tokenizer

    @property
    def spk_model(self):
        """Lazy-loaded speaker model.

        The CPU onnxruntime fallback is built on first *use*: the device paths
        (:meth:`enable_trt_spk_embedding` / :meth:`enable_device_spk_embedding`)
        install a callable right after the eager facade init, so the temporary
        CPU session is never allocated there (review: eager load + immediate
        replacement wasted one full onnx parse per replica).
        """
        self._ensure_models_loaded()
        if self._spk_model is None:
            option = onnxruntime.SessionOptions()
            option.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
            option.intra_op_num_threads = 1
            self._spk_model = onnxruntime.InferenceSession(
                f"{self.model_path}/campplus.onnx", sess_options=option, providers=["CPUExecutionProvider"]
            )
        return self._spk_model

    @property
    def flow(self):
        """Lazy-loaded flow model"""
        self._ensure_models_loaded()
        return self._flow

    @property
    def hift(self):
        """Lazy-loaded HiFT vocoder"""
        self._ensure_models_loaded()
        return self._hift

    def _forward_spk_embedding(self, spk_feat: torch.Tensor) -> torch.Tensor:
        """Run campplus on ``[T, 80]`` fbank features; returns ``[1, 192]`` on ``self.device``."""
        spk_model = self.spk_model
        if isinstance(spk_model, onnxruntime.InferenceSession):
            return torch.tensor(
                spk_model.run(None, {spk_model.get_inputs()[0].name: spk_feat.unsqueeze(dim=0).cpu().numpy()})[0],
                device=self.device,
            )
        # CampplusTRT / CampplusTorch (any callable taking [T, 80] -> [1, 192]).
        stream = self._spk_stream
        if stream is None or torch.is_grad_enabled():
            return spk_model(spk_feat).to(self.device)
        # Launching the ~50 campplus kernels on the decode stream blocks the
        # host whenever that queue is saturated (~100 ms/request at c8). A
        # private stream lets them run alongside decode; the dependency is
        # attached with an event instead of an implicit host wait.
        #
        # ``out`` is allocated on the private stream but read (and cached) by
        # the caller on the decode stream, so tell the caching allocator about
        # that second consumer -- otherwise the block may be reused while the
        # decode stream still reads it.
        decode_stream = torch.npu.current_stream(self.device)
        with torch.npu.stream(stream):
            out = spk_model(spk_feat)
            out.record_stream(decode_stream)
        self._spk_event = stream.record_event()
        return out.to(self.device)

    def enable_trt_spk_embedding(self, *, cpu_reference: bool = False) -> None:
        """Swap the onnxruntime campplus session for the shared TensorRT engine.

        Reuses the CosyVoice3 CAM++ engine wrapper — MiniCPM-o / Step-Audio2
        ship the same campplus.onnx architecture and I/O contract.

        Deliberately does *not* call ``_ensure_models_loaded()``: callers may
        run inside vLLM's ``set_default_torch_dtype(model_config.dtype)`` block
        (e.g. the standalone wrapper's ``__init__``), and forcing the load
        there would eagerly build s3tokenizer/flow/HiFT under the stage dtype
        instead of on first forward (review).
        """
        from vllm_omni.model_executor.models.cosyvoice3.speaker_embedding_trt import get_campplus_trt

        self._spk_model = get_campplus_trt(
            f"{self.model_path}/campplus.onnx", device=self.device, cpu_reference=cpu_reference
        )

    def _install_trt_dit_adapter(self) -> None:
        """Build (or reuse cached) TRT DiT engine and wrap ``self._flow.decoder.estimator``."""
        cfg = self._trt_dit_config
        if cfg is None or self._flow is None:
            return
        decoder = getattr(self._flow, "decoder", None)
        estimator = getattr(decoder, "estimator", None)
        if estimator is None or isinstance(estimator, _TrtDiTEstimatorAdapter):
            return
        from vllm_omni.model_executor.models.step_audio2.step_audio2_dit_trt import build_dit_trt_stepper

        trt_stepper = build_dit_trt_stepper(
            estimator,
            device=self.device,
            dtype=cfg["dtype"],
            max_batch=cfg["max_batch"],
            max_len=cfg["max_len"],
            max_cache_len=cfg["max_cache_len"],
            cache_dir=cfg["cache_dir"],
        )
        self._trt_dit_stepper = trt_stepper
        decoder.estimator = _TrtDiTEstimatorAdapter(estimator, trt_stepper)
        logger.info(
            "Step-Audio2 Token2Wav: DiT estimator running on TensorRT "
            "(dtype=%s, max_batch=%d, max_len=%d, max_cache_len=%d)",
            cfg["dtype"],
            cfg["max_batch"],
            cfg["max_len"],
            cfg["max_cache_len"],
        )

    def enable_trt_dit(
        self,
        *,
        dtype: torch.dtype = torch.float16,
        max_batch: int = 16,
        max_len: int = 3000,
        max_cache_len: int = 1000,
        cache_dir: str | None = None,
    ) -> None:
        """Enable TensorRT acceleration for the Flow Matching DiT estimator.

        Deliberately stays lazy if models have not been loaded yet so callers
        can invoke it during ``__init__`` without forcing eager model loading.
        """
        if self.device.type != "cuda":
            logger.warning("Step-Audio2 Token2Wav: ignoring enable_trt_dit on non-CUDA device %s", self.device)
            return
        self._trt_dit_config = {
            "dtype": dtype,
            "max_batch": int(max_batch),
            "max_len": int(max_len),
            "max_cache_len": int(max_cache_len),
            "cache_dir": cache_dir,
        }
        if self._models_loaded:
            self._install_trt_dit_adapter()

    def enable_device_spk_embedding(self, *, use_trt: bool = True) -> None:
        """Swap the CPU onnxruntime campplus session for an on-device model.

        CUDA defaults to the shared TensorRT engine. Set ``use_trt=False``
        to use torch without a TensorRT dependency.
        Other devices (e.g. Ascend NPU) use torch CAMPPlus loaded from the same
        campplus.onnx weights — same architecture and I/O contract, no
        per-request ``.cpu().numpy()`` host round-trip.

        Like :meth:`enable_trt_spk_embedding`, this only installs the callable;
        the remaining token2wav modules stay lazy and load on first forward.
        """
        if self.device.type == "cuda" and use_trt:
            self.enable_trt_spk_embedding()
            return
        from vllm_omni.model_executor.models.cosyvoice3.speaker_embedding_torch import get_campplus_torch

        self._spk_model = get_campplus_torch(f"{self.model_path}/campplus.onnx", device=self.device)
        # Run campplus on its own stream so its ~50 kernel launches do not line
        # up behind the decode backlog (see _forward_spk_embedding).
        npu_mod = getattr(torch, "npu", None)
        try:
            if npu_mod is not None and npu_mod.is_available():
                self._spk_stream = npu_mod.Stream(device=self.device)
        except Exception:
            self._spk_stream = None

    # Per-shape NPU graphs for the S3 quantize forward (short-audio path),
    # capped: keep default small (2) for memory-sensitive callers and let
    # callers that warm bucketed reference graphs raise ``_max_s3_graphs``.
    _MAX_S3_GRAPHS = 2

    @staticmethod
    def _s3_encode_graphable(tok, mels: torch.Tensor, mels_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run S3 AudioEncoderV2 + quantizer without host-syncing ``lengths.max().item()``."""
        enc = tok.encoder
        if type(enc).__name__ != "AudioEncoderV2":
            h, code_len = enc(mels, mels_lens)
            return tok.quantizer.encode(h), code_len
        from s3tokenizer.utils import make_non_pad_mask, mask_to_bias

        x_len = mels_lens
        mask = make_non_pad_mask(x_len, max_len=int(mels.size(2))).unsqueeze(1)
        x = torch.nn.functional.gelu(enc.conv1(mels * mask))
        x_len = (x_len + 2 - 1 * (3 - 1) - 1) // enc.stride + 1
        mask = make_non_pad_mask(x_len, max_len=int(x.size(2))).unsqueeze(1)
        x = torch.nn.functional.gelu(enc.conv2(x * mask))
        x_len = (x_len + 2 - 1 * (3 - 1) - 1) // 2 + 1
        mask = make_non_pad_mask(x_len, max_len=int(x.size(2))).unsqueeze(1)
        x = x.permute(0, 2, 1)
        freqs_cis = enc.freqs_cis
        mask_pad = mask.transpose(1, 2)
        mask = mask_to_bias(mask, x.dtype)
        for block in enc.blocks:
            x = block(x, mask.unsqueeze(1), mask_pad, freqs_cis[: x.size(1)])
        return tok.quantizer.encode(x), x_len

    @torch.inference_mode()
    def _quantize_s3_graph(self, mels: torch.Tensor, mels_lens: torch.Tensor):
        """S3 quantize (short audio, device tensors) with an NPU graph.

        Equivalent to ``encoder + quantizer.encode`` (the library else-branch),
        but replays a captured graph: eager is ~13ms on NPU while the output
        is input-length invariant (61..249 frames all ~11ms) — launch-bound.
        Graph replay is ~6ms with bit-identical tokens.  Eager fallback
        off-NPU / on capture failure / bucket overflow.
        """
        if self._s3_cuda_graph is not None:
            return self._s3_cuda_graph(mels, mels_lens)
        tok = self.audio_tokenizer
        orig_batch = int(mels.shape[0])
        frames = int(mels.shape[2])
        graph_batch = (
            1 << (orig_batch - 1).bit_length() if self.device.type == "npu" and 1 < orig_batch <= 8 else orig_batch
        )
        key: int | tuple[int, int] = frames if graph_batch == 1 else (graph_batch, frames)
        with self._s3_graph_lock:
            entry = self._s3_graphs.get(key)
            if entry is None:
                max_s3 = getattr(self, "_max_s3_graphs", self._MAX_S3_GRAPHS)
                if self.device.type != "npu" or key in self._s3_failed or len(self._s3_graphs) >= max_s3:
                    # Eager on freshly allocated tensors: no shared static
                    # buffers are touched, so no event chaining is needed
                    # (chaining here would re-serialize replicas for nothing).
                    self._s3_eager_calls += 1
                    h, code_len = tok.encoder(mels, mels_lens)
                    code = tok.quantizer.encode(h)
                    return code, code_len
                # Events only exist on NPU; on other devices the lock alone
                # is enough (single stream per process).
                # Capture needs graph-capturable ACLNN kernels; self-configure
                # here instead of relying on the Code2Wav stage having done it.
                _prepare_s3_quantize_graph_runtime()
                stream = torch.npu.current_stream(self.device) if self.device.type == "npu" else None
                if stream is not None and self._s3_graph_done is not None:
                    stream.wait_event(self._s3_graph_done)
                try:
                    enc = tok.encoder
                    # freqs_cis ships as a CPU buffer and the forward does
                    # ``self.freqs_cis.to(x.device)`` every call — that H2D copy
                    # blocks graph capture, so hoist it once.
                    if enc.freqs_cis.device != self.device:
                        enc.freqs_cis = enc.freqs_cis.to(self.device)
                    # The captured graph owns its inputs, so they cannot alias
                    # the caller's per-request tensors.
                    if graph_batch > orig_batch:
                        pad = graph_batch - orig_batch
                        static_mels = torch.cat((mels, mels[:1].expand(pad, -1, -1)), dim=0).contiguous()
                        static_lens = torch.cat((mels_lens, mels_lens[:1].expand(pad)), dim=0).contiguous()
                    else:
                        static_mels = mels.clone()
                        static_lens = mels_lens.clone()
                    for _ in range(2):
                        self._s3_encode_graphable(tok, static_mels, static_lens)
                    torch.npu.synchronize()
                    pool = getattr(self, "_s3_graph_pool", None)
                    if pool is None and hasattr(torch.npu, "graph_pool_handle"):
                        pool = self._s3_graph_pool = torch.npu.graph_pool_handle()
                    graph = torch.npu.NPUGraph()
                    graph_kwargs = {"pool": pool} if pool is not None else {}
                    with torch.npu.graph(graph, **graph_kwargs):
                        static_code, code_len = self._s3_encode_graphable(tok, static_mels, static_lens)
                    torch.npu.synchronize()
                    entry = (graph, static_mels, static_lens, static_code, code_len)
                    # Captured kernels are recorded, not executed, so
                    # static_code and code_len still hold uninitialized
                    # pool memory here (the warmup results above went to
                    # temporary tensors). Replay once so this request
                    # gets the same real result the replay path produces.
                    # The entry is published only after the replay+clone
                    # succeeded: a failed first replay must not leave the
                    # bucket registered, or later same-length requests
                    # would replay a broken graph instead of falling back.
                    graph.replay()
                    code = static_code[:orig_batch].clone()
                    code_len = entry[4][:orig_batch].clone()
                    self._s3_graphs[key] = entry
                    self._s3_replay_calls += 1
                    self._s3_graph_done = stream.record_event() if stream is not None else None
                    logger.info(
                        "S3 quantize graph captured for batch=%d frames=%d (replays so far: %d, eager calls: %d)",
                        graph_batch,
                        frames,
                        self._s3_replay_calls,
                        self._s3_eager_calls,
                    )
                    return code, code_len
                except Exception as exc:  # noqa: BLE001
                    self._s3_failed.add(key)
                    logger.warning(
                        "S3 quantize graph capture failed for batch=%d frames=%d (%s); "
                        "falling back to eager for this bucket",
                        graph_batch,
                        frames,
                        exc,
                    )
                    h, code_len = tok.encoder(mels, mels_lens)
                    code = tok.quantizer.encode(h)
                    return code, code_len
            stream = torch.npu.current_stream(self.device) if self.device.type == "npu" else None
            if stream is not None and self._s3_graph_done is not None:
                stream.wait_event(self._s3_graph_done)
            graph, static_mels, static_lens, static_code, static_len = entry
            static_mels[:orig_batch].copy_(mels)
            static_lens[:orig_batch].copy_(mels_lens)
            if graph_batch > orig_batch:
                static_mels[orig_batch:].copy_(mels[:1])
                static_lens[orig_batch:].copy_(mels_lens[:1])
            graph.replay()
            code = static_code[:orig_batch].clone()
            code_len = static_len[:orig_batch].clone()
            self._s3_graph_done = stream.record_event() if stream is not None else None
            self._s3_replay_calls += 1
            if self._s3_replay_calls in (1, 10, 100, 1000):
                logger.info(
                    "S3 quantize graph replay #%d (eager calls so far: %d)",
                    self._s3_replay_calls,
                    self._s3_eager_calls,
                )
            return code, code_len

    @staticmethod
    def _prepare_prompt_cpu(prompt_wav: str):
        """Extract reference features without accessing the accelerator."""
        audio_np_raw, sample_rate = load_audio(prompt_wav, sr=None, mono=True)
        sample_rate = int(sample_rate)

        # 16 kHz branch: s3tokenizer + speaker embedding
        audio_16k = AudioResampler(target_sr=16000).resample(audio_np_raw.astype(np.float32), orig_sr=sample_rate)
        audio = torch.from_numpy(audio_16k)
        mels = s3tokenizer.log_mel_spectrogram(audio)
        mels, mels_lens = s3tokenizer.padding([mels])
        spk_feat = kaldi.fbank(audio.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
        spk_feat = spk_feat - spk_feat.mean(dim=0, keepdim=True)
        # 24 kHz branch: mel spectrogram for flow model conditioning
        # Must resample from the ORIGINAL audio, not the 16 kHz version.
        audio_24k = AudioResampler(target_sr=24000).resample(audio_np_raw.astype(np.float32), orig_sr=sample_rate)
        audio_24k_t = torch.from_numpy(audio_24k).unsqueeze(0)  # [1, T]
        prompt_mel = (
            mel_spectrogram(
                audio_24k_t,
                n_fft=1920,
                num_mels=80,
                sampling_rate=24000,
                hop_size=480,
                win_size=1920,
                fmin=0,
                fmax=8000,
                center=False,
            )
            .transpose(1, 2)
            .squeeze(0)
        )  # [T, num_mels]
        return mels, mels_lens, spk_feat, prompt_mel

    def _prepare_prompt(self, prompt_wav: str, *, cpu_features=None):
        """Prepare prompt audio for conditioning"""
        if cpu_features is None:
            audio_np_raw, sample_rate = load_audio(prompt_wav, sr=None, mono=True)
            sample_rate = int(sample_rate)

            # 16 kHz branch: s3tokenizer + speaker embedding
            audio_16k = AudioResampler(target_sr=16000).resample(audio_np_raw.astype(np.float32), orig_sr=sample_rate)
            audio = torch.from_numpy(audio_16k)
            mels = s3tokenizer.log_mel_spectrogram(audio)
            mels, mels_lens = s3tokenizer.padding([mels])
        else:
            mels, mels_lens, spk_feat, prompt_mel = cpu_features
        mels_d = _h2d_async(mels, self.device)
        mels_lens_d = _h2d_async(mels_lens, self.device)
        if mels.shape[-1] > _S3_MAX_FRAMES:
            # Long audio (>30 s) keeps the library call: it routes to the
            # sliding-window mixed-batch path.
            prompt_speech_tokens, prompt_speech_tokens_lens = self.audio_tokenizer.quantize(mels_d, mels_lens_d)
        else:
            # Short audio: NPU graph replay of the library's else-branch
            # (encoder + quantizer.encode). The device-side
            # `mel_len > max_frames` check is skipped — its `.any()` forces an
            # implicit D2H sync; the frame count is static on host
            # (mels.shape[-1]), so the branch decision needs no sync.
            prompt_speech_tokens, prompt_speech_tokens_lens = self._quantize_s3_graph(mels_d, mels_lens_d)

        if cpu_features is None:
            spk_feat = kaldi.fbank(audio.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
            spk_feat = spk_feat - spk_feat.mean(dim=0, keepdim=True)
        spk_emb = self._forward_spk_embedding(spk_feat)
        if self._spk_event is not None:
            # Device-side join for the private campplus stream (never blocks the
            # host); it lands here so the host-side 24 kHz mel work overlaps.
            torch.npu.current_stream(self.device).wait_event(self._spk_event)
            self._spk_event = None

        if cpu_features is None:
            # 24 kHz branch: mel spectrogram for flow model conditioning
            # Must resample from the ORIGINAL audio, not the 16 kHz version.
            audio_24k = AudioResampler(target_sr=24000).resample(audio_np_raw.astype(np.float32), orig_sr=sample_rate)
            audio_24k_t = torch.from_numpy(audio_24k).unsqueeze(0)  # [1, T]
            prompt_mel = (
                mel_spectrogram(
                    audio_24k_t,
                    n_fft=1920,
                    num_mels=80,
                    sampling_rate=24000,
                    hop_size=480,
                    win_size=1920,
                    fmin=0,
                    fmax=8000,
                    center=False,
                )
                .transpose(1, 2)
                .squeeze(0)
            )  # [T, num_mels]
        prompt_mels = _h2d_async(prompt_mel.unsqueeze(0), self.device)
        # Build on host then async-copy: torch.tensor(..., device=...) is itself
        # a synchronous H2D that blocks behind queued decode work.
        prompt_mels_lens = _h2d_async(torch.tensor([prompt_mel.shape[0]], dtype=torch.int32), self.device)
        prompt_mels = torch.nn.functional.pad(
            prompt_mels,
            (0, 0, 0, prompt_speech_tokens.shape[1] * self.flow.up_rate - prompt_mels.shape[1]),
            mode="replicate",
        )

        return prompt_speech_tokens, prompt_speech_tokens_lens, spk_emb, prompt_mels, prompt_mels_lens

    def _flow_autocast(self):
        """Return the autocast context for Flow/DiT execution.

        Only CUDA enables FP16 autocast; FP32 mode explicitly disables autocast
        so an outer caller's autocast block cannot leak into Flow, while
        non-CUDA devices use a no-op context.
        """
        if self.device.type != "cuda":
            return nullcontext()
        if not self.float16:
            return torch.amp.autocast("cuda", enabled=False)
        return torch.amp.autocast("cuda", dtype=torch.float16)

    def forward(
        self, generated_speech_tokens: list, prompt_wav: str, return_bytes: bool = True
    ) -> torch.Tensor | bytes:
        """
        Convert audio tokens to waveform

        Args:
            generated_speech_tokens: List of audio token IDs (0-6560)
            prompt_wav: Path to prompt wav file for speaker conditioning
            return_bytes: If True, return WAV bytes; else return tensor

        Returns:
            Audio waveform as bytes or tensor
        """
        if prompt_wav not in self.cache:
            self.cache[prompt_wav] = self._prepare_prompt(prompt_wav)
        prompt_speech_tokens, prompt_speech_tokens_lens, spk_emb, prompt_mels, prompt_mels_lens = self.cache[prompt_wav]

        generated_speech_tokens = torch.tensor([generated_speech_tokens], dtype=torch.int32, device=self.device)
        generated_speech_tokens_lens = torch.tensor(
            [generated_speech_tokens.shape[1]], dtype=torch.int32, device=self.device
        )

        with self._flow_autocast():
            try:
                mel = self.flow.inference(
                    generated_speech_tokens,
                    generated_speech_tokens_lens,
                    prompt_speech_tokens,
                    prompt_speech_tokens_lens,
                    prompt_mels,
                    prompt_mels_lens,
                    spk_emb,
                    self.n_timesteps,
                )
            finally:
                estimator = getattr(getattr(self.flow, "decoder", None), "estimator", None)
                if isinstance(estimator, _TrtDiTEstimatorAdapter):
                    estimator.reset_mask_cache()

        wav, _ = self.hift.inference(speech_feat=mel.float())

        if return_bytes:
            output = io.BytesIO()
            torchaudio.save(output, wav.cpu(), sample_rate=DEFAULT_TOKEN2WAV_CONFIG.sample_rate, format="wav")
            return output.getvalue()
        else:
            return wav

    # ------------------------------------------------------------------
    # Per-request streaming (does NOT mutate self – uses external state)
    # ------------------------------------------------------------------

    def setup_stream_for(self, prompt_wav: str, state: _StreamState) -> None:
        """Initialise flow + HiFT caches into *state* (no self mutation)."""
        if prompt_wav not in self.cache:
            self.cache[prompt_wav] = self._prepare_prompt(prompt_wav)
        prompt_speech_tokens, _, spk_emb, prompt_mels, _ = self.cache[prompt_wav]

        if self.speech_window is None or self.speech_window.device != self.device:
            self.speech_window = torch.from_numpy(np.hamming(2 * self.source_cache_len)).to(
                device=self.device, dtype=torch.float32
            )

        pre_lookahead = DEFAULT_STREAM_CONFIG.pre_lookahead_len
        with self._flow_autocast():
            stream_cache = self.flow.setup_cache(
                torch.cat(
                    [prompt_speech_tokens, prompt_speech_tokens[:, :pre_lookahead]],
                    dim=1,
                ),
                prompt_mels,
                spk_emb,
                n_timesteps=self.n_timesteps,
            )
        state.stream_cache = self._clone_estimator_caches(stream_cache)
        state.hift_cache_dict = {
            "mel": torch.zeros(1, prompt_mels.shape[2], 0, device=self.device),
            "source": torch.zeros(1, 1, 0, device=self.device),
            "speech": torch.zeros(1, 0, device=self.device),
        }
        state.setup_done = True

    def stream_chunk_for(
        self,
        audio_tokens: list[int] | torch.Tensor,
        prompt_wav: str,
        last_chunk: bool,
        state: _StreamState,
    ) -> torch.Tensor:
        """Process one chunk using *state* (no self mutation except speech_window)."""
        if state.stream_cache is None:
            raise ValueError("stream_cache not initialised – call setup_stream_for() first")

        if prompt_wav not in self.cache:
            self.cache[prompt_wav] = self._prepare_prompt(prompt_wav)
        _, _, spk_emb, prompt_mels, _ = self.cache[prompt_wav]

        if isinstance(audio_tokens, torch.Tensor):
            # Already on device; avoids the D2H->H2D round-trip of rebuilding from a list.
            # clone() so token_tensor never aliases the caller's input_ids: when the ids
            # already arrive int32-on-device the .to() is a no-op and would share storage,
            # so an in-place write inside inference_chunk could corrupt input_ids.
            token_tensor = audio_tokens.reshape(1, -1).to(device=self.device, dtype=torch.int32).clone()
        else:
            token_tensor = torch.tensor([audio_tokens], dtype=torch.int32, device=self.device)

        with self._flow_autocast():
            chunk_mel, stream_cache = self.flow.inference_chunk(
                token=token_tensor,
                spk=spk_emb,
                cache=state.stream_cache,
                last_chunk=last_chunk,
                n_timesteps=self.n_timesteps,
            )
        state.stream_cache = self._clone_estimator_caches(stream_cache)

        # Trim estimator attention cache to avoid unbounded growth
        keep = DEFAULT_STREAM_CONFIG.estimator_cache_keep
        est_att = state.stream_cache.get("estimator_att_cache")
        if est_att is not None and est_att.shape[4] > (prompt_mels.shape[1] + keep):
            state.stream_cache["estimator_att_cache"] = torch.cat(
                [
                    est_att[:, :, :, :, : prompt_mels.shape[1]],
                    est_att[:, :, :, :, -keep:],
                ],
                dim=4,
            )

        # ---- HiFT vocoder with overlap-add ----
        return self._run_hift_chunk(chunk_mel, last_chunk, state)

    def _run_hift_chunk(
        self,
        chunk_mel: torch.Tensor,
        last_chunk: bool,
        state: _StreamState,
    ) -> torch.Tensor:
        """Run HiFT vocoder with overlap-add and update *state*'s HiFT caches."""
        hift_cache_mel = state.hift_cache_dict["mel"]
        hift_cache_source = state.hift_cache_dict["source"]
        hift_cache_speech = state.hift_cache_dict["speech"]

        mel = torch.cat([hift_cache_mel, chunk_mel.float()], dim=2)
        speech, source = self.hift.inference(mel, hift_cache_source)

        if hift_cache_speech.shape[-1] > 0:
            speech = fade_in_out(speech, hift_cache_speech, self.speech_window)

        state.hift_cache_dict = {
            "mel": mel[..., -self.mel_cache_len :].clone().detach(),
            "source": source[:, :, -self.source_cache_len :].clone().detach(),
            "speech": speech[:, -self.source_cache_len :].clone().detach(),
        }

        if not last_chunk:
            speech = speech[:, : -self.source_cache_len]

        return speech.squeeze(0)

    def _solve_batched_cfm_bucket(
        self,
        items: list[dict[str, Any]],
    ) -> None:
        """Run one batched Euler CFM solve across compatible streaming items.

        All items in *items* share the same ``chunk_len`` (``mu.shape[2]``) and
        ``att_cache_len`` so their DiT estimator calls fuse into a single
        ``2 * B`` batch (hitting ``TrtDiTStepper`` when TRT is enabled).
        """
        decoder = self.flow.decoder
        estimator = decoder.estimator
        batch_size = len(items)
        n_timesteps = self.n_timesteps
        cfg_rate = float(getattr(decoder, "inference_cfg_rate", 0.7))

        mu = torch.cat([item["mu"] for item in items], dim=0)
        spks = torch.cat([item["spk"] for item in items], dim=0)
        cond = torch.cat([item["cond"] for item in items], dim=0)
        chunk_len = int(mu.shape[2])
        offset = int(items[0].get("att_len", 0))

        rand_noise = getattr(decoder, "rand_noise", None)
        if rand_noise is not None and rand_noise.shape[2] >= offset + chunk_len:
            x = (
                rand_noise[:, :, offset : offset + chunk_len]
                .to(device=mu.device, dtype=mu.dtype)
                .repeat(batch_size, 1, 1)
            )
        else:
            x = torch.randn_like(mu)

        t_span = torch.linspace(0.0, 1.0, n_timesteps + 1, device=mu.device, dtype=mu.dtype)
        if getattr(decoder, "t_scheduler", "cosine") == "cosine":
            t_span = 1.0 - torch.cos(0.5 * math.pi * t_span)

        mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        spks_in = torch.cat([spks, torch.zeros_like(spks)], dim=0)
        cond_in = torch.cat([cond, torch.zeros_like(cond)], dim=0)

        per_item_new_cnn: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        per_item_new_att: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

        t = t_span[0]
        dt = t_span[1] - t_span[0]
        for step in range(1, len(t_span)):
            step_idx = step - 1
            cnn_slices = [item["est_cnn"][step_idx] for item in items if item["est_cnn"] is not None]
            att_slices = [item["est_att"][step_idx] for item in items if item["est_att"] is not None]

            if len(cnn_slices) == batch_size:
                batched_cnn = torch.cat(
                    [c[:, 0:1] for c in cnn_slices] + [c[:, 1:2] for c in cnn_slices],
                    dim=1,
                )
            else:
                batched_cnn = None

            if len(att_slices) == batch_size:
                batched_att = torch.cat(
                    [a[:, 0:1] for a in att_slices] + [a[:, 1:2] for a in att_slices],
                    dim=1,
                )
            else:
                batched_att = None

            dphi_dt, new_cnn, new_att = estimator.forward_chunk(
                x=torch.cat([x, x], dim=0),
                mu=mu_in,
                t=t.expand(2 * batch_size),
                spks=spks_in,
                cond=cond_in,
                cnn_cache=batched_cnn,
                att_cache=batched_att,
            )
            dphi_dt, cfg_dphi_dt = dphi_dt.chunk(2, dim=0)
            dphi_dt = (1.0 + cfg_rate) * dphi_dt - cfg_rate * cfg_dphi_dt
            x = x + dt * dphi_dt
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

            for i in range(batch_size):
                per_item_new_cnn[i].append(
                    torch.cat([new_cnn[:, i : i + 1], new_cnn[:, batch_size + i : batch_size + i + 1]], dim=1)
                )
                per_item_new_att[i].append(
                    torch.cat([new_att[:, i : i + 1], new_att[:, batch_size + i : batch_size + i + 1]], dim=1)
                )

        for i, item in enumerate(items):
            item["chunk_mel"] = x[i : i + 1]
            item["new_est_cnn"] = torch.stack(per_item_new_cnn[i], dim=0)
            item["new_est_att"] = torch.stack(per_item_new_att[i], dim=0)

    @staticmethod
    def _clone_estimator_caches(cache: dict[str, Any]) -> dict[str, Any]:
        """Clone estimator cache tensors so concurrent streams do not alias decoder buffers."""
        cloned = dict(cache)
        for key in ("estimator_cnn_cache", "estimator_att_cache"):
            val = cloned.get(key)
            if isinstance(val, torch.Tensor):
                cloned[key] = val.clone()
        return cloned

    @staticmethod
    def _can_batch_cfm(estimator: Any, batch_size: int, chunk_len: int, att_len: int) -> bool:
        """Return True only when *estimator* can execute a 2*batch_size CFG batch."""
        if batch_size <= 1:
            return False
        if isinstance(estimator, _TrtDiTEstimatorAdapter):
            return estimator._within_profile(2 * batch_size, chunk_len, att_len)
        cnn_buf = getattr(estimator, "cnn_cache_buffer", None)
        if isinstance(cnn_buf, torch.Tensor) and int(cnn_buf.shape[1]) < 2 * batch_size:
            return False
        att_buf = getattr(estimator, "att_cache_buffer", None)
        if isinstance(att_buf, torch.Tensor) and (
            int(att_buf.shape[1]) < 2 * batch_size or int(att_buf.shape[3]) < att_len + chunk_len
        ):
            return False
        return True

    def stream_chunks_batch_for(
        self,
        batch_items: list[tuple[list[int] | torch.Tensor, str, bool, _StreamState]],
        *,
        use_batched_cfm: bool = True,
    ) -> list[torch.Tensor]:
        """Process multiple concurrent streaming requests in one forward call.

        Compatible requests (matching mel chunk length and estimator attention
        cache length) are grouped into buckets and each bucket is solved via
        ``_solve_batched_cfm_bucket`` (single-item calls skip this path via
        ``stream_chunk_for``).
        """
        if not batch_items:
            return []
        estimator = self.flow.decoder.estimator
        if len(batch_items) == 1 or not use_batched_cfm or not self._can_batch_cfm(estimator, 2, 0, 0):
            return [
                self.stream_chunk_for(tokens, prompt_wav=prompt_wav, last_chunk=last_chunk, state=state)
                for tokens, prompt_wav, last_chunk, state in batch_items
            ]

        prepared: list[dict[str, Any]] = []
        buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}

        with self._flow_autocast():
            for idx, (audio_tokens, prompt_wav, last_chunk, state) in enumerate(batch_items):
                if state.stream_cache is None:
                    raise ValueError("stream_cache not initialised – call setup_stream_for() first")
                if prompt_wav not in self.cache:
                    self.cache[prompt_wav] = self._prepare_prompt(prompt_wav)
                _, _, spk_emb, prompt_mels, _ = self.cache[prompt_wav]

                if isinstance(audio_tokens, torch.Tensor):
                    token_tensor = audio_tokens.reshape(1, -1).to(device=self.device, dtype=torch.int32).clone()
                else:
                    token_tensor = torch.tensor([audio_tokens], dtype=torch.int32, device=self.device)

                cache = state.stream_cache
                spk_proj = self.flow.spk_embed_affine_layer(torch.nn.functional.normalize(spk_emb, dim=1))
                tok_emb = self.flow.input_embedding(token_tensor)
                h, new_conf_cnn, new_conf_att = self.flow.encoder.forward_chunk(
                    xs=tok_emb,
                    last_chunk=last_chunk,
                    cnn_cache=cache["conformer_cnn_cache"],
                    att_cache=cache["conformer_att_cache"],
                )
                h = self.flow.encoder_proj(h)
                mu = h.transpose(1, 2).contiguous()
                cond = torch.zeros_like(mu)

                est_att = cache.get("estimator_att_cache")
                att_len = int(est_att.shape[4]) if est_att is not None else 0
                item = {
                    "idx": idx,
                    "audio_tokens": audio_tokens,
                    "prompt_wav": prompt_wav,
                    "state": state,
                    "last_chunk": last_chunk,
                    "prompt_mels": prompt_mels,
                    "att_len": att_len,
                    "mu": mu,
                    "spk": spk_proj,
                    "cond": cond,
                    "new_conf_cnn": new_conf_cnn,
                    "new_conf_att": new_conf_att,
                    "est_cnn": cache.get("estimator_cnn_cache"),
                    "est_att": est_att,
                }
                prepared.append(item)
                buckets.setdefault((int(mu.shape[2]), att_len), []).append(item)

            estimator = self.flow.decoder.estimator
            batched_items: list[dict[str, Any]] = []
            fallback_items: list[dict[str, Any]] = []
            for (chunk_len, att_len), bucket in buckets.items():
                if self._can_batch_cfm(estimator, len(bucket), chunk_len, att_len):
                    self._solve_batched_cfm_bucket(bucket)
                    batched_items.extend(bucket)
                else:
                    fallback_items.extend(bucket)

        waveforms: list[torch.Tensor | None] = [None] * len(batch_items)
        keep = DEFAULT_STREAM_CONFIG.estimator_cache_keep
        for item in batched_items:
            state = item["state"]
            prompt_mels = item["prompt_mels"]
            est_att = item["new_est_att"]
            if est_att is not None and est_att.shape[4] > (prompt_mels.shape[1] + keep):
                est_att = torch.cat(
                    [
                        est_att[:, :, :, :, : prompt_mels.shape[1]],
                        est_att[:, :, :, :, -keep:],
                    ],
                    dim=4,
                )
            state.stream_cache = {
                "conformer_cnn_cache": item["new_conf_cnn"],
                "conformer_att_cache": item["new_conf_att"],
                "estimator_cnn_cache": item["new_est_cnn"],
                "estimator_att_cache": est_att,
            }
            waveforms[item["idx"]] = self._run_hift_chunk(item["chunk_mel"], item["last_chunk"], state)

        for item in fallback_items:
            waveforms[item["idx"]] = self.stream_chunk_for(
                item["audio_tokens"],
                prompt_wav=item["prompt_wav"],
                last_chunk=item["last_chunk"],
                state=item["state"],
            )

        return [w for w in waveforms if w is not None]

    @staticmethod
    def reset_stream_for(state: _StreamState) -> None:
        """Clear streaming caches for the given state."""
        state.stream_cache = None
        state.hift_cache_dict = {}
        state.setup_done = False
        state.finished = True


class StepAudio2Token2WavForConditionalGeneration(nn.Module, SupportsPP):
    """vLLM-compatible wrapper for Step-Audio2 Token2Wav"""

    requires_request_ids = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.": "token2wav.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config

        from vllm_omni.transformers_utils.repo_utils import hf_api

        model_config = vllm_config.model_config
        model_root = model_config.model
        model_path = getattr(self.config, "token2wav_path", None)
        codec_repo = getattr(self.config, "token2wav_repo", None)
        if codec_repo is not None and not os.path.isdir(model_root):
            model_root = hf_api().snapshot_download(
                model_root,
                revision=getattr(model_config, "revision", None),
                allow_patterns=[
                    "config.json",
                    STEP_AUDIO2_DEFAULT_PROMPT_WAV,
                    f"assets/{STEP_AUDIO2_DEFAULT_PROMPT_WAV}",
                ],
            )
        if model_path is None:
            if codec_repo is not None:
                codec_root = hf_api().snapshot_download(
                    codec_repo,
                    revision=getattr(self.config, "token2wav_revision", None),
                    allow_patterns=["token2wav/*"],
                )
            else:
                if not os.path.isdir(model_root):
                    model_root = hf_api().snapshot_download(model_root)
                codec_root = model_root
            model_path = os.path.join(codec_root, "token2wav")

        device = "cuda"
        if hasattr(vllm_config, "device_config") and vllm_config.device_config:
            device = str(vllm_config.device_config.device)

        from vllm_omni.platforms import current_omni_platform

        is_cuda = device.startswith("cuda") and current_omni_platform.is_cuda()
        is_npu = current_omni_platform.is_npu()

        env_fp16 = _parse_bool_env("STEP_AUDIO2_TOKEN2WAV_FLOAT16")
        if env_fp16 is not None:
            float16 = env_fp16
        elif hasattr(self.config, "token2wav_float16") and self.config.token2wav_float16 is not None:
            float16 = bool(self.config.token2wav_float16)
        else:
            stage_dtype = getattr(vllm_config.model_config, "dtype", None)
            float16 = stage_dtype == torch.float16 and is_cuda

        self.token2wav = StepAudio2Token2WavCore(model_path=model_path, float16=float16, device=device)

        env_trt = _parse_bool_env("STEP_AUDIO2_TOKEN2WAV_TRT")
        use_trt = env_trt if env_trt is not None else bool(getattr(self.config, "token2wav_trt", False))
        if use_trt and is_cuda:
            dtype_name = (
                os.environ.get("STEP_AUDIO2_TOKEN2WAV_TRT_DTYPE")
                or str(getattr(self.config, "token2wav_trt_dtype", "fp16"))
            ).lower()
            trt_dtype = torch.float32 if dtype_name in ("fp32", "float32") else torch.float16
            trt_max_batch = int(
                os.environ.get("STEP_AUDIO2_TOKEN2WAV_TRT_MAX_BATCH")
                or getattr(self.config, "token2wav_trt_max_batch", 16)
            )
            trt_max_len = int(
                os.environ.get("STEP_AUDIO2_TOKEN2WAV_TRT_MAX_LEN")
                or getattr(self.config, "token2wav_trt_max_len", 3000)
            )
            trt_max_cache_len = int(
                os.environ.get("STEP_AUDIO2_TOKEN2WAV_TRT_MAX_CACHE_LEN")
                or getattr(self.config, "token2wav_trt_max_cache_len", 1000)
            )
            trt_cache_dir = os.environ.get("STEP_AUDIO2_TOKEN2WAV_TRT_CACHE_DIR") or getattr(
                self.config, "token2wav_trt_cache_dir", None
            )
            self.token2wav.enable_trt_dit(
                dtype=trt_dtype,
                max_batch=trt_max_batch,
                max_len=trt_max_len,
                max_cache_len=trt_max_cache_len,
                cache_dir=trt_cache_dir,
            )

        env_device_spk = _parse_bool_env("STEP_AUDIO2_TOKEN2WAV_DEVICE_SPK")
        if env_device_spk is not None:
            use_device_spk = env_device_spk
        else:
            default_device_spk = is_npu or (is_cuda and use_trt)
            use_device_spk = bool(getattr(self.config, "token2wav_device_spk", default_device_spk))

        if use_device_spk and is_npu:
            self.token2wav.enable_device_spk_embedding(use_trt=False)
            logger.info("Step-Audio2 Token2Wav: campplus speaker embedding running on NPU (torch)")
        elif use_device_spk and is_cuda:
            env_spk_trt = _parse_bool_env("STEP_AUDIO2_TOKEN2WAV_SPK_TRT")
            want_spk_trt = (
                env_spk_trt if env_spk_trt is not None else bool(getattr(self.config, "token2wav_spk_trt", use_trt))
            )
            if want_spk_trt:
                try:
                    self.token2wav.enable_device_spk_embedding(use_trt=True)
                    logger.info("Step-Audio2 Token2Wav: campplus speaker embedding running on CUDA (TensorRT)")
                except Exception as exc:
                    logger.warning(
                        "Step-Audio2 Token2Wav: TRT speaker embedding unavailable (%s); falling back to CUDA torch",
                        exc,
                    )
                    self.token2wav.enable_device_spk_embedding(use_trt=False)
            else:
                self.token2wav.enable_device_spk_embedding(use_trt=False)
                logger.info("Step-Audio2 Token2Wav: campplus speaker embedding running on CUDA (torch)")

        env_batched_cfm = _parse_bool_env("STEP_AUDIO2_TOKEN2WAV_BATCHED_CFM")
        self._use_batched_cfm = (
            env_batched_cfm
            if env_batched_cfm is not None
            else bool(getattr(self.config, "token2wav_batched_cfm", False))
        )

        self.have_multimodal_outputs = True
        # Required for the runner to pass async_chunk info via
        # runtime_additional_information on every forward step.
        self.enable_update_additional_information = True

        self._stream_states_by_req: dict[str, _StreamState] = {}

        # Resolve default prompt wav path from model directory.
        # Priority: env var > {model_dir}/assets/default_female.wav > bare filename (cwd)
        self._default_prompt_wav = self._resolve_prompt_wav(model_root)

        self.make_empty_intermediate_tensors = lambda: None

    @property
    def _stream_states(self) -> list[_StreamState]:
        """Legacy view of tracked per-request streaming states."""
        return list(self._stream_states_by_req.values())

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        """Release per-request streaming caches for finished or aborted requests."""
        for req_id in finished_req_ids:
            state = self._stream_states_by_req.pop(str(req_id), None)
            if state is not None:
                self.token2wav.reset_stream_for(state)

    @staticmethod
    def _resolve_prompt_wav(model_root: str) -> str:
        """Find the default prompt wav, searching model assets directory."""
        env_val = os.environ.get("STEP_AUDIO2_DEFAULT_PROMPT_WAV")
        if env_val and os.path.exists(env_val):
            return env_val
        # Search common locations: model dir, then bundled assets in this package
        pkg_dir = os.path.dirname(__file__)
        candidates = [
            os.path.join(model_root, "assets", STEP_AUDIO2_DEFAULT_PROMPT_WAV),
            os.path.join(model_root, STEP_AUDIO2_DEFAULT_PROMPT_WAV),
            os.path.join(pkg_dir, "assets", STEP_AUDIO2_DEFAULT_PROMPT_WAV),
            os.path.join(pkg_dir, STEP_AUDIO2_DEFAULT_PROMPT_WAV),
            STEP_AUDIO2_DEFAULT_PROMPT_WAV,
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        # Return the env var (even if not found) or the bare filename as fallback
        return env_val or STEP_AUDIO2_DEFAULT_PROMPT_WAV

    def get_language_model(self) -> torch.nn.Module:
        # Return the wrapper so vLLM interface helpers resolve
        # embed_input_ids() on this adapter instead of the bare core model.
        return self

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        is_multimodal=None,
    ) -> torch.Tensor:
        hidden_size = self.vllm_config.model_config.get_hidden_size()
        return torch.zeros_like(input_ids).reshape(-1, 1).repeat(1, hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        additional: dict | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | bytes:
        """
        Forward pass for Token2Wav

        Args:
            input_ids: Audio token IDs (from stage input processor)
            positions: Position IDs (unused)
            intermediate_tensors: Intermediate tensors (unused)
            inputs_embeds: Input embeddings (unused)
            additional: Additional information dict (deprecated)
            runtime_additional_information: Per-request dicts from the
                async_chunk processor.  Each dict contains ``audio_tokens``
                (list[int]) and ``meta.left_context_size`` as the
                last-chunk marker (0 = non-final, 1 = final).
            **kwargs: Other kwargs

        Returns:
            OmniOutput with waveform tensor
        """
        # ----- async_chunk streaming path -----
        # Only enter when at least one entry carries ``left_context_size``
        # (the field the framework forwards from the async_chunk payload).
        # The runner always passes runtime_additional_information (possibly
        # [{}]), so a bare truthiness check would incorrectly enter this
        # branch in synchronous mode.
        if runtime_additional_information and any(
            _get_left_context_size(info) is not None for info in runtime_additional_information
        ):
            return self._forward_async_chunk(input_ids, runtime_additional_information, **kwargs)

        # ----- profiling / warmup guard -----
        # Profile/warmup passes use all-zero token IDs. Real audio tokens
        # are non-zero, so check sum == 0 rather than a length threshold
        # (short utterances may have fewer than 50 tokens).
        if isinstance(input_ids, torch.Tensor):
            is_profile_mode = input_ids.numel() == 0 or input_ids.sum().item() == 0
        else:
            is_profile_mode = not input_ids if not hasattr(input_ids, "__len__") else len(input_ids) == 0

        if is_profile_mode:
            device = torch.device("cpu")
            if isinstance(inputs_embeds, torch.Tensor) and inputs_embeds.numel() > 0:
                device = inputs_embeds.device
            elif isinstance(input_ids, torch.Tensor) and input_ids.numel() > 0:
                device = input_ids.device

            dummy_audio = torch.zeros(1000, device=device, dtype=torch.float32)
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={"model_outputs": [dummy_audio]},
            )

        # ----- synchronous (full-sequence) path -----
        if isinstance(input_ids, torch.Tensor):
            if input_ids.dim() == 1:
                input_ids_list = input_ids.cpu().tolist()
            else:
                input_ids_list = input_ids[0].cpu().tolist()
        else:
            input_ids_list = input_ids if isinstance(input_ids, list) else [input_ids]

        prompt_wav = self._default_prompt_wav

        if not os.path.exists(prompt_wav):
            raise FileNotFoundError(f"Token2Wav: prompt_wav file not found: {prompt_wav}")

        waveform_tensor = self.token2wav(input_ids_list, prompt_wav=prompt_wav, return_bytes=False)

        if waveform_tensor.dim() == 2 and waveform_tensor.shape[0] == 1:
            waveform_tensor = waveform_tensor.squeeze(0)

        waveform_tensor_cpu = waveform_tensor.detach().cpu().contiguous()

        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": [waveform_tensor_cpu]},
        )

    # ------------------------------------------------------------------
    # Async-chunk streaming forward
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_request_id(
        info: dict[str, Any],
        runner_request_ids: list[Any] | None,
        index: int,
    ) -> str | None:
        if runner_request_ids is not None and index < len(runner_request_ids) and runner_request_ids[index] is not None:
            return str(runner_request_ids[index])
        meta = info.get("meta")
        if isinstance(meta, dict):
            req_id = meta.get("request_id") or meta.get("req_id")
            if req_id is not None:
                return str(req_id[0] if isinstance(req_id, list) else req_id)
        req_id = info.get("request_id") or info.get("req_id")
        if req_id is not None:
            return str(req_id[0] if isinstance(req_id, list) else req_id)
        return None

    @staticmethod
    def _extract_per_request_tokens(
        input_ids: torch.Tensor,
        runtime_additional_information: list[dict[str, Any]],
        active_indices: list[int],
        seq_token_counts: list[int] | None,
    ) -> list[torch.Tensor]:
        """Extract audio token tensors for each active request in batch order."""
        explicit: list[torch.Tensor | None] = []
        for idx in active_indices:
            info = runtime_additional_information[idx]
            codes = info.get("codes")
            tok = codes.get("audio") if isinstance(codes, dict) else None
            if tok is None:
                tok = info.get("audio_tokens")
            if tok is not None:
                explicit.append(tok if isinstance(tok, torch.Tensor) else torch.tensor(tok, dtype=torch.long))
            else:
                explicit.append(None)
        if all(t is not None for t in explicit):
            return [t.flatten() for t in explicit if t is not None]

        if len(active_indices) == 1 and seq_token_counts is None:
            return [input_ids.flatten()]

        if seq_token_counts is not None and len(seq_token_counts) == len(runtime_additional_information):
            flat = input_ids.flatten()
            offsets: list[tuple[int, int]] = []
            cursor = 0
            for count in seq_token_counts:
                c = int(count)
                offsets.append((cursor, cursor + c))
                cursor += c
            return [flat[offsets[idx][0] : offsets[idx][1]] for idx in active_indices]

        if input_ids.dim() == 2 and input_ids.shape[0] == len(runtime_additional_information):
            return [input_ids[idx].flatten() for idx in active_indices]

        raise RuntimeError(
            "Token2Wav async_chunk batch>1 requires per-request token boundaries "
            "(seq_token_counts, 2D input_ids, or codes.audio/audio_tokens in runtime_additional_information)."
        )

    def _forward_async_chunk(
        self,
        input_ids: torch.Tensor,
        runtime_additional_information: list[dict[str, Any]],
        **kwargs: Any,
    ) -> OmniOutput:
        """Handle one async_chunk forward step for 1 or more concurrent requests.

        The end-of-stream flag is encoded as ``left_context_size == 1``
        (the only field the framework transparently forwards from the
        async_chunk payload to ``request.additional_information``).
        """
        active_indices = [
            i for i, info in enumerate(runtime_additional_information) if _get_left_context_size(info) is not None
        ]
        batch_size = len(active_indices)
        if batch_size == 0:
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={"model_outputs": [torch.zeros(1, dtype=torch.float32)]},
            )

        runner_request_ids = kwargs.get("request_ids")
        seq_token_counts = kwargs.get("seq_token_counts")

        req_ids: list[str] = []
        for idx in active_indices:
            rid = self._extract_request_id(runtime_additional_information[idx], runner_request_ids, idx)
            if rid is None:
                if batch_size > 1:
                    raise RuntimeError(
                        f"Token2Wav async_chunk batch={batch_size} requires request_ids "
                        "to isolate per-request streaming caches."
                    )
                rid = "__default__"
            req_ids.append(rid)

        per_req_tokens = self._extract_per_request_tokens(
            input_ids,
            runtime_additional_information,
            active_indices,
            seq_token_counts,
        )

        if len(self._stream_states_by_req) > 256:
            stale = [k for k, st in self._stream_states_by_req.items() if st.finished and k not in req_ids]
            for k in stale:
                del self._stream_states_by_req[k]

        prompt_wav = self._default_prompt_wav

        outputs: list[torch.Tensor | None] = [None] * batch_size
        non_empty_batch: list[tuple[int, str, torch.Tensor, bool, _StreamState]] = []

        for out_pos, (idx, rid, audio_tokens) in enumerate(zip(active_indices, req_ids, per_req_tokens)):
            info = runtime_additional_information[idx]
            last_chunk = _get_left_context_size(info) == 1

            state = self._stream_states_by_req.get(rid)
            if state is None or state.finished:
                state = _StreamState()
                self._stream_states_by_req[rid] = state

            if audio_tokens.numel() == 0:
                if state.setup_done:
                    self.token2wav.reset_stream_for(state)
                else:
                    state.finished = True
                outputs[out_pos] = torch.zeros(1, dtype=torch.float32)
                continue

            non_empty_batch.append((out_pos, rid, audio_tokens, last_chunk, state))

        if non_empty_batch:
            if not os.path.exists(prompt_wav):
                raise FileNotFoundError(f"Token2Wav: prompt_wav file not found: {prompt_wav}")

            try:
                for _, rid, _, _, state in non_empty_batch:
                    if not state.setup_done:
                        logger.info("Token2Wav: initialising streaming caches for req=%s", rid)
                        self.token2wav.setup_stream_for(prompt_wav, state)

                if len(non_empty_batch) == 1:
                    out_pos, _, audio_tokens, last_chunk, state = non_empty_batch[0]
                    waveform = self.token2wav.stream_chunk_for(
                        audio_tokens,
                        prompt_wav=prompt_wav,
                        last_chunk=last_chunk,
                        state=state,
                    )
                    outputs[out_pos] = waveform.detach().cpu().contiguous()
                else:
                    batch_waveforms = self.token2wav.stream_chunks_batch_for(
                        [(tok, prompt_wav, last_c, st) for _, _, tok, last_c, st in non_empty_batch],
                        use_batched_cfm=self._use_batched_cfm,
                    )
                    for (out_pos, _, _, _, _), waveform in zip(non_empty_batch, batch_waveforms):
                        outputs[out_pos] = waveform.detach().cpu().contiguous()
            except Exception:
                logger.exception("Token2Wav: stream error, resetting states")
                for _, _, _, _, state in non_empty_batch:
                    self.token2wav.reset_stream_for(state)
                raise

            for _, _, _, last_chunk, state in non_empty_batch:
                if last_chunk:
                    self.token2wav.reset_stream_for(state)

        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": [w for w in outputs if w is not None]},
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded_params = set()
        for name, _ in self.token2wav.named_parameters():
            loaded_params.add(f"token2wav.{name}")
        for name, _ in self.token2wav.named_buffers():
            loaded_params.add(f"token2wav.{name}")
        return loaded_params

    def load_weights_without_buffers(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded_params = set()
        for name, _ in self.token2wav.named_parameters():
            loaded_params.add(f"token2wav.{name}")
        return loaded_params
