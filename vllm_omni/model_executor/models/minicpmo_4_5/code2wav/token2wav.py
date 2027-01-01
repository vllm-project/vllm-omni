# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 4.5 vocoder assets and state-explicit batched streaming.

MiniCPMO45Token2wav loads assets and reference features through the shared
StepAudio2 core. BatchedToken2Wav owns execution and request-cache handling.
"""

from __future__ import annotations

import functools
import itertools
import math
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, cast
from weakref import WeakValueDictionary

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.utils.device_copy import DeviceStager, index_to_device

from .dit_fused import (
    _cached,
    blocks_forward_chunk_fused,
    causal_cache_index,
    dit_modulation,
    gather_causal_cache,
    supports_fused_body,
    tiled_attention_supported,
)
from .flow_encoder_graph import FlowEncoderGraphs, TerminalFlowGraph, prepare_flow_positions
from .graphs import (
    CFMGraphWrapper,
    HiFTGraphWrapper,
    PromptBackedAttCache,
    ResidentAttCache,
    SegmentedAttCache,
    SharedPromptAttCache,
    StreamingAttCache,
    WholeEulerCFMGraphWrapper,
    _att_keep_ranges,
    _copy_frame_segments,
    _euler_step,
    _euler_timeline,
    _format_memory_delta,
    _materialize_att_rows,
    _memory_snapshot,
    _pack_att_cache,
    _packed_att_buffer,
    _unpack_att_cache,
    _zero_padded_cnn_cache,
    empty_hift_outputs,
)
from .stats import Code2WavSolveStats
from .watchdog import Code2WavWatchdog

logger = init_logger(__name__)

_SILENCE_TOKEN = 4218
# CosyVoice2 RelPos PE is built for max_len=5000 and `forward_chunk` never
# calls ``extend_pe``. After the 2x upsample a single Code2Wav prefill longer
# than this many codec tokens overflows the PE slice (matrix_ac vs matrix_bd).
_DEFAULT_RELPOS_MAX_POS = 5000
_MAX_ENCODE_TOKEN_CAP = 1024
_CACHE_TRIM_SUFFIX = 100
_TIMESTEP_MAX_PERIOD = 10000
# Short histories did not show a repeatable gain on Ascend 910B; only use
# strided in-place attention once eliminating history copies pays for it.
_NPU_IN_PLACE_ATTENTION_MIN_CACHE_FRAMES = 512


def _scale_shift(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Apply DiT modulation with one Ascend elementwise kernel."""
    if x.device.type == "npu" and x.dtype == scale.dtype == shift.dtype == torch.float32:
        return torch.addcmul(shift, x, scale)
    return x * scale + shift


def _gated_residual(x: torch.Tensor, gate: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
    # ACLNN Addcmul avoids materializing gate * branch on the NPU.
    if x.device.type == "npu" and x.dtype == gate.dtype == branch.dtype == torch.float32:
        return torch.addcmul(x, gate, branch)
    return x + gate * branch


def _gated_residual_norm(x, gate, branch, norm):
    if (
        x.device.type == "npu"
        and x.dtype == gate.dtype == branch.dtype == torch.float32
        and type(norm) is nn.LayerNorm
        and norm.normalized_shape == (x.shape[-1],)
        and not torch.is_grad_enabled()
    ):
        from vllm_omni.platforms.npu.models.minicpmo_fused import gated_residual_norm

        return gated_residual_norm(x, gate, branch, norm)
    residual = _gated_residual(x, gate, branch)
    return residual, norm(residual)


def _timestep_frequencies(dim: int) -> torch.Tensor:
    """Host frequency table of ``TimestepEmbedder.timestep_embedding``."""
    half = dim // 2
    return torch.exp(-math.log(_TIMESTEP_MAX_PERIOD) * torch.arange(start=0, end=half) / half)


def _trim_streaming_cache(
    cache: torch.Tensor | ResidentAttCache | SharedPromptAttCache | SegmentedAttCache,
    prompt_len: int,
    suffix: int | None = None,
) -> torch.Tensor | ResidentAttCache | SharedPromptAttCache | SegmentedAttCache:
    """The streaming trim of a cache whose frame axis is ``-2``."""
    if suffix is None:
        suffix = _CACHE_TRIM_SUFFIX
    if isinstance(cache, ResidentAttCache):
        # A mixed-reference solve keeps the largest prompt prefix. Each row
        # then drops excess streaming frames without moving its resident cache.
        cache.layout = cache.layout[:prompt_len]
        return cache
    if isinstance(cache, SharedPromptAttCache):
        total = int(cache.shape[5])
        ranges = _att_keep_ranges(total, (prompt_len, suffix))
        if len(ranges) == 1:
            return cache
        prompt_frames = int(cache.prompt.shape[5])
        if (
            len(ranges) == 2
            and ranges[0][0] == 0
            and ranges[0][1] <= int(cache.prefix.shape[5])
            and ranges[1] == (total - prompt_frames, prompt_frames)
        ):
            return SharedPromptAttCache(cache.prefix[..., : ranges[0][1], :].detach(), cache.prompt)
        materialized = cache.materialize()
        return torch.cat([materialized[..., start : start + length, :] for start, length in ranges], dim=-2)
    ranges = _att_keep_ranges(int(cache.shape[-2]), (prompt_len, suffix))
    if len(ranges) == 1:
        return cache
    if isinstance(cache, SegmentedAttCache):
        return SegmentedAttCache(
            tuple(part for start, length in ranges for part in cache.frames(start, length)),
            max_copy_bytes=cache.max_copy_bytes,
        )
    if isinstance(cache, (PromptBackedAttCache, StreamingAttCache)):
        cache = cache.materialize()
    return torch.cat([cache[..., start : start + length, :] for start, length in ranges], dim=-2)


def _pad_hidden_rows(rows: list[torch.Tensor], lengths: list[int]) -> torch.Tensor:
    width = max(lengths)
    if min(lengths) == width:
        return torch.cat(rows)
    out = rows[0].new_zeros((len(rows), width, rows[0].shape[-1]))
    destinations = [out[i : i + 1, :n] for i, n in enumerate(lengths)]
    if out.is_cuda and torch.version.hip is None:
        torch._foreach_copy_(destinations, rows)
    else:
        for destination, source in zip(destinations, rows, strict=True):
            destination.copy_(source)
    return out


def relpos_encode_token_budget(
    *,
    max_pos: int,
    stride: int,
    cache_offset: int,
    lookahead: int,
    cap: int = _MAX_ENCODE_TOKEN_CAP,
) -> int:
    """How many codec tokens ``forward_chunk`` can take before RelPos PE wraps.

    ``position_encoding(size)`` needs ``size <= max_pos``. After upsample,
    ``size = cache_offset * stride + ~stride * token_frames`` (plus last-chunk
    lookahead pad).
    """
    stride = max(1, int(stride))
    lookahead = max(0, int(lookahead))
    room = int(max_pos) // stride - max(0, int(cache_offset)) - lookahead - 1
    return max(lookahead + 1, min(int(cap), room))


def _supports_ragged_kernel(estimator: nn.Module) -> bool:
    """Whether ``_blocks_forward_chunk_ragged`` can run this estimator's DiT blocks."""
    blocks = getattr(estimator, "blocks", None)
    if not blocks or not hasattr(estimator, "in_proj") or not hasattr(estimator, "final_layer"):
        return False
    block = blocks[0]
    attn = getattr(block, "attn", None)
    conv_blocks = getattr(getattr(block, "conv", None), "block", None)
    return (
        hasattr(block, "adaLN_modulation")
        and all(
            hasattr(attn, name)
            for name in ("forward_chunk", "to_q", "to_k", "to_v", "to_heads", "q_norm", "k_norm", "proj")
        )
        and conv_blocks is not None
        and len(conv_blocks) >= 8
        and all(isinstance(conv_blocks[index], nn.Conv1d) for index in (1, 6))
    )


def _cfm_pad_frames(
    *,
    mel_frames: int,
    offset: int,
    noise_capacity: int,
    bucket_frames: int,
    disabled: bool,
) -> int:
    """Frame padding that aligns one CFM call onto the capture-shape grid.

    Chunk lengths vary per request: the steady-state chunk is 50 mel frames,
    but the first/last chunk and the ``plan_token2wav_encode_slices`` splits
    land on arbitrary lengths, and every distinct length is its own CUDA-graph
    capture shape. Padding the frame axis up to ``bucket_frames`` collapses
    them onto one grid (the caller trims the output back). Measured on the
    shipped config, 128 requests / concurrency 8: 61 captures and 1 cache
    flush without bucketing versus 15 captures and 0 flushes with it, audio
    RTF 1.317 -> 1.191 under otherwise identical conditions.

    The attention and CNN caches also advance by the padded width so their
    shapes stay on the same grid; in practice that is bounded by the trim in
    ``_decode_batch_once`` (the cache width saturates at ``prompt_len +
    100``) rather than by the decoder's ``rand_noise`` capacity.

    Returns 0 when bucketing does not apply: the ragged valid-lengths path,
    graphs unavailable or already disabled by ``CFMGraphWrapper._disable``,
    or padding that would overflow the decoder's noise buffer.
    """
    if disabled or bucket_frames <= 1:
        return 0
    pad = (bucket_frames - mel_frames % bucket_frames) % bucket_frames
    if offset + mel_frames + pad > noise_capacity:
        return 0
    return pad


def _zero_padded_frames(tensor: torch.Tensor, valid_frames: int | None) -> None:
    """Keep the padded columns of ``tensor`` at zero, in place.

    Bucketing pads the frame axis so the capture shape stays fixed. The padded
    columns carry no valid content: they are excluded from the attention by the
    ``attn_mask`` built in ``_decode_batch_once``, and zeroing keeps them from
    leaking back in. The integration step ``x = x + dt * velocity`` would
    otherwise make the padded region non-zero again after the initial zeroing,
    and the cross-chunk caches would read those values back.
    """
    if valid_frames is None or valid_frames >= int(tensor.shape[-1]):
        return
    tensor[..., valid_frames:] = 0.0


def plan_token2wav_encode_slices(
    num_frames: int,
    *,
    max_frames: int,
    min_nonfinal: int,
    last_chunk: bool,
) -> list[tuple[int, int]]:
    """Split a Code2Wav token span so every non-final piece has a lookahead window."""
    if num_frames <= 0:
        return []
    min_nonfinal = max(1, int(min_nonfinal))
    max_frames = max(int(max_frames), min_nonfinal)
    last_min = 1 if last_chunk else min_nonfinal
    if num_frames <= max_frames:
        return [(0, num_frames)]

    slices: list[tuple[int, int]] = []
    start = 0
    while start < num_frames:
        remaining = num_frames - start
        if remaining <= max_frames:
            slices.append((start, num_frames))
            break
        take = max_frames
        tail = remaining - take
        if tail <= max_frames and tail < last_min:
            take = remaining - last_min
        if take < min_nonfinal:
            take = remaining
        slices.append((start, start + take))
        start += take
    return slices


def _autocast_disabled(device: torch.device):
    """Disable any enclosing autocast region on ``device``.

    ``torch.amp.autocast`` resolves the autocast dtype for ``device_type``
    while constructing the context, which raises on accelerators (e.g. Ascend
    NPU) that never registered autocast support. Degrade to a no-op there: an
    enclosing region can only exist on a device type torch already knows.
    """
    try:
        return torch.amp.autocast(device.type, enabled=False)
    except (RuntimeError, TypeError, ValueError):
        return nullcontext()


def _token2wav_sdpa_context(device: torch.device):
    if device.type != "npu":
        return nullcontext()

    from vllm_omni.platforms.npu.models.step_audio2_token2wav import (
        npu_token2wav_sdpa_context,
    )

    return npu_token2wav_sdpa_context()


def tensor_signature(value: torch.Tensor | ResidentAttCache | SharedPromptAttCache) -> tuple[tuple[int, ...], str, str]:
    return tuple(value.shape), str(value.dtype), value.device.type


def state_shape_signature(state: BatchedToken2WavState) -> tuple[Any, ...]:
    flow = tuple((name, tensor_signature(state.flow_cache[name])) for name in sorted(state.flow_cache))
    hift = tuple((name, tensor_signature(state.hift_cache[name])) for name in sorted(state.hift_cache))
    return flow, hift


# Cache frame axes a row-offset merge keeps per row: the encoder runs once per conformer cache
# length (``decode_ragged_batch``), and a slot-pool solve attends each estimator cache in its slot.
# ``conformer_att_cache`` is ``(depth, N, H, frames, D)``; ``estimator_att_cache`` keeps the
# ``(n_t, depth, 2, N, H, frames, D)`` K/V-split layout, so its frames are the second-to-last axis.
_ROW_OFFSET_FRAME_AXES = {"conformer_att_cache": 3, "estimator_att_cache": 5}


def row_offset_signature(state: BatchedToken2WavState) -> tuple[Any, ...]:
    """``state_shape_signature`` without the cache lengths a row-offset merge keeps per row."""
    flow, hift = state_shape_signature(state)
    masked = []
    for name, (shape, dtype, device) in flow:
        axis = _ROW_OFFSET_FRAME_AXES.get(name)
        masked.append((name, (shape if axis is None else (*shape[:axis], -1, *shape[axis + 1 :]), dtype, device)))
    return tuple(masked), hift


@dataclass(frozen=True)
class PromptFeatures:
    cache_key: tuple[str, str]
    speech_tokens: torch.Tensor
    speaker_embedding: torch.Tensor
    mels: torch.Tensor
    projected_speaker: torch.Tensor | None = None


@dataclass(frozen=True)
class BatchedToken2WavState:
    flow_cache: dict[str, torch.Tensor | ResidentAttCache | SharedPromptAttCache]
    hift_cache: dict[str, torch.Tensor]
    prompt_origin: BatchedToken2WavState | None = None
    prompt_att_generation: int | None = None

    def origin_for_history(self, history) -> BatchedToken2WavState | None:
        origin = self.prompt_origin if self.prompt_origin is not None else self
        if isinstance(history, PromptBackedAttCache) and history.prompt is origin.flow_cache.get("estimator_att_cache"):
            return origin
        return None


def _undecorate_dynamo(module: nn.Module, method: str) -> None:
    """Restore ``method`` on ``module`` if TorchDynamo wrapped it.

    ``cosyvoice2`` decorates ``UpsampleConformerEncoderV2.forward_chunk`` with
    ``torch.compile(backend="eager")``. That backend performs no Inductor
    optimisation, so the wrapper only adds tracing and guard construction, and
    duplex pays it again on every unseen chunk shape -- seconds inside a live
    response. Dropping the wrapper leaves the original implementation, which is
    what the eager backend was executing anyway.
    """
    bound = getattr(module, method, None)
    original = getattr(bound, "_torchdynamo_orig_callable", None) or getattr(bound, "__wrapped__", None)
    if original is None:
        return
    function = getattr(original, "__func__", original)
    module.__dict__[method] = function.__get__(module, type(module))
    logger.info("Bypassed TorchDynamo wrapper on %s.%s", type(module).__name__, method)


def _cfm_matmul_tf32(fn):
    """Run the flow CFM (and capture its graphs) with ordinary TF32 GEMMs when ``cfm_tf32``; HiFT stays fp32."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        precision = (
            self._cfm_autocast(next(self.flow.parameters()).device)
            if getattr(self, "_cfm_only_float16", False)
            else nullcontext()
        )
        with precision:
            if not getattr(self, "_cfm_tf32", False):
                return fn(self, *args, **kwargs)
            previous = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                return fn(self, *args, **kwargs)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = previous

    return wrapper


def _resolve_device(device: str | torch.device | None) -> str:
    if device is not None:
        return str(device)
    try:
        from vllm_omni.platforms import current_omni_platform

        plat_dev = getattr(current_omni_platform, "device_type", None)
        if plat_dev:
            return str(plat_dev)
    except Exception:
        pass
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    return "cpu"


class MiniCPMO45Token2wav:
    """Asset and prompt-feature adapter around ``StepAudio2Token2WavCore``."""

    def __init__(
        self,
        model_path: str,
        float16: bool = False,
        n_timesteps: int = 10,
        device: str | torch.device | None = None,
        drop_upstream_chunk_att_buffers: bool = False,
        original_hift: bool = False,
    ):
        from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import StepAudio2Token2WavCore

        self.float16 = float16
        self.n_timesteps = n_timesteps
        self.device = _resolve_device(device)
        self._core = StepAudio2Token2WavCore(
            model_path=model_path,
            float16=float16,
            device=self.device,
            n_timesteps=n_timesteps,
            drop_upstream_chunk_att_buffers=drop_upstream_chunk_att_buffers,
            original_hift=original_hift,
        )
        # Eager-load so construction failures surface at init time (same as
        # the external Token2wav package), not on the first request.
        self._core._ensure_models_loaded()

        # The external ``stepaudio2.Token2wav`` class builds ``speech_window``
        # eagerly in ``__init__``. ``StepAudio2Token2WavCore`` only creates it
        # lazily inside ``setup_stream_for``, so materialize it here: the
        # 3-stage ``BatchedToken2Wav`` wrapper clones it at construction time.
        if self._core.speech_window is None:
            self._core.speech_window = torch.from_numpy(np.hamming(2 * self._core.source_cache_len)).to(
                device=self.device, dtype=torch.float32
            )

    # Assets consumed by BatchedToken2Wav; request state lives in that wrapper.

    @property
    def flow(self) -> torch.nn.Module:
        return self._core.flow

    @property
    def hift(self) -> torch.nn.Module:
        return self._core.hift

    @property
    def mel_cache_len(self) -> int:
        return self._core.mel_cache_len

    @property
    def source_cache_len(self) -> int:
        return self._core.source_cache_len

    @property
    def speech_window(self) -> torch.Tensor:
        return self._core.speech_window

    def _prepare_prompt_cpu(self, prompt_wav: str):
        return self._core._prepare_prompt_cpu(prompt_wav)

    def _prepare_prompt(self, prompt_wav: str, *, cpu_features=None):
        """Delegate prompt feature extraction to the wrapped core."""
        return self._core._prepare_prompt(prompt_wav, cpu_features=cpu_features)

    def enable_trt_spk_embedding(self, *, cpu_reference: bool = False) -> None:
        """Run the campplus speaker-embedding model on TensorRT."""
        self._core.enable_trt_spk_embedding(cpu_reference=cpu_reference)

    def enable_device_spk_embedding(self, *, use_trt: bool = True) -> None:
        """Run CAM++ on device, optionally without TensorRT on CUDA."""
        self._core.enable_device_spk_embedding(use_trt=use_trt)

    def enable_speaker_cuda_graph(self, vllm_config: VllmConfig) -> bool:
        """Replay the current Torch speaker forward without changing its math."""
        from vllm_omni.model_executor.models.cosyvoice3.speaker_embedding_torch import CampplusTorch
        from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_audio_graph import SpeakerCudaGraph

        speaker = self._core._spk_model
        if not isinstance(speaker, CampplusTorch) or speaker.device.type != "cuda":
            logger.info("MiniCPM-o: skipping speaker CUDA graphs; selected speaker is not CUDA Torch CAM++")
            return False
        from vllm_omni.model_executor.models.indextts2.utils.campplus.layers import CAMLayer

        for module in speaker.model.modules():
            if isinstance(module, CAMLayer):
                module._segment_gates = True
        self._core._spk_model = SpeakerCudaGraph(speaker, vllm_config)
        return True

    def enable_s3_cuda_graph(self, vllm_config: VllmConfig) -> bool:
        """Replay short reference tokenization with unchanged S3 weights/math."""
        from .reference_audio_graph import S3CudaGraph

        if self._core.device.type != "cuda":
            logger.info("MiniCPM-o: skipping S3 CUDA graphs off CUDA")
            return False
        tokenizer = self._core.audio_tokenizer
        if next(tokenizer.parameters()).device.type != "cuda":
            logger.info("MiniCPM-o: skipping S3 CUDA graphs; selected tokenizer is not on CUDA")
            return False
        self._core._s3_cuda_graph = S3CudaGraph(tokenizer, vllm_config)
        return True


class BatchedToken2Wav(nn.Module):
    """Drive Token2wav's modules with dynamically-sized, request-owned caches.

    This class intentionally never calls ``Token2wav.stream`` or
    ``Token2wav.__call__``. The upstream object is used only as a one-time
    asset loader and prompt feature extractor.
    """

    def __init__(
        self,
        token2wav: Any,
        trt_stepper: Any | None = None,
        *,
        connector_config: Mapping[str, int] | None = None,
        hift_graph_config: Mapping[str, Any] | None = None,
        cfm_graph_config: Mapping[str, Any] | None = None,
        chunk_encoder_graph_config: Mapping[str, Any] | None = None,
        bfloat16_attention_cache: bool = False,
        setup_cache_size: int = 1,
        setup_host_cache_size: int = 0,
        cfm_tf32: bool = False,
        encoder_graph_config: Mapping[str, Any] | None = None,
        cfm_float16: bool = False,
        cfm_npu_float16: bool = False,
        setup_lookahead_from_prompt: bool = False,
        watchdog: Code2WavWatchdog | None = None,
    ):
        super().__init__()
        if setup_cache_size < 0:
            raise ValueError("setup_cache_size must be >= 0")
        self._token2wav = token2wav
        self._setup_lookahead_from_prompt = bool(setup_lookahead_from_prompt)
        self._watchdog = watchdog or Code2WavWatchdog()
        # Off unless VLLM_OMNI_CODE2WAV_STATS is set: counts what each CFM /
        # HiFT solve covers, which is what decides stage-2 cost per frame.
        self._solve_stats = Code2WavSolveStats()
        self._cfm_tf32 = bool(cfm_tf32)
        cfm_graph_cfg = dict(cfm_graph_config or {})
        self._prompt_att_sharing = bool(cfm_graph_cfg.get("prompt_att_sharing", False))
        self._prompt_att_caches: OrderedDict[tuple[str, str], torch.Tensor] = OrderedDict()
        self._prompt_att_generations: dict[tuple[str, str], int] = {}
        self._prompt_att_generation_counter = itertools.count(1)
        self._prompt_att_verified: dict[tuple[str, str], int] = {}
        self._prompt_att_rejected: set[tuple[str, str]] = set()
        self._att_copy_max_bytes = int(cfm_graph_cfg.get("att_copy_max_bytes", 0))
        # Ragged solves of rows whose caches differ in length (a stream's second chunk next to steady
        # ones): each row keeps its own cache offset, in one slot-pool Whole-Euler replay when it can.
        self._row_offset_merge = bool(cfm_graph_cfg.get("row_offset_merge", False))
        # Optional TrtDiTStepper (step_audio2_dit_trt): replaces only the
        # per-timestep DiT estimator call; encoder and HiFT stay on torch.
        self._trt_stepper = trt_stepper
        self.flow = token2wav.flow
        self.hift = token2wav.hift
        flow_parameter = next(self.flow.parameters(), None)
        self._cfm_npu_float16 = cfm_npu_float16 and flow_parameter is not None and flow_parameter.device.type == "npu"
        self._cfm_only_float16 = self._cfm_npu_float16 or bool(cfm_float16 and not token2wav.float16)
        if self._cfm_only_float16:
            if not self._cfm_npu_float16 and (flow_parameter is None or flow_parameter.device.type != "cuda"):
                raise ValueError("cfm_float16 requires CUDA or ROCm; use cfm_npu_float16 on NPU")
            self.flow.decoder.estimator.half()
            if not self._cfm_npu_float16:
                self.flow.decoder.rand_noise = self.flow.decoder.rand_noise.half()

        if flow_parameter is not None and flow_parameter.device.type == "npu":
            from vllm_omni.platforms.npu.models.minicpmo_fused import prepare_estimator

            # Step graphs and Whole-Euler graphs must capture the same stable
            # weight storage, even when the step path is warmed first.
            estimator = getattr(getattr(self.flow, "decoder", None), "estimator", None)
            prepare_estimator(
                estimator,
                pack_convs=bool(cfm_graph_cfg.get("enabled", False) and cfm_graph_cfg.get("fused_body", False)),
            )
            if self._cfm_npu_float16:
                logger.info("MiniCPM-o NPU CFM FP16 enabled (attention=SDPA)")
        encoder_cfg = dict(chunk_encoder_graph_config or {})
        connector = connector_config or {}
        self._capture_reference_frontend = bool(connector.get("token2wav_capture_reference_frontend", False))
        self._flow_cache_suffix = connector.get("flow_cache_suffix_frames", _CACHE_TRIM_SUFFIX)
        if type(self._flow_cache_suffix) is not int or self._flow_cache_suffix <= 0 or self._flow_cache_suffix % 2:
            raise ValueError("flow_cache_suffix_frames must be a positive even number of mel frames")
        self._acoustic_reference_frames = int(connector.get("flow_reference_max_codec_frames", 0))
        if self._acoustic_reference_frames < 0:
            raise ValueError("flow_reference_max_codec_frames must be nonnegative")
        left_context = int(connector.get("codec_left_context_frames", 0) or 0)
        chunk_frames = int(connector.get("codec_chunk_frames", 25) or 25)
        initial_frames = int(connector.get("initial_codec_chunk_frames", 0) or 0)
        token_widths = {left_context + chunk_frames}
        if initial_frames:
            token_widths.add(left_context + initial_frames)
        self._chunk_encoder_token_widths = tuple(sorted(width for width in token_widths if width > 0))
        self._chunk_encoder_steady_width = left_context + chunk_frames
        self._precapture_encoder_tails = bool(encoder_cfg.get("precapture_tails", False))
        self._padded_flow_history = int(encoder_cfg.get("padded_flow_history", 0))
        self._padded_flow_continuations = bool(encoder_cfg.get("padded_flow_continuations", False))
        self._padded_flow_encoder = None
        self._terminal_flow_graph = None
        self._tail_encoder_graph: FlowEncoderGraphs | None = None
        self._chunk_encoder_graph = (
            FlowEncoderGraphs(
                functools.partial(self._encode_chunk_eager, last_chunk=False),
                chunk_forward=self._encode_chunk_eager,
                rows=encoder_cfg.get("rows", [1]),
                max_graphs=int(encoder_cfg.get("max_graphs", 8)),
                capture_after=int(encoder_cfg.get("capture_after", 2)),
                capture_after_precapture=bool(encoder_cfg.get("capture_after_precapture", False)),
                eager_min_batch=int(encoder_cfg.get("eager_min_batch", 8)),
            )
            if encoder_cfg.get("enabled", False)
            else None
        )
        enable_cached_istft = getattr(self.hift, "enable_cached_istft", None)
        if callable(enable_cached_istft):
            enable_cached_istft()
        encoder = getattr(self.flow, "encoder", None)
        if encoder is not None:
            _undecorate_dynamo(encoder, "forward_chunk")
            if flow_parameter is not None and flow_parameter.device.type == "cuda" and torch.version.hip is None:
                prepare_flow_positions(encoder)
                if connector.get("flow_cuda_relative_sdpa", False):
                    from .flow_attention import prepare_flow_attention

                    prepare_flow_attention(encoder)
        self._encoder_graphs = self._build_encoder_graphs(encoder_graph_config or {}, connector_config or {})
        hift_parameter = next(self.hift.parameters(), None)
        if hift_parameter is not None and hift_parameter.device.type == "cuda":
            # Prime the CUDA state used by HiFT during backend construction.
            # Otherwise, the first live audio chunk can fail when async stages
            # share one GPU.
            device = hift_parameter.device
            dtype = hift_parameter.dtype
            mel_channels = int(self.hift.conv_pre.in_channels)
            with (
                torch.inference_mode(),
                torch.random.fork_rng(devices=[device]),
                _autocast_disabled(device),
            ):
                # 50 mel frames match the default first streamed vocoder chunk.
                speech, source = self.hift.inference(
                    torch.zeros((1, mel_channels, 50), device=device, dtype=dtype),
                    torch.zeros((1, 1, 0), device=device, dtype=dtype),
                )
            torch.accelerator.synchronize(device)
            del speech, source
            torch.accelerator.empty_cache()
        self.float16 = bool(token2wav.float16)
        self._estimator_att_compute_dtype = torch.float16 if self.float16 or self._cfm_only_float16 else torch.float32
        self._estimator_att_cache_dtype = (
            torch.bfloat16 if bfloat16_attention_cache else self._estimator_att_compute_dtype
        )
        self.n_timesteps = int(token2wav.n_timesteps)
        self.mel_cache_len = int(token2wav.mel_cache_len)
        self.source_cache_len = int(token2wav.source_cache_len)
        self.register_buffer(
            "speech_window",
            token2wav.speech_window.detach().clone(),
            persistent=False,
        )
        self._timeline_cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, list[float]]] = {}
        self.hift_graph_wrapper: HiFTGraphWrapper | None = None
        graph_config = dict(hift_graph_config or {})
        if bool(graph_config.get("enabled", False)):
            if hift_parameter is None:
                raise ValueError("MiniCPM-o HiFT Graph requires a parameterized HiFT module")
            if hift_parameter.device.type not in {"cuda", "npu"}:
                logger.info("HiFT device graph is disabled on device type %s", hift_parameter.device.type)
            else:
                if connector_config is None:
                    raise ValueError("MiniCPM-o HiFT device graph requires connector chunk configuration")
                if self.mel_cache_len <= 0 or self.source_cache_len % self.mel_cache_len != 0:
                    raise ValueError(
                        "MiniCPM-o HiFT device graph requires source_cache_len to be divisible by mel_cache_len"
                    )
                capture_batch_sizes = graph_config.get("capture_batch_sizes", [1])
                max_serial_batch = int(graph_config.get("max_serial_batch", 4))
                logger.info(
                    "Enabling HiFT device graph with batch sizes %s (max_serial_batch=%d)",
                    capture_batch_sizes,
                    max_serial_batch,
                )
                self.hift_graph_wrapper = HiFTGraphWrapper(
                    token2wav=token2wav,
                    connector_config=dict(connector_config),
                    capture_batch_sizes=capture_batch_sizes,
                    max_serial_batch=max_serial_batch,
                )
                # Captured by the first forward (``precapture_hift``): graphs
                # captured while vLLM loads the weights hold far more memory.
        self._cfm_graph_wrapper: CFMGraphWrapper | None = None
        self._whole_euler_graph_wrapper: WholeEulerCFMGraphWrapper | None = None
        # Whether the ragged DiT body is the fused one (``dit_fused.py``).
        self._ragged_fused_body = False
        # CUDA and NPU share the CFM graph layouts and padding policy.
        self._cfm_graph_enabled = bool(cfm_graph_cfg.get("enabled", False))
        if self._cfm_graph_enabled:
            flow_parameter = next(self.flow.parameters(), None)
            if flow_parameter is not None and flow_parameter.device.type in {"cuda", "npu"}:
                estimator = self.flow.decoder.estimator
                max_graphs = int(cfm_graph_cfg.get("max_graphs", 32))
                max_serial_batch = int(cfm_graph_cfg.get("max_serial_batch", 4))
                max_graph_batch_cfg = cfm_graph_cfg.get("max_graph_batch")
                max_graph_batch = int(max_graph_batch_cfg) if max_graph_batch_cfg is not None else None
                micro_batch_size_cfg = cfm_graph_cfg.get("micro_batch_size")
                micro_batch_size = int(micro_batch_size_cfg) if micro_batch_size_cfg is not None else 4
                enable_whole_euler = bool(cfm_graph_cfg.get("enable_whole_euler", True))
                if bool(cfm_graph_cfg.get("fused_body", False)):
                    # A BF16 storage-only cache still uses the ragged body.
                    # FP16 CFM can use a matching FP16 attention cache.
                    # NPU uses the same schedule with AddLayerNorm and packed QKV.
                    self._ragged_fused_body = (
                        flow_parameter.device.type in {"cuda", "npu"}
                        and supports_fused_body(estimator)
                        and (
                            self._estimator_att_cache_dtype == torch.float32
                            or (
                                (flow_parameter.device.type == "cuda" or self._cfm_npu_float16)
                                and self._estimator_att_cache_dtype == torch.float16
                                and self._estimator_att_compute_dtype == torch.float16
                            )
                        )
                    )
                    if not self._ragged_fused_body:
                        logger.warning(
                            "cfm_fused_body requested but unsupported here "
                            "(DiT blocks or incompatible attention cache dtype)"
                        )
                # Resident request caches need the fused body and its tiled
                # attention, which reads keys/values out of the pool in place.
                slot_pool = bool(cfm_graph_cfg.get("slot_pool", False))
                if slot_pool and self._prompt_att_sharing:
                    # Slot rows are mutable full-cache storage. Keep the
                    # shared-prefix path on the arena, whose input copy can
                    # address prompt and tail separately, until a slot layout
                    # with shared immutable rows is available.
                    logger.info("Disabling CFM slot pool while prompt attention sharing is enabled")
                    slot_pool = False
                if slot_pool and not (
                    flow_parameter.device.type == "cuda"
                    and self._ragged_fused_body
                    and tiled_attention_supported(flow_parameter.get_device())
                ):
                    logger.warning("cfm_slot_pool requested but needs cfm_fused_body on NVIDIA SM80+; using the arena")
                    slot_pool = False
                if enable_whole_euler and self._trt_stepper is None:
                    capture_frames = cfm_graph_cfg.get("capture_frames")
                    if capture_frames is None and connector_config is not None:
                        # The steady chunk's mel width, derived like HiFTGraphWrapper's
                        # capture bucket: steady chunks run unpadded and shorter
                        # chunks share their graph under a mask.
                        capture_frames = int(connector_config["codec_chunk_frames"]) * int(
                            getattr(self.flow, "token_mel_ratio", 2)
                        )
                    if isinstance(capture_frames, (list, tuple)):
                        # Several widths (e.g. a 25-token duplex unit and a
                        # 75-token turn chunk) each get their own graphs.
                        query_bucket_frames: int | tuple[int, ...] = tuple(int(w) for w in capture_frames)
                    else:
                        query_bucket_frames = int(capture_frames if capture_frames is not None else 64)
                    self._whole_euler_graph_wrapper = WholeEulerCFMGraphWrapper(
                        estimator=estimator,
                        n_timesteps=self.n_timesteps,
                        inference_cfg_rate=getattr(self.flow.decoder, "inference_cfg_rate", 0.7),
                        att_cache_dtype=self._estimator_att_cache_dtype,
                        max_graphs=max_graphs,
                        max_serial_batch=max_serial_batch,
                        max_graph_batch=max_graph_batch,
                        micro_batch_size=micro_batch_size,
                        query_bucket_frames=query_bucket_frames,
                        pad_max_rows=cfm_graph_cfg.get("pad_max_rows"),
                        segmented_att_copy_max_bytes=int(cfm_graph_cfg.get("segmented_att_copy_max_bytes", 0)),
                        offset_bucket_frames=int(cfm_graph_cfg.get("offset_bucket_frames", 0)),
                        # Resident request caches, a slot per stream plus a few for streams
                        # that end while new ones start (``AttSlotPool``).
                        att_slots=(
                            int(cfm_graph_cfg.get("att_slots", micro_batch_size + max(2, micro_batch_size // 8)))
                            if slot_pool
                            else 0
                        ),
                        # ``_ragged_body`` picks the configured body on every call, so a
                        # replaced body is the one a capture records.
                        ragged_body=self._ragged_body if _supports_ragged_kernel(estimator) else None,
                        # Modulation depends only on the fixed Euler timestep.
                        # The NPU ragged body can reuse it without enabling the
                        # fused convolution/attention schedule.
                        modulation_fn=functools.partial(dit_modulation, estimator)
                        if self._ragged_fused_body
                        or (
                            flow_parameter.device.type == "npu"
                            and flow_parameter.dtype == torch.float32
                            and supports_fused_body(estimator)
                        )
                        else None,
                        row_offsets=self._row_offset_merge,
                        att_copy_max_bytes=self._att_copy_max_bytes,
                        max_companions=3
                        if cfm_graph_cfg.get("max_companions") is None
                        else int(cfm_graph_cfg["max_companions"]),
                        slot_pool_min_query_frames=int(cfm_graph_cfg.get("slot_pool_min_query_frames", 200)),
                        extra_graph_batches=tuple(cfm_graph_cfg.get("extra_graph_batches") or ()),
                    )
                    logger.info(
                        "Whole-Euler CFM device graph enabled "
                        "(max_graphs=%d, max_serial_batch=%d, max_graph_batch=%s, "
                        "micro_batch_size=%d, query_bucket_frames=%s, offset_bucket_frames=%d, "
                        "fused_body=%s, precomputed_modulation=%s)",
                        max_graphs,
                        max_serial_batch,
                        str(max_graph_batch),
                        micro_batch_size,
                        str(query_bucket_frames),
                        self._whole_euler_graph_wrapper.offset_bucket_frames,
                        self._ragged_fused_body,
                        self._whole_euler_graph_wrapper.modulation_fn is not None,
                    )
                elif enable_whole_euler:
                    logger.info("Whole-Euler CFM device graph disabled because TensorRT stepper is configured")
                self._cfm_graph_wrapper = CFMGraphWrapper(
                    graph_fn=estimator.blocks_forward_chunk,
                    max_graphs=max_graphs,
                )
                logger.info("CFM device graph enabled (max_graphs=%d)", max_graphs)
            else:
                logger.info(
                    "CFM device graph is disabled on device type %s",
                    flow_parameter.device.type if flow_parameter is not None else "unknown",
                )
        # mel-frame bucket size for the CFM device graph path. Pad each decode
        # chunk up to a multiple of this many frames so the graph cache key
        # space stays small (0 disables bucketing, e.g. when graphs are off).
        self._cfm_graph_bucket_frames = (
            int(cfm_graph_cfg.get("bucket_frames", 0))
            if (
                self._cfm_graph_wrapper is not None
                or self._whole_euler_graph_wrapper is not None
                # NPU has no wrappers; the platform runner is keyed by this flag.
                or self._cfm_graph_enabled
            )
            else 0
        )
        if self._cfm_graph_bucket_frames > 1:
            logger.info(
                "CFM device graph bucketing enabled (bucket_frames=%d)",
                self._cfm_graph_bucket_frames,
            )
        # Device copies of the DiT timestep-embedding frequency table.
        self._timestep_freqs: dict[tuple[Any, ...], torch.Tensor] = {}
        self._prompt_features: dict[tuple[str, str], PromptFeatures] = {}
        self._setup_cache_size = setup_cache_size
        self._setup_host_cache_size = int(setup_host_cache_size)
        if self._setup_host_cache_size < 0 or (self._setup_host_cache_size and setup_cache_size == 0):
            raise ValueError("Host setup cache needs a nonnegative budget and at least one device slot")
        self._setup_host_cache = OrderedDict()
        self._setup_cache: OrderedDict[tuple[tuple[str, str], int], BatchedToken2WavState] = OrderedDict()
        self._active_setups: WeakValueDictionary[tuple[tuple[str, str], int], BatchedToken2WavState] = (
            WeakValueDictionary()
        )
        self._active_setup_hits = 0

    def _sync_solve_timing(self, device: torch.device) -> None:
        """Drain ``device`` before/after a timed solve.

        ``time.perf_counter`` around an async launch measures the enqueue,
        not the solve: a CUDA graph replay and most eager kernels return as
        soon as the work is queued. With the stats enabled (a debug knob)
        synchronize the tensor's device so ``duration`` is real device time.
        A CPU host has nothing to drain. A backend that reports no
        accelerator, or one whose synchronize is not implemented (older
        torch_npu), keeps the enqueue timing rather than failing the solve.
        """
        if not self._solve_stats.enabled or device.type == "cpu":
            return
        if not torch.accelerator.is_available():
            return
        try:
            torch.accelerator.synchronize(device)
        except NotImplementedError:
            # Only an unimplemented sync degrades to enqueue timing. A real
            # device error -- an async kernel fault surfacing at this sync --
            # must propagate so it is attributed to the solve that caused it.
            logger.warning_once(
                "accelerator sync is not implemented for %s; solve timing keeps enqueue time",
                device.type,
            )

    def _hift_inference(
        self,
        mel: torch.Tensor,
        source_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if int(mel.shape[2]) == 0:
            # No frames, no samples: HiFT itself cannot run on an empty mel.
            return empty_hift_outputs(mel)
        self._sync_solve_timing(mel.device)
        started = time.perf_counter()
        if self.hift_graph_wrapper is None:
            result = self.hift.inference(mel, source_cache)
        else:
            result = self.hift_graph_wrapper.replay(mel, source_cache)
        self._sync_solve_timing(mel.device)
        self._solve_stats.record(
            "hift",
            batch=int(mel.shape[0]),
            frames=int(mel.shape[2]),
            duration=time.perf_counter() - started,
        )
        return result

    @staticmethod
    def _hift_cache_batch(states: list[BatchedToken2WavState], name: str) -> torch.Tensor:
        if len(states) == 1:
            return states[0].hift_cache[name]
        return torch.cat([state.hift_cache[name] for state in states], dim=0)

    def _hift_from_parts(
        self, old_mel: torch.Tensor, chunk_mel: torch.Tensor, source_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cfm_npu_float16:
            # HiFT and its graph inputs still use the original mel dtype.
            chunk_mel = chunk_mel.to(dtype=old_mel.dtype)
        outputs = None
        if self.hift_graph_wrapper is not None:
            outputs = self.hift_graph_wrapper.replay_from_parts(old_mel, chunk_mel, source_cache)
        if outputs is None:
            mel = torch.cat((old_mel, chunk_mel), dim=2)
            speech, source = self._hift_inference(mel, source_cache)
            return speech, source, mel[..., -self.mel_cache_len :].detach()
        speech, source = outputs
        total_frames = int(old_mel.shape[2] + chunk_mel.shape[2])
        keep = min(self.mel_cache_len, total_frames) if self.mel_cache_len else total_frames
        if keep <= chunk_mel.shape[2]:
            next_mel = chunk_mel[..., chunk_mel.shape[2] - keep :]
        else:
            next_mel = torch.cat((old_mel[..., -(keep - chunk_mel.shape[2]) :], chunk_mel), dim=2)
        return speech, source, next_mel.detach()

    def prefetch_prompt_cpu(self, prompt_cache_id: str, prompt_wav: str, workers: int) -> bool:
        """Queue bounded CPU extraction; accelerator work stays on the caller."""
        if workers <= 0 or torch.get_default_dtype() != torch.float32:
            return False
        if not callable(getattr(self._token2wav, "_prepare_prompt_cpu", None)):
            return False
        key = (prompt_cache_id, prompt_wav)
        if key in self._prompt_features:
            return False
        if not hasattr(self, "_cpu_prompt_futures"):
            self._cpu_prompt_futures = {}
            self._cpu_prompt_pool = ThreadPoolExecutor(max_workers=min(workers, 32))
        if key in self._cpu_prompt_futures or len(self._cpu_prompt_futures) >= 32:
            return False

        def extract():
            with torch.inference_mode():
                if torch.get_default_dtype() != torch.float32:
                    return None
                return self._token2wav._prepare_prompt_cpu(prompt_wav)

        self._cpu_prompt_futures[key] = self._cpu_prompt_pool.submit(extract)
        if not getattr(self, "_cpu_prefetch_submitted_logged", False):
            logger.debug("[CPU prefetch] queued reference features with %d workers", min(workers, 32))
            self._cpu_prefetch_submitted_logged = True
        return True

    def _reference_acoustic_window(self, tokens: torch.Tensor, mels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        width = getattr(self, "_acoustic_reference_frames", 0)
        if not width or tokens.shape[1] <= width:
            return tokens, mels
        upsample = int(self.flow.up_rate)
        if mels.shape[1] != tokens.shape[1] * upsample:
            return tokens, mels
        energy = mels.float().mul(2).exp().mean(dim=-1).reshape(*tokens.shape, upsample).mean(-1)
        voiced = (energy > energy.amax(dim=1, keepdim=True) * 1e-4).float()
        start = voiced.unfold(1, width, 1).sum(-1).argmax(-1, keepdim=True)
        code_index = start + torch.arange(width, device=tokens.device)
        mel_index = start * upsample + torch.arange(width * upsample, device=mels.device)
        return tokens.gather(1, code_index), mels.gather(1, mel_index.unsqueeze(-1).expand(-1, -1, mels.shape[-1]))

    def _store_reference(self, key: tuple[str, str], speech_tokens, speaker_embedding, mels) -> PromptFeatures:
        speech_tokens, mels = self._reference_acoustic_window(speech_tokens, mels)
        feature = PromptFeatures(key, speech_tokens, speaker_embedding, mels)
        self._prompt_features[key] = feature
        return feature

    def _store_batched_references(self, keys, codes, embeddings, prompts, up_rate: int) -> None:
        prompts = F.pad(prompts, (0, 0, 0, codes.shape[1] * up_rate - prompts.shape[1]), mode="replicate")
        codes, prompts = self._reference_acoustic_window(codes, prompts)
        for row, key in enumerate(keys):
            self._store_reference(key, codes[row : row + 1], embeddings[row : row + 1], prompts[row : row + 1])

    def prepare_prompt(self, prompt_cache_id: str, prompt_wav: str) -> PromptFeatures:
        cache_key = (prompt_cache_id, prompt_wav)
        cached = self._prompt_features.get(cache_key)
        if cached is None:
            # The generation runner may wrap model.forward in bf16 autocast,
            # and vLLM constructs the model under a bf16 default dtype, while
            # S3Tokenizer prompt extraction uses fp32 convolution weights.
            previous_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float32)
                with _autocast_disabled(self.speech_window.device):
                    pending = getattr(self, "_cpu_prompt_futures", {}).pop(cache_key, None)
                    if (
                        pending is None
                        and prompt_cache_id.startswith("runtime-ref-")
                        and getattr(self, "_normalized_reference_graph", None) is not None
                        and self._prepare_normalized_cuda_references([cache_key])
                    ):
                        return self._prompt_features[cache_key]
                    cpu_features = pending.result() if pending is not None else None
                    if cpu_features is None:
                        values = self._token2wav._prepare_prompt(prompt_wav)
                    else:
                        values = self._token2wav._prepare_prompt(prompt_wav, cpu_features=cpu_features)
                        if not getattr(self, "_cpu_prefetch_consumed_logged", False):
                            logger.debug("[CPU prefetch] consumed background reference features")
                            self._cpu_prefetch_consumed_logged = True
            finally:
                torch.set_default_dtype(previous_dtype)
            cached = self._store_reference(cache_key, values[0], values[2], values[3])
        return cached

    def _prepare_normalized_cuda_references(self, keys):
        from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import _h2d_async

        from .reference_dsp import read_normalized_references, reference_dsp_24k

        device = self.speech_window.device
        core = self._token2wav._core
        if any(key in getattr(self, "_cpu_prompt_futures", {}) for key in keys):
            return False
        waves = read_normalized_references(keys)
        if waves is None:
            return False
        combined = getattr(self, "_normalized_reference_graph", None)
        if combined is not None and combined.accepts(len(waves), waves[0].numel()):
            wave = _h2d_async(torch.stack(waves), device)
            codes, embeddings, prompt = combined(wave)
            self._store_batched_references(keys, codes, embeddings, prompt, core.flow.up_rate)
            return True
        mel, lengths, speaker, prompt = reference_dsp_24k(waves, device)
        codes, _, stream = core._s3_cuda_graph.submit(mel, lengths)
        embeddings = core._spk_model.encode_batch(speaker)
        if stream is not None:
            torch.cuda.current_stream(device).wait_stream(stream)
        self._store_batched_references(keys, codes, embeddings, prompt, core.flow.up_rate)
        return True

    @torch.inference_mode()
    def warm_reference_tokenizer(self, *, samples: int, max_rows: int) -> None:
        device = self.speech_window.device
        if device.type != "cuda" or torch.version.hip is not None or max_rows < 1 or not 1920 <= samples <= 30 * 24000:
            return
        from .reference_audio_graph import NormalizedReferenceCudaGraph, SpeakerCudaGraph
        from .reference_dsp import reference_dsp_24k

        core = self._token2wav._core
        tokenizer = core._s3_cuda_graph
        if tokenizer is None or not isinstance(core._spk_model, SpeakerCudaGraph):
            return
        with set_default_torch_dtype(torch.float32), _autocast_disabled(device):
            if getattr(self, "_capture_reference_frontend", False):
                combined = NormalizedReferenceCudaGraph(tokenizer, core._spk_model, samples, max_rows)
                for rows in range(1, combined.max_rows + 1):
                    batch = torch.zeros((rows, samples), dtype=torch.float32, device=device)
                    for _ in range(combined.graph.min_capture_calls):
                        combined(batch)
                self._normalized_reference_graph = combined
                logger.info("MiniCPM-o joint reference frontend warmup: %s", combined.graph.get_cumulative_stats())
                return
            waveform = torch.zeros(samples, device="cpu", dtype=torch.float32)
            for rows in sorted({1, max_rows}):
                mels, lengths, _, _ = reference_dsp_24k([waveform] * rows, device)
                for _ in range(tokenizer.graph.min_capture_calls):
                    _, _, stream = tokenizer.submit(mels, lengths)
                    if stream is not None:
                        torch.cuda.current_stream(device).wait_stream(stream)
        logger.info("MiniCPM-o reference tokenizer warmup: %s", tokenizer.graph.get_cumulative_stats())

    def prepare_prompt_batch(self, keys: list[tuple[str, str]], maximum: int) -> None:
        """Populate the existing prompt cache using equal-shape CUDA reference batches."""
        from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import _S3_MAX_FRAMES, _h2d_async

        from .reference_audio_graph import SpeakerCudaGraph

        missing = [key for key in dict.fromkeys(keys) if key not in self._prompt_features]
        if not missing or maximum < 2 or self.speech_window.device.type != "cuda":
            return
        core = self._token2wav._core
        if core._s3_cuda_graph is None or not isinstance(core._spk_model, SpeakerCudaGraph):
            return
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            with _autocast_disabled(self.speech_window.device):
                for start in range(0, len(missing), maximum):
                    group = missing[start : start + maximum]
                    if torch.version.hip is None and self._prepare_normalized_cuda_references(group):
                        continue
                    if len(group) == 1:
                        continue
                    if getattr(self, "_reference_frontend_workers", None) is None:
                        self._reference_frontend_workers = ThreadPoolExecutor(
                            max_workers=maximum, thread_name_prefix="minicpm-ref-frontend"
                        )
                    futures = [
                        getattr(self, "_cpu_prompt_futures", {}).pop(key, None)
                        or self._reference_frontend_workers.submit(core._prepare_prompt_cpu, key[1])
                        for key in group
                    ]
                    inputs = []
                    for future, key in zip(futures, group, strict=True):
                        cpu = future.result()
                        if cpu is None:
                            cpu = core._prepare_prompt_cpu(key[1])
                        inputs.append(cpu)
                    shapes = {tuple(t.shape for t in item) for item in inputs}
                    if len(shapes) != 1 or inputs[0][0].shape[-1] > _S3_MAX_FRAMES:
                        for key, cpu in zip(group, inputs, strict=True):
                            values = core._prepare_prompt(key[1], cpu_features=cpu)
                            self._store_reference(key, values[0], values[2], values[3])
                        continue
                    mel, length, fbank, prompt = zip(*inputs, strict=True)
                    device = self.speech_window.device
                    codes, _ = core._quantize_s3_graph(
                        _h2d_async(torch.cat(mel), device), _h2d_async(torch.cat(length), device)
                    )
                    embeddings = core._spk_model.encode_batch(_h2d_async(torch.stack(fbank), device))
                    self._store_batched_references(
                        group, codes, embeddings, _h2d_async(torch.stack(prompt), device), core.flow.up_rate
                    )
        finally:
            torch.set_default_dtype(previous_dtype)

    def close(self) -> None:
        """Release background reference-feature workers."""
        for attr in ("_reference_frontend_workers", "_cpu_prompt_pool"):
            pool = getattr(self, attr, None)
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
                setattr(self, attr, None)

    def evict_prompt(self, prompt_cache_id: str, prompt_wav: str) -> None:
        """Release all cached artifacts associated with one prompt."""
        prompt_key = (prompt_cache_id, prompt_wav)
        pending = getattr(self, "_cpu_prompt_futures", {}).pop(prompt_key, None)
        if pending is not None and not pending.cancel():
            # The caller may unlink the WAV immediately after eviction.
            try:
                pending.result()
            except Exception:
                logger.debug("Abandoned reference extraction failed", exc_info=True)
        self._prompt_features.pop(prompt_key, None)
        getattr(self, "_prompt_att_caches", {}).pop(prompt_key, None)
        getattr(self, "_prompt_att_generations", {}).pop(prompt_key, None)
        getattr(self, "_prompt_att_verified", {}).pop(prompt_key, None)
        getattr(self, "_prompt_att_rejected", set()).discard(prompt_key)
        for cache in (getattr(self, "_active_setups", {}), self._setup_cache, self._setup_host_cache):
            for setup_key in tuple(cache):
                if setup_key[0] == prompt_key:
                    cache.pop(setup_key, None)

    @staticmethod
    def _repeat_prompt(features: PromptFeatures, batch_size: int) -> tuple[torch.Tensor, ...]:
        return (
            features.speech_tokens.expand(batch_size, -1),
            features.speaker_embedding.expand(batch_size, -1),
            features.mels.expand(batch_size, -1, -1),
        )

    def _project_speakers(self, speakers: torch.Tensor) -> torch.Tensor:
        """``spk_embed_affine_layer(normalize(speakers))`` with M=1, independent of the batch size.

        Rows expand one prompt speaker, so one row is projected: M=1 and M>=2
        GEMMs round differently (~6e-8), moving a row's CFM mel by ~1e-3.
        """
        if speakers.shape[0] > 1 and speakers.stride(0) == 0:
            projected = self.flow.spk_embed_affine_layer(F.normalize(speakers[:1], dim=1))
            return projected.expand(speakers.shape[0], -1).contiguous()
        return self.flow.spk_embed_affine_layer(F.normalize(speakers, dim=1))

    def _project_prompt_speaker(self, feature: PromptFeatures) -> torch.Tensor:
        if feature.projected_speaker is not None:
            return feature.projected_speaker
        projected = self._project_speakers(feature.speaker_embedding)
        if self._prompt_features.get(feature.cache_key) is feature:
            self._prompt_features[feature.cache_key] = replace(feature, projected_speaker=projected)
        return projected

    def _batch_conditioning(
        self, features: PromptFeatures | list[PromptFeatures], batch_size: int
    ) -> tuple[list[int], torch.Tensor]:
        if isinstance(features, PromptFeatures):
            with self._autocast(features.speaker_embedding.device):
                projected = self._project_prompt_speaker(features).expand(batch_size, -1).contiguous()
            return [int(features.mels.shape[1])] * batch_size, projected
        if len(features) != batch_size:
            raise ValueError("conditioning and token batches must have the same size")
        # Project each voice with M=1, matching independent generation's rounding.
        with self._autocast(features[0].speaker_embedding.device):
            projected = torch.cat([self._project_prompt_speaker(feature) for feature in features])
        return [int(feature.mels.shape[1]) for feature in features], projected

    def _cfm_autocast(self, device: torch.device):
        # NPU weights and inputs are already cast before eager execution and graph capture.
        if self._cfm_only_float16 and device.type == "cuda":
            return torch.amp.autocast(device.type, dtype=torch.float16)
        return self._autocast(device)

    def _autocast(self, device: torch.device):
        if device.type != "cuda":
            return nullcontext()
        if not self.float16:
            return torch.amp.autocast("cuda", enabled=False)
        return torch.amp.autocast(
            "cuda",
            dtype=torch.float16,
        )

    def _pre_lookahead_len(self) -> int | None:
        """Right-context width of the encoder's pre-lookahead convolution.

        ``None`` when the encoder does not expose one, so callers keep working
        against encoder implementations without that layer.
        """
        layer = getattr(self.flow.encoder, "pre_lookahead_layer", None)
        width = getattr(layer, "pre_lookahead_len", None)
        return int(width) if width is not None else None

    def _relpos_max_pos(self) -> int:
        embed = getattr(self.flow.encoder, "embed", None)
        pe = getattr(embed, "pe", None)
        if isinstance(pe, torch.Tensor) and pe.numel() > 0:
            return max(1, int(pe.size(1) // 2))
        return _DEFAULT_RELPOS_MAX_POS

    def _upsample_stride(self) -> int:
        stride = getattr(getattr(self.flow.encoder, "up_layer", None), "stride", None)
        return max(1, int(stride)) if stride is not None else 2

    def _trim_conformer_cache(self, cache: torch.Tensor, prompt_len: int) -> torch.Tensor:
        suffix = self._flow_cache_suffix
        if isinstance(cache, (ResidentAttCache, PromptBackedAttCache, StreamingAttCache)):
            return _trim_streaming_cache(cache, prompt_len, suffix)
        frames = cache.size(-2)
        split = len(self.flow.encoder.encoders)
        if split:
            prompt_len += prompt_len & 1
            suffix += suffix & 1
        keep = prompt_len + suffix
        if frames <= keep:
            return cache
        trimmed = cache.new_empty((*cache.shape[:-2], keep, cache.size(-1)))
        _copy_frame_segments(trimmed[split:], cache[split:], [(0, prompt_len), (frames - suffix, suffix)])
        if split:
            if frames % 2:
                _copy_frame_segments(trimmed[:split], cache[:split], [(0, prompt_len), (frames - suffix, suffix)])
            else:
                half = frames // 2
                low = cache[:split, ..., :half, :].unsqueeze(-3)
                copies = trimmed[:split].unflatten(-2, (2, keep // 2))
                _copy_frame_segments(copies, low, [(0, prompt_len // 2), (half - suffix // 2, suffix // 2)])
        return trimmed

    def _max_encode_token_frames(self, states: list[BatchedToken2WavState]) -> int:
        att = states[0].flow_cache.get("conformer_att_cache") if states else None
        offset1 = int(att.shape[3] // 2) if att is not None else 0
        lookahead = self._pre_lookahead_len() or 0
        return relpos_encode_token_budget(
            max_pos=self._relpos_max_pos(),
            stride=self._upsample_stride(),
            cache_offset=offset1,
            lookahead=lookahead,
        )

    def _ensure_relpos_pe(self, tokens: torch.Tensor, att_cache: torch.Tensor | None) -> None:
        """Grow CosyVoice RelPos PE before ``forward_chunk``, which never calls extend_pe."""
        embed = getattr(self.flow.encoder, "embed", None)
        extend_pe = getattr(embed, "extend_pe", None)
        if not callable(extend_pe):
            return
        offset1 = int(att_cache.shape[3] // 2) if att_cache is not None else 0
        lookahead = self._pre_lookahead_len() or 0
        needed = offset1 * self._upsample_stride() + self._upsample_stride() * (int(tokens.shape[1]) + lookahead + 1)
        extend_pe(tokens.new_zeros((1, max(needed, 1))))

    def _encode_chunk(
        self,
        tokens: torch.Tensor,
        *,
        last_chunk: bool,
        cnn_cache: torch.Tensor | None,
        att_cache: torch.Tensor | None,
        precaptured_checked: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_relpos_pe(tokens, att_cache)
        if not self.flow.training and not torch.is_grad_enabled():
            precaptured = None if precaptured_checked else getattr(self, "_encoder_graphs", None)
            if precaptured is not None and not last_chunk and cnn_cache is not None and att_cache is not None:
                outputs = precaptured.run(tokens, cnn_cache.split(1, dim=0), att_cache.split(1, dim=1))
                if outputs is not None:
                    # These caches outlive the next replay of the shared arena.
                    return tuple(value.clone() for value in outputs)
            dynamic = getattr(self, "_chunk_encoder_graph", None)
            if dynamic is not None:
                return dynamic(
                    tokens,
                    last_chunk=last_chunk,
                    cnn_cache=cnn_cache,
                    att_cache=att_cache,
                    position_tables=self._encoder_position_tables(),
                    shared_checked=precaptured_checked or precaptured is dynamic,
                )
        return self._encode_chunk_eager(tokens, last_chunk=last_chunk, cnn_cache=cnn_cache, att_cache=att_cache)

    def _encoder_position_tables(self) -> tuple[torch.Tensor, ...]:
        # Only dynamic replay needs this signature. Precaptured hits skip it.
        modules = getattr(self, "_encoder_position_modules", None)
        if modules is None:
            modules = tuple(module for module in self.flow.encoder.modules() if hasattr(module, "pe"))
            self._encoder_position_modules = modules
        return tuple(module.pe for module in modules if isinstance(module.pe, torch.Tensor))

    def _encode_chunk_eager(
        self,
        tokens,
        *,
        last_chunk,
        cnn_cache,
        att_cache,
        new_cnn_out: torch.Tensor | None = None,
        new_att_out: torch.Tensor | None = None,
    ):
        embedded = self.flow.input_embedding(tokens)
        encoder = self.flow.encoder
        if (
            not last_chunk
            and new_att_out is not None
            and new_cnn_out is not None
            and att_cache is not None
            and cnn_cache is not None
            and type(encoder).__name__ == "UpsampleConformerEncoderV2"
            and hasattr(encoder, "encoders")
            and hasattr(encoder, "up_encoders")
            and hasattr(encoder, "pre_lookahead_layer")
            and hasattr(encoder, "up_layer")
            and int(getattr(encoder.up_layer, "stride", 0)) == 2
            and att_cache.ndim == 5
            and int(att_cache.shape[3]) % 2 == 0
            and cnn_cache.ndim == 3
            and int(cnn_cache.shape[2]) == 2 + int(encoder.up_layer.stride) * 2
            and len(encoder.encoders) + len(encoder.up_encoders) == int(att_cache.shape[0])
            and new_att_out.ndim == 5
            and new_att_out.dtype == att_cache.dtype
            and new_att_out.device == att_cache.device
            and new_att_out.shape[:3] == att_cache.shape[:3]
            and new_att_out.shape[4] == att_cache.shape[4]
            and int(new_att_out.shape[3])
            == 2
            * (int(att_cache.shape[3]) // 2 + int(tokens.shape[1]) - int(encoder.pre_lookahead_layer.pre_lookahead_len))
            and new_att_out.untyped_storage().data_ptr() != att_cache.untyped_storage().data_ptr()
            and new_cnn_out.shape == cnn_cache.shape
            and new_cnn_out.dtype == cnn_cache.dtype
            and new_cnn_out.device == cnn_cache.device
            and new_cnn_out.untyped_storage().data_ptr() != cnn_cache.untyped_storage().data_ptr()
            and not any(
                getattr(m, "_forward_pre_hooks", None) or getattr(m, "_forward_hooks", None)
                for m in (encoder, encoder.embed, encoder.pre_lookahead_layer, encoder.up_layer, encoder.up_embed)
            )
        ):
            # Direct-to-arena continuation path matching UpsampleConformerEncoderV2.forward_chunk
            # bit-for-bit while eliminating intermediate stack/repeat/cat/copy_ (~1.77 GB HBM traffic).
            split = len(encoder.encoders)
            offset1 = int(att_cache.shape[3]) // 2
            att_cache1 = att_cache[:split, :, :, :offset1]
            att_cache2 = att_cache[split:]
            cnn_cache1 = cnn_cache[:, :, :2]
            cnn_cache2 = cnn_cache[:, :, 2:]
            xs, _, _ = encoder.embed(embedded, None)
            xs, new_cnn_cache1 = encoder.pre_lookahead_layer.forward_chunk(xs, cache=cnn_cache1)
            new_offset1 = offset1 + int(xs.shape[1])
            pos_emb = encoder.embed.position_encoding(offset=None, size=new_offset1)
            chunk_masks = torch.zeros((0, 0, 0))

            def _run_layer_block(layers: Any, src_att: torch.Tensor, dst_att: torch.Tensor, mask: torch.Tensor) -> None:
                nonlocal xs
                for idx, layer in enumerate(layers):
                    dst = dst_att[idx]
                    self_attn = getattr(layer, "self_attn", None)
                    has_out_hook = getattr(self_attn, "_history_out_supported", False)
                    if has_out_hook:
                        self_attn._history_out = dst
                    try:
                        xs, _, this_new_att, _ = layer(xs, mask, pos_emb, att_cache=src_att[idx])
                    finally:
                        if has_out_hook:
                            self_attn._history_out = None
                    if this_new_att.data_ptr() != dst.data_ptr() or this_new_att.stride() != dst.stride():
                        dst.copy_(this_new_att)

            _run_layer_block(encoder.encoders, att_cache1, new_att_out[:split, :, :, :new_offset1], chunk_masks)
            if split:
                new_att_out[:split, :, :, new_offset1:].copy_(new_att_out[:split, :, :, :new_offset1])
            xs = xs.transpose(1, 2).contiguous()
            xs, _, new_cnn_cache2 = encoder.up_layer.forward_chunk(xs, None, cache=cnn_cache2)
            xs = xs.transpose(1, 2).contiguous()
            xs, _, _ = encoder.up_embed(xs, None)
            pos_emb = encoder.embed.position_encoding(
                offset=None, size=offset1 * encoder.up_layer.stride + int(xs.shape[1])
            )
            _run_layer_block(
                encoder.up_encoders, att_cache2, new_att_out[split:], torch.zeros((0, 0, 0), dtype=torch.bfloat16)
            )
            if encoder.normalize_before:
                xs = encoder.after_norm(xs)
            torch.cat((new_cnn_cache1, new_cnn_cache2), dim=2, out=new_cnn_out)
            return self.flow.encoder_proj(xs), new_cnn_out, new_att_out
        hidden, new_cnn, new_att = encoder.forward_chunk(
            xs=embedded,
            last_chunk=last_chunk,
            cnn_cache=cnn_cache,
            att_cache=att_cache,
        )
        return self.flow.encoder_proj(hidden), new_cnn, new_att

    def _forward_padded_flow_encoder(
        self, tokens, convolution, low_history, high_history, lengths, valid_lengths, offsets, *, terminal_only=False
    ) -> tuple[torch.Tensor, ...] | torch.Tensor:
        encoder = self.flow.encoder
        lookahead = encoder.pre_lookahead_layer
        stride = encoder.up_layer.stride
        width = tokens.shape[1]
        history = high_history.shape[3]
        x, _, _ = encoder.embed(self.flow.input_embedding(tokens), None)
        real_tokens = torch.arange(width, device=x.device)[None, :] < lengths[:, None]
        embedded = torch.where(real_tokens[..., None], x, 0.0)
        x = F.pad(embedded, (0, 0, 0, lookahead.pre_lookahead_len))
        cnn_low = F.leaky_relu(lookahead.conv1(x.transpose(1, 2).contiguous()))
        x = lookahead.conv2(torch.cat((convolution[:, :, :2], cnn_low), dim=2))
        x = x.transpose(1, 2).contiguous() + embedded

        low_end = history // stride + width
        positions = encoder.embed.position_encoding(offset=None, size=low_end)
        columns = torch.arange(low_end, device=x.device)[None, None, :]
        mask = (columns >= (offsets // stride)[:, None, None]) & (
            columns < (history // stride + valid_lengths)[:, None, None]
        )
        next_low = []
        for layer, previous in zip(encoder.encoders, low_history, strict=True):
            x, _, updated, _ = layer(x, mask, positions, att_cache=previous)
            if not terminal_only:
                next_low.append(updated)

        upsample = encoder.up_layer
        cnn_high = F.interpolate(x.transpose(1, 2).contiguous(), scale_factor=upsample.scale_factor, mode="nearest")
        x = upsample.conv(torch.cat((convolution[:, :, 2:], cnn_high), dim=2))
        x, _, _ = encoder.up_embed(x.transpose(1, 2).contiguous(), None)
        high_end = history + width * stride
        positions = encoder.embed.position_encoding(offset=None, size=high_end)
        columns = torch.arange(high_end, device=x.device)[None, None, :]
        mask = (columns >= offsets[:, None, None]) & (columns < (history + valid_lengths * stride)[:, None, None])
        next_high = []
        for layer, previous in zip(encoder.up_encoders, high_history, strict=True):
            x, _, updated, _ = layer(x, mask, positions, att_cache=previous)
            if not terminal_only:
                next_high.append(updated)
        x = encoder.after_norm(x) if encoder.normalize_before else x
        hidden = self.flow.encoder_proj(x)
        if terminal_only:
            return hidden
        return hidden, cnn_low, cnn_high, torch.stack(next_low), torch.stack(next_high)

    def _encode_padded_flow_chunks(
        self,
        tokens: list[torch.Tensor],
        states: list[BatchedToken2WavState],
        last_chunks: list[bool],
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        runner = self._padded_flow_encoder
        assert runner is not None and 1 <= len(tokens) == len(states) <= 4
        real_rows = len(tokens)
        tokens = tokens + [tokens[-1]] * (4 - real_rows)
        states = states + [states[-1]] * (4 - real_rows)
        last_chunks = last_chunks + [last_chunks[-1]] * (4 - real_rows)
        split = len(self.flow.encoder.encoders)
        history = self._padded_flow_history
        width = self._chunk_encoder_steady_width
        caches = [state.flow_cache["conformer_att_cache"] for state in states]
        lengths = [int(value.numel()) for value in tokens]
        lookahead = self.flow.encoder.pre_lookahead_layer.pre_lookahead_len
        valid_lengths = [
            length if last else length - lookahead for length, last in zip(lengths, last_chunks, strict=True)
        ]
        offsets = [history - int(cache.shape[3]) for cache in caches]

        padded = torch.stack([F.pad(value, (0, width - length)) for value, length in zip(tokens, lengths, strict=True)])
        convolution = torch.cat([state.flow_cache["conformer_cnn_cache"] for state in states])
        low = torch.cat(
            [
                F.pad(cache[:split, :, :, : cache.shape[3] // 2], (0, 0, offset // 2, 0))
                for cache, offset in zip(caches, offsets, strict=True)
            ],
            dim=1,
        )
        high = torch.cat(
            [F.pad(cache[split:], (0, 0, offset, 0)) for cache, offset in zip(caches, offsets, strict=True)],
            dim=1,
        )
        with self._autocast(padded.device):
            hidden, cnn_low, cnn_high, low, high = runner.run(
                "padded_flow_chunks",
                (
                    padded,
                    convolution,
                    low,
                    high,
                    index_to_device(lengths, padded.device),
                    index_to_device(valid_lengths, padded.device),
                    index_to_device(offsets, padded.device),
                ),
                (),
                self._forward_padded_flow_encoder,
            )
        result = []
        for row in range(real_rows):
            length, offset = valid_lengths[row], offsets[row]
            lower = low[:, row : row + 1, :, offset // 2 : history // 2 + length].repeat(1, 1, 1, 2, 1)
            upper = high[:, row : row + 1, :, offset : history + length * 2]
            convolution = torch.cat(
                (
                    cnn_low[row : row + 1, :, length - 2 : length],
                    cnn_high[row : row + 1, :, length * 2 - 4 : length * 2],
                ),
                dim=2,
            )
            result.append((hidden[row : row + 1, : length * 2], convolution, torch.cat((lower, upper))))
        return result

    def _precapture_padded_flow_encoder(self, cnn: torch.Tensor, att: torch.Tensor) -> int:
        history = self._padded_flow_history
        if not history or self._padded_flow_encoder is not None or self._upsample_stride() != 2:
            return 0
        from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

        runner = NPUExactGraphRunner(
            max_graphs=1,
            component_name="MiniCPM-o padded mixed-chunk Flow Encoder",
            disable_config_hint="remove code2wav_encoder_padded_flow_history",
        )
        if not runner.is_supported():
            return 0
        rows = 4
        split = len(self.flow.encoder.encoders)
        width = self._chunk_encoder_steady_width
        tokens = torch.zeros((rows, width), device=att.device, dtype=torch.long)
        convolution = cnn.expand(rows, -1, -1).contiguous()
        probe = att.new_zeros((att.shape[0], 1, att.shape[2], history, att.shape[4]))
        self._ensure_relpos_pe(tokens, probe)
        self._padded_flow_position_tables = self._encoder_position_tables()
        low = att.new_zeros((split, rows, att.shape[2], history // 2, att.shape[4]))
        high = att.new_zeros((att.shape[0] - split, rows, att.shape[2], history, att.shape[4]))
        runner.run(
            "padded_flow_chunks",
            (
                tokens,
                convolution,
                low,
                high,
                tokens.new_full((rows,), width),
                tokens.new_full((rows,), width),
                tokens.new_zeros(rows),
            ),
            (),
            self._forward_padded_flow_encoder,
        )
        runner.freeze()
        self._padded_flow_encoder = runner
        return runner.stats["captures"]

    def _flow_supports_graphs(self) -> bool:
        flow_parameter = next(self.flow.parameters(), None)
        return flow_parameter is not None and flow_parameter.device.type in {"cuda", "npu"}

    def _build_encoder_graphs(self, config: Mapping[str, Any], connector: Mapping) -> FlowEncoderGraphs | None:
        """``cfm_encoder_cuda_graph`` (default off): exact-shape graphs of the flow encoder's continuation chunk."""
        if not config.get("enabled", False):
            return None
        if not self._flow_supports_graphs():
            logger.info("Flow encoder graph is disabled on this device")
            return None
        encoder = self.flow.encoder
        embed = getattr(encoder, "embed", None)
        lookahead = self._pre_lookahead_len()
        if (
            lookahead is None
            or getattr(encoder, "up_layer", None) is None
            or not isinstance(getattr(getattr(embed, "pos_enc", None), "pe", None), torch.Tensor)
            # ``_ensure_relpos_pe`` would grow such a table between calls.
            or callable(getattr(embed, "extend_pe", None))
        ):
            logger.warning("Flow encoder CUDA Graph needs the CosyVoice2 upsample-conformer encoder; staying eager")
            return None
        # Every ``position_encoding`` slice a graph reads lives in these tables.
        tables = [
            module
            for module in (embed, getattr(encoder, "up_embed", None))
            if isinstance(getattr(getattr(module, "pos_enc", None), "pe", None), torch.Tensor)
        ]
        # Default width: the steady duplex chunk, the left context plus one unit of new frames.
        unit = int(connector.get("initial_codec_chunk_frames", 0) or 0) or int(connector.get("codec_chunk_frames", 25))
        graphs = self._chunk_encoder_graph or FlowEncoderGraphs(
            functools.partial(self._encode_chunk_eager, last_chunk=False),
            chunk_forward=self._encode_chunk_eager,
        )
        graphs.rows = tuple(sorted(set(config.get("rows") or [1])))
        graphs.token_widths = tuple(
            sorted(set(config.get("token_widths") or [int(connector.get("codec_left_context_frames", 3)) + unit]))
        )
        graphs.lookahead = lookahead
        graphs.upsample = self._upsample_stride()
        graphs._held_tensors = lambda: tuple(module.pos_enc.pe for module in tables)
        logger.info(
            "Flow encoder CUDA Graph enabled for continuation chunks (rows %s, tokens %s)",
            list(graphs.rows),
            list(graphs.token_widths),
        )
        return graphs

    def _graph_encode(
        self, tokens: torch.Tensor, states: list[BatchedToken2WavState], copy: bool = False, *, last_chunk: bool = False
    ) -> tuple[torch.Tensor, ...] | None:
        """Encoder outputs from the matching arena, valid until its next replay."""
        if last_chunk:
            graphs = getattr(self, "_tail_encoder_graph", None)
            if len(states) != 1:
                return None
        else:
            graphs = self._encoder_graphs
        if graphs is None or self.flow.training or torch.is_grad_enabled():
            return None
        flows = [state.flow_cache for state in states]
        outputs = graphs.run(
            tokens, [flow["conformer_cnn_cache"] for flow in flows], [flow["conformer_att_cache"] for flow in flows]
        )
        return tuple(value.clone() for value in outputs) if outputs is not None and copy else outputs

    @torch.inference_mode()
    def precapture_flow_encoder(self, features: PromptFeatures) -> int:
        """Capture the encoder graphs of every continuation chunk this prompt's streams run; returns the count."""
        graphs = self._encoder_graphs
        if graphs is None or graphs.graphs:
            return 0
        (state,) = self.setup_batch(features, 1)
        cnn, att = state.flow_cache["conformer_cnn_cache"], state.flow_cache["conformer_att_cache"]
        prompt_len = int(features.mels.shape[1])
        keys = graphs.keys_for(start=int(att.shape[3]), prompt_len=prompt_len, suffix=self._flow_cache_suffix)
        torch.accelerator.synchronize(att.device)
        memory_before = _memory_snapshot(att.device)
        with self._autocast(att.device):
            captured = graphs.capture(
                keys,
                cnn_shape=(int(cnn.shape[1]), int(cnn.shape[2])),
                att_layout=(int(att.shape[0]), int(att.shape[2]), int(att.shape[4])),
                hidden_dim=int(self.flow.encoder_proj.out_features),
                dtype=att.dtype,
                device=att.device,
                cnn_dtype=cnn.dtype,
            )
        torch.accelerator.synchronize(att.device)
        logger.info(
            "Captured %d flow encoder CUDA Graphs (cache frames %s): shared buffers %.1f MiB%s",
            captured,
            sorted({key[2] for key in keys}),
            graphs.storage_bytes() / 2**20,
            _format_memory_delta(memory_before, _memory_snapshot(att.device)),
        )
        if captured:
            graphs.capture_on_request = graphs.capture_after_precapture
        return captured

    @torch.inference_mode()
    def precapture_chunk_encoder(
        self,
        features: PromptFeatures,
        *,
        setup_batch_limit: int | None = None,
        extra_features: Sequence[PromptFeatures | None] = (),
        onset_token_widths: Sequence[int] = (),
        b1_onset_token_widths: Sequence[int] = (),
        b1_tail_token_widths: Sequence[int] = (),
    ) -> int:
        """Precapture continuation graphs into the shared FlowEncoderGraphs arena.

        CUDA and NPU use the same keys, storage layouts and startup admission.
        Requests replay startup shapes; optional exact-shape admission covers
        repeated tail and prompt shapes outside the shared arena.
        Onset widths apply only at the initial history.
        """
        graph = self._chunk_encoder_graph
        if graph is None or not self._flow_supports_graphs() or torch.version.hip is not None or not graph.max_graphs:
            return 0
        if graph.graphs:
            graph.capture_on_request = graph.capture_after_precapture
            return 0
        if graph.exact_graphs:
            return 0
        lookahead = self._pre_lookahead_len()
        if lookahead is None:
            return 0
        widths = tuple(width for width in self._chunk_encoder_token_widths if width > lookahead)
        if not widths:
            return 0
        if not graph.rows:
            return 0
        onset_widths = {int(w) for w in onset_token_widths if int(w) > lookahead}
        b1_onset_widths = {int(w) for w in b1_onset_token_widths if int(w) > lookahead}
        b1_tail_widths = sorted({int(w) for w in b1_tail_token_widths if int(w) > 0})
        graph.token_widths = widths
        graph.lookahead = lookahead
        graph.upsample = self._upsample_stride()
        graph._held_tensors = self._encoder_position_tables
        (state,) = self.setup_batch(features, 1)
        cnn = state.flow_cache["conformer_cnn_cache"]
        att = state.flow_cache["conformer_att_cache"]
        prompt_specs = {(int(att.shape[3]), int(features.mels.shape[1]))}
        for extra in extra_features:
            if extra is None or extra is features:
                continue
            (extra_state,) = self.setup_batch(extra, 1)
            extra_att = extra_state.flow_cache["conformer_att_cache"]
            prompt_specs.add((int(extra_att.shape[3]), int(extra.mels.shape[1])))
        all_keys: set[tuple[int, int, int]] = set()
        steady_frames = set()
        split = bool(getattr(getattr(self.flow, "encoder", None), "encoders", ()))
        for start, prompt_len in prompt_specs:
            if split:
                prompt_len += prompt_len & 1  # Match _trim_conformer_cache's two-rate history.
            all_keys.update(graph.keys_for(start=start, prompt_len=prompt_len, suffix=self._flow_cache_suffix))
            steady = prompt_len + self._flow_cache_suffix
            steady_frames.add(steady)
            for onset_w in onset_widths:
                all_keys.update((rows, onset_w, start) for rows in graph.rows)
                next_att = min(start + graph.output_frames(onset_w), steady)
                all_keys.update(graph.keys_for(start=next_att, prompt_len=prompt_len, suffix=self._flow_cache_suffix))
            if 1 in graph.rows and b1_onset_widths:
                all_keys.update((1, onset_w, start) for onset_w in b1_onset_widths)

        def priority(key: tuple[int, int, int]) -> tuple[bool, int, int, int]:
            rows, width, history = key
            return (history not in steady_frames or width not in widths, -history, width, rows)

        keys = sorted(all_keys, key=priority)[: graph.max_graphs]
        if not keys:
            return 0
        max_history = max(key[2] for key in keys)
        terminal_history = max_history + (max_history % 2)
        probe_width = max(
            self._chunk_encoder_steady_width,
            max(widths),
            max(key[1] for key in keys),
            max(b1_tail_widths, default=0),
        )
        probe_history = terminal_history
        if att.device.type == "npu":
            probe_history = max(probe_history, self._padded_flow_history)
        probe = torch.zeros((1, probe_width), dtype=torch.long, device=att.device)
        probe_att = att.new_zeros((*att.shape[:3], probe_history, att.shape[4]))
        self._ensure_relpos_pe(probe, probe_att)
        layouts = {
            "cnn_shape": tuple(cnn.shape[1:]),
            "att_layout": (int(att.shape[0]), int(att.shape[2]), int(att.shape[4])),
            "hidden_dim": int(self.flow.encoder_proj.out_features),
            "dtype": att.dtype,
            "device": att.device,
            "cnn_dtype": cnn.dtype,
        }
        with self._autocast(att.device):
            if (
                att.is_cuda
                and torch.version.hip is None
                and len(keys) >= 2
                # StepAudio2's padded terminal encoder changes valid outputs even in FP32.
                and self.flow.encoder.__class__.__module__.startswith("cosyvoice2.")
                and self._upsample_stride() == 2
                and self._chunk_encoder_steady_width > 0
                and cnn.shape[-1] == 6
            ):
                try:
                    self._terminal_flow_graph = TerminalFlowGraph(
                        self._forward_padded_flow_encoder,
                        cnn=cnn,
                        att=att,
                        split=len(self.flow.encoder.encoders),
                        rows=max(graph.rows),
                        width=self._chunk_encoder_steady_width,
                        history=terminal_history,
                        position_tables=self._encoder_position_tables,
                    )
                except torch.OutOfMemoryError:
                    logger.info("Insufficient memory for masked final-chunk encoder graph")
                else:
                    keys = keys[: graph.max_graphs - 1]
                    logger.info("MiniCPM-o reserved one existing encoder graph slot for terminal chunks")
            if getattr(self, "_terminal_flow_graph", None) is not None and len(keys) >= 2:
                prompt_width = int(features.speech_tokens.shape[1]) + lookahead
                prompt_rows = min(max(graph.rows), setup_batch_limit or max(graph.rows))
                probe_prompt = torch.zeros((prompt_rows, prompt_width), dtype=torch.long, device=att.device)
                try:
                    prompt_captured = graph.capture_prompt(probe_prompt, self._encoder_position_tables())
                except torch.OutOfMemoryError:
                    prompt_captured = False
                if prompt_captured:
                    keys = keys[: graph.max_graphs - 2]
                    logger.info(
                        "MiniCPM-o reserved an encoder graph slot for exact prompt shape %s", tuple(probe_prompt.shape)
                    )
            captured = graph.capture(keys, **layouts)
            if att.device.type == "npu":
                captured_padded_flow = self._precapture_padded_flow_encoder(cnn, att)
                if captured_padded_flow:
                    logger.info("MiniCPM-o Flow Encoder prepared a padded mixed-chunk graph")
            if att.device.type == "npu" and self._precapture_encoder_tails:
                # Finalization zero-pads right context in the real encoder and
                # emits all supplied token frames. Keep tail shapes and storage
                # distinct from the continuation arena.
                tails = FlowEncoderGraphs(
                    functools.partial(self._encode_chunk_eager, last_chunk=True),
                    upsample=graph.upsample,
                    held_tensors=self._encoder_position_tables,
                    terminal=True,
                )
                self._tail_encoder_graph = tails
                prompt_len = int(features.mels.shape[1])
                steady = prompt_len + (prompt_len & 1 if split else 0) + self._flow_cache_suffix
                initial = int(att.shape[3])
                first_full = min(initial + graph.output_frames(max(widths)), steady)
                tail_keys = [
                    (1, width, history)
                    for history in sorted({first_full, steady})
                    for width in range(1, max(widths) + 1)
                ]
                tail_count = tails.capture(tail_keys, **layouts)
                logger.info(
                    "Flow encoder precaptured %d exact NPU tail graphs (history %s, buffers %.1f MiB)",
                    tail_count,
                    sorted({first_full, steady}),
                    tails.storage_bytes() / 2**20,
                )
            elif att.is_cuda and torch.version.hip is None and b1_tail_widths:
                tail_histories = sorted({history for rows, _, history in all_keys if rows == 1})
                if tail_histories:
                    tails = FlowEncoderGraphs(
                        functools.partial(self._encode_chunk_eager, last_chunk=True),
                        upsample=graph.upsample,
                        held_tensors=self._encoder_position_tables,
                        terminal=True,
                    )
                    tails.capture_on_request = False
                    tail_keys = [(1, width, history) for history in tail_histories for width in b1_tail_widths]
                    try:
                        tail_count = tails.capture(tail_keys, **layouts)
                    except torch.OutOfMemoryError:
                        logger.info("Insufficient memory for exact B=1 CUDA tail FlowEncoder graphs")
                    else:
                        if tail_count:
                            self._tail_encoder_graph = tails
                            logger.info(
                                "Flow encoder precaptured %d exact CUDA tail graphs "
                                "(histories %s, widths %d..%d, buffers %.1f MiB)",
                                tail_count,
                                tail_histories,
                                b1_tail_widths[0],
                                b1_tail_widths[-1],
                                tails.storage_bytes() / 2**20,
                            )
        if captured:
            graph.capture_on_request = graph.capture_after_precapture
            self._encoder_graphs = graph
            logger.info(
                "Flow encoder precapture complete (%d shared-arena graphs, rows %s, buffers %.1f MiB, "
                "runtime capture=%s)",
                captured,
                list(graph.rows),
                graph.storage_bytes() / 2**20,
                graph.capture_on_request,
            )
        return captured

    @staticmethod
    def _estimator_buffers(
        estimator: nn.Module,
        x: torch.Tensor,
        old_att: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        blocks = estimator.blocks
        depth = len(blocks)
        batch_size = int(x.shape[0])
        chunk_size = int(x.shape[2])
        old_att_len = int(old_att.shape[4]) if old_att is not None else 0
        block0 = blocks[0]
        cnn_channels = int(block0.conv.in_channels + block0.conv.out_channels)
        cnn_width = int(block0.conv.block[1].causal_padding[0])
        heads = int(block0.attn.num_heads)
        head_dim = int(block0.attn.head_dim)
        cnn = x.new_empty((depth, batch_size, cnn_channels, cnn_width))
        # ``(depth, 2, N, H, frames, D)``: the leading 2 is the K/V half so
        # ``att[block_index]`` is a contiguous ``(2, N, H, frames, D)`` pair.
        att = x.new_empty((depth, 2, batch_size, heads, old_att_len + chunk_size, head_dim))
        return cnn, att

    def _time_embedding(self, estimator: nn.Module, time: torch.Tensor) -> torch.Tensor:
        """``estimator.t_embedder(time)`` without a host sync per call (bitwise identical).

        Upstream rebuilds its frequency table on the host and moves it with a
        pageable ``.to(t)`` once per CFM step, blocking the host until the GPU
        drains; the table is built the same way once and kept on the device.
        """
        embedder = estimator.t_embedder
        dim, scale, mlp = (getattr(embedder, name, None) for name in ("frequency_embedding_size", "scale", "mlp"))
        if not isinstance(dim, int) or scale is None or mlp is None:
            return embedder(time)
        # The host table takes the default dtype before ``.to(t)``, as upstream.
        key = (time.device, time.dtype, torch.get_default_dtype(), dim)
        freqs = self._timestep_freqs.get(key)
        if freqs is None:
            freqs = self._timestep_freqs[key] = _timestep_frequencies(dim).to(time)
        args = (time * scale)[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return mlp(embedding)

    def _overflows_slot_pool(self, att_rows: list[Any], mel_frames: int | list[int]) -> bool:
        """Whether any row's attention cache + chunk frames exceeds the active ``AttSlotPool``."""
        we = self._whole_euler_graph_wrapper
        slot_pool = getattr(we, "slot_pool", None) if we is not None and getattr(we, "att_slots", 0) else None
        if slot_pool is None:
            return False
        if isinstance(mel_frames, int):
            return any(int(row.shape[5]) + mel_frames > slot_pool.frames for row in att_rows)
        return any(
            int(row.shape[5]) + int(length) > slot_pool.frames for row, length in zip(att_rows, mel_frames, strict=True)
        )

    def _estimator_step(
        self,
        estimator: nn.Module,
        *,
        x: torch.Tensor,
        mu: torch.Tensor,
        time: torch.Tensor,
        speakers: torch.Tensor,
        cond: torch.Tensor,
        cnn_cache: torch.Tensor | None,
        att_cache: torch.Tensor | None,
        attn_mask: torch.Tensor | None = None,
        valid_lengths: list[int] | torch.Tensor | None = None,
        valid_frames: int | None = None,
        time_embedding: torch.Tensor | None = None,
        allow_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._trt_stepper is not None and valid_lengths is None:
            out, new_cnn, new_att = self._trt_stepper.step(
                x=x,
                mu=mu,
                t=time,
                spks=speakers,
                cond=cond,
                cnn_cache=cnn_cache,
                att_cache=att_cache,
            )
            return out.to(mu.dtype), new_cnn, new_att
        if time_embedding is None:
            time_embedding = self._time_embedding(estimator, time).unsqueeze(1)
        width = int(x.shape[-1])
        speaker_features = speakers.unsqueeze(-1).expand(-1, -1, width)
        if valid_frames is not None and valid_frames < width:
            # Every frame gets the speaker vector, so the padded columns would
            # stay non-zero even with x/mu/cond zeroed -- and the estimator
            # would then emit non-zero features there, leaving the
            # chunk-boundary attention/CNN caches padding-derived. Zero them.
            speaker_features = speaker_features.clone()
            _zero_padded_frames(speaker_features, valid_frames)
        estimator_input = torch.cat((x, mu, speaker_features, cond), dim=1)
        old_cnn: Any = cnn_cache if cnn_cache is not None else [None] * len(estimator.blocks)
        old_att: Any = att_cache if att_cache is not None else [None] * len(estimator.blocks)
        if isinstance(old_att, torch.Tensor) and old_att.dtype != estimator_input.dtype:
            old_att = old_att.to(dtype=estimator_input.dtype)
        cnn_out, att_out = self._estimator_buffers(estimator, estimator_input, att_cache)
        if allow_graph and self._cfm_graph_wrapper is not None and valid_lengths is None:
            graph_cnn = torch.zeros_like(cnn_out) if cnn_cache is None else cnn_cache
            graph_att = (
                estimator_input.new_zeros(att_out.shape[:4] + (0,) + att_out.shape[5:])
                if att_cache is None
                else old_att
            )
            # The wrapper's graph_fn is upstream ``blocks_forward_chunk``,
            # which walks the layers on packed ``[K | V]`` caches: pack the
            # split input cache, hand over a packed shadow of the output
            # buffer and fold the packed result back -- the same exchange the
            # eager branch and the Whole-Euler bridge below perform.
            result, cnn_out, packed_att = self._cfm_graph_wrapper.replay(
                estimator_input,
                time_embedding,
                graph_cnn,
                _pack_att_cache(graph_att),
                cnn_out,
                _packed_att_buffer(att_out),
                attn_mask,
            )
            _unpack_att_cache(packed_att, att_out)
            return result, cnn_out, att_out
        if valid_lengths is not None:
            if not hasattr(estimator, "in_proj"):
                raise RuntimeError('MiniCPMO45Code2WavBatchError {"reason":"ragged_kernel_unavailable"}')
            result = self._ragged_body(
                estimator,
                estimator_input,
                time_embedding,
                attn_mask,
                old_cnn,
                old_att,
                cnn_out,
                att_out,
                valid_lengths,
            )
        else:
            # Upstream walks the layers itself and needs ``[K | V]`` packed per
            # layer, while the buffers kept across steps are split by K/V; pack
            # on the way in and unpack the result back into ``att_out``.
            packed_out = _packed_att_buffer(att_out)
            result = estimator.blocks_forward_chunk(
                estimator_input,
                time_embedding,
                attn_mask,
                old_cnn,
                _pack_att_cache(old_att),
                cnn_out,
                packed_out,
            )
            _unpack_att_cache(packed_out, att_out)
        return result, cnn_out, att_out

    def _ragged_body(
        self,
        *args: Any,
        modulation: torch.Tensor | None = None,
        slots: tuple[torch.Tensor, torch.Tensor] | None = None,
        query_invariant_mask: bool = False,
    ) -> torch.Tensor:
        """The configured ragged DiT body, looked up per call so a capture records a replaced one.

        ``modulation`` comes from the Whole-Euler arena, for either body.
        """
        estimator_input = args[1]
        fused_dtype = estimator_input.dtype == torch.float32 or (
            (estimator_input.is_cuda or self._cfm_npu_float16) and estimator_input.dtype == torch.float16
        )
        if slots is not None or (self._ragged_fused_body and fused_dtype):
            # Slot-pool graphs are only built over the fused body (``slot_pool`` above).
            if estimator_input.device.type == "npu":
                from vllm_omni.platforms.npu.models.minicpmo_fused import (
                    blocks_forward_chunk_fused_npu,
                    fused_body_accepts,
                )

                if fused_body_accepts(args[3], args[7]):
                    return blocks_forward_chunk_fused_npu(*args, modulation=modulation, slots=slots)
                return self._blocks_forward_chunk_ragged(*args, modulation=modulation)
            return blocks_forward_chunk_fused(
                *args,
                modulation=modulation,
                slots=slots,
                query_invariant_mask=query_invariant_mask,
            )
        if modulation is not None:
            return self._blocks_forward_chunk_ragged(*args, modulation=modulation)
        return self._blocks_forward_chunk_ragged(*args)

    @staticmethod
    def _causal_conv_frames_major(conv: nn.Conv1d, history: torch.Tensor) -> torch.Tensor:
        """``conv`` over ``history`` (b, width + t, c_in) as (b, t, c_out), without a layout change.

        The DiT keeps activations as (b, t, c), which already is NHWC for a
        height-1 image. Upstream transposes them to (b, c, t) for ``Conv1d``,
        and cuDNN converts that to NHWC and back around every convolution. As
        a channels-last conv2d it reads the activations where they are.
        Versioned weights are converted once and reused. Other devices run
        upstream's ``Conv1d`` layout (Ascend has no channels-last format).
        """
        if not history.is_cuda:
            output = F.conv1d(
                history.transpose(1, 2),
                conv.weight,
                conv.bias,
                conv.stride,
                conv.padding,
                conv.dilation,
                conv.groups,
            )
            return output.transpose(1, 2)
        weight = conv.weight
        channels_last = _cached(
            conv,
            "_channels_last_weight",
            (weight,),
            lambda: weight.detach().unsqueeze(2).contiguous(memory_format=torch.channels_last),
        )
        output = F.conv2d(
            history.transpose(1, 2).unsqueeze(2),
            channels_last,
            conv.bias,
            (1, conv.stride[0]),
            (0, conv.padding[0]),
            (1, conv.dilation[0]),
            conv.groups,
        )
        return output.squeeze(2).transpose(1, 2)

    @staticmethod
    def _attend_in_place(
        attn: nn.Module,
        x: torch.Tensor,
        att_cache: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        kv: torch.Tensor,
    ) -> torch.Tensor:
        """``attn.forward_chunk`` that keeps the new keys and values in ``kv``.

        ``kv`` is the split ``(2, b, heads, >= t + cache frames, head_dim)``
        cache (K, then V), ``[current | cache]`` like upstream's. Upstream
        concatenates the whole cache behind the current keys and values, then
        both into the new cache, which the caller copied into ``kv``: four
        passes over Stage 2's largest tensor. Here only the current chunk is
        written and attention reads ``kv`` in place. A cache that already sits
        behind the current chunk in ``kv`` (Whole-Euler) is not moved; any other
        is copied there once. CUDA and NPU share this inference path. Other
        devices keep upstream's attention and copy its cache into ``kv``.
        """
        if (
            x.device.type == "npu"
            and x.dtype == kv.dtype
            and x.dtype in {torch.float32, torch.float16}
            and not attn.training
        ):
            from vllm_omni.platforms.npu.models.minicpmo_fused import attention, supports_packed_qkv

            if not torch.is_grad_enabled() and supports_packed_qkv(attn):
                return attention(
                    attn, x, att_cache, attn_mask, kv, min_cache_frames=_NPU_IN_PLACE_ATTENTION_MIN_CACHE_FRAMES
                )
        if (
            kv.dtype != x.dtype
            or x.device.type not in {"cuda", "npu"}
            or attn.training
            or (
                x.device.type == "npu"
                and (att_cache is None or att_cache.shape[-2] < _NPU_IN_PLACE_ATTENTION_MIN_CACHE_FRAMES)
            )
        ):
            # Upstream ``forward_chunk`` still expects the packed ``[K | V]``
            # cache width, while ``att_cache`` is split (2, ...) here: repack
            # for this fallback, which never runs on the NPU fused path.
            packed_cache = None if att_cache is None else torch.cat((att_cache[0], att_cache[1]), dim=-1)
            # A reduced-precision cache attends in the activation dtype.
            x_att, new_att = attn.forward_chunk(x, packed_cache, attn_mask)
            span = int(new_att.shape[2])
            split = int(new_att.shape[-1]) // 2
            kv[0][:, :, :span].copy_(new_att[..., :split])
            kv[1][:, :, :span].copy_(new_att[..., split:])
            return x_att
        batch, frames, _ = x.shape
        q = attn.q_norm(attn.to_heads(attn.to_q(x)))
        k = attn.k_norm(attn.to_heads(attn.to_k(x)))
        v = attn.to_heads(attn.to_v(x))
        keys, values = kv[0], kv[1]
        cached = 0 if att_cache is None else int(att_cache.shape[-2])
        behind_keys, behind_values = keys[:, :, frames:], values[:, :, frames:]
        if cached and (
            att_cache[0].data_ptr() != behind_keys.data_ptr()
            or att_cache[0].stride() != behind_keys.stride()
            or att_cache[1].data_ptr() != behind_values.data_ptr()
            or att_cache[1].stride() != behind_values.stride()
        ):
            behind_keys[:, :, :cached].copy_(att_cache[0])
            behind_values[:, :, :cached].copy_(att_cache[1])
        span = frames + cached
        keys[:, :, :frames].copy_(k)
        values[:, :, :frames].copy_(v)
        if x.device.type == "npu":
            from vllm_omni.platforms.npu.models.cosyvoice2_dit_attn import _expand_attn_mask_for_npu

            mask = _expand_attn_mask_for_npu(attn_mask, frames, span)
        else:
            mask = None if attn_mask is None else attn_mask.unsqueeze(1)
        out = F.scaled_dot_product_attention(q, keys[:, :, :span], values[:, :, :span], attn_mask=mask)
        return attn.proj(out.transpose(1, 2).reshape(batch, frames, -1))

    @staticmethod
    def _blocks_forward_chunk_ragged(
        estimator: nn.Module,
        estimator_input: torch.Tensor,
        time_embedding: torch.Tensor,
        attn_mask: torch.Tensor | None,
        cnn_cache: Any,
        att_cache: Any,
        cnn_cache_buffer: torch.Tensor,
        att_cache_buffer: torch.Tensor,
        valid_lengths: list[int] | torch.Tensor,
        *,
        modulation: torch.Tensor | None = None,
        query_invariant_mask: bool = False,
    ) -> torch.Tensor:
        """Run one padded DiT batch while capturing exact per-row CNN state.

        ``valid_lengths`` is one length per request, or the ``(2B,)`` CFG
        lengths tensor a CUDA graph captures as a static input. Upstream's
        ``DiTBlock.forward_chunk``, with attention over the output cache in
        place (``_attend_in_place``) and the causal convolutions on the
        frames-major activations (``_causal_conv_frames_major``).
        """
        if isinstance(valid_lengths, torch.Tensor):
            lengths = valid_lengths
        else:
            lengths = index_to_device((*valid_lengths, *valid_lengths), estimator_input.device)
        # Causal cache gather index per conv width, shared by the blocks.
        cache_index: dict[int, torch.Tensor] = {}
        x = estimator.in_proj(estimator_input.transpose(1, 2))
        for block_index, block in enumerate(estimator.blocks):
            if modulation is None:
                mod = block.adaLN_modulation(time_embedding).chunk(9, dim=-1)
            else:
                # dit_modulation stores 1 + scale and broadcasts one fixed
                # timestep across all CFG rows; no per-replay adaLN GEMMs.
                mod = modulation[block_index].unbind(0)
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                shift_conv,
                scale_conv,
                gate_conv,
            ) = mod
            if modulation is None:
                scale_msa, scale_mlp, scale_conv = 1 + scale_msa, 1 + scale_mlp, 1 + scale_conv

            normalized = _scale_shift(block.norm1(x), scale_msa, shift_msa)
            x_att = BatchedToken2Wav._attend_in_place(
                block.attn,
                normalized,
                att_cache[block_index],
                attn_mask,
                att_cache_buffer[block_index],
            )
            x, conv_normed = _gated_residual_norm(x, gate_msa, x_att, block.norm3)

            # CausalConvBlock: [T, conv1, T, LayerNorm, Mish, T, conv2, T]
            # with the transposes (T) dropped.
            conv = block.conv
            conv_input = _scale_shift(conv_normed, scale_conv, shift_conv)
            old_cnn = cnn_cache[block_index]
            if old_cnn is None:
                old_cnn = conv_input.new_zeros(
                    (
                        int(conv_input.shape[0]),
                        int(conv.in_channels + conv.out_channels),
                        int(conv.block[1].causal_padding[0]),
                    )
                )
            width = int(old_cnn.shape[2])
            if width not in cache_index:
                cache_index[width] = causal_cache_index(lengths, width)
            history = torch.cat((old_cnn[:, : conv.in_channels].transpose(1, 2), conv_input), dim=1)
            new_cnn1 = gather_causal_cache(history, cache_index[width])
            hidden = conv.block[4](conv.block[3](BatchedToken2Wav._causal_conv_frames_major(conv.block[1], history)))
            history = torch.cat((old_cnn[:, conv.in_channels :].transpose(1, 2), hidden), dim=1)
            new_cnn2 = gather_causal_cache(history, cache_index[width])
            x, mlp_normed = _gated_residual_norm(
                x, gate_conv, BatchedToken2Wav._causal_conv_frames_major(conv.block[6], history), block.norm2
            )
            x = _gated_residual(x, gate_mlp, block.mlp(_scale_shift(mlp_normed, scale_mlp, shift_mlp)))

            cnn_cache_buffer[block_index][:, : conv.in_channels].copy_(new_cnn1)
            cnn_cache_buffer[block_index][:, conv.in_channels :].copy_(new_cnn2)

        if modulation is None:
            return estimator.final_layer(x, time_embedding).transpose(1, 2)
        final = estimator.final_layer
        shift, scale = modulation[-1, 0], modulation[-1, 1]
        return final.linear(_scale_shift(final.norm_final(x), scale, shift)).transpose(1, 2)

    def _get_timeline(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, list[float]]:
        """The Euler timeline and its step sizes, read to the host once.

        ``_euler_step`` takes ``dt`` as a Python float, so reading it
        from the device timeline on every decode would sync once per step.
        """
        key = (int(self.n_timesteps), device, dtype)
        cached = self._timeline_cache.get(key)
        if cached is None:
            with torch.inference_mode(False):
                cached = _euler_timeline(self.n_timesteps, device, dtype)
            self._timeline_cache[key] = cached
        return cached

    @_cfm_matmul_tf32
    def _decode_cfm(
        self,
        mu: torch.Tensor,
        speakers: torch.Tensor,
        cond: torch.Tensor | None,
        *,
        cnn_cache: torch.Tensor | None,
        att_cache: torch.Tensor | list[torch.Tensor] | None,
        valid_lengths: list[int] | None = None,
        att_keep: tuple[int, int] | None = None,
        prompt_lengths: list[int] | None = None,
        prompt_att_cache: torch.Tensor | None = None,
        prompt_cache_key: tuple[str, str] | None = None,
        prompt_att_segments: list[torch.Tensor | None] | None = None,
        prompt_att_verified: list[bool] | None = None,
        prompt_att_row_generations: list[int | None] | None = None,
        discard_att_rows: list[bool] | None = None,
        discard_history: list[bool] | None = None,
        prompt_rows: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | list[torch.Tensor],
    ]:
        """Run the CFM Euler solve for one chunk.

        ``att_cache`` may be the stacked estimator cache or one tensor per
        request. A Whole-Euler solve returns the new
        cache in the same form, already trimmed by ``att_keep``. Eager also
        retains per-request history when supplied; stacked input stays stacked.
        Ragged eager output remains per request and untrimmed. Terminal rows
        with per-request caches return their original cache as a placeholder.
        """
        # The solve's true wall time, start to finish across every return:
        # the duty figure must count work actually spent inside the solve,
        # not the telescoping gap to the next record. Synchronize around the
        # solve so an async launch cannot be mistaken for a finished one.
        solve_timing = self._solve_stats.enabled
        solve_started = 0.0
        if solve_timing:
            self._sync_solve_timing(mu.device)
            solve_started = time.perf_counter()
        if self._cfm_only_float16:
            mu = mu.half()
            speakers = speakers.half()
            if cond is not None:
                cond = cond.half()
        decoder = self.flow.decoder
        estimator = decoder.estimator
        batch_size = int(mu.shape[0])
        att_rows = att_cache if isinstance(att_cache, list) else None
        input_att_rows = att_rows
        if att_rows is not None:
            if len(att_rows) != batch_size:
                raise ValueError(f"attention cache count {len(att_rows)} != batch {batch_size}")
            offset = int(att_rows[0].shape[5])
        else:
            offset = int(att_cache.shape[5]) if att_cache is not None else 0
        # ``row_offset_merge``: ragged rows whose caches differ in length each
        # start from the noise at their own offset and attend their own cache.
        row_offsets = None
        if valid_lengths is not None and len(valid_lengths) != batch_size:
            raise ValueError(f"valid length count {len(valid_lengths)} != batch {batch_size}")
        if discard_att_rows is not None and len(discard_att_rows) != batch_size:
            raise ValueError(f"discard row count {len(discard_att_rows)} != batch {batch_size}")
        if att_rows is not None and valid_lengths is not None:
            lengths = [int(row.shape[5]) for row in att_rows]
            if len(set(lengths)) > 1 or self._row_offset_merge:
                row_offsets = lengths
        mel_frames = int(mu.shape[2])
        if valid_lengths is not None and any(n < 0 or n > mel_frames for n in valid_lengths):
            raise ValueError("CFM lengths must lie within the current chunk")
        we = self._whole_euler_graph_wrapper
        slot_pool = None
        if mu.is_cuda and self._whole_euler_active() and getattr(we, "att_slots", 0):
            slot_pool = getattr(we, "slot_pool", None)
        max_row_offset = offset if row_offsets is None else max(row_offsets)
        # A long reference can exceed the preallocated slots. Avoid capturing
        # arena and step graphs for every subsequent (batch, offset) on the
        # serving thread. Ragged slots store only a row's own valid frames.
        slot_pool_overflow = False
        if slot_pool is not None and att_cache is not None:
            if att_rows is not None:
                slot_pool_overflow = self._overflows_slot_pool(
                    att_rows, mel_frames if valid_lengths is None else valid_lengths
                )
            else:
                width = mel_frames if valid_lengths is None else max(valid_lengths)
                slot_pool_overflow = offset + width > slot_pool.frames
        # Padding only pays off while replay is active: whole-Euler replay, or
        # the CFM wrapper (`_disable` keeps the object alive, so check its
        # flag) with no TRT stepper in the way -- or, on NPU where there is no
        # wrapper, the platform runner keyed by `_cfm_graph_enabled`.
        graphs_active = (
            valid_lengths is None
            and not slot_pool_overflow
            and (
                self._whole_euler_active()
                or (
                    self._cfm_graph_wrapper is not None
                    and getattr(self._cfm_graph_wrapper, "enabled", True)
                    and self._trt_stepper is None
                )
                or (self._cfm_graph_wrapper is None and self._cfm_graph_enabled)
            )
        )
        pad_frames = _cfm_pad_frames(
            mel_frames=mel_frames,
            offset=offset,
            noise_capacity=int(decoder.rand_noise.shape[2]),
            bucket_frames=self._cfm_graph_bucket_frames,
            disabled=(valid_lengths is not None or not graphs_active),
        )
        if pad_frames:
            # Replicate rather than zero: a repeated last frame is a closer
            # continuation of the chunk than silence, so the padded positions
            # carry less of a step change into the attention and CNN caches.
            mu = torch.nn.functional.pad(mu, (0, pad_frames), mode="replicate")
            if cond is not None:
                cond = torch.nn.functional.pad(cond, (0, pad_frames), mode="replicate")
        end = max_row_offset + int(mu.shape[2])
        if end > int(decoder.rand_noise.shape[2]):
            raise RuntimeError(
                "MiniCPMO45Code2WavBatchError "
                f'{{"reason":"noise_capacity","required":{end},'
                f'"available":{int(decoder.rand_noise.shape[2])}}}'
            )
        x_is_expanded_view = False
        if row_offsets is None:
            x = decoder.rand_noise[:, :, offset:end].expand(batch_size, -1, -1)
            if pad_frames or self._cfm_npu_float16:
                x = x.clone()
            else:
                x_is_expanded_view = True
        else:
            width = int(mu.shape[2])
            x = torch.cat([decoder.rand_noise[:, :, start : start + width] for start in row_offsets], dim=0)
        if pad_frames:
            # The padded columns would otherwise carry real noise values. They
            # are excluded from this chunk's attention by ``attn_mask`` below
            # and held at zero here, so the padded region stays inert. Masking
            # is what removes them; zeroing alone would not, since a zero row
            # still occupies part of the softmax denominator.
            x[:, :, mel_frames:] = 0.0
        if self._cfm_npu_float16:
            x = x.float()
            timeline, dt_steps = self._get_timeline(mu.device, torch.float32)
            timeline = timeline.to(dtype=mu.dtype)
        else:
            timeline, dt_steps = self._get_timeline(mu.device, mu.dtype)
        mu_cfg = mu.new_zeros((2 * batch_size, *mu.shape[1:]))
        mu_cfg[:batch_size].copy_(mu)
        speakers_cfg = speakers.new_zeros((2 * batch_size, *speakers.shape[1:]))
        speakers_cfg[:batch_size].copy_(speakers)
        if cond is None:
            cond_cfg = None
        else:
            cond_cfg = cond.new_zeros((2 * batch_size, *cond.shape[1:]))
            cond_cfg[:batch_size].copy_(cond)
        attn_mask = None
        if valid_lengths is not None:
            if mu.is_cuda and torch.version.hip is None and not torch.cuda.is_current_stream_capturing():
                stager = getattr(self, "_cfm_index_stager", None)
                if not isinstance(stager, DeviceStager):
                    stager = self._cfm_index_stager = DeviceStager(dtype=torch.int64, slots=32, group=8, capacity=256)
                cfg_lengths = stager((*valid_lengths, *valid_lengths), mu.device)
            else:
                cfg_lengths = index_to_device((*valid_lengths, *valid_lengths), mu.device)
            positions = torch.arange(int(mu.shape[2]), device=mu.device)
            valid_queries = positions.unsqueeze(0) < cfg_lengths.unsqueeze(1)
            if row_offsets is None:
                old_keys = torch.ones(
                    (2 * batch_size, offset),
                    dtype=torch.bool,
                    device=mu.device,
                )
            else:
                # Cache columns span the longest cache; a shorter one's tail stays masked.
                if mu.is_cuda and torch.version.hip is None and not torch.cuda.is_current_stream_capturing():
                    stager = getattr(self, "_cfm_index_stager", None)
                    if not isinstance(stager, DeviceStager):
                        stager = self._cfm_index_stager = DeviceStager(
                            dtype=torch.int64, slots=32, group=8, capacity=256
                        )
                    cfg_offsets = stager((*row_offsets, *row_offsets), mu.device)
                else:
                    cfg_offsets = index_to_device((*row_offsets, *row_offsets), mu.device)
                old_keys = torch.arange(max(row_offsets), device=mu.device).unsqueeze(0) < cfg_offsets.unsqueeze(1)
            # Concatenate key validity once per row, then broadcast over queries.
            # Expanding before cat materializes an extra full B x Q x K mask.
            keys = torch.cat((valid_queries, old_keys), dim=1)
            attn_mask = valid_queries.unsqueeze(2) & keys.unsqueeze(1)

        # One-shot prompt setup (offset == 0, result cached in _setup_cache)
        # should reuse an already-captured arena graph if present, but never
        # pay a ~700 ms live CUDA graph capture on the serving thread for a
        # novel reference length that will not be replayed.
        cold_prompt_miss = bool(
            slot_pool is not None
            and prompt_rows
            and max_row_offset == 0
            and we is not None
            and not we.has_cached_arena_graph(
                batch_size=batch_size,
                mel_width=int(mu_cfg.shape[2]),
                offset=0,
                x=x,
            )
        )
        # Skip Whole-Euler capture on slot-pool overflow (avoids expensive
        # 10-step arena capture/flushes) and on one-shot cold prompt setups
        # (offset == 0). Streaming overflow chunks (offset > 0, e.g. long
        # reference voices) still use the low-VRAM split-KV step graph below.
        skip_whole_euler = slot_pool_overflow or cold_prompt_miss
        whole_euler_attempted = (
            not skip_whole_euler
            and self._whole_euler_active()
            and (valid_lengths is None or self._whole_euler_ragged_active())
        )
        if whole_euler_attempted:
            if prompt_att_verified is None and prompt_att_segments is not None and prompt_cache_key is not None:
                if att_rows is not None:
                    prompt_att_verified = [
                        self._row_is_prompt_att_verified(
                            prompt_cache_key,
                            row_cache=row,
                            row_generation=(
                                prompt_att_row_generations[idx]
                                if prompt_att_row_generations is not None and idx < len(prompt_att_row_generations)
                                else None
                            ),
                        )
                        for idx, row in enumerate(att_rows)
                    ]
                else:
                    prompt_att_verified = [False] * batch_size
            whole_euler_result = self._whole_euler_graph_wrapper.replay(
                x=x,
                mu_cfg=mu_cfg,
                speakers_cfg=speakers_cfg,
                cond_cfg=cond_cfg,
                cnn_cache=cnn_cache,
                att_cache=att_cache,
                attn_mask=attn_mask,
                mel_frames=mel_frames,
                pad_frames=pad_frames,
                valid_lengths=valid_lengths,
                att_keep=att_keep,
                prompt_lengths=prompt_lengths,
                prompt_att_segments=prompt_att_segments,
                prompt_att_verified=prompt_att_verified,
                query_invariant_mask=True,
                **(
                    {"discard_history": discard_history, "trim_masked_queries": True}
                    if discard_history is not None
                    else {}
                ),
                **({"prompt_rows": True} if prompt_rows and x.is_cuda else {}),
                **({"discard_att_rows": discard_att_rows} if discard_att_rows is not None else {}),
            )
            if whole_euler_result is not None:
                if (
                    prompt_att_cache is not None
                    and prompt_cache_key is not None
                    and isinstance(whole_euler_result[2], list)
                ):
                    chunk_mel, out_cnn, att_rows = whole_euler_result
                    del whole_euler_result
                    share_generations = prompt_att_row_generations
                    if share_generations is None and input_att_rows is not None:
                        derived_generations = [
                            -1
                            if isinstance(orig, SharedPromptAttCache) and orig.prompt is not prompt_att_cache
                            else None
                            for orig in input_att_rows
                        ]
                        if any(gen is not None for gen in derived_generations):
                            share_generations = derived_generations
                    att_rows = self._share_prompt_att_rows(
                        prompt_cache_key,
                        prompt_att_cache,
                        att_rows,
                        row_generations=share_generations,
                    )
                    whole_euler_result = (chunk_mel, out_cnn, att_rows)
                if solve_timing:
                    self._sync_solve_timing(mu.device)
                    self._solve_stats.record(
                        "cfm",
                        batch=batch_size,
                        frames=mel_frames,
                        ragged=valid_lengths is not None,
                        duration=time.perf_counter() - solve_started,
                    )
                return whole_euler_result
            self._watchdog.phase(
                "cfm/eager_fallback",
                {
                    "batch_size": batch_size,
                    "mel_frames": mel_frames,
                    "cfm_mode": "eager",
                },
            )
        if x_is_expanded_view:
            x = x.clone()
        if cond_cfg is None:
            cond_cfg = torch.zeros_like(mu_cfg)
        # Whole-Euler builds its capture mask directly from mel_frames.
        # Only a refused replay needs the separate step/eager padding mask.
        if pad_frames:
            # Mask the padded keys instead of only zeroing their content: a
            # zero-valued key/value pair still takes probability mass out of the
            # softmax denominator, so the real frames keep attending to the
            # padding unless it is explicitly excluded.
            kv_len = int(mu.shape[2]) + offset
            attn_mask = torch.ones(
                2 * batch_size,
                int(mu.shape[2]),
                kv_len,
                dtype=torch.bool,
                device=mu.device,
            )
            attn_mask[:, :, mel_frames : mel_frames + pad_frames] = False

        terminal_caches = att_rows if discard_att_rows is not None else None
        discard_rows = discard_att_rows if terminal_caches is not None else [False] * batch_size
        assert discard_rows is not None
        discard_all = terminal_caches is not None and all(discard_rows)
        step_options: dict[str, Any] = {"allow_graph": False} if (cold_prompt_miss or slot_pool_overflow) else {}
        segmented_input = att_rows is not None and any(isinstance(row, SegmentedAttCache) for row in att_rows)
        if att_rows is not None:
            att_rows = _materialize_att_rows(att_rows, keep_segmented=True)
        if row_offsets is not None:
            offset = max(row_offsets)
        if row_offsets is not None and len(set(row_offsets)) > 1 and not segmented_input:
            att_rows = [F.pad(row, (0, 0, 0, offset - int(row.shape[5]))) for row in att_rows]
        ragged_segmented = [isinstance(row, SegmentedAttCache) for row in att_rows] if segmented_input else None

        return_att_rows = att_rows is not None or (prompt_rows and slot_pool is not None)
        next_cnn: list[torch.Tensor] = []
        next_att_cache: torch.Tensor | None = None
        next_att_rows: list[torch.Tensor] | None = terminal_caches if discard_all else None
        with _token2wav_sdpa_context(mu.device):
            for step in range(self.n_timesteps):
                old_cnn = cnn_cache[step] if cnn_cache is not None else None
                # Eager execution reads one Euler step at a time. Stacking all
                # timesteps duplicates several GiB of request-owned history.
                if att_rows is not None:
                    if segmented_input:
                        old_att = self._stack_segmented_att_step(att_rows, step, offset)
                    elif len(att_rows) == 1 and isinstance(att_rows[0], torch.Tensor):
                        # Single-request cache is already (depth, 2, 2, H, L, D) in [cond, uncond] order.
                        old_att = att_rows[0][step]
                    else:
                        old_att = self._stack_estimator_att([row[step : step + 1] for row in att_rows])[0]
                else:
                    old_att = att_cache[step] if att_cache is not None else None
                step_time = timeline[step].expand(2 * batch_size)
                model_x = x.to(dtype=mu.dtype) if self._cfm_npu_float16 else x
                estimate, step_cnn, step_att = self._estimator_step(
                    estimator,
                    x=torch.cat((model_x, model_x), dim=0),
                    mu=mu_cfg,
                    time=step_time,
                    speakers=speakers_cfg,
                    cond=cond_cfg,
                    cnn_cache=old_cnn,
                    att_cache=old_att,
                    attn_mask=attn_mask,
                    # Reuse the CFG lengths already uploaded for the mask;
                    # every Euler step otherwise repeats this host copy.
                    valid_lengths=cfg_lengths if valid_lengths is not None else None,
                    valid_frames=mel_frames if pad_frames else None,
                    # Platform overrides retain the original estimator signature.
                    **step_options,
                )
                if pad_frames:
                    _zero_padded_cnn_cache(step_cnn, estimator, pad_frames)
                    # Both cache layouts must exclude padding from later chunks.
                    if not discard_all:
                        step_att[..., mel_frames : mel_frames + pad_frames, :] = 0.0
                if self._cfm_npu_float16:
                    estimate = estimate.float()
                x = _euler_step(x, estimate, dt_steps[step], decoder.inference_cfg_rate, batch_size)
                if pad_frames:
                    _zero_padded_frames(x, mel_frames)
                next_cnn.append(step_cnn)
                if discard_all:
                    del step_att
                    continue
                if valid_lengths is None and return_att_rows:
                    # Match arena prompt output, including att_keep, on a cold miss.
                    segments = _att_keep_ranges(int(step_att.shape[-2]), att_keep)
                    if next_att_rows is None:
                        # ``step_att`` is the split K/V stack ``(depth, 2, 2B, H,
                        # L, D)``: dim 1 is K/V, dim 2 is the CFG-stacked batch.
                        # A request row keeps ``(n_t, depth, 2, 2, H, L, D)``
                        # (K/V, then the CFG pair), matching _split_flow_cache.
                        shape = list(step_att.shape)
                        shape[2] = 2
                        shape[-2] = sum(length for _, length in segments)
                        next_att_rows = [
                            terminal_caches[row]
                            if terminal_caches is not None and discard_rows[row]
                            else torch.empty(
                                (self.n_timesteps, *shape),
                                device=step_att.device,
                                dtype=self._estimator_att_cache_dtype,
                            )
                            for row in range(batch_size)
                        ]
                    step_rows = step_att.unflatten(2, (2, batch_size))
                    for row, row_cache in enumerate(next_att_rows):
                        if discard_rows[row]:
                            continue
                        _copy_frame_segments(
                            row_cache[step], step_rows[:, :, :, row], segments, max_copy_bytes=self._att_copy_max_bytes
                        )
                    del step_att, step_rows
                    continue
                if valid_lengths is not None:
                    if next_att_rows is None:
                        next_att_rows = []
                        for row, valid_length in enumerate(valid_lengths):
                            if terminal_caches is not None and discard_rows[row]:
                                next_att_rows.append(terminal_caches[row])
                                continue
                            next_att_rows.append(
                                torch.empty(
                                    (
                                        self.n_timesteps,
                                        int(step_att.shape[0]),
                                        2,
                                        2,
                                        int(step_att.shape[3]),
                                        valid_length
                                        + (
                                            0
                                            if ragged_segmented is not None and ragged_segmented[row]
                                            else (offset if row_offsets is None else row_offsets[row])
                                        ),
                                        int(step_att.shape[5]),
                                    ),
                                    device=step_att.device,
                                    dtype=self._estimator_att_cache_dtype,
                                )
                            )
                    current_width = int(mu.shape[2])
                    for row, (valid_length, row_cache) in enumerate(zip(valid_lengths, next_att_rows, strict=True)):
                        if discard_rows[row]:
                            continue
                        for cfg_row, source_row in enumerate((row, batch_size + row)):
                            row_cache[step, :, :, cfg_row, :, :valid_length].copy_(
                                step_att[:, :, source_row, :, :valid_length]
                            )
                            row_offset = int(row_cache.shape[-2]) - valid_length
                            if row_offset:
                                row_cache[step, :, :, cfg_row, :, valid_length:].copy_(
                                    step_att[:, :, source_row, :, current_width : current_width + row_offset]
                                )
                    del step_att
                    continue
                if next_att_cache is None:
                    next_att_cache = torch.empty(
                        (self.n_timesteps, *step_att.shape),
                        device=step_att.device,
                        dtype=self._estimator_att_cache_dtype,
                    )
                next_att_cache[step].copy_(step_att)
                del step_att
        if solve_timing:
            self._sync_solve_timing(mu.device)
            self._solve_stats.record(
                "cfm",
                batch=batch_size,
                frames=mel_frames,
                ragged=valid_lengths is not None,
                duration=time.perf_counter() - solve_started,
            )
        if pad_frames:
            x = x[:, :, :mel_frames]
        if next_att_rows is not None:
            if valid_lengths is not None and segmented_input:
                return (
                    x,
                    torch.stack(next_cnn),
                    [
                        SegmentedAttCache((current, *previous.parts), max_copy_bytes=previous.max_copy_bytes)
                        if not discard_rows[row] and isinstance(previous, SegmentedAttCache)
                        else current
                        for row, (current, previous) in enumerate(zip(next_att_rows, att_rows, strict=True))
                    ],
                )
            return x, torch.stack(next_cnn), next_att_rows
        assert next_att_cache is not None
        return x, torch.stack(next_cnn), next_att_cache

    _supports_conformer_att_owned = True

    @staticmethod
    def _owns_trimmed_conformer_att(original: torch.Tensor, trimmed: torch.Tensor) -> bool:
        # A slice or detach has a new Python identity but is overwritten by the next graph replay.
        return (
            type(trimmed) is torch.Tensor
            and isinstance(original, torch.Tensor)
            and trimmed.untyped_storage().data_ptr() != original.untyped_storage().data_ptr()
        )

    def _split_flow_cache(
        self,
        cache: dict[str, Any],
        batch_size: int,
        *,
        estimator_att_keep: tuple[int, int] | None = None,
        conformer_att_owned: bool = False,
        prompt_att_cache: torch.Tensor | None = None,
        prompt_cache_key: tuple[str, str] | None = None,
        prompt_att_row_generations: list[int | None] | None = None,
    ) -> list[dict[str, torch.Tensor | SharedPromptAttCache]]:
        """Per-request flow caches from a batch's stacked caches.

        ``estimator_att_cache`` is stacked ``(n_t, depth, 2B, heads, L, d)``
        with CFG rows ``[cond x B | uncond x B]``, or already one tensor per
        request (Whole-Euler). The streaming trim ``estimator_att_keep`` is
        applied while each request is copied out, so no trimmed copy of the
        whole batch is built first: at 16 requests that copy alone was ~7 GiB.

        The conformer caches and ``estimator_cnn_cache`` are split with one
        batched allocation per key instead of two ``clone`` calls and one
        ``cat`` per row (3B small launches -> 3). The CFG-interleaved order
        ``[cond0, uncond0, cond1, ...]`` reproduces the previous per-row
        ``cat([row, batch + row], dim=2)`` row selection exactly, and the
        fresh buffers keep the graph-output isolation the per-row ``clone``
        provided.

        Lifetime: each row's cache is a view into that chunk's B-row buffer,
        so the buffer stays alive until every sibling row has been replaced by
        a later chunk. When a chunk's rows advance together (the uniform case,
        e.g. the 128x8 run), serving steps all of them in the same decode
        call, so at most one extra chunk's buffers are pinned per generation.
        A request that drops out of the next batch (its next token chunk is
        not ready while its siblings advance) is not stepped with them, so it
        keeps its whole B-row cnn/att/estimator_cnn buffers alive until it
        steps again; scheduling changes that can strand rows across batches
        must re-check this bound. The conformer_cnn rows are contiguous
        (whole-tensor clone) and the
        conformer_att/estimator_cnn rows stay strided views. Both consumers
        accept the strided views without an extra copy: ``_stack_flow_cache``
        concatenates them, and ``FlowEncoderGraphs.run`` copies rows into its
        static views with ``torch.cat(..., out=...)``.
        ``estimator_att_cache`` keeps its existing per-request copy/direct
        path: it is coupled to ``keep_ranges``/``_copy_frame_segments`` and is
        unchanged here.
        """
        estimator_att = cache["estimator_att_cache"]
        stacked_att = isinstance(estimator_att, torch.Tensor)
        if stacked_att:
            keep_ranges = _att_keep_ranges(int(estimator_att.shape[5]), estimator_att_keep)
            request_shape = list(estimator_att.shape)
            request_shape[3] = 2
            request_shape[5] = sum(length for _, length in keep_ranges)
            att_rows = estimator_att.unflatten(3, (2, batch_size))
        cnn_split = cache["conformer_cnn_cache"].detach().clone()
        catt_split = (
            cache["conformer_att_cache"].detach()
            if conformer_att_owned
            else cache["conformer_att_cache"].detach().clone()
        )
        ecnn = cache["estimator_cnn_cache"].detach()
        ecnn_rows = (
            ecnn.unflatten(2, (2, ecnn.shape[2] // 2))[:, :, :, :batch_size]
            if ecnn.ndim >= 3 and ecnn.shape[2] >= 2 * batch_size and ecnn.shape[2] % 2 == 0
            else None
        )
        assert ecnn_rows is not None
        result: list[dict[str, torch.Tensor]] = []
        for row in range(batch_size):
            if stacked_att:
                request_att = torch.empty(
                    request_shape,
                    device=estimator_att.device,
                    dtype=self._estimator_att_cache_dtype,
                )
                _copy_frame_segments(
                    request_att, att_rows[:, :, :, :, row], keep_ranges, max_copy_bytes=self._att_copy_max_bytes
                )
            else:
                request_att = estimator_att[row]
            result.append(
                {
                    "conformer_cnn_cache": cnn_split[row : row + 1],
                    "conformer_att_cache": catt_split[:, row : row + 1],
                    "estimator_cnn_cache": ecnn_rows[:, :, :, row],
                    "estimator_att_cache": request_att,
                }
            )
        if stacked_att and prompt_att_cache is not None and prompt_cache_key is not None:
            shared_rows = self._share_prompt_att_rows(
                prompt_cache_key,
                prompt_att_cache,
                [row.pop("estimator_att_cache") for row in result],
                row_generations=prompt_att_row_generations,
            )
            for row, shared in zip(result, shared_rows, strict=True):
                row["estimator_att_cache"] = shared
        return result

    def _get_prompt_att_cache(self, cache_key: tuple[str, str]) -> torch.Tensor | None:
        prompt = self._prompt_att_caches.get(cache_key)
        if prompt is not None:
            self._prompt_att_caches.move_to_end(cache_key)
        return prompt

    def _record_prompt_att_cache(self, cache_key: tuple[str, str], att: Any) -> int | None:
        limit = int(getattr(self, "_setup_cache_size", 0))
        if (
            self._prompt_att_sharing
            and limit > 0
            and cache_key != ("", "")
            and isinstance(att, torch.Tensor)
            and att.ndim == 7
            and int(att.shape[5]) > 0
        ):
            shared_len = min(self._flow_cache_suffix, int(att.shape[5]))
            self._prompt_att_caches[cache_key] = att[..., -shared_len:, :].detach().contiguous()
            self._prompt_att_caches.move_to_end(cache_key)
            generation = next(self._prompt_att_generation_counter)
            self._prompt_att_generations[cache_key] = generation
            self._prompt_att_verified.pop(cache_key, None)
            while len(self._prompt_att_caches) > limit:
                evicted_key, _ = self._prompt_att_caches.popitem(last=False)
                self._prompt_att_generations.pop(evicted_key, None)
                self._prompt_att_verified.pop(evicted_key, None)
            return generation
        return None

    def _record_setup_state_prompt_att(
        self,
        cache_key: tuple[str, str],
        state: BatchedToken2WavState,
    ) -> BatchedToken2WavState:
        """Record ``cache_key``'s prompt attention suffix without churning unchanged setup hits."""
        att = state.flow_cache["estimator_att_cache"]
        if not (
            self._prompt_att_sharing
            and cache_key != ("", "")
            and isinstance(att, torch.Tensor)
            and att.ndim == 7
            and int(att.shape[5]) > 0
        ):
            return state
        current_gen = self._prompt_att_generations.get(cache_key)
        if (
            cache_key in self._prompt_att_caches
            and current_gen is not None
            and state.prompt_att_generation == current_gen
        ):
            self._prompt_att_caches.move_to_end(cache_key)
            return state
        generation = self._record_prompt_att_cache(cache_key, att)
        return replace(state, prompt_att_generation=generation)

    def _row_is_prompt_att_verified(
        self,
        cache_key: tuple[str, str],
        *,
        row_state: BatchedToken2WavState | None = None,
        row_cache: torch.Tensor | ResidentAttCache | SharedPromptAttCache | None = None,
        row_generation: int | None = None,
    ) -> bool:
        """Whether a row belongs to ``cache_key``'s verified active prompt suffix generation."""
        if cache_key in self._prompt_att_rejected:
            return False
        current_prompt = self._prompt_att_caches.get(cache_key)
        current_gen = self._prompt_att_generations.get(cache_key)
        if current_prompt is None or current_gen is None:
            return False
        if self._prompt_att_verified.get(cache_key) != current_gen:
            return False
        if row_state is not None:
            if row_cache is None:
                row_cache = row_state.flow_cache.get("estimator_att_cache")
            if row_generation is None:
                row_generation = row_state.prompt_att_generation
        if isinstance(row_cache, SharedPromptAttCache):
            return row_cache.prompt is current_prompt and (row_generation is None or row_generation == current_gen)
        return row_generation is not None and row_generation == current_gen

    def _next_prompt_att_generation(
        self,
        feature: PromptFeatures,
        att_cache: Any,
        prev_generation: int | None,
    ) -> int | None:
        if not self._prompt_att_sharing:
            return prev_generation
        cache_key = feature.cache_key
        current_prompt = self._prompt_att_caches.get(cache_key)
        current_gen = self._prompt_att_generations.get(cache_key)
        if (
            current_prompt is not None
            and current_gen is not None
            and isinstance(att_cache, SharedPromptAttCache)
            and att_cache.prompt is current_prompt
        ):
            return current_gen
        return prev_generation

    def _share_prompt_att_rows(
        self,
        cache_key: tuple[str, str],
        prompt: torch.Tensor,
        rows: list[torch.Tensor | SharedPromptAttCache],
        *,
        row_generations: list[int | None] | None = None,
    ) -> list[torch.Tensor | SharedPromptAttCache]:
        """Share the immutable prompt suffix across request rows after bit-exact verification."""
        if not self._prompt_att_sharing or cache_key in self._prompt_att_rejected:
            return rows
        if not isinstance(prompt, torch.Tensor) or prompt.ndim != 7:
            self._prompt_att_rejected.add(cache_key)
            return rows
        shared_len = min(self._flow_cache_suffix, int(prompt.shape[5]))
        if shared_len <= 0:
            return rows
        if row_generations is not None and len(row_generations) != len(rows):
            raise ValueError(f"row generation count {len(row_generations)} != attention row count {len(rows)}")

        active_prompt = self._prompt_att_caches.get(cache_key)
        active_gen = self._prompt_att_generations.get(cache_key)
        matches_active = active_prompt is not None and prompt is active_prompt and active_gen is not None
        verified_gen = self._prompt_att_verified.get(cache_key)
        active_verified = matches_active and verified_gen is not None and verified_gen == active_gen

        if int(prompt.shape[5]) <= self._flow_cache_suffix and prompt.is_contiguous():
            prompt_segment = prompt
        else:
            prompt_segment = prompt[..., -shared_len:, :].detach()
            if not prompt_segment.is_contiguous():
                prompt_segment = prompt_segment.contiguous()

        tensor_indices = [idx for idx, row in enumerate(rows) if isinstance(row, torch.Tensor)]
        if not tensor_indices:
            shared_rows = [
                row for row in rows if isinstance(row, SharedPromptAttCache) and row.prompt is prompt_segment
            ]
            if shared_rows and matches_active and active_gen is not None and not active_verified:
                self._prompt_att_verified[cache_key] = active_gen
                logger.info(
                    "CFM prompt attention suffix verified bit-exact (prompt=%s rows=%d frames=%d)",
                    cache_key[0],
                    len(shared_rows),
                    shared_len,
                )
            elif shared_rows and not matches_active and cache_key not in self._prompt_att_verified:
                self._prompt_att_verified[cache_key] = 0
                logger.info(
                    "CFM prompt attention suffix verified bit-exact (prompt=%s rows=%d frames=%d)",
                    cache_key[0],
                    len(shared_rows),
                    shared_len,
                )
            return rows

        def _is_known_stale(idx: int) -> bool:
            if not matches_active or row_generations is None:
                return False
            row_gen = row_generations[idx]
            return row_gen is not None and row_gen != active_gen

        def _row_compatible(row: torch.Tensor) -> bool:
            return (
                row.ndim == 7
                and tuple(prompt.shape[:5]) == tuple(row.shape[:5])
                and prompt.shape[6] == row.shape[6]
                and prompt.dtype == row.dtype
                and prompt.device == row.device
                and int(row.shape[5]) >= shared_len
            )

        shareable: dict[int, bool] = {}
        newly_verified_count = 0
        for idx in tensor_indices:
            row = cast(torch.Tensor, rows[idx])
            stale = _is_known_stale(idx)
            if not _row_compatible(row):
                if stale:
                    shareable[idx] = False
                    continue
                self._prompt_att_rejected.add(cache_key)
                if matches_active:
                    self._prompt_att_verified.pop(cache_key, None)
                return [
                    r.materialize() if isinstance(r, SharedPromptAttCache) and r.prompt is prompt_segment else r
                    for r in rows
                ]
            if active_verified and row_generations is not None and row_generations[idx] == active_gen:
                shareable[idx] = True
                continue
            if not torch.equal(row[..., -shared_len:, :], prompt_segment):
                if stale:
                    shareable[idx] = False
                    continue
                logger.warning("CFM prompt attention suffix differs; disabling sharing for %s", cache_key[0])
                self._prompt_att_rejected.add(cache_key)
                if matches_active:
                    self._prompt_att_verified.pop(cache_key, None)
                return [
                    r.materialize() if isinstance(r, SharedPromptAttCache) and r.prompt is prompt_segment else r
                    for r in rows
                ]
            shareable[idx] = True
            newly_verified_count += 1

        if newly_verified_count > 0:
            if matches_active and active_gen is not None:
                if not active_verified:
                    self._prompt_att_verified[cache_key] = active_gen
                    matching_shared = sum(
                        1 for r in rows if isinstance(r, SharedPromptAttCache) and r.prompt is prompt_segment
                    )
                    logger.info(
                        "CFM prompt attention suffix verified bit-exact (prompt=%s rows=%d frames=%d)",
                        cache_key[0],
                        newly_verified_count + matching_shared,
                        shared_len,
                    )
            elif cache_key not in self._prompt_att_verified:
                self._prompt_att_verified[cache_key] = 0
                logger.info(
                    "CFM prompt attention suffix verified bit-exact (prompt=%s rows=%d frames=%d)",
                    cache_key[0],
                    len(rows),
                    shared_len,
                )

        for idx in tensor_indices:
            if shareable.get(idx, False):
                row = cast(torch.Tensor, rows[idx])
                rows[idx] = SharedPromptAttCache(row[..., :-shared_len, :].detach().clone(), prompt_segment)
                del row
        return rows

    def _prompt_att_segments_for_batch(
        self,
        features: PromptFeatures | list[PromptFeatures],
        batch_size: int,
    ) -> list[torch.Tensor | None] | None:
        """Resolve per-row shared prompt suffix views for in-place Whole-Euler replay."""
        if not self._prompt_att_sharing:
            return None
        if not isinstance(features, list):
            cache_key = features.cache_key
            if cache_key in self._prompt_att_rejected:
                return None
            prompt = self._get_prompt_att_cache(cache_key)
            return [prompt] * batch_size if prompt is not None else None
        segments: list[torch.Tensor | None] = []
        any_present = False
        for feature in features:
            cache_key = feature.cache_key
            prompt = None if cache_key in self._prompt_att_rejected else self._get_prompt_att_cache(cache_key)
            if prompt is not None:
                any_present = True
            segments.append(prompt)
        return segments if any_present else None

    def _prompt_att_verified_for_batch(
        self,
        features: PromptFeatures | list[PromptFeatures],
        batch_size: int,
        *,
        states: list[BatchedToken2WavState] | None = None,
    ) -> list[bool] | None:
        """Resolve per-row verification flags so verified voices skip device syncs in steady state."""
        if not self._prompt_att_sharing:
            return None
        if not isinstance(features, list):
            cache_key = features.cache_key
            if cache_key in self._prompt_att_rejected or cache_key not in self._prompt_att_caches:
                return None
            if states is None:
                return [False] * batch_size
            return [self._row_is_prompt_att_verified(cache_key, row_state=state) for state in states]
        if states is not None and len(states) != len(features):
            raise ValueError(f"feature count {len(features)} != state count {len(states)}")
        return [
            self._row_is_prompt_att_verified(
                feature.cache_key,
                row_state=(states[idx] if states is not None else None),
            )
            for idx, feature in enumerate(features)
        ]

    def _apply_prompt_att_sharing(
        self,
        features: PromptFeatures | list[PromptFeatures],
        rows: list[torch.Tensor | SharedPromptAttCache],
        *,
        row_generations: list[int | None] | None = None,
    ) -> list[torch.Tensor | SharedPromptAttCache]:
        """Apply per-voice immutable prompt suffix sharing to estimator attention rows."""
        if not self._prompt_att_sharing or not rows:
            return rows
        if row_generations is not None and len(row_generations) != len(rows):
            raise ValueError(f"row generation count {len(row_generations)} != attention row count {len(rows)}")
        if not isinstance(features, list):
            prompt_att = self._get_prompt_att_cache(features.cache_key)
            if prompt_att is None:
                return rows
            return self._share_prompt_att_rows(
                features.cache_key,
                prompt_att,
                rows,
                row_generations=row_generations,
            )
        if len(features) != len(rows):
            raise ValueError(f"feature count {len(features)} != attention row count {len(rows)}")
        grouped_indices: dict[tuple[str, str], list[int]] = {}
        for row_idx, feature in enumerate(features):
            grouped_indices.setdefault(feature.cache_key, []).append(row_idx)
        updated = list(rows)
        for cache_key, indices in grouped_indices.items():
            prompt_att = self._get_prompt_att_cache(cache_key)
            if prompt_att is None:
                continue
            shared_group = self._share_prompt_att_rows(
                cache_key,
                prompt_att,
                [updated[idx] for idx in indices],
                row_generations=([row_generations[idx] for idx in indices] if row_generations is not None else None),
            )
            for idx, shared_row in zip(indices, shared_group, strict=True):
                updated[idx] = shared_row
        return updated

    @staticmethod
    def _stack_estimator_att(rows: list[torch.Tensor]) -> torch.Tensor:
        """Stack per-request ``(n_t, depth, 2, ...)`` caches into CFG order ``[cond x B | uncond x B]``."""
        rows = _materialize_att_rows(rows)
        return torch.cat((*[row[:, :, :, 0:1] for row in rows], *[row[:, :, :, 1:2] for row in rows]), dim=3)

    @staticmethod
    def _stack_segmented_att_step(rows: list[torch.Tensor | SegmentedAttCache], step: int, offset: int) -> torch.Tensor:
        first = rows[0]
        batch = len(rows)
        shape = (1, *first.shape[1:3], 2 * batch, first.shape[4], offset, first.shape[-1])
        stacked = torch.empty(shape, device=first.device, dtype=first.dtype)
        targets = stacked.unflatten(3, (2, batch))
        for i, row in enumerate(rows):
            width = int(row.shape[-2])
            target = targets[:, :, :, :, i, :, :width, :]
            if isinstance(row, SegmentedAttCache):
                row.copy_to(target, step=step)
            else:
                target.copy_(row[step : step + 1])
            if width < offset:
                targets[:, :, :, :, i, :, width:, :].zero_()
        return stacked[0]

    @staticmethod
    def _cat_or_view_axis(tensors: list[torch.Tensor], dim: int) -> torch.Tensor:
        return tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=dim)

    @staticmethod
    def _stack_estimator_cnn(ecnn_list: list[torch.Tensor]) -> torch.Tensor:
        """Stack per-request ``(steps, depth, 2, ...)`` CNN caches into ``[cond x B | uncond x B]``."""
        if len(ecnn_list) == 1:
            return ecnn_list[0]
        conditional_cnn = [t[:, :, 0:1] for t in ecnn_list]
        unconditional_cnn = [t[:, :, 1:2] for t in ecnn_list]
        return torch.cat((*conditional_cnn, *unconditional_cnn), dim=2)

    def _stack_flow_cache(
        self,
        states: list[BatchedToken2WavState],
        *,
        include_conformer: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        """Stack estimator CNN caches and, when needed, conformer caches.

        Estimator attention history stays per request; eager CFM stacks only
        the current timestep. Callers that already ran the encoder skip the
        conformer caches with ``include_conformer=False``.
        """
        flows = [state.flow_cache for state in states]
        return {
            "conformer_cnn_cache": (
                self._cat_or_view_axis([flow["conformer_cnn_cache"] for flow in flows], dim=0)
                if include_conformer
                else None
            ),
            "conformer_att_cache": (
                self._cat_or_view_axis([flow["conformer_att_cache"] for flow in flows], dim=1)
                if include_conformer
                else None
            ),
            "estimator_cnn_cache": self._stack_estimator_cnn([flow["estimator_cnn_cache"] for flow in flows]),
        }

    def _whole_euler_active(self) -> bool:
        wrapper = self._whole_euler_graph_wrapper
        return wrapper is not None and wrapper.enabled and self._trt_stepper is None

    def _cfm_watchdog_mode(self, *, ragged: bool = False) -> str:
        if ragged and self._whole_euler_ragged_active():
            return "ragged_whole_euler"
        if self._whole_euler_active():
            return "whole_euler"
        return "eager"

    def _whole_euler_ragged_active(self) -> bool:
        """Whether Whole-Euler graphs also solve ragged (per-row length) batches."""
        return self._whole_euler_active() and self._whole_euler_graph_wrapper.ragged_body is not None

    def _ragged_merge_fits(self, states: list[BatchedToken2WavState], token_counts: list[int]) -> bool:
        """Ragged Whole-Euler is on, the rows share a CNN cache shape, and each row's tokens encode at once."""
        return (
            2 <= len(states) == len(token_counts)
            and self._whole_euler_ragged_active()
            and len({tuple(state.flow_cache["estimator_cnn_cache"].shape) for state in states}) == 1
            and all(count <= self._max_encode_token_frames([s]) for count, s in zip(token_counts, states, strict=True))
        )

    def can_merge_state_shapes(self, states: list[BatchedToken2WavState], token_counts: list[int]) -> bool:
        """Whether mixed onset/continuation rows fit ragged Whole-Euler."""
        caches = [state.flow_cache.get("estimator_att_cache") for state in states]
        return (
            all(isinstance(cache, (torch.Tensor, SharedPromptAttCache, SegmentedAttCache)) for cache in caches)
            and len({(tuple(cache.shape[:-2]), int(cache.shape[-1]), cache.dtype, cache.device) for cache in caches})
            == 1
            and self._ragged_merge_fits(states, token_counts)
        )

    def can_merge_row_offsets(self, states: list[BatchedToken2WavState], token_counts: list[int]) -> bool:
        """Whether continuation rows whose caches differ only in length fit one slot-pool ragged solve.

        ``row_offset_merge``: every estimator cache must be resident in the
        Whole-Euler slot pool, where each row attends its own frames;
        ``decode_ragged_batch`` runs the encoder once per conformer cache length.
        """
        if not (self._row_offset_merge and self._ragged_merge_fits(states, token_counts)):
            return False
        pool = self._whole_euler_graph_wrapper.slot_pool
        caches = [state.flow_cache.get("estimator_att_cache") for state in states]
        return pool is not None and all(isinstance(cache, ResidentAttCache) and cache.pool is pool for cache in caches)

    @torch.inference_mode()
    def precapture_hift(self) -> int:
        """Capture every configured HiFT graph (prompt-independent) once, before serving; returns the count."""
        wrapper = self.hift_graph_wrapper
        if wrapper is None or wrapper.graph:
            return 0
        with _autocast_disabled(wrapper.device):
            wrapper.capture()
        return len(wrapper.graph)

    @torch.inference_mode()
    @_cfm_matmul_tf32
    def precapture_whole_euler(
        self, features: PromptFeatures, *, setup_batch_limit: int = 1, startup_batch_limit: int = 0
    ) -> int:
        """Capture the Whole-Euler graphs of every cache length this prompt's streams pass through.

        Runs in ``_decode_cfm``'s precision (``_cfm_matmul_tf32``, ``_autocast``):
        a graph replays the kernels it was captured with. Returns the count.
        """
        if not self._whole_euler_active():
            return 0
        wrapper = self._whole_euler_graph_wrapper
        prompt_len = int(features.mels.shape[1])
        steady = prompt_len + self._flow_cache_suffix
        with self._cfm_autocast(wrapper.device):
            captured = wrapper.precapture(
                offsets=range(prompt_len, steady + 1),
                startup_batch_limit=startup_batch_limit,
                steady=steady,
                channels=int(features.mels.shape[2]),
                spk_dim=int(self.flow.spk_embed_affine_layer.out_features),
                keep=(prompt_len, self._flow_cache_suffix),
                setup_batch_limit=setup_batch_limit
                if wrapper.device.type == "cuda" and torch.version.hip is None
                else 1,
                tail_frames=(self._pre_lookahead_len() or 0) * int(getattr(self.flow, "token_mel_ratio", 2)),
            )
        if wrapper.device.type == "cuda" and torch.version.hip is None:
            stager = getattr(self, "_cfm_index_stager", None)
            if not isinstance(stager, DeviceStager):
                stager = self._cfm_index_stager = DeviceStager(dtype=torch.int64, slots=32, group=8, capacity=256)
            for _ in range(stager._slots):
                stager([0], wrapper.device)
        return captured

    def _create_initial_states(
        self,
        features: PromptFeatures,
        batch_size: int,
    ) -> list[BatchedToken2WavState]:
        prompt_tokens, speakers, prompt_mels = self._repeat_prompt(features, batch_size)
        lookahead_width = self._pre_lookahead_len()
        width = 3 if lookahead_width is None else lookahead_width
        if getattr(self, "_setup_lookahead_from_prompt", False) and int(prompt_tokens.shape[1]) >= width:
            lookahead = prompt_tokens[:, :width]
        else:
            lookahead = prompt_tokens.new_full((batch_size, width), _SILENCE_TOKEN)
        with self._autocast(prompt_tokens.device):
            self._watchdog.phase(
                "setup/encoder",
                {
                    "batch_size": batch_size,
                    "codec_frames": int(prompt_tokens.shape[1]) + int(lookahead.shape[1]),
                },
            )
            hidden, conformer_cnn, conformer_att = self._encode_chunk(
                torch.cat((prompt_tokens, lookahead), dim=1),
                last_chunk=False,
                cnn_cache=None,
                att_cache=None,
            )
            projected_speakers = self._project_speakers(speakers)
            # The prompt cache never reaches the trim length; ``att_keep`` only
            # tells the Whole-Euler arena the steady cache length to reserve.
            self._watchdog.phase(
                "setup/cfm",
                {
                    "batch_size": batch_size,
                    "mel_frames": int(prompt_mels.shape[1]),
                    "cfm_mode": self._cfm_watchdog_mode(),
                },
            )
            _, estimator_cnn, estimator_att = self._decode_cfm(
                hidden.transpose(1, 2).contiguous(),
                projected_speakers,
                prompt_mels.transpose(1, 2).contiguous(),
                cnn_cache=None,
                att_cache=None,
                att_keep=(int(prompt_mels.shape[1]), self._flow_cache_suffix),
                **({"prompt_rows": True} if prompt_tokens.is_cuda else {}),
            )
        flow_cache = {
            "conformer_cnn_cache": conformer_cnn,
            "conformer_att_cache": conformer_att,
            "estimator_cnn_cache": estimator_cnn,
            "estimator_att_cache": estimator_att,
        }
        split = self._split_flow_cache(flow_cache, batch_size)
        mel_channels = int(prompt_mels.shape[2])
        return [
            BatchedToken2WavState(
                flow_cache=row,
                hift_cache={
                    "mel": prompt_mels.new_zeros((1, mel_channels, 0)),
                    "source": prompt_mels.new_zeros((1, 1, 0)),
                    "speech": prompt_mels.new_zeros((1, 0)),
                },
            )
            for row in split
        ]

    def _setup_cache_key(self, features: PromptFeatures) -> tuple[tuple[str, str], int]:
        bucket_frames = (
            self._cfm_graph_bucket_frames
            if self._cfm_graph_wrapper is not None and self._cfm_graph_wrapper.enabled
            else 0
        )
        return (features.cache_key, bucket_frames)

    def has_cached_setup(self, features: PromptFeatures) -> bool:
        """Whether :meth:`setup_batch` would hit its cache now; read-only."""
        key = self._setup_cache_key(features)
        return key in self._setup_cache or key in self._setup_host_cache or key in self._active_setups

    def _ready_setup(self, key):
        cached = self._setup_cache.get(key)
        if cached is not None:
            self._setup_cache.move_to_end(key)
            return cached
        active = self._active_setups.get(key)
        if active is not None:
            self._active_setup_hits += 1
            if self._active_setup_hits in (1, 32, 128):
                logger.info("MiniCPM-o reused %d active reference setups", self._active_setup_hits)
        return active

    def _remember_setup(self, key, state, device):
        if self._setup_cache_size <= 0:
            return
        self._setup_cache[key] = state
        while len(self._setup_cache) > self._setup_cache_size:
            self._setup_cache.popitem(last=False)
        if device.type == "cuda":
            self._active_setups[key] = state

    @staticmethod
    def _copy_setup_state(state: BatchedToken2WavState, device: torch.device) -> BatchedToken2WavState:
        def copy(tensors):
            output = {}
            for k, v in tensors.items():
                dst = torch.empty_like(v, device=device, pin_memory=device.type == "cpu")
                dst.copy_(v, non_blocking=True)
                output[k] = dst
            return output

        return BatchedToken2WavState(copy(state.flow_cache), copy(state.hift_cache))

    def setup_batch(self, features: PromptFeatures, batch_size: int) -> list[BatchedToken2WavState]:
        """Initial states for ``batch_size`` requests sharing one prompt.

        Every request starts from the same prompt tokens, speaker, mels and
        noise, so the prompt is solved once and all requests share that one
        read-only state. Decoding writes a state only where Whole-Euler updates
        an estimator cache in place, which needs a cache held by one request
        and allocated with room for its new length; the prompt cache is shared
        and allocated exactly, and the first chunk always grows it. Solving it
        per batch size recomputed identical rows and cached one ~0.3 GiB
        estimator cache copy per request.
        """
        # Capture the policy before setup: graph capture may disable the wrapper
        # after padding has already been chosen for these initial states.
        cache_key = self._setup_cache_key(features)
        state = self._ready_setup(cache_key)
        if state is not None:
            updated_state = self._record_setup_state_prompt_att(features.cache_key, state)
            if updated_state is not state:
                state = updated_state
                self._remember_setup(cache_key, state, features.mels.device)
        else:
            host_entry = self._setup_host_cache.get(cache_key)
            if host_entry is not None:
                self._setup_host_cache.move_to_end(cache_key)
                host_state, ready, device = host_entry
                torch.npu.current_stream(device).wait_event(ready)
                state = self._copy_setup_state(host_state, device)
            else:
                (state,) = self._create_initial_states(features, 1)
                device = features.mels.device
                if self._setup_host_cache_size and device.type == "npu":
                    pinned = self._copy_setup_state(state, torch.device("cpu"))
                    ready = torch.npu.current_stream(device).record_event()
                    self._setup_host_cache[cache_key] = (pinned, ready, device)
                    while len(self._setup_host_cache) > self._setup_host_cache_size:
                        self._setup_host_cache.popitem(last=False)
            state = self._record_setup_state_prompt_att(features.cache_key, state)
            self._remember_setup(cache_key, state, features.mels.device)
        return [state] * batch_size

    def setup_prompts(self, features: list[PromptFeatures], max_batch: int) -> list[BatchedToken2WavState]:
        """Experimental equal-shape reference setup, preserving voice order."""
        if max_batch < 1:
            raise ValueError("max_batch must be positive")
        states: list[BatchedToken2WavState | None] = [None] * len(features)
        groups: dict[tuple, list[int]] = {}
        for row, feature in enumerate(features):
            key = self._setup_cache_key(feature)
            cached = self._ready_setup(key)
            if cached is not None:
                updated_state = self._record_setup_state_prompt_att(feature.cache_key, cached)
                if updated_state is not cached:
                    cached = updated_state
                    self._remember_setup(key, cached, feature.mels.device)
                states[row] = cached
            else:
                signature = tuple(
                    (tuple(t.shape[1:]), t.dtype, t.device)
                    for t in (feature.speech_tokens, feature.speaker_embedding, feature.mels)
                )
                groups.setdefault(signature, []).append(row)
        for rows in groups.values():
            for start in range(0, len(rows), max_batch):
                selected = rows[start : start + max_batch]
                group = [features[row] for row in selected]
                # Capture may disable padding during this setup. Keep its
                # original policy in the cache key, then recheck for the next group.
                cache_keys = [self._setup_cache_key(feature) for feature in group]
                if len(group) == 1:
                    created = self._create_initial_states(group[0], 1)
                else:
                    combined = PromptFeatures(
                        cache_key=("", ""),
                        speech_tokens=torch.cat([f.speech_tokens for f in group]),
                        speaker_embedding=torch.cat([f.speaker_embedding for f in group]),
                        mels=torch.cat([f.mels for f in group]),
                    )
                    created = self._create_initial_states(combined, len(group))
                for row, state, cache_key in zip(selected, created, cache_keys, strict=True):
                    state = self._record_setup_state_prompt_att(features[row].cache_key, state)
                    states[row] = state
                    self._remember_setup(cache_key, state, features[row].mels.device)
        assert all(state is not None for state in states)
        return cast(list[BatchedToken2WavState], states)

    @staticmethod
    def _fade_in_out(
        speech: torch.Tensor,
        previous: torch.Tensor,
        window: torch.Tensor,
    ) -> torch.Tensor:
        """Blend the overlap into ``speech`` in place and return its storage."""
        overlap = min(
            int(window.shape[0] // 2),
            int(speech.shape[-1]),
            int(previous.shape[-1]),
        )
        if overlap > 0:
            speech[..., :overlap] = (
                speech[..., :overlap] * window[:overlap] + previous[..., -overlap:] * window[-overlap:]
            )
        return speech

    def decode_batch(
        self,
        tokens: torch.Tensor,
        features: PromptFeatures | list[PromptFeatures],
        states: list[BatchedToken2WavState],
        *,
        last_chunk: bool,
        flush_encoder: bool = False,
    ) -> tuple[list[torch.Tensor], list[BatchedToken2WavState]]:
        batch_size = int(tokens.shape[0])
        if batch_size != len(states):
            raise ValueError(f"tokens batch {batch_size} != state batch {len(states)}")
        # The encoder's pre-lookahead convolution consumes ``pre_lookahead_len``
        # frames of right context and keeps no left cache, so a non-final chunk
        # must carry at least one full kernel. Only the final chunk is allowed
        # to be shorter: ``forward_chunk`` zero-pads it by the lookahead width.
        lookahead = self._pre_lookahead_len()
        num_frames = int(tokens.shape[1])
        if lookahead is not None and not last_chunk:
            if num_frames <= lookahead:
                raise RuntimeError(
                    "MiniCPMO45Code2WavBatchError "
                    f'{{"reason":"chunk_below_lookahead_window","frames":{num_frames},'
                    f'"minimum":{lookahead + 1}}}'
                )
        # A non-async Talker dump can land thousands of codec tokens in one
        # Code2Wav prefill. CosyVoice RelPos PE (max_len=5000) plus 2x upsample
        # cannot score that in one ``forward_chunk`` (6968 vs 985 on NPU).
        max_frames = self._max_encode_token_frames(states)
        slices = plan_token2wav_encode_slices(
            num_frames,
            max_frames=max_frames,
            min_nonfinal=(lookahead + 1) if lookahead is not None else 1,
            last_chunk=last_chunk,
        )
        if len(slices) > 1:
            logger.info(
                "MiniCPM-o Code2Wav splitting %d codec tokens into %d encoder windows "
                "(max_frames=%d) to stay inside RelPos PE.",
                num_frames,
                len(slices),
                max_frames,
            )
            parts: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
            current = states
            for index, (start, end) in enumerate(slices):
                is_last_piece = index == len(slices) - 1
                audios, current = self._decode_batch_once(
                    tokens[:, start:end],
                    features,
                    current,
                    last_chunk=last_chunk and is_last_piece,
                    flush_encoder=flush_encoder and is_last_piece,
                )
                for row, audio in enumerate(audios):
                    parts[row].append(audio)
            merged = [
                torch.cat(row_parts) if row_parts else tokens.new_zeros((0,), dtype=torch.float32)
                for row_parts in parts
            ]
            return merged, current
        return self._decode_batch_once(
            tokens,
            features,
            states,
            last_chunk=last_chunk,
            flush_encoder=flush_encoder,
        )

    def _decode_batch_once(
        self,
        tokens: torch.Tensor,
        features: PromptFeatures | list[PromptFeatures],
        states: list[BatchedToken2WavState],
        *,
        last_chunk: bool,
        flush_encoder: bool = False,
    ) -> tuple[list[torch.Tensor], list[BatchedToken2WavState]]:
        batch_size = int(tokens.shape[0])
        prompt_lengths, projected_speakers = self._batch_conditioning(features, batch_size)
        prompt_len = max(prompt_lengths)
        att_keep = (prompt_len, self._flow_cache_suffix)
        discard_flow_cache = last_chunk and tokens.device.type == "npu"
        prompt_att_cache = self._get_prompt_att_cache(features.cache_key) if not isinstance(features, list) else None
        prompt_cache_key = features.cache_key if not isinstance(features, list) else None
        row_generations = [state.prompt_att_generation for state in states]
        prompt_att_segments = self._prompt_att_segments_for_batch(features, batch_size)
        prompt_att_verified = self._prompt_att_verified_for_batch(features, batch_size, states=states)
        with self._autocast(tokens.device):
            self._watchdog.phase(
                "decode/encoder",
                {
                    "batch_size": batch_size,
                    "codec_frames": int(tokens.shape[1]),
                    "last_chunk": last_chunk,
                },
            )
            # Replay must use the same autocast context as startup capture.
            # A captured encoder graph stacks the conformer caches into its own inputs.
            graphed = (
                self._graph_encode(tokens, states, last_chunk=True)
                if last_chunk or flush_encoder
                else self._graph_encode(tokens, states)
            )
            flow_cache = self._stack_flow_cache(states, include_conformer=graphed is None)
            # A graph's shared results are read below and copied per row by _split_flow_cache.
            hidden, conformer_cnn, conformer_att = graphed or self._encode_chunk(
                tokens,
                last_chunk=last_chunk or flush_encoder,
                cnn_cache=flow_cache["conformer_cnn_cache"],
                att_cache=flow_cache["conformer_att_cache"],
                precaptured_checked=True,
            )
            cond = hidden.new_zeros((hidden.shape[0], hidden.shape[2], hidden.shape[1]))
            self._watchdog.phase(
                "decode/cfm",
                {
                    "batch_size": batch_size,
                    "hidden_frames": int(hidden.shape[1]),
                    "cfm_mode": self._cfm_watchdog_mode(),
                },
            )
            chunk_mel, estimator_cnn, estimator_att = self._decode_cfm(
                hidden.transpose(1, 2).contiguous(),
                projected_speakers,
                cond,
                cnn_cache=flow_cache["estimator_cnn_cache"],
                att_cache=[state.flow_cache["estimator_att_cache"] for state in states],
                att_keep=att_keep,
                prompt_lengths=prompt_lengths,
                prompt_att_cache=prompt_att_cache,
                prompt_cache_key=prompt_cache_key,
                prompt_att_segments=prompt_att_segments,
                prompt_att_verified=prompt_att_verified,
                prompt_att_row_generations=row_generations,
                discard_att_rows=[True] * batch_size if discard_flow_cache else None,
            )
        self._watchdog.phase(
            "decode/cache_materialization",
            {"batch_size": batch_size, "prompt_frames": prompt_lengths},
        )
        if discard_flow_cache:
            new_flow = [state.flow_cache for state in states]
        else:
            trimmed_conformer_att = self._trim_conformer_cache(conformer_att, prompt_len)
            conformer_att_owned = self._owns_trimmed_conformer_att(conformer_att, trimmed_conformer_att)
            new_flow = self._split_flow_cache(
                {
                    "conformer_cnn_cache": conformer_cnn,
                    "conformer_att_cache": trimmed_conformer_att,
                    "estimator_cnn_cache": estimator_cnn,
                    "estimator_att_cache": estimator_att,
                },
                batch_size,
                estimator_att_keep=att_keep,
                conformer_att_owned=conformer_att_owned,
                prompt_att_cache=prompt_att_cache,
                prompt_cache_key=prompt_cache_key,
                prompt_att_row_generations=row_generations,
            )
            del estimator_att
            for cache, row_prompt_len in zip(new_flow, prompt_lengths, strict=True):
                if row_prompt_len != prompt_len:
                    cache["conformer_att_cache"] = self._trim_conformer_cache(
                        cache["conformer_att_cache"], row_prompt_len
                    )
                cache["estimator_att_cache"] = _trim_streaming_cache(
                    cache["estimator_att_cache"], row_prompt_len, self._flow_cache_suffix
                )
            if self._prompt_att_sharing:
                shared_att = self._apply_prompt_att_sharing(
                    features,
                    [cache.pop("estimator_att_cache") for cache in new_flow],
                    row_generations=row_generations,
                )
                for cache, shared in zip(new_flow, shared_att, strict=True):
                    cache["estimator_att_cache"] = shared
        old_mel = self._hift_cache_batch(states, "mel")
        old_source = self._hift_cache_batch(states, "source")
        old_speech = self._hift_cache_batch(states, "speech")
        self._watchdog.phase(
            "decode/hift",
            {"batch_size": batch_size, "mel_frames": int(old_mel.shape[2] + chunk_mel.shape[2])},
        )
        speech, source, next_mel = self._hift_from_parts(old_mel, chunk_mel, old_source)
        if old_speech.shape[-1] > 0:
            window = self.speech_window.to(device=speech.device, dtype=speech.dtype)
            speech = self._fade_in_out(speech, old_speech, window)
        next_hift = {
            "mel": next_mel,
            "source": source[..., -self.source_cache_len :].detach(),
            "speech": speech[..., -self.source_cache_len :].detach(),
        }
        emitted = speech if last_chunk else speech[..., : -self.source_cache_len]
        self._watchdog.phase(
            "decode/output_copy",
            {"batch_size": batch_size, "audio_samples": int(emitted.shape[-1])},
        )
        batch_snapshot = emitted.is_cuda and batch_size > 1
        if batch_snapshot:
            emitted = emitted.float()
            next_hift = {name: value.detach().clone() for name, value in next_hift.items()}
        next_states = [
            BatchedToken2WavState(
                flow_cache=new_flow[row],
                hift_cache={
                    name: value[row : row + 1] if batch_snapshot else value[row : row + 1].detach().clone()
                    for name, value in next_hift.items()
                },
                prompt_att_generation=self._next_prompt_att_generation(
                    features[row] if isinstance(features, list) else features,
                    new_flow[row]["estimator_att_cache"],
                    states[row].prompt_att_generation,
                ),
            )
            for row in range(batch_size)
        ]
        audios = [emitted[row].reshape(-1).to(dtype=torch.float32) for row in range(batch_size)]
        return audios, next_states

    @staticmethod
    def _require_complete_ragged_outputs(
        audios: list[torch.Tensor | None],
        next_states: list[BatchedToken2WavState | None],
    ) -> tuple[list[torch.Tensor], list[BatchedToken2WavState]]:
        missing_audio_rows = [row for row, audio in enumerate(audios) if audio is None]
        missing_state_rows = [row for row, state in enumerate(next_states) if state is None]
        if missing_audio_rows or missing_state_rows:
            raise RuntimeError(
                "MiniCPMO45Code2WavBatchError "
                f'{{"reason":"incomplete_ragged_output","audio_rows":{missing_audio_rows},'
                f'"state_rows":{missing_state_rows}}}'
            )
        return (
            cast(list[torch.Tensor], audios),
            cast(list[BatchedToken2WavState], next_states),
        )

    def decode_ragged_batch(
        self,
        tokens: list[torch.Tensor],
        features: PromptFeatures | list[PromptFeatures],
        states: list[BatchedToken2WavState],
        *,
        last_chunks: list[bool],
        discard_final: bool = False,
    ) -> tuple[list[torch.Tensor], list[BatchedToken2WavState]]:
        batch_size = len(tokens)
        if batch_size != len(states) or batch_size != len(last_chunks):
            raise ValueError("ragged token, state, and final-flag batches must have the same size")
        if batch_size == 0:
            return [], []

        lookahead = self._pre_lookahead_len()
        for row, (row_tokens, last_chunk) in enumerate(zip(tokens, last_chunks, strict=True)):
            num_frames = int(row_tokens.numel())
            if lookahead is not None and not last_chunk and num_frames <= lookahead:
                raise RuntimeError(
                    "MiniCPMO45Code2WavBatchError "
                    f'{{"reason":"chunk_below_lookahead_window","row":{row},'
                    f'"frames":{num_frames},"minimum":{lookahead + 1}}}'
                )

        max_frames = self._max_encode_token_frames(states)
        per_request_att = self._whole_euler_ragged_active()
        if (self._whole_euler_active() and not per_request_att) or any(
            int(row_tokens.numel()) > max_frames for row_tokens in tokens
        ):
            # decode_batch owns the RelPos-safe encoder slicing used by
            # non-async Talker dumps. Preserve that path for overlong rows.
            # Whole-Euler graphs that cannot run the ragged kernel also take
            # this path: under concurrency most batches hold some request's
            # short final chunk, and one padded eager DiT would run the whole
            # batch ungraphed on a stacked copy of every cache. Otherwise short
            # duplex chunks share one padded DiT solve, graphed when possible.
            exact_groups: dict[tuple[Any, ...], list[int]] = {}
            for row, (row_tokens, last_chunk) in enumerate(zip(tokens, last_chunks, strict=True)):
                key = (state_shape_signature(states[row]), int(row_tokens.numel()), last_chunk)
                exact_groups.setdefault(key, []).append(row)
            audios: list[torch.Tensor | None] = [None] * batch_size
            next_states: list[BatchedToken2WavState | None] = [None] * batch_size
            for (*_, last_chunk), rows in exact_groups.items():
                group_audio, group_states = self.decode_batch(
                    torch.stack([tokens[row] for row in rows], dim=0),
                    [features[row] for row in rows] if isinstance(features, list) else features,
                    [states[row] for row in rows],
                    last_chunk=last_chunk,
                )
                for group_row, row in enumerate(rows):
                    audios[row] = group_audio[group_row]
                    next_states[row] = group_states[group_row]
            return self._require_complete_ragged_outputs(audios, next_states)
        encoder_groups: dict[tuple[Any, ...], list[int]] = {}
        for row, (row_tokens, state, last_chunk) in enumerate(zip(tokens, states, last_chunks, strict=True)):
            # Onset and continuation rows may differ in conformer cache length: encode them apart;
            # the estimator caches stay per-request rows in the ragged Whole-Euler solve.
            key = (
                tuple(state.flow_cache["conformer_cnn_cache"].shape),
                tuple(state.flow_cache["conformer_att_cache"].shape),
                int(row_tokens.numel()),
                last_chunk,
            )
            encoder_groups.setdefault(key, []).append(row)

        hidden_rows: list[torch.Tensor | None] = [None] * batch_size
        conformer_cnn_rows: list[torch.Tensor | None] = [None] * batch_size
        conformer_att_rows: list[torch.Tensor | None] = [None] * batch_size
        terminal = getattr(self, "_terminal_flow_graph", None)
        if discard_final and terminal is not None and not self.flow.training and not torch.is_grad_enabled():
            with self._autocast(tokens[0].device):
                if terminal.compatible():
                    final_rows = [
                        row
                        for row, final in enumerate(last_chunks)
                        if final and terminal.accepts(tokens[row], states[row])
                    ]
                    for start in range(0, len(final_rows), terminal.rows):
                        group = final_rows[start : start + terminal.rows]
                        for row, hidden in zip(group, terminal.run(tokens, states, group), strict=True):
                            hidden_rows[row] = hidden
        if self._padded_flow_encoder is not None:
            terminal_rows = []
            continuation_rows = []
            width_cap = self._chunk_encoder_steady_width
            mixed = batch_size <= 4 and any(last_chunks) and not all(last_chunks)
            exact_graphs = self._encoder_graphs
            for (_, att_shape, width, last_chunk), rows in encoder_groups.items():
                history = att_shape[3]
                fits_history = history > 0 and history <= self._padded_flow_history and history % 2 == 0
                valid_frames = width if last_chunk else width - (lookahead or 0)
                if not fits_history or valid_frames < 2 or width > width_cap:
                    mixed = False
                    continue
                if last_chunk:
                    terminal_rows.extend(rows)
                elif width != width_cap:
                    mixed = False
                elif self._padded_flow_continuations and (
                    exact_graphs is None or (len(rows), width, history) not in exact_graphs.graphs
                ):
                    continuation_rows.extend(rows)
            if mixed:
                # Use the spare tail slots only when the entire batch fits in one replay.
                padded_batches = [list(range(batch_size))]
            else:
                padded_batches = [terminal_rows[start : start + 4] for start in range(0, len(terminal_rows), 4)]
                padded_batches.extend(
                    continuation_rows[start : start + 4]
                    for start in range(0, len(continuation_rows), 4)
                    if len(continuation_rows) - start >= 2
                )
            for rows in padded_batches:
                outputs = self._encode_padded_flow_chunks(
                    [tokens[row] for row in rows], [states[row] for row in rows], [last_chunks[row] for row in rows]
                )
                for row, (hidden, cnn, att) in zip(rows, outputs, strict=True):
                    hidden_rows[row], conformer_cnn_rows[row], conformer_att_rows[row] = hidden, cnn, att
        for (*_, last_chunk), rows in encoder_groups.items():
            rows = [row for row in rows if hidden_rows[row] is None]
            if not rows:
                continue
            group_states = [states[row] for row in rows]
            group_tokens = torch.stack([tokens[row] for row in rows], dim=0)
            with self._autocast(group_tokens.device):
                self._watchdog.phase(
                    "decode/encoder",
                    {
                        "batch_size": len(rows),
                        "codec_frames": int(group_tokens.shape[1]),
                        "ragged_rows": rows,
                        "last_chunk": last_chunk,
                    },
                )
                # With several groups the next replay rewrites the shared graph results, so they are copied.
                copy_outputs = len(encoder_groups) > 1
                graphed = None if last_chunk else self._graph_encode(group_tokens, group_states, copy_outputs)
                # The encoder reads only the conformer caches.
                if graphed is None:
                    graphed = self._encode_chunk(
                        group_tokens,
                        last_chunk=last_chunk,
                        cnn_cache=torch.cat([state.flow_cache["conformer_cnn_cache"] for state in group_states]),
                        att_cache=torch.cat([state.flow_cache["conformer_att_cache"] for state in group_states], dim=1),
                        precaptured_checked=True,
                    )
                hidden, conformer_cnn, conformer_att = graphed
            for group_row, row in enumerate(rows):
                hidden_rows[row] = hidden[group_row : group_row + 1]
                conformer_cnn_rows[row] = conformer_cnn[group_row : group_row + 1]
                conformer_att_rows[row] = conformer_att[:, group_row : group_row + 1]

        missing_hidden_rows = [row for row, value in enumerate(hidden_rows) if value is None]
        if missing_hidden_rows:
            raise RuntimeError(
                f'MiniCPMO45Code2WavBatchError {{"reason":"incomplete_encoder_output","rows":{missing_hidden_rows}}}'
            )
        resolved_hidden = cast(list[torch.Tensor], hidden_rows)
        hidden_lengths = [int(value.shape[1]) for value in resolved_hidden]
        padded_hidden = _pad_hidden_rows(resolved_hidden, hidden_lengths)

        flow_cache = self._stack_flow_cache(states, include_conformer=False)
        prompt_lengths, projected_speakers = self._batch_conditioning(features, batch_size)
        prompt_att_cache = self._get_prompt_att_cache(features.cache_key) if not isinstance(features, list) else None
        prompt_cache_key = features.cache_key if not isinstance(features, list) else None
        row_generations = [state.prompt_att_generation for state in states]
        prompt_att_segments = self._prompt_att_segments_for_batch(features, batch_size)
        prompt_att_verified = self._prompt_att_verified_for_batch(features, batch_size, states=states)
        discard_att_rows = last_chunks if padded_hidden.device.type == "npu" else None
        with self._autocast(padded_hidden.device):
            cond = padded_hidden.new_zeros((padded_hidden.shape[0], padded_hidden.shape[2], padded_hidden.shape[1]))
            self._watchdog.phase(
                "decode/cfm",
                {
                    "batch_size": batch_size,
                    "hidden_frames": hidden_lengths,
                    "cfm_mode": self._cfm_watchdog_mode(ragged=True),
                },
            )
            chunk_mel, estimator_cnn, estimator_att = self._decode_cfm(
                padded_hidden.transpose(1, 2).contiguous(),
                projected_speakers,
                cond,
                cnn_cache=flow_cache["estimator_cnn_cache"],
                att_cache=[state.flow_cache["estimator_att_cache"] for state in states],
                valid_lengths=hidden_lengths,
                att_keep=(max(prompt_lengths), self._flow_cache_suffix),
                prompt_lengths=prompt_lengths,
                prompt_att_cache=prompt_att_cache,
                prompt_cache_key=prompt_cache_key,
                prompt_att_segments=prompt_att_segments,
                prompt_att_verified=prompt_att_verified,
                prompt_att_row_generations=row_generations,
                discard_att_rows=discard_att_rows,
                **({"discard_history": last_chunks} if discard_final else {}),
            )
        self._watchdog.phase(
            "decode/cache_materialization",
            {"batch_size": batch_size, "prompt_frames": prompt_lengths},
        )
        assert isinstance(estimator_att, list)
        ecnn_det = estimator_cnn.detach()
        ecnn_rows = (
            ecnn_det.unflatten(2, (2, batch_size))
            if ecnn_det.ndim >= 3 and int(ecnn_det.shape[2]) == 2 * batch_size
            else None
        )
        new_flow: list[dict[str, torch.Tensor | SharedPromptAttCache]] = []
        active_rows: list[int] = []
        for row, row_estimator_att in enumerate(estimator_att):
            if (discard_att_rows is not None and discard_att_rows[row]) or (discard_final and last_chunks[row]):
                new_flow.append(states[row].flow_cache)
                continue
            active_rows.append(row)
            conformer_cnn = conformer_cnn_rows[row]
            conformer_att = conformer_att_rows[row]
            assert conformer_cnn is not None and conformer_att is not None
            # A graphed solve already trimmed the estimator cache; trimming is idempotent.
            row_estimator_att = _trim_streaming_cache(row_estimator_att, prompt_lengths[row], self._flow_cache_suffix)
            trimmed_att = self._trim_conformer_cache(conformer_att, prompt_lengths[row])
            owned_att = trimmed_att.clone() if trimmed_att is conformer_att else trimmed_att
            new_flow.append(
                {
                    "conformer_cnn_cache": conformer_cnn.detach().clone(),
                    "conformer_att_cache": owned_att.detach(),
                    "estimator_cnn_cache": (
                        ecnn_rows[:, :, :, row]
                        if ecnn_rows is not None
                        else torch.cat(
                            (
                                ecnn_det[:, :, row : row + 1],
                                ecnn_det[:, :, batch_size + row : batch_size + row + 1],
                            ),
                            dim=2,
                        )
                    ),
                    "estimator_att_cache": row_estimator_att,
                }
            )
        del estimator_att
        if self._prompt_att_sharing and active_rows:
            active_features = [features[row] for row in active_rows] if isinstance(features, list) else features
            active_generations = [row_generations[row] for row in active_rows] if row_generations is not None else None
            shared_att = self._apply_prompt_att_sharing(
                active_features,
                [new_flow[row].pop("estimator_att_cache") for row in active_rows],
                row_generations=active_generations,
            )
            for row, shared in zip(active_rows, shared_att, strict=True):
                new_flow[row]["estimator_att_cache"] = shared

        audios: list[torch.Tensor | None] = [None] * batch_size
        next_states: list[BatchedToken2WavState | None] = [None] * batch_size
        vocoder_groups: dict[tuple[Any, ...], list[int]] = {}
        for row, last_chunk in enumerate(last_chunks):
            key = (
                hidden_lengths[row],
                last_chunk,
                tuple(states[row].hift_cache["mel"].shape),
                tuple(states[row].hift_cache["source"].shape),
                tuple(states[row].hift_cache["speech"].shape),
            )
            vocoder_groups.setdefault(key, []).append(row)

        for (hidden_length, last_chunk, *_), rows in vocoder_groups.items():
            group_states = [states[row] for row in rows]
            old_mel = self._hift_cache_batch(group_states, "mel")
            old_source = self._hift_cache_batch(group_states, "source")
            old_speech = self._hift_cache_batch(group_states, "speech")
            if len(rows) == 1:
                # A single-row group reuses the per-row view instead of
                # materializing a one-element concatenation.
                group_mel = chunk_mel[rows[0] : rows[0] + 1, :, :hidden_length]
            elif all(row == rows[0] + i for i, row in enumerate(rows)):
                group_mel = chunk_mel[rows[0] : rows[0] + len(rows), :, :hidden_length]
            else:
                group_mel = torch.cat(
                    [chunk_mel[row : row + 1, :, :hidden_length] for row in rows],
                    dim=0,
                )
            self._watchdog.phase(
                "decode/hift",
                {
                    "batch_size": len(rows),
                    "mel_frames": int(old_mel.shape[2] + group_mel.shape[2]),
                    "ragged_rows": rows,
                },
            )
            speech, source, next_mel = self._hift_from_parts(old_mel, group_mel, old_source)
            if old_speech.shape[-1] > 0:
                window = self.speech_window.to(device=speech.device, dtype=speech.dtype)
                speech = self._fade_in_out(speech, old_speech, window)
            next_hift = {
                "mel": next_mel,
                "source": source[..., -self.source_cache_len :].detach(),
                "speech": speech[..., -self.source_cache_len :].detach(),
            }
            emitted = speech if last_chunk else speech[..., : -self.source_cache_len]
            self._watchdog.phase(
                "decode/output_copy",
                {
                    "batch_size": len(rows),
                    "audio_samples": int(emitted.shape[-1]),
                    "ragged_rows": rows,
                },
            )
            batch_snapshot = emitted.is_cuda and len(rows) > 1
            if batch_snapshot:
                emitted = emitted.float()
                if not (discard_final and last_chunk):
                    next_hift = {name: value.detach().clone() for name, value in next_hift.items()}
            for group_row, row in enumerate(rows):
                audios[row] = emitted[group_row].reshape(-1).to(dtype=torch.float32)
                if discard_final and last_chunk:
                    next_states[row] = states[row]
                    continue
                next_states[row] = BatchedToken2WavState(
                    flow_cache=new_flow[row],
                    prompt_origin=(
                        states[row].origin_for_history(new_flow[row]["estimator_att_cache"])
                        if discard_final and self._setup_cache_size > 0
                        else None
                    ),
                    hift_cache={
                        name: (
                            value[group_row : group_row + 1]
                            if batch_snapshot
                            else value[group_row : group_row + 1].detach().clone()
                        )
                        for name, value in next_hift.items()
                    },
                    prompt_att_generation=self._next_prompt_att_generation(
                        features[row] if isinstance(features, list) else features,
                        new_flow[row]["estimator_att_cache"],
                        states[row].prompt_att_generation,
                    ),
                )

        return self._require_complete_ragged_outputs(audios, next_states)
