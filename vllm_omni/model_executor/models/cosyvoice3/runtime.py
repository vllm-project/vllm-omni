# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runtime toggles shared by the CosyVoice3 stages."""

import importlib.util
import os
from contextlib import nullcontext
from functools import cache

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

_FALSE_ENV_VALUES = ("0", "false", "False", "")


def _env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default) not in _FALSE_ENV_VALUES


def _positive_env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw_value!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw_value!r}")
    return value


def cosyvoice3_batch_flow_enabled() -> bool:
    """Return whether cross-request Stage-1 flow batching is enabled."""
    return _env_flag("COSYVOICE3_BATCH_FLOW", "0")


def cosyvoice3_hift_batch_enabled() -> bool:
    """Run packed streaming's non-final HiFT windows as one batched call per step."""
    return _env_flag("COSYVOICE3_HIFT_BATCH", "0")


def cosyvoice3_hift_stream_enabled() -> bool:
    """Run packed streaming's HiFT on its own CUDA stream, overlapping later Flow groups."""
    return _env_flag("COSYVOICE3_HIFT_STREAM", "0")


def cosyvoice3_batch_flow_debug() -> bool:
    """Return whether Stage-1 batching diagnostics are enabled."""
    return _env_flag("COSYVOICE3_BATCH_FLOW_DEBUG", "0")


def cosyvoice3_batch_flow_profile(name: str):
    """Create a profiler scope only when batching diagnostics are enabled."""
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    capturing = False
    if callable(is_capturing):
        try:
            capturing = bool(is_capturing())
        except (RuntimeError, TypeError):
            capturing = False
    if cosyvoice3_batch_flow_debug() and not capturing:
        return torch.profiler.record_function(name)
    return nullcontext()


@cache
def _fa_version_supported(version: int) -> bool:
    try:
        from vllm.vllm_flash_attn.flash_attn_interface import is_fa_version_supported
    except ImportError:
        # Builds without vLLM's CUDA FlashAttention extensions, such as ROCm.
        return False
    return is_fa_version_supported(version)


@cache
def _flashinfer_supported() -> bool:
    # Same sm80 floor as FA2 (FlashInfer has no BF16 prefill below it), so a
    # pin on an older GPU keeps the stock Flow fallback instead of failing at
    # the first request.
    if importlib.util.find_spec("flashinfer") is None:
        return False
    return torch.cuda.get_device_capability() >= (8, 0)


PACKED_ATTENTION_BACKENDS = ("fa3", "fa2", "flashinfer")


def _backend_supported(backend: str) -> bool:
    if backend == "flashinfer":
        return _flashinfer_supported()
    return _fa_version_supported(int(backend[2]))


def cosyvoice3_packed_attention_backend() -> str | None:
    """Attention backend for packed Flow: FA3 on Hopper, else FA2 (sm80+).

    COSYVOICE3_PACKED_ATTENTION_BACKEND pins ``fa3``, ``fa2`` or ``flashinfer``
    (FlashInfer is only used when pinned). None means no packed backend runs
    here.
    """
    pinned = os.environ.get("COSYVOICE3_PACKED_ATTENTION_BACKEND", "")
    if pinned and pinned not in PACKED_ATTENTION_BACKENDS:
        raise ValueError("COSYVOICE3_PACKED_ATTENTION_BACKEND must be fa3, fa2 or flashinfer")
    if not torch.cuda.is_available():
        return None
    candidates = (pinned,) if pinned else ("fa3", "fa2")
    for backend in candidates:
        if _backend_supported(backend):
            return backend
    return None


def cosyvoice3_stage1_npu_graph_enabled() -> bool:
    """Return whether the opt-in Stage-1 NPU graph adapter is enabled."""
    return _env_flag("COSYVOICE3_STAGE1_NPU_GRAPH", "0")


def cosyvoice3_stage1_npu_graph_max() -> int:
    """Return the validated per-region Stage-1 NPU graph cache limit."""
    return _positive_env_int("COSYVOICE3_STAGE1_NPU_GRAPH_MAX", 8)


def cosyvoice3_flow_graph_max() -> int:
    """Return how many packed Flow CUDA graphs one cache keeps before it retires
    them all; startup records 44 per cache with the default row length."""
    return _positive_env_int("COSYVOICE3_FLOW_GRAPH_MAX", 128)


def cosyvoice3_full_response_enabled() -> bool:
    """Opt-in packed full-response path; devices without a packed backend retain the standard path."""
    return _packed_profile_enabled("COSYVOICE3_FULL_RESPONSE_OPTIMIZATIONS")


def cosyvoice3_packed_streaming_enabled() -> bool:
    """Opt-in packed, chunk-causal Flow with request-owned GPU HiFT state."""
    return _packed_profile_enabled("COSYVOICE3_PACKED_STREAMING")


def _packed_profile_enabled(environment_variable: str) -> bool:
    """Resolve an opted-in packed profile and explain unsupported fallbacks."""
    if not _env_flag(environment_variable, "0"):
        return False

    if cosyvoice3_packed_attention_backend() is not None:
        return True

    pinned = os.environ.get("COSYVOICE3_PACKED_ATTENTION_BACKEND", "")
    if pinned:
        logger.warning_once(
            "%s is enabled but pinned attention backend %s is unavailable on this GPU/build; "
            "CosyVoice3 will use the stock Flow path",
            environment_variable,
            pinned,
        )
    else:
        logger.warning_once(
            "%s is enabled but no supported CUDA attention backend is available; "
            "CosyVoice3 will use the stock Flow path",
            environment_variable,
        )
    return False


def cosyvoice3_flow_prefix_cache_bytes() -> int:
    """Pool size of the packed-streaming Flow prefix cache; 0 disables it.

    Every cached frame keeps K/V of all DiT layers for each Euler step and CFG
    branch (about 1.8 MiB per mel frame for the released 22-layer BF16 DiT).
    """
    return int(float(os.environ.get("COSYVOICE3_FLOW_PREFIX_CACHE_GIB", "0")) * 2**30)


def cosyvoice3_packed_inference_enabled() -> bool:
    """Either optimized profile needs live conditioning outside CUDA graphs."""
    return cosyvoice3_full_response_enabled() or cosyvoice3_packed_streaming_enabled()


def compile_cosyvoice3_padded_dit(estimator: torch.nn.Module, device: torch.device) -> None:
    """Compile the padded estimator without changing its attention backend."""
    if device.type != "cuda":
        raise ValueError("cosyvoice3_compile_dit requires a CUDA device")
    if cosyvoice3_packed_inference_enabled():
        raise ValueError("cosyvoice3_compile_dit is for padded DiT, not the packed Flow profiles")
    backends = {block.attn.attn.attn_backend.get_name() for block in estimator.transformer_blocks}
    if len(backends) != 1 or not backends <= {"CUDNN_ATTN", "FLASH_ATTN", "TORCH_SDPA"}:
        raise ValueError(f"cosyvoice3_compile_dit does not support the selected attention backends: {sorted(backends)}")
    if backends == {"CUDNN_ATTN"}:
        # Only the compiled cuDNN path has been benchmarked with strided QKV views.
        for block in estimator.transformer_blocks:
            block.attn.fuse_qkv_projections()
    estimator.forward = torch.compile(estimator.forward, options={"emulate_precision_casts": True})


def cosyvoice3_standard_sampling(config: object) -> bool:
    """Select ordinary sampling; RAS remains the default checkpoint behavior.

    The optional HF override is shared by API stop configuration and the model
    sampler. Reject misspellings instead of silently selecting another policy.
    """
    mode = getattr(config, "cosyvoice3_sampling_mode", "ras")
    if mode not in ("ras", "standard"):
        raise ValueError("cosyvoice3_sampling_mode must be 'ras' or 'standard'")
    return mode == "standard"
