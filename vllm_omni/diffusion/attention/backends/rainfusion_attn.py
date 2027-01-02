# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    PackedPaddingMetadata,
)
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
from vllm_omni.diffusion.attention.schedule import block_sparse_step_enabled
from vllm_omni.diffusion.config import get_current_diffusion_config_or_none
from vllm_omni.diffusion.data import (
    AttentionSpec,
    MindIEParallelConfig,
    resolve_mindie_sparse_backend,
)
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION_METRICS

logger = init_logger(__name__)

# The rf_v2 kernel only implements a 128-token block.
_BLOCK_SIZE = 128

# Below this many video blocks, the pooling and gather that block selection adds
# cost more than the QK work it removes, so stay dense.
_MIN_VIDEO_BLOCKS = 32

# rf_v2's ``input_layout`` describes the caller's tensors, and everything below
# slices the sequence on dim 1. vLLM-Omni diffusion attention hands the impl
# [B, S, N, D], so that is the only layout this backend accepts.
_INPUT_LAYOUT = "BSND"

# rf_v2 precision mode: 0 = high precision, 1 = high performance. Kept at the
# precise setting because the sparsity knob is the intended perf lever, and on
# A5 devices the kernel is routed to rf_v3, which overrides this anyway.
_INNER_PRECISE = 0

_WRONG_PLATFORM = (
    "RAINFUSION_ATTN runs the MindIE-SD rf_v2 kernel and is available on Ascend NPU only. "
    "Select FLASH_ATTN or TORCH_SDPA on this platform."
)

_MISSING_MINDIESD = (
    "RAINFUSION_ATTN requires MindIE-SD. Please install MindIE-SD to enable RainFusion sparse "
    "attention on Ascend NPU. For installation details, see https://gitcode.com/Ascend/MindIE-SD "
    "Otherwise, use FlashAttention by setting DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN"
)

_INCOMPATIBLE_MINDIESD = (
    "RAINFUSION_ATTN requires a MindIE-SD build whose sparse_attention supports the video_spans "
    "argument. Please upgrade MindIE-SD or select FLASH_ATTN."
)


# Whether the installed mindiesd ``sparse_attention`` accepts ``precision=``.
# Releases without it accept the kwarg through ``**kwargs`` but silently ignore
# it, so a requested mix/fp8 mode would silently run the BF16 path. Cached
# because forwards run per layer per denoise step.
@functools.cache
def _mindiesd_supports_precision() -> bool:
    try:
        from inspect import signature

        from mindiesd import sparse_attention

        return "precision" in signature(sparse_attention).parameters
    except Exception:
        return False


def _try_extract_layer_index(prefix: str) -> int | None:
    if not prefix:
        return None
    try:
        return extract_layer_index(prefix)
    except (AssertionError, ValueError):
        return None


@functools.cache
def _supports_video_spans(sparse_attention: Any) -> bool:
    try:
        return "video_spans" in inspect.signature(sparse_attention).parameters
    except (TypeError, ValueError):
        return False


def _probe_rf_v3_device() -> bool | None:
    """Return True on confirmed A2/A3 NPU, False on A5, None when unknown."""
    try:
        from mindiesd.utils.get_platform import NPUDevice, get_npu_device

        device = get_npu_device()
        if device in (NPUDevice.A2, NPUDevice.A3):
            return True
        if device == NPUDevice.A5:
            return False
    except Exception:
        return None
    return None


def _default_sparse_type() -> str:
    """Use the binary-mask CANN BSA route by default only on confirmed A2/A3.

    MindIE-SD remaps rf_v2 to rf_v3 on A5. On A2/A3 both routes share the
    RF rearrangement, but legacy rf_v2 converts the block mask into sorted
    select indices (get_mask_index) and pools Q/K/V for the legacy
    rain_fusion_attention kernel, whereas rf_v3 pools only Q/K and hands
    the binary block mask directly to block_sparse_attention. Default to
    rf_v3 only for a confirmed A2/A3 device; A5, unverified devices, and
    probe failures fall back to rf_v2. An explicit sparse_type from the
    caller still wins.
    """
    return "rf_v3" if _probe_rf_v3_device() is True else "rf_v2"


@dataclass(frozen=True)
class RainFusionConfig:
    """Resolved RainFusion controls for one attention layer.

    ``sparsity`` is the nominal fraction of key blocks dropped per query block.
    The realized sparsity is lower because rf_v2 always keeps the prefix rows and
    the first-frame blocks. ``start_step`` and ``skip_layers`` are the accuracy
    knobs: early denoise steps and specific DiT blocks stay dense.
    """

    sparsity: float = 0.0
    image_sparsity: float = 0.0
    start_step: int = 0
    end_step: int = 0
    precision: str = "bf16"
    sparse_type: str | None = None
    bsa_backend: str | None = None
    parallel: MindIEParallelConfig | None = None
    skip_layers: frozenset[int] = frozenset()
    inner_precise: int | None = None
    grouped: bool = False

    def __post_init__(self) -> None:
        sparse_type = self.sparse_type
        if sparse_type is None:
            sparse_type = _default_sparse_type()
        if sparse_type not in ("rf_v2", "rf_v3"):
            raise ValueError("RainFusion sparse_type must be rf_v2 or rf_v3")
        object.__setattr__(self, "sparse_type", sparse_type)

    @classmethod
    def from_backend_kwargs(cls, backend_kwargs: dict | None) -> RainFusionConfig:
        bk = backend_kwargs or {}
        sparse_type = bk.get("sparse_type")
        if sparse_type is None:
            sparse_type = _default_sparse_type()
        if sparse_type not in ("rf_v2", "rf_v3"):
            raise ValueError("RainFusion sparse_type must be rf_v2 or rf_v3")
        precision = str(bk.get("precision", "bf16"))
        parallel = MindIEParallelConfig(**bk["parallel"]) if bk.get("parallel") is not None else None
        backend = bk.get("bsa_backend")
        if parallel is not None:
            backend = resolve_mindie_sparse_backend(sparse_type, precision, backend)
        image_sparsity = float(bk.get("image_sparsity", 0.0))
        if not 0.0 <= image_sparsity <= 1.0:
            raise ValueError("RainFusion image_sparsity must be within [0, 1]")
        return cls(
            image_sparsity=image_sparsity,
            sparsity=float(bk.get("sparsity", 0.0)),
            start_step=int(bk.get("start_step", 0)),
            end_step=int(bk.get("end_step", 0)),
            precision=precision,
            sparse_type=sparse_type,
            bsa_backend=backend,
            parallel=parallel,
            skip_layers=frozenset(bk.get("skip_layers") or ()),
        )

    @classmethod
    def from_gqa_spec(cls, spec: AttentionSpec) -> RainFusionConfig:
        """Resolve the grouped BSND route once, without changing legacy backend defaults."""
        options = spec.block_sparse
        if options is None or options.precision not in ("bf16", "mix"):
            raise ValueError("RainFusion GQA requires block_sparse.precision=bf16 or mix")
        if options.parallel is not None or options.skip_layer_indices:
            raise ValueError("RainFusion GQA does not support block_sparse.parallel or skip_layers")
        if options.sparsity is None or not 0 <= options.sparsity < 1:
            raise ValueError("RainFusion GQA requires block_sparse.sparsity in [0, 1)")
        kwargs = spec.backend_kwargs() or {}
        if options.bsa_backend is not None:
            raise ValueError("Leave block_sparse.bsa_backend unset for GQA. MindIE-SD selects the implementation.")
        mixed = options.precision == "mix"
        kwargs.setdefault("sparse_type", "rf_v3" if mixed else "rf_v2")
        if mixed and kwargs["sparse_type"] != "rf_v3":
            raise ValueError("RainFusion GQA with mix requires rf_v3")
        return replace(cls.from_backend_kwargs(kwargs), inner_precise=6 if mixed else 0, grouped=True)

    @property
    def enabled(self) -> bool:
        return self.sparsity > 0.0 or self.image_sparsity > 0.0


@dataclass(frozen=True)
class RainFusionPlan:
    """Geometry of a single RainFusion call."""

    used_len: int
    prefix_len: int | None = None
    latent_shape: list[int] | None = None
    video_spans: list[dict[str, object]] | None = None
    image_spans: list[dict[str, object]] | None = None


@functools.cache
def _check_gqa_api(sparse_attention: Callable, return_lse: bool, images: bool) -> None:
    required = {"num_key_value_heads", "sparse_type", "video_spans", "precision", "inner_precise"}
    if return_lse:
        required.add("return_lse")
    if images:
        required.update(("image_spans", "image_sparsity"))
    try:
        missing = required - inspect.signature(sparse_attention).parameters.keys()
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Cannot verify MindIE-SD RainFusion GQA support") from exc
    if missing:
        raise RuntimeError(f"Upgrade MindIE-SD sparse_attention to support {sorted(missing)}")


def require_gqa_api(config: RainFusionConfig) -> None:
    """Check the opt-in API before allocating tensors for a numerical probe."""
    try:
        from mindiesd import sparse_attention
    except ImportError as exc:
        raise RuntimeError("Install MindIE-SD with RainFusion GQA and LSE support") from exc
    _check_gqa_api(sparse_attention, True, config.image_sparsity > 0)


def _validate_gqa_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, config: RainFusionConfig) -> None:
    if config.bsa_backend is not None:
        raise ValueError("Grouped attention delegates backend selection to MindIE-SD")
    if type(config.inner_precise) is not int or not (
        (config.sparse_type in ("rf_v2", "rf_v3") and config.precision == "bf16" and config.inner_precise == 0)
        or (config.sparse_type == "rf_v3" and config.precision == "mix" and config.inner_precise == 6)
    ):
        raise ValueError("RainFusion GQA requires RF-v2 BF16 or RF-v3 BF16/mix")
    if (
        q.ndim != 4
        or k.ndim != 4
        or k.shape != v.shape
        or q.shape[:2] != k.shape[:2]
        or q.shape[0] != 1
        or q.shape[-1] != 128
        or k.shape[-1] != 128
        or not q.numel()
        or not k.numel()
        or q.shape[2] % k.shape[2]
        or q.dtype != torch.bfloat16
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or q.device != k.device
        or q.device != v.device
    ):
        raise ValueError("GQA requires one nonempty BF16 BSND self-attention sequence, D=128 and Hq divisible by Hkv")


def _resolve_precision(
    config: RainFusionConfig,
    kv_cache_dtype: str | None,
    q: torch.Tensor,
) -> tuple[str, int]:
    """Preserve the SDK selector and input casts used by the generic backend."""
    requested = config.precision if kv_cache_dtype is None else kv_cache_dtype
    inner_precise = 4 if requested in ("mix", "fp8", "mxfp4", "mxfp8") else _INNER_PRECISE
    if requested == "float" and config.precision == "fp16":
        requested = "fp16"
    reason = None
    if requested in ("float", "bf16"):
        precision = "bf16"
    else:
        precision = requested
        if not _mindiesd_supports_precision():
            reason = "MindIE-SD sparse_attention must explicitly support precision"
        elif requested in ("fp8", "mxfp4") and q.shape[0] != 1:
            reason = "quantized Wan BSA requires batch size 1"
        elif requested in ("fp8", "mxfp4") and (q.shape[-1] < 64 or q.shape[-1] & (q.shape[-1] - 1)):
            reason = "BSA Hadamard rotations require a power-of-two head dimension of at least 64"
    if reason is not None:
        raise ValueError(
            f"RainFusion precision {requested!r} is unavailable: {reason}. "
            "Set diffusion_kv_cache_dtype or block_sparse.precision to a method supported by the installed "
            "MindIE-SD, or disable attention quantization. Automatic precision fallback is not performed."
        )

    return precision, inner_precise


def rainfusion_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    config: RainFusionConfig,
    plan: RainFusionPlan,
    scale: float | None = None,
    kv_cache_dtype: str | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Execute one BSND plan using local, post-communication heads.

    The generic backend passes padding through. Grouped attention takes valid
    rows only. Scheduling and fallback belong to the caller. An explicit
    zero-sparsity GQA call uses all blocks in original token order. Only an
    LSE request returns a second tensor, the FP32 log normalizer of this call.
    """
    extended = return_lse or config.grouped
    shape = q.shape
    if not extended and (len(shape) != 4 or shape != k.shape or shape != v.shape or plan.used_len > shape[1]):
        raise ValueError("RainFusion video geometry must fit identical full-sequence BSND Q/K/V tensors.")
    try:
        from mindiesd import sparse_attention
    except ImportError as exc:
        raise ImportError(_MISSING_MINDIESD) from exc

    q_pad = None
    if extended:
        _validate_gqa_inputs(q, k, v, config)
        _check_gqa_api(sparse_attention, return_lse, bool(plan.image_spans))
        if kv_cache_dtype is not None or config.parallel is not None:
            raise ValueError("RainFusion GQA does not support cache overrides or parallel plans")
        if plan.used_len != shape[1] or plan.prefix_len is not None or plan.latent_shape is not None:
            raise ValueError("RainFusion GQA requires unpadded rows without a legacy layout")
        if plan.image_spans and not config.image_sparsity:
            raise ValueError("Image spans require positive block_sparse.image_sparsity")
        if bool(config.sparsity or plan.image_spans) != bool(plan.video_spans):
            raise ValueError("Provide video spans only for sparse RainFusion GQA requests")
        precision, inner_precise = config.precision, config.inner_precise
    else:
        if plan.video_spans is not None and not _supports_video_spans(sparse_attention):
            raise ValueError(_INCOMPATIBLE_MINDIESD)
        precision, inner_precise = _resolve_precision(config, kv_cache_dtype, q)
        logger.info_once("RainFusion uses MindIE-SD sparse attention, precision=%s.", precision)
        used = plan.used_len
        padding = shape[1] - used
        q, tail = torch.split(q, [used, padding], dim=1)
        if padding:
            q_pad = tail
        k, v = k[:, :used], v[:, :used]

    original_dtype = q.dtype
    cast_bf16 = precision == "bf16" and (config.parallel is not None or kv_cache_dtype == "bf16")
    if precision == "fp16" or cast_bf16:
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    kwargs: dict[str, object] = {
        "sparse_type": "rf_v3" if precision in ("mix", "fp8", "mxfp4", "mxfp8") else config.sparse_type,
        "head_num": shape[-2],
        "input_layout": _INPUT_LAYOUT,
        "inner_precise": inner_precise,
        "sparsity": config.sparsity,
        "precision": "bf16" if precision == "fp16" else precision,
    }
    if extended:
        kwargs["num_key_value_heads"] = k.shape[2]
        if return_lse:
            kwargs["return_lse"] = True
    else:
        kwargs["block_size"] = _BLOCK_SIZE
        if kwargs["sparse_type"] == "rf_v3" and config.bsa_backend is not None:
            kwargs["bsa_backend"] = config.bsa_backend
    if scale is not None or not extended:
        kwargs["scale"] = scale
    if plan.image_spans:
        kwargs.update(image_spans=plan.image_spans, image_sparsity=config.image_sparsity)
    if extended or plan.video_spans is not None:
        kwargs.update(video_spans=plan.video_spans)
    else:
        assert plan.prefix_len is not None and plan.latent_shape is not None
        kwargs.update(txt_len=plan.prefix_len, latent_shape_q=plan.latent_shape, latent_shape_k=plan.latent_shape)

    result = sparse_attention(q, k, v, **kwargs)
    if not extended:
        out = result.to(original_dtype) if precision in ("bf16", "fp16") else result
        if q_pad is not None:
            return torch.cat([out, q_pad], dim=1)
        return out

    if return_lse:
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError("MindIE-SD must return (out, lse) with return_lse=True")
        out, lse = result
        if (
            not isinstance(lse, torch.Tensor)
            or lse.shape != (q.shape[0], q.shape[2], q.shape[1])
            or lse.dtype != torch.float32
            or lse.device != q.device
        ):
            raise RuntimeError("MindIE-SD must return FP32 LSE [1, Hq, T] on the query device")
    else:
        out = result
    if not isinstance(out, torch.Tensor) or out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise RuntimeError("MindIE-SD must return the original BSND shape, dtype and device")
    return (out, lse) if return_lse else out


class RainFusionAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True
    supported_platforms: tuple[str, ...] = ("npu",)
    # The impl trims [real, pad] packed tensors to the valid prefix with
    # [:, :used] itself, so models may run the padded layout without
    # materializing a padding mask (a forward that carries one anyway falls
    # back dense in _resolve_plan).
    supports_prefix_kv_slicing: bool = True

    @classmethod
    def validate_available(cls) -> None:
        from importlib.util import find_spec

        if find_spec("mindiesd") is None:
            raise ValueError(_MISSING_MINDIESD)
        try:
            from mindiesd import sparse_attention
        except ImportError as exc:
            raise ValueError(_MISSING_MINDIESD) from exc
        if not callable(sparse_attention):
            raise ValueError(_MISSING_MINDIESD)
        # Single-video Wan only needs the legacy geometry. Check video_spans
        # when a forward actually carries multiple videos.

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 96, 128, 192, 256]

    @staticmethod
    def get_name() -> str:
        return "RAINFUSION_ATTN"

    @staticmethod
    def get_impl_cls() -> type[RainFusionAttentionImpl]:
        return RainFusionAttentionImpl


class RainFusionAttentionImpl(AttentionImpl):
    """Block-sparse video attention via MindIE-SD RainFusion (rf_v2) on Ascend NPU.

    Sparsity applies only to the video segment of a packed multimodal sequence,
    whose extent the model publishes as ``AttentionMetadata.video_layout``. Every
    other case — warmup denoise steps, exempt layers, a layer that does not declare
    ``qkv_layout="BSND"``, sequences without a published video segment, video
    segments too short to pay for block selection — delegates to FlashAttention,
    so a model can select this backend unconditionally. MindIE-SD handles an
    irregular video tail internally, retaining it outside the sparse blocks.
    """

    _supported_kv_cache_dtypes = {"npu": {"fp8", "mxfp4"}}

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        **extra_impl_args,
    ) -> None:
        self.num_heads = num_heads
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.qkv_layout = qkv_layout
        self.rainfusion = RainFusionConfig.from_backend_kwargs(backend_kwargs)
        self.layer_idx = _try_extract_layer_index(prefix)

        if self.rainfusion.enabled:
            self._validate_parallel_config()
            if causal:
                raise ValueError(
                    "RAINFUSION_ATTN does not support causal attention: rf_v2 selects key "
                    "blocks by pooled relevance and cannot express a causal mask. Select "
                    "FLASH_ATTN for causal roles."
                )
            if qkv_layout is not None and qkv_layout.upper() != _INPUT_LAYOUT:
                raise ValueError(
                    f"RAINFUSION_ATTN needs {_INPUT_LAYOUT} tensors to locate the video segment along "
                    f"the sequence axis, but this layer declares qkv_layout={qkv_layout!r}. Select "
                    "FLASH_ATTN for this role."
                )

        self.dense_fallback = FlashAttentionBackend.get_impl_cls()(
            num_heads=num_heads,
            head_size=head_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
            qkv_layout=qkv_layout,
        )

    def _validate_parallel_config(self) -> None:
        config = get_current_diffusion_config_or_none()
        parallel_config = getattr(config, "parallel_config", None)
        if getattr(parallel_config, "allgather_degree", 1) > 1 and self.rainfusion.parallel is None:
            raise ValueError("RAINFUSION_ATTN with AllGather-KV requires block_sparse.parallel")
        ring_degree = getattr(parallel_config, "ring_degree", 1)
        if ring_degree > 1:
            # Ring gives each rank a slice of the sequence, so block selection
            # would score only local keys and the layer bypasses the backend
            # entirely (see Attention._run_ring_attention).
            raise ValueError(
                "RAINFUSION_ATTN is not compatible with ring sequence parallelism "
                f"(ring_degree={ring_degree}): rf_v2 needs the whole key sequence to rank "
                "blocks. Use Ulysses SP (ring_degree=1) instead."
            )

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        # ROCm and MUSA route through forward_cuda by default, so this covers them too.
        raise NotImplementedError(_WRONG_PLATFORM)

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(_WRONG_PLATFORM)

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        reference_rows = (
            int(attn_metadata.extra.get("minimax_h3_compact_reference_rows", 0)) if attn_metadata is not None else 0
        )
        if attn_metadata is not None and reference_rows:
            if self.qkv_layout != _INPUT_LAYOUT:
                raise ValueError("RainFusion reference-KV reuse requires BSND layout")
            if key.shape != value.shape or key.shape[1] != query.shape[1] + reference_rows:
                raise ValueError("RainFusion cached KV must be a reference prefix followed by target KV")
            layout = attn_metadata.video_layout
            if layout is not None and layout.video_spans:
                used_q = int(attn_metadata.extra["max_seqlen_q"])
                if layout.used_len != used_q:
                    raise ValueError("compact RainFusion video layout must match valid target Q length")
                used_kv = int(attn_metadata.extra["max_seqlen_k"])
                if used_kv != used_q + reference_rows:
                    raise ValueError("compact RainFusion valid KV length must include the reference prefix")
                kv_layout = attn_metadata.extra.get("minimax_h3_reference_kv_video_layout")
                if kv_layout is None:
                    kv_layout = replace(
                        layout,
                        used_len=used_kv,
                        video_spans=tuple(
                            replace(span, start=span.start + reference_rows) for span in layout.video_spans
                        ),
                    )
                if kv_layout.used_len != used_kv:
                    raise ValueError("RainFusion reference KV video layout must match valid KV length")
                sparse_metadata = replace(
                    attn_metadata,
                    packed_padding=None,
                    extra={**attn_metadata.extra, "max_seqlen_q": used_kv},
                    video_layout=kv_layout,
                )
                plan = self._resolve_plan(sparse_metadata)
                if plan is not None:
                    if not plan.image_spans and self._can_use_hybrid(query, attn_metadata):
                        q_spans = tuple((span.start, tuple(span.latent_grid)) for span in layout.video_spans)
                        return self._forward_hybrid_npu(
                            query, key, value, attn_metadata, plan, reference_rows, q_spans=q_spans
                        )
                    # MindIE-SD's rf_v2 ABI requires equal Q/K/V sequence
                    # lengths. Add dummy reference queries only after Ulysses;
                    # their outputs are discarded, so no reference projection
                    # or sequence-parallel exchange is reintroduced.
                    logger.info_once(
                        "RAINFUSION_ATTN reference-KV reuse active: reference_rows=%d, "
                        "target_q_rows=%d, mode=padded_query; dummy reference outputs discarded.",
                        reference_rows,
                        used_q,
                    )
                    dummy_q = query.new_zeros((query.shape[0], reference_rows, *query.shape[2:]))
                    full_q = torch.cat((dummy_q, query), dim=1)
                    return self._forward_sparse_npu(full_q, key, value, plan, sparse_metadata)[:, reference_rows:]
            else:
                logger.warning_once(
                    "RAINFUSION_ATTN reference-KV reuse staying dense: no compatible compact video geometry."
                )
            return self.dense_fallback.forward_npu(query, key, value, attn_metadata)

        plan = self._resolve_plan(attn_metadata)
        if plan is None:
            return self.dense_fallback.forward_npu(query, key, value, attn_metadata)
        return self._forward_sparse_npu(query, key, value, plan, attn_metadata)

    def _can_use_hybrid(self, query: torch.Tensor, metadata: AttentionMetadata | None) -> bool:
        if (
            metadata is None
            or not metadata.extra.get("minimax_h3_compact_reference_rows", 0)
            or query.device.type != "npu"
            or query.ndim != 4
            or query.shape[0] != 1
            or self.qkv_layout != _INPUT_LAYOUT
            or self.rainfusion.precision != "bf16"
            or metadata.attn_mask is not None
            or metadata.extra.get("kv_cache_dtype", "bf16") not in ("float", "bf16")
            or not metadata.extra.get("npu_attn_varlen", False)
        ):
            return False
        try:
            from mindiesd.utils.get_platform import is_a5_device
        except ImportError:
            return False
        return not is_a5_device()

    def _forward_hybrid_npu(self, query, key, value, metadata, sparse_plan, reference_rows, *, q_spans):
        from vllm_omni.diffusion.attention.ops.rainfusion_hybrid import get_hybrid_plan, hybrid_attention

        used_q = int(metadata.extra["max_seqlen_q"])
        used_kv = int(metadata.extra["max_seqlen_k"])
        if sparse_plan.video_spans is not None:
            kv_spans = tuple((int(span["start"]), tuple(span["latent_shape"])) for span in sparse_plan.video_spans)
        else:
            kv_spans = ((sparse_plan.prefix_len, tuple(sparse_plan.latent_shape)),)
        plan = get_hybrid_plan(used_q, used_kv, q_spans, kv_spans, str(query.device))

        def dense_forward(q, k, v, geometry):
            extra = {
                **metadata.extra,
                "npu_attn_varlen": True,
                "cu_seqlens_q": geometry.dense_cu_q,
                "cu_seqlens_k": geometry.dense_cu_k,
                "max_seqlen_q": geometry.dense_query_rows,
                "max_seqlen_k": geometry.key_rows,
                "valid_kv_length": geometry.key_rows,
            }
            dense_metadata = AttentionMetadata(
                extra=extra,
                packed_padding=PackedPaddingMetadata(
                    q_length=geometry.dense_query_rows,
                    kv_length=geometry.key_rows,
                    cu_seqlens_q=geometry.dense_cu_q,
                    cu_seqlens_k=geometry.dense_cu_k,
                ),
            )
            return self.dense_fallback.forward_npu(q, k, v, dense_metadata)

        logger.info_once(
            "RAINFUSION_ATTN hybrid active: dense_q_rows=%d, sparse_q_rows=%d, kv_rows=%d, kernel=%s, dtype=%s; "
            "dense guards use Flash, geometry indices cached across layers.",
            plan.dense_query_rows,
            plan.sparse_query_rows,
            plan.key_rows,
            "bsa",
            "fp16",
        )
        if reference_rows:
            logger.info_once(
                "RAINFUSION_ATTN reference-KV reuse active: reference_rows=%d, target_q_rows=%d, "
                "mode=rectangular_hybrid, dummy_reference_q_rows=0.",
                reference_rows,
                used_q,
            )
        out = hybrid_attention(
            query[:, :used_q],
            key[:, :used_kv],
            value[:, :used_kv],
            plan,
            dense_forward,
            sparsity=self.rainfusion.sparsity,
            scale=self.softmax_scale,
            inner_precise=_INNER_PRECISE,
            kernel_dtype="fp16",
            input_scale=float(metadata.extra.get("laser_input_scale", 256.0)),
        )
        isolation = metadata.extra.get(REFERENCE_ISOLATION_METRICS)
        if isolation is not None and plan.sparse_query_rows:
            isolation.record_sparse_layer()
        if used_q == query.shape[1]:
            return out
        padded = torch.zeros_like(query)
        padded[:, :used_q] = out
        return padded

    def _resolve_plan(self, attn_metadata: AttentionMetadata | None) -> RainFusionPlan | None:
        """Return the rf_v2 geometry, or None when this forward must stay dense."""
        rf = self.rainfusion
        if not rf.enabled:
            return None
        if self.layer_idx is not None and self.layer_idx in rf.skip_layers:
            return None
        ctx = get_forward_context() if is_forward_context_available() else None
        if not block_sparse_step_enabled(rf.start_step, rf.end_step, ctx):
            return None
        return self._resolve_layout_plan(attn_metadata)

    def _resolve_layout_plan(self, attn_metadata: AttentionMetadata | None) -> RainFusionPlan | None:
        """Resolve geometry independently of the current denoising step or layer."""
        rf = self.rainfusion
        if self.qkv_layout is None:
            # The sparse path reads the sequence off dim 1, which the tensors alone
            # do not establish, and the dense fallback resolves an absent layout its
            # own way. Sparsifying on an assumption would put the two paths on
            # different axes, so an undeclared layout stays dense.
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: this layer does not declare qkv_layout, and rf_v2 "
                "needs %s to locate the video segment along the sequence axis. Set qkv_layout=%r on "
                "the Attention layer to enable sparsity.",
                _INPUT_LAYOUT,
                _INPUT_LAYOUT,
            )
            return None

        if attn_metadata is None:
            return None

        layout = attn_metadata.video_layout
        if layout is None:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: this attention role carries no video segment. The "
                "model must publish AttentionMetadata.video_layout for the sequence to be sparsified."
            )
            return None

        # The sparse Runtime constructs its own block mask. It cannot preserve
        # an arbitrary caller-supplied mask or piecewise visibility constraints.
        mask = attn_metadata.attn_mask
        padding_only = layout.used_len is not None
        if attn_metadata.full_attn_spans is not None or (
            mask is not None and not (padding_only and mask.ndim == 2 and mask.dtype == torch.bool)
        ):
            return None
        max_seqlen_q = attn_metadata.extra.get("max_seqlen_q", layout.used_len)
        if max_seqlen_q is None:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: attention metadata is missing max_seqlen_q, so the "
                "video segment cannot be confirmed to be the tail of packed document 0."
            )
            return None

        if layout.video_spans:
            return self._resolve_multi_span_plan(layout, max_seqlen_q)

        if layout.prefix_len is None or layout.latent_grid is None:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: video layout has neither a legacy video tail nor multi-video spans."
            )
            return None
        prefix_len = int(layout.prefix_len)
        latent_shape = [int(dim) for dim in layout.latent_grid]
        # rf_v2 splits the sequence as [prefix | t*h*w video rows]. Document 0 of
        # the packed sequence holds those rows; anything past it is alignment
        # padding that rf_v2 must not see.
        video_len = math.prod(latent_shape)
        used_len = prefix_len + video_len

        if used_len != int(max_seqlen_q):
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: prefix (%d) plus latent grid %s does not fill "
                "packed document 0 (%d rows). rf_v2 requires the video segment to be its tail.",
                prefix_len,
                tuple(latent_shape),
                int(max_seqlen_q),
            )
            return None
        if video_len < _MIN_VIDEO_BLOCKS * _BLOCK_SIZE:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: %d video rows is under the %d-row "
                "(%d block) threshold where sparse selection pays off.",
                video_len,
                _MIN_VIDEO_BLOCKS * _BLOCK_SIZE,
                _MIN_VIDEO_BLOCKS,
            )
            return None
        logger.info_once(
            "RAINFUSION_ATTN active: sparsity=%.2f, start_step=%d, exempt_layers=%d, "
            "latent_grid=%s, prefix_rows=%d, video_rows=%d. Realized sparsity is lower than nominal "
            "because prefix and first-frame blocks are always kept.",
            rf.sparsity,
            rf.start_step,
            len(rf.skip_layers),
            tuple(latent_shape),
            prefix_len,
            video_len,
        )
        return RainFusionPlan(
            used_len=used_len,
            prefix_len=prefix_len,
            latent_shape=latent_shape,
        )

    def _resolve_multi_span_plan(self, layout, max_seqlen_q: int) -> RainFusionPlan | None:
        """Validate Ref2VA's non-contiguous video grids before sparse dispatch."""
        used_len = layout.used_len
        if used_len is None or int(used_len) != int(max_seqlen_q):
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: multi-video layout used_len=%r does not match packed document 0 (%d).",
                used_len,
                int(max_seqlen_q),
            )
            return None

        spans: list[dict[str, object]] = []
        span_summaries: list[str] = []
        previous_end = 0
        target_count = 0
        video_seqlen = 0
        boundary_dense_seqlen = 0
        previous_video_length: int | None = None
        for span in sorted(layout.video_spans, key=lambda item: item.start):
            grid = tuple(int(dim) for dim in span.latent_grid)
            length = math.prod(grid)
            start = int(span.start)
            if (
                len(grid) != 3
                or any(dim <= 0 for dim in grid)
                or start < previous_end
                or start + length > int(used_len)
            ):
                logger.warning_once(
                    "RAINFUSION_ATTN staying dense: invalid multi-video span start=%d grid=%s used_len=%d.",
                    start,
                    grid,
                    int(used_len),
                )
                return None
            role = span.role
            if role not in ("reference", "target"):
                logger.warning_once("RAINFUSION_ATTN staying dense: unsupported multi-video span role %r.", role)
                return None
            if role == "target":
                target_count += 1
            if previous_video_length is not None:
                # rf_v2 works on fixed 128-token blocks. The preceding clip
                # needs these dense rows to complete its tail block before
                # this clip begins, otherwise one sparse block would cross a
                # clip boundary.
                boundary_dense_seqlen += (-previous_video_length) % _BLOCK_SIZE
            spans.append({"start": start, "latent_shape": list(grid)})
            span_summaries.append(f"role={role}, start={start}, seqlen={length}, latent_shape={grid}")
            previous_end = start + length
            video_seqlen += length
            previous_video_length = length

        if target_count != 1:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: Ref2VA layout must contain exactly one target video span, got %d.",
                target_count,
            )
            return None
        if video_seqlen < _MIN_VIDEO_BLOCKS * _BLOCK_SIZE:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: multi-video seqlen=%d is under the sparse threshold seqlen=%d.",
                video_seqlen,
                _MIN_VIDEO_BLOCKS * _BLOCK_SIZE,
            )
            return None
        dense_context_seqlen = int(used_len) - video_seqlen
        if boundary_dense_seqlen > dense_context_seqlen:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: multi-video spans need dense_context_seqlen=%d "
                "to isolate clip block boundaries, but this layout has only %d.",
                boundary_dense_seqlen,
                dense_context_seqlen,
            )
            return None
        logger.info_once(
            "RAINFUSION_ATTN multi-video active: sparsity=%.2f, spans=[%s], "
            "video_seqlen=%d, dense_context_seqlen=%d, valid_packed_seqlen=%d.",
            self.rainfusion.sparsity,
            "; ".join(span_summaries),
            video_seqlen,
            dense_context_seqlen,
            int(used_len),
        )
        image_spans = None
        if self.rainfusion.image_sparsity > 0 and layout.image_spans:
            image_spans = [
                {"start": span.start, "latent_shape": list(span.latent_grid)}
                for span in sorted(layout.image_spans, key=lambda item: item.start)
            ]
        return RainFusionPlan(used_len=int(used_len), video_spans=spans, image_spans=image_spans)

    def _forward_sparse_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        plan: RainFusionPlan,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        extra = attn_metadata.extra if attn_metadata else {}
        out = rainfusion_attention(
            query,
            key,
            value,
            plan=plan,
            config=self.rainfusion,
            scale=self.softmax_scale,
            kv_cache_dtype=extra.get("kv_cache_dtype"),
        )
        if isinstance(out, tuple):
            raise RuntimeError("Expected a single RainFusion output tensor")
        return out
