# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    PackedPaddingMetadata,
    ReferenceImageLayout,
    VideoTokenLayout,
)
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
from vllm_omni.diffusion.config import get_current_diffusion_config_or_none
from vllm_omni.diffusion.data import MindIEParallelConfig, resolve_mindie_sparse_backend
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


def _supports_video_spans(sparse_attention: Any) -> bool:
    try:
        return "video_spans" in inspect.signature(sparse_attention).parameters
    except (TypeError, ValueError):
        return False


@functools.cache
def _supports_image_sparsity(sparse_attention: Callable[..., torch.Tensor]) -> bool:
    try:
        return {"image_spans", "image_sparsity"} <= inspect.signature(sparse_attention).parameters.keys()
    except (TypeError, ValueError):
        return False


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
    sparsity_by_step: tuple[float, ...] = ()
    start_step: int = 0
    end_step: int = 0
    precision: str = "bf16"
    sparse_type: str = "rf_v2"
    bsa_backend: str | None = None
    parallel: MindIEParallelConfig | None = None
    skip_layers: frozenset[int] = frozenset()
    step_sparsities: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if any(not 0 <= rate <= 1 for rate in (self.sparsity, *self.sparsity_by_step)):
            raise ValueError("RainFusion sparsity values must be within [0, 1].")
        if (
            isinstance(self.image_sparsity, bool)
            or not isinstance(self.image_sparsity, (int, float))
            or not 0.0 <= self.image_sparsity <= 1.0
        ):
            raise ValueError("image_sparsity must be a number in [0, 1]")

        if any(
            isinstance(rate, bool) or not isinstance(rate, (float, int)) or not 0.0 <= rate < 1.0
            for rate in self.step_sparsities
        ):
            raise ValueError("step_sparsities must contain numbers in [0, 1)")

    def sparsity_for_current_step(self) -> float:
        if self.sparsity_by_step:
            context = get_forward_context() if is_forward_context_available() else None
            return self.video_sparsity(
                context.denoise_step_idx if context else None,
                context.total_denoise_steps if context else None,
            )
        if not self.step_sparsities or not is_forward_context_available():
            return self.sparsity
        step = get_forward_context().denoise_step_idx
        if step is None or not 0 <= step < len(self.step_sparsities):
            return self.sparsity
        return self.step_sparsities[step]

    @classmethod
    def from_backend_kwargs(cls, backend_kwargs: dict | None) -> RainFusionConfig:
        bk = backend_kwargs or {}
        sparse_type = bk.get("sparse_type", "rf_v2")
        if sparse_type not in ("rf_v2", "rf_v3"):
            raise ValueError("RainFusion sparse_type must be rf_v2 or rf_v3")
        precision = str(bk.get("precision", "bf16"))
        parallel = MindIEParallelConfig(**bk["parallel"]) if bk.get("parallel") is not None else None
        backend = bk.get("bsa_backend")
        if parallel is not None:
            backend = resolve_mindie_sparse_backend(sparse_type, precision, backend)
        step_sparsities = bk.get("step_sparsities", ())
        if not isinstance(step_sparsities, (list, tuple)):
            raise ValueError("step_sparsities must be a list of per-step drop ratios")
        return cls(
            step_sparsities=tuple(step_sparsities),
            sparsity=float(bk.get("sparsity", 0.0)),
            sparsity_by_step=tuple(float(rate) for rate in bk.get("sparsity_by_step", ())),
            start_step=int(bk.get("start_step", 0)),
            end_step=int(bk.get("end_step", 0)),
            precision=precision,
            sparse_type=sparse_type,
            bsa_backend=backend,
            parallel=parallel,
            image_sparsity=bk.get("image_sparsity", 0.0),
            skip_layers=frozenset(bk.get("skip_layers") or ()),
        )

    def video_sparsity(self, step: int | None, total_steps: int | None) -> float:
        if not self.sparsity_by_step:
            return self.sparsity
        if total_steps != len(self.sparsity_by_step) or step is None or not 0 <= step < total_steps:
            raise ValueError("RainFusion sparsity_by_step must match the active denoising steps.")
        return self.sparsity_by_step[step]

    @property
    def enabled(self) -> bool:
        return (
            self.sparsity > 0.0
            or self.image_sparsity > 0.0
            or any(self.sparsity_by_step)
            or any(self.step_sparsities)
        )


@dataclass(frozen=True)
class RainFusionPlan:
    """Per-forward geometry handed to the rf_v2 kernel."""

    used_len: int
    prefix_len: int | None = None
    latent_shape: list[int] | None = None
    video_spans: list[dict[str, object]] | None = None
    image_spans: list[dict[str, object]] | None = None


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
        if getattr(parallel_config, "allgather_degree", 1) > 1:
            if self.rainfusion.parallel is None:
                raise ValueError("RAINFUSION_ATTN with AllGather-KV requires block_sparse.parallel")
            if getattr(parallel_config, "ulysses_degree", 1) not in (4, 8) or getattr(
                parallel_config, "allgather_degree", 1
            ) not in (
                2,
                4,
            ):
                raise ValueError("MindIE CP x Ulysses requires Ulysses degree 4 or 8 and CP degree 2 or 4")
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
        *,
        physical_rows=None,
    ) -> torch.Tensor:
        reference_rows = (
            int(attn_metadata.extra.get("minimax_h3_compact_reference_rows", 0)) if attn_metadata is not None else 0
        )
        def canonical_fallback():
            query_order, key_order, output_order, _ = physical_rows
            output = self.forward_npu(
                query.index_select(1, query_order),
                key.index_select(1, key_order),
                value.index_select(1, key_order),
                attn_metadata,
            )
            return output.index_select(1, output_order)

        if reference_rows:
            assert attn_metadata is not None
            if self.qkv_layout != _INPUT_LAYOUT:
                raise ValueError("RainFusion reference-KV reuse requires BSND layout")
            if key.shape != value.shape or key.shape[1] != query.shape[1] + reference_rows:
                raise ValueError("RainFusion cached KV must be a reference prefix followed by target KV")
            layout = attn_metadata.video_layout
            image_layout = (
                attn_metadata.extra.get("minimax_h3_reference_image_layout")
                if self.rainfusion.image_sparsity > 0
                else None
            )
            if image_layout is not None or (layout is not None and layout.video_spans):
                used_q = int(attn_metadata.extra["max_seqlen_q"])
                if layout is not None and layout.used_len != used_q:
                    raise ValueError("compact RainFusion video layout must match valid target Q length")
                used_kv = int(attn_metadata.extra["max_seqlen_k"])
                if used_kv != used_q + reference_rows:
                    raise ValueError("compact RainFusion valid KV length must include the reference prefix")
                if image_layout is not None:
                    kv_layout = image_layout.original
                else:
                    assert layout is not None
                    kv_layout = attn_metadata.extra.get("minimax_h3_reference_kv_video_layout")
                    if kv_layout is None:
                        kv_layout = replace(
                            layout,
                            used_len=used_kv,
                            image_spans=tuple(
                                replace(span, start=span.start + reference_rows) for span in layout.image_spans
                            ),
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
                    from mindiesd.utils.get_platform import is_a5_device

                    precision = attn_metadata.extra.get("kv_cache_dtype", self.rainfusion.precision)
                    if (
                        is_a5_device()
                        and precision in ("float", "bf16", "mix")
                        and (attn_metadata.extra.get("minimax_h3_resident_reference_kv", False) or plan.image_spans)
                    ):
                        return self._forward_rectangular_npu(
                            query, key, value, attn_metadata, plan, reference_rows, image_layout,
                            physical_rows=physical_rows,
                        )
                    if physical_rows is not None:
                        return canonical_fallback()
                    if plan.image_spans:
                        raise ValueError("rectangular reference-image sparsity requires A5 BF16 or mix")
                    if self._can_use_hybrid(query, attn_metadata):
                        assert layout is not None
                        q_spans = tuple((span.start, tuple(span.latent_grid)) for span in layout.video_spans)
                        return self._forward_hybrid_npu(
                            query, key, value, attn_metadata, plan, reference_rows, q_spans=q_spans
                        )
                    # MindIE-SD's rf_v2 ABI requires equal Q/K/V sequence
                    # lengths. Add dummy reference queries only after Ulysses;
                    # their outputs are discarded, so no reference projection
                    # or sequence-parallel exchange is reintroduced.
                    logger.debug_once(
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
            if physical_rows is not None:
                return canonical_fallback()
            return self.dense_fallback.forward_npu(query, key, value, attn_metadata)

        if physical_rows is not None:
            return canonical_fallback()
        plan = self._resolve_plan(attn_metadata)
        if plan is None:
            return self.dense_fallback.forward_npu(query, key, value, attn_metadata)
        if query.ndim != 4 or key.shape != query.shape or value.shape != query.shape or plan.used_len > query.shape[1]:
            raise ValueError("RainFusion video geometry must fit identical full-sequence BSND Q/K/V tensors.")
        return self._forward_sparse_npu(query, key, value, plan, attn_metadata)

    def _forward_rectangular_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        metadata: AttentionMetadata,
        plan: RainFusionPlan,
        reference_rows: int,
        image_layout: ReferenceImageLayout | None,
        *,
        physical_rows=None,
    ) -> torch.Tensor:
        from vllm_omni.diffusion.attention.ops.rainfusion_rectangular import get_plan, run

        if metadata.attn_mask is not None:
            raise ValueError("rectangular RainFusion cannot replace an explicit attention mask")
        if metadata.extra.get("kv_cache_dtype", "bf16") not in ("float", "bf16"):
            raise ValueError("rectangular RainFusion requires unquantized cached K/V")
        precision = metadata.extra.get("kv_cache_dtype", self.rainfusion.precision)
        if precision == "float":
            precision = "bf16"
        used_q = int(metadata.extra["max_seqlen_q"])
        used_kv = int(metadata.extra["max_seqlen_k"])
        if plan.video_spans is None:
            raise ValueError("rectangular RainFusion requires explicit video spans")
        spans = tuple(
            (cast(int, span["start"]), tuple(cast(list[int], span["latent_shape"]))) for span in plan.video_spans
        )
        images = tuple(
            (cast(int, span["start"]), tuple(cast(list[int], span["latent_shape"]))) for span in plan.image_spans or ()
        )
        rect_plan = get_plan(
            used_kv, reference_rows, spans, str(query.device), image_spans=images, image_layout=image_layout
        )
        if physical_rows is not None:
            query_order, key_order, _, cache = physical_rows
            base_plan_id = id(rect_plan)
            if base_plan_id not in cache:
                physical_plan = replace(
                    rect_plan,
                    key_indices=key_order.index_select(0, rect_plan.key_indices),
                    sparse_indices=query_order.index_select(0, rect_plan.sparse_indices),
                    dense_indices=query_order.index_select(0, rect_plan.dense_indices),
                )
                cache[base_plan_id] = (rect_plan, physical_plan)
                logger.info("RainFusion experimental physical row plan created")
            _, rect_plan = cache[base_plan_id]
        result = run(
            query[:, :used_q],
            key[:, :used_kv],
            value[:, :used_kv],
            rect_plan,
            self.rainfusion.sparsity_for_current_step(),
            self.softmax_scale,
            precision=precision,
            image_sparsity=self.rainfusion.image_sparsity,
        )
        return torch.cat((result, query[:, used_q:]), dim=1) if query.shape[1] > used_q else result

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

        logger.debug_once(
            "RAINFUSION_ATTN hybrid active: dense_q_rows=%d, sparse_q_rows=%d, kv_rows=%d, kernel=%s, dtype=%s; "
            "dense guards use Flash, geometry indices cached across layers.",
            plan.dense_query_rows,
            plan.sparse_query_rows,
            plan.key_rows,
            "bsa",
            "fp16",
        )
        if reference_rows:
            logger.debug_once(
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
            sparsity=self.rainfusion.sparsity_for_current_step(),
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
        step_idx = total_steps = None
        if is_forward_context_available():
            step_idx = get_forward_context().denoise_step_idx
            total_steps = get_forward_context().total_denoise_steps
        if (rf.start_step and step_idx is None) or (rf.end_step and (step_idx is None or total_steps is None)):
            return None
        if step_idx is not None:
            if step_idx < rf.start_step:
                return None
            # Tail fallback: keep the last ``end_step`` denoise steps dense.
            if rf.end_step > 0 and total_steps is not None and step_idx >= total_steps - rf.end_step:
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
            logger.debug_once(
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

        if rf.sparsity_for_current_step() <= 0.0:
            return None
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
            logger.debug_once(
                "RAINFUSION_ATTN staying dense: %d video rows is under the %d-row "
                "(%d block) threshold where sparse selection pays off.",
                video_len,
                _MIN_VIDEO_BLOCKS * _BLOCK_SIZE,
                _MIN_VIDEO_BLOCKS,
            )
            return None
        logger.debug_once(
            "RAINFUSION_ATTN active: sparsity=%.2f, start_step=%d, exempt_layers=%d, "
            "latent_grid=%s, prefix_rows=%d, video_rows=%d. Realized sparsity is lower than nominal "
            "because prefix and first-frame blocks are always kept.",
            rf.sparsity_for_current_step(),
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

    def _resolve_multi_span_plan(self, layout: VideoTokenLayout, max_seqlen_q: int) -> RainFusionPlan | None:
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
        segments: list[tuple[int, int]] = []
        previous_end = 0
        target_count = 0
        video_seqlen = 0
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
                logger.warning_once("RAINFUSION_ATTN staying dense: multi-video span role must be reference or target.")
                return None
            if role == "target":
                target_count += 1
            segments.append((start, length))
            spans.append({"start": start, "latent_shape": list(grid)})
            previous_end = start + length
            video_seqlen += length

        image_spans: list[dict[str, object]] = []
        if self.rainfusion.image_sparsity > 0:
            for image in layout.image_spans:
                grid = image.latent_grid
                if len(grid) != 2 or any(dim <= 0 for dim in grid):
                    logger.warning_once("RAINFUSION_ATTN staying dense: invalid reference-image grid %r.", grid)
                    return None
                segments.append((image.start, math.prod(grid)))
                image_spans.append({"start": image.start, "latent_shape": list(grid)})
            image_spans.sort(key=lambda span: cast(int, span["start"]))
        if self.rainfusion.sparsity_for_current_step() <= 0 and not image_spans:
            return None

        if target_count != 1:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: Ref2VA layout must contain exactly one target video span, got %d.",
                target_count,
            )
            return None
        if video_seqlen < _MIN_VIDEO_BLOCKS * _BLOCK_SIZE:
            logger.debug_once(
                "RAINFUSION_ATTN staying dense: multi-video seqlen=%d is under the sparse threshold seqlen=%d.",
                video_seqlen,
                _MIN_VIDEO_BLOCKS * _BLOCK_SIZE,
            )
            return None
        # Every declared segment starts on a block boundary. Real context
        # tokens fill the preceding segment's partial block.
        segments.sort()
        last_start, last_length = segments[-1]
        if (
            segments[0][0] < 0
            or any(start + length > next_start for (start, length), (next_start, _) in zip(segments, segments[1:]))
            or last_start + last_length > used_len
        ):
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: image/video spans overlap or exceed the valid sequence."
            )
            return None
        boundary_dense_seqlen = sum((-length) % _BLOCK_SIZE for _, length in segments[:-1])
        dense_context_seqlen = used_len - sum(length for _, length in segments)
        if boundary_dense_seqlen > dense_context_seqlen:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: multi-video spans need dense_context_seqlen=%d "
                "to isolate clip block boundaries, but this layout has only %d.",
                boundary_dense_seqlen,
                dense_context_seqlen,
            )
            return None
        logger.debug_once(
            "RAINFUSION_ATTN multi-video active: sparsity=%.2f, spans=%s, "
            "video_seqlen=%d, dense_context_seqlen=%d, valid_packed_seqlen=%d.",
            self.rainfusion.sparsity_for_current_step(),
            layout.video_spans,
            video_seqlen,
            dense_context_seqlen,
            int(used_len),
        )
        return RainFusionPlan(used_len=used_len, video_spans=spans, image_spans=image_spans or None)

    def _forward_sparse_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        plan: RainFusionPlan,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        try:
            from mindiesd import sparse_attention
        except ImportError:
            raise ImportError(_MISSING_MINDIESD)
        if plan.video_spans is not None and not _supports_video_spans(sparse_attention):
            raise ValueError(_INCOMPATIBLE_MINDIESD)
        if plan.image_spans and not _supports_image_sparsity(sparse_attention):
            raise ValueError("RainFusion image sparsity requires MindIE-SD support for image_spans and image_sparsity.")
        extra = attn_metadata.extra if attn_metadata else {}
        requested = extra.get("kv_cache_dtype", self.rainfusion.precision)
        if requested in ("float", "bf16") and self.rainfusion.precision == "fp16":
            requested = "fp16"
        reason = None
        if requested in ("float", "bf16"):
            precision = "bf16"
        else:
            precision = requested
            if not _mindiesd_supports_precision():
                reason = "MindIE-SD sparse_attention must explicitly support precision"
            elif requested in ("fp8", "mxfp4") and query.shape[0] != 1:
                reason = "quantized Wan BSA requires batch size 1"
            elif requested in ("fp8", "mxfp4") and (query.shape[-1] < 64 or query.shape[-1] & (query.shape[-1] - 1)):
                reason = "BSA Hadamard rotations require a power-of-two head dimension of at least 64"
        if reason is not None:
            raise ValueError(
                f"RainFusion precision {requested!r} is unavailable: {reason}. "
                "Set diffusion_kv_cache_dtype or block_sparse.precision to a method supported by the installed "
                "MindIE-SD, or disable attention quantization. Automatic precision fallback is not performed."
            )

        logger.info_once("RainFusion uses MindIE-SD sparse attention, precision=%s.", precision)
        used = plan.used_len
        # Split query once: the valid prefix drives the kernel, the padding
        # tail is reused verbatim as the output padding below. All views,
        # zero-copy. split_with_sizes always yields both parts, including an
        # empty tail when the sequence needs no padding.
        q, q_pad = torch.split(query, [used, query.shape[1] - used], dim=1)
        k, v = key[:, :used], value[:, :used]
        if precision == "fp16":
            q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        # Ulysses has already gathered the full sequence onto this rank and split
        # the heads, so read the head count off the tensor rather than num_heads.
        common_kwargs: dict[str, object] = {
            # rf_v2 ignores precision on non-A5 devices. Route all quantized
            # layouts through rf_v3 and let MindIE validate their block geometry.
            "sparse_type": "rf_v3" if precision in ("mix", "fp8", "mxfp4", "mxfp8") else self.rainfusion.sparse_type,
            "scale": self.softmax_scale,
            "head_num": query.shape[-2],
            "input_layout": _INPUT_LAYOUT,
            "inner_precise": 4 if precision in ("mix", "fp8", "mxfp4", "mxfp8") else _INNER_PRECISE,
            "block_size": _BLOCK_SIZE,
            "sparsity": self.rainfusion.sparsity_for_current_step(),
            "precision": "bf16" if precision == "fp16" else precision,
        }
        if common_kwargs["sparse_type"] == "rf_v3" and self.rainfusion.bsa_backend is not None:
            common_kwargs["bsa_backend"] = self.rainfusion.bsa_backend
        if plan.image_spans:
            common_kwargs.update(image_spans=plan.image_spans, image_sparsity=self.rainfusion.image_sparsity)
        if plan.video_spans is not None:
            out = sparse_attention(
                q,
                k,
                v,
                video_spans=plan.video_spans,
                **common_kwargs,
            )
        else:
            assert plan.prefix_len is not None and plan.latent_shape is not None
            common_kwargs.update(
                txt_len=plan.prefix_len,
                latent_shape_q=plan.latent_shape,
                latent_shape_k=plan.latent_shape,
            )
            out = sparse_attention(q, k, v, **common_kwargs)
        if precision == "fp16":
            out = out.to(query.dtype)
        if used == query.shape[1]:
            return out
        # Only the first ``used`` rows are read back downstream, so the padding
        # payload is free. Reuse the query tail split off above instead of
        # zeroing a fresh buffer: a single cat write, no extra allocation, and
        # always finite values (uninitialized memory could hold NaN bit
        # patterns).
        return torch.cat([out, q_pad], dim=1)
