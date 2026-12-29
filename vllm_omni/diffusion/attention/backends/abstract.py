# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

import torch

from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import (
    CompilationMode,
    ExecutionContext,
    ExecutionPathResult,
)
from vllm_omni.diffusion.attention.contracts import MethodCapabilities
from vllm_omni.platforms import current_omni_platform


class BlockSparseAdapter(ABC):
    """Provider contract for execution over a shared selected-block pattern.

    The shared method owns scoring, selection, budgets and protected prefixes.
    Adapters preserve its geometry, selected keys and native Q/KV head mapping.
    They may convert metadata representation, but must not subdivide blocks,
    replicate/merge selections, expand K/V or fall back to dense attention.

    Instantiate without arguments, then prepare before executing. Prepared
    adapter state describes the kernel/configuration; request tensors and mutable
    workspaces must not be shared between invocations. Implementations live with
    their provider backend and opt in through get_block_sparse_adapter().
    """

    provider: str
    kernel_variant: str
    compilation_mode: CompilationMode
    supported_platforms: tuple[str, ...] = ("cuda",)
    dependency_version: str  # Populated by prepare().

    @staticmethod
    @abstractmethod
    def validate_selection(implementation: str, head_size: int) -> None:
        """Check the provider-scoped ID and known head size (-1 means unknown).

        Preserve opaque IDs unchanged. Raise ValueError for unsupported choices
        or ImportError for missing dependencies; never substitute another ID.
        This is a preliminary selection check, not complete operation support.
        """
        raise NotImplementedError

    @abstractmethod
    def prepare(
        self,
        implementation: str,
        head_size: int,
        num_heads: int,
        num_kv_heads: int,
        device: torch.device,
        block_size: tuple[int, int],
    ) -> None:
        """Prepare provider configuration and dependencies without synthetic inputs.

        Runs outside compiled execution and records dependency_version. The
        shared method warms actual request tensors through execute() and records
        support only after successful synchronization. Loading dependencies here
        does not establish support for any request geometry.
        """
        raise NotImplementedError

    def validate_inputs(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
        """Reject provider-specific input constraints before kernel execution.

        Shared layout, Q/K dimensions, head mapping and device are checked by
        the orchestration layer. Override for kernel dtype or V-size limits.
        """

    @abstractmethod
    def execute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: BlockSelection,
        scale: float,
        block_size: tuple[int, int],
    ) -> torch.Tensor:
        """Execute the prepared operation without discovery or fallback.

        Q/K/V use BSHD layout. selection follows BlockSelection: each row has
        its own count of sorted unique logical KV block IDs; padding is ignored.
        block_size is the prepared (Bq, Bkv). Sequence lengths bound tails and
        prefix protection is already encoded. Empty rows are not permitted.

        Normalize over the selected eligible keys only, preserving per-query-head
        selections and native GQA. Return contiguous [B, Sq, Hq, Dv] output with
        the input dtype and device. Do not mutate input tensors or retain request
        buffers. Honor compilation_mode through the provider's execution boundary.
        """
        raise NotImplementedError


class AttentionBackend(ABC):
    """Abstract class for diffusion attention backends."""

    accept_output_buffer: bool = False
    supports_piecewise_spans: bool = False
    # A backend that supports this capability can consume the opaque paged-KV
    # context prepared by the diffusion Worker data plane.  Keeping the
    # capability on the backend class prevents a paged request from silently
    # falling back to dense attention on an incompatible implementation.
    supports_paged_kv: bool = False
    # The backend can represent a contiguous valid K/V prefix by slicing the
    # tensors instead of materializing a padding mask. Models may use this to
    # avoid a slower masked-attention plan when tail padding is not semantic.
    supports_prefix_kv_slicing: bool = False

    # Providers declare local execution ownership; tracing is backend-owned.
    strategy_capabilities: MethodCapabilities | None = None

    @classmethod
    def validate_strategy_preset(cls, spec) -> None:
        """Check provider options that have additional restrictions in a scheduled layout."""

    @classmethod
    def get_block_sparse_adapter(cls) -> type[BlockSparseAdapter] | None:
        """Return an adapter consuming the shared selected pattern, or None.

        Adapters validate kernel IDs, prepare provider state and execute Q/K/V
        with a BlockSelection. Selection and budgets belong to the strategy.
        """
        return None

    @classmethod
    def supports_packed_mask_free(cls) -> bool:
        """Whether [real, pad] packed layouts can run without attn_mask.

        When True, models that pack a [real, pad] two-document layout and
        provide ``AttentionMetadata.packed_padding`` alongside the packed
        cu_seqlens/max_seqlen metadata may skip constructing the padding mask
        entirely. Backends whose mask-free behavior is platform-dependent must
        check current_omni_platform.
        """
        return False

    @classmethod
    def supports_multi_doc_packed_varlen(cls, kv_cache_dtype: str | None = None) -> bool:
        """Whether this backend keeps N-document packed boundaries isolated.

        When True, the backend consumes ``AttentionMetadata.extra`` cu_seqlens
        as a genuine block-diagonal attention plan (a dedicated varlen kernel,
        not a padding-mask rebuild), so a caller may pack multiple real
        requests into one forward without attention crossing document
        boundaries. When False, callers packing more than one real document
        must run one forward per document; otherwise a backend that only
        supports a ``[real, pad]`` two-document contract, or that ignores
        cu_seqlens outright, will silently attend across request boundaries.
        Backends whose kernel selection is platform-dependent must consult
        ``current_omni_platform``.

        ``kv_cache_dtype`` is the layer's effective quantization policy for
        the forward in question (None/"float" = dequantized, e.g. "fp8").
        Backends whose quantized kernel cannot consume packed cu_seqlens
        metadata must report False for a non-float dtype so the caller can
        fall back to per-document dense forwards.
        """
        return False

    # ``OmniPlatformEnum`` values this backend runs on; None means unrestricted.
    # Platform resolution rejects an explicit selection outside this set, so a
    # hardware-specific backend fails before the model is built.
    supported_platforms: tuple[str, ...] | None = None

    @classmethod
    def validate_available(cls) -> None:
        """Raise if this backend's optional dependencies are missing.

        Called during platform resolution, i.e. before model construction, so a
        backend that probes its kernel package lazily still reports the problem
        while the user can still act on it.
        """
        return None

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        """Return whether this backend can consume a nontrivial ``attn_mask``.

        ``attention_spec`` is the resolved per-role config when the user picked
        a backend explicitly. Implementations that depend on kernel variant
        (for example FlashInfer cute-dsl vs fa2) must consult it so capability
        probes match a runnable configuration.
        """
        del attention_spec
        return False

    @classmethod
    def supports_dense_4d_mask(cls, attention_spec: object | None = None) -> bool:
        """Whether a dense ``[B, 1|H, Q, KV]`` Boolean mask can be consumed natively.

        The FlashAttention family only implements 2D key-validity masks (its
        masked-varlen path asserts on 4D input), while SDPA, cuDNN, and Ascend
        ``npu_fusion_attention`` consume the dense mask directly. The attention
        layer uses this capability to route an incompatible dense-mask call to
        SDPA for that call instead of letting the backend assert deep inside
        the kernel wrapper.
        """
        del attention_spec
        return False

    @classmethod
    def get_mask_fallback_backend(cls, attention_spec: object | None = None) -> str | None:
        """Name of the backend that serves this backend's masked and piecewise calls, or None.

        Opt-in for a backend whose kernel takes no mask. The ``Attention`` layer then hands every
        local call carrying an ``attn_mask`` or ``full_attn_spans`` to the named backend's
        implementation, and keeps every other call on this backend. The named backend must
        support both. A backend that declares one should also report the resulting capability
        from ``supports_attention_mask`` / ``supports_piecewise_spans``, since models and parallel
        strategies probe those to choose an attention path. The default, None, keeps the
        selection contract: a mask-free backend raises at its first masked call.
        """
        del attention_spec
        return None

    @classmethod
    def supports_cross_kv_mask(cls, attention_spec: object | None = None) -> bool:
        """Whether a 2D mask excludes K/V only, including when Q and K have equal lengths."""
        del attention_spec
        return False

    @classmethod
    def supports_cross_head_geometry(cls, q_heads: int, kv_heads: int) -> bool:
        """Whether the backend accepts projected cross Q and K/V head counts."""
        return q_heads == kv_heads

    @classmethod
    def supports_cross_pair_mask(cls, attention_spec: object | None = None) -> bool:
        """Whether Boolean or additive [B, 1/H, Q, KV] restrictions are supported."""
        del attention_spec
        return False

    @staticmethod
    @abstractmethod
    def get_name() -> str:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_impl_cls() -> type["AttentionImpl"]:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_metadata_cls() -> type["AttentionMetadata"]:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_builder_cls():  # -> Type["AttentionMetadataBuilder"]:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_supported_head_sizes() -> list[int]:
        """Get the list of supported head sizes for this backend."""
        raise NotImplementedError

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        supported_head_sizes = cls.get_supported_head_sizes()
        return (not supported_head_sizes) or head_size in supported_head_sizes

    @classmethod
    def indexes_kv_by_block_stride(cls) -> bool:
        """Whether this backend reads K/V pages by the runtime block stride.

        Returning ``True`` means the physical cache layout has ``num_blocks``
        as its outer stride, so native vLLM may safely use page-size padding
        when it unifies cache layouts across layers. Dense diffusion backends
        conservatively keep the default ``False``; a paged backend should
        override this only when its kernel actually follows that layout.

        Since vLLM 0.29 this no longer rides on ``AttentionSpec``.  It selects
        the block-outermost physical layout pinned on
        ``CacheConfig.kv_cache_layout`` -- see
        ``vllm_omni.diffusion.diffusion_kv.layout`` -- whose
        ``is_block_outermost`` is what upstream reads when it sizes
        ``KVCacheTensor`` regions.
        """

        return False

    @classmethod
    def resolve_capabilities(cls, context: ExecutionContext) -> ExecutionPathResult:
        """Return conservative pre-construction capabilities.

        Unmigrated backends remain advisory so introducing the contract cannot
        reject an execution path that works today.
        """
        return ExecutionPathResult.unmigrated(cls.get_name(), context)


@dataclass(frozen=True, slots=True)
class QueryRange:
    local_start: int
    local_end: int
    global_start: int


@dataclass(frozen=True, slots=True)
class VideoTokenSpan:
    """One physical video-grid slice in packed document 0."""

    start: int
    latent_grid: tuple[int, int, int]
    role: Literal["reference", "target"]

    @property
    def length(self) -> int:
        return self.latent_grid[0] * self.latent_grid[1] * self.latent_grid[2]


@dataclass(frozen=True, slots=True)
class ImageTokenSpan:
    """Physical reference-image rows in the packed attention sequence."""

    start: int
    latent_grid: tuple[int, int]

    @property
    def length(self) -> int:
        return self.latent_grid[0] * self.latent_grid[1]


@dataclass(frozen=True, slots=True)
class VideoTokenLayout:
    """Video-grid slices in a packed multimodal sequence.

    A model that packs its sequence as ``[prefix | t*h*w video rows | padding]``
    publishes this so backends can recover spatiotemporal locality; the prefix
    holds everything that is not video (text, visual conditions, audio).
    Publishing it also asserts that any ``attn_mask`` masks only the trailing
    padding, so ``prefix_len + t*h*w`` is the used length of the sequence.

    ``prefix_len``/``latent_grid`` retain the original one-tail contract. A
    Ref2VA layout instead publishes ``used_len`` and every physical video
    span, so audio and image rows between videos remain dense.

    Plain ints, so reading it never forces a device-to-host sync.
    """

    prefix_len: int | None = None
    latent_grid: tuple[int, int, int] | None = None
    used_len: int | None = None
    video_spans: tuple[VideoTokenSpan, ...] = ()
    pre_rearranged: bool = False
    rf_permutation: tuple[int, ...] = ()
    image_spans: tuple[ImageTokenSpan, ...] = ()


@dataclass(frozen=True, slots=True)
class PackedPaddingMetadata:
    """Producer-validated mask-free view of padding in a [real, pad] packing.

    The cumulative-length tensors are canonical two-element ``[0, length]``
    views. Consumers may use them without reading device scalars because the
    producer owns the packing.
    """

    q_length: int
    kv_length: int
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor


@dataclass
class AttentionMetadata:
    attn_mask: torch.Tensor | None = None
    joint_attn_mask: torch.Tensor | None = None
    # a joint mask for the joint query, key, and value, depends the joint_strategy
    joint_query: torch.Tensor | None = None
    # a replicated tensor among processes appended to the front or rear of query, depends the joint_strategy
    joint_key: torch.Tensor | None = None
    # a replicated tensor among processes appended to the front or rear of key, depends the joint_strategy
    joint_value: torch.Tensor | None = None
    # a replicated tensor among processes appended to the front or rear of value, depends the joint_strategy
    joint_strategy: str = "front"
    # the strategy to joint the query, key, and value, can be "front" or "rear"
    joint_sharded: bool = False
    # the joint q/k/v are sequence-sharded across SP ranks (each rank holds its own rows) instead of
    # replicated on every rank. Ulysses then sends them through the same all-to-all as the query, so
    # every rank still attends over the full joint sequence with its own head slice.
    joint_valid_len: int = 0
    # the real length of a sequence-sharded joint when each rank pads its rows to an equal
    # all-to-all chunk. The exchange then yields `chunk_len * SP` rows of which only the first
    # `joint_valid_len` are real (the padding sits at the global tail). 0 means already exact.
    extra: dict[str, Any] = field(default_factory=dict)
    # Opaque backend-specific per-forward parameters (e.g. block masks, KV indices).
    # Backends MUST silently ignore unknown keys.
    #
    # Well-known optional keys (convention, not required on all forwards):
    #   "kv_cache_dtype": str | None — quantized KV dtype (e.g. "fp8"); backends
    #     decide whether/how to apply.
    #   "cu_seqlens_q" / "cu_seqlens_k": int32 CUDA tensors describing packed
    #     variable-length query/key sequences for FlashAttention.
    #   "max_seqlen_q" / "max_seqlen_k": maximum sequence lengths paired with
    #     the packed cu_seqlens tensors.
    #   "valid_kv_length": int — contiguous valid K/V prefix length. Local
    #     backends may slice it directly; ring backends trim each circulated
    #     K/V block from the same global prefix.
    #   "cached_prefix_kv": bool — K/V is a cached prefix followed by the
    #     query's own tokens (seq_kv > seq_q), attended in full: self-attention,
    #     not cross-attention. SAGE_ATTN_3 on XPU runs its kernel on such calls.
    #   "attention_mask_mode": "none" | "padding" | "arbitrary" — producer
    #     assertion used by capability planning. "none" means a present mask
    #     is semantically a no-op; absent means its contents are runtime-dependent.
    #   "npu_attn_varlen": bool — model opt-in for the NPU packed varlen path
    #   "laser_input_scale": float — model opt-in input pre-scale for the NPU
    #     ascend_laser_attention path. The kernel stores unscaled QK^T in an
    #     fp16 workspace, so outlier activations overflow 65504 into NaN rows;
    #     with this set (>1), only q/k are scaled down by the factor before the
    #     op and the kernel scale_value is multiplied by its square (exact for
    #     power-of-two factors). MiniMax-H3 can apply this in fused norm/RoPE.
    #     FLASH_ATTN passes V unscaled based on the MiniMax-H3 A3 sweep at V
    #     amax 400 and 2000. RainFusion retains its own Q/K/V scaling contract.
    #     Finite-precision equivalence outside those tested cases is not
    #     guaranteed.
    #     Absent means no pre-scaling. See
    #     FlashAttentionImpl._forward_prefix_kv_slice_npu.
    #   "laser_qk_prescaled": bool — Q/K were scaled through the MiniMax-H3
    #     fused norm/RoPE path. LaserAttention then compensates scale_value but
    #     skips its own full-tensor Q/K scaling pass.

    # Piecewise attention metadata (mixed causal/full masks).
    # full_attn_spans: per-sample [start, end) spans in global coordinates using full attention.
    full_attn_spans: list[list[tuple[int, int]]] | None = None
    query_ranges: tuple[QueryRange, ...] | None = None

    # Geometry of the video segment for backends that exploit spatiotemporal
    # locality (block-sparse selection, tiled masks). Dense backends ignore it.
    video_layout: VideoTokenLayout | None = None

    # Canonical mask-free view of structural suffix padding. Backends that do
    # not advertise supports_packed_mask_free ignore it.
    packed_padding: PackedPaddingMetadata | None = None
    cross_kv_rows_validated: bool = False
    cross_query_mask: torch.Tensor | None = None
    cross_pair_mask_validated: bool = False
    # Synthetic trailing Q/K/V rows after pure Ulysses gathers the sequence.
    ulysses_suffix_padding: int = 0

    @classmethod
    def for_cross_kv_mask(cls, mask: torch.Tensor, *, kv_slice: slice | None = None) -> "AttentionMetadata":
        """Validate an immutable global KV mask once, before the layer stack.

        For sequence-sharded K/V, supply the global mask and this rank's
        ``kv_slice``. A local shard may be entirely padding even though the
        global row is valid. The execution strategy gathers its local columns.
        """
        if mask.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError("Cross K/V mask must be a Boolean [B, KV_len] tensor")
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Each cross-attention batch row must contain at least one valid K/V position")
        local_mask = mask if kv_slice is None else mask[:, kv_slice]
        return cls(attn_mask=local_mask, cross_kv_rows_validated=True, extra={"attention_mask_mode": "padding"})

    @classmethod
    def for_cross_pair_mask(cls, mask: torch.Tensor) -> "AttentionMetadata":
        """Prepare immutable pair restrictions once, outside the layer stack.

        True means allowed. Floating masks add finite biases or -inf. SDPA
        returns zero for fully masked query rows. Separate Q validity can be
        supplied through cross_query_mask without deleting any K/V positions.
        """
        if mask.ndim != 4 or not (mask.dtype == torch.bool or mask.is_floating_point()):
            raise ValueError("Cross pair mask must be Boolean or floating [B, 1/H, Q, KV]")
        if mask.is_floating_point() and not bool((torch.isfinite(mask) | torch.isneginf(mask)).all()):
            raise ValueError("Cross pair mask cannot contain NaN or +inf")
        return cls(attn_mask=mask, cross_pair_mask_validated=True, extra={"attention_mask_mode": "arbitrary"})


T = TypeVar("T", bound=AttentionMetadata)


class AttentionImpl(ABC, Generic[T]):
    # Per-platform kv_cache_dtype support. Maps OmniPlatformEnum value
    # (e.g. "cuda", "npu") to the set of quantized dtypes that platform
    # handles.
    #
    # To add FP8 support for a new platform in a subclass:
    #   _supported_kv_cache_dtypes = {"cuda": {"fp8"}, "npu": {"fp8"}}
    _supported_kv_cache_dtypes: dict[str, set[str]] = {}

    @abstractmethod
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
        raise NotImplementedError

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: str | None, platform_key: str) -> bool:
        if kv_cache_dtype is None:
            return True
        return kv_cache_dtype in cls._supported_kv_cache_dtypes.get(platform_key, set())

    def resolve_execution_path(
        self,
        context: ExecutionContext,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T | None,
    ) -> ExecutionPathResult:
        """Resolve the complete path after backend initialization.

        Subclasses report verified results; this inspection API does not enforce them.
        """
        del query, key, value, attn_metadata
        return ExecutionPathResult.unmigrated(type(self).__name__, context)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T | None = None,
    ) -> torch.Tensor:
        """Dispatch to platform-specific forward implementation."""
        if current_omni_platform.is_rocm():
            return self.forward_hip(query, key, value, attn_metadata)
        elif current_omni_platform.is_cuda():
            return self.forward_cuda(query, key, value, attn_metadata)
        elif current_omni_platform.is_npu():
            return self.forward_npu(query, key, value, attn_metadata)
        elif current_omni_platform.is_xpu():
            return self.forward_xpu(query, key, value, attn_metadata)
        elif current_omni_platform.is_musa():
            return self.forward_musa(query, key, value, attn_metadata)
        elif current_omni_platform.is_out_of_tree():
            return self.forward_oot(query, key, value, attn_metadata)
        else:
            raise NotImplementedError(f"No forward implementation for platform: {current_omni_platform}")

    def forward_paged(self, paged_kv_context: Any) -> torch.Tensor:
        """Execute one Worker-prepared paged-KV attention call.

        The context is intentionally opaque to the common attention layer.
        Backends opt in by setting ``supports_paged_kv`` on their backend
        class and implementing this method.  Dense callers continue to use
        ``forward`` unchanged.
        """

        del paged_kv_context
        raise NotImplementedError(f"{type(self).__name__} does not support paged KV attention")

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward_hip(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T | None = None,
    ) -> torch.Tensor:
        # By default, HIP ops are compatible with CUDA ops.
        return self.forward_cuda(query, key, value, attn_metadata)

    def forward_musa(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T | None = None,
    ) -> torch.Tensor:
        # By default, MUSA ops are compatible with CUDA ops.
        return self.forward_cuda(query, key, value, attn_metadata)

    def forward_oot(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement forward_oot for out-of-tree platforms; "
            "select a diffusion attention backend that does, such as TORCH_SDPA."
        )
