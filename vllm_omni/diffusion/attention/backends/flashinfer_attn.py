# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import itertools
import weakref
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch
from packaging.version import InvalidVersion, Version
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    BlockSparseAdapter,
)
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import CompilationMode
from vllm_omni.diffusion.attention.contracts import MethodCapabilities

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

logger = init_logger(__name__)

try:
    import flashinfer
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

    HAS_FLASHINFER = True
except Exception as e:
    HAS_FLASHINFER = False
    logger.warning(
        "FlashInfer is unavailable; FLASHINFER_ATTN backend will not work. Reason: %s",
        e,
    )


# --- Unified fullgraph boundary --------------------------------------------
#
# torch.compile(fullgraph=True) cannot trace FlashInfer's wrapper path: the
# plan/run helpers are @torch.compiler.disable'd (a hard error under
# fullgraph) and they reach functools.cache'd module loaders that open cubin
# files. The single boundary op below makes every configuration opaque:
# Dynamo sees one custom op, while the data-dependent all-keep mask elision,
# the mask reject/SDPA-fallback decisions, the wrapper plan/run and the fp8
# scale extraction all execute eagerly inside its body.
#
# Per-instance state travels as a CPU int64 token TENSOR, not an int: a
# Python int argument would be baked into each compiled graph as a literal
# guard (one graph per attention instance, until Dynamo's recompile limit
# aborts), while a tensor is an ordinary graph input that equivalent
# instances share. The token is read back to a handle only inside the op.
_IMPL_REGISTRY: weakref.WeakValueDictionary[int, FlashInferAttentionImpl] = weakref.WeakValueDictionary()
_IMPL_HANDLE_COUNTER = itertools.count(1)


if HAS_TRITON:

    @triton.jit
    def _copy_strided_rows_kernel(src_ptr, dst_ptr, src_row_stride, row_size: tl.constexpr, block: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, block)
        for start in tl.static_range(0, row_size, block):
            mask = start + columns < row_size
            values = tl.load(src_ptr + row * src_row_stride + start + columns, mask=mask)
            tl.store(dst_ptr + row * row_size + start + columns, values, mask=mask)


def _dense_tokens(x: torch.Tensor) -> torch.Tensor:
    """Contiguous copy of a [tokens, heads, dim] tensor."""
    if x.is_contiguous():
        return x
    tokens, heads, dim = x.shape
    if not (HAS_TRITON and x.is_cuda and x.stride(2) == 1 and x.stride(1) == dim and tokens):
        return x.contiguous()
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _copy_strided_rows_kernel[(tokens,)](x, out, x.stride(0), heads * dim, block=2048, num_warps=8)
    return out


def _register_impl_for_boundary_op(impl: FlashInferAttentionImpl) -> int:
    handle = next(_IMPL_HANDLE_COUNTER)
    _IMPL_REGISTRY[handle] = impl
    return handle


def _lookup_impl_for_boundary_op(handle: int) -> FlashInferAttentionImpl:
    try:
        return _IMPL_REGISTRY[handle]
    except KeyError:
        raise RuntimeError(
            f"FLASHINFER_ATTN impl handle {handle} is no longer alive; the "
            "attention impl was garbage-collected while its handle was still "
            "reachable from a compiled graph"
        ) from None


if not hasattr(torch.ops.vllm_omni, "flashinfer_attention"):

    @torch.library.custom_op(
        "vllm_omni::flashinfer_attention",
        mutates_args=(),
    )
    def _flashinfer_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None,
        impl_token: torch.Tensor,
    ) -> torch.Tensor:
        impl = _lookup_impl_for_boundary_op(int(impl_token))
        # Exact pre-boundary-op semantics: the all-keep elision runs first,
        # then the causal/cute-dsl rejections inspect the *elided* mask, so an
        # all-keep mask behaves exactly like no mask at all.
        custom_mask = None
        sdpa_reason: str | None = None
        if attn_mask is not None:
            try:
                custom_mask = impl._pack_mask_for_flashinfer(
                    attn_mask,
                    batch_size=query.shape[0],
                    qo_len=query.shape[1],
                    kv_len=key.shape[1],
                )
            except ValueError:
                if impl.backend_explicit:
                    raise
                sdpa_reason = "attn_mask is not a FlashInfer boolean custom_mask"
            if custom_mask is not None and impl.causal:
                if impl.backend_explicit:
                    raise ValueError(
                        "FLASHINFER_ATTN does not support causal=True together with an explicit custom mask."
                    )
                sdpa_reason = "causal=True with a custom mask"
            if custom_mask is not None and impl.flashinfer_backend == "cute-dsl":
                if impl.backend_explicit:
                    raise ValueError(
                        "FLASHINFER_ATTN cute-dsl backend does not support custom masks. "
                        "Select TORCH_SDPA or a FlashInfer backend that accepts custom_mask."
                    )
                sdpa_reason = "cute-dsl does not support custom masks"
        if sdpa_reason is not None:
            # SDPAImpl only consumes metadata.attn_mask, so reconstructing the
            # metadata from the raw mask is equivalent to the pre-boundary
            # fallback, which passed the caller's metadata through.
            return impl._sdpa_for_unsupported_mask(
                query,
                key,
                value,
                AttentionMetadata(attn_mask=attn_mask),
                sdpa_reason,
            ).contiguous()
        return impl._run_batch_prefill(query, key, value, custom_mask)

    @_flashinfer_attention_op.register_fake
    def _flashinfer_attention_fake(
        query,
        key,
        value,
        attn_mask,
        impl_token,
    ):
        # Shape-only: never reads the mask contents or the impl registry.
        return query.new_empty(query.shape[0], query.shape[1], query.shape[2], value.shape[-1])


_flashinfer_attention_op = torch.ops.vllm_omni.flashinfer_attention


if not hasattr(torch.ops.vllm_omni, "flashinfer_selected_attention"):

    @torch.library.custom_op("vllm_omni::flashinfer_selected_attention", mutates_args=())
    def _flashinfer_selected_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        scale: float,
        block_q: int,
        block_kv: int,
        implementation: str,
    ) -> torch.Tensor:
        return FlashInferSparseAdapter._run(
            query, key, value, indices, counts, scale, (block_q, block_kv), implementation
        )

    @_flashinfer_selected_attention_op.register_fake
    def _flashinfer_selected_attention_fake(
        query, key, value, indices, counts, scale, block_q, block_kv, implementation
    ):
        return query.new_empty((*query.shape[:-1], value.shape[-1]))


_flashinfer_selected_attention_op = torch.ops.vllm_omni.flashinfer_selected_attention


class FlashInferSparseAdapter(BlockSparseAdapter):
    """MHA selected-block execution through FlashInfer's variable-block API.

    This API permits a different pattern per KV head, not per grouped query
    head. Reject GQA/MQA rather than changing selections or replicating K/V.
    Plans and workspaces are invocation-local: planning consumes the current
    selection on every call, including calls inside an opaque compiled op.
    """

    provider = "FLASHINFER_ATTN"
    compilation_mode = CompilationMode.CUSTOM_OP

    @staticmethod
    @cache
    def _load_api():
        import flashinfer
        from flashinfer.sparse import VariableBlockSparseAttentionWrapper

        return VariableBlockSparseAttentionWrapper, flashinfer.__version__

    @staticmethod
    def validate_selection(implementation: str, head_size: int) -> None:
        """Let FlashInfer determine which implementation IDs and head sizes it supports."""

    def prepare(
        self,
        implementation: str,
        head_size: int,
        num_heads: int,
        num_kv_heads: int,
        device: torch.device,
        block_size: tuple[int, int],
    ) -> None:
        if device.type != "cuda":
            raise ValueError("FlashInfer block-sparse attention requires CUDA")
        if num_heads != num_kv_heads:
            raise ValueError("FlashInfer variable-block adapter requires MHA; per-query-head GQA/MQA is unsupported")
        _, self.dependency_version = self._load_api()
        self.implementation = implementation
        self.kernel_variant = f"flashinfer_variable_{implementation}"

    def validate_inputs(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
        if query.shape[2] != key.shape[2]:
            raise ValueError("FlashInfer variable-block adapter requires MHA; per-query-head GQA/MQA is unsupported")
        if value.shape[-1] != query.shape[-1]:
            raise ValueError("FlashInfer variable-block adapter requires equal Q/K/V head dimensions")

    @classmethod
    def _run(cls, query, key, value, indices, counts, scale, block_size, implementation):
        wrapper_cls, _ = cls._load_api()
        batch, query_length, heads, head_size = query.shape
        key_length = key.shape[1]
        block_q, block_kv = block_size
        query_blocks = (query_length + block_q - 1) // block_q
        key_blocks = (key_length + block_kv - 1) // block_kv
        active = torch.arange(indices.shape[-1], device=query.device) < counts[..., None]
        columns = torch.where(active, indices, key_blocks).long()
        mask = torch.zeros(*counts.shape, key_blocks + 1, device=query.device, dtype=torch.bool)
        mask.scatter_(-1, columns, True)
        mask = mask[..., :key_blocks].reshape(batch * heads, query_blocks, key_blocks).contiguous()

        def block_lengths(length, width, blocks):
            sizes = (length - torch.arange(blocks, device=query.device, dtype=torch.int32) * width).clamp(max=width)
            return sizes.expand(batch * heads, blocks).contiguous()

        packed = [t.permute(0, 2, 1, 3).reshape(batch * heads, t.shape[1], head_size) for t in (query, key, value)]
        workspace = torch.empty(128 * 1024 * 1024, device=query.device, dtype=torch.uint8)
        wrapper = wrapper_cls(workspace, backend=implementation)
        wrapper.plan(
            mask,
            block_lengths(query_length, block_q, query_blocks),
            block_lengths(key_length, block_kv, key_blocks),
            batch * heads,
            batch * heads,
            head_size,
            causal=False,
            sm_scale=scale,
            q_data_type=query.dtype,
            kv_data_type=key.dtype,
            non_blocking=False,
        )
        result = wrapper.run(*packed)
        return result.reshape(batch, heads, query_length, head_size).permute(0, 2, 1, 3).contiguous()

    def execute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: BlockSelection,
        scale: float,
        block_size: tuple[int, int],
    ) -> torch.Tensor:
        self.validate_inputs(query, key, value)
        return _flashinfer_selected_attention_op(
            query, key, value, selection.indices, selection.counts, scale, *block_size, self.implementation
        )


class FlashInferAttentionBackend(AttentionBackend):
    strategy_capabilities = MethodCapabilities(local_execution=True)
    accept_output_buffer: bool = True
    supports_prefix_kv_slicing: bool = True

    @classmethod
    def validate_strategy_preset(cls, spec) -> None:
        from vllm_omni.diffusion.data import AttnQuantSpec

        quant = spec.quant
        if quant is None:
            return
        variant = quant.flashinfer_backend
        if variant is not None and (not isinstance(variant, str) or not variant.strip()):
            raise ValueError("flashinfer_backend must be a nonempty kernel name")
        defaults = AttnQuantSpec()
        if (quant.q_block_size, quant.k_block_size) != (defaults.q_block_size, defaults.k_block_size):
            raise ValueError("FlashInfer uses per-tensor scaling and does not support quantization block sizes")

    @classmethod
    def get_block_sparse_adapter(cls) -> type[FlashInferSparseAdapter]:
        return FlashInferSparseAdapter

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        # fa2/fa3 batch-prefill accept boolean custom masks. cute-dsl does not:
        # automatic platform selection may fall back to SDPA, but an explicit
        # FLASHINFER_ATTN config must not be advertised as mask-capable.
        requested = "auto"
        quant = getattr(attention_spec, "quant", None) if attention_spec is not None else None
        requested_backend = getattr(quant, "flashinfer_backend", None)
        if requested_backend:
            requested = requested_backend
        backend = FlashInferAttentionImpl._select_backend(requested)
        if backend == "cute-dsl":
            return attention_spec is None
        return True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        # FlashInfer dense prefill is well-tested for these head_dims on
        # Ampere/Hopper/Blackwell. Covers the dominant diffusion DiT shapes
        # (SD3 = 64, Flux/HV/Wan = 128, joint-attn = 256).
        return [64, 128, 256]

    @staticmethod
    def get_name() -> str:
        return "FLASHINFER_ATTN"

    @staticmethod
    def get_impl_cls() -> type[FlashInferAttentionImpl]:
        return FlashInferAttentionImpl


class FlashInferAttentionImpl(AttentionImpl):
    _QK_DTYPES = {torch.float16, torch.bfloat16}
    _VO_DTYPES = {torch.float16, torch.bfloat16, torch.float8_e4m3fn}

    @dataclass(frozen=True)
    class _WrapperPlanKey:
        batch_size: int
        qo_len: int
        kv_len: int
        num_q_heads: int
        num_kv_heads: int
        head_dim_qk: int
        head_dim_k: int
        head_dim_vo: int
        q_dtype: torch.dtype
        k_dtype: torch.dtype
        v_dtype: torch.dtype
        o_dtype: torch.dtype
        causal: bool
        softmax_scale: float
        has_custom_mask: bool

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        backend_kwargs: dict | None = None,
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.device = torch.device("cuda", torch.accelerator.current_device_index())
        backend_kwargs = backend_kwargs or {}
        quant = backend_kwargs.get("quant") or {}
        self.dtype_qk = self._check_dtype(quant.get("dtype_qk"), "dtype_qk", self._QK_DTYPES)
        self.dtype_vo = self._check_dtype(quant.get("dtype_vo"), "dtype_vo", self._VO_DTYPES)
        requested_backend = quant.get("flashinfer_backend", "auto")
        # Set when AttentionConfig (or --diffusion-attention-backend) selected
        # FLASHINFER_ATTN. Cute-dsl custom-mask SDPA is automatic-only.
        self.backend_explicit = bool(extra_impl_args.get("backend_explicit", False))
        self._sdpa_fallback: SDPAImpl | None = None

        if not HAS_FLASHINFER:
            raise ImportError("FLASHINFER_ATTN backend requires flashinfer")

        self.flashinfer_backend = self._select_backend(requested_backend, device=self.device)
        if self.dtype_qk is not None and self.dtype_vo is not None:
            # Fail at startup when both dtypes are configured; otherwise the
            # model dtype fills in the unset side and forward checks it.
            self._check_kv_dtypes(self.flashinfer_backend, self.dtype_qk, self.dtype_vo)

        self._check_flashinfer_version()

        workspace_size = 0 if self.flashinfer_backend == "cute-dsl" else 128 * 1024 * 1024
        self._workspace = torch.empty(
            workspace_size,
            device=self.device,
            dtype=torch.uint8,
        )
        self._wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            self._workspace,
            kv_layout="NHD",
            backend=self.flashinfer_backend,
        )
        self._op_handle = _register_impl_for_boundary_op(self)
        # Tensor form of _op_handle for the boundary-op call site: an int would
        # become a per-instance literal guard in compiled graphs. CPU on
        # purpose — the op reads it back with a cheap host-side item().
        self._op_token = torch.tensor(self._op_handle, dtype=torch.int64, device="cpu")
        self._qo_indptr: torch.Tensor | None = None
        self._kv_indptr: torch.Tensor | None = None
        self._plan_key: FlashInferAttentionImpl._WrapperPlanKey | None = None

        if self.dtype_qk is not None or self.dtype_vo is not None:
            logger.info_once(
                "FLASHINFER_ATTN dtype override: Q/K=%s, V=%s.",
                self.dtype_qk,
                self.dtype_vo,
            )

        logger.info_once(
            "FLASHINFER_ATTN initialized backend=%s on %s.",
            self.flashinfer_backend,
            self.device,
        )

    def _check_flashinfer_version(self) -> None:
        if self.dtype_qk == self.dtype_vo:
            return
        try:
            flashinfer_version = Version(flashinfer.__version__)
        except (AttributeError, InvalidVersion):
            return
        if flashinfer_version <= Version("0.6.15"):
            raise RuntimeError(
                f"FlashInfer {flashinfer_version} is too old for reliable mixed "
                f"QK/V dtype attention (Q/K={self.dtype_qk}, V={self.dtype_vo}); "
                "install flashinfer >= 0.6.16rc1."
            )

    @staticmethod
    def _check_kv_dtypes(backend: str, k_dtype: torch.dtype, v_dtype: torch.dtype) -> None:
        # plan() takes one kv_data_type. fa2/fa3/cutlass kernels are built for
        # it and run() does not check V, so a V of another dtype is read as K's
        # dtype (an FP8 V is read past the end of its buffer).
        if k_dtype == v_dtype or backend == "cute-dsl":
            return
        raise ValueError(
            f"FLASHINFER_ATTN backend {backend!r} needs K and V of the same dtype, got K={k_dtype} "
            f"and V={v_dtype}. Different Q/K and V dtypes (e.g. QK16/V8) need the cute-dsl backend "
            "(SM 10.x/11.x); otherwise give quant.dtype_qk and quant.dtype_vo the same dtype "
            "(an unset one follows the model dtype)."
        )

    @staticmethod
    def _select_backend(requested_backend: str, device: torch.device | None = None) -> str:
        if requested_backend != "auto":
            return requested_backend
        try:
            major, _minor = (
                torch.cuda.get_device_capability(device) if device is not None else torch.cuda.get_device_capability()
            )
        except Exception:
            return "fa2"
        match major:
            # cute-dsl uses tcgen05, which SM 12.x (consumer Blackwell) lacks.
            case 10 | 11:
                return "cute-dsl"
            case 9:
                return "fa3"
            case _:
                return "fa2"

    @classmethod
    def _check_dtype(
        cls,
        dtype: torch.dtype | str | None,
        option_name: str,
        allowed: set[torch.dtype],
    ) -> torch.dtype | None:
        if dtype is None:
            return None
        if isinstance(dtype, str):
            dtype = torch.float8_e4m3fn if dtype == "fp8_e4m3" else getattr(torch, dtype)
        if dtype not in allowed:
            choices = ", ".join(sorted(str(item) for item in allowed))
            raise ValueError(f"Unsupported {option_name}={dtype}; expected one of: {choices}")
        return dtype

    @torch.compiler.disable
    @staticmethod
    def _extract_scalar(scalar_tensor: torch.Tensor):
        return scalar_tensor.item()

    @staticmethod
    def _per_tensor_quantize(
        tensor: torch.Tensor,
        to_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, float]:
        if torch.finfo(to_dtype).bits == 8:
            scale_tensor = tensor.abs().amax().float().clamp_min(1e-6) / torch.finfo(to_dtype).max
            tensor = (tensor.float() * torch.reciprocal(scale_tensor)).to(to_dtype)
            return tensor, FlashInferAttentionImpl._extract_scalar(scale_tensor)
        return tensor.to(to_dtype), 1.0

    @staticmethod
    def _validated_mask_view(
        attn_mask: torch.Tensor,
        batch_size: int,
        qo_len: int,
        kv_len: int,
    ) -> torch.Tensor:
        """Validate a diffusion attn_mask against the target shape and return
        its broadcastable (collapsed) view without reading its contents.

        Called by ``_pack_mask_for_flashinfer`` inside the boundary op (the
        reject/fallback decisions share the packed result).
        """
        if attn_mask.dtype != torch.bool:
            # Additive masks (0 / -inf / -1e4 / finfo.min) cannot be faithfully
            # reduced to a boolean keep-mask here; SDPA handles them correctly.
            raise ValueError(f"non-boolean attn_mask (dtype={attn_mask.dtype}); FlashInfer custom_mask is boolean-only")
        # Diffusion masks arrive as (qo,kv), (1,1,kv), (B,1,1,kv), (B,1,qo,kv)
        # or (B,H,qo,kv). The mask is identical across heads, so collapse the
        # head dim, but keep a real batch dim — indexing mask[0] would reuse
        # sample 0's padding for every sample (wrong under CFG / mixed lengths).
        mask = attn_mask
        if mask.dim() == 4:
            mask = mask[:, 0]  # (B, qo|1, kv)
        if mask.dim() == 3 and mask.shape[0] == 1:
            mask = mask[0]  # (qo|1, kv) — shared across the batch
        try:
            if mask.dim() >= 3:
                return mask.broadcast_to((batch_size, qo_len, kv_len))
            return mask.broadcast_to((qo_len, kv_len))
        except RuntimeError as e:
            raise ValueError(
                f"attn_mask shape {tuple(attn_mask.shape)} cannot broadcast to "
                f"(batch={batch_size}, qo_len={qo_len}, kv_len={kv_len})"
            ) from e

    @staticmethod
    def _pack_mask_for_flashinfer(
        attn_mask: torch.Tensor, batch_size: int, qo_len: int, kv_len: int
    ) -> torch.Tensor | None:
        """Convert a diffusion-style attn_mask into the boolean form
        FlashInfer's ``custom_mask`` expects (``True`` = keep).

        Returns either ``(qo_len, kv_len)`` (shared across the batch) or
        ``(batch_size, qo_len, kv_len)`` (per-sample), or ``None`` when the
        mask is all-keep (elide). Only boolean masks are handled here;
        additive/float masks and shape mismatches raise ``ValueError`` because
        an explicitly selected backend must not silently switch to SDPA.
        """
        # ``mask.all()`` below is content-dependent: this must only run inside
        # the boundary op or in eager code, never under Dynamo.
        mask = FlashInferAttentionImpl._validated_mask_view(attn_mask, batch_size, qo_len, kv_len)
        if mask.all():
            return None
        # ``broadcast_to`` returns a non-contiguous view; materialize for the
        # kernel, which reads from GPU memory directly.
        return mask.contiguous()

    @torch.compiler.disable
    def _plan_wrapper(
        self,
        key: _WrapperPlanKey,
        flat_mask: torch.Tensor | None,
    ) -> None:
        self._wrapper.plan(
            self._qo_indptr,
            self._kv_indptr,
            key.num_q_heads,
            key.num_kv_heads,
            key.head_dim_qk,
            head_dim_vo=key.head_dim_vo,
            custom_mask=flat_mask,
            causal=key.causal,
            sm_scale=key.softmax_scale,
            q_data_type=key.q_dtype,
            # Only cute-dsl takes V's dtype from run(); the other backends read
            # V as this dtype (see _check_kv_dtypes).
            kv_data_type=key.k_dtype,
            o_data_type=key.o_dtype,
        )

    @torch.compiler.disable
    def _make_indptr(self, batch_size: int, sequence_length: int) -> torch.Tensor:
        return (
            torch.arange(
                batch_size + 1,
                device=self.device,
                dtype=torch.int32,
            )
            * sequence_length
        )

    def _ensure_plan(
        self,
        key: _WrapperPlanKey,
        flat_mask: torch.Tensor | None,
    ) -> None:
        key_changed = key != self._plan_key
        if not key_changed and flat_mask is None:
            return

        if key_changed:
            self._qo_indptr = self._make_indptr(key.batch_size, key.qo_len)
            self._kv_indptr = self._make_indptr(key.batch_size, key.kv_len)

        # A custom mask's contents may change without its shape changing, so
        # copy/re-plan it for every masked invocation.
        self._plan_wrapper(key, flat_mask)
        self._plan_key = key

    def _run_batch_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        custom_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if query.device != self.device or key.device != self.device or value.device != self.device:
            raise ValueError(
                "FLASHINFER_ATTN inputs must remain on the layer initialization "
                f"device {self.device}; got Q={query.device}, K={key.device}, "
                f"V={value.device}"
            )

        batch_size, qo_len, num_q_heads, head_dim_qk = query.shape
        kv_len = key.shape[1]
        num_kv_heads = key.shape[2]
        head_dim_k = key.shape[3]
        head_dim_vo = value.shape[3]

        q = query.reshape(batch_size * qo_len, num_q_heads, head_dim_qk)
        k = key.reshape(batch_size * kv_len, num_kv_heads, head_dim_k)
        v = value.reshape(batch_size * kv_len, num_kv_heads, head_dim_vo)
        self._check_kv_dtypes(self.flashinfer_backend, self.dtype_qk or k.dtype, self.dtype_vo or v.dtype)
        if self.flashinfer_backend == "cute-dsl":
            q, k, v = _dense_tokens(q), _dense_tokens(k), _dense_tokens(v)
        q, q_scale = self._per_tensor_quantize(q, self.dtype_qk or q.dtype)
        k, k_scale = self._per_tensor_quantize(k, self.dtype_qk or k.dtype)
        v, v_scale = self._per_tensor_quantize(v, self.dtype_vo or v.dtype)

        flat_mask = None
        if custom_mask is not None:
            if custom_mask.dim() == 2:
                custom_mask = custom_mask.unsqueeze(0).expand(batch_size, -1, -1)
            flat_mask = custom_mask.contiguous().view(-1)

        self._ensure_plan(
            FlashInferAttentionImpl._WrapperPlanKey(
                batch_size=batch_size,
                qo_len=qo_len,
                kv_len=kv_len,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim_qk,
                head_dim_k=head_dim_k,
                head_dim_vo=head_dim_vo,
                q_dtype=q.dtype,
                k_dtype=k.dtype,
                v_dtype=v.dtype,
                o_dtype=query.dtype,
                causal=self.causal,
                softmax_scale=self.softmax_scale,
                has_custom_mask=flat_mask is not None,
            ),
            flat_mask,
        )
        out = self._run_wrapper(q, k, v, q_scale, k_scale, v_scale)
        out = out.reshape(batch_size, qo_len, num_q_heads, head_dim_vo)
        return out.to(query.dtype) if out.dtype != query.dtype else out

    @torch.compiler.disable
    def _run_wrapper(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q_scale: float,
        k_scale: float,
        v_scale: float,
    ) -> torch.Tensor:
        try:
            return self._wrapper.run(
                query,
                key,
                value,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
            )
        except NotImplementedError as _:
            # Older FlashInfer does not route scales for CuTeDSL backends.
            # Apply some scales manually.
            if q_scale != 1.0 or k_scale != 1.0:
                raise NotImplementedError("FlashInfer/CuTeDSL backend doesn't support quantizing QK into FP8 yet.")
            out = self._wrapper.run(query, key, value)
            if v_scale is not None and v_scale != 1.0:
                out = out * v_scale
            return out

    def _sdpa_for_unsupported_mask(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
        reason: str,
    ) -> torch.Tensor:
        from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

        # Dynamo cannot trace logging calls; skip them inside compiled code so
        # the fallback stays fullgraph-transparent.
        if not torch.compiler.is_compiling():
            logger.warning_once("FLASHINFER_ATTN falling back to SDPA: %s", reason)
        fallback = self._sdpa_fallback
        if fallback is None:
            fallback = SDPAImpl(
                num_heads=query.shape[2],
                head_size=query.shape[3],
                softmax_scale=self.softmax_scale,
                causal=self.causal,
            )
            # Cache only outside compilation: under Dynamo the impl is a
            # closed-over constant and eager-side caching already covers the
            # repeated-call win.
            if not torch.compiler.is_compiling():
                self._sdpa_fallback = fallback
        return fallback.forward_cuda(query, key, value, attn_metadata)

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if not HAS_FLASHINFER:
            raise ImportError(
                "FLASHINFER_ATTN backend requires flashinfer. "
                "Install it or set DIFFUSION_ATTENTION_BACKEND to another backend."
            )

        # Explicit FLASHINFER_ATTN must not silently switch away from the
        # requested kernel. Automatic platform selection (Blackwell cute-dsl)
        # may use SDPA for masks that this FlashInfer variant cannot run.
        #
        # The mask's *contents* (the all-keep elision and the dependent
        # causal/cute-dsl reject-or-fallback decisions) and the wrapper
        # plan/run execute inside the opaque boundary op, preserving the
        # pre-compile eager semantics.
        raw_mask = attn_metadata.attn_mask if attn_metadata is not None else None
        valid_kv_length = attn_metadata.extra.get("valid_kv_length") if attn_metadata is not None else None
        if raw_mask is None and isinstance(valid_kv_length, int) and valid_kv_length < key.shape[1]:
            if valid_kv_length <= 0:
                raise ValueError(f"valid_kv_length must be positive, got {valid_kv_length}")
            key = key[:, :valid_kv_length]
            value = value[:, :valid_kv_length]
        return _flashinfer_attention_op(
            query,
            key,
            value,
            raw_mask,
            self._op_token,
        )
