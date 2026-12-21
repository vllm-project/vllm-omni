# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Subgraph-boundary custom ops for MAGI-2 whole-block MagiCompiler tracing."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn

from .attention import VarlenHandler

if TYPE_CHECKING:
    from .modeling_magi2 import Magi2TransformerLayer

ATTEND_BOUNDARY_OP = "magi2_compile::attend_boundary"
MOE_BOUNDARY_OP = "magi2_compile::moe_boundary"
MOE_RESIDENT_BOUNDARY_OP = "magi2_compile::moe_resident_boundary"
MAGI2_SPLITTING_OPS: tuple[str, ...] = (ATTEND_BOUNDARY_OP, MOE_BOUNDARY_OP, MOE_RESIDENT_BOUNDARY_OP)


class _BlockExecutionContext(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.varlen_handler: VarlenHandler | None = None
        self.host_varlen_handler: VarlenHandler | None = None
        self.cp_split_sizes: list[int] | None = None


_BLOCK_EXEC_CTX = _BlockExecutionContext()


def _build_host_varlen_handler(varlen_handler: VarlenHandler) -> VarlenHandler:
    cu_q = varlen_handler.cu_seqlens_q
    cu_k = varlen_handler.cu_seqlens_k
    max_q = varlen_handler.max_seqlen_q
    max_k = varlen_handler.max_seqlen_k
    if cu_q is not None and cu_q.device.type != "cpu":
        cu_q = cu_q.detach().cpu()
    if cu_k is not None and cu_k.device.type != "cpu":
        cu_k = cu_q if cu_k is varlen_handler.cu_seqlens_q else cu_k.detach().cpu()
    if max_q is None and cu_q is not None:
        max_q = int(torch.diff(cu_q).max().item()) if cu_q.numel() > 1 else 0
    if max_k is None and cu_k is not None:
        max_k = int(torch.diff(cu_k).max().item()) if cu_k.numel() > 1 else 0
    return VarlenHandler(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k)


def _is_accelerator_stream_capturing(device: torch.device) -> bool:
    if device.type == "cuda" and torch.cuda.is_available():
        return bool(torch.cuda.is_current_stream_capturing())
    if device.type == "musa" and hasattr(torch, "musa") and torch.musa.is_available():
        fn = getattr(torch.musa, "is_current_stream_capturing", None)
        if callable(fn):
            return bool(fn())
    return False


@contextmanager
def bind_block_exec_context(varlen_handler: VarlenHandler, cp_split_sizes: list[int] | torch.Tensor):
    """Bind per-call varlen and CP split metadata outside Dynamo's traced arguments."""

    prev_varlen = _BLOCK_EXEC_CTX.varlen_handler
    prev_host_varlen = _BLOCK_EXEC_CTX.host_varlen_handler
    prev_splits = _BLOCK_EXEC_CTX.cp_split_sizes
    if isinstance(cp_split_sizes, torch.Tensor):
        resolved_splits = [int(v) for v in cp_split_sizes.detach().cpu().tolist()]
    else:
        resolved_splits = cp_split_sizes
    _BLOCK_EXEC_CTX.varlen_handler = varlen_handler
    _BLOCK_EXEC_CTX.host_varlen_handler = _build_host_varlen_handler(varlen_handler)
    _BLOCK_EXEC_CTX.cp_split_sizes = resolved_splits
    try:
        yield
    finally:
        _BLOCK_EXEC_CTX.varlen_handler = prev_varlen
        _BLOCK_EXEC_CTX.host_varlen_handler = prev_host_varlen
        _BLOCK_EXEC_CTX.cp_split_sizes = prev_splits


def _make_weak_callable(fn: Callable[..., torch.Tensor]) -> Callable[[], Callable[..., torch.Tensor] | None]:
    if hasattr(fn, "__self__") and hasattr(fn, "__func__") and getattr(fn, "__self__") is not None:
        return weakref.WeakMethod(fn)  # type: ignore[arg-type,return-value]
    return lambda _fn=fn: _fn


@dataclass
class _AttnBoundaryEntry:
    attn_ref: weakref.ReferenceType[nn.Module]
    orig_attend_ref: Callable[
        [],
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor, VarlenHandler, list[int] | torch.Tensor], torch.Tensor]
        | None,
    ]


@dataclass
class _MoeBoundaryEntry:
    moe_ref: weakref.ReferenceType[nn.Module]
    orig_forward_ref: Callable[[], Callable[[torch.Tensor, list[int]], torch.Tensor] | None]
    slots: tuple[tuple[weakref.ReferenceType[nn.Module], str, bool], ...]


_BOUNDARY_LOCK = threading.Lock()
_NEXT_BOUNDARY_ID = 0
_ATTN_BOUNDARY_REGISTRY: dict[int, _AttnBoundaryEntry] = {}
_MOE_BOUNDARY_REGISTRY: dict[int, _MoeBoundaryEntry] = {}
_CUSTOM_OPS_REGISTERED = False


def _allocate_boundary_id() -> int:
    global _NEXT_BOUNDARY_ID
    with _BOUNDARY_LOCK:
        _NEXT_BOUNDARY_ID += 1
        return _NEXT_BOUNDARY_ID


def _run_attend_boundary_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    attn_id: int,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int = -1,
    max_seqlen_k: int = -1,
) -> torch.Tensor:
    entry = _ATTN_BOUNDARY_REGISTRY.get(attn_id)
    attn_mod = None if entry is None else entry.attn_ref()
    orig_attend = None if entry is None else entry.orig_attend_ref()
    if entry is None or attn_mod is None or orig_attend is None:
        raise RuntimeError(f"Invalid or expired MAGI-2 attention boundary id={attn_id}")
    ctx_varlen, cp_splits = _BLOCK_EXEC_CTX.varlen_handler, _BLOCK_EXEC_CTX.cp_split_sizes
    if cp_splits is None:
        raise RuntimeError("MAGI-2 block execution context is not bound for attend_boundary")
    if cu_seqlens_q is not None and cu_seqlens_k is not None:
        resolved_max_q = (
            max_seqlen_q if max_seqlen_q >= 0 else (None if ctx_varlen is None else ctx_varlen.max_seqlen_q)
        )
        resolved_max_k = (
            max_seqlen_k if max_seqlen_k >= 0 else (None if ctx_varlen is None else ctx_varlen.max_seqlen_k)
        )
        varlen: VarlenHandler | None = VarlenHandler(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=resolved_max_q,
            max_seqlen_k=resolved_max_k,
        )
    else:
        varlen = ctx_varlen
    if varlen is None:
        raise RuntimeError("MAGI-2 block execution context is not bound for attend_boundary")
    if _is_accelerator_stream_capturing(q.device) and _BLOCK_EXEC_CTX.host_varlen_handler is not None:
        host_varlen = _BLOCK_EXEC_CTX.host_varlen_handler
        max_q = varlen.max_seqlen_q if varlen.max_seqlen_q is not None else host_varlen.max_seqlen_q
        if q.device.type == "musa" and (max_q is None or max_q < 32):
            varlen = host_varlen
        elif varlen.max_seqlen_q is None or varlen.max_seqlen_k is None:
            varlen = VarlenHandler(
                cu_seqlens_q=varlen.cu_seqlens_q,
                cu_seqlens_k=varlen.cu_seqlens_k,
                max_seqlen_q=host_varlen.max_seqlen_q,
                max_seqlen_k=host_varlen.max_seqlen_k,
            )
    orig_sinks = attn_mod._parameters.get("sinks")
    swapped = orig_sinks is not sinks
    if swapped:
        attn_mod._parameters["sinks"] = sinks  # type: ignore[assignment]
    try:
        return orig_attend(q, k, v, varlen, cp_splits)
    finally:
        if swapped:
            attn_mod._parameters["sinks"] = orig_sinks


def _clear_derived_moe_caches(moe_mod: nn.Module) -> None:
    if hasattr(moe_mod, "_bf16_packed_w13"):
        moe_mod._bf16_packed_w13 = None  # type: ignore[attr-defined]
        moe_mod._bf16_packed_w13_key = None  # type: ignore[attr-defined]
    if hasattr(moe_mod, "_owned_w13"):
        moe_mod._owned_w13 = None  # type: ignore[attr-defined]
        moe_mod._owns_fused_layout = False  # type: ignore[attr-defined]


def _run_moe_boundary_impl(routed: torch.Tensor, tensors: list[torch.Tensor], moe_id: int) -> torch.Tensor:
    entry = _MOE_BOUNDARY_REGISTRY.get(moe_id)
    moe_mod = None if entry is None else entry.moe_ref()
    orig_forward = None if entry is None else entry.orig_forward_ref()
    if entry is None or moe_mod is None or orig_forward is None:
        raise RuntimeError(f"Invalid or expired MAGI-2 MoE boundary id={moe_id}")
    cp_splits = _BLOCK_EXEC_CTX.cp_split_sizes
    if cp_splits is None:
        raise RuntimeError("MAGI-2 block execution context is not bound for moe_boundary")
    if len(tensors) != len(entry.slots):
        raise RuntimeError(f"MAGI-2 MoE boundary expected {len(entry.slots)} tensors, got {len(tensors)}")

    saved: list[tuple[nn.Module, str, bool, torch.Tensor | None]] = []
    swapped_from_cpu = False
    try:
        for tensor, (owner_ref, attr_name, is_param) in zip(tensors, entry.slots, strict=True):
            owner = owner_ref()
            if owner is None:
                raise RuntimeError("Expired submodule in MAGI-2 MoE boundary")
            table = owner._parameters if is_param else owner._buffers
            orig_val = table.get(attr_name)
            if orig_val is not tensor:
                if isinstance(orig_val, torch.Tensor) and orig_val.device.type == "cpu":
                    swapped_from_cpu = True
                saved.append((owner, attr_name, is_param, orig_val))
                table[attr_name] = tensor  # type: ignore[assignment]
        return orig_forward(routed, cp_splits).contiguous()
    finally:
        for owner, attr_name, is_param, orig_val in reversed(saved):
            (owner._parameters if is_param else owner._buffers)[attr_name] = orig_val  # type: ignore[assignment]
        if swapped_from_cpu:
            _clear_derived_moe_caches(moe_mod)


def _run_moe_resident_boundary_impl(routed: torch.Tensor, moe_id: int) -> torch.Tensor:
    entry = _MOE_BOUNDARY_REGISTRY.get(moe_id)
    orig_forward = None if entry is None else entry.orig_forward_ref()
    if entry is None or entry.moe_ref() is None or orig_forward is None:
        raise RuntimeError(f"Invalid or expired MAGI-2 MoE boundary id={moe_id}")
    cp_splits = _BLOCK_EXEC_CTX.cp_split_sizes
    if cp_splits is None:
        raise RuntimeError("MAGI-2 block execution context is not bound for moe_resident_boundary")
    return orig_forward(routed, cp_splits).contiguous()


def ensure_boundary_custom_ops_registered() -> None:
    """Idempotently register attention and MoE subgraph-boundary custom ops."""

    global _CUSTOM_OPS_REGISTERED
    with _BOUNDARY_LOCK:
        if not _CUSTOM_OPS_REGISTERED:

            @torch.library.custom_op(ATTEND_BOUNDARY_OP, mutates_args=())
            def attend_boundary(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                sinks: torch.Tensor,
                attn_id: int,
                cu_seqlens_q: torch.Tensor | None = None,
                cu_seqlens_k: torch.Tensor | None = None,
                max_seqlen_q: int = -1,
                max_seqlen_k: int = -1,
            ) -> torch.Tensor:
                return _run_attend_boundary_impl(
                    q, k, v, sinks, attn_id, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
                )

            @attend_boundary.register_fake
            def _attend_fake(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                sinks: torch.Tensor,
                attn_id: int,
                cu_seqlens_q: torch.Tensor | None = None,
                cu_seqlens_k: torch.Tensor | None = None,
                max_seqlen_q: int = -1,
                max_seqlen_k: int = -1,
            ) -> torch.Tensor:
                del k, v, sinks, attn_id, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
                if q.ndim == 4:
                    return torch.empty(
                        (q.shape[1], q.shape[0], q.shape[2], q.shape[3]),
                        dtype=q.dtype,
                        device=q.device,
                    ).permute(1, 0, 2, 3)
                return torch.empty_like(q, memory_format=torch.contiguous_format)

            @torch.library.custom_op(MOE_BOUNDARY_OP, mutates_args=())
            def moe_boundary(routed: torch.Tensor, tensors: list[torch.Tensor], moe_id: int) -> torch.Tensor:
                return _run_moe_boundary_impl(routed, tensors, moe_id)

            @moe_boundary.register_fake
            def _moe_fake(routed: torch.Tensor, tensors: list[torch.Tensor], moe_id: int) -> torch.Tensor:
                del tensors, moe_id
                return torch.empty_like(routed, memory_format=torch.contiguous_format)

            @torch.library.custom_op(MOE_RESIDENT_BOUNDARY_OP, mutates_args=())
            def moe_resident_boundary(routed: torch.Tensor, moe_id: int) -> torch.Tensor:
                return _run_moe_resident_boundary_impl(routed, moe_id)

            @moe_resident_boundary.register_fake
            def _moe_resident_fake(routed: torch.Tensor, moe_id: int) -> torch.Tensor:
                del moe_id
                return torch.empty_like(routed, memory_format=torch.contiguous_format)

            _CUSTOM_OPS_REGISTERED = True

    with suppress(ImportError, ModuleNotFoundError):
        from magi_compiler.config import get_compile_config  # noqa: PLC0415

        global_cfg = get_compile_config()
        for op_name in MAGI2_SPLITTING_OPS:
            if op_name not in global_cfg.splitting_ops:
                global_cfg.splitting_ops.append(op_name)


class LightweightModalityDispatcher:
    """View-only modality dispatcher safe to construct inside Dynamo-traced blocks."""

    def __init__(
        self,
        permute_mapping: torch.Tensor,
        inv_permute_mapping: torch.Tensor,
        group_size_cpu: list[int],
        num_modalities: int,
        group_size: torch.Tensor | None = None,
        permuted_modality_mapping: torch.Tensor | None = None,
    ) -> None:
        self.permute_mapping = permute_mapping
        self.inv_permute_mapping = inv_permute_mapping
        self.group_size_cpu = group_size_cpu
        self.num_modalities = num_modalities
        self.group_size = group_size
        self.permuted_modality_mapping = permuted_modality_mapping

    def dispatch(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(tensor, self.group_size_cpu, dim=0))

    @staticmethod
    def undispatch(*groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(groups, dim=0)

    def permute(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.permute_mapping)

    def inverse_permute(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.inv_permute_mapping)


def install_layer_boundary_ops(layer: Magi2TransformerLayer, *, pass_moe_weights: bool = True) -> None:
    """Replace ``attend`` and ``moe_mlp.forward`` on *layer* with splitting custom-op boundaries."""

    ensure_boundary_custom_ops_registered()
    attn_mod = layer.attention
    if not getattr(attn_mod, "_magi2_boundary_installed", False):
        attn_id = _allocate_boundary_id()
        orig_attend = attn_mod.attend
        orig_attend_ref = _make_weak_callable(orig_attend)
        attn_mod_ref = weakref.ref(attn_mod, lambda _ref, _id=attn_id: _ATTN_BOUNDARY_REGISTRY.pop(_id, None))
        with _BOUNDARY_LOCK:
            _ATTN_BOUNDARY_REGISTRY[attn_id] = _AttnBoundaryEntry(attn_mod_ref, orig_attend_ref)

        def _wrapped_attend(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            varlen_handler: VarlenHandler | None,
            cp_split_sizes: list[int] | torch.Tensor,
            _attn_ref: weakref.ReferenceType[nn.Module] = attn_mod_ref,
            _attn_id: int = attn_id,
            _orig_ref: Callable[
                [],
                Callable[
                    [torch.Tensor, torch.Tensor, torch.Tensor, VarlenHandler, list[int] | torch.Tensor], torch.Tensor
                ]
                | None,
            ] = orig_attend_ref,
        ) -> torch.Tensor:
            attn_owner = _attn_ref()
            if attn_owner is None:
                raise RuntimeError(f"Expired MAGI-2 attention boundary id={_attn_id}")
            if _BLOCK_EXEC_CTX.varlen_handler is None:
                orig_fn = _orig_ref()
                if orig_fn is None:
                    raise RuntimeError(f"Expired MAGI-2 attention boundary id={_attn_id}")
                assert varlen_handler is not None
                return orig_fn(q, k, v, varlen_handler, cp_split_sizes)
            sinks = cast(torch.Tensor, attn_owner.sinks)
            if (
                varlen_handler is not None
                and varlen_handler.cu_seqlens_q is not None
                and varlen_handler.cu_seqlens_k is not None
            ):
                max_q = -1 if varlen_handler.max_seqlen_q is None else int(varlen_handler.max_seqlen_q)
                max_k = -1 if varlen_handler.max_seqlen_k is None else int(varlen_handler.max_seqlen_k)
                return torch.ops.magi2_compile.attend_boundary(
                    q,
                    k,
                    v,
                    sinks,
                    _attn_id,
                    varlen_handler.cu_seqlens_q,
                    varlen_handler.cu_seqlens_k,
                    max_q,
                    max_k,
                )
            return torch.ops.magi2_compile.attend_boundary(q, k, v, sinks, _attn_id)

        attn_mod.attend = _wrapped_attend  # type: ignore[method-assign]
        attn_mod._magi2_boundary_installed = True  # type: ignore[attr-defined]

    mlp_mod = layer.mlp
    moe_mod = getattr(mlp_mod, "moe_mlp", None)
    if isinstance(moe_mod, nn.Module) and not getattr(moe_mod, "_magi2_boundary_installed", False):
        moe_id = _allocate_boundary_id()
        orig_moe_forward = moe_mod.forward
        orig_moe_forward_ref = _make_weak_callable(orig_moe_forward)
        moe_mod_ref = weakref.ref(moe_mod, lambda _ref, _id=moe_id: _MOE_BOUNDARY_REGISTRY.pop(_id, None))
        slots: list[tuple[weakref.ReferenceType[nn.Module], str, bool]] = []
        for _, submod in moe_mod.named_modules():
            for p_name, param in submod._parameters.items():
                if param is not None:
                    slots.append((weakref.ref(submod), p_name, True))
            for b_name, buf in submod._buffers.items():
                if buf is not None:
                    slots.append((weakref.ref(submod), b_name, False))
        slot_tuple = tuple(slots)
        with _BOUNDARY_LOCK:
            _MOE_BOUNDARY_REGISTRY[moe_id] = _MoeBoundaryEntry(moe_mod_ref, orig_moe_forward_ref, slot_tuple)

        def _wrapped_moe_forward(
            routed: torch.Tensor,
            _slots: tuple[tuple[weakref.ReferenceType[nn.Module], str, bool], ...] = slot_tuple,
            _moe_id: int = moe_id,
            _orig_ref: Callable[[], Callable[[torch.Tensor], torch.Tensor] | None] = orig_moe_forward_ref,
            _pass_weights: bool = pass_moe_weights,
        ) -> torch.Tensor:
            if _BLOCK_EXEC_CTX.cp_split_sizes is None:
                orig_fn = _orig_ref()
                if orig_fn is None:
                    raise RuntimeError(f"Expired MAGI-2 MoE boundary id={_moe_id}")
                return orig_fn(routed)
            if not _pass_weights:
                return torch.ops.magi2_compile.moe_resident_boundary(routed, _moe_id)
            current_tensors: list[torch.Tensor] = []
            for owner_ref, attr_name, is_param in _slots:
                owner = owner_ref()
                if owner is None:
                    raise RuntimeError("Expired submodule in MAGI-2 MoE wrapper")
                tensor = (owner._parameters if is_param else owner._buffers)[attr_name]
                if tensor is None:
                    raise RuntimeError(f"Expected materialized tensor at {attr_name!r}")
                current_tensors.append(tensor)
            return torch.ops.magi2_compile.moe_boundary(routed, current_tensors, _moe_id)

        moe_mod.forward = _wrapped_moe_forward  # type: ignore[method-assign]
        moe_mod._magi2_boundary_installed = True  # type: ignore[attr-defined]


__all__ = [
    "ATTEND_BOUNDARY_OP",
    "MAGI2_SPLITTING_OPS",
    "MOE_BOUNDARY_OP",
    "MOE_RESIDENT_BOUNDARY_OP",
    "LightweightModalityDispatcher",
    "bind_block_exec_context",
    "ensure_boundary_custom_ops_registered",
    "install_layer_boundary_ops",
]
