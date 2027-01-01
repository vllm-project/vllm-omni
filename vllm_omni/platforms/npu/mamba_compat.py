# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend Mamba allocator compatibility, installed before engine construction."""

import os
import sys
from typing import Any


def _accepts_prefill_end(method: Any) -> bool:
    """Whether ``method`` can take vLLM's ``prefill_end`` keyword."""
    if getattr(method, "_omni_accepts_prefill_end", False):
        return True
    import inspect

    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "prefill_end" in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _install_prefill_end_shim(manager_cls: Any) -> bool:
    """Drop ``prefill_end`` only when ``manager_cls`` would reject it.

    Returns whether a wrapper was installed. Current vLLM-Ascend accepts the
    argument and forwards it; wrapping that method would change the block
    count. The v0.30 signature raises on the keyword, so it still needs the shim.
    """
    current = manager_cls.get_num_blocks_to_allocate
    if _accepts_prefill_end(current):
        return False

    def get_num_blocks_to_allocate(self: Any, *args: Any, prefill_end: int = 0, **kwargs: Any) -> int:
        del prefill_end
        return current(self, *args, **kwargs)

    get_num_blocks_to_allocate._omni_accepts_prefill_end = True  # type: ignore[attr-defined]
    manager_cls.get_num_blocks_to_allocate = get_num_blocks_to_allocate  # type: ignore[method-assign]
    return True


def _install_ascend_mamba_prefill_end_compat() -> None:
    """Let an older Ascend mamba allocator accept vLLM's ``prefill_end``.

    vLLM passes ``prefill_end`` into every cache manager. Ascend's override
    before that argument rejects the call, so the first Drama 3 schedule dies
    before any forward. Builds that already accept the argument are left alone.
    Missing imports are optional for compatibility across Ascend versions.
    Other initialization failures intentionally propagate on NPU, rather than
    silently continuing with a potentially broken allocator. Other platforms
    do not invoke this installer.
    """
    try:
        from vllm_ascend.patch.platform.patch_mamba_manager import AscendMambaManager
    except ImportError:
        return
    _install_prefill_end_shim(AscendMambaManager)


_FAST_STATE_IO_BLOCK_SIZE = 8192
_FAST_GDN_STATE_INDEX_ENV = "VLLM_OMNI_NPU_FAST_GDN_STATE_INDEX"


def _fast_gdn_state_index_enabled() -> bool:
    raw = os.environ.get(_FAST_GDN_STATE_INDEX_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _rebind_loaded_gdn_module(gather_fn: Any, scatter_fn: Any) -> None:
    """Rebind ``vllm_ascend.attention.gdn`` only if it is already loaded.

    Eagerly importing ``vllm_ascend.attention.gdn`` pulls in ``fla_npu`` and
    ``flash_linear_attention``, which queries ``triton.backends.ascend``
    ``get_arch`` and initializes CANN/NPU before diffusion callers can import
    ``mindiesd`` to register custom OPP tiling. When ``gdn`` is not loaded yet,
    patching ``state_index`` alone is sufficient because ``gdn`` imports
    ``gather_ssm_states`` / ``scatter_ssm_states_`` from ``state_index`` when a
    GDN model is later loaded.
    """
    gdn_mod: Any = sys.modules.get("vllm_ascend.attention.gdn")
    if gdn_mod is not None:
        gdn_mod.gather_ssm_states = gather_fn
        gdn_mod.scatter_ssm_states_ = scatter_fn


def apply_fast_gdn_state_index_patch() -> bool:
    """Replace vllm-ascend's masked scalar GDN gather/scatter kernels on NPU.

    Upstream ``_gather_ssm_states_kernel`` passes ``mask=mask & has_initial_state``
    with ``other=0.0`` to ``tl.load``. On Triton-Ascend (CANN 9.3 / 910B2) this
    disables contiguous DMA bursts and slows GDN prefill state gather from ~0.3 ms
    to ~11 ms at B=16 and ~46 ms at B=64 across 30 GDN layers. Hoisting the scalar
    ``has_initial_state`` check into a branch around the vector load/store restores
    full DMA bandwidth (~0.22-0.30 ms per layer) with bit-identical results.
    Set ``VLLM_OMNI_NPU_FAST_GDN_STATE_INDEX=0`` to retain the upstream kernels.
    """
    if not _fast_gdn_state_index_enabled():
        return False
    try:
        import math

        import torch
        from vllm.triton_utils import HAS_TRITON, tl, triton
        from vllm_ascend.ops.triton.mamba import state_index
    except ImportError:
        return False

    if not HAS_TRITON:
        return False
    if getattr(state_index, "_omni_fast_state_io_installed", False):
        _rebind_loaded_gdn_module(state_index.gather_ssm_states, state_index.scatter_ssm_states_)
        return True

    orig_gather = state_index.gather_ssm_states
    orig_scatter = state_index.scatter_ssm_states_
    validate_gather = getattr(state_index, "_validate_gather_inputs", None)
    validate_scatter = getattr(state_index, "_validate_scatter_inputs", None)
    if validate_gather is None or validate_scatter is None:
        return False

    @triton.jit
    def _fast_gather_ssm_states_kernel(
        state_ptr,
        indices_ptr,
        has_initial_state_ptr,
        output_ptr,
        stride_state_batch: tl.int64,
        stride_indices,
        stride_has_initial_state,
        row_size: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,  # noqa: N803
    ):
        block_idx = tl.program_id(0)
        batch_idx = tl.program_id(1)
        offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < row_size

        has_init = tl.load(has_initial_state_ptr + batch_idx * stride_has_initial_state)
        if has_init != 0:
            state_idx = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
            values = tl.load(state_ptr + state_idx * stride_state_batch + offsets, mask=mask).to(
                output_ptr.dtype.element_ty
            )
            tl.store(output_ptr + batch_idx * row_size + offsets, values, mask=mask)
        else:
            zeros = tl.zeros((BLOCK_SIZE,), dtype=output_ptr.dtype.element_ty)
            tl.store(output_ptr + batch_idx * row_size + offsets, zeros, mask=mask)

    @triton.jit
    def _fast_scatter_ssm_states_kernel(
        state_ptr,
        indices_ptr,
        source_ptr,
        stride_state_batch: tl.int64,
        stride_indices,
        stride_source_batch: tl.int64,
        row_size: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,  # noqa: N803
    ):
        block_idx = tl.program_id(0)
        batch_idx = tl.program_id(1)
        offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < row_size
        state_idx = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
        values = tl.load(source_ptr + batch_idx * stride_source_batch + offsets, mask=mask).to(
            state_ptr.dtype.element_ty
        )
        tl.store(state_ptr + state_idx * stride_state_batch + offsets, values, mask=mask)

    def _block_size_for(row_size: int) -> int:
        return min(_FAST_STATE_IO_BLOCK_SIZE, max(1024, triton.next_power_of_2(max(row_size, 1))))

    def fast_gather_ssm_states(
        state: torch.Tensor,
        indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        *,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if state.device.type != "npu":
            return orig_gather(state, indices, has_initial_state, output_dtype=output_dtype)
        validate_gather(state, indices, has_initial_state)
        output = torch.empty(
            (indices.numel(), *state.shape[1:]),
            dtype=state.dtype if output_dtype is None else output_dtype,
            device=state.device,
        )
        row_size = math.prod(state.shape[1:])
        if indices.numel() == 0 or row_size == 0:
            return output
        block_size = _block_size_for(row_size)
        grid = (triton.cdiv(row_size, block_size), indices.numel())
        _fast_gather_ssm_states_kernel[grid](
            state,
            indices,
            has_initial_state,
            output,
            state.stride(0),
            indices.stride(0),
            has_initial_state.stride(0),
            row_size=row_size,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
        return output

    def fast_scatter_ssm_states_(
        state: torch.Tensor,
        indices: torch.Tensor,
        source: torch.Tensor,
    ) -> None:
        if state.device.type != "npu":
            return orig_scatter(state, indices, source)
        validate_scatter(state, indices, source)
        row_size = math.prod(state.shape[1:])
        if indices.numel() == 0 or row_size == 0:
            return
        block_size = _block_size_for(row_size)
        grid = (triton.cdiv(row_size, block_size), indices.numel())
        _fast_scatter_ssm_states_kernel[grid](
            state,
            indices,
            source,
            state.stride(0),
            indices.stride(0),
            source.stride(0),
            row_size=row_size,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )

    state_index._omni_orig_gather_ssm_states = orig_gather
    state_index._omni_orig_scatter_ssm_states_ = orig_scatter
    state_index.gather_ssm_states = fast_gather_ssm_states
    state_index.scatter_ssm_states_ = fast_scatter_ssm_states_
    state_index._omni_fast_state_io_installed = True
    _rebind_loaded_gdn_module(fast_gather_ssm_states, fast_scatter_ssm_states_)
    return True
