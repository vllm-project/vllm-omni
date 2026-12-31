# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Optional approximate MAGI-2 attention with a natural-log normalizer."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial, update_wrapper

import torch


def resolve_attention(config, *, deterministic: bool, window: int) -> Callable | None:
    """Only override the learned-sink DiT kernel on an explicit self-attention request."""
    if config is None or config.strategy is not None:
        return None
    spec, _ = config.resolve_with_source("self")
    backend = getattr(spec, "backend", "").upper()
    if backend not in {"SOL_ATTN", "SOL_ATTN2", "SAGE_ATTN"}:
        return None
    if deterministic or window:
        raise ValueError(f"{backend} conflicts with deterministic or windowed MAGI-2 attention")
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_cuda():
        raise ValueError(f"MAGI-2 {backend} requires NVIDIA CUDA")
    capability = current_omni_platform.get_device_capability()
    arch = (capability.major, capability.minor) if capability else None
    if backend == "SOL_ATTN2":
        if arch != (10, 3):
            raise ValueError(f"MAGI-2 SOL_ATTN2 requires SM103a, got {arch}")
        from inspect import signature

        try:
            from sol_attn2 import attention, load
        except ImportError as exc:
            raise ImportError("MAGI-2 SOL_ATTN2 requires sol-attn 0.6.0+ with sol_attn2 support") from exc
        if not callable(attention) or "return_state" not in signature(attention).parameters:
            raise ImportError("MAGI-2 SOL_ATTN2 requires sol_attn2.attention with return_state support")
        load(training=True)
        if spec.sol_attn2_beta is None:
            return sol_attention2
        return update_wrapper(partial(sol_attention2, beta=spec.sol_attn2_beta), sol_attention2)
    if arch not in {(9, 0), (10, 0), (10, 3), (12, 0)}:
        raise ValueError(f"Unsupported MAGI-2 {backend} capability {arch}")
    if backend == "SOL_ATTN":
        from sol_attn import interface

        compiler = {(9, 0): "_compile_sm90", (12, 0): "_compile_sm120"}.get(arch, "_compile_sm100")
        required = (
            "BLOCK_SIZE",
            "_compiled",
            "_to_cute_tensors",
            "_validate_inputs",
            "_validate_cute",
            "_stream",
            compiler,
        )
        if arch != (9, 0):
            required += ("_sink_block_range",)
        if not all(hasattr(interface, name) for name in required):
            raise ImportError("MAGI-2 SOL_ATTN requires the Sol-Attn 0.5.0 CuTe interface")
        return sol_attention
    from sageattention import core, sageattn_qk_int8_pv_fp8_cuda, sageattn_qk_int8_pv_fp8_cuda_sm90

    hopper = arch == (9, 0)
    extension = "SM90" if hopper else "SM89"
    if not getattr(core, f"{extension}_ENABLED", False):
        raise ImportError(f"MAGI-2 SAGE_ATTN requires SageAttention's {extension} QK INT8 / PV FP8 CUDA extension")
    kernel = sageattn_qk_int8_pv_fp8_cuda_sm90 if hopper else sageattn_qk_int8_pv_fp8_cuda

    def sage_attention(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, _video_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, lse = kernel(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            tensor_layout="NHD",
            is_causal=False,
            sm_scale=q.shape[-1] ** -0.5,
            return_lse=True,
            qk_quant_gran="per_warp",
            pv_accum_dtype="fp32+fp32" if hopper else "fp32+fp16",
        )
        return out[0], lse[0]

    return sage_attention


def _exact_blocks(tokens: int, video_rows: int, size: int, device: torch.device) -> torch.Tensor | None:
    """Keep the entire block containing the first non-video token global."""
    if video_rows == tokens:
        return None
    return torch.arange((tokens + size - 1) // size, device=device) >= video_rows // size


def sol_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, video_rows: int, *, tau: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use Sol-Attn 0.5.0's single-split forward to keep the LSE for the learned sink.

    The package's public wrapper discards this output. The underlying CuTe
    kernel expects contiguous BTHD with equal query and KV head counts.
    """

    from sol_attn import interface
    from sol_attn.common import to_cute_tensor
    from sol_attn.preprocess import prepare

    tokens, heads, dim = q.shape
    scale = dim**-0.5
    with torch.accelerator.device_index(q.device.index):
        query = q.contiguous().unsqueeze(0)
        if query.data_ptr() % 16:
            query = query.clone()
        if not 0 <= video_rows <= tokens or heads % k.shape[1]:
            raise ValueError("Invalid MAGI-2 video prefix or GQA group")
        repeat = heads // k.shape[1]
        key = k.repeat_interleave(repeat, dim=1).unsqueeze(0)
        value = v.repeat_interleave(repeat, dim=1).unsqueeze(0)
        mask = _exact_blocks(tokens, video_rows, interface.BLOCK_SIZE, q.device)
        mask_arg = to_cute_tensor(mask.view(torch.uint8), assumed_align=1) if mask is not None else None
        arch = interface._validate_inputs(query, key, value, "diag", exact_block_mask=mask)
        interface._validate_cute(arch, tokens, 1)

        launch_args: tuple
        compile_args: tuple
        if arch == (9, 0):
            compiler = interface._compile_sm90
            launch_args = (0, mask_arg)
            compile_args = (tokens, 1, *launch_args)
        elif arch in ((10, 0), (10, 3), (12, 0)):
            compiler = interface._compile_sm120 if arch == (12, 0) else interface._compile_sm100
            launch_args = (*interface._sink_block_range(tokens, None, 0), mask_arg)
            compile_args = launch_args
        else:
            raise ValueError(f"Unsupported Sol-Attn architecture {arch}")

        summaries = prepare(query, key, value, scale=scale, tau=float(tau), thresh_type="diag")
        out = torch.empty_like(query)
        lse = torch.empty((1, tokens, heads), dtype=torch.float32, device=q.device)
        tensors = [query, key, value, out, *summaries, lse]
        stream = interface._stream(q.device)
        cache_key = (q.device.index, arch, 1, tokens, heads, 1, mask is not None)
        forward = interface._compiled.get(cache_key)
        if forward is None:
            forward, args = compiler(cache_key, tensors, scale, *compile_args, stream)
        else:
            args = interface._to_cute_tensors(tensors)
        forward(*args, scale, *launch_args, stream=stream)
    return out[0], lse[0].T.contiguous()


def sol_attention2(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, video_rows: int, *, beta: float = 0.85
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run full-sequence 4-bit attention with non-target rows in the forced prefix.

    Return the output and approximate log mass in the original order. MAGI-2
    applies its learned sink once, using the provider's base-2 offset and denominator.
    """
    import sol_attn2

    tokens, heads, _ = q.shape
    if not 0 <= video_rows <= tokens or heads % k.shape[1]:
        raise ValueError("Invalid MAGI-2 video prefix or GQA group")
    if not video_rows:
        from ...modeling import _attention_block

        return _attention_block(q, k, v)

    prefix = tokens - video_rows
    if prefix:
        q, k, v = (x.roll(prefix, dims=0) for x in (q, k, v))
    query = q.contiguous()
    if query.data_ptr() % 16:
        query = query.clone()
    repeat = heads // k.shape[1]
    out, state = sol_attn2.attention(
        query.unsqueeze(0),
        k.repeat_interleave(repeat, dim=1).unsqueeze(0),
        v.repeat_interleave(repeat, dim=1).unsqueeze(0),
        beta=beta,
        prefix=prefix,
        return_state=True,
    )
    lse = state.denominator.log().add_(state.basis, alpha=math.log(2))
    if prefix:
        return out[0].roll(-prefix, dims=0), lse.roll(-prefix, dims=1)
    return out[0], lse
