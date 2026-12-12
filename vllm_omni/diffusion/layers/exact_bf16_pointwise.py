# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""BF16 pointwise fusion preserving eager intermediate rounding."""

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton

logger = init_logger(__name__)

_ROPE_FMA_MODE_CACHE: dict[int, tuple[bool, bool] | None] = {}


def eligible(*values: torch.Tensor) -> bool:
    first = values[0]
    return (
        HAS_TRITON
        and torch.version.hip is None
        and first.device.type == "cuda"
        and first.dtype == torch.bfloat16
        and first.numel() > 0
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and all(
            t.shape == first.shape and t.is_contiguous() and t.dtype == first.dtype and t.device == first.device
            for t in values
        )
    )


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.get_device_module(device).current_device()


def _eager_complex64_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * freqs.unsqueeze(0).unsqueeze(2)).flatten(3).to(x.dtype)


def _is_cuda_graph_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    device_module = torch.get_device_module(device)
    return device_module.is_available() and device_module.is_current_stream_capturing()


def _probe_exact_rope_mode(device: torch.device) -> tuple[bool, bool] | None:
    """Probe ATen's CUDA complex64 multiply FMA contraction order on ``device``.

    CUDA architectures and toolchains can contract different products into FMA
    when multiplying complex64 values (e.g. ``fma(a, d, b * c)`` on SM89/SM90
    vs ``fma(b, c, a * d)`` on SM100/SM103/SM120). Testing the four
    ``(FUSE_REAL_COS, FUSE_REAL_SIN)`` orderings once per device against live
    ATen ``torch.view_as_complex`` multiplication selects the bit-exact order
    automatically and fails closed if none matches.
    """
    if not HAS_TRITON or device.type != "cuda" or torch.version.hip is not None:
        return None
    device_module = torch.get_device_module(device)
    if not device_module.is_available() or torch.compiler.is_compiling() or _is_cuda_graph_capturing(device):
        return None

    with torch.no_grad(), device_module.device(device):
        gen = torch.Generator(device=device).manual_seed(0)
        x_cont = torch.randn(1, 64, 4, 128, generator=gen, device=device, dtype=torch.bfloat16)
        x_packed = torch.randn(1, 64, 3, 4, 128, generator=gen, device=device, dtype=torch.bfloat16)[:, :, 0]
        angles = torch.randn(64, 64, generator=gen, device=device, dtype=torch.float32)
        freqs = torch.complex(angles.cos(), angles.sin())
        real_freqs = torch.view_as_real(freqs)
        cases = [(x_cont, _eager_complex64_rope(x_cont, freqs)), (x_packed, _eager_complex64_rope(x_packed, freqs))]
        output = torch.empty(x_cont.shape, device=device, dtype=x_cont.dtype)
        elements = x_cont.numel() // 2
        grid = (triton.cdiv(elements, 256),)

        matches: list[tuple[bool, bool]] = []
        for fuse_real_cos in (True, False):
            for fuse_real_sin in (True, False):
                matched_all = True
                for x_case, ref_case in cases:
                    _rope_kernel[grid](
                        x_case,
                        real_freqs,
                        output,
                        elements,
                        x_case.shape[2],
                        x_case.shape[1],
                        *x_case.stride()[:3],
                        *real_freqs.stride()[:2],
                        fuse_real_cos=fuse_real_cos,
                        fuse_real_sin=fuse_real_sin,
                        block_size=256,
                        enable_fp_fusion=False,
                    )
                    if not torch.equal(output.view(torch.int16), ref_case.view(torch.int16)):
                        matched_all = False
                        break
                if matched_all:
                    matches.append((fuse_real_cos, fuse_real_sin))

        if len(matches) > 1:
            x2 = torch.randn(1, 512, 8, 128, generator=gen, device=device, dtype=torch.bfloat16)
            angles2 = torch.randn(512, 64, generator=gen, device=device, dtype=torch.float32)
            freqs2 = torch.complex(angles2.cos(), angles2.sin())
            reference2 = _eager_complex64_rope(x2, freqs2)
            real_freqs2 = torch.view_as_real(freqs2)
            output2 = torch.empty_like(x2)
            elements2 = x2.numel() // 2
            grid2 = (triton.cdiv(elements2, 256),)
            refined: list[tuple[bool, bool]] = []
            for fuse_real_cos, fuse_real_sin in matches:
                _rope_kernel[grid2](
                    x2,
                    real_freqs2,
                    output2,
                    elements2,
                    x2.shape[2],
                    x2.shape[1],
                    *x2.stride()[:3],
                    *real_freqs2.stride()[:2],
                    fuse_real_cos=fuse_real_cos,
                    fuse_real_sin=fuse_real_sin,
                    block_size=256,
                    enable_fp_fusion=False,
                )
                if torch.equal(output2.view(torch.int16), reference2.view(torch.int16)):
                    refined.append((fuse_real_cos, fuse_real_sin))
            matches = refined

        return matches[0] if matches else None


def resolve_exact_rope_mode(device: torch.device) -> tuple[bool, bool] | None:
    """Return the cached bit-exact ``(FUSE_REAL_COS, FUSE_REAL_SIN)`` mode for ``device``."""
    if not HAS_TRITON or device.type != "cuda" or torch.version.hip is not None:
        return None
    dev_idx = _device_index(device)
    if dev_idx in _ROPE_FMA_MODE_CACHE:
        return _ROPE_FMA_MODE_CACHE[dev_idx]
    if torch.compiler.is_compiling() or _is_cuda_graph_capturing(device):
        return None
    try:
        mode = _probe_exact_rope_mode(device)
    except Exception as exc:
        logger.warning_once(
            "Exact BF16 RoPE probe failed on %s (%s: %s); falling back to ATen.",
            str(device),
            type(exc).__name__,
            str(exc),
        )
        return None
    _ROPE_FMA_MODE_CACHE[dev_idx] = mode
    return mode


def supports_exact_rope(device: torch.device) -> bool:
    """Qualify the complex-multiply arithmetic on the input tensor's device."""
    return resolve_exact_rope_mode(device) is not None


if HAS_TRITON:

    @triton.jit
    def _residual_kernel(
        input_ptr,
        update_ptr,
        gate_ptr,
        output_ptr,
        elements,
        block_size: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
        mask = index < elements
        x = tl.load(input_ptr + index, mask, 0).to(tl.float32)
        y = tl.load(update_ptr + index, mask, 0).to(tl.float32)
        gate = tl.load(gate_ptr + index, mask, 0).to(tl.float32)
        product = (gate * y).to(tl.bfloat16).to(tl.float32)
        tl.store(output_ptr + index, (x + product).to(tl.bfloat16), mask)


if HAS_TRITON:

    @triton.jit
    def _silu_mul_kernel(
        gate_ptr,
        up_ptr,
        output_ptr,
        elements,
        block_size: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
        mask = index < elements
        gate = tl.load(gate_ptr + index, mask, 0).to(tl.float32)
        up = tl.load(up_ptr + index, mask, 0).to(tl.float32)
        activated = tl.div_rn(gate, 1.0 + tldevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
        tl.store(output_ptr + index, (activated * up).to(tl.bfloat16), mask)


def residual(
    hidden: torch.Tensor, update: torch.Tensor, gate: torch.Tensor, *, _validated: bool = False
) -> torch.Tensor:
    # Inductor cannot inline these user kernels, even when the caller
    # validated the inputs outside a compiled region.
    if torch.compiler.is_compiling() or (not _validated and not eligible(hidden, update, gate)):
        return hidden + gate * update
    output = torch.empty_like(hidden)
    with torch.get_device_module(hidden.device).device(hidden.device):
        _residual_kernel[(triton.cdiv(hidden.numel(), 1024),)](
            hidden, update, gate, output, hidden.numel(), 1024, enable_fp_fusion=False
        )
    return output


def silu_mul(gate: torch.Tensor, up: torch.Tensor, *, _validated: bool = False) -> torch.Tensor:
    if torch.compiler.is_compiling() or (not _validated and not eligible(gate, up)):
        return torch.nn.functional.silu(gate) * up
    output = torch.empty_like(gate)
    with torch.get_device_module(gate.device).device(gate.device):
        _silu_mul_kernel[(triton.cdiv(gate.numel(), 1024),)](
            gate, up, output, gate.numel(), 1024, enable_fp_fusion=False
        )
    return output


if HAS_TRITON:

    @triton.jit
    def _rope_kernel(
        input_ptr,
        freq_ptr,
        output_ptr,
        elements,
        heads,
        sequence,
        x_stride0,
        x_stride1,
        x_stride2,
        freq_stride0,
        freq_stride1,
        fuse_real_cos: tl.constexpr,
        fuse_real_sin: tl.constexpr,
        block_size: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size).to(tl.int64)
        mask = index < elements
        pair = index % 64
        head = (index // 64) % heads
        token = (index // (64 * heads)) % sequence
        batch = index // (64 * heads * sequence)
        base = batch * x_stride0 + token * x_stride1 + head * x_stride2 + pair * 2
        real = tl.load(input_ptr + base, mask, 0).to(tl.float32)
        imag = tl.load(input_ptr + base + 1, mask, 0).to(tl.float32)
        freq_offset = token * freq_stride0 + pair * freq_stride1
        cosine = tl.load(freq_ptr + freq_offset, mask, 0)
        sine = tl.load(freq_ptr + freq_offset + 1, mask, 0)
        if fuse_real_cos:
            rotated_real = tl.fma(real, cosine, -imag * sine)
        else:
            rotated_real = tl.fma(-imag, sine, real * cosine)
        if fuse_real_sin:
            rotated_imag = tl.fma(real, sine, imag * cosine)
        else:
            rotated_imag = tl.fma(imag, cosine, real * sine)
        tl.store(output_ptr + index * 2, rotated_real.to(tl.bfloat16), mask)
        tl.store(output_ptr + index * 2 + 1, rotated_imag.to(tl.bfloat16), mask)


def rotary(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor | None:
    if (
        not HAS_TRITON
        or torch.version.hip is not None
        or x.device.type != "cuda"
        or x.dtype != torch.bfloat16
        or x.ndim != 4
        or x.shape[-1] != 128
        or x.stride(-1) != 1
        or freqs.dtype != torch.complex64
        or freqs.device != x.device
        or freqs.shape != (x.shape[1], 64)
        or torch.is_grad_enabled()
        or x.numel() == 0
        or torch.compiler.is_compiling()
    ):
        return None
    mode = resolve_exact_rope_mode(x.device)
    if mode is None:
        return None
    fuse_real_cos, fuse_real_sin = mode
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    real_freqs = torch.view_as_real(freqs)
    elements = x.numel() // 2
    with torch.get_device_module(x.device).device(x.device):
        _rope_kernel[(triton.cdiv(elements, 256),)](
            x,
            real_freqs,
            output,
            elements,
            x.shape[2],
            x.shape[1],
            *x.stride()[:3],
            *real_freqs.stride()[:2],
            fuse_real_cos=fuse_real_cos,
            fuse_real_sin=fuse_real_sin,
            block_size=256,
            enable_fp_fusion=False,
        )
    return output
