# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o CUDA HiFT: float16 conv stack, channels-last residual conv2d.

The residual convs read channels-last weights as height-1 conv2d, Snake runs a
channel-contiguous Triton kernel, and everything else (f0, source, STFT/ISTFT,
exp/sin epilogue) keeps the checkpoint dtype. Submodules are replaced -- never
methods or hooks -- and ``enable`` declines anything but a real non-causal,
folded, float32 HiFTGenerator on CUDA outside training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.weight_norm import WeightNorm
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.model_executor.models.cosyvoice3.code2wav_core.hifigan import HiFTGenerator

logger = init_logger(__name__)
_MAX_BLOCK = 4096  # elements per program; the row tile shrinks with the width

if HAS_TRITON:

    @triton.jit
    def _snake_kernel(x_ptr, ea_ptr, ib_ptr, out_ptr, rows, cols, block_c: tl.constexpr, block_r: tl.constexpr):
        """One tile of ``block_r`` rows of ``block_c`` channels, C innermost."""
        row = tl.program_id(0) * block_r + tl.arange(0, block_r)
        col = tl.arange(0, block_c)
        valid = (row < rows)[:, None] & (col < cols)[None, :]
        offset = row[:, None].to(tl.int64) * cols + col[None, :]
        x = tl.load(x_ptr + offset, mask=valid, other=0.0)
        ea = tl.load(ea_ptr + col, mask=col < cols, other=1.0)
        ib = tl.load(ib_ptr + col, mask=col < cols, other=0.0)
        sine = tl.sin(x.to(tl.float32) * ea[None, :])
        tl.store(out_ptr + offset, x + (ib[None, :] * sine * sine).to(x.dtype), mask=valid)


# None on a host without Triton; a failed launch latches it back to None.
_KERNEL = _snake_kernel if HAS_TRITON else None


def _channel_inner(x: torch.Tensor) -> bool:
    """Whether ``(B, C, T)`` is stored with ``C`` innermost, i.e. dense BTC."""
    _, channels, length = x.shape
    return x.stride() == (channels * length, 1, channels)


def _dense(x: torch.Tensor) -> torch.Tensor:
    """``x`` as dense BTC, the layout a channels-last conv2d reads in place."""
    return x if _channel_inner(x) else x.transpose(1, 2).contiguous().transpose(1, 2)


class _Snake(nn.Module):
    """A ResBlock activation on a channel-inner buffer.

    ``alpha`` stays the original parameter; both factors stay float32 because
    ``1/alpha`` overflows float16 for the alphas a HiFi-GAN voice carries.
    """

    def __init__(self, snake: nn.Module):
        super().__init__()
        self.alpha = snake.alpha
        exponent = torch.exp(snake.alpha.detach().float()) if snake.alpha_logscale else snake.alpha.detach().float()
        self.register_buffer("exp_alpha", exponent.contiguous(), persistent=False)
        self.register_buffer("inv_alpha", (1.0 / (exponent + snake.no_div_by_zero)).contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global _KERNEL
        x = _dense(x)
        kernel = _KERNEL if x.is_cuda and not torch.is_grad_enabled() else None
        if kernel is not None:
            batch, channels, length = x.shape
            rows, block_c = batch * length, 1 << max(channels - 1, 0).bit_length()
            block_r = max(1, _MAX_BLOCK // block_c)
            out = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
            try:
                kernel[((rows + block_r - 1) // block_r,)](
                    x, self.exp_alpha, self.inv_alpha, out, rows, channels, block_c=block_c, block_r=block_r
                )
            except Exception:
                if torch.cuda.is_current_stream_capturing():
                    raise
                logger.warning("HiFT Snake Triton kernel failed; using eager", exc_info=True)
                _KERNEL = None
            else:
                return out
        ea, ib = self.exp_alpha.view(1, -1, 1), self.inv_alpha.view(1, -1, 1)
        return x + (ib * torch.sin(x.float() * ea).pow(2)).to(x.dtype)


class _Conv(nn.Module):
    """A folded Conv1d as a height-1 conv2d over a channels-last float16 weight.

    ``groups`` and ``dilation`` follow the source layer, and ``out_dtype`` also
    restores row-major order, so conv_post hands the checkpoint dtype back to
    the exp/sin epilogue and the ISTFT.
    """

    def __init__(self, conv: nn.Conv1d, out_dtype: torch.dtype | None = None):
        super().__init__()
        self.in_channels, self.out_channels = conv.in_channels, conv.out_channels  # graphs.py reads these
        self.stride, self.padding, self.dilation = conv.stride[0], conv.padding[0], conv.dilation[0]
        self.groups = conv.groups
        weight = conv.weight.detach().unsqueeze(2).contiguous(memory_format=torch.channels_last)
        self.weight = nn.Parameter(weight.half())
        self.bias = None if conv.bias is None else nn.Parameter(conv.bias.detach().half())
        self.out_dtype = out_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.conv2d(
            _dense(x.half()).unsqueeze(2),
            self.weight,
            self.bias,
            (1, self.stride),
            (0, self.padding),
            (1, self.dilation),
            self.groups,
        ).squeeze(2)
        return out if self.out_dtype is None else out.to(self.out_dtype).contiguous()


class _Upsample(nn.Module):
    """A folded ConvTranspose1d in float16; its width layout needs no change."""

    def __init__(self, up: nn.ConvTranspose1d):
        super().__init__()
        self.stride, self.padding = up.stride[0], up.padding[0]
        self.output_padding, self.dilation, self.groups = up.output_padding[0], up.dilation[0], up.groups
        self.weight = nn.Parameter(up.weight.detach().half())
        self.bias = None if up.bias is None else nn.Parameter(up.bias.detach().half())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv_transpose1d(
            x.half(),
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.dilation,
        )


def _eligible(hift) -> bool:
    """A real non-causal generator, folded, float32, on CUDA and not training.

    ``enable`` reads each weight once, so a live weight norm makes it decline:
    the copy would go stale the moment the parametrization recomputed it. The
    folded conv2d only knows static zero padding, so ``padding="same"`` or a
    non-zero ``padding_mode`` is declined rather than silently changed.
    """
    if type(hift) is not HiFTGenerator or hift.training:
        return False
    parameter = next(hift.parameters(), None)
    if parameter is None or parameter.device.type != "cuda" or torch.version.hip is not None:
        return False
    if any(p.dtype != torch.float32 for p in hift.parameters()):
        return False
    blocks = (*hift.resblocks, *hift.source_resblocks)
    convs = [*hift.ups, hift.conv_pre, hift.conv_post, *hift.source_downs]
    convs += [conv for block in blocks for conv in (*block.convs1, *block.convs2)]
    return all(
        type(conv) in (nn.Conv1d, nn.ConvTranspose1d)
        and not parametrize.is_parametrized(conv, "weight")
        and not any(isinstance(hook, WeightNorm) for hook in conv._forward_pre_hooks.values())
        and isinstance(conv.padding, tuple)  # ``padding="same"`` is not the folded form
        and conv.padding_mode == "zeros"
        for conv in convs
    )


def _apply(hift) -> None:
    """Replace the conv stack's submodules; ``ResBlock.forward`` is not touched."""
    with torch.inference_mode(False), torch.no_grad():
        for index, up in enumerate(hift.ups):
            hift.ups[index] = _Upsample(up)
        for index, conv in enumerate(hift.source_downs):
            hift.source_downs[index] = _Conv(conv)
        for block in (*hift.resblocks, *hift.source_resblocks):
            for convs, snakes in ((block.convs1, block.activations1), (block.convs2, block.activations2)):
                for index, conv in enumerate(convs):
                    convs[index] = _Conv(conv)
                for index, snake in enumerate(snakes):
                    snakes[index] = _Snake(snake)
        hift.conv_pre = _Conv(hift.conv_pre)
        hift.conv_post = _Conv(hift.conv_post, out_dtype=torch.float32)
    # Freshly built submodules start in training mode with grad-tracking
    # parameters; this path is inference-only, so both are turned off.
    hift.eval()
    for parameter in hift.parameters():
        parameter.requires_grad_(False)


def enable(hift) -> bool:
    """Switch ``hift`` to the float16 channels-last decode; False leaves it untouched."""
    if getattr(hift, "_hift_cuda", False) or not _eligible(hift):
        return False
    _apply(hift)
    hift._hift_cuda = True
    logger.info("MiniCPM-o HiFT CUDA fast path: float16 conv stack, channels-last conv2d")
    return True
