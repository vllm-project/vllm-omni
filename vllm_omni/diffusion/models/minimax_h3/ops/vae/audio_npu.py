# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in BigVGAN residual convolutions for Ascend 910B1/B2; unsupported inputs use the native path."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrize import type_before_parametrizations
from vllm.logger import init_logger

from .audio_fast import AUDIO_VAE_FAST_OPS_CONFIG, _has_weight_norm_parametrization, _parse_bool_option
from .encoder import _has_forward_hooks

if TYPE_CHECKING:
    from ...vae import MiniMaxH3AudioVAE

logger = init_logger(__name__)

_LATENT_LENGTHS = (8, 37, 65, 93, 122, 150, 178, 207, 235, 263, 292, 320, 348)
_DECODER_STAGES = ((512, 5), (256, 25), (128, 50), (64, 100), (32, 200), (16, 400), (8, 800))
_INPUT_SHAPES = frozenset(
    (2, channels, scale * length) for channels, scale in _DECODER_STAGES for length in _LATENT_LENGTHS
)


def _supported_device(device: torch.device) -> bool:
    return device.type == "npu" and torch.npu.get_device_name(device) in ("Ascend910B1", "Ascend910B2")


def _conv1d_by_residue(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, dilation: int) -> torch.Tensor:
    batch, _, length = x.shape
    tail = -length % dilation
    if tail:
        x = F.pad(x, (0, tail))
    lanes = x.unflatten(-1, (-1, dilation)).movedim(-1, 1).flatten(0, 1)
    result = F.conv1d(lanes, weight, bias, padding=weight.size(-1) // 2)
    result = result.unflatten(0, (batch, dilation)).movedim(1, -1).flatten(2)
    return result[..., :length].contiguous()


def _supported_geometry(conv: nn.Conv1d) -> bool:
    return (
        conv.dilation in ((3,), (5,))
        and conv.kernel_size in ((3,), (7,), (11,))
        and conv.stride == (1,)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
        and conv.padding == (conv.dilation[0] * (conv.kernel_size[0] // 2),)
    )


def _residual_conv_forward(
    conv: nn.Conv1d, device: torch.device, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or conv.training
        or _has_forward_hooks(conv)
        or "forward" in vars(conv)
        or not _supported_geometry(conv)
        or type(input) is not torch.Tensor
        or input.device != device
        or input.shape not in _INPUT_SHAPES
        or input.dtype != torch.float32
        or torch.is_autocast_enabled(device.type)
        or weight.shape != (input.size(1), input.size(1), conv.kernel_size[0])
        or weight.device != device
        or weight.dtype != torch.float32
        or (
            bias is not None
            and (bias.shape != (input.size(1),) or bias.device != device or bias.dtype != torch.float32)
        )
    ):
        return nn.Conv1d._conv_forward(conv, input, weight, bias)
    return _conv1d_by_residue(input, weight, bias, conv.dilation[0])


def _residual_convs(decoder: nn.Module) -> list[nn.Conv1d]:
    blocks = getattr(decoder, "resblocks", None)
    if type(decoder).__name__ != "BigVGAN" or not isinstance(blocks, nn.ModuleList) or len(blocks) != 21:
        return []
    targets = []
    for i, block in enumerate(blocks):
        convs = getattr(block, "convs1", None)
        if type(block).__name__ != "AMPBlock1" or not isinstance(convs, nn.ModuleList) or len(convs) != 3:
            return []
        for index, dilation in ((1, 3), (2, 5)):
            conv = convs[index]
            if (
                not isinstance(conv, nn.Conv1d)
                or type_before_parametrizations(conv) is not nn.Conv1d
                or not _has_weight_norm_parametrization(conv)
                or not _supported_geometry(conv)
                or "forward" in vars(conv)
                or "_conv_forward" in vars(conv)
                or conv.in_channels != conv.out_channels
                or conv.in_channels != _DECODER_STAGES[i // 3][0]
                or conv.kernel_size != ((3, 7, 11)[i % 3],)
                or conv.dilation != (dilation,)
            ):
                return []
            targets.append(conv)
    return targets


def install_npu_audio_vae_fast_ops(
    vae: MiniMaxH3AudioVAE, device: torch.device, additional_config: dict[str, object] | None
) -> None:
    """Install time-residue convolutions only after validating the entire opted-in decoder."""
    if (
        not _supported_device(device)
        or not _parse_bool_option(additional_config, AUDIO_VAE_FAST_OPS_CONFIG, False)
        or vae.sample_rate != 32000
        or vae.config_dict.get("latent_channels") != 32
    ):
        return
    if device.type == "npu" and device.index is None:
        device = torch.device("npu", torch.npu.current_device())
    targets = _residual_convs(getattr(vae.model, "decoder", None))
    if not targets:
        logger.debug("MiniMax-H3 audio VAE: unsupported BigVGAN layout or weight normalization; using native Conv1d")
        return
    for conv in targets:
        conv._conv_forward = partial(_residual_conv_forward, conv, device)
    logger.info("MiniMax-H3 audio VAE: enabled NPU time-residue decomposition for %d convolutions", len(targets))
