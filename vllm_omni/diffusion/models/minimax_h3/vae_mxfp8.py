# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online MXFP8 for the native MiniMax H3 video decoder on Ascend A5."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.platforms.npu import is_a5
from vllm_omni.quantization.component_config import ComponentQuantizationConfig

from .ops.vae import _npu_swiglu_forward
from .ops.vae.quantmm_swiglu import try_quantmm_swiglu

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

logger = init_logger(__name__)
_MXFP8_FA_METADATA = AttentionMetadata(extra={"kv_cache_dtype": "mxfp8"})


def supports_h3_vae_mxfp8_cpu_load(config: QuantizationConfig, device: torch.device) -> bool:
    """Keep CPU placement when only the native H3 Video VAE needs device-side quantization."""
    if device.type != "npu" or not isinstance(config, ComponentQuantizationConfig) or config.default_config is not None:
        return False
    components = config.component_configs
    video_vae_config = components.get("video_vae")
    return (
        video_vae_config is not None
        and video_vae_config.get_name() == "mxfp8"
        and all(name == "video_vae" or child is None for name, child in components.items())
    )


def resolve_h3_vae_mxfp8(config: QuantizationConfig | None, device: torch.device) -> DiffusionMXFP8Config | None:
    if not isinstance(config, ComponentQuantizationConfig):
        return None

    # Global or inherited MXFP8 still only affects the original components.
    components = config.component_configs
    decoder_config = components.get("video_vae")
    if decoder_config is None:
        if any(prefix.startswith("video_vae.") and child is not None for prefix, child in components.items()):
            raise ValueError("video_vae does not support quantization via child overrides (video_vae.*)")
        return None
    method = decoder_config.get_name()
    if method != "mxfp8":
        raise ValueError(f"video_vae only supports online MXFP8, got {method!r}")
    if any(prefix.startswith("video_vae.") for prefix in components):
        raise ValueError("video_vae MXFP8 does not support child overrides (video_vae.*)")
    if device.type != "npu" or not is_a5(device):
        raise ValueError("video_vae MXFP8 requires an Ascend A5 device")

    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    if not isinstance(decoder_config, DiffusionMXFP8Config):
        raise ValueError(f"video_vae MXFP8 requires DiffusionMXFP8Config, got {type(decoder_config).__name__}")
    if decoder_config.is_checkpoint_mxfp8_serialized or decoder_config.ignored_layers:
        raise ValueError("video_vae MXFP8 requires a floating checkpoint and all decoder block projections")

    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

    try:
        FlashAttentionImpl.load_quant_runtime(method)
    except (ImportError, OSError) as exc:
        raise ImportError(
            "MiniMax H3 Video VAE MXFP8 requires MindIE-SD with a callable mindiesd.quant_attention. "
            "Install a compatible build, or set video_vae to null or omit it to disable Video VAE MXFP8."
        ) from exc
    return decoder_config


class _NPUMxfp8VideoVAELinear(nn.Module):
    """Eager Linear adapter using the same MXFP8 layout and matmul as the DiT."""

    def __init__(
        self,
        linear: nn.Linear,
        config: DiffusionMXFP8Config,
        device: torch.device,
        load_device: torch.device,
    ) -> None:
        super().__init__()
        from vllm_omni.quantization.mxfp8_config import NPUMxfp8OnlineLinearMethod

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().to(device=device, dtype=torch.bfloat16), requires_grad=False)
        self.bias = linear.bias
        self._method = NPUMxfp8OnlineLinearMethod(config)
        self._method.process_weights_after_loading(self)

        # Host staging reconstructs tensors from strided storage. Keep its master
        # in ND, since CPU transfer drops the device's private NZ format anyway.
        if load_device.type == "npu":
            from vllm_ascend.utils import maybe_trans_nz

            weight = maybe_trans_nz(self.weight.detach(), customize_dtype=self.weight.dtype)
            self.weight = nn.Parameter(weight, requires_grad=False)
        self.to(device=load_device)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The native VAE can run with FP32 residuals; MX quant accepts FP16/BF16.
        dtype = hidden_states.dtype
        autocast = torch.is_autocast_enabled("npu")
        if dtype == torch.float32:
            compute_dtype = torch.get_autocast_dtype("npu") if autocast else torch.bfloat16
            hidden_states = hidden_states.to(compute_dtype)
        result = self._method.apply(self, hidden_states, self.bias)
        return result if autocast else result.to(dtype)


def _forward_quantmm_swiglu(
    feed_forward: nn.Module,
    fallback: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
) -> torch.Tensor:
    """Use the fused gate output and scales directly, or run the installed SwiGLU path."""
    if feed_forward.training or x.device.type != "npu" or not x.numel() or torch.compiler.is_compiling():
        return fallback(x)
    w1, w2 = feed_forward.w1, feed_forward.w2
    autocast = torch.is_autocast_enabled("npu")
    compute_dtype = x.dtype
    if x.dtype == torch.float32:
        if not autocast:
            return fallback(x)
        compute_dtype = torch.get_autocast_dtype("npu")
    if compute_dtype not in (torch.float16, torch.bfloat16) or w2.weight.device != x.device:
        return fallback(x)
    hidden = try_quantmm_swiglu(
        x,
        w1.weight,
        w1.weight_scale,
        w1._method._quantize_activation,
        w1.bias,
        activation_dtype=compute_dtype,
    )
    if hidden is None:
        return fallback(x)
    result = w2._method._quant_matmul(*hidden, w2, w2.bias, compute_dtype)
    return result.reshape(*x.shape[:-1], w2.out_features)


@torch.compiler.disable
def _perform_mxfp8_attention_npu(
    self: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    pack_info: Mapping[str, object] | None = None,
) -> torch.Tensor:
    pack_info = {} if pack_info is None else pack_info
    if (
        self.training
        or query.device.type != "npu"
        or query.ndim != 4
        or query.numel() == 0
        or query.dtype not in (torch.float16, torch.bfloat16)
        or any(t.shape != query.shape or t.dtype != query.dtype or t.device != query.device for t in (key, value))
        or any(pack_info.get(name) is not None for name in ("cu_seqlens", "mask_mod", "block_sparse"))
    ):
        return type(self).perform_attention(self, query, key, value, pack_info)

    logger.info_once("MiniMax H3 Video VAE uses MindIE-SD MXFP8 quantized attention.")
    # Match the checkpoint's flash.py before the result reaches to_out.
    return _run_mxfp8_fa(self._omni_mxfp8_fa, query, key, value).nan_to_num(0.0)


def _run_mxfp8_fa(
    backend: FlashAttentionImpl,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    quant_fa = backend.forward_fa_quant_npu
    if query.shape[0] == 1 or query.shape[1] % 64 == 0:
        return quant_fa(query, key, value, _MXFP8_FA_METADATA)

    # MindIE flattens BSND into TND and groups V scales across 64 sequence
    # rows. An unaligned tile must keep its own scale groups and sequence end.
    # Write into the result as each tile completes to keep scratch bounded.
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    for index in range(query.shape[0]):
        tile = slice(index, index + 1)
        output[tile].copy_(quant_fa(query[tile], key[tile], value[tile], _MXFP8_FA_METADATA))
    return output


def install_h3_vae_mxfp8(
    decoder: nn.Module | None,
    config: DiffusionMXFP8Config,
    *,
    device: torch.device,
    load_device: torch.device,
) -> None:
    blocks = getattr(decoder, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList) or not blocks:
        raise ValueError("video_vae MXFP8 requires a native MiniMax H3 decoder with transformer blocks")

    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

    targets: list[tuple[nn.Module, str]] = []
    attention_layers: list[tuple[nn.Module, FlashAttentionImpl]] = []
    for block in blocks:
        attention = getattr(block, "attn", None)
        if not isinstance(attention, nn.Module) or not callable(getattr(type(attention), "perform_attention", None)):
            raise ValueError("video_vae MXFP8 requires the native decoder attention entry point")
        heads = getattr(attention, "heads", None)
        head_dim = getattr(attention, "dim_head", None)
        if (
            "perform_attention" in vars(attention)
            or not isinstance(heads, int)
            or heads <= 0
            or not isinstance(head_dim, int)
            or head_dim < 32
            or head_dim & (head_dim - 1)
        ):
            raise ValueError("Unsupported native decoder attention for video_vae MXFP8")
        # The released MiniMaxAI/MiniMax-H3 FL2VA and Ref2VA video_vae
        # attention.py delegates dense attention to flash.py, which calls
        # PyTorch SDPA without an explicit scale (1 / sqrt(head_dim)).
        backend = FlashAttentionImpl(
            num_heads=heads, head_size=head_dim, softmax_scale=head_dim**-0.5, qkv_layout="BSND"
        )
        attention_layers.append((attention, backend))
        feed_forward = getattr(block, "ff", None)
        projections = ((attention, ("to_qkv", "to_out")), (feed_forward, ("w1", "w2")))
        for owner, names in projections:
            if not isinstance(owner, nn.Module):
                raise ValueError(f"Missing video_vae MXFP8 projections: {names}")
            for name in names:
                linear = getattr(owner, name, None)
                if (
                    not isinstance(linear, nn.Linear)
                    or linear.weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                    or linear.in_features % 32
                    or linear.out_features % 32
                ):
                    raise ValueError(f"Unsupported video_vae MXFP8 projection: {name}")
                targets.append((owner, name))
    for owner, name in targets:
        setattr(owner, name, _NPUMxfp8VideoVAELinear(getattr(owner, name), config, device, load_device))
    if load_device.type == "npu":
        for block in blocks:
            feed_forward = block.ff
            activation_only = getattr(feed_forward, "_forward_impl", None)
            if getattr(activation_only, "__func__", None) is _npu_swiglu_forward:
                feed_forward._forward_impl = partial(_forward_quantmm_swiglu, feed_forward, activation_only)
    for attention, backend in attention_layers:
        attention._omni_mxfp8_fa = backend
        attention.perform_attention = MethodType(_perform_mxfp8_attention_npu, attention)
    logger.info(
        "Applied online A5 MXFP8 to %d MiniMax H3 video decoder projections and %d attention layers",
        len(targets),
        len(attention_layers),
    )
