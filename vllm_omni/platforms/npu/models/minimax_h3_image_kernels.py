# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend DiT kernels and weight preparation for MiniMax-H3-Image."""

from collections.abc import Callable
from functools import cache

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention

logger = init_logger(__name__)
_FRACTAL_NZ = 29


class _MiniMaxH3ImageNPUSDPA(SDPAImpl):
    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if (
            attn_metadata is None
            or (padding := attn_metadata.packed_padding) is None
            or self.causal
            or attn_metadata.attn_mask is not None
            or query.ndim != 4
            or key.ndim != 4
            or value.ndim != 4
            or query.device.type != "npu"
            or key.device != query.device
            or value.device != query.device
            or not (query.dtype == key.dtype == value.dtype == torch.bfloat16)
            or query.shape[0] != 1
            or key.shape[0] != 1
            or not 0 < padding.kv_length <= key.shape[1]
            or query.shape[2:] != key.shape[2:]
            or key.shape != value.shape
            or not 4096 <= query.shape[1] <= 8192
        ):
            return super().forward_npu(query, key, value, attn_metadata)
        import torch_npu

        return torch_npu.npu_fusion_attention(
            query,
            key[:, : padding.kv_length],
            value[:, : padding.kv_length],
            head_num=query.shape[2],
            input_layout="BSND",
            scale=self.softmax_scale,
            keep_prob=1.0,
            inner_precise=0,
            sparse_mode=0,
        )[0]


class MiniMaxH3ImageNPUAttention(MiniMaxH3Attention):
    attention_impl_overrides = {"SDPA": _MiniMaxH3ImageNPUSDPA}


def _internal_format_enabled() -> bool | None:
    """Read the effective setting without changing it. Some TorchNPU versions only expose a setter."""
    import torch_npu

    try:
        enabled = getattr(torch.npu.config, "allow_internal_format", None)
        if isinstance(enabled, bool):
            return enabled
        getter = getattr(getattr(torch_npu, "_C", None), "_npu_getOption", None)
        if getter is not None:
            option = getter("ALLOW_INTERNAL_FORMAT")
            if option in (b"enable", b""):
                return True
            if option == b"disable":
                return False
    except (AttributeError, RuntimeError, TypeError, ValueError):
        logger.debug("Cannot read TorchNPU internal format setting", exc_info=True)
    return None


@cache
def _mindiesd_ffn() -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None] | None:
    """Resolve the optional full FFN only when MindIE SD can report kernel eligibility."""
    try:
        from mindiesd.layers.eagle_ffn_linear import _supports_910b3_swiglu, eagle_ffn_linear
    except ImportError:
        return None

    def run(x: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor | None:
        """Return None before a generic MindIE SD fallback could change SiLU rounding."""
        if x.ndim < 2 or not x.is_contiguous():
            return None
        flat = x.flatten(0, -2)
        if not _supports_910b3_swiglu(flat, up, down):
            return None
        return eagle_ffn_linear(flat, up, down, activation="swiglu", fused=True).view_as(x)

    return run


@torch.no_grad()
def prepare_image_dit_weights(blocks: nn.ModuleList) -> None:
    """Convert only resident, unwrapped BF16 projection weights to FRACTAL_NZ."""
    import torch_npu

    previous = _internal_format_enabled()
    if previous is None:
        logger.warning_once("Skipping MiniMax-H3-Image NZ conversion: unknown TorchNPU internal format setting")
        return
    if not previous:
        torch.npu.config.allow_internal_format = True
    try:
        for block in blocks:
            block.mlp.fused_ffn = _mindiesd_ffn()
            for projection in (block.attn.qkv_proj, block.mlp.fc1, block.mlp.fc2):
                if hasattr(projection, "base_layer"):
                    continue
                weight = getattr(projection, "weight", None)
                if (
                    not isinstance(weight, nn.Parameter)
                    or weight.dtype != torch.bfloat16
                    or weight.device.type != "npu"
                ):
                    continue
                if torch_npu.get_npu_format(weight) == _FRACTAL_NZ:
                    continue
                weight.data = torch_npu.npu_format_cast(weight.detach(), _FRACTAL_NZ)
                if torch_npu.get_npu_format(weight) != _FRACTAL_NZ:
                    raise RuntimeError("Could not prepare the DiT projection in FRACTAL_NZ")
    finally:
        if not previous:
            torch.npu.config.allow_internal_format = False
