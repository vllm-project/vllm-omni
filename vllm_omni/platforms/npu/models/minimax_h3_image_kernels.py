# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend DiT kernels and weight preparation for MiniMax-H3-Image."""

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention

logger = init_logger(__name__)
_FRACTAL_NZ = 29


class _MiniMaxH3ImageNPUSDPA(SDPAImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from vllm_omni.diffusion.config import get_current_diffusion_config_or_none

        config = get_current_diffusion_config_or_none()
        self._long_bsnd = False
        if config is None or (config.additional_config or {}).get("npu_h3_long_bsnd") is not True:
            return
        import torch_npu

        parallel = config.parallel_config
        self._long_bsnd = (
            config.model_class_name == "MiniMaxH3ImagePipeline"
            and config.num_gpus == 4
            and parallel.tensor_parallel_size == 1
            and parallel.ulysses_degree == 4
            and parallel.sequence_parallel_size == 4
            and parallel.ulysses_overlap_chunks == 0
            and torch_npu.npu.get_device_name(torch_npu.npu.current_device()) == "Ascend910B3"
        )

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
            or not (
                4096 <= query.shape[1] <= 8192
                or (self._long_bsnd and query.shape[1:] == (16768, 14, 128) and key.shape == query.shape)
            )
        ):
            return super().forward_npu(query, key, value, attn_metadata)
        import torch_npu

        if query.shape[1] == 16768:
            logger.info_once("Using MiniMax H3 Image packed BSND at 16768 tokens")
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
