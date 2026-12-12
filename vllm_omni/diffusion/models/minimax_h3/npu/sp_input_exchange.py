# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Input exchange for native MiniMax-H3 W8A8 attention on Ascend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm_omni.diffusion.distributed.packed_qkv import packed_output_all_to_all
from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention
    from vllm_omni.diffusion.offloader.config import ResolvedOffload


def supports_input_exchange(
    config: OmniDiffusionConfig, offload: ResolvedOffload, quant_method: str | None, soc: str
) -> bool:
    from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, OffloadStrategy

    parallel = config.parallel_config
    return (
        soc.lower() == "ascend910_9392"
        and quant_method == "int8"
        and config.model_class_name == "MiniMaxH3Pipeline"
        and not config.lora_path
        and config.enforce_eager
        and (config.additional_config or {}).get("minimax_h3_sp_input_exchange", True) is True
        and not (config.additional_config or {}).get("minimax_h3_file_backed_offload", False)
        and parallel.ulysses_degree in (2, 4)
        and parallel.ring_degree == parallel.allgather_degree == 1
        and parallel.tensor_parallel_size in (1, 2)
        and parallel.tensor_parallel_size * parallel.ulysses_degree <= 4
        and parallel.ulysses_mode == "strict"
        and not parallel.use_hsdp
        and (offload.strategy is OffloadStrategy.NONE or not offload.offloads(DIT_COMPONENT))
    )


def rank_head_slice(tensor: torch.Tensor, heads: int, rank: int, size: int, width: int) -> torch.Tensor:
    """Preserve Q/K/V order for this rank's interval of heads on the output axis."""
    grouped = tensor.unflatten(-1, (3, heads, width))
    return grouped.narrow(-2, rank * (heads // size), heads // size).flatten(-3).contiguous()


def _gather_rows(local: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    full = local.new_empty((local.shape[0] * dist.get_world_size(group), *local.shape[1:]))
    dist.all_gather_into_tensor(full, local.contiguous(), group=group)
    return full


class InputExchange:
    """A single denoiser forward owns its RoPE table, shared across eligible blocks."""

    def __init__(self, rope: torch.Tensor):
        self.local_rope = rope
        self.full_rope: torch.Tensor | None = None

    @classmethod
    def for_request(
        cls,
        rope: torch.Tensor | None,
        *,
        packed_total: int,
        num_requests: int,
        has_reference: bool,
        has_control: bool,
        has_vdn: bool,
    ) -> InputExchange | None:
        if rope is None or num_requests != 1 or has_reference or has_control or has_vdn:
            return None
        if not 4096 <= packed_total <= 37760:
            return None
        return cls(rope)

    def project(
        self, layer: MiniMaxH3Attention, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dist.ProcessGroup] | None:
        from vllm.model_executor.layers.linear import QKVParallelLinear

        from vllm_omni.quantization.int8_config import NPUInt8LinearMethod

        proj = layer.qkv_proj
        attention = layer.attention
        if (
            x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or torch.is_grad_enabled()
            or not isinstance(proj, QKVParallelLinear)
            or not isinstance(proj.quant_method, NPUInt8LinearMethod)
            or proj.bias is not None
            or proj.weight.dtype != torch.int8
            or layer.total_num_heads != 56
            or layer.num_heads not in (28, 56)
            or layer.num_kv_heads != layer.num_heads
            or layer.head_dim != 128
            or proj.weight.shape != (x.shape[-1], 3 * layer.num_heads * layer.head_dim)
            or proj.weight_scale.shape != (proj.weight.shape[1],)
            or layer.to_gate_compress is not None
            or layer.vdn is not None
            or attention._has_custom_attention
            or attention._scheduler_paged_kv
            or attention.is_paged_kv_active()
            or attention._effective_kv_cache_dtype() is not None
            or attention.attention_execution.strategy_enabled
            or attention.effective_attention()[1].get_name() != "FLASH_ATTN"
        ):
            return None
        strategy = attention._get_active_parallel_strategy()
        if (
            strategy.name != "ulysses"
            or strategy.ce_overlap_chunks
            or strategy._ulysses_a2a_permute
            or strategy._packed_qkv
            or strategy._use_sync
            or (strategy._scatter_idx, strategy._gather_idx) != (2, 1)
        ):
            return None
        group = strategy._ulysses_pg
        size = dist.get_world_size(group)
        if size not in (2, 4):
            return None

        import torch_npu

        rank = dist.get_rank(group)
        heads = layer.num_heads
        width = layer.head_dim
        weight = rank_head_slice(proj.weight, heads, rank, size, width)
        scale = rank_head_slice(proj.weight_scale, heads, rank, size, width)
        quantized, token_scale = torch_npu.npu_dynamic_quant(x)
        qkv = torch_npu.npu_quant_matmul(
            _gather_rows(quantized, group),
            weight,
            scale,
            pertoken_scale=_gather_rows(token_scale, group),
            output_dtype=x.dtype,
        )
        if self.full_rope is None:
            self.full_rope = _gather_rows(self.local_rope, group)
        q, k, v, _, _ = fused_qkv_split_norm_rope(
            qkv,
            layer.q_norm.weight,
            layer.k_norm.weight,
            self.full_rope,
            layer.q_norm.variance_epsilon,
            num_heads=heads // size,
            num_kv_heads=heads // size,
            head_dim=width,
        )
        return q, k, v, group

    @staticmethod
    def restore(output: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        return packed_output_all_to_all(group, output.unsqueeze(0)).squeeze(0)
