# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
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


def supports_input_exchange(config: OmniDiffusionConfig, offload: ResolvedOffload, quant_method: str | None) -> bool:
    from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, OffloadStrategy

    parallel = config.parallel_config
    return (
        quant_method == "int8"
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
        and torch.npu.get_device_name(torch.npu.current_device()).lower() == "ascend910_9392"
    )


def rank_head_slice(tensor: torch.Tensor, heads: int, rank: int, size: int, width: int) -> torch.Tensor:
    grouped = tensor.unflatten(-1, (3, heads, width))
    return grouped.narrow(-2, rank * (heads // size), heads // size).flatten(-3).contiguous()


def _gather_rows(local: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    full = local.new_empty((local.shape[0] * dist.get_world_size(group), *local.shape[1:]))
    dist.all_gather_into_tensor(full, local.contiguous(), group=group)
    return full


class InputExchange:
    def __init__(self, rope: torch.Tensor):
        self.local_rope = rope
        self.full_rope: torch.Tensor | None = None
        self.group: dist.ProcessGroup | None = None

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

    @staticmethod
    def _compatible(layer: MiniMaxH3Attention, width: int, group: dist.ProcessGroup) -> bool:
        from vllm.model_executor.layers.linear import QKVParallelLinear

        from vllm_omni.quantization.int8_config import NPUInt8LinearMethod

        proj = layer.qkv_proj
        attention = layer.attention
        if (
            not isinstance(proj, QKVParallelLinear)
            or not isinstance(getattr(proj, "quant_method", None), NPUInt8LinearMethod)
            or proj.bias is not None
            or getattr(proj, "weight", None) is None
            or proj.weight.dtype != torch.int8
            or layer.total_num_heads != 56
            or layer.num_heads not in (28, 56)
            or layer.num_kv_heads != layer.num_heads
            or layer.head_dim != 128
            or proj.weight.shape != (width, 3 * layer.num_heads * layer.head_dim)
            or getattr(proj, "weight_scale", None) is None
            or proj.weight_scale.shape != (proj.weight.shape[1],)
            or layer.to_gate_compress is not None
            or layer.vdn is not None
            or not callable(getattr(attention, "_run_local_attention", None))
        ):
            return False
        get_strategy = getattr(attention, "_get_active_parallel_strategy", None)
        kv_dtype = getattr(attention, "_effective_kv_cache_dtype", None)
        paged = getattr(attention, "is_paged_kv_active", None)
        effective = getattr(attention, "effective_attention", None)
        if not (callable(get_strategy) and callable(kv_dtype) and callable(paged) and callable(effective)):
            return False
        strategy = get_strategy()
        execution = getattr(attention, "attention_execution", None)
        return (
            not getattr(attention, "_has_custom_attention", True)
            and not getattr(attention, "_scheduler_paged_kv", True)
            and not paged()
            and kv_dtype() is None
            and not getattr(execution, "strategy_enabled", True)
            and getattr(strategy, "name", None) == "ulysses"
            and getattr(strategy, "ce_overlap_chunks", None) == 0
            and not getattr(strategy, "_ulysses_a2a_permute", True)
            and not getattr(strategy, "_packed_qkv", True)
            and not getattr(strategy, "_use_sync", True)
            and getattr(strategy, "_scatter_idx", None) == 2
            and getattr(strategy, "_gather_idx", None) == 1
            and getattr(strategy, "_ulysses_pg", None) is group
            and (backend := effective()[1]) is not None
            and backend.get_name() == "FLASH_ATTN"
        )

    @classmethod
    def agree(
        cls,
        candidate: InputExchange | None,
        blocks: torch.nn.ModuleList,
        hidden: torch.Tensor,
        group: dist.ProcessGroup,
        tp_group: dist.ProcessGroup | None,
    ) -> InputExchange | None:
        size = dist.get_world_size(group)
        tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
        eligible = (
            candidate is not None
            and (tp_size, size) in ((1, 2), (1, 4), (2, 2))
            and hidden.device.type == "npu"
            and hidden.dtype == torch.bfloat16
            and hidden.ndim == 2
            and candidate.local_rope.ndim == 2
            and candidate.local_rope.shape[0] == hidden.shape[0]
            and candidate.local_rope.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and len(blocks) > 0
            and all(
                (layer := getattr(block, "attn", None)) is not None
                and cls._compatible(layer, hidden.shape[-1], group)
                and layer.num_heads * tp_size == 56
                for block in blocks
            )
        )
        if not eligible:
            candidate = None
        signature = [len(blocks), *hidden.shape, candidate.local_rope.shape[1]] if candidate is not None else [0] * 4
        votes = _gather_rows(hidden.new_tensor([signature], dtype=torch.int32), group)
        if tp_group is not None and tp_size > 1:
            votes = _gather_rows(votes, tp_group)
        signatures = votes.tolist()
        if any(peer != signature for peer in signatures):
            raise RuntimeError(
                f"MiniMax-H3 input exchange eligibility or layout differs across TP/SP ranks: {signatures}"
            )
        if candidate is not None:
            candidate.group = group
        return candidate

    def project(
        self, layer: MiniMaxH3Attention, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dist.ProcessGroup]:
        import torch_npu

        group = self.group
        assert group is not None
        size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        proj = layer.qkv_proj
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
