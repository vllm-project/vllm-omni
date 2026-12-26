# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Overlap MiniMax-H3 Ulysses transfers with Laser preparation on Ascend."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.parallel.ulysses import _UlyssesCtx
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from ..minimax_h3_blocks import MiniMaxH3Attention

logger = init_logger(__name__)

_LASER = "ascend_laser_attention"
_WORLD, _HEADS, _DIM = 4, 14, 128


def _resolve_laser(total: int, valid: int) -> Callable[..., torch.Tensor] | None:
    """Resolve the pinned BNSD wrapper with logical, not padded, sequence lengths."""
    try:
        if version("mindiesd") != "3.3.4":
            return None
        from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention
        from mindiesd.layers.flash_attn.attention_forward import get_attention_function, get_manual_attention_op_type
        from mindiesd.layers.flash_attn.common import AttentionParam
        from mindiesd.utils.exception import ParametersInvalid
        from mindiesd.utils.get_platform import NPUDevice, get_npu_device
    except ImportError:
        return None

    try:
        if get_npu_device() not in (NPUDevice.A2, NPUDevice.A3):
            return None
        params = AttentionParam(
            batch_size=1,
            head_num=_HEADS,
            head_dim=_DIM,
            q_seqlen=total,
            kv_seqlen=valid,
            dtype=torch.bfloat16,
            head_first=True,
        )
        if get_manual_attention_op_type(params, _LASER) != _LASER:
            return None
        kernel = get_attention_function(params, _LASER, "BNSD")
        if (
            not isinstance(kernel, partial)
            or kernel.func != AscendLaserAttention.forward_attn_bnsd
            or kernel.args != (params,)
            or kernel.keywords
        ):
            return None
        signature = inspect.signature(kernel)
        if tuple(signature.parameters) != ("query", "key", "value", "mask", "scale"):
            return None
        signature.bind(None, None, None, scale=1.0)
        return kernel
    except (AttributeError, TypeError, ValueError, ParametersInvalid):
        return None


def _supports_layer(layer: MiniMaxH3Attention, group: dist.ProcessGroup) -> bool:
    """Require standard dense attention and the same unchunked Ulysses group."""
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
    from vllm_omni.diffusion.attention.distributed_sparse_attention import supports_mindiesd_ulysses
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention

    attention = layer.attention
    if type(attention) is not Attention or attention._schedule_configured or attention._has_custom_attention:
        return False
    impl, backend, _ = attention.effective_attention()
    strategy = attention._get_active_parallel_strategy()
    return (
        layer.num_heads == layer.num_kv_heads == _WORLD * _HEADS
        and layer.head_dim == _DIM
        and layer.enrc_partitions == 1
        and layer.to_gate_compress is None
        and layer.vdn is None
        and backend is FlashAttentionBackend
        and type(impl) is FlashAttentionImpl
        and not impl.causal
        and impl.qkv_layout == "BSND"
        and impl.softmax_scale == _DIM**-0.5
        and not attention._scheduler_paged_kv
        and attention._effective_kv_cache_dtype() is None
        and type(strategy) is UlyssesParallelAttention
        and supports_mindiesd_ulysses(strategy)
        and strategy._ulysses_pg is group
        and not (strategy._use_sync or strategy.ce_overlap_chunks or strategy._packed_qkv)
    )


def _exchange_qkv(
    group: dist.ProcessGroup,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    buffers: list[torch.Tensor],
    valid: int,
    scale: float,
) -> None:
    """Drain each transfer before consuming its result, including on preparation errors."""

    def pack(x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(2, (_WORLD, _HEADS)).transpose(0, 2).contiguous()

    @contextmanager
    def exchange(send: torch.Tensor) -> Iterator[torch.Tensor]:
        receive = torch.empty_like(send)
        work = dist.all_to_all_single(receive, send, group=group, async_op=True)
        try:
            yield receive.view(1, -1, _HEADS, _DIM)
        finally:
            work.wait()

    with exchange(pack(inputs[0])) as query:
        send_key = pack(inputs[1])
    with exchange(send_key) as key:
        torch.mul(query, 1 / scale, out=buffers[0][:, :, : query.shape[1]].transpose(1, 2))
        send_value = pack(inputs[2])
    del query, send_key
    with exchange(send_value) as value:
        torch.mul(key[:, :valid], 1 / scale, out=buffers[1][:, :, :valid].transpose(1, 2))
    del key, send_value
    buffers[2][:, :, :valid].copy_((value[:, :valid] / scale).transpose(1, 2))


@dataclass
class LaserRequest:
    """Keep collective admission and the first-layer verdict local to one denoise branch."""

    total: int
    valid: int
    verified: bool | None = None
    kernel: Callable[..., torch.Tensor] | None = None
    reverse: _UlyssesCtx | None = None
    _blocks: torch.nn.ModuleList | None = None

    @staticmethod
    def supports(config: OmniDiffusionConfig, blocks: torch.nn.ModuleList) -> bool:
        """Check the fixed pipeline configuration before building a request."""
        from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
        from vllm_omni.diffusion.attention.layer import Attention

        parallel = config.parallel_config
        return (
            config.enforce_eager
            and not config.diffusion_use_graph
            and config.diffusion_attention_schedule is None
            and config.cache_backend in (None, "none")
            and parallel.ulysses_degree == _WORLD
            and parallel.tensor_parallel_size == parallel.ring_degree == parallel.allgather_degree == 1
            and parallel.ulysses_mode == "strict"
            and parallel.ulysses_a2a_backend == "auto"
            and not parallel.ulysses_overlap_chunks
            and not parallel.use_hsdp
            and len(blocks) > 0
            and all(
                type(layer := block.attn.attention) is Attention and layer.attn_backend is FlashAttentionBackend
                for block in blocks
            )
        )

    def for_step(
        self,
        group: dist.ProcessGroup,
        blocks: torch.nn.ModuleList,
        hidden: torch.Tensor,
        total: int,
        valid: int,
        cu_seqlens: torch.Tensor,
    ) -> LaserExchange | None:
        """Reuse admission for a fixed request; all ranks must replace block lists together.

        Reject inconsistent layouts before the first exchange. A verified branch cannot
        change its stream contract, group or shard geometry mid-request.
        """
        if self.verified is False or torch.compiler.is_compiling() or hidden.device.type != "npu":
            return None
        capturing = getattr(torch.npu, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            return None
        layout_ok = (
            capturing is not None
            and torch.is_inference_mode_enabled()
            and hidden.dtype == torch.bfloat16
            and hidden.shape[0] * _WORLD == total == self.total
            and total - valid <= valid == self.valid <= total
            and cu_seqlens.shape == (3,)
            and (self.reverse is None or self.reverse.ulysses_pg is group)
        )
        if self.verified and self._blocks is blocks:
            if not layout_ok:
                raise RuntimeError("MiniMax-H3 Ulysses layout changed after verification")
            return LaserExchange(self, group)
        eligible = (
            layout_ok
            and os.environ.get("MINDIE_SD_FA_TYPE") == _LASER
            and dist.get_world_size(group) == _WORLD
            and dist.get_backend(group) == "hccl"
            and len(blocks) > 0
            and all(
                (layer := getattr(block, "attn", None)) is not None and _supports_layer(layer, group)
                for block in blocks
            )
        )
        if eligible and self.kernel is None:
            self.kernel = _resolve_laser(total, valid)
        ready = eligible and self.kernel is not None
        vote = hidden.new_tensor(
            [int(ready), total, valid, hidden.shape[0], len(blocks), int(self.verified is True)], dtype=torch.int32
        )
        votes = vote.new_empty(dist.get_world_size(group) * vote.numel())
        dist.all_gather_into_tensor(votes, vote, group=group)
        peers = votes.view(-1, vote.numel()).tolist()
        if any(peer[1:] != peers[0][1:] for peer in peers):
            raise RuntimeError(f"MiniMax-H3 Ulysses layout or verification state differs across ranks: {peers}")
        if not all(peer[0] for peer in peers):
            self.verified = False
            return None
        self._blocks = blocks
        self.verified = None
        return LaserExchange(self, group)


class LaserExchange:
    """Own scratch buffers on one stream for one forward, never across steps."""

    def __init__(self, request: LaserRequest, group: dist.ProcessGroup):
        self.request = request
        self.group = group
        self.buffers: list[torch.Tensor] = []
        self.stream = torch.npu.current_stream()

    def run(
        self,
        attention: Attention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Return the reference on first use; propagate layout, transfer and kernel errors."""
        request = self.request
        if request.verified is False:
            return attention(query, key, value, metadata)
        strategy = attention.parallel_strategy
        inputs = (query, key, value)
        if torch.npu.current_stream() != self.stream or any(
            x.shape != (1, request.total // _WORLD, _WORLD * _HEADS, _DIM)
            or x.dtype != torch.bfloat16
            or x.device != query.device
            or x.requires_grad
            for x in inputs
        ):
            raise RuntimeError("MiniMax-H3 QKV changed stream or layout after Ulysses admission")
        reference = None
        if request.verified is None:
            q, k, v, meta, request.reverse = strategy.pre_attention(*inputs, metadata)
            reference = attention._run_local_attention(q, k, v, meta)
            del q, k, v
        if not self.buffers:
            for length, dtype in (
                (request.total, query.dtype),
                (request.valid, key.dtype),
                (request.valid, torch.float16),
            ):
                pitch = round_up(length, 256)
                self.buffers.append(query.new_zeros((1, _HEADS, pitch, _DIM), dtype=dtype))
        scale = metadata.extra["laser_input_scale"]
        _exchange_qkv(self.group, inputs, self.buffers, request.valid, scale)
        assert request.kernel is not None
        result = request.kernel(*self.buffers, scale=attention.softmax_scale * scale**2).transpose(1, 2) * scale
        if reference is not None:
            same = (
                reference.shape == result.shape
                and reference.stride() == result.stride()
                and reference.dtype == result.dtype
                and torch.equal(reference.view(torch.int16), result.view(torch.int16))
            )
            verdict = query.new_tensor([int(same)], dtype=torch.int32)
            dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=self.group)
            request.verified = bool(verdict.item())
            if not request.verified:
                logger.info_once("MiniMax-H3 Laser first-use comparison failed; using standard attention")
                self.buffers.clear()
            result = reference
        return strategy.post_attention(result, request.reverse)
