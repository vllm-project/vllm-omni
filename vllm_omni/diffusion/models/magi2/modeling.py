# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Native MAGI-2 diffusion transformer (the released ``sand-ai/MAGI-2`` checkpoint).

Adapted from SandAI's MAGI-2 inference implementation. One sequence of tokens
(video, audio, text, references) runs through ``num_layers`` layers. Every layer
keeps ``num_streams`` residual streams (manifold-constrained hyper-connections,
mHC) and has

* attention: dense grouped-query attention over every valid token, with a
  sigmoid output gate and attention sinks;
* an MLP: a dense SwiGLU MLP in the first and last layers, a multi-head MoE in
  the others.

Layers listed in ``multimodal_layers`` keep one weight per modality (video,
audio, text) for their norms and projections.

Rows are split across SP ranks. TP shards projection weights and local
attention heads. Ulysses, Ring and AllGather-KV each operate inside SP.
Routed expert banks are partitioned once across TP × SP: each TP rank owns
a contiguous band of MoE heads, subdivided among its SP peers. Parameter
names follow the released checkpoint.

This network is not the Preview network (``modeling_magi2.py``): the weight
layouts, the normalization convention and the mHC parameterization differ, so
the two share communication primitives and the grouped projection loader.

Deterministic execution with Ulysses and TP1 follows the reference
arithmetic. Tensor-parallel reductions and Ring softmax merging reorder
sums. The CUDA kernels in ``layers/cuda/{mhc,moe,row}_kernels.py`` can also
change the order of FP32 sums or round fewer intermediate results.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import cache, cached_property, partial
from typing import TYPE_CHECKING, Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.platforms import current_omni_platform

from . import execution_policy
from .attention_parallel import BaseParallel, BlockFn, distributed_attention
from .common_layers import Magi2GroupedLinear, ModalityDispatcher
from .configuration import Magi2Config, Magi2MoEConfig
from .layers import make_base_grouped_linear
from .parallel import (
    Magi2ParallelGroup,
    ep_dispatch,
    ep_undispatch,
    gather_sequence,
    get_magi2_ulysses_group,
    shard_sequence,
)
from .video_cache import VideoCache, VideoCachePlan

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionConfig
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    from .layers.musa.offline_int4 import Magi2Int4Checkpoint


VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3

CHECKPOINT_INDEX_FILE = "model.safetensors.index.json"
# Routed expert banks, head-major ``[num_heads * num_experts, ...]`` in the checkpoint.
EXPERT_WEIGHT_NAMES = ("W_gate_up", "W_down")
EXPERT_SCALE_NAMES = ("W_gate_up_scale_inv", "W_down_scale_inv")
EXPERT_BANK_NAMES = EXPERT_WEIGHT_NAMES + EXPERT_SCALE_NAMES
_ROUTER_ROW_NAMES = ("router.weight", "router.expert_bias")


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _optimized_kernels_enabled(x: torch.Tensor) -> bool:
    """Use fused eager CUDA / ROCm operations unless reference arithmetic is required."""
    return (
        x.is_cuda
        and not torch.compiler.is_compiling()
        and (current_omni_platform.is_cuda() or current_omni_platform.is_rocm())
        and not execution_policy.deterministic()
    )


def _use_musa_kernels(x: torch.Tensor) -> bool:
    return (
        x.device.type == "musa"
        and x.dtype == torch.bfloat16
        and os.getenv("MAGI2_DETERMINISTIC", "0") != "1"
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.compiler.is_compiling()
    )


def _npu_kernels_enabled() -> bool:
    return (
        os.getenv("MAGI2_DETERMINISTIC", "0") != "1"
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.compiler.is_compiling()
    )


def _use_npu_kernels(x: torch.Tensor) -> bool:
    return x.device.type == "npu" and x.dtype == torch.bfloat16 and _npu_kernels_enabled()


def _use_row_kernels(*tensors: torch.Tensor) -> bool:
    if _optimized_kernels_enabled(tensors[0]):
        from .layers.cuda.row_kernels import row_kernels_supported

        return row_kernels_supported(*tensors)
    # MUSA reuses the Triton row kernels; grid.x tops out at 65535 there.
    return HAS_TRITON and all(
        _use_musa_kernels(x)
        and x.ndim in (2, 3)
        and x.is_contiguous()
        and x.shape[0] <= 65535
        and (x.ndim == 2 or not (x.shape[-1] & (x.shape[-1] - 1)))
        for x in tensors
    )


def _run_module(module: nn.Module, pending: list[torch.Tensor], *args: object) -> torch.Tensor:
    """Call a module while passing a one-slot holder for its input tensor.

    ``nn.Module.__call__`` keeps the positional arguments alive for the duration
    of ``forward``. On a resident model that pins the previous residual stream
    (several GiB) through every layer. Passing the tensor inside a list lets the
    callee pop it so no caller frame retains it after the callee switches to a
    new stream. Hooked modules (for example layerwise offload) keep the normal
    dispatch path.
    """
    if (
        module._forward_pre_hooks
        or module._forward_hooks
        or getattr(module, "_hook_registry", None) is not None
        or "forward" in vars(module)
    ):
        return module(pending.pop(), *args)
    return module(pending, *args)


class _ModalitySizes(list[int]):
    """Modality slice lengths with device-resident counts for fused projections."""

    def __init__(self, counts: torch.Tensor) -> None:
        super().__init__(counts.tolist())
        self.npu_group_counts = counts
        self.group_size = counts.to(torch.int32)


class ForwardContext:
    """This rank's rows of one forward.

    Inside the layers the rows are sorted by modality (video, audio, text), so
    a per-modality weight applies to a contiguous slice; ``sizes`` are the
    slice lengths. ``split_sizes`` are every rank's row counts; the first
    ``valid`` rows of the whole sequence are tokens, the rest padding.
    """

    def __init__(self, modality: torch.Tensor, valid: int, split_sizes: list[int], video_rows: int = 0) -> None:
        self.video_rows = video_rows
        self.step_index = -1
        self.video_cache: VideoCache | None = None
        self.capture_kv: tuple[VideoCache, int] | None = None
        self.replay_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        self.video_grid: tuple[int, int, int] | None = None
        self.image_spans: list[dict[str, object]] = []
        self.ref_video_spans: list[dict[str, object]] = []
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = _ModalitySizes(torch.bincount(modality, minlength=NUM_MODALITY))
        # Modality of every sorted row, for kernels that pick a per-modality weight by row.
        self.groups = modality[self.perm].to(torch.int32)
        self.modality = modality
        self.freqs_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.valid = valid
        self.split_sizes = split_sizes

    @cached_property
    def seq_runs(self) -> list[tuple[int, int]]:
        """Contiguous modality runs in sequence order, needed only for per-modality NPU Q/K norms."""
        kinds, lengths = torch.unique_consecutive(self.modality.cpu(), return_counts=True)
        return list(zip(kinds.tolist(), lengths.tolist(), strict=True))


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    sizes: list[int],
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """RMSNorm over the last dim in fp32, unscaled if ``weight`` is None.

    A weight of several modalities ``[E * dim]`` applies to the modality-sorted
    rows of ``x`` by ``sizes``.
    """

    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return t.to(out_dtype)
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] > 1:
        w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0, output_size=x.shape[0])
        w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (t * w).to(out_dtype)


class Magi2RMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        num_modality: int = 1,
        out_dtype: torch.dtype | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_modality, self.out_dtype, self.eps = num_modality, out_dtype, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        if x.ndim == 2 and self.out_dtype in (None, x.dtype) and _use_row_kernels(x):
            from .layers.cuda.row_kernels import rms_norm_rows

            return rms_norm_rows(x, self.weight, sizes, self.eps)
        if _use_npu_kernels(x) and self.num_modality in (1, NUM_MODALITY):
            from .layers.npu.normalization import MultiModalityRMSNorm

            return MultiModalityRMSNorm.forward_sorted(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class _GroupedLinearMethod(Protocol):
    def apply(
        self, layer: Magi2GroupedLinear, x: torch.Tensor, sizes: ModalityDispatcher | list[int] | None
    ) -> torch.Tensor: ...


class Magi2GroupedLinear(Magi2GroupedLinear):
    """A bias-free linear with one weight per modality (``[E * out, in]``) over modality-sorted rows."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        *,
        tp_group: Magi2ParallelGroup | None = None,
        parallel_mode: str | None = None,
        splits: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            num_experts=num_modality,
            dtype=dtype,
            parallel_mode=parallel_mode,
            qkv_splits=splits,
            tp_group=tp_group or Magi2ParallelGroup(None, 1, 0),
        )
        self.num_modality = num_modality
        self.quant_method: _GroupedLinearMethod | None = None

    def shard_checkpoint_weight(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        expected = (self.num_experts * self.out_features, self.in_features)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(
                f"MAGI-2 needs a global projection of shape {expected}, got {tuple(checkpoint_tensor.shape)}"
            )
        return super().shard_checkpoint_weight(checkpoint_tensor)

    def forward(
        self, tensor: torch.Tensor, modality_dispatcher: ModalityDispatcher | list[int] | None = None
    ) -> torch.Tensor:
        if self.quant_method is not None:
            return self.quant_method.apply(self, tensor, modality_dispatcher)
        return grouped_projection(
            tensor, self.weight, self.num_modality, modality_dispatcher, self.parallel_mode, self.tp_group
        )


def grouped_projection(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    num_modality: int,
    modality_dispatcher: ModalityDispatcher | list[int] | None,
    parallel_mode: str | None,
    tp_group: Magi2ParallelGroup,
) -> torch.Tensor:
    """Apply the same rank-local projection to both native and merged weights."""
    reduce = parallel_mode == "row" and tp_group.world_size > 1
    if num_modality == 1 and not reduce:
        return F.linear(tensor, weight)
    if num_modality == 1:
        sizes = [tensor.shape[0]]
    elif modality_dispatcher is None:
        raise ValueError("a per-modality linear needs the modality slice sizes")
    else:
        sizes = modality_dispatcher if isinstance(modality_dispatcher, list) else modality_dispatcher.group_size_cpu
    weight = weight.view(num_modality, -1, weight.shape[1])
    out = tensor.new_empty((tensor.shape[0], weight.shape[1]), dtype=torch.float32 if reduce else tensor.dtype)
    for index, (rows, out_rows) in enumerate(zip(tensor.split(sizes), out.split(sizes))):
        if not rows.shape[0]:
            continue
        w = weight[index].t()
        if reduce and rows.dtype != out.dtype:
            if rows.is_cuda:
                torch.mm(rows, w, out_dtype=torch.float32, out=out_rows)
            else:
                torch.mm(rows.float(), w.float(), out=out_rows)
        else:
            torch.mm(rows, w, out=out_rows)
    if reduce:
        dist.all_reduce(out, group=tp_group.group)
    return out.to(tensor.dtype)


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU, in fp32."""

    gate, linear = gate.float().clamp(max=7.0), linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu7_pair` of ``[gate | linear]`` features.

    The released MAGI-2 stores the gate columns before the linear columns; the
    Preview checkpoint interleaves them (``vllm_omni.diffusion.layers.swiglu7``).
    """

    return swiglu7_pair(*x.chunk(2, dim=-1))


def swiglu7_cast(x: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu7` rounded to the dtype of ``x``."""

    if x.ndim == 2 and _use_row_kernels(x):
        from .layers.cuda.row_kernels import swiglu7_rows

        return swiglu7_rows(x)
    return swiglu7(x).to(x.dtype)


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``rope.shape[-1]`` features of ``x`` ``[rows, heads, head_dim]`` by each row's [sin | cos]."""

    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def _torch_attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable grouped-query attention returning ``(out [S, H, D], lse [H, S] fp32)``.

    Like FlashAttention, the output is rounded to the query dtype before the
    caller applies the sink correction.
    """

    rows, heads, dim = q.shape
    repeat = heads // k.shape[1]
    k_full = k.float().repeat_interleave(repeat, dim=1)
    v_full = v.float().repeat_interleave(repeat, dim=1)
    out = torch.empty(rows, heads, dim, dtype=q.dtype, device=q.device)
    lse = torch.empty(heads, rows, dtype=torch.float32, device=q.device)
    scale = dim**-0.5
    for start in range(0, rows, query_chunk_size):
        scores = torch.einsum("qhd,khd->hqk", q[start : start + query_chunk_size].float(), k_full) * scale
        lse[:, start : start + query_chunk_size] = torch.logsumexp(scores, dim=-1)
        out[start : start + query_chunk_size] = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_full)
    return out, lse


def _attention_block(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-causal attention on a possibly rectangular query/key partition."""
    if q.is_cuda and current_omni_platform.is_cuda():
        from vllm_omni.diffusion.attention.backends.utils.fa import vllm_flash_attn_varlen_with_lse

        from .layers.cuda.attention_ops import base_flash_attn_version

        deterministic = execution_policy.deterministic()
        version = base_flash_attn_version(deterministic=deterministic)
        bounds = torch.arange(0, 2 * q.shape[0], q.shape[0], device=q.device, dtype=torch.int32)
        kv_bounds = bounds
        if k.shape[0] != q.shape[0]:
            kv_bounds = torch.arange(0, 2 * k.shape[0], k.shape[0], device=k.device, dtype=torch.int32)
        return vllm_flash_attn_varlen_with_lse(
            q,
            k,
            v,
            cu_seqlens_q=bounds,
            cu_seqlens_k=kv_bounds,
            max_seqlen_q=q.shape[0],
            max_seqlen_k=k.shape[0],
            softmax_scale=q.shape[-1] ** -0.5,
            deterministic=deterministic,
            fa_version=version,
            # Hopper FA3 split-KV with one split is ~9% faster on MAGI-2's
            # long grouped-query rows and is bitwise identical to auto splits.
            num_splits=1 if version == 3 else 0,
        )
    if q.is_cuda and current_omni_platform.is_rocm() and not execution_policy.deterministic():
        from .layers.rocm.attention_ops import attention_with_lse

        result = attention_with_lse(q, k, v)
        if result is not None:
            return result
    if _use_musa_kernels(q):
        from .layers.musa.attention_ops import attention_with_lse

        result = attention_with_lse(q, k, v)
        if result is not None:
            return result
    if _use_npu_kernels(q) and q.size(-1) == 128 and q.size(1) == k.size(1) * 8:
        from .layers.npu.attention_ops import attention_with_lse

        return attention_with_lse(q, k, v)
    if q.device.type == "xpu":
        from .layers.xpu.attention_ops import attention_with_lse

        return attention_with_lse(q, k, v)
    return _torch_attention_with_lse(q, k, v)


def attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    block: BlockFn | None = None,
) -> torch.Tensor:
    """Softmax attention of every one of the first ``valid`` rows over the same rows.

    ``q`` is ``[S, H, D]`` and ``k`` / ``v`` are ``[S, G, D]`` bf16 (``G``
    divides ``H``: grouped-query attention); ``sinks`` are ``[H]`` fp32 logits
    that join every row's softmax but carry no value. Padding rows output zeros.

    A sink only rescales a row's output: by softmax mass
    ``exp(lse) / (exp(lse) + exp(sink))``, i.e. ``sigmoid(lse - sink)``, from the
    log-sum-exp FlashAttention returns.
    """

    rows, heads, dim = q.shape
    if valid == 0:
        return q.new_zeros(rows, heads, dim)
    if block is None:
        block = _attention_block
    out, lse = block(q[:valid], k[:valid], v[:valid])
    return _scale_sink(out, lse, sinks, q)


def _scale_sink(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    rows, heads, dim = q.shape
    valid = len(out)
    weight = torch.sigmoid(lse.float().T - sinks.float())
    if _use_row_kernels(out):
        from .layers.cuda.row_kernels import scale_rows

        result = q.new_empty(rows, heads, dim)
        scale_rows(out, weight, out=result)
        result[valid:] = 0
        return result
    out = (out.float() * weight[..., None]).to(q.dtype)
    if valid == rows:
        return out
    return torch.cat([out, out.new_zeros(rows - valid, heads, dim)])


class Magi2AttentionKernel(nn.Module):
    """Model kernel behind the shared diffusion ``Attention`` contract.

    It owns the Ulysses exchange (this rank's rows of every head <-> every row
    of this rank's heads), the sink correction and the padding rows.
    """

    def __init__(self, layout: BaseParallel | None = None, *, sage_attention: bool = False) -> None:
        super().__init__()
        self.layout = layout
        self.sparse_window = 0
        self.approximate: Callable | None = None
        self.sol_dense_steps = 0
        self.rainfusion_config: RainFusionConfig | None = None
        self.sage_attention = sage_attention

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            raise ValueError("MAGI-2 attention requires attention metadata")
        sinks = attn_metadata.extra["magi2_sinks"]
        valid = int(attn_metadata.extra["magi2_valid"])
        layout = self.layout or BaseParallel.resolve(get_magi2_ulysses_group(), None)
        attend = attention_with_sinks
        overlap_key = ()
        block = _attention_block
        rainfusion = self.rainfusion_config
        capture = attn_metadata.extra.get("magi2_capture_kv")
        replay = attn_metadata.extra.get("magi2_replay_kv")
        if replay is not None:

            def replay_attention(q, k, v, sink, length):
                video_k, video_v = replay
                out, lse = _attention_block(
                    q[:length], torch.cat((video_k, k[:length])), torch.cat((video_v, v[:length]))
                )
                return _scale_sink(out, lse, sink, q)

            attend = replay_attention
        elif rainfusion is not None:
            if not _use_npu_kernels(query) or layout.outer.world_size > 1:
                raise ValueError("MAGI-2 RainFusion requires eager BF16 NPU kernels and pure Ulysses")
            from .layers.npu.attention_ops import rainfusion_with_lse

            grid = attn_metadata.extra.get("magi2_video_grid")
            if (
                valid
                and rainfusion.sparsity
                and (grid is None or math.prod(grid) != attn_metadata.extra.get("magi2_video_rows"))
            ):
                raise ValueError("MAGI-2 RainFusion requires the target video grid in sequence order")
            block = partial(
                rainfusion_with_lse,
                config=rainfusion,
                grid=grid,
                image_spans=attn_metadata.extra.get("magi2_image_spans"),
                ref_video_spans=attn_metadata.extra.get("magi2_ref_video_spans"),
            )
            attend = partial(attention_with_sinks, block=block)
        elif self.approximate is not None and attn_metadata.extra.get("magi2_step_index", 0) >= self.sol_dense_steps:
            if layout.outer.world_size > 1:
                raise ValueError("MAGI-2 approximate attention requires pure Ulysses")
            kernel = self.approximate
            video_rows = int(attn_metadata.extra["magi2_video_rows"])
            overlap_key = (kernel.__name__, video_rows)

            def approximate(q, k, v, sink, length):
                if length == 0:
                    return torch.zeros_like(q)
                out, lse = kernel(q[:length], k[:length], v[:length], video_rows)
                return _scale_sink(out, lse, sink, q)

            attend = approximate
        elif self.sparse_window:
            from .sparse import get_sparse_attention

            if layout.outer.world_size > 1:
                raise ValueError("MAGI-2 sparse attention requires pure Ulysses")
            video_rows = int(attn_metadata.extra["magi2_video_rows"])
            overlap_key = (self.sparse_window, video_rows)

            def sparse(q, k, v, sink, length):
                result = get_sparse_attention(q, k, v, sink, length, window=self.sparse_window, video_rows=video_rows)
                return result if result is not None else attention_with_sinks(q, k, v, sink, length)

            attend = sparse
        elif (
            self.sage_attention
            and current_omni_platform.is_musa()
            and not (layout.copy_engine or layout.overlap or layout.outer.world_size > 1)
        ):
            from .layers.musa.sage_attention_ops import (
                is_musa_sage_attention_enabled,
                sage_attention_with_sinks,
            )

            if is_musa_sage_attention_enabled(query):

                def sage(q, k, v, sink, length):
                    result = sage_attention_with_sinks(q, k, v, sink, length)
                    return result if result is not None else attention_with_sinks(q, k, v, sink, length)

                attend = sage
        if (
            self.sage_attention
            and current_omni_platform.is_musa()
            and capture is None
            and replay is None
            and self.rainfusion_config is None
            and self.approximate is None
            and not self.sparse_window
            and not (layout.copy_engine or layout.overlap or layout.outer.world_size > 1)
            and layout.ulysses.world_size > 1
            and valid > 0
            and not (layout.advanced and key.shape[1] % layout.ulysses.world_size)
        ):
            from .layers.musa.sage_ulysses_ops import (
                is_musa_sage_ulysses_enabled,
                ulysses_fp8_sage_attention_with_sink,
            )

            if is_musa_sage_ulysses_enabled(query):
                result = ulysses_fp8_sage_attention_with_sink(
                    query,
                    key,
                    value,
                    [query.shape[0]] * layout.ulysses.world_size,
                    sinks,
                    valid,
                    layout.ulysses,
                )
                if result is not None:
                    return result[:, : query.shape[1]]
        if capture is not None:
            compute = attend

            def capture_attention(q, k, v, sink, length):
                cache, index = capture
                cache.capture(index, k, v)
                return compute(q, k, v, sink, length)

            attend = capture_attention
        return distributed_attention(query, key, value, sinks, valid, layout, attend, block, overlap_key=overlap_key)


@cache
def _projection_stream(device: torch.device) -> torch.Stream:
    """One auxiliary stream per worker device, shared by all attention layers."""
    return torch.Stream(device=device)


class Magi2Attention(nn.Module):
    def __init__(self, config: Magi2Config, num_modality: int, layout: BaseParallel | None = None) -> None:
        super().__init__()
        layout = layout or BaseParallel.resolve(get_magi2_ulysses_group(), None)
        tp = layout.tp
        self._pack_world = (
            layout.ulysses.world_size
            if not layout.advanced and not layout.copy_engine and layout.outer.world_size == 1
            else 1
        )
        self._can_overlap_gate = layout.copy_engine and tp.world_size == 1 and not layout.overlap
        hidden, head_dim = config.hidden_size, config.head_dim
        q_size = config.num_heads_q * head_dim
        kv_size = config.num_heads_kv * head_dim
        self.num_heads_q = config.num_heads_q // tp.world_size
        self.num_heads_kv = config.num_heads_kv // tp.world_size
        self.head_dim = head_dim
        self.q_size, self.kv_size = self.num_heads_q * head_dim, self.num_heads_kv * head_dim
        self.pre_norm = Magi2RMSNorm(hidden, num_modality)
        weight_dtype = torch.float8_e4m3fn if config.moe.offline_fp8_block128 else torch.bfloat16
        self.linear_g = Magi2GroupedLinear(
            hidden, config.num_heads_q, num_modality, dtype=torch.float32, tp_group=tp, parallel_mode="column"
        )
        self.linear_qkv = make_base_grouped_linear(
            hidden,
            q_size + 2 * kv_size,
            num_modality,
            dtype=weight_dtype,
            tp_group=tp,
            parallel_mode="column",
            splits=(q_size, kv_size, kv_size),
        )
        self.linear_proj = make_base_grouped_linear(
            q_size,
            hidden,
            num_modality,
            dtype=weight_dtype,
            tp_group=tp,
            parallel_mode="row",
        )
        self.sinks = nn.Parameter(torch.empty(config.num_heads_q, dtype=torch.float32))
        self.q_norm = Magi2RMSNorm(head_dim, num_modality, out_dtype=torch.float32)
        self.k_norm = Magi2RMSNorm(head_dim, num_modality, out_dtype=torch.float32)
        # Learned sink logits, padding rows and the head exchange need a model
        # kernel. Routing it through the framework Attention layer keeps
        # dispatch ownership shared, as the Preview network does.
        self.packed_attention = Attention(
            num_heads=self.num_heads_q,
            num_kv_heads=self.num_heads_kv,
            head_size=head_dim,
            causal=False,
            softmax_scale=head_dim**-0.5,
            qkv_layout="THD",
            skip_sequence_parallel=True,
            disable_kv_quant=True,
            custom_attention=Magi2AttentionKernel(
                layout,
                sage_attention=config.moe.offline_fp8_block128 and current_omni_platform.is_musa(),
            ),
        )

    def _inputs(
        self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return sequence-ordered QKV and modality-ordered inputs to the output gate."""

        rows, heads, groups, dim = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes)
        qkv = self.linear_qkv(x, ctx.sizes)
        if _use_npu_kernels(qkv):
            from .layers.npu.norm_rope import (
                npu_fused_norm_rope,
                npu_fused_norm_rope_supported,
                npu_qk_norm_in_sequence_order,
            )

            qkv = qkv[ctx.inv_perm].view(rows, heads + 2 * groups, dim)
            if npu_fused_norm_rope_supported(self, qkv, rope):
                q, k, v = npu_fused_norm_rope(self, qkv, rope, ctx)
                return q, k, v, x

            q, k, v = qkv.split([heads, groups, groups], dim=1)
            q = npu_qk_norm_in_sequence_order(q, self.q_norm, ctx)
            k = npu_qk_norm_in_sequence_order(k, self.k_norm, ctx)
            return apply_rope(q, rope), apply_rope(k, rope), v.contiguous(), x

        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
        q, k = q.reshape(rows, heads, dim), k.reshape(rows, groups, dim)
        # Norms run in the modality order, RoPE and attention in the sequence order.
        world = self._pack_world
        if (
            _use_musa_kernels(qkv)
            and world > 1
            and dim == 128
            and rows > 0
            and heads % world == groups % world == 0
            and self.q_norm.eps == self.k_norm.eps
            and rope.shape == (rows, 96)
        ):
            from .layers.musa.tilelang_ops import tl_qkv_norm_rope_ulysses_pack

            counts = (heads // world, groups // world, groups // world)
            packed = qkv.new_empty(world, rows, sum(counts), dim)
            # MAGI-2 norm gamma is already the multiplier. Preview stores gamma - 1.
            if tl_qkv_norm_rope_ulysses_pack(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                ctx.inv_perm,
                ctx.groups,
                rope,
                packed,
                world_size=world,
                hq_local=counts[0],
                hkv_local=counts[1],
                num_modality=self.q_norm.num_modality,
                eps=self.q_norm.eps,
            ):
                # Normalize the rank-major pack to the standard [rows, heads, width] contract.
                q, k, v = (tensor.flatten(1, 2) for tensor in packed.transpose(0, 1).split(counts, dim=2))
                return q, k, v, x
        use_row_kernels = _use_row_kernels(q, k)
        if use_row_kernels:
            from .layers.cuda.row_kernels import norm_permute_rope

            q = norm_permute_rope(q, self.q_norm.weight, ctx.groups, ctx.inv_perm, rope, self.q_norm.eps)
            k = norm_permute_rope(k, self.k_norm.weight, ctx.groups, ctx.inv_perm, rope, self.k_norm.eps)
        else:
            q = apply_rope(self.q_norm(q, ctx.sizes)[ctx.inv_perm], rope)
            k = apply_rope(self.k_norm(k, ctx.sizes)[ctx.inv_perm], rope)
        return q, k, v.reshape(rows, groups, dim)[ctx.inv_perm], x

    def _output(self, out: torch.Tensor, gate: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        """Attention output in the sequence order -> gated and projected, in the modality order."""

        gate = torch.sigmoid(gate).view(out.shape[0], self.num_heads_q).float()
        if _use_row_kernels(out):
            from .layers.cuda.row_kernels import scale_rows

            out = scale_rows(out, gate, ctx.perm).flatten(1)
        else:
            out = (out[ctx.perm].float() * gate[..., None]).flatten(1).bfloat16()
        return self.linear_proj(out, ctx.sizes)

    def forward(self, x: torch.Tensor | list, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(x, list):
            x = x.pop()
        device = x.device
        q, k, v, normalized = self._inputs(x, rope, ctx)
        del x
        stream = None
        try:
            if (
                self._can_overlap_gate
                and _optimized_kernels_enabled(normalized)
                and torch.is_inference_mode_enabled()
                and not current_omni_platform.is_graph_capturing()
            ):
                from .layers.cuda.row_kernels import widen_rows

                current = torch.accelerator.current_stream(device)
                stream = _projection_stream(device)
                stream.wait_stream(current)
                normalized.record_stream(stream)
                with stream:
                    gate = self.linear_g(widen_rows(normalized), ctx.sizes)
                gate.record_stream(current)
            else:
                gate = self.linear_g(normalized.float(), ctx.sizes)
            del normalized
            out = self.packed_attention(
                q,
                k,
                v,
                AttentionMetadata(
                    extra={
                        "magi2_sinks": self.sinks.chunk(self.linear_g.tp_group.world_size)[self.linear_g.tp_group.rank],
                        "magi2_video_rows": ctx.video_rows,
                        "magi2_step_index": ctx.step_index,
                        "magi2_capture_kv": ctx.capture_kv,
                        "magi2_replay_kv": ctx.replay_kv,
                        "magi2_video_grid": ctx.video_grid,
                        "magi2_image_spans": ctx.image_spans,
                        "magi2_ref_video_spans": ctx.ref_video_spans,
                        "magi2_valid": ctx.valid,
                        "magi2_split_sizes": ctx.split_sizes,
                    }
                ),
            )
        finally:
            if stream is not None:
                current.wait_stream(stream)
        return self._output(out, gate, ctx)


# ---------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------


class Magi2MLP(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        num_modality: int,
        tp: Magi2ParallelGroup | None = None,
        weight_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.pre_norm = Magi2RMSNorm(hidden, num_modality)
        linear = partial(make_base_grouped_linear, dtype=weight_dtype, w8a8=False)
        self.gate_up_proj = linear(
            hidden,
            2 * intermediate,
            num_modality,
            tp_group=tp,
            parallel_mode="column",
            splits=(intermediate, intermediate),
        )
        self.down_proj = linear(intermediate, hidden, num_modality, tp_group=tp, parallel_mode="row")

    def forward(self, x: torch.Tensor | list, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(x, list):
            x = x.pop()
        x = self.pre_norm(x, ctx.sizes)
        gate_up = self.gate_up_proj(x, ctx.sizes)
        del x
        activated = swiglu7_cast(gate_up)
        del gate_up
        return self.down_proj(activated, ctx.sizes)


# Below this many tokens the per-expert loop is as fast as the grouped kernels.
_ROUTED_KERNEL_MIN_TOKENS = 4096


class Magi2MultiHeadMoE(nn.Module):
    """Routed experts.

    The input ``[rows, hidden]`` is split into ``num_heads`` heads of
    ``d_head`` features; each head picks ``top_k`` of its own ``num_experts``
    experts by a sigmoid router (an expert bias steers the choice, not the
    weights) and sums their SwiGLU outputs.

    Expert parallel: the heads, padded with zero heads to a multiple of the
    group size, are split over the ranks; the router holds every head, the
    expert weights only this rank's heads.
    """

    def __init__(
        self,
        hidden: int,
        config: Magi2MoEConfig,
        *,
        ep_group: Magi2ParallelGroup | None = None,
        copy_engine: bool = False,
        tp_group: Magi2ParallelGroup | None = None,
    ) -> None:
        super().__init__()
        if hidden % config.num_heads:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.ep_group = ep_group or get_magi2_ulysses_group()
        self.copy_engine = copy_engine
        world_size, rank = self.ep_group.world_size, self.ep_group.rank
        self.num_heads, self.num_experts, self.top_k = config.num_heads, config.num_experts, config.top_k
        self.route_scale = config.route_scale
        self.chunk_rows = config.chunk_rows
        self.d_head, self.d_expert = hidden // config.num_heads, config.expert_intermediate_size
        tp = tp_group or Magi2ParallelGroup(None, 1, 0)
        self.tp_heads = self.num_heads // tp.world_size
        self.padded_heads = math.ceil(self.tp_heads / world_size) * world_size
        self.local_heads = self.padded_heads // world_size
        self.head_start = tp.rank * self.tp_heads + rank * self.local_heads
        self.head_stop = (tp.rank + 1) * self.tp_heads
        self.flashinfer: nn.Module | None = None

        local_experts = self.local_heads * self.num_experts
        self.router_rows = self.padded_heads * tp.world_size * self.num_experts
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(self.router_rows, self.d_head, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(self.router_rows, dtype=torch.float32))
        self.online_fp8 = config.online_fp8
        self.npu_precision_mode = config.npu_precision_mode
        dtype = (
            torch.float8_e4m3fn
            if (self.online_fp8 or config.online_mxfp8 or config.offline_fp8_block128)
            else torch.bfloat16
        )
        device = "cpu" if config.stage_experts_on_cpu else None
        if self.npu_precision_mode:
            device = "meta"
        self.W_gate_up = nn.Parameter(
            torch.empty(local_experts, 2 * self.d_expert, self.d_head, dtype=dtype, device=device)
        )
        self.W_down = nn.Parameter(torch.empty(local_experts, self.d_head, self.d_expert, dtype=dtype, device=device))
        if self.online_fp8:
            for key in EXPERT_WEIGHT_NAMES:
                shape = getattr(self, key).shape[:-1]
                self.register_buffer(f"{key}_scale", torch.empty(shape, dtype=torch.float32), persistent=False)
        elif config.online_mxfp8:
            for key in EXPERT_WEIGHT_NAMES:
                experts, outputs, inputs = getattr(self, key).shape
                scale = torch.empty(experts, outputs, inputs // 32, dtype=torch.float8_e8m0fnu)
                self.register_buffer(f"{key}_scale", scale, persistent=False)
        elif config.offline_fp8_block128:
            from .layers.musa.offline_fp8 import setup_offline_expert_scales

            setup_offline_expert_scales(self, sharded=self.ep_group.world_size > 1 or tp.world_size > 1)
        self.online_mxfp8 = config.online_mxfp8
        self._xpu_moe = None
        if self.ep_group.world_size > 1 or tp.world_size > 1:
            self.W_gate_up.mmap_weight_transform = self._slice_expert_bank
            self.W_down.mmap_weight_transform = self._slice_expert_bank
        if self.padded_heads * tp.world_size > self.num_heads:
            self.router.weight.mmap_weight_transform = self._pad_router_rows
            self.router.expert_bias.mmap_weight_transform = self._pad_router_rows

    def _pad_router_rows(self, source: torch.Tensor) -> torch.Tensor:
        self.check_global_rows(source.shape)
        return self.fit_rows(source, self.router_rows)

    def _slice_expert_bank(self, source: torch.Tensor) -> torch.Tensor:
        """Validate before slicing, including when the DLO planner passes a meta tensor."""
        self.check_global_rows(source.shape)
        first, last = self.checkpoint_rows("W_gate_up")
        return self.fit_rows(source[first:last], self.local_heads * self.num_experts)

    def check_global_rows(self, shape: tuple[int, ...] | list[int]) -> None:
        expected = self.num_heads * self.num_experts
        if not shape or shape[0] != expected:
            raise ValueError(f"MAGI-2 expected {expected} global expert rows, got shape {tuple(shape)}")

    @staticmethod
    def fit_rows(rows: torch.Tensor, size: int) -> torch.Tensor:
        """Only pad virtual heads, after validating the full source row count."""
        if rows.shape[0] < size:
            padded = rows.new_zeros(size, *rows.shape[1:])
            padded[: rows.shape[0]].copy_(rows)
            return padded
        return rows

    def checkpoint_rows(self, local_name: str) -> tuple[int, int]:
        """``[first, last)`` checkpoint rows of ``local_name`` this rank owns."""

        if local_name in _ROUTER_ROW_NAMES:
            first, last = 0, self.num_heads
        else:
            first = min(self.head_start, self.head_stop)
            last = min(self.head_start + self.local_heads, self.head_stop)
        return first * self.num_experts, last * self.num_experts

    def _expert_weights(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(gate [d, f], up [d, f], down [f, d]) of local expert ``index``."""

        f = self.d_expert
        gate_up = self.W_gate_up[index]
        down = self.W_down[index]
        if gate_up.dtype == torch.float8_e4m3fn and hasattr(self, "W_gate_up_scale"):
            gate_up = (gate_up.float() * self.W_gate_up_scale[index, :, None]).bfloat16()
            down = (down.float() * self.W_down_scale[index, :, None]).bfloat16()
        elif gate_up.dtype == torch.float8_e4m3fn and hasattr(self, "W_gate_up_scale_inv"):
            from .layers.musa.offline_fp8 import dequantize_expert_banks

            gate_up, down = dequantize_expert_banks(self, index, gate_up, down)
        return gate_up[:f].t(), gate_up[f:].t(), down.t()

    def _local_experts(self, x: torch.Tensor, video_rows: int | None = None) -> torch.Tensor:
        if self.flashinfer is not None:
            if not _optimized_kernels_enabled(x):
                raise RuntimeError("FlashInfer MAGI-2 experts require non-deterministic eager CUDA execution")
            if self.flashinfer.protected is not None:
                return self.flashinfer(x, video_rows=video_rows, route=self._route)
            return self.flashinfer(x)
        return self._experts(x, *self._route(x))

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x ``[S, lH, d]`` -> per local head the top-k (probs, expert ids), each ``[lH, S, top_k]``."""

        local_heads, experts = self.local_heads, self.num_experts
        rows = slice(self.head_start * experts, (self.head_start + local_heads) * experts)
        gate = self.router.weight[rows].view(local_heads, experts, self.d_head).float()
        bias = self.router.expert_bias[rows].view(local_heads, experts)
        if _optimized_kernels_enabled(x):
            # One kernel for sigmoid, biased top-k and the L1 norm. It picks
            # the same experts unless two biased scores tie within a few ULP.
            from .layers.cuda.mh_moe import compute_topk_probs_and_indices
            from .layers.cuda.row_kernels import widen_rows

            logits = torch.einsum("shd,hed->hse", widen_rows(x), gate)
            probs, ids = compute_topk_probs_and_indices(logits, self.top_k, expert_bias=bias)
            return probs * self.route_scale, ids
        logits = torch.einsum("shd,hed->hse", x.float(), gate)
        if _use_musa_kernels(x):
            from .layers.musa.tilelang_ops import tl_route_topk_token_major_fused

            shape = (x.shape[0], local_heads, self.top_k)
            weights = logits.new_empty(shape)
            indices = logits.new_empty(shape, dtype=torch.int32)
            if tl_route_topk_token_major_fused(
                logits.contiguous(),
                self.top_k,
                dense_bias=bias.contiguous(),
                weights_out=weights,
                route_ids_out=indices,
                hist_buf=None,
                route_norm=True,
                norm_eps=1e-12,
                route_scale=self.route_scale,
            ):
                # Preview emits global expert indices. MAGI-2 expects head-local indices.
                offsets = torch.arange(local_heads, device=x.device, dtype=torch.int32) * experts
                return weights.transpose(0, 1), (indices - offsets[None, :, None]).transpose(0, 1)
        scores = torch.sigmoid(logits)
        biased = scores + bias.view(local_heads, 1, experts)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Weighted sum of every token's routed experts."""

        if self._use_routed_kernels(x):
            from .layers.cuda.moe_kernels import routed_experts

            return routed_experts(
                x,
                probs,
                ids,
                self.W_gate_up,
                self.W_down,
                w_gate_up_scale=getattr(self, "W_gate_up_scale", None),
                w_down_scale=getattr(self, "W_down_scale", None),
            )
        if _use_musa_kernels(x) and self.head_start + self.local_heads <= self.head_stop:
            from .layers.musa.moe_ops import routed_experts

            result = routed_experts(
                x,
                probs,
                ids,
                self.W_gate_up,
                self.W_down,
                swiglu7_cast,
                gate_up_scale_inv=getattr(self, "W_gate_up_scale_inv", None),
                down_scale_inv=getattr(self, "W_down_scale_inv", None),
            )
            if result is not None:
                return result
        return self._experts_reference(x, probs, ids)

    def _use_routed_kernels(self, x: torch.Tensor) -> bool:
        """Whether the grouped-GEMM kernels replace the per-expert loop.

        They reorder the FP32 sums (and round fewer intermediates), so the
        result is not bit-identical to the loop. Deterministic mode
        keeps the loop, whose arithmetic is the reference's. Online FP8 scales
        the minimum token threshold down by ``8 * local_heads`` because the
        reference loop dequantizes each active expert individually in Python.
        """

        min_tokens = _ROUTED_KERNEL_MIN_TOKENS
        if self.online_fp8:
            min_tokens = max(1, min_tokens // (8 * max(1, self.local_heads)))
        if (
            not _optimized_kernels_enabled(x)
            or x.shape[0] < min_tokens
            or self.head_start + self.local_heads > self.head_stop
        ):
            return False
        from .layers.cuda.moe_kernels import routed_experts_supported

        return routed_experts_supported(
            x,
            self.W_gate_up,
            self.W_down,
            getattr(self, "W_gate_up_scale", None),
            getattr(self, "W_down_scale", None),
        )

    def _experts_reference(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """The reference arithmetic: one GEMM chain per expert, routes summed in sorted order."""

        rows, local_heads, d_head = x.shape
        out = torch.zeros(rows, local_heads, d_head, dtype=torch.float32, device=x.device)
        for head in range(local_heads):
            if self.head_start + head >= self.head_stop:
                continue
            flat = ids[head].flatten()
            order = torch.argsort(flat, stable=True)
            tokens = order // self.top_k
            weights = probs[head].flatten()[order]
            inputs = x[:, head].index_select(0, tokens)
            outputs = torch.empty_like(inputs)
            start = 0
            for expert, count in enumerate(torch.bincount(flat, minlength=self.num_experts).tolist()):
                if count:
                    w_gate, w_up, w_down = self._expert_weights(head * self.num_experts + expert)
                    expert_rows = inputs[start : start + count]
                    hidden = swiglu7_pair(expert_rows @ w_gate, expert_rows @ w_up).to(x.dtype)
                    outputs[start : start + count] = hidden @ w_down
                    start += count
            out[:, head].index_add_(0, tokens, outputs.float() * weights[:, None])
        return out.to(x.dtype)

    def supports_npu_experts(self) -> bool:
        """Check the local head layout independently of the expert weight format."""
        return (
            self.head_start + self.local_heads <= self.head_stop
            and self.d_head == 512
            and self.d_expert == 2048
            and self.top_k == 8
        )

    def pack_mxfp8_experts(self) -> None:
        """Rewrite the MXFP8 banks into the XPU kernel layout once. Host snapshots must be taken afterwards."""
        from .layers.xpu.moe_ops import build_fused_moe

        if self._xpu_moe is None:
            self._xpu_moe = build_fused_moe(
                self.W_gate_up, self.W_down, self.W_gate_up_scale, self.W_down_scale, self.top_k
            )

    def _xpu_experts(self, x: torch.Tensor) -> torch.Tensor:
        """Run the fused MoE. BF16 packs a copy per call because offload rebinds its banks in checkpoint layout."""
        from .layers.xpu.moe_ops import build_fused_moe, routed_experts

        if not self.online_mxfp8:
            moe = build_fused_moe(self.W_gate_up.detach(), self.W_down.detach(), None, None, self.top_k)
            return routed_experts(moe, x, *self._route(x), self.num_experts, False)
        self.pack_mxfp8_experts()
        return routed_experts(self._xpu_moe, x, *self._route(x), self.num_experts, True)

    def _use_npu_experts(self, x: torch.Tensor) -> bool:
        # Online FP8 needs the per-row scales applied by _expert_weights.
        return not (self.online_fp8 or self.online_mxfp8) and _use_npu_kernels(x) and self.supports_npu_experts()

    def forward(
        self, x: torch.Tensor, split_sizes: list[int] | None = None, *, video_rows: int | None = None
    ) -> torch.Tensor:
        rows = x.shape[0]
        heads = x.view(rows, self.tp_heads, self.d_head)
        if self.padded_heads > self.tp_heads:
            heads = torch.cat([heads, heads.new_zeros(rows, self.padded_heads - self.tp_heads, self.d_head)], dim=1)
        group = self.ep_group
        if self.copy_engine and group.world_size > 1:
            from vllm_omni.diffusion.distributed.a2a_permute import ulysses_o_rev, ulysses_qkv_fwd

            if split_sizes != [rows] * group.world_size or group.group is None:
                raise ValueError("MAGI-2 expert copy engine requires equal Ulysses splits")
            name = group.group.group_name
            width = 128 if self.d_head % 128 == 0 else self.d_head
            exchanged = ulysses_qkv_fwd(heads.reshape(1, rows, -1, width), name, group.world_size)
            heads = exchanged.reshape(rows * group.world_size, self.local_heads, self.d_head)
            out = self._local_experts(heads, video_rows)
            return ulysses_o_rev(out.reshape(1, rows * group.world_size, -1, width), name, group.world_size).reshape(
                rows, -1
            )
        if group.world_size > 1:
            heads = ep_dispatch(heads, group, split_sizes)
        if self._use_npu_experts(heads):
            from .layers.npu.mh_moe import routed_experts

            out = routed_experts(self, heads)
        elif heads.device.type == "xpu" and (self.online_mxfp8 or self.W_gate_up.dtype == torch.bfloat16):
            out = self._xpu_experts(heads)
        else:
            out = self._local_experts(heads, video_rows)
        if group.world_size > 1:
            out = ep_undispatch(out, group, split_sizes)
        return out[:, : self.tp_heads].reshape(rows, -1)


class Magi2MoELayer(nn.Module):
    """Routed experts (between ``split_linear`` and ``merge_linear``) plus a shared and a per-modality expert."""

    def __init__(self, config: Magi2Config, layout: BaseParallel | None = None) -> None:
        super().__init__()
        layout = layout or BaseParallel.resolve(get_magi2_ulysses_group(), None)
        tp = layout.tp
        self.use_mhmoe = False
        hidden, moe, mid = config.hidden_size, config.moe, config.moe_width
        weight_dtype = torch.float8_e4m3fn if config.moe.offline_fp8_block128 else torch.bfloat16
        self.pre_norm = Magi2RMSNorm(hidden, NUM_MODALITY)
        linear = partial(make_base_grouped_linear, dtype=weight_dtype, w8a8=False)
        self.split_linear = linear(hidden, mid, tp_group=tp, parallel_mode="column")
        self.merge_linear = linear(mid, hidden, tp_group=tp, parallel_mode="row")
        self.moe_mlp = Magi2MultiHeadMoE(mid, moe, ep_group=layout.sp, tp_group=tp, copy_engine=layout.copy_engine)
        shared, specific = moe.shared_expert_intermediate_size, moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = linear(
            hidden, 2 * shared, tp_group=tp, parallel_mode="column", splits=(shared, shared)
        )
        self.shared_down_proj = linear(shared, hidden, tp_group=tp, parallel_mode="row")
        self.modality_gate_up_proj = linear(
            hidden,
            2 * specific,
            NUM_MODALITY,
            tp_group=tp,
            parallel_mode="column",
            splits=(specific, specific),
        )
        self.modality_down_proj = linear(specific, hidden, NUM_MODALITY, tp_group=tp, parallel_mode="row")

    def forward(self, x: torch.Tensor | list, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(x, list):
            x = x.pop()
        x = self.pre_norm(x, ctx.sizes)
        if self.use_mhmoe and self.moe_mlp._use_npu_experts(x):
            from .layers.npu.mh_moe import fused_mhmoe

            return fused_mhmoe(self, x, ctx)
        if self.moe_mlp.npu_precision_mode:
            raise RuntimeError("MAGI-2 packed MX experts require the fused NPU MHMoE path")
        if self.moe_mlp.flashinfer is not None and self.moe_mlp.flashinfer.protected is not None:
            if not 0 <= ctx.video_rows <= ctx.valid:
                raise ValueError("MAGI-2 video prefix extends beyond valid tokens")
            routed = self.merge_linear(self.moe_mlp(self.split_linear(x), ctx.split_sizes, video_rows=ctx.video_rows))
        else:
            routed = self.merge_linear(self.moe_mlp(self.split_linear(x), ctx.split_sizes))
        shared = self.shared_down_proj(swiglu7_cast(self.shared_gate_up_proj(x)))
        specific = swiglu7_cast(self.modality_gate_up_proj(x, ctx.sizes))
        return routed + (shared + self.modality_down_proj(specific, ctx.sizes))


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------


def _use_npu_mhc_kernels(s: torch.Tensor) -> bool:
    if not _use_npu_kernels(s) or os.getenv("MAGI2_MHC_FUSION", "1") != "1":
        return False
    from .layers.npu.mhc_kernels import mhc_kernels_supported

    return mhc_kernels_supported(s)


def _use_mhc_kernels(s: torch.Tensor) -> bool:
    if _optimized_kernels_enabled(s):
        from .layers.cuda.mhc_kernels import mhc_kernels_supported

        return mhc_kernels_supported(s)
    # MUSA reuses the Triton mHC kernels; one program per row, grid.x tops out at 65535.
    return HAS_TRITON and _use_musa_kernels(s) and s.ndim == 3 and s.is_contiguous() and s.shape[0] <= 65535


_XPU_MHC_ROWS = 16384


def _mhc_slices(s: torch.Tensor) -> list[slice]:
    """Bound the FP32 copies of the streams on XPU, where TP keeps every row on each card."""
    step = _XPU_MHC_ROWS if s.device.type == "xpu" else max(1, s.shape[0])
    return [slice(start, start + step) for start in range(0, s.shape[0], step)]


class Magi2HyperConnection(nn.Module):
    """mHC around one branch.

    The ``n`` residual streams are mixed into the branch input (pre), and the
    branch output is spread back over them while the streams mix (post, res).
    One fp32 linear of the RMS-normalized streams gives the pre ``[n]``, post
    ``[n]`` and res ``[n * n]`` logits; res becomes a doubly stochastic mixing
    matrix by Sinkhorn.
    """

    def __init__(self, config: Magi2Config, num_modality: int) -> None:
        super().__init__()
        n = config.num_streams
        self.n = n
        self.sinkhorn_iterations = config.sinkhorn_iterations
        self.eps = config.sinkhorn_epsilon
        self.proj = Magi2GroupedLinear(n * config.hidden_size, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams ``s [T, n, c]`` -> (h_post ``[T, n]``, h_res ``[T, n, n]``, branch input ``[T, c]``)."""

        n = self.n
        use_npu = _use_npu_mhc_kernels(s)
        if use_npu and self.proj.num_modality == 1:
            from .layers.npu import mhc_kernels as npu_mhc

            weights, post, res = npu_mhc.mhc_pre(s, self.proj.weight, self.bias)
            m = self._sinkhorn(res, s.dtype, use_npu=use_npu)
            return post, m, npu_mhc.mhc_pre_mix(s, weights)

        fused = _use_mhc_kernels(s)
        if fused:
            from .layers.cuda.mhc_kernels import mhc_mean_square, mhc_pre_mix, mhc_sinkhorn

            # The norm is one scale per row: apply it to the logits, not to the streams.
            projected = None
            if s.device.type == "musa":
                from .layers.musa.mhc import mhc_project

                projected = mhc_project(s, self.proj)
            if projected is None:
                projection_input = torch.empty_like(s.flatten(1), dtype=torch.float32)
                mean = mhc_mean_square(s, cast_out=projection_input)
                logits = self.proj(projection_input, ctx.sizes)
                del projection_input
            else:
                mean, logits = projected
            h = logits * torch.rsqrt(mean + 1e-6)[:, None] + self.bias
        else:
            streams = s.flatten(1)
            if len(slices := _mhc_slices(s)) == 1:
                x = rms_norm(streams, None, [], 1e-6, torch.float32)
            else:
                x = torch.empty_like(streams, dtype=torch.float32)
                for part in slices:
                    x[part] = rms_norm(streams[part], None, [], 1e-6, torch.float32)
            h = self.proj(x, ctx.sizes) + self.bias
            del x
        pre, post, res = h.split([n, n, n * n], dim=-1)
        weights = torch.sigmoid(pre).to(s.dtype)
        if fused:
            m = mhc_sinkhorn(res, n, self.eps, self.sinkhorn_iterations, s.dtype)
            mixed = mhc_pre_mix(s, weights)
        else:
            m = self._sinkhorn(res, s.dtype, use_npu=use_npu)
            mixed = torch.empty_like(s[:, 0])
            for part in _mhc_slices(s):
                mixed[part] = torch.einsum("tn,tnc->tc", weights[part].float(), s[part].float()).to(s.dtype)
        return (2 * torch.sigmoid(post)).to(s.dtype), m, mixed

    def _sinkhorn(self, res: torch.Tensor, dtype: torch.dtype, *, use_npu: bool) -> torch.Tensor:
        if use_npu and 1 <= self.sinkhorn_iterations <= 100:
            from .layers.npu.mhc_kernels import mhc_sinkhorn

            return mhc_sinkhorn(res, self.n, self.eps, self.sinkhorn_iterations, dtype)

        m = torch.softmax(res.view(len(res), self.n, self.n), dim=-1) + self.eps
        for _ in range(self.sinkhorn_iterations):
            m = m / (m.sum(dim=-2, keepdim=True) + self.eps)
            m = m / (m.sum(dim=-1, keepdim=True) + self.eps)
        return m.to(dtype)

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if _use_mhc_kernels(s) and out.dtype == h_post.dtype == h_res.dtype == s.dtype:
            from .layers.cuda.mhc_kernels import mhc_post_mix

            return mhc_post_mix(s, out, h_post, h_res)
        if _use_npu_mhc_kernels(s) and out.dtype == h_post.dtype == h_res.dtype == s.dtype:
            from .layers.npu.mhc_kernels import mhc_post_mix

            return mhc_post_mix(s, out, h_post, h_res)
        if len(slices := _mhc_slices(s)) > 1:
            mixed = torch.empty_like(s)
            for part in slices:
                mixed[part] = Magi2HyperConnection.post(s[part], out[part], h_post[part], h_res[part])
            return mixed
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


class Magi2TransformerLayer(nn.Module):
    """Attention and MLP, each wrapped by a :class:`Magi2HyperConnection`."""

    def __init__(self, config: Magi2Config, layer_index: int, layout: BaseParallel) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_index in config.multimodal_layers else 1
        self.layer_index = layer_index
        self.n = config.num_streams
        self.attention = Magi2Attention(config, num_modality, layout)
        self.mlp: nn.Module
        if layer_index in config.moe.layers:
            self.mlp = Magi2MoELayer(config, layout)
        else:
            self.mlp = Magi2MLP(
                config.hidden_size,
                config.intermediate_size,
                num_modality,
                layout.tp,
                weight_dtype=torch.float8_e4m3fn if config.moe.offline_fp8_block128 else torch.bfloat16,
            )
        self.mhc_attn = Magi2HyperConnection(config, num_modality)
        self.mhc_mlp = Magi2HyperConnection(config, num_modality)

    def forward(self, hidden_states: torch.Tensor | list, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(hidden_states, list):
            hidden_states = hidden_states.pop()
        cache = ctx.video_cache
        if cache is not None:
            ctx.capture_kv = cache.before_layer(self.layer_index, ctx.step_index)
        rows = hidden_states.shape[0]
        s = hidden_states.view(rows, self.n, -1)
        del hidden_states
        h_post, h_res, branch = self.mhc_attn.pre(s, ctx)
        pending = [branch]
        del branch
        attention_out = _run_module(self.attention, pending, rope, ctx)
        ctx.capture_kv = None
        s = Magi2HyperConnection.post(s, attention_out, h_post, h_res)
        del h_post, h_res, attention_out
        h_post, h_res, branch = self.mhc_mlp.pre(s, ctx)
        pending = [branch]
        del branch
        mlp_out = _run_module(self.mlp, pending, ctx)
        s = Magi2HyperConnection.post(s, mlp_out, h_post, h_res)
        result = s.reshape(rows, -1)
        if cache is not None and self.layer_index == cache.plan.first - 1:
            cache.save_suffix(result, ctx.step_index)
        return result


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    """RoPE frequencies, always computed on the host.

    The reference builds them on the CPU. ``pow`` on an accelerator rounds a
    few of them one ULP differently, which is enough to move every rotated
    query and key, so a model built under an accelerator default device must
    not compute them there.
    """

    exponent = torch.arange(0, num_bands, dtype=torch.int64, device="cpu").to(torch.float32) / num_bands
    return (1.0 / (10000.0**exponent)).to(torch.get_default_device())


class Magi2FourierRope(nn.Module):
    """[sin | cos] RoPE features of every row's coordinates.

    3-axis coords ``[L, 9]``: (t, h, w, T, H, W, ref_T, ref_H, ref_W); 4-axis
    (multimodal) coords ``[L, 10]`` put a text-order position first. h and w are
    centred on the grid and every axis is rescaled from the grid size
    (T, H, W) to the reference size; the text position is used raw.
    """

    def __init__(self, rope_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.rope_dim, self.multimodal = rope_dim, multimodal
        self.register_buffer("bands", _freq_bands(rope_dim // 8), persistent=False)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        if coords.ndim != 2 or coords.shape[-1] != first + 9:
            raise ValueError(f"MAGI-2 coordinates must have shape [tokens, {first + 9}]")
        thw = coords[:, first : first + 3]
        sizes = coords[:, first + 3 : first + 6]
        refs = coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class Magi2PreAdapter(nn.Module):
    """Embeds every row by its modality into the ``num_streams * hidden`` wide residual (fp32 projections)."""

    def __init__(self, config: Magi2Config) -> None:
        super().__init__()
        self.width = config.virtual_width
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = Magi2FourierRope(config.rope_dim, config.use_multimodal_rope)

    def forward(self, x: torch.Tensor, text: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        """Project straight into modality order, keeping text in its original order."""

        out = torch.empty(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        outputs = out.split(ctx.sizes)
        indices = ctx.perm.split(ctx.sizes)
        if ctx.sizes[TEXT]:
            outputs[TEXT].copy_(self.text_embedder(text.float()))
        for kind, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            if ctx.sizes[kind]:
                outputs[kind].copy_(linear(x[indices[kind], : linear.in_features].float()))
        return out


class Magi2PostAdapter(nn.Module):
    """RMS-normalized video and audio rows through their final linears; other rows output zeros."""

    def __init__(self, config: Magi2Config) -> None:
        super().__init__()
        width = config.virtual_width
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        """Project sorted residuals and restore sequence order on the narrow output."""

        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        inputs = x.split(ctx.sizes)
        indices = ctx.perm.split(ctx.sizes)
        for kind, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            if not ctx.sizes[kind]:
                continue
            rows, target = inputs[kind], indices[kind]
            weight = linear.weight.float()
            chunk = rows.shape[0]
            if (
                rows.is_cuda
                and current_omni_platform.is_cuda()
                and current_omni_platform.get_device_total_memory(rows.get_device()) < (200 << 30)
            ):
                chunk = _POST_ADAPTER_ROW_CHUNK
            for start in range(0, rows.shape[0], chunk):
                stop = min(rows.shape[0], start + chunk)
                y = F.linear(rms_norm(rows[start:stop], None, [], 1e-6, torch.float32), weight)
                out[target[start:stop], : linear.out_features] = y
        return out


# Rows per FP32 RMSNorm tile in the post adapter so the full residual width
# never materializes as one FP32 tensor on a low-headroom device.
_POST_ADAPTER_ROW_CHUNK = 16384


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class Magi2TransformerBlock(nn.Module):
    def __init__(self, config: Magi2Config, layout: BaseParallel) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Magi2TransformerLayer(config, index, layout) for index in range(config.num_layers))

    def forward(self, hidden_states: torch.Tensor | list, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        if isinstance(hidden_states, list):
            hidden_states = hidden_states.pop()
        state = [hidden_states]
        del hidden_states
        for layer in self.layers:
            if type(layer) is Magi2TransformerLayer:
                state.append(_run_module(layer, state, rope, ctx))
            else:
                state.append(layer(state.pop(), rope, ctx))
        return state[0]

    def __iter__(self):
        return iter(self.layers)


class Magi2Transformer(nn.Module):
    """Native MAGI-2 DiT with the released checkpoint hierarchy."""

    int4_checkpoint: Magi2Int4Checkpoint | None = None

    def __init__(
        self, config: Magi2Config | None = None, *, parallel_config: DiffusionParallelConfig | None = None
    ) -> None:
        super().__init__()
        self.config = config or Magi2Config()
        self.video_cache_plan: VideoCachePlan | None = None
        self.config.validate()
        group = get_magi2_ulysses_group()
        self.layout = BaseParallel.resolve(group, parallel_config)
        if not self.layout.advanced and self.config.num_heads_kv % group.world_size:
            raise ValueError(
                f"MAGI-2 attention splits its {self.config.num_heads_kv} key / value heads over the sequence-"
                f"parallel ranks: use a degree that divides {self.config.num_heads_kv}, not {group.world_size}"
            )
        self.pre_adapter = Magi2PreAdapter(self.config)
        self.post_adapter = Magi2PostAdapter(self.config)
        self.block = Magi2TransformerBlock(self.config, self.layout)

    _layerwise_offload_blocks_attrs = ["block"]
    _hsdp_preserve_parameter_dtypes = True

    def _is_sharded_block(self, name: str, module: nn.Module) -> bool:
        if not isinstance(module, Magi2TransformerLayer):
            return False
        return self._shard_layer_limit == -1 or int(name.rsplit(".", 1)[1]) < self._shard_layer_limit

    def configure_hsdp(self, *, shard_layers: int, local_experts: bool) -> None:
        if shard_layers != -1 and not 1 <= shard_layers <= len(self.layers):
            raise ValueError(f"Invalid MAGI-2 HSDP layer count {shard_layers}")
        self._shard_layer_limit = shard_layers
        self._hsdp_shard_conditions = [self._is_sharded_block]
        ignored: list[str] = []
        for index, layer in enumerate(self.layers):
            prefix = f"block.layers.{index}"
            if not self._is_sharded_block(prefix, layer):
                ignored.append(prefix)
            elif local_experts and isinstance(layer.mlp, Magi2MoELayer):
                ignored.append(f"{prefix}.mlp.moe_mlp")
        self._hsdp_ignored_modules = ignored

    @property
    def layers(self) -> nn.ModuleList:
        return self.block.layers

    def prepare_metadata(
        self, coords: torch.Tensor, modality: torch.Tensor, valid: int, video_rows: int = 0
    ) -> tuple[ForwardContext, torch.Tensor, int, int]:
        """Compute request-scoped layout once; no mutable state on the model."""
        group = self.layout.sp
        total = modality.shape[0]
        if total % group.world_size:
            raise ValueError(f"{total} rows do not split evenly over {group.world_size} ranks")
        share = total // group.world_size
        start = group.rank * share
        end = start + share
        is_text = modality == TEXT
        ctx = ForwardContext(modality[start:end], valid, [share] * group.world_size, video_rows)
        if self.video_cache_plan is not None:
            ctx.video_cache = VideoCache(self, self.video_cache_plan, coords, modality, valid, video_rows)
        rope = self.pre_adapter.rope(coords[start:end])
        return ctx, rope, int(is_text[:start].sum()), int(is_text[:end].sum())

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
        *,
        video_rows: int = 0,
        packed_metadata: tuple[ForwardContext, torch.Tensor, int, int] | None = None,
    ) -> torch.Tensor:
        """One denoising forward on the whole sequence (the same on every rank).

        ``x`` ``[L, 64]`` fp32 video / audio latent rows (zeros elsewhere);
        ``text`` ``[n, text_in_channels]`` the features of the n TEXT rows in
        row order (zeros for padding); ``coords`` ``[L, 9 or 10]``;
        ``modality`` ``[L]``; ``time_features`` ``[L, time_channel_dim]``
        written over the first channels of the embedding. The first ``valid``
        rows are tokens, the rest padding, and ``L`` divides by the sequence-
        parallel degree. Returns ``[L, 64]`` fp32 (video rows use the first
        ``video_in_channels``).
        """

        group = self.layout.sp
        ctx, rope, first, last = packed_metadata or self.prepare_metadata(coords, modality, valid, video_rows)
        ctx.step_index += 1
        x, time_features = (shard_sequence(tensor, ctx.split_sizes, group)[0] for tensor in (x, time_features))
        hidden = self.pre_adapter(x, text[first:last], ctx)
        hidden[:, : time_features.shape[-1]] = time_features[ctx.perm].to(hidden.dtype)
        pending = [hidden]
        del hidden
        hidden = _run_module(self.block, pending, rope, ctx)
        return gather_sequence(self.post_adapter(hidden, ctx), ctx.split_sizes, group)

    # -- checkpoint loading -------------------------------------------------

    def _moe_owner(self, name: str) -> tuple[Magi2MultiHeadMoE, str] | None:
        """The MoE a state name belongs to and its name inside it, if any."""

        prefix, separator, local = name.partition(".moe_mlp.")
        if not separator:
            return None
        return self.get_submodule(prefix + ".moe_mlp"), local

    def _checkpoint_tensor(self, name: str, tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """A whole checkpoint tensor -> this rank's validated head or TP slice."""

        owner = self._moe_owner(name)
        if owner is not None and owner[1] in EXPERT_BANK_NAMES + _ROUTER_ROW_NAMES:
            moe, local = owner
            moe.check_global_rows(tensor.shape)
            first, last = moe.checkpoint_rows(local)
            return moe.fit_rows(tensor[first:last], target.shape[0])
        transform = getattr(target, "checkpoint_weight_transform", None)
        return transform(tensor) if transform is not None else tensor

    @torch.no_grad()
    def _copy_checked(self, name: str, tensor: torch.Tensor, target: torch.Tensor) -> None:
        if target.dtype == torch.float8_e4m3fn:
            owner = self._moe_owner(name)
            if (
                owner is not None
                and owner[1] in EXPERT_WEIGHT_NAMES
                and (owner[0].online_mxfp8 or hasattr(owner[0], "W_gate_up_scale"))
            ):
                from .weight_loading import load_fp8_bank, load_mxfp8_bank

                load = load_mxfp8_bank if owner[0].online_mxfp8 else load_fp8_bank
                load(target, getattr(owner[0], f"{owner[1]}_scale"), tensor)
                return
            if tensor.shape != target.shape or tensor.dtype != target.dtype:
                raise ValueError(
                    f"MAGI-2 FP8 weight {name!r}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, "
                    f"model {tuple(target.shape)} {target.dtype}"
                )
            target.copy_(tensor)
            return
        if tensor.shape != target.shape or tensor.dtype != target.dtype:
            raise ValueError(
                f"MAGI-2 weight {name!r}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, "
                f"model {tuple(target.shape)} {target.dtype}"
            )
        loader = getattr(target, "weight_loader", None)
        if loader is not None:
            loader(target, tensor)
        else:
            target.copy_(tensor)

    def expert_weight_names(self) -> list[str]:
        return [name for name in self.state_dict(keep_vars=True) if name.rpartition(".")[2] in EXPERT_BANK_NAMES]

    def load_expert_weights(self, checkpoint_dir: str, skip: Iterable[str] = ()) -> set[str]:
        """Read only this rank's rows of the routed expert banks from ``checkpoint_dir``.

        The banks are most of the checkpoint (about 26 GB per MoE layer) while
        a rank owns ``1 / world_size`` of them, so they are sliced on disk
        instead of being materialized whole on every rank.
        """

        from safetensors import safe_open

        if self.int4_checkpoint is not None:
            weight_map = self.int4_checkpoint.weight_map
        else:
            index_path = os.path.join(checkpoint_dir, CHECKPOINT_INDEX_FILE)
            if not os.path.isfile(index_path):
                raise FileNotFoundError(f"no {CHECKPOINT_INDEX_FILE} under {checkpoint_dir}")
            with open(index_path) as handle:
                weight_map = json.load(handle)["weight_map"]

        targets = self.state_dict(keep_vars=True)
        skipped = set(skip)
        names = [name for name in self.expert_weight_names() if name not in skipped]
        missing = sorted(name for name in names if name not in weight_map)
        if missing:
            raise KeyError(f"{len(missing)} MAGI-2 expert tensors missing from {checkpoint_dir}, e.g. {missing[:5]}")
        by_file: dict[str, list[str]] = defaultdict(list)
        for name in names:
            by_file[os.path.join(checkpoint_dir, weight_map[name])].append(name)
        for path, shard_names in sorted(by_file.items()):
            with safe_open(path, framework="pt") as handle:
                for name in shard_names:
                    target = targets[name]
                    moe, local = self._moe_owner(name)  # type: ignore[misc]
                    first, last = moe.checkpoint_rows(local)
                    if self.int4_checkpoint is not None and name in self.int4_checkpoint.packed_names:
                        self.int4_checkpoint.load_expert(
                            handle, name, target, first, last, moe.num_heads * moe.num_experts
                        )
                        continue
                    source = handle.get_slice(name)
                    moe.check_global_rows(source.get_shape())
                    rows = moe.fit_rows(source[first:last], target.shape[0])
                    self._copy_checked(name, rows, target)
        return set(names)

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        *,
        expert_checkpoint_dir: str | None = None,
    ) -> set[str]:
        """Strictly load the released checkpoint; every parameter and buffer must be found.

        ``weights`` yields whole checkpoint tensors. When
        ``expert_checkpoint_dir`` is given, expert banks ``weights`` did not
        yield are sliced from that directory (see :meth:`load_expert_weights`).
        """

        targets = self.state_dict(keep_vars=True)
        loaded: set[str] = set()
        if self.int4_checkpoint is not None:
            weights = self.int4_checkpoint.dense_weights(weights, targets)
        for raw_name, tensor in weights:
            name = raw_name.removeprefix("transformer.")
            if name not in targets:
                raise ValueError(f"unexpected MAGI-2 checkpoint weight {raw_name!r}")
            if name in loaded:
                raise ValueError(f"duplicate MAGI-2 checkpoint weight {raw_name!r}")
            target = targets[name]
            self._copy_checked(name, self._checkpoint_tensor(name, tensor, target), target)
            loaded.add(name)
        if expert_checkpoint_dir is not None:
            loaded |= self.load_expert_weights(expert_checkpoint_dir, skip=loaded)
        missing = set(targets) - loaded
        if missing:
            raise ValueError(f"MAGI-2 checkpoint is missing {len(missing)} weights: {sorted(missing)[:8]}")
        return loaded


__all__ = [
    "AUDIO",
    "CHECKPOINT_INDEX_FILE",
    "EXPERT_BANK_NAMES",
    "EXPERT_WEIGHT_NAMES",
    "Magi2Transformer",
    "TEXT",
    "VIDEO",
]
