# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Code2Wav CFM DiT block forward (~15 kernels vs ~47 eager ops per block)."""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops import qkv_head_layer_norm, residual_layer_norm
from ..ops.fused_cnn_cache import update_cnn_cache, update_layer_cnn_caches

# adaLN chunk order of ``DiTBlock.adaLN_modulation``.
_SHIFT_MSA, _SCALE_MSA, _GATE_MSA, _SHIFT_MLP, _SCALE_MLP, _GATE_MLP, _SHIFT_CONV, _SCALE_CONV, _GATE_CONV = range(9)


def supports_fused_body(estimator: nn.Module) -> bool:
    """Whether ``blocks_forward_chunk_fused`` computes this estimator's blocks."""
    blocks = getattr(estimator, "blocks", None)
    final_layer = getattr(estimator, "final_layer", None)
    if not blocks or not hasattr(estimator, "in_proj") or final_layer is None:
        return False
    if not isinstance(getattr(final_layer, "norm_final", None), nn.LayerNorm) or not hasattr(final_layer, "linear"):
        return False
    for block in blocks:
        attn = getattr(block, "attn", None)
        conv_block = getattr(getattr(block, "conv", None), "block", None)
        mlp = getattr(block, "mlp", None)
        if attn is None or conv_block is None or mlp is None:
            return False
        if not all(hasattr(attn, name) for name in ("to_q", "to_k", "to_v", "proj", "num_heads", "head_dim")):
            return False
        if not (isinstance(attn.q_norm, nn.LayerNorm) and isinstance(attn.k_norm, nn.LayerNorm)):
            return False
        if not all(isinstance(getattr(block, name, None), nn.LayerNorm) for name in ("norm1", "norm2", "norm3")):
            return False
        if len(conv_block) < 7 or not isinstance(conv_block[3], nn.LayerNorm) or not isinstance(conv_block[4], nn.Mish):
            return False
        for conv in (conv_block[1], conv_block[6]):
            if not isinstance(conv, nn.Conv1d) or conv.stride != (1,) or conv.dilation != (1,) or conv.groups != 1:
                return False
            if conv.padding != (0,) or conv.kernel_size[0] < 2:
                return False
        if not (hasattr(mlp, "fc1") and hasattr(mlp, "fc2") and isinstance(mlp.act, nn.GELU)):
            return False
        if not isinstance(getattr(mlp, "norm", nn.Identity()), nn.Identity):
            return False
    return True


def dit_modulation(estimator: nn.Module, time_embedding: torch.Tensor) -> torch.Tensor:
    """adaLN table ``(depth + 1, 9, C)`` for one timestep; scales stored as ``1 + scale``."""
    embedding = time_embedding.reshape(1, 1, -1)
    table = torch.stack([block.adaLN_modulation(embedding).reshape(9, -1) for block in estimator.blocks], dim=0)
    # Basic slicing avoids uploading an advanced-index tensor inside NPUGraph.
    # Each shift/scale/gate triple stores its scale at indices 1, 4 and 7.
    table[:, _SCALE_MSA::3].add_(1.0)
    final_shift, final_scale = estimator.final_layer.adaLN_modulation(embedding).reshape(2, -1)
    final = table.new_zeros((1, 9, int(table.shape[2])))
    # Where a block keeps its MSA shift/scale, so the last block's closing LayerNorm reads it like a next block.
    final[0, _SHIFT_MSA] = final_shift
    final[0, _SCALE_MSA] = final_scale + 1.0
    return torch.cat((table, final), dim=0).contiguous()


def _cached(module: nn.Module, key: str, sources: tuple[torch.Tensor | None, ...], build) -> Any:
    if any(t is not None and t.is_inference() for t in sources):
        # Inference tensors have no version counter to invalidate a packed copy.
        with torch.no_grad():
            return build()
    # Two views can share the first element and version but read different channels.
    version = tuple(
        None if t is None else (id(t), t.data_ptr(), t._version, t.dtype, t.device, tuple(t.shape), t.stride())
        for t in sources
    )
    cached = module.__dict__.get(key)
    if cached is None or cached[0] != version:
        cuda_src = next((t for t in sources if t is not None and t.is_cuda), None)
        is_capturing = False
        if cuda_src is not None:
            with torch.accelerator.device_index(cuda_src.device.index):
                is_capturing = torch.cuda.is_current_stream_capturing()
        with torch.no_grad():
            value = build()
        if is_capturing:
            return value
        cached = (version, value)
        module.__dict__[key] = cached
    return cached[1]


def _weight_t(linear: nn.Module) -> torch.Tensor:
    """Contiguous ``(K, N)`` transposed weight for strict-IEEE FP32 NN cuBLAS/CUTLASS SGEMM."""
    return _cached(linear, "_nn_weight_t", (linear.weight,), lambda: linear.weight.detach().t().contiguous())


def _linear_nn_fp32(rows: torch.Tensor, linear: nn.Module, bias: torch.Tensor | None) -> torch.Tensor:
    weight = linear.weight
    if (
        not torch.is_grad_enabled()
        and rows.is_cuda
        and rows.dtype == torch.float32
        and weight.is_cuda
        and weight.dtype == torch.float32
        and weight.device == rows.device
        and weight.ndim == 2
        and rows.ndim == 2
        and weight.shape[1] == rows.shape[1]
        and (
            bias is None
            or (
                bias.is_cuda
                and bias.dtype == torch.float32
                and bias.device == rows.device
                and bias.ndim == 1
                and bias.shape[0] == weight.shape[0]
            )
        )
    ):
        w_t = _weight_t(linear)
        return torch.mm(rows, w_t) if bias is None else torch.addmm(bias, rows, w_t)
    return F.linear(rows, weight, bias)


def packed_qkv(attn: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``[to_q; to_k; to_v]`` weight and bias as one projection, rebuilt only when a source changes."""
    weights = (attn.to_q.weight, attn.to_k.weight, attn.to_v.weight)
    biases = (attn.to_q.bias, attn.to_k.bias, attn.to_v.bias)

    def build():
        weight = torch.cat(weights, dim=0).contiguous()
        bias = None
        if any(b is not None for b in biases):
            bias = torch.cat([b if b is not None else w.new_zeros(w.shape[0]) for b, w in zip(biases, weights)])
        return weight, bias

    return _cached(attn, "_packed_qkv", (*weights, *biases), build)


def _packed_qkv_t(attn: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Contiguous ``(K, 3*N)`` packed QKV weight and bias for strict-IEEE FP32 NN SGEMM."""
    weights = (attn.to_q.weight, attn.to_k.weight, attn.to_v.weight)
    biases = (attn.to_q.bias, attn.to_k.bias, attn.to_v.bias)

    def build():
        weight_t = torch.cat(weights, dim=0).detach().t().contiguous()
        bias = None
        if any(b is not None for b in biases):
            bias = torch.cat([b if b is not None else w.new_zeros(w.shape[0]) for b, w in zip(biases, weights)])
        return weight_t, bias

    return _cached(attn, "_packed_qkv_t", (*weights, *biases), build)


def _conv_taps_weight(conv: nn.Conv1d) -> torch.Tensor:
    """``(C_out, C_in, K)`` -> ``(K * C_out, C_in)``: tap ``k`` is output rows ``[k*C_out, (k+1)*C_out)``."""
    return _cached(
        conv,
        "_fused_taps_weight",
        (conv.weight,),
        lambda: conv.weight.detach().permute(2, 0, 1).reshape(-1, conv.in_channels).contiguous(),
    )


def _conv_taps_weight_t(conv: nn.Conv1d) -> torch.Tensor:
    """Contiguous ``(C_in, K * C_out)`` conv-taps weight for strict-IEEE FP32 NN SGEMM."""
    return _cached(
        conv,
        "_fused_taps_weight_t",
        (conv.weight,),
        lambda: conv.weight.detach().permute(2, 0, 1).reshape(-1, conv.in_channels).t().contiguous(),
    )


def _conv_history(
    old_cache: torch.Tensor | None, rows: int, width: int, frames: int, channels: int, like: torch.Tensor
) -> torch.Tensor:
    """``(N, width + frames, C)``: the cached frames, then room for the current ones."""
    history = like.new_empty((rows, width + frames, channels))
    if old_cache is None:
        history[:, :width].zero_()
    else:
        history[:, :width].copy_(old_cache.transpose(1, 2))
    return history


def _stage_layer_histories(blocks, cnn_cache, x):
    """Pack the fixed causal prefixes once before the CUDA graph's layer loop."""
    if (
        not x.is_cuda
        or x.dtype not in (torch.float16, torch.float32)
        or torch.version.hip is not None
        or not isinstance(cnn_cache, torch.Tensor)
    ):
        return None
    rows, frames = x.shape[:2]
    if frames > 128:
        return None
    first = blocks[0].conv.block
    channels1, channels2, width = first[1].in_channels, first[6].in_channels, first[1].kernel_size[0] - 1
    if cnn_cache.shape != (len(blocks), rows, channels1 + channels2, width):
        return None
    if any(
        (b.conv.block[1].in_channels, b.conv.block[6].in_channels, b.conv.block[1].kernel_size[0] - 1)
        != (channels1, channels2, width)
        for b in blocks
    ):
        return None
    histories = []
    for previous in cnn_cache.split((channels1, channels2), dim=2):
        history = x.new_empty((len(blocks), rows, width + frames, previous.shape[2]))
        history[:, :, :width].copy_(previous.transpose(2, 3))
        histories.append(history)
    return histories


def causal_cache_index(lengths: torch.Tensor, width: int) -> torch.Tensor:
    """``(N, width)`` history frames that end each row's valid frames, for ``gather_causal_cache``."""
    return lengths[:, None] + torch.arange(width, device=lengths.device)[None, :]


def gather_causal_cache(history: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The ``index`` frames of ``history`` (N, width + T, C), as the (N, C, width) causal cache."""
    return history.gather(1, index[:, :, None].expand(-1, -1, int(history.shape[2]))).transpose(1, 2)


def _mlp(
    mlp: nn.Module,
    hidden: torch.Tensor,
    *,
    defer_bias: bool = False,
    use_nn_fp32: bool = False,
) -> torch.Tensor:
    rows = hidden.reshape(-1, int(hidden.shape[-1]))
    fc1_nn = (
        use_nn_fp32
        and not torch.is_grad_enabled()
        and rows.is_cuda
        and rows.dtype == torch.float32
        and mlp.fc1.weight.is_cuda
        and mlp.fc1.weight.dtype == torch.float32
        and mlp.fc1.weight.device == rows.device
        and mlp.fc1.weight.ndim == 2
        and rows.ndim == 2
        and mlp.fc1.weight.shape[1] == rows.shape[1]
        and (
            mlp.fc1.bias is None
            or (
                mlp.fc1.bias.is_cuda
                and mlp.fc1.bias.dtype == torch.float32
                and mlp.fc1.bias.device == rows.device
                and mlp.fc1.bias.ndim == 1
                and mlp.fc1.bias.shape[0] == mlp.fc1.weight.shape[0]
            )
        )
    )
    if mlp.act.approximate == "tanh" and rows.is_cuda and mlp.fc1.bias is not None:
        # cuBLASLt applies bias + tanh-GELU in the GEMM epilogue; contiguous (K, N)
        # avoids slow magma_sgemmEx_kernel on strict-IEEE FP32 batched DiT shapes.
        w1_t = _weight_t(mlp.fc1) if fc1_nn else mlp.fc1.weight.t()
        inner = torch._addmm_activation(mlp.fc1.bias, rows, w1_t, use_gelu=True)
    elif fc1_nn:
        inner = mlp.act(_linear_nn_fp32(rows, mlp.fc1, mlp.fc1.bias))
    else:
        inner = mlp.act(F.linear(rows, mlp.fc1.weight, mlp.fc1.bias))
    if use_nn_fp32:
        return _linear_nn_fp32(inner, mlp.fc2, None if defer_bias else mlp.fc2.bias).view(*hidden.shape[:-1], -1)
    return F.linear(inner, mlp.fc2.weight, None if defer_bias else mlp.fc2.bias).view(*hidden.shape[:-1], -1)


@functools.cache
def tiled_attention_supported(device_index: int) -> bool:
    """Use tiled FP32/FP16 attention on NVIDIA tensor cores (SM80+)."""
    return torch.version.hip is None and torch.cuda.get_device_capability(device_index) >= (8, 0)


def _attention(
    attn: nn.Module,
    hidden: torch.Tensor,
    att_cache: torch.Tensor | None,
    attn_mask: torch.Tensor | None,
    kv: torch.Tensor,
    slots: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    defer_bias: bool = False,
    mask_summary: torch.Tensor | None = None,
    key_tile_end: torch.Tensor | None = None,
    sdpa_plan: Any | None = None,
    use_nn_fp32: bool = False,
) -> torch.Tensor:
    """``attn.forward_chunk`` over ``hidden``, writing new keys/values into ``kv``."""
    batch, frames, _ = hidden.shape
    x2d = hidden.reshape(batch * frames, -1)
    qkv_weights = (attn.to_q.weight, attn.to_k.weight, attn.to_v.weight)
    qkv_biases = (attn.to_q.bias, attn.to_k.bias, attn.to_v.bias)
    if (
        use_nn_fp32
        and not torch.is_grad_enabled()
        and x2d.is_cuda
        and x2d.dtype == torch.float32
        and all(
            weight.is_cuda
            and weight.dtype == torch.float32
            and weight.device == x2d.device
            and weight.ndim == 2
            and weight.shape[1] == x2d.shape[1]
            for weight in qkv_weights
        )
        and all(
            bias is None
            or (
                bias.is_cuda
                and bias.dtype == torch.float32
                and bias.device == x2d.device
                and bias.ndim == 1
                and bias.shape[0] == weight.shape[0]
            )
            for bias, weight in zip(qkv_biases, qkv_weights, strict=True)
        )
    ):
        weight_t, bias = _packed_qkv_t(attn)
        qkv_2d = torch.mm(x2d, weight_t) if (defer_bias or bias is None) else torch.addmm(bias, x2d, weight_t)
        qkv = qkv_2d.view(batch, frames, -1)
    else:
        weight, bias = packed_qkv(attn)
        qkv = F.linear(x2d, weight, None if defer_bias else bias).view(batch, frames, -1)
    rows, positions = slots if slots is not None else (None, None)
    if slots is None:
        # ``att_cache`` behind the current frames: left where it is when it
        # already sits there (the Whole-Euler arena's aliasing), else copied once.
        # Both caches are split K/V ``(2, N, H, T, D)`` rows.
        cached = 0 if att_cache is None else int(att_cache.shape[-2])
        kv = kv[:, :, :, : frames + cached]
        behind = kv[:, :, :, frames:]
        if cached and (att_cache.data_ptr() != behind.data_ptr() or att_cache.stride() != behind.stride()):
            behind.copy_(att_cache)
    direct_qpool = (
        sdpa_plan is not None
        and sdpa_plan.mode == "qpool"
        and rows is not None
        and sdpa_plan.q_pool is not None
        and sdpa_plan.active_rows is not None
        and not torch.backends.cuda.matmul.allow_tf32
        and kv.dtype == qkv.dtype
    )
    q = qkv_head_layer_norm(
        qkv,
        kv,
        num_heads=int(attn.num_heads),
        head_dim=int(attn.head_dim),
        q_norm=attn.q_norm,
        k_norm=attn.k_norm,
        projection_bias=bias if defer_bias else None,
        rows=rows,
        positions=positions,
        q_pool=sdpa_plan.q_pool if direct_qpool else None,
        q_active_rows=sdpa_plan.active_rows if direct_qpool else None,
    )
    keys, values = kv[0], kv[1]
    if sdpa_plan is not None and keys.dtype == q.dtype and values.dtype == q.dtype:
        from .cfm_attention import run_cfm_sdpa_plan

        # prepare_cfm_sdpa_plan already built active_rows/sdpa_mask for this step.
        out = run_cfm_sdpa_plan(q, keys, values, rows, sdpa_plan, refresh_mask=False, q_scattered=direct_qpool)
    elif rows is not None or (
        kv.is_cuda
        and kv.dtype == q.dtype
        and kv.dtype in (torch.float32, torch.float16)
        and tiled_attention_supported(kv.get_device())
    ):
        from .cfm_attention import cfm_attention

        out = cfm_attention(q, keys, values, attn_mask, rows, mask_summary, key_tile_end)
    else:
        out = F.scaled_dot_product_attention(
            q, keys, values, attn_mask=None if attn_mask is None else attn_mask.unsqueeze(1)
        )
    out = out.transpose(1, 2).reshape(batch * frames, -1)
    if use_nn_fp32:
        return _linear_nn_fp32(out, attn.proj, None if defer_bias else attn.proj.bias).view(batch, frames, -1)
    return F.linear(out, attn.proj.weight, None if defer_bias else attn.proj.bias).view(batch, frames, -1)


def _is_plain_linear(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and not module.training
        and not getattr(module, "_forward_pre_hooks", None)
        and not getattr(module, "_forward_hooks", None)
        and not getattr(module, "parametrizations", None)
    )


def blocks_forward_chunk_fused(
    estimator: nn.Module,
    estimator_input: torch.Tensor,
    time_embedding: torch.Tensor,
    attn_mask: torch.Tensor | None,
    cnn_cache: Any,
    att_cache: Any,
    cnn_cache_buffer: torch.Tensor,
    att_cache_buffer: torch.Tensor,
    valid_lengths: list[int] | torch.Tensor,
    modulation: torch.Tensor | None = None,
    slots: tuple[torch.Tensor, torch.Tensor] | None = None,
    query_invariant_mask: bool = False,
) -> torch.Tensor:
    """``BatchedToken2Wav._blocks_forward_chunk_ragged`` with fused norms/GEMM/attention."""
    if isinstance(valid_lengths, torch.Tensor):
        lengths = valid_lengths
    else:
        lengths = torch.tensor((*valid_lengths, *valid_lengths), device=estimator_input.device, dtype=torch.long)
    if modulation is None:
        modulation = dit_modulation(estimator, time_embedding[:1])
    blocks = estimator.blocks
    depth = len(blocks)
    # Causal cache gather index per conv width, shared by the blocks.
    cache_index: dict[int, torch.Tensor] = {}

    rows = int(estimator_input.shape[0])
    frames = int(estimator_input.shape[2])
    # Use contiguous (K, N) NN weights for batched (B >= 2, rows >= 4) strict-IEEE
    # FP32 DiT GEMMs so cuBLAS selects high-occupancy CUTLASS SIMT kernels instead
    # of magma_sgemmEx / 128x256_tn; keep B == 1 (rows <= 2) on the exact original
    # non-contiguous transpose -> in_proj path for literal 0-ULP C=1.
    use_nn_fp32 = (
        rows >= 4
        and not torch.is_grad_enabled()
        and estimator_input.is_cuda
        and torch.version.hip is None
        and estimator_input.dtype == torch.float32
        and not torch.backends.cuda.matmul.allow_tf32
    )
    if use_nn_fp32 and _is_plain_linear(estimator.in_proj):
        x_in = estimator_input.transpose(1, 2).contiguous()
        x = _linear_nn_fp32(
            x_in.reshape(rows * frames, int(x_in.shape[2])), estimator.in_proj, estimator.in_proj.bias
        ).view(rows, frames, -1)
    else:
        x = estimator.in_proj(estimator_input.transpose(1, 2)).contiguous()
    defer_bias = x.is_cuda and torch.version.hip is None and x.dtype in (torch.float16, torch.float32)
    mask_summary = None
    if x.dtype == torch.float16 and defer_bias and slots is None and attn_mask is not None:
        from .cfm_attention import summarize_cfm_mask

        mask_summary = summarize_cfm_mask(attn_mask)
    sdpa_plan = None
    if (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.float32
        and not torch.backends.cuda.matmul.allow_tf32
        and tiled_attention_supported(x.get_device())
        and depth > 0
    ):
        kv0 = (
            att_cache_buffer[0]
            if isinstance(att_cache_buffer, torch.Tensor)
            and att_cache_buffer.ndim == 6
            and att_cache_buffer.shape[0] >= depth
            else None
        )
        if isinstance(kv0, torch.Tensor) and kv0.ndim == 5 and kv0.shape[0] == 2:
            first_attn = blocks[0].attn
            heads0 = int(first_attn.num_heads)
            dim0 = int(first_attn.head_dim)
            cache_inputs_ok = att_cache is None or (
                hasattr(att_cache, "__len__")
                and len(att_cache) >= depth
                and all(
                    item is None or (isinstance(item, torch.Tensor) and item.ndim == 5) for item in att_cache[:depth]
                )
            )
            if slots is not None:
                nk0 = int(kv0.shape[3])
                pool_rows0 = int(kv0.shape[1])
            elif cache_inputs_ok:
                cached0 = 0 if att_cache is None or att_cache[0] is None else int(att_cache[0].shape[-2])
                nk0 = frames + cached0
                pool_rows0 = rows
            else:
                nk0 = 0
                pool_rows0 = 0
            cache_buffers_ok = cache_inputs_ok and all(
                isinstance(att_cache_buffer[i], torch.Tensor)
                and att_cache_buffer[i].ndim == 5
                and att_cache_buffer[i].shape[0] == 2
                and att_cache_buffer[i].shape[1] == pool_rows0
                and att_cache_buffer[i].shape[2] == heads0
                and att_cache_buffer[i].shape[3] >= nk0
                and att_cache_buffer[i].shape[4] == dim0
                and att_cache_buffer[i].dtype == torch.float32
                and att_cache_buffer[i].device == x.device
                and att_cache_buffer[i].stride(-1) == 1
                for i in range(depth)
            )
            uniform_attn = cache_inputs_ok and all(
                int(b.attn.num_heads) == heads0
                and int(b.attn.head_dim) == dim0
                and (
                    slots is not None
                    or (0 if att_cache is None or att_cache[i] is None else int(att_cache[i].shape[-2])) == nk0 - frames
                )
                for i, b in enumerate(blocks)
            )
            if slots is None and att_cache is None:
                uniform_attn = all(int(b.attn.num_heads) == heads0 and int(b.attn.head_dim) == dim0 for b in blocks)
            if cache_buffers_ok and cache_inputs_ok and uniform_attn:
                from .cfm_attention import prepare_cfm_sdpa_plan

                sdpa_plan = prepare_cfm_sdpa_plan(
                    batch=rows,
                    heads=heads0,
                    nq=frames,
                    nk=nk0,
                    dim=dim0,
                    dtype=x.dtype,
                    device=x.device,
                    attn_mask=attn_mask,
                    slots=slots,
                    pool_rows=pool_rows0,
                    query_invariant_mask=query_invariant_mask,
                )
    key_tile_end = None
    if (
        sdpa_plan is None
        and x.is_cuda
        and torch.version.hip is None
        and attn_mask is not None
        and attn_mask.dtype == torch.bool
        and x.dtype in (torch.float32, torch.float16)
        and (slots is not None or tiled_attention_supported(x.get_device()))
    ):
        from .cfm_attention import compute_cfm_key_tile_end

        key_tile_end = compute_cfm_key_tile_end(attn_mask, summarized=mask_summary is not None)
    histories = _stage_layer_histories(blocks, cnn_cache, x)
    first = modulation[0]
    hidden = residual_layer_norm(x, weight=first[_SCALE_MSA], bias=first[_SHIFT_MSA], eps=blocks[0].norm1.eps)
    if att_cache is not None and (not hasattr(att_cache, "__len__") or len(att_cache) < depth):
        raise ValueError(f"Expected att_cache with at least {depth} layers, got {type(att_cache).__name__}")
    for block_index, block in enumerate(blocks):
        mod = modulation[block_index]
        x_att = _attention(
            block.attn,
            hidden,
            None if att_cache is None else att_cache[block_index],
            attn_mask,
            att_cache_buffer[block_index],
            slots,
            defer_bias=defer_bias,
            mask_summary=mask_summary,
            key_tile_end=key_tile_end,
            sdpa_plan=sdpa_plan,
            use_nn_fp32=use_nn_fp32,
        )

        # CausalConvBlock: [conv1, LayerNorm, Mish, conv2] on (N, width + T, C) histories.
        conv_layers = block.conv.block
        conv1, conv_norm, conv2 = conv_layers[1], conv_layers[3], conv_layers[6]
        width = int(conv1.kernel_size[0]) - 1
        old_cnn = cnn_cache[block_index]
        split = conv1.in_channels
        old_cnn1, old_cnn2 = (None, None) if old_cnn is None else (old_cnn[:, :split], old_cnn[:, split:])
        history = (
            histories[0][block_index]
            if histories is not None
            else _conv_history(old_cnn1, rows, width, frames, split, x)
        )
        # x += gate_msa * attention; the conv block's modulated LayerNorm lands in the history.
        residual_layer_norm(
            x,
            x_att,
            y_bias=block.attn.proj.bias if defer_bias else None,
            gate=mod[_GATE_MSA],
            weight=mod[_SCALE_CONV],
            bias=mod[_SHIFT_CONV],
            eps=block.norm3.eps,
            residual_out=x,
            out=history[:, width:],
        )
        if use_nn_fp32 and conv1.weight.is_cuda and conv1.weight.dtype == torch.float32:
            taps1 = torch.mm(history.reshape(-1, conv1.in_channels), _conv_taps_weight_t(conv1))
        else:
            taps1 = F.linear(history.view(-1, conv1.in_channels), _conv_taps_weight(conv1))
        history2 = (
            histories[1][block_index]
            if histories is not None
            else _conv_history(old_cnn2, rows, width, frames, conv2.in_channels, x)
        )
        residual_layer_norm(
            None,
            taps1.view(rows, width + frames, -1),
            taps=width + 1,
            y_bias=conv1.bias,
            weight=conv_norm.weight,
            bias=conv_norm.bias,
            eps=conv_norm.eps,
            activation="mish",
            out=history2[:, width:],
        )
        if use_nn_fp32 and conv2.weight.is_cuda and conv2.weight.dtype == torch.float32:
            taps2 = torch.mm(history2.reshape(-1, conv2.in_channels), _conv_taps_weight_t(conv2))
        else:
            taps2 = F.linear(history2.view(-1, conv2.in_channels), _conv_taps_weight(conv2))
        # x += gate_conv * conv2; the MLP's modulated LayerNorm.
        mlp_in = residual_layer_norm(
            x,
            taps2.view(rows, width + frames, -1),
            taps=width + 1,
            y_bias=conv2.bias,
            gate=mod[_GATE_CONV],
            weight=mod[_SCALE_MLP],
            bias=mod[_SHIFT_MLP],
            eps=block.norm2.eps,
            residual_out=x,
        )
        mlp_out = _mlp(block.mlp, mlp_in, defer_bias=defer_bias, use_nn_fp32=use_nn_fp32)
        # x += gate_mlp * MLP, then the next block's (or the final layer's) modulated LayerNorm:
        # table row ``depth`` holds the final layer's shift and 1 + scale where a block keeps its MSA pair.
        last = block_index + 1 == depth
        hidden = residual_layer_norm(
            x,
            mlp_out,
            y_bias=block.mlp.fc2.bias if defer_bias else None,
            gate=mod[_GATE_MLP],
            weight=modulation[block_index + 1][_SCALE_MSA],
            bias=modulation[block_index + 1][_SHIFT_MSA],
            eps=estimator.final_layer.norm_final.eps if last else blocks[block_index + 1].norm1.eps,
            residual_out=None if last else x,
        )

        if histories is not None:
            continue
        cnn_out = cnn_cache_buffer[block_index]
        if x.is_cuda and torch.version.hip is None:
            update_cnn_cache(history, history2, lengths, cnn_out)
        else:
            if width not in cache_index:
                cache_index[width] = causal_cache_index(lengths, width)
            cnn_out[:, :split].copy_(gather_causal_cache(history, cache_index[width]))
            cnn_out[:, split:].copy_(gather_causal_cache(history2, cache_index[width]))

    if histories is not None:
        update_layer_cnn_caches(*histories, lengths, cnn_cache_buffer)
    final_linear = estimator.final_layer.linear
    if use_nn_fp32 and _is_plain_linear(final_linear):
        out = _linear_nn_fp32(
            hidden.reshape(rows * frames, -1),
            final_linear,
            final_linear.bias,
        ).view(rows, frames, -1)
        return out.transpose(1, 2)
    return final_linear(hidden).transpose(1, 2)
