# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Inference-only MiniCPM DiT projections and attention on Ascend."""

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.dit_fused import (
    _GATE_CONV,
    _GATE_MLP,
    _GATE_MSA,
    _SCALE_CONV,
    _SCALE_MLP,
    _SCALE_MSA,
    _SHIFT_CONV,
    _SHIFT_MLP,
    _SHIFT_MSA,
    _mlp,
    causal_cache_index,
    dit_modulation,
    gather_causal_cache,
    supports_fused_body,
)
from vllm_omni.model_executor.models.minicpmo_4_5.ops import qkv_head_layer_norm

from .cosyvoice2_dit_attn import _expand_attn_mask_for_npu
from .minicpmo_cfm_layer_norm import fused_residual_layer_norm


def supports_packed_qkv(attn: nn.Module) -> bool:
    projections: list[nn.Linear] = []
    for name in ("to_q", "to_k", "to_v"):
        projection = getattr(attn, name, None)
        if type(projection) is not nn.Linear:
            return False
        projections.append(cast(nn.Linear, projection))
    reference = projections[0]
    return all(p.weight.shape == reference.weight.shape for p in projections) and (
        all(p.bias is None for p in projections) or all(p.bias is not None for p in projections)
    )


def _same_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
        and a.device == b.device
    )


def prepare_estimator(estimator: nn.Module, *, pack_convs: bool = False) -> None:
    """Establish weight storage before either eager-body or fused-body capture."""
    pack_convs = pack_convs and supports_fused_body(estimator)
    for block in getattr(estimator, "blocks", ()):
        attn = getattr(block, "attn", None)
        if attn is not None and not attn.training and supports_packed_qkv(attn):
            if attn.to_q.weight.device.type == "npu" and attn.to_q.weight.dtype in {torch.float32, torch.float16}:
                packed_qkv(attn)
        if pack_convs:
            for conv in (block.conv.block[1], block.conv.block[6]):
                if (
                    not conv.training
                    and conv.weight.device.type == "npu"
                    and conv.weight.dtype in {torch.float32, torch.float16}
                ):
                    packed_conv_columns(conv)


def packed_qkv(
    attn: nn.Module,
    *,
    proj_names: tuple[str, str, str] = ("to_q", "to_k", "to_v"),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack frozen projections once, retaining original Parameters as views.

    In-place weight loads then update the packed storage too. Replacing a
    parameter or moving the module rebuilds the pack on the next eager call.
    As with other device graphs, reloads require recapture. This also supports
    inference tensors, which have no version counter. Warm up before capture.
    """
    projections = tuple(getattr(attn, name) for name in proj_names)
    cached = attn.__dict__.get("_npu_packed_qkv")
    bias_mask = tuple(p.bias is not None for p in projections)
    rows = projections[0].out_features
    if cached is not None and attn.__dict__.get("_npu_packed_qkv_bias_mask") == bias_mask:
        weight, bias = cached
        if all(
            _same_view(p.weight, weight[i * rows : (i + 1) * rows])
            and (p.bias is None or (bias is not None and _same_view(p.bias, bias[i * rows : (i + 1) * rows])))
            for i, p in enumerate(projections)
        ):
            return cached
    if projections[0].weight.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("MiniCPM NPU QKV weights must be packed during warmup, before graph capture")
    with torch.no_grad():
        weight = torch.cat([p.weight for p in projections], dim=0).contiguous()
        if any(bias_mask):
            bias = torch.cat(
                [p.bias if p.bias is not None else weight.new_zeros(rows) for p in projections],
                dim=0,
            ).contiguous()
        else:
            bias = None
        for i, p in enumerate(projections):
            p.weight.data = weight[i * rows : (i + 1) * rows]
            if p.bias is not None and bias is not None:
                p.bias.data = bias[i * rows : (i + 1) * rows]
    attn.__dict__["_npu_packed_qkv"] = (weight, bias)
    attn.__dict__["_npu_packed_qkv_bias_mask"] = bias_mask
    return weight, bias


def attention(attn, x, att_cache, attn_mask, kv, *, min_cache_frames: int):
    """One QKV GEMM, preserving contiguous attention for short histories.

    ``kv`` and ``att_cache`` are ``(2, N, H, frames, D)``: the leading half is
    K and the trailing half is V, so attention never slices the packed width.
    """
    batch, frames, _ = x.shape
    weight, bias = packed_qkv(attn)
    q, k, v = F.linear(x, weight, bias).chunk(3, dim=-1)
    q, k, v = attn.q_norm(attn.to_heads(q)), attn.k_norm(attn.to_heads(k)), attn.to_heads(v)
    keys, values = kv[0], kv[1]
    cached = 0 if att_cache is None else int(att_cache.shape[-2])
    # Validate the buffer width before any write. Attending over the whole
    # buffer is only equivalent to the live span when the buffer is exactly
    # ``frames + cached`` wide: the branches below write ``keys[:, :, :frames]``
    # (plus the in-place cache copy) or, on the ``cat`` path, only
    # ``keys[:, :, :span]``. A wider (padded or arena-backed) buffer would
    # attend tail frames nobody wrote, so refuse it up front instead of
    # trusting a comment that the mask helper does not enforce. Raising before
    # the writes keeps the refusal side-effect free for callers.
    live_span = frames + cached
    if int(keys.shape[-2]) != live_span:
        raise ValueError(
            f"NPU attention mask/cache mismatch: cache has {int(keys.shape[-2])} keys, "
            f"live span is {live_span} (frames={frames}, cache={cached})"
        )
    if cached >= min_cache_frames:
        behind_keys = keys[:, :, frames:]
        behind_values = values[:, :, frames:]
        if att_cache[0].data_ptr() != behind_keys.data_ptr() or att_cache[0].stride() != behind_keys.stride():
            behind_keys[:, :, :cached].copy_(att_cache[0])
            behind_values[:, :, :cached].copy_(att_cache[1])
        keys[:, :, :frames].copy_(k)
        values[:, :, :frames].copy_(v)
    else:
        if att_cache is not None:
            k = torch.cat((k, att_cache[0]), dim=2)
            v = torch.cat((v, att_cache[1]), dim=2)
        span = int(k.shape[2])
        keys[:, :, :span].copy_(k)
        values[:, :, :span].copy_(v)
    mask = _expand_attn_mask_for_npu(attn_mask, frames, int(keys.shape[-2]))
    out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
    return attn.proj(out.transpose(1, 2).reshape(batch, frames, -1))


def packed_conv_columns(conv: nn.Conv1d) -> torch.Tensor:
    """``(C_out, K * C_in)`` weight for frames-major im2col columns ``[k * C_in + c]``.

    The Parameter is retained as a view of the pack, so in-place loads update
    it, and replacing/moving a Parameter rebuilds it. Inference tensors have
    no version counter. Graphs must be recaptured after weight reloads, as
    with the rest of the body.
    """
    shape = (conv.out_channels, conv.kernel_size[0], conv.in_channels)
    packed = conv.__dict__.get("_npu_packed_conv_columns")
    if packed is not None and _same_view(conv.weight, packed.view(shape).permute(0, 2, 1)):
        return packed
    if conv.weight.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("MiniCPM NPU convolution weights must be packed during warmup, before graph capture")
    with torch.no_grad():
        packed = conv.weight.detach().permute(0, 2, 1).reshape(conv.out_channels, -1).contiguous()
        conv.weight.data = packed.view(shape).permute(0, 2, 1)
    conv.__dict__["_npu_packed_conv_columns"] = packed
    return packed


def _norm_affine(norm: nn.LayerNorm, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight, bias = norm.weight, norm.bias
    if weight is not None and bias is not None:
        return weight, bias
    cached = norm.__dict__.get("_npu_norm_affine")
    if cached is None or cached[0].device != like.device or cached[0].dtype != like.dtype:
        cached = (like.new_ones(like.shape[-1]), like.new_zeros(like.shape[-1]))
        norm.__dict__["_npu_norm_affine"] = cached
    return (cached[0] if weight is None else weight), (cached[1] if bias is None else bias)


def _add_layer_norm_op(x: torch.Tensor):
    """ACLNN ``npu_add_layer_norm`` when it can run on this tensor, else ``None`` for the native fallback."""
    if x.device.type != "npu":
        return None
    try:
        import torch_npu
    except ImportError:
        return None
    return getattr(torch_npu, "npu_add_layer_norm", None)


def gated_residual_norm(x, gate, branch, norm):
    """Return both the residual stream and its normalization with ACLNN AddLayerNorm."""
    op = _add_layer_norm_op(x)
    if op is None:
        residual = torch.addcmul(x, gate, branch)
        return residual, norm(residual)
    weight, bias = _norm_affine(norm, x)
    normalized, _, _, residual = op(x, gate * branch, weight, bias, epsilon=norm.eps, additional_output=True)
    return residual, normalized


def _add_layer_norm(x, branch, weight, bias, eps, *, gate=None):
    """``(x + branch, LayerNorm(x + branch) * weight + bias)`` in one ACLNN AddLayerNorm."""
    if (
        x.device.type == "npu"
        and x.dtype == branch.dtype == weight.dtype == bias.dtype == torch.float32
        and x.shape[-1] == 512
        and x.stride(-1) == branch.stride(-1) == 1
        and weight.shape == bias.shape == (512,)
        and weight.stride(0) == bias.stride(0) == 1
        and (gate is None or (gate.dtype == x.dtype and gate.shape == (512,) and gate.stride(0) == 1))
    ):
        return fused_residual_layer_norm(x, branch, weight, bias, float(eps), gate=gate)
    if gate is not None:
        branch = gate * branch
    op = _add_layer_norm_op(x)
    if op is None:
        added = x + branch
        return added, F.layer_norm(added, (int(added.shape[-1]),), weight, bias, eps)
    normalized, _, _, added = op(x, branch, weight, bias, epsilon=float(eps), additional_output=True)
    return added, normalized


def _causal_conv(conv: nn.Conv1d, history: torch.Tensor, frames: int) -> torch.Tensor:
    """``conv`` over contiguous frames-major ``history`` (N, W + T, C_in): one im2col copy, one biased GEMM."""
    rows, _, channels = history.shape
    taps = int(conv.kernel_size[0])
    columns = history.as_strided((rows, frames, taps * channels), (int(history.stride(0)), channels, 1))
    out = F.linear(columns.reshape(rows * frames, taps * channels), packed_conv_columns(conv), conv.bias)
    return out.view(rows, frames, -1)


def _frames_major_cache(cnn_cache, width: int):
    """All blocks' ``(N, C, W)`` caches as one contiguous ``(depth, N, W, C)`` tensor: one transpose per body."""
    if cnn_cache is None or width <= 0:
        return None
    if not isinstance(cnn_cache, torch.Tensor):
        caches = list(cnn_cache)
        if all(cache is None for cache in caches):
            return None
        if any(cache is None for cache in caches):
            raise ValueError("NPU fused body needs either every block's CNN cache or none")
        if any(cache.shape != caches[0].shape for cache in caches):
            return [cache.transpose(1, 2) for cache in caches]
        cnn_cache = torch.stack(caches)
    return cnn_cache.transpose(-1, -2).contiguous()


def _attach_history(old: torch.Tensor | None, current: torch.Tensor, width: int) -> torch.Tensor:
    """``(N, W + T, C)`` from frames-major cached frames and the current ones."""
    if width <= 0:
        return current
    if old is None:
        return F.pad(current, (0, 0, width, 0))
    return torch.cat((old, current), dim=1)


def _can_use_a5_fia(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> bool:
    """Whether Ascend 950 (A5) FP16/BF16 FIA can execute this BNSD DiT attention."""
    if (
        query.device.type != "npu"
        or query.dtype not in {torch.float16, torch.bfloat16}
        or keys.dtype != query.dtype
        or values.dtype != query.dtype
        or query.ndim != 4
        or keys.ndim != 4
        or values.ndim != 4
        or (attn_mask is not None and attn_mask.dtype != torch.bool)
    ):
        return False
    from vllm_omni.platforms.npu import is_a5

    return is_a5()


def _a5_fia_full_k(
    keys: torch.Tensor,
    values: torch.Tensor,
) -> tuple[int, tuple[int, int, int, int] | None]:
    """Inspect whether ``keys``/``values`` are slices of a wider contiguous arena without allocating."""
    if keys.is_contiguous() and values.is_contiguous():
        return int(keys.shape[2]), None
    bsz, heads, live_k, head_dim = keys.shape
    full_k = int(keys.stride(1)) // head_dim if head_dim > 0 else 0
    expected_stride = (heads * full_k * head_dim, full_k * head_dim, head_dim, 1)
    if (
        full_k >= live_k
        and keys.shape == values.shape
        and keys.stride() == expected_stride
        and values.stride() == expected_stride
    ):
        needed_elems = bsz * heads * full_k * head_dim
        k_total = keys.untyped_storage().size() // keys.element_size()
        v_total = values.untyped_storage().size() // values.element_size()
        if keys.storage_offset() + needed_elems <= k_total and values.storage_offset() + needed_elems <= v_total:
            return full_k, expected_stride
    return live_k, None


def _a5_fia_contiguous_kv(
    keys: torch.Tensor,
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return contiguous ``(keys, values, full_kv_len)`` for A5 FIA.

    ``WholeEulerExecutionArena`` slices ``storage[..., :2*B, :, :K, :]`` along
    the sequence axis of a wider contiguous arena ``(B, H, full_cap, D)``.
    Re-viewing back to ``full_cap`` along axis 2 is zero-copy and contiguous,
    and ``actual_seq_lengths_kv=[K] * B`` restricts FIA to the live prefix.
    """
    if keys.is_contiguous() and values.is_contiguous():
        return keys, values, int(keys.shape[2])
    bsz, heads, live_k, head_dim = keys.shape
    full_k, expected_stride = _a5_fia_full_k(keys, values)
    if expected_stride is not None:
        return (
            keys.as_strided((bsz, heads, full_k, head_dim), expected_stride),
            values.as_strided((bsz, heads, full_k, head_dim), expected_stride),
            full_k,
        )
    return keys.contiguous(), values.contiguous(), live_k


def _build_a5_fia_mask(
    attn_mask: torch.Tensor | None,
    *,
    batch: int,
    q_len: int,
    live_k: int,
    full_k: int,
) -> torch.Tensor | None:
    """Invert a PyTorch keep-mask to FIA's True=masked-out contiguous BNSD bool mask."""
    if attn_mask is None:
        return None
    mask = _expand_attn_mask_for_npu(attn_mask, q_len, live_k)
    if mask is None:
        return None
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    if int(mask.shape[-1]) > live_k:
        raise ValueError(f"NPU A5 FIA mask width {mask.shape[-1]} exceeds live KV length {live_k}")
    if int(mask.shape[-1]) < live_k:
        tail_shape = (*mask.shape[:-1], live_k - int(mask.shape[-1]))
        mask = torch.cat([mask, torch.zeros(tail_shape, dtype=mask.dtype, device=mask.device)], dim=-1)
    inv = ~mask
    if int(inv.shape[0]) == 1 and batch > 1:
        inv = inv.expand(batch, -1, -1, -1)
    if full_k > live_k:
        inv = F.pad(inv, (0, full_k - live_k), value=True)
    return inv.contiguous()


def _sdpa_npu(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    fia_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute DiT SDPA using A5 FIA when eligible, else standard PyTorch SDPA."""
    if _can_use_a5_fia(query, keys, values, mask):
        import torch_npu

        q = query if query.is_contiguous() else query.contiguous()
        keys_c, values_c, full_k = _a5_fia_contiguous_kv(keys, values)
        bsz, heads, q_len, head_dim = q.shape
        live_k = int(keys.shape[2])
        atten_mask = fia_mask
        if atten_mask is not None and int(atten_mask.shape[-1]) != full_k:
            if mask is None:
                raise ValueError(
                    f"NPU A5 FIA prebuilt mask width {atten_mask.shape[-1]} does not match full KV length {full_k}"
                )
            atten_mask = None
        if atten_mask is None and mask is not None:
            atten_mask = _build_a5_fia_mask(mask, batch=int(bsz), q_len=int(q_len), live_k=live_k, full_k=full_k)
        kwargs: dict[str, object] = {
            "num_heads": int(heads),
            "input_layout": "BNSD",
            "scale": 1.0 / math.sqrt(int(head_dim)),
            "sparse_mode": 0,
        }
        if atten_mask is not None:
            kwargs["atten_mask"] = atten_mask
        if full_k > live_k:
            kwargs["actual_seq_lengths_kv"] = [live_k] * int(bsz)
        out, _ = torch_npu.npu_fused_infer_attention_score(q, keys_c, values_c, **kwargs)
        return out
    return F.scaled_dot_product_attention(query, keys, values, attn_mask=mask)


def _packed_qkv_linear(attn: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Project QKV with one packed GEMM when frozen projections match."""
    batch, frames, _ = hidden.shape
    if supports_packed_qkv(attn):
        weight, bias = packed_qkv(attn)
        return F.linear(hidden.reshape(batch * frames, -1), weight, bias).view(batch, frames, -1)
    return torch.cat([attn.to_q(hidden), attn.to_k(hidden), attn.to_v(hidden)], dim=-1)


def _conv_mlp_block_npu(
    block: nn.Module,
    x: torch.Tensor,
    x_att: torch.Tensor,
    mod: torch.Tensor,
    next_mod: torch.Tensor,
    next_eps: float,
    old_block: torch.Tensor | None,
    frames: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Run one fused DiT block's residual Conv + MLP + AddLayerNorm body on NPU."""
    conv_layers = block.conv.block
    conv1, conv_norm, conv2 = conv_layers[1], conv_layers[3], conv_layers[6]
    block_width = int(conv1.kernel_size[0]) - 1
    in_ch = conv1.in_channels
    old1 = None if old_block is None else old_block[..., :in_ch].to(x.dtype)
    old2 = None if old_block is None else old_block[..., in_ch:].to(x.dtype)
    if x_att.dtype != x.dtype:
        x_att = x_att.to(x.dtype)
    x, conv_in = _add_layer_norm(x, x_att, mod[_SCALE_CONV], mod[_SHIFT_CONV], block.norm3.eps, gate=mod[_GATE_MSA])
    history = _attach_history(old1, conv_in, block_width)
    conv_hidden = _causal_conv(conv1, history, frames)
    if conv_hidden.dtype != x.dtype:
        conv_hidden = conv_hidden.to(x.dtype)
    conv_weight, conv_bias = _norm_affine(conv_norm, conv_hidden)
    if conv_weight.dtype != conv_hidden.dtype:
        conv_weight = conv_weight.to(conv_hidden.dtype)
        conv_bias = conv_bias.to(conv_hidden.dtype)
    conv_hidden = F.mish(
        F.layer_norm(conv_hidden, (int(conv_hidden.shape[-1]),), conv_weight, conv_bias, conv_norm.eps)
    )
    if conv_hidden.dtype != x.dtype:
        conv_hidden = conv_hidden.to(x.dtype)
    history2 = _attach_history(old2, conv_hidden, block_width)
    conv2_out = _causal_conv(conv2, history2, frames)
    if conv2_out.dtype != x.dtype:
        conv2_out = conv2_out.to(x.dtype)
    x, mlp_in = _add_layer_norm(x, conv2_out, mod[_SCALE_MLP], mod[_SHIFT_MLP], block.norm2.eps, gate=mod[_GATE_CONV])
    mlp_out = _mlp(block.mlp, mlp_in)
    if mlp_out.dtype != x.dtype:
        mlp_out = mlp_out.to(x.dtype)
    x, hidden = _add_layer_norm(
        x,
        mlp_out,
        next_mod[_SCALE_MSA],
        next_mod[_SHIFT_MSA],
        next_eps,
        gate=mod[_GATE_MLP],
    )
    return x, hidden, history, history2, block_width, in_ch


def attention_npu(attn, hidden, att_cache, attn_mask, kv, slots=None, *, fia_mask: torch.Tensor | None = None):
    """Packed-QKV attention over a split ``(2, N, H, capacity, D)`` K/V cache.

    ``kv``/``att_cache`` keep K and V in separate leading halves, so attention
    gets two fully contiguous tensors and never slices a packed ``[K | V]``
    width. The capacity tail is masked out rather than sliced away, which keeps
    the halves contiguous on every graph replay.
    """
    if slots is not None:
        raise RuntimeError("MiniCPM NPU fused body does not support the CFM attention slot pool")
    batch, frames, _ = hidden.shape
    qkv = _packed_qkv_linear(attn, hidden)
    keys, values = kv[0], kv[1]
    capacity = int(keys.shape[-2])
    cached = 0 if att_cache is None else int(att_cache.shape[-2])
    cache_capacity = capacity - frames
    logical_cache = cached if attn_mask is None else int(attn_mask.shape[-1]) - frames
    if logical_cache < cached or logical_cache > cache_capacity:
        raise ValueError(
            f"NPU fused attention cache/mask exceeds output capacity: "
            f"cache={cached}, mask_cache={logical_cache}, capacity={cache_capacity}"
        )
    behind_keys = keys[:, :, frames:]
    behind_values = values[:, :, frames:]
    if cached and (att_cache[0].data_ptr() != behind_keys.data_ptr() or att_cache[0].stride() != behind_keys.stride()):
        behind_keys[:, :, :cached].copy_(att_cache[0])
        behind_values[:, :, :cached].copy_(att_cache[1])
    # A masked gap past the real cache must stay finite: an uninitialized key
    # poisons real rows through ``0 * NaN`` in the attention epilogue.
    if logical_cache > cached:
        behind_keys[:, :, cached:].zero_()
        behind_values[:, :, cached:].zero_()
    query = qkv_head_layer_norm(
        qkv,
        kv,
        num_heads=int(attn.num_heads),
        head_dim=int(attn.head_dim),
        q_norm=attn.q_norm,
        k_norm=attn.k_norm,
    )
    if fia_mask is not None and _can_use_a5_fia(query, keys, values, attn_mask):
        out = _sdpa_npu(query, keys, values, attn_mask, fia_mask=fia_mask)
    else:
        mask = _expand_attn_mask_for_npu(attn_mask, frames, capacity)
        if mask is not None and int(mask.shape[-1]) != capacity:
            tail = capacity - int(mask.shape[-1])
            tail_shape = (*mask.shape[:-1], tail)
            filler = (
                torch.full(tail_shape, -float("inf"), dtype=mask.dtype, device=mask.device)
                if mask.dtype.is_floating_point
                else torch.zeros(tail_shape, dtype=mask.dtype, device=mask.device)
            )
            mask = torch.cat([mask, filler], dim=-1)
        if mask is not None and int(mask.shape[-1]) != capacity:
            raise ValueError(
                f"NPU fused attention mask/cache mismatch: mask has {mask.shape[-1]} keys, cache has {capacity}"
            )
        out = _sdpa_npu(query, keys, values, mask)
    out = out.transpose(1, 2).reshape(batch * frames, -1)
    return F.linear(out, attn.proj.weight, attn.proj.bias).view(batch, frames, -1)


def fused_body_accepts(attn_mask: torch.Tensor | None, att_cache_buffer: torch.Tensor) -> bool:
    """Whether the key mask describes the same sequence as the static output cache (Whole-Euler layout)."""
    return attn_mask is None or int(attn_mask.shape[-1]) == int(att_cache_buffer.shape[-2])


def _prepare_dit_body_npu(
    estimator: nn.Module,
    estimator_input: torch.Tensor,
    time_embedding: torch.Tensor,
    cnn_cache,
    cnn_cache_buffer: torch.Tensor,
    modulation: torch.Tensor | None = None,
):
    """Shared input projection, modulation, initial LayerNorm, and CNN cache setup."""
    x = estimator.in_proj(estimator_input.transpose(1, 2))
    rows, frames, channels = x.shape
    if modulation is None:
        modulation = dit_modulation(estimator, time_embedding[:1])
    if modulation.dtype != x.dtype:
        modulation = modulation.to(x.dtype)
    blocks = estimator.blocks
    depth = len(blocks)
    conv1, conv2 = blocks[0].conv.block[1], blocks[0].conv.block[6]
    width = int(conv1.kernel_size[0]) - 1
    split = conv1.in_channels
    old = _frames_major_cache(cnn_cache, width)
    # Both histories' causal caches land frames-major in one staging tensor;
    # a single transpose at the end writes the caller's (N, C, W) layout.
    staged = (
        width > 0
        and isinstance(cnn_cache_buffer, torch.Tensor)
        and conv1.in_channels == conv2.in_channels
        and all(b.conv.block[1].kernel_size == b.conv.block[6].kernel_size == conv1.kernel_size for b in blocks)
    )
    first = modulation[0]
    hidden = F.layer_norm(x, (channels,), first[_SCALE_MSA], first[_SHIFT_MSA], blocks[0].norm1.eps)
    if hidden.dtype != x.dtype:
        hidden = hidden.to(x.dtype)
    return x, rows, frames, blocks, depth, width, split, old, staged, modulation, hidden


def blocks_forward_chunk_fused_npu(
    estimator: nn.Module,
    estimator_input: torch.Tensor,
    time_embedding: torch.Tensor,
    attn_mask: torch.Tensor | None,
    cnn_cache,
    att_cache,
    cnn_cache_buffer: torch.Tensor,
    att_cache_buffer: torch.Tensor,
    valid_lengths,
    modulation: torch.Tensor | None = None,
    slots: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """``BatchedToken2Wav._blocks_forward_chunk_ragged`` scheduled for Ascend.

    The CUDA fused body's math with AddLayerNorm residual updates, packed QKV,
    im2col convolutions with biased GEMMs, and frames-major CNN caches that are
    transposed once per body instead of per block.
    """
    if slots is not None:
        raise RuntimeError("MiniCPM NPU fused body does not support the CFM attention slot pool")
    if not fused_body_accepts(attn_mask, att_cache_buffer):
        raise RuntimeError("NPU fused body mask does not match the captured cache layout")
    if isinstance(valid_lengths, torch.Tensor):
        lengths = valid_lengths
    else:
        lengths = torch.tensor((*valid_lengths, *valid_lengths), device=estimator_input.device, dtype=torch.long)

    x, rows, frames, blocks, depth, width, split, old, staged, modulation, hidden = _prepare_dit_body_npu(
        estimator, estimator_input, time_embedding, cnn_cache, cnn_cache_buffer, modulation=modulation
    )
    if staged:
        staging = x.new_empty((depth, 2, rows * width, split))
        offsets = torch.arange(rows, device=x.device, dtype=lengths.dtype) * (width + frames)
        rows_index = (offsets + lengths)[:, None] + torch.arange(width, device=x.device, dtype=lengths.dtype)
        rows_index = rows_index.reshape(-1)
    cache_index: dict[int, torch.Tensor] = {}

    shared_fia_mask: torch.Tensor | None = None
    if (
        attn_mask is not None
        and x.dtype == att_cache_buffer[0][0].dtype
        and _can_use_a5_fia(att_cache_buffer[0][0], att_cache_buffer[0][0], att_cache_buffer[0][1], attn_mask)
    ):
        kv0_k, kv0_v = att_cache_buffer[0][0], att_cache_buffer[0][1]
        full_k, _ = _a5_fia_full_k(kv0_k, kv0_v)
        shared_fia_mask = _build_a5_fia_mask(
            attn_mask,
            batch=rows,
            q_len=frames,
            live_k=int(kv0_k.shape[-2]),
            full_k=full_k,
        )
    for block_index, block in enumerate(blocks):
        mod = modulation[block_index]
        x_att = attention_npu(
            block.attn,
            hidden,
            att_cache[block_index],
            attn_mask,
            att_cache_buffer[block_index],
            fia_mask=shared_fia_mask,
        )

        last = block_index + 1 == depth
        next_eps = estimator.final_layer.norm_final.eps if last else blocks[block_index + 1].norm1.eps
        x, hidden, history, history2, block_width, in_ch = _conv_mlp_block_npu(
            block,
            x,
            x_att,
            mod,
            modulation[block_index + 1],
            next_eps,
            None if old is None else old[block_index],
            frames,
        )

        if staged:
            torch.index_select(history.view(-1, split), 0, rows_index, out=staging[block_index, 0])
            torch.index_select(history2.view(-1, split), 0, rows_index, out=staging[block_index, 1])
        else:
            if block_width not in cache_index:
                cache_index[block_width] = causal_cache_index(lengths, block_width)
            cnn_out = cnn_cache_buffer[block_index]
            cnn_out[:, :in_ch].copy_(gather_causal_cache(history, cache_index[block_width]))
            cnn_out[:, in_ch:].copy_(gather_causal_cache(history2, cache_index[block_width]))

    if staged:
        cnn_cache_buffer.unflatten(2, (2, split)).copy_(
            staging.view(depth, 2, rows, width, split).permute(0, 2, 1, 4, 3)
        )
    return estimator.final_layer.linear(hidden).transpose(1, 2)


def blocks_forward_chunk_causal_npu(
    estimator: nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    mask: torch.Tensor | None,
    cnn_cache,
    att_cache,
    cnn_cache_buffer: torch.Tensor,
    att_cache_buffer: torch.Tensor,
) -> torch.Tensor:
    """Fused Ascend DiT body for CosyVoice2's streaming ``blocks_forward_chunk``.

    Matches ``cosyvoice2.flow.decoder_dit.DiT.blocks_forward_chunk`` with
    packed-QKV GEMM, A5 FP16 FIA (when eligible), im2col conv GEMMs,
    ``npu_add_layer_norm``, and frames-major CNN cache staging while keeping
    CosyVoice2's packed ``[K | V]`` ``att_cache`` layout intact.
    """
    x, rows, frames, blocks, depth, width, split, old, staged, modulation, hidden = _prepare_dit_body_npu(
        estimator, x, t, cnn_cache, cnn_cache_buffer
    )
    if staged:
        staging = x.new_empty((depth, 2, rows, width, split))

    cached_kv_len = 0 if att_cache is None or att_cache[0] is None else int(att_cache[0].shape[2])
    total_kv_len = frames + cached_kv_len
    shared_expanded_mask = _expand_attn_mask_for_npu(mask, frames, total_kv_len) if mask is not None else None
    shared_fia_mask: torch.Tensor | None = None
    if shared_expanded_mask is not None and _can_use_a5_fia(
        x.unsqueeze(1), x.unsqueeze(1), x.unsqueeze(1), shared_expanded_mask
    ):
        shared_fia_mask = _build_a5_fia_mask(
            shared_expanded_mask,
            batch=rows,
            q_len=frames,
            live_k=total_kv_len,
            full_k=total_kv_len,
        )
    for block_index, block in enumerate(blocks):
        mod = modulation[block_index]
        attn = block.attn
        qkv = _packed_qkv_linear(attn, hidden)
        q, k, v = qkv.chunk(3, dim=-1)
        q = attn.q_norm(attn.to_heads(q))
        k = attn.k_norm(attn.to_heads(k))
        v = attn.to_heads(v)
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
        if k.dtype != v.dtype:
            k = k.to(v.dtype)
        block_att_cache = None if att_cache is None else att_cache[block_index]
        if block_att_cache is not None:
            k_old, v_old = block_att_cache.chunk(2, dim=-1)
            if k_old.dtype != k.dtype:
                k_old = k_old.to(k.dtype)
                v_old = v_old.to(v.dtype)
            k = torch.cat((k, k_old), dim=2)
            v = torch.cat((v, v_old), dim=2)
        kv_len = int(k.shape[2])
        new_att = torch.cat((k, v), dim=-1)
        att_cache_buffer[block_index][:, :, :kv_len, :].copy_(new_att)
        if kv_len == total_kv_len:
            out = _sdpa_npu(q, k, v, shared_expanded_mask, fia_mask=shared_fia_mask)
        else:
            expanded_mask = _expand_attn_mask_for_npu(mask, frames, kv_len) if mask is not None else None
            out = _sdpa_npu(q, k, v, expanded_mask)
        x_att = F.linear(
            out.transpose(1, 2).reshape(rows * frames, -1),
            attn.proj.weight,
            attn.proj.bias,
        ).view(rows, frames, -1)

        last = block_index + 1 == depth
        next_eps = estimator.final_layer.norm_final.eps if last else blocks[block_index + 1].norm1.eps
        x, hidden, history, history2, block_width, in_ch = _conv_mlp_block_npu(
            block,
            x,
            x_att,
            mod,
            modulation[block_index + 1],
            next_eps,
            None if old is None else old[block_index],
            frames,
        )
        if staged:
            staging[block_index, 0].copy_(history[:, -width:, :])
            staging[block_index, 1].copy_(history2[:, -width:, :])
        elif block_width > 0:
            cnn_out = cnn_cache_buffer[block_index]
            cnn_out[:, :in_ch].copy_(history[:, -block_width:, :].transpose(1, 2))
            cnn_out[:, in_ch:].copy_(history2[:, -block_width:, :].transpose(1, 2))

    if staged:
        cnn_cache_buffer.unflatten(2, (2, split)).copy_(staging.permute(0, 2, 1, 4, 3))
    return estimator.final_layer.linear(hidden).transpose(1, 2)
