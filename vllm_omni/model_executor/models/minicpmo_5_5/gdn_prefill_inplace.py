# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""In-place SM120 FlashInfer GDN prefill for the MiniCPM-o 5.5 Thinker.

Stock vLLM 0.35.0 gathers and scatters FP32 recurrent state around every
FlashInfer prefill. On SM120, eager pure and mixed non-speculative prefills
can address the state pool directly. Mixed batches retain stock vLLM's
convolution and post-conv prep to preserve its BF16 rounding.
- Non-CP batches call ``chunk_gated_delta_rule_sm120`` with separate read/write
  slot indices.
- Single-sequence single-CP-chunk prefills (``num_seqs == 1`` and
  ``nt <= cp_chunk_len``, so ``chunk_idx_in_seq == 0`` is both the first and
  final chunk) conditionally zero the slot on device when uninitialized and
  call ``cp_delta_rule_t_precompute_dsl_sm120`` +
  ``cp_delta_rule_prefill_dsl_sm120`` in place, skipping both gather/scatter
  and the dead multi-chunk ``mn_precompute``/``fixup`` passes with strict
  0-ULP parity for live rows. Single-row null slots, out-of-range slots and
  invalid or empty token spans leave the cache and output untouched.
All other paths delegate unchanged to stock vLLM.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any

import torch
from torch import nn
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = logging.getLogger(__name__)

# Upper bound from upstream vLLM. Stock 0.35.0 can also use CP below this.
_CP_MIN_TOKENS = 8192
_FLASHINFER_LOGGING_ENVS = ("FLASHINFER_LOGLEVEL", "FLASHINFER_API_LOGGING")
_CP_DUMMY_FIXED_STATES: dict[tuple[torch.device, int], torch.Tensor] = {}

if HAS_TRITON:

    @triton.jit
    def _prepare_single_prefill_kernel(indices_ptr, cu_ptr, cu_stride, packed, pool_size, num_tokens, null_block_id):
        """Validate before narrowing to int32. Empty rows skip both convolution and CP."""
        slot = tl.load(indices_ptr).to(tl.int64)
        start = tl.load(cu_ptr).to(tl.int64)
        end = tl.load(cu_ptr + cu_stride).to(tl.int64)
        valid_slot = (slot >= 0) & (slot < pool_size) & (slot != null_block_id)
        active = valid_slot & (start >= 0) & (start < end) & (end <= num_tokens)
        tl.store(packed, tl.where(active, start, 0))
        tl.store(packed + 1, tl.where(active, end, 0))
        tl.store(packed + 2, tl.where(active, slot, null_block_id))

    @triton.jit
    def _zero_single_state_if_uninit_kernel(
        state_ptr,
        indices_ptr,
        has_initial_state_ptr,
        stride_state_batch,
        pool_size,
        null_block_id: tl.constexpr,
        row_size: tl.constexpr,
        block_size: tl.constexpr,
    ):
        if tl.load(has_initial_state_ptr).to(tl.int32) != 0:
            return
        slot = tl.load(indices_ptr).to(tl.int64)
        if slot < 0 or slot >= pool_size or slot == null_block_id:
            return
        pid = tl.program_id(0)
        offs = pid * block_size + tl.arange(0, block_size)
        mask = offs < row_size
        zeros = tl.full((block_size,), 0.0, dtype=tl.float32)
        tl.store(state_ptr + slot * stride_state_batch + offs, zeros, mask=mask)
else:  # pragma: no cover
    _zero_single_state_if_uninit_kernel = None


def _zero_single_state_if_uninit(
    ssm: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    null_block_id: int = 0,
) -> None:
    """Write positive zero only to a live, uninitialized state row."""
    pool_size, hv, dv, dk = ssm.shape
    row_size = hv * dv * dk
    block_size = 1024
    grid = (triton.cdiv(row_size, block_size),)
    _zero_single_state_if_uninit_kernel[grid](
        ssm,
        state_indices,
        has_initial_state,
        ssm.stride(0),
        pool_size,
        null_block_id,
        row_size=row_size,
        block_size=block_size,
        num_warps=8,
    )


def _get_cp_dummy_fixed_state(device: torch.device, hv: int) -> torch.Tensor:
    """Return a cached 1-chunk dummy FP32 buffer for single-chunk CP prefill.

    When ``num_cp_chunks == 1``, ``CPDeltaRulePrefillSm120`` sets
    ``load_fixed_state = False`` and ``store_final_state = True`` so
    ``fixed_state`` is neither read nor written; only a valid 16-byte-aligned
    handle is required by the kernel wrapper.
    """
    if device.index is None and device.type == "cuda":
        device = torch.device(device.type, torch.accelerator.current_device_index())
    key = (device, hv)
    buf = _CP_DUMMY_FIXED_STATES.get(key)
    if buf is None:
        buf = torch.empty((1, hv, 128, 128), dtype=torch.float32, device=device)
        _CP_DUMMY_FIXED_STATES[key] = buf
    return buf


@dataclass(frozen=True)
class _SM120CP1ChunkSpec:
    """Validated FlashInfer SM120 single-chunk CP sub-kernel bindings."""

    t_precompute: Any
    prefill: Any
    choose_chunk_len: Any
    cu_stream_cls: Any


def _flashinfer_api_logging_enabled() -> bool:
    for name in _FLASHINFER_LOGGING_ENVS:
        val = os.environ.get(name, "").strip().lower()
        if val and val not in ("0", "false", "no", "off"):
            return True
    return False


def _vllm_already_uses_inplace_state_indices(layer: Any) -> bool:
    fn = getattr(layer, "_forward_flashinfer_prefill", None)
    if fn is None:
        return True
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return True
    return "output_state_indices" in src


def _resolve_sm120_cp_1chunk_spec(
    gp: Any,
    *,
    num_sms: int,
    device_name: str,
) -> _SM120CP1ChunkSpec | None:
    """Bind only the reviewed CP implementation. Its aliasing rules are private."""
    if _zero_single_state_if_uninit_kernel is None:
        return None
    try:
        import cuda.bindings.driver as cuda_driver
        import flashinfer
        from flashinfer.gdn_kernels.delta_rule_dsl import delta_rule_cp_sm120 as sm120_mod

        if (
            flashinfer.__version__ != "0.7.6.post1"
            or gp.cp_delta_rule_dsl_sm120 is not sm120_mod.cp_delta_rule_dsl_sm120
        ):
            return None
        t_precompute = sm120_mod.cp_delta_rule_t_precompute_dsl_sm120
        prefill = sm120_mod.cp_delta_rule_prefill_dsl_sm120
        choose_raw = partial(
            sm120_mod.choose_cp_chunk_len_host,
            num_sms=num_sms,
            device_capability=(12, 0),
            device_name=device_name,
        )

        def matches(fn: Any, positional: tuple[str, ...], keywords: tuple[str, ...]) -> bool:
            sig = inspect.signature(fn)
            if tuple(sig.parameters)[: len(positional)] != positional or not set(keywords).issubset(sig.parameters):
                return False
            sig.bind(*([None] * len(positional)), **dict.fromkeys(keywords))
            return True

        common = ("max_seqlen", "_skip_check", "_device", "_stream")
        if not (
            matches(t_precompute, ("k", "beta", "cu_seqlens", "total_seqlen"), common)
            and matches(
                prefill,
                ("o", "state", "q", "k", "v", "t", "fixed_state", "alpha", "scale", "cu_seqlens", "total_seqlen"),
                (*common, "cp_chunk_len", "initial_state", "state_indices"),
            )
            and matches(choose_raw, ("max_seqlen", "num_heads"), ("total_seqlen", "num_seqs"))
        ):
            return None
        choose_chunk_len = lru_cache(maxsize=256)(choose_raw)
        return _SM120CP1ChunkSpec(
            t_precompute=t_precompute,
            prefill=prefill,
            choose_chunk_len=choose_chunk_len,
            cu_stream_cls=cuda_driver.CUstream,
        )
    except Exception:
        logger.debug("SM120 single-chunk CP GDN prefill API unavailable", exc_info=True)
        return None


def _resolve_sm120_inplace_kernel(
    device: torch.device,
) -> tuple[Any, Any, _SM120CP1ChunkSpec | None] | None:
    if device.type != "cuda" or _flashinfer_api_logging_enabled():
        return None
    try:
        if torch.cuda.get_device_capability(device) != (12, 0):
            return None
        import flashinfer.gdn_prefill as gp

        fn = gp.chunk_gated_delta_rule_sm120
        # Bind the full call before installing. A **kwargs wrapper alone does
        # not prove support for separate reads and writes.
        sig = inspect.signature(fn)
        names = (
            "o",
            "state",
            "q",
            "k",
            "v",
            "init_state",
            "alpha",
            "beta",
            "cu_seqlens",
            "scale",
            "state_checkpoints",
            "checkpoint_cu_starts",
            "checkpoint_every_n_tokens",
            "state_indices",
            "output_state_indices",
        )
        if not all(name in sig.parameters for name in names):
            return None
        sig.bind(**dict.fromkeys(names))
        num_sms = gp.get_device_sm_count(device)
        device_name = gp.get_device_name(device)
        use_cp = partial(
            gp.should_use_cp_host,
            num_sms=num_sms,
            device_name=device_name,
            device_capability=(12, 0),
        )
        inspect.signature(use_cp).bind(1)
        cp_spec = _resolve_sm120_cp_1chunk_spec(gp, num_sms=num_sms, device_name=device_name)
        return fn, use_cp, cp_spec
    except Exception:
        logger.debug("SM120 GDN prefill API unavailable", exc_info=True)
        return None


@dataclass
class _StepPrefillIndexCache:
    """Owned by ForwardContext. No model reference to the previous step."""

    state_indices: torch.Tensor
    has_initial_state: torch.Tensor
    cu_seqlens: torch.Tensor
    pool_size: int
    num_tokens: int
    null_block_id: int
    seen_layers: set[str]
    conv_indices: torch.Tensor
    conv_initial: torch.Tensor
    read: torch.Tensor | None
    write: torch.Tensor | None
    cu: torch.Tensor

    def matches(self, prefix, indices, initial, cu, pool_size, num_tokens, null_block_id) -> bool:
        return (
            indices is self.state_indices
            and initial is self.has_initial_state
            and cu is self.cu_seqlens
            and pool_size == self.pool_size
            and num_tokens == self.num_tokens
            and null_block_id == self.null_block_id
            and prefix not in self.seen_layers
        )

    def _build_read_write(self) -> None:
        """Materialize the non-CP indices once, including after a CP-only layer."""
        self.write = torch.where(self.conv_indices == self.null_block_id, -1, self.conv_indices)
        self.read = torch.where(self.conv_initial, self.write, -1)

    @classmethod
    def get_or_build(
        cls,
        *,
        layer_prefix: str,
        forward_context: Any,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        pool_size: int,
        num_tokens: int,
        null_block_id: int,
        build_read_write: bool = True,
    ) -> _StepPrefillIndexCache:
        cache = getattr(forward_context, "_omni_gdn_prefill_indices", None)
        if cache is not None and cache.matches(
            layer_prefix, state_indices, has_initial_state, cu_seqlens, pool_size, num_tokens, null_block_id
        ):
            cache.seen_layers.add(layer_prefix)
            if build_read_write and (cache.read is None or cache.write is None):
                cache._build_read_write()
            return cache

        if HAS_TRITON and state_indices.numel() == 1 and state_indices.is_cuda:
            packed = torch.empty(3, device=state_indices.device, dtype=torch.int32)
            _prepare_single_prefill_kernel[(1,)](
                state_indices,
                cu_seqlens,
                cu_seqlens.stride(0),
                packed,
                pool_size,
                num_tokens,
                null_block_id,
                num_warps=1,
            )
            cu, indices = packed[:2], packed[2:]
        else:
            indices = state_indices.to(torch.int32).contiguous()
            cu = cu_seqlens.to(torch.int32).contiguous()
            if cu.data_ptr() % 8:
                cu = cu.clone()
        cache = cls(
            state_indices,
            has_initial_state,
            cu_seqlens,
            pool_size,
            num_tokens,
            null_block_id,
            {layer_prefix},
            indices,
            has_initial_state.contiguous(),
            None,
            None,
            cu,
        )
        if build_read_write:
            cache._build_read_write()
        forward_context._omni_gdn_prefill_indices = cache
        return cache


def _fast_forward_core_sm120(
    layer: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    *,
    orig_forward_core: Any,
    sm120_fn: Any,
    use_cp: Any,
    cp_spec: _SM120CP1ChunkSpec | None = None,
    causal_conv1d_fn: Any = None,
    fused_post_conv_prep: Any = None,
    fused_sigmoid_gating_delta_rule_update: Any = None,
    device: torch.device,
    get_forward_context: Any,
    gdn_metadata_cls: type,
    gdn_prefill_conv: Any,
    gdn_prefill_conv_supported: Any,
    is_conv_state_dim_first: Any,
    null_block_id: int,
    envs_mod: Any,
) -> Any:
    context = get_forward_context()
    raw = context.attn_metadata
    meta = raw.get(layer.prefix) if isinstance(raw, dict) else None
    if not isinstance(meta, gdn_metadata_cls) or meta.num_prefills <= 0:
        return orig_forward_core(mixed_qkv, b, a, core_attn_out)

    num_dec = int(meta.num_decodes)
    nt_dec = int(meta.num_decode_tokens)
    nt_pre = int(meta.num_prefill_tokens)
    nt_total = int(meta.num_actual_tokens)
    if (
        num_dec < 0
        or nt_dec != num_dec
        or meta.num_spec_decodes != 0
        or meta.num_spec_decode_tokens != 0
        or meta.spec_sequence_masks is not None
        or meta.checkpoint is not None
        or meta.flashinfer_checkpoint_plan is not None
        or nt_total != nt_dec + nt_pre
        or not 0 < nt_pre < _CP_MIN_TOKENS
        or layer.gdn_prefill_backend != "flashinfer"
        or layer.use_replayssm
        or envs_mod.VLLM_BATCH_INVARIANT
        or _flashinfer_api_logging_enabled()
        or mixed_qkv.device != device
        or torch.accelerator.current_device_index() != device.index
        or torch.cuda.is_current_stream_capturing()
        or context.cudagraph_runtime_mode.name not in ("NONE", "PIECEWISE")
    ):
        return orig_forward_core(mixed_qkv, b, a, core_attn_out)

    indices = meta.prefill_state_indices
    initial = meta.prefill_has_initial_state
    cu = meta.prefill_query_start_loc
    if (
        indices is None
        or initial is None
        or cu is None
        or meta.non_spec_state_indices_tensor is None
        or meta.non_spec_query_start_loc is None
        or meta.has_initial_state is None
    ):
        return orig_forward_core(mixed_qkv, b, a, core_attn_out)
    if (
        indices.device != device
        or initial.device != device
        or cu.device != device
        or indices.ndim != 1
        or indices.numel() < meta.num_prefills
        or indices.dtype not in (torch.int32, torch.int64)
        or initial.shape != indices.shape
        or initial.dtype != torch.bool
        or cu.shape != (indices.numel() + 1,)
        or cu.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Invalid GDN prefill slot, mask or offset tensor")

    tp = layer.tp_size
    if (
        tp <= 0
        or layer.num_k_heads <= 0
        or layer.num_v_heads <= 0
        or layer.num_k_heads % tp
        or layer.num_v_heads % tp
        or layer.num_v_heads % layer.num_k_heads
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
        or layer.conv1d.bias is not None
        or layer.activation not in ("silu", "swish")
    ):
        return orig_forward_core(mixed_qkv, b, a, core_attn_out)

    hk, hv = layer.num_k_heads // tp, layer.num_v_heads // tp
    width = (2 * hk + hv) * 128
    conv, ssm = layer.kv_cache[:2]
    if conv.ndim != 3 or ssm.ndim != 4 or conv.size(0) != ssm.size(0) or mixed_qkv.dtype != torch.bfloat16:
        return orig_forward_core(mixed_qkv, b, a, core_attn_out)

    if (
        core_attn_out.ndim != 3
        or core_attn_out.shape[0] < nt_total
        or core_attn_out.shape[1:] != (hv, 128)
        or core_attn_out.dtype != torch.bfloat16
        or core_attn_out.device != device
    ):
        raise ValueError("Expected a BF16 GDN output buffer [tokens, local value heads, 128] on the layer device")
    out_prefill = core_attn_out[nt_dec:nt_total]
    if (
        not core_attn_out.is_contiguous()
        or core_attn_out.data_ptr() % 16
        or not out_prefill.is_contiguous()
        or out_prefill.data_ptr() % 16
    ):
        raise ValueError("GDN output must be contiguous and 16-byte aligned")

    # Check stock CP dispatch and metadata aliasing before any GPU index ops
    # so unsupported CP steps incur zero GPU overhead or host sync.
    conv_slots, conv_cu, conv_initial = (
        meta.non_spec_state_indices_tensor,
        meta.non_spec_query_start_loc,
        meta.has_initial_state,
    )
    if num_dec == 0:
        separate = (
            (indices is not conv_slots and not indices.is_set_to(conv_slots))
            or (initial is not conv_initial and not initial.is_set_to(conv_initial))
            or (cu is not conv_cu and not cu.is_set_to(conv_cu))
        )
        if separate:
            return orig_forward_core(mixed_qkv, b, a, core_attn_out)
    else:
        if (
            causal_conv1d_fn is None
            or fused_post_conv_prep is None
            or fused_sigmoid_gating_delta_rule_update is None
            or conv_slots.device != device
            or conv_cu.device != device
            or conv_initial.device != device
            or conv_slots.ndim != 1
            or conv_cu.ndim != 1
            or conv_initial.ndim != 1
            or conv_slots.numel() != num_dec + indices.numel()
            or conv_initial.numel() != num_dec + initial.numel()
            or conv_cu.numel() != num_dec + cu.numel()
            or not indices.is_set_to(conv_slots[num_dec:])
            or not initial.is_set_to(conv_initial[num_dec:])
            or conv_slots.dtype not in (torch.int32, torch.int64)
            or conv_cu.dtype not in (torch.int32, torch.int64)
            or conv_initial.dtype != torch.bool
        ):
            return orig_forward_core(mixed_qkv, b, a, core_attn_out)

    cp_chunk_len = 0
    if use_cp(indices.numel() * hv):
        # Single-chunk CP in-place is race-free ONLY for a single sequence
        # fitting inside one CP chunk (num_cp_chunks == 1: the sole CTA per head
        # reads initial_state before writing final state, and never reads
        # fixed_state). Multi-chunk or multi-seq CP delegates to stock vLLM.
        if cp_spec is None or indices.numel() != 1:
            return orig_forward_core(mixed_qkv, b, a, core_attn_out)
        cp_chunk_len = cp_spec.choose_chunk_len(nt_pre, hv, total_seqlen=nt_pre, num_seqs=1)
        if not isinstance(cp_chunk_len, int) or cp_chunk_len < 64 or cp_chunk_len % 64 != 0 or nt_pre > cp_chunk_len:
            return orig_forward_core(mixed_qkv, b, a, core_attn_out)

    weight = layer.conv1d.weight
    x_prefill = mixed_qkv[nt_dec:nt_total]
    if (
        any(t.device != device for t in (a, b, weight, conv, ssm, layer.A_log, layer.dt_bias))
        or ssm.dtype != torch.float32
        or ssm.shape[1:] != (hv, 128, 128)
        or ssm.stride()[1:] != (128 * 128, 128, 1)
        or ssm.stride(0) < hv * 128 * 128
        or ssm.stride(0) % 4 != 0
        or ssm.data_ptr() % 16
        or weight.shape != (width, 1, 4)
        or mixed_qkv.ndim != 2
        or mixed_qkv.size(0) < nt_total
        or mixed_qkv.size(1) != width
        or x_prefill.shape != (nt_pre, width)
        or (num_dec > 0 and mixed_qkv.stride(1) != 1)
        or any(
            t.ndim != 2 or t.size(0) < nt_total or t.size(1) != hv or t.dtype != torch.bfloat16 or t.stride(1) != 1
            for t in (a, b)
        )
        or layer.A_log.shape != (hv,)
        or layer.A_log.dtype != torch.float32
        or not layer.A_log.is_contiguous()
        or layer.dt_bias.shape != (hv,)
        or layer.dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or not layer.dt_bias.is_contiguous()
    ):
        return orig_forward_core(mixed_qkv, b, a, core_attn_out)

    conv = conv if is_conv_state_dim_first() else conv.transpose(-1, -2)
    weights = weight.squeeze(1)
    # Recheck every call: the stock predicate depends on x_prefill's strides AND
    # pointer alignment, which can change between views of the same shape.
    if (
        conv.stride()[1:] not in ((conv.size(2), 1), (1, width))
        or conv.stride(0) < width * conv.size(2)
        or not gdn_prefill_conv_supported(x_prefill, weights, conv, layer.head_k_dim, layer.head_v_dim)
    ):
        return orig_forward_core(mixed_qkv, b, a, core_attn_out)

    step = _StepPrefillIndexCache.get_or_build(
        layer_prefix=layer.prefix,
        forward_context=context,
        state_indices=indices,
        has_initial_state=initial,
        cu_seqlens=cu,
        pool_size=ssm.size(0),
        num_tokens=nt_pre,
        null_block_id=null_block_id,
        build_read_write=(cp_chunk_len == 0),
    )

    # No fallback after this point: convolution advances the live cache.
    if num_dec > 0:
        # The builder's convolution metadata covers the entire mixed batch.
        # This honors every initial-state mask, leaves the projection untouched
        # and rounds to BF16 before normalization, exactly as stock mixed does.
        conv_cu = conv_cu.contiguous()
        conv_out = causal_conv1d_fn(
            mixed_qkv[:nt_total].transpose(0, 1),
            weights,
            None,
            activation=layer.activation,
            conv_states=conv,
            has_initial_state=conv_initial.contiguous(),
            cache_indices=conv_slots,
            query_start_loc=conv_cu,
            metadata=meta,
        ).transpose(0, 1)
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=conv_out[nt_dec:],
            a=a[nt_dec:nt_total],
            b=b[nt_dec:nt_total],
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            num_k_heads=hk,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
            apply_l2norm=True,
            output_g_exp=True,
            beta_scale=layer.beta_scale,
        )
        # The recurrent wrapper makes Q/K/V contiguous itself. Pass views to
        # avoid the extra packing cat in rearrange_mixed_qkv.
        query_dec, key_dec, value_dec = conv_out[:nt_dec].split((hk * 128, hk * 128, hv * 128), dim=-1)
        core_attn_out_dec, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log,
            a=a[:nt_dec],
            b=b[:nt_dec],
            dt_bias=layer.dt_bias,
            q=query_dec.view(1, nt_dec, hk, 128),
            k=key_dec.view(1, nt_dec, hk, 128),
            v=value_dec.view(1, nt_dec, hv, 128),
            initial_state=ssm,
            inplace_final_state=True,
            cu_seqlens=conv_cu[: num_dec + 1],
            ssm_state_indices=conv_slots[:num_dec],
            use_qk_l2norm_in_kernel=True,
            beta_scale=layer.beta_scale,
        )
        core_attn_out[:nt_dec].copy_(core_attn_out_dec.squeeze(0))
    else:
        q, k, v, g, beta = gdn_prefill_conv(
            x_prefill,
            weights,
            conv,
            query_start_loc=step.cu,
            cache_indices=step.conv_indices,
            has_initial_state=step.conv_initial,
            a=a[:nt_total],
            b=b[:nt_total],
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            num_k_heads=hk,
            head_dim=layer.head_k_dim,
            output_g_exp=True,
            beta_scale=layer.beta_scale,
        )
    scale = 1.0 / math.sqrt(layer.head_k_dim)
    if cp_chunk_len > 0:
        assert cp_spec is not None
        _zero_single_state_if_uninit(ssm, step.conv_indices, step.conv_initial, null_block_id)
        stream = cp_spec.cu_stream_cls(torch.cuda.current_stream(device).cuda_stream)
        t_buf = cp_spec.t_precompute(
            k,
            beta,
            step.cu,
            nt_pre,
            max_seqlen=nt_pre,
            _skip_check=True,
            _device=device,
            _stream=stream,
        )
        dummy_fixed = _get_cp_dummy_fixed_state(device, hv)
        cp_spec.prefill(
            out_prefill,
            ssm,
            q,
            k,
            v,
            t_buf,
            dummy_fixed,
            g,
            scale,
            step.cu,
            nt_pre,
            cp_chunk_len=cp_chunk_len,
            max_seqlen=nt_pre,
            initial_state=ssm,
            state_indices=step.conv_indices,
            _skip_check=True,
            _device=device,
            _stream=stream,
        )
        return None

    sm120_fn(
        o=out_prefill,
        state=ssm,
        q=q,
        k=k,
        v=v,
        init_state=ssm,
        alpha=g,
        beta=beta,
        cu_seqlens=step.cu,
        scale=scale,
        state_checkpoints=None,
        checkpoint_cu_starts=None,
        checkpoint_every_n_tokens=0,
        state_indices=step.read,
        output_state_indices=step.write,
    )
    return None


def install_inplace_gdn_prefill(model: nn.Module) -> int:
    """Bind the optimized core only to stock vLLM 0.35.0 GDN instances."""
    try:
        import vllm

        if vllm.__version__ != "0.35.0":
            return 0
        from vllm import envs as envs_mod
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
            causal_conv1d_fn,
            fused_post_conv_prep,
            fused_sigmoid_gating_delta_rule_update,
            gdn_prefill_conv,
            gdn_prefill_conv_supported,
        )
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
    except Exception:
        return 0

    if _vllm_already_uses_inplace_state_indices(QwenGatedDeltaNetAttention):
        return 0

    patched = 0
    for module in model.modules():
        if (
            getattr(module, "gdn_prefill_backend", None) != "flashinfer"
            or getattr(getattr(module, "_forward_core", None), "__func__", None)
            is not QwenGatedDeltaNetAttention._forward_core
            or getattr(getattr(module, "_forward_flashinfer_prefill", None), "__func__", None)
            is not QwenGatedDeltaNetAttention._forward_flashinfer_prefill
        ):
            continue
        device = module.conv1d.weight.device
        resolved = _resolve_sm120_inplace_kernel(device)
        if resolved is None:
            continue
        sm120_fn, use_cp, cp_spec = resolved
        module._forward_core = partial(
            _fast_forward_core_sm120,
            module,
            orig_forward_core=module._forward_core,
            sm120_fn=sm120_fn,
            use_cp=use_cp,
            cp_spec=cp_spec,
            causal_conv1d_fn=causal_conv1d_fn,
            fused_post_conv_prep=fused_post_conv_prep,
            fused_sigmoid_gating_delta_rule_update=fused_sigmoid_gating_delta_rule_update,
            device=device,
            get_forward_context=get_forward_context,
            gdn_metadata_cls=GDNAttentionMetadata,
            gdn_prefill_conv=gdn_prefill_conv,
            gdn_prefill_conv_supported=gdn_prefill_conv_supported,
            is_conv_state_dim_first=is_conv_state_dim_first,
            null_block_id=NULL_BLOCK_ID,
            envs_mod=envs_mod,
        )
        patched += 1
    if patched:
        logger.info("MiniCPM-o 5.5 enabled in-place SM120 FlashInfer GDN prefill on %d layers", patched)
    return patched
