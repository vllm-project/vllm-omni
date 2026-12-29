# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Framework boundaries for Talker codec sampling.

Production stochastic sampling uses a logits-filter boundary implemented in
graph-capturable tensor ops: stop-token censoring, repetition penalty,
frequency/presence penalties, temperature, min-p, top-k, then top-p over the
top-k-filtered distribution keeping at least one candidate, while native NPU
operators keep softmax and ``torch.multinomial`` semantics (including
Generator state) unchanged. ``logit_bias`` and ``allowed_token_ids`` are NOT
implemented here -- this filter has no reader for them -- so when the K-step
stream is armed the scheduler rejects requests that set either field
(finished as FINISHED_ERROR at admission) instead of silently sampling a
different codec distribution than a single-frame deployment would.

Order and defaults follow the engine's single-frame path so that enabling the
multi-frame (K-step) decode does not change the sampling semantics:
``vllm/v1/worker/gpu/sample/sampler.py`` for the logit pipeline and
``vllm/v1/worker/gpu/sample/logits_processor.py`` for its processors. Every added knob is a
no-op at its default value.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from vllm_omni.utils.device_copy import PinnedHostBuffer, index_to_device

if TYPE_CHECKING:
    import numpy as np

logger = init_logger(__name__)

VOCAB_SIZE = 6562
HISTORY_WINDOW = 16
# Temperature cutoff for treating a row as greedy.
_SAMPLING_EPS = 1e-5

# Engine steps 6a+7b run as one Triton kernel on NPU (adopted 2026-10-17 after a
# 200-case bit-exact verification). Two independent controls:
#   - ``talker_codec_fused_prelude: false`` in the stage connector's ``extra``
#     block forces the eager chain (accuracy triage, e.g. after a CANN/torch_npu
#     upgrade). The key is a no-op off NPU or without Triton.
#   - ``_FUSED_PRELUDE_OK`` is a process-wide, permanent latch: one failed
#     compile or launch turns it off and every later step takes the eager chain.
_FUSED_PRELUDE_OK = True
_FUSED_PRELUDE_WARMED = False
_CUDA_FUSED_PRELUDE_OK = True
_CUDA_STATE_ADVANCE_OK = True
_CUDA_FUSED_PRELUDE_WARMED = False
_CUDA_KSTEP_CONTROLS_OK = True
_CUDA_KSTEP_CONTROLS_WARMED = False
_PRELUDE_BLOCK = 1024

# Engine step 7d (top-k + top-p) runs as one Triton kernel on NPU when both
# filters are active -- the stochastic tail right after the fused prelude.
# Same two controls as the prelude: ``talker_codec_fused_tail: false`` in the
# stage connector's ``extra`` block forces the eager chain (accuracy triage),
# and ``_TAIL_FUSION_OK`` is a process-wide permanent latch fed by the first
# failed compile/launch. The eager pair is launch-overhead-bound at this
# vocab (per-op fixed cost dominates: 6562-wide and 25-wide eager ops time
# the same), so the fusion removes launches, not arithmetic.
_TAIL_FUSION_OK = True
_TAIL_FUSION_WARMED = False
# The pairwise pass is single-block; wide candidate sets stay eager.
_TAIL_MAX_CANDIDATES = 64

try:  # Triton is optional; unsupported backends keep the eager prologue.
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice as _triton_libdevice
    except Exception:  # pragma: no cover - non-CUDA Triton builds
        _triton_libdevice = None

    @triton.jit
    def _cuda_censor_rep_pen_temp_kernel(
        logits_ptr,
        hist_ptr,
        hlen_ptr,
        step_ptr,
        min_ptr,
        pen_ptr,
        temp_ptr,
        out_ptr,
        eos_id: tl.constexpr,
        eos_window_masked: tl.constexpr,
        vocab_size: tl.constexpr,
        hist_len: tl.constexpr,
        block_size: tl.constexpr,
    ):
        """Fused CUDA censor + rep-penalty + temperature (0-ULP vs eager torch.pow / div)."""
        row = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1)
        offs = pid_v * block_size + tl.arange(0, block_size)
        mask = offs < vocab_size

        hlen = tl.load(hlen_ptr + row).to(tl.int32)
        step = tl.load(step_ptr + row).to(tl.int32)
        min_tok = tl.load(min_ptr + row).to(tl.int32)
        pen = tl.load(pen_ptr + row).to(tl.float32)
        temp = tl.load(temp_ptr + row).to(tl.float32)

        count = tl.zeros([block_size], dtype=tl.int32)
        hist_row = hist_ptr + row * hist_len
        for h in tl.static_range(hist_len):
            tok = tl.load(hist_row + h).to(tl.int32)
            count += tl.where((h < hlen) & (offs == tok), 1, 0)

        x = tl.load(logits_ptr + row * vocab_size + offs, mask=mask, other=0.0).to(tl.float32)
        censor = (step < min_tok) | eos_window_masked
        x = tl.where(censor & (offs == eos_id), -float("inf"), x)

        alpha = _triton_libdevice.pow(pen, count.to(tl.float32))
        x = tl.where(x < 0.0, x * alpha, tl.div_rn(x, alpha))
        x = tl.div_rn(x, temp)
        tl.store(out_ptr + row * vocab_size + offs, x, mask=mask)

    @triton.jit
    def _cuda_codec_state_advance_kernel(
        hist_in_ptr,
        hlen_in_ptr,
        step_in_ptr,
        max_ptr,
        fin_in_ptr,
        sampled_ptr,
        hist_out_ptr,
        hlen_out_ptr,
        step_out_ptr,
        fin_out_ptr,
        emit_out_ptr,
        eos_id: tl.constexpr,
        ignore_eos: tl.constexpr,
        hist_len: tl.constexpr,
    ):
        """Single-block exact B=1 codec device-state transition (0-ULP)."""
        sampled = tl.load(sampled_ptr).to(tl.int32)
        fin_in = tl.load(fin_in_ptr) != 0
        step_in = tl.load(step_in_ptr).to(tl.int32)
        max_tok = tl.load(max_ptr).to(tl.int32)
        hlen_in = tl.load(hlen_in_ptr).to(tl.int32)

        active = ~fin_in
        next_step = tl.where(active, step_in + 1, step_in)
        is_eos = False if ignore_eos else (sampled == eos_id)
        reached_limit = active & (next_step >= max_tok)
        fin_out = fin_in | is_eos | reached_limit
        emit = active & (~is_eos) & (~reached_limit)

        idx = tl.arange(0, hist_len)
        cur_h = tl.load(hist_in_ptr + idx).to(tl.int32)
        shift_src = tl.minimum(idx + 1, hist_len - 1)
        shifted = tl.where(idx < hist_len - 1, tl.load(hist_in_ptr + shift_src).to(tl.int32), sampled)
        append_at = tl.maximum(0, tl.minimum(hlen_in, hist_len - 1))
        appended = tl.where(idx == append_at, sampled, cur_h)
        cand = tl.where(hlen_in >= hist_len, shifted, appended)
        new_h = tl.where(emit, cand, cur_h)

        tl.store(hist_out_ptr + idx, new_h)
        new_hlen = tl.minimum(hlen_in + emit.to(tl.int32), hist_len)
        tl.store(hlen_out_ptr, new_hlen)
        tl.store(step_out_ptr, next_step)
        tl.store(fin_out_ptr, fin_out.to(tl.int8))
        tl.store(emit_out_ptr, emit.to(tl.int8))

    @triton.jit
    def _rep_pen_temp_kernel(
        x_ptr,
        hist_ptr,
        hlen_ptr,
        pen_ptr,
        temp_ptr,
        out_ptr,
        vocab_size: tl.constexpr,
        hist_len: tl.constexpr,
        block_size: tl.constexpr,
    ):
        """One pass over the vocab: history-count rep penalty, then /temp.

        Bit-for-bit twin of the eager pair `_repetition_penalty_scaling`
        plus `logits / temperature`: integer counts, the same exp2/log2 pow
        form the eager torch.pow compiles to, and the same op order
        (sign-dependent penalty first, temperature division last).
        """
        pid = tl.program_id(0)
        offs = pid * block_size + tl.arange(0, block_size)
        mask = offs < vocab_size
        pen = tl.load(pen_ptr)
        temp = tl.load(temp_ptr)
        hlen = tl.load(hlen_ptr)
        count = tl.zeros([block_size], dtype=tl.int32)
        for h in tl.static_range(hist_len):
            tok = tl.load(hist_ptr + h).to(tl.int32)
            count += tl.where((offs == tok) & (h < hlen), 1, 0)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.exp2(tl.log2(pen) * count.to(tl.float32))
        x = tl.where(x < 0, x * alpha, x / alpha)
        x = x / temp
        tl.store(out_ptr + offs, x, mask=mask)

    @triton.jit
    def _cuda_codec_prelude_kernel(
        x_ptr,
        hist_ptr,
        step_ptr,
        min_ptr,
        stop_ptr,
        pen_ptr,
        temp_ptr,
        out_ptr,
        eos_id: tl.constexpr,
        vocab: tl.constexpr,
        block: tl.constexpr,
        hist: tl.constexpr,
    ):
        row = tl.program_id(0)
        offsets = tl.program_id(1) * block + tl.arange(0, block)
        valid = offsets < vocab
        count = tl.zeros((block,), tl.int32)
        for index in tl.static_range(hist):
            token = tl.load(hist_ptr + row * hist + index)
            count += ((token >= 0) & (offsets == token)).to(tl.int32)
        scores = tl.load(x_ptr + row * vocab + offsets, valid, other=0.0)
        stop = tl.load(stop_ptr + row * vocab + offsets, valid, other=False)
        censor = tl.load(step_ptr + row) < tl.load(min_ptr + row)
        scores = tl.where(censor & (stop | (offsets == eos_id)), -float("inf"), scores)
        penalty = tl.load(pen_ptr + row)
        alpha = tl.exp2(tl.log2(penalty) * count.to(tl.float32))
        scores = tl.where(scores < 0, scores * alpha, scores / alpha)
        temperature = tl.load(temp_ptr + row)
        scores = scores / tl.where(temperature == 0, 1.0, temperature)
        tl.store(out_ptr + row * vocab + offsets, scores, valid)

    @triton.jit
    def _advance_codec_frame(
        sampled,
        history,
        steps,
        finished,
        last,
        limits,
        stop_mask,
        row_ids,
        tokens,
        emits,
        stops,
        eos_id: tl.constexpr,
        vocab: tl.constexpr,
        window: tl.constexpr,
    ):
        row = tl.program_id(0)
        token = tl.load(sampled + row)
        step = tl.load(steps + row)
        done = tl.load(finished + row)
        stop_row = tl.load(row_ids + row)
        stop = (token == eos_id) | tl.load(stop_mask + stop_row * vocab + token) | (step + 1 >= tl.load(limits + row))
        emit = ~(done | stop)
        idx = tl.arange(0, window)
        following = tl.load(history + row * window + idx + 1, idx < window - 1, other=0)
        shifted = tl.where(idx == window - 1, token, following)
        tl.store(history + row * window + idx, shifted, emit)
        tl.store(tokens + row, token)
        tl.store(emits + row, emit)
        tl.store(stops + row, done | stop)
        tl.store(steps + row, step + 1, ~done)
        tl.store(finished + row, done | stop)
        tl.store(last + row, token, emit)

    @triton.jit
    def _topk_topp_mask_kernel(
        vals_ptr,
        idx_ptr,
        out_ptr,
        top_p,
        K: tl.constexpr,  # noqa: N803 - Triton constexpr naming convention
        KP: tl.constexpr,  # noqa: N803 - Triton constexpr naming convention
        CAND: tl.constexpr,  # noqa: N803 - Triton constexpr naming convention
    ):
        """Single-block fused top-k + top-p mask over one B=1 logits row.

        Semantics equal the eager chain it replaces (top-k ``masked_fill_``
        then the ascending-cumsum top-p): candidate ``i`` is removed iff the
        prob mass of strictly-smaller candidates plus its own prob stays
        ``<= 1 - top_p`` -- the ascending ``cumsum <= 1 - top_p`` predicate
        evaluated on the top-k-filtered distribution. The largest candidate
        is never removed (total mass 1 > 1 - top_p for top_p < 1), so the
        eager guard ``remove[..., -1:] = False`` holds by construction.
        Ties are ordered by candidate index: inside a tie group the cumsum is
        the strict prefix plus ``k`` copies of the (equal) ``q``, so a group
        keeps the same number of members whatever order it is walked in.
        Which members those are does depend on the order -- here the order
        ``torch.topk`` returns, in the eager path the order of ``torch.sort``
        with its default ``stable=False`` -- and neither order is specified,
        so only the kept count and the kept values are guaranteed to match
        the eager path, not the identity of the kept members. ``-inf`` top-k
        padding candidates carry zero prob and sort before every finite value,
        so both paths always remove them.

        The eager top-k drops only logits strictly below the kth value, so
        the candidate row is wider than ``K``: the host loads ``CAND >= K``
        candidates and the kernel keeps every one at or above ``vals[K - 1]``
        -- ties included -- instead of truncating the tied tail. Reading the
        boundary value needs no host round-trip (``K - 1 < CAND`` always, and
        this kernel runs inside graph capture): a one-hot selection reduced
        with ``tl.max`` extracts it.

        ``out`` arrives pre-filled with ``-inf`` from the caller and the kernel
        only scatters the kept candidates: filling and scattering from the same
        program let two lanes order their writes to one address arbitrarily.
        """
        offs = tl.arange(0, KP)
        cand = offs < CAND
        v = tl.load(vals_ptr + offs, mask=cand, other=float("-inf"))
        # Tie-inclusive kth threshold, matching the eager ``masked_fill_``.
        kth = tl.max(tl.where(offs == K - 1, v, float("-inf")), axis=0)
        cand = cand & (v >= kth)
        mx = tl.max(v, axis=0)
        e = tl.where(cand, tl.exp(v - mx), 0.0)
        q = e / tl.sum(e, axis=0)
        # The ascending order must be decided on the raw logits, not on q:
        # softmax is monotonic so v_j < v_i iff q_j < q_i, but tl.exp and the
        # eager softmax exp can differ by ~1e-7 relative -- enough to flip the
        # order of near-equal neighbours on near-flat rows, which shifts the
        # ascending prefix by one candidate. The raw logits carry no
        # computation and therefore no implementation drift.
        vi = tl.reshape(v, (KP, 1))
        vj = tl.reshape(v, (1, KP))
        qj = tl.reshape(q, (1, KP))
        # Equal candidates accumulate too, in index order. A strictly-less
        # prefix leaves a tie group at ``smaller == 0``, and 25 equal candidates
        # with ``top_p=0.85`` would then lose every member and return an all
        # ``-inf`` row, while the eager cumsum keeps a prefix of the group.
        ii = tl.reshape(offs, (KP, 1))
        jj = tl.reshape(offs, (1, KP))
        before = (vj < vi) | ((vj == vi) & (jj < ii))
        smaller = tl.sum(tl.where(before, qj, 0.0), axis=1)
        keep = cand & ((smaller + q) > (1.0 - top_p))
        gids = tl.load(idx_ptr + offs, mask=cand, other=0)
        tl.store(out_ptr + gids, v, mask=keep)

    @triton.jit
    def _validate_argmax(probabilities, ratios, output, valid, n: tl.constexpr, block: tl.constexpr):
        offsets = tl.arange(0, block)
        p = tl.load(probabilities + offsets, offsets < n, other=0.0)
        r = tl.load(ratios + offsets, offsets < n, other=-float("inf"))
        finite_nonnegative = (p >= 0.0) & (p < float("inf"))
        legal = (tl.sum(finite_nonnegative.to(tl.int32), 0) == block) & (tl.sum(p, 0) > 0.0)
        token = tl.argmax(r, 0, tie_break_left=True)
        tl.store(output, token.to(tl.int64))
        tl.store(valid, legal)

    @triton.jit
    def _cuda_sample_kstep_controls_kernel(
        logits_ptr,
        stride0,
        stride1,
        cu_num_logits_ptr,
        seq_lens_ptr,
        idx_mapping_ptr,
        prefill_len_ptr,
        packed_ptr,
        num_sampled_ptr,
        num_rejected_ptr,
        total_rows,
        width: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pos = tl.arange(0, block)
        in_width = pos < width

        start = tl.load(cu_num_logits_ptr + row).to(tl.int64)
        end = tl.load(cu_num_logits_ptr + row + 1).to(tl.int64)
        length = (end - start).to(tl.int32)

        req_state_idx = tl.load(idx_mapping_ptr + row).to(tl.int64)
        seq_len = tl.load(seq_lens_ptr + row).to(tl.int32)
        prefill_len = tl.load(prefill_len_ptr + req_state_idx).to(tl.int32)
        is_chunked_prefilling = seq_len < prefill_len

        valid = in_width & (pos < length)
        idx = tl.minimum(start + pos.to(tl.int64), total_rows - 1)
        l0 = tl.load(logits_ptr + idx * stride0, mask=in_width, other=0.0)
        l1 = tl.load(logits_ptr + idx * stride0 + stride1, mask=in_width, other=0.0)
        ctrl = tl.where(l1 > l0, 1, 0).to(tl.int32)

        stops = valid & (ctrl == 1)
        first_stop = tl.min(tl.where(stops, pos, width), axis=0)
        counts = tl.minimum(length, first_stop + 1)
        num_sampled = tl.where(is_chunked_prefilling, 0, counts)
        num_rejected = tl.where(is_chunked_prefilling, 0, length - num_sampled)

        out_val = tl.where(pos < num_sampled, ctrl, -1)
        tl.store(packed_ptr + row * width + pos, out_val, mask=in_width)
        tl.store(num_sampled_ptr + row, num_sampled)
        tl.store(num_rejected_ptr + row, num_rejected)

    _HAS_TRITON = True
except Exception:  # pragma: no cover - triton missing/CPU
    _HAS_TRITON = False


def _sample_cuda(probabilities: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    if (
        _HAS_TRITON
        and probabilities.is_cuda
        and torch.version.hip is None
        and probabilities.dtype == torch.float32
        and probabilities.ndim == 2
        and probabilities.shape[0] == 1
        and probabilities.is_contiguous()
        and 0 < probabilities.shape[1] <= 8192
    ):
        noise = torch.empty_like(probabilities).exponential_(1, generator=generator)
        ratios = probabilities / noise
        output = torch.empty(1, dtype=torch.long, device=probabilities.device)
        valid = torch.empty(1, dtype=torch.bool, device=probabilities.device)
        width = probabilities.shape[1]
        with torch.accelerator.device_index(probabilities.device.index):
            _validate_argmax[(1,)](probabilities, ratios, output, valid, width, triton.next_power_of_2(width))
        torch._assert_async(valid, "probability tensor contains inf, nan or a negative value, or has zero mass")
        return output
    return torch.multinomial(probabilities, 1, generator=generator).reshape(1)


def draw_seeded_codec_ids(
    processed_logits: torch.Tensor,
    *,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    temperature: torch.Tensor,
    host_temperature: np.ndarray,
    generators: dict[int, torch.Generator],
    has_topp_only_rows: bool = True,
    use_fp64_gumbel: bool = False,
) -> torch.Tensor:
    """Return one codec id per row using per-request seeded exponential draws.

    MRv2 normally uses a different Triton Gumbel stream. Keep the model
    exponential stream so a seed produces the same codec sequence.

    ``temperature`` is one value per row, on the same device as
    ``processed_logits``; ``host_temperature`` holds the same values on the
    host, so branch decisions never read the device. An all-greedy batch
    returns the argmax and does not touch ``generators``. A mixed batch draws
    every row, then restores the argmax on greedy rows.
    """
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

    from vllm_omni.utils.seeded_exponential import categorical_sample as random_sample

    if processed_logits.ndim != 2:
        raise ValueError(f"codec logits must be 2D, got {tuple(processed_logits.shape)}")
    num_rows = processed_logits.shape[0]
    if temperature.shape[0] != num_rows or host_temperature.shape[0] != num_rows:
        raise ValueError(
            f"temperature rows {temperature.shape[0]}/{host_temperature.shape[0]} != logit rows {num_rows}"
        )
    host_greedy = host_temperature < _SAMPLING_EPS
    # All-greedy steps must not advance the request generators.
    if host_greedy.all():
        return processed_logits.argmax(dim=-1)
    filtered = apply_top_k_top_p(processed_logits.clone(), top_k, top_p, has_topp_only_rows=has_topp_only_rows)
    sampled = random_sample(filtered.softmax(dim=-1, dtype=torch.float32), generators, use_fp64_gumbel)
    if host_greedy.any():
        greedy = temperature.reshape(-1) < _SAMPLING_EPS
        sampled = torch.where(greedy, processed_logits.argmax(dim=-1), sampled)
    return sampled


@dataclass(frozen=True)
class TalkerCodecDeviceState:
    history: torch.Tensor
    history_len: torch.Tensor
    step: torch.Tensor
    max_tokens: torch.Tensor
    finished: torch.Tensor
    # Whole-stream occurrence counts, one entry per codec id, or ``None`` when
    # the request set neither frequency_penalty nor presence_penalty. The engine
    # derives both penalties from the request's entire prompt+output sequence
    # (``model_executor/layers/utils.py:73-78``), which the 16-frame ``history``
    # window cannot express; this tensor is rebuilt from the host-side record at
    # every chunk boundary and advanced in place per frame. It is mutated rather
    # than re-allocated because a fresh VOCAB_SIZE-wide tensor per frame would
    # be an allocation per decode step.
    full_bins: torch.Tensor | None = None
    # Per-frame scratch for the repetition-penalty histogram over the history
    # window, (1, VOCAB_SIZE) float32, allocated once per request/segment and
    # zeroed in place each frame -- same rationale as full_bins: a fresh
    # VOCAB_SIZE-wide tensor per frame would be an allocation per decode step.
    rep_counts: torch.Tensor | None = None


@dataclass(frozen=True)
class TalkerCodecSampleResult:
    sampled_token: torch.Tensor
    state: TalkerCodecDeviceState
    emit: torch.Tensor


def kstep_sampling_key(
    sampling: tuple, *, fused_prelude: bool = False
) -> tuple[tuple[bool, int, float, tuple[int, ...]], ...]:
    """Keep graph identity and native filtering groups identical.

    CUDA cumsum uses different scans for single and multiple rows. For
    top-p, preserve the original group boundaries even when a disabled
    top-k or device stop mask would otherwise allow groups to merge.
    """
    mixed = any((row[1], row[3]) != (sampling[0][1], sampling[0][3]) for row in sampling[1:])
    keys = []
    for temperature, top_k, top_p, stop_ids in sampling:
        stochastic = bool(temperature)
        k = int(top_k) if stochastic else 0
        p = float(top_p) if stochastic else 1.0
        nucleus = 0.0 < p < 1.0
        preserve_group = mixed and nucleus
        keys.append(
            (
                stochastic,
                k if preserve_group else max(0, k),
                p if nucleus else 1.0,
                () if fused_prelude and not preserve_group else tuple(stop_ids),
            )
        )
    return tuple(keys)


def is_homogeneous_fused_nucleus(sampling: tuple, *, fused_prelude: bool) -> bool:
    """Whether all rows share one stochastic top-k/top-p profile handled by fused Philox nucleus."""
    if not fused_prelude or not sampling:
        return False
    keys = kstep_sampling_key(sampling, fused_prelude=True)
    first = keys[0]
    stochastic, top_k, top_p, _stop_ids = first
    return stochastic and 0 < top_k <= 32 and 0.0 < top_p < 1.0 and all(key == first for key in keys[1:])


def is_homogeneous_fused_philox_draw(sampling: tuple, *, fused_prelude: bool) -> bool:
    """Whether all rows share one stochastic profile handled by on-the-fly Philox draw."""
    if not fused_prelude or not sampling:
        return False
    keys = kstep_sampling_key(sampling, fused_prelude=True)
    first = keys[0]
    if not all(key == first for key in keys[1:]):
        return False
    stochastic, top_k, top_p, _stop_ids = first
    if not stochastic:
        return False
    return (0 < top_k <= 32 and 0.0 < top_p < 1.0) or (top_k == 0 and top_p == 1.0)


@dataclass
class TalkerCudaKStepState:
    """Fixed-address batch workspace; request binding and host commit stay outside capture."""

    history: torch.Tensor
    steps: torch.Tensor
    finished: torch.Tensor
    last_tokens: torch.Tensor
    temperatures: torch.Tensor
    penalties: torch.Tensor
    min_tokens: torch.Tensor
    max_tokens: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    stop_mask: torch.Tensor
    uniforms: torch.Tensor
    tokens: torch.Tensor
    emits: torch.Tensor
    stops: torch.Tensor
    row_ids: torch.Tensor
    prelude_scores: torch.Tensor

    @classmethod
    def allocate(cls, rows: int, frames: int, device: torch.device) -> TalkerCudaKStepState:
        def integers(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.long, device=device)

        def floats(*shape: int) -> torch.Tensor:
            return torch.ones(shape, dtype=torch.float32, device=device)

        return cls(
            history=torch.full((rows, HISTORY_WINDOW), -1, dtype=torch.long, device=device),
            steps=integers(rows),
            finished=torch.zeros(rows, dtype=torch.bool, device=device),
            last_tokens=integers(rows),
            temperatures=floats(rows),
            penalties=floats(rows),
            min_tokens=integers(rows),
            max_tokens=integers(rows),
            top_k=integers(rows),
            top_p=floats(rows),
            stop_mask=torch.zeros((rows, VOCAB_SIZE), dtype=torch.bool, device=device),
            uniforms=floats(frames, rows),
            tokens=integers(frames, rows),
            emits=torch.zeros((frames, rows), dtype=torch.bool, device=device),
            stops=torch.zeros((frames, rows), dtype=torch.bool, device=device),
            row_ids=torch.arange(rows, device=device),
            # Deterministic buffer: snapshot/restore compares it bit-for-bit.
            prelude_scores=torch.zeros((rows, VOCAB_SIZE), dtype=torch.float32, device=device),
            rng_state=torch.zeros((2, rows), dtype=torch.int64, device=device),
        )

    exponential_noise: torch.Tensor | None = None
    rng_state: torch.Tensor | None = None

    def __post_init__(self) -> None:
        # EOS id the native prelude was compiled/lauched for; None means eager.
        self._native_prelude_eos: int | None = None

    def _tensor_fields(self) -> dict[str, torch.Tensor]:
        return {name: value for name, value in vars(self).items() if isinstance(value, torch.Tensor)}

    def _launch_native_prelude(self, logits: torch.Tensor, eos_token_id: int) -> torch.Tensor:
        with torch.accelerator.device_index(logits.device.index):
            _cuda_codec_prelude_kernel[(self.history.shape[0], triton.cdiv(VOCAB_SIZE, _PRELUDE_BLOCK))](
                logits,
                self.history,
                self.steps,
                self.min_tokens,
                self.stop_mask,
                self.penalties,
                self.temperatures,
                self.prelude_scores,
                eos_id=eos_token_id,
                vocab=VOCAB_SIZE,
                block=_PRELUDE_BLOCK,
                hist=HISTORY_WINDOW,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return self.prelude_scores

    def warmup_native_prelude(self, eos_token_id: int, enabled: bool = True) -> bool:
        """Compile/launch outside capture; failure selects eager for this workspace."""
        if self.history.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CUDA codec prelude warmup must run outside capture")
        if enabled and self._native_prelude_eos == eos_token_id:
            return True
        self._native_prelude_eos = None
        if not enabled or not _HAS_TRITON or not self.history.is_cuda or torch.version.hip is not None:
            return False
        try:
            self._launch_native_prelude(torch.zeros_like(self.prelude_scores), eos_token_id)
            torch.cuda.current_stream(self.history.device).synchronize()
        except Exception as exc:
            logger.warning("CUDA codec prelude warmup failed; using eager: %s", exc)
            return False
        self._native_prelude_eos = eos_token_id
        return True

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {name: tensor.clone() for name, tensor in self._tensor_fields().items()}

    def restore(self, snapshot: dict[str, torch.Tensor]) -> None:
        tensors = self._tensor_fields()
        if tensors.keys() != snapshot.keys():
            raise ValueError("CUDA K-step snapshot fields do not match workspace")
        for name, tensor in tensors.items():
            saved = snapshot[name]
            if tensor.shape != saved.shape or tensor.dtype != saved.dtype or tensor.device != saved.device:
                raise ValueError(f"CUDA K-step snapshot layout mismatch: {name}")
        for name, tensor in tensors.items():
            tensor.copy_(snapshot[name])

    def storage_key(self, *, exclude: frozenset[str] = frozenset()) -> tuple:
        return tuple(
            (name, tensor.data_ptr(), tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device)
            for name, tensor in self._tensor_fields().items()
            if name not in exclude
        )

    def sample(self, logits: torch.Tensor, frame: int, eos_token_id: int) -> torch.Tensor:
        """Sample one frame with tensor-only EOS, history and feedback transitions."""
        scores = logits.float().clone()
        # History has only 16 entries; scatter avoids a rows x vocab x history temporary.
        seen = torch.zeros_like(scores, dtype=torch.long)
        seen.scatter_add_(1, self.history.clamp_min(0), (self.history >= 0).long())
        alpha = self.penalties[:, None].pow(seen)
        scores = torch.where(scores < 0, scores * alpha, scores / alpha)
        mask_eos = self.steps < self.min_tokens
        scores.masked_fill_(mask_eos[:, None] & self.stop_mask, float("-inf"))
        scores[:, eos_token_id] = scores[:, eos_token_id].masked_fill(mask_eos, float("-inf"))
        scores = scores / self.temperatures.clamp_min(1e-6)[:, None]
        sorted_scores, indices = scores.sort(dim=-1, descending=True)
        ranks = torch.arange(scores.shape[-1], device=scores.device)[None, :]
        sorted_scores = sorted_scores.masked_fill(
            (self.top_k[:, None] > 0) & (ranks >= self.top_k[:, None]), float("-inf")
        )
        sorted_probs = sorted_scores.softmax(-1)
        remove = (sorted_probs.cumsum(-1) - sorted_probs) > self.top_p[:, None]
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        cdf = sorted_scores.softmax(-1).cumsum(-1)
        choice = (cdf < self.uniforms[frame, :, None]).sum(-1).clamp_max(scores.shape[-1] - 1)
        random_tokens = indices.gather(1, choice[:, None]).squeeze(1)
        sampled = torch.where(self.temperatures == 0, scores.argmax(-1), random_tokens)
        return self.advance(sampled, frame, eos_token_id)

    def sample_native(
        self,
        logits: torch.Tensor,
        frame: int,
        eos_token_id: int,
        sampling: tuple,
        generators: tuple,
        *,
        batched_noise: bool = False,
    ) -> torch.Tensor:
        fused_scores = None
        if (
            logits.is_cuda
            and getattr(self, "_native_prelude_eos", None) == eos_token_id
            and logits.dtype == torch.float32
            and logits.is_contiguous()
            and logits.shape == self.prelude_scores.shape
        ):
            # Do not catch a launch failure here: capture must be aborted by the caller.
            fused_scores = self._launch_native_prelude(logits, eos_token_id)
        elif (
            self.history.is_cuda
            and self._native_prelude_eos == eos_token_id
            and torch.cuda.is_current_stream_capturing()
        ):
            # The graph key assumes a device stop mask. The fallback below
            # embeds the host stop IDs as constants and must stay eager.
            raise RuntimeError("Cannot capture a warmed codec prelude with incompatible logits")
        groups: dict[tuple, list[int]] = {}
        for row, key in enumerate(kstep_sampling_key(sampling, fused_prelude=fused_scores is not None)):
            groups.setdefault(key, []).append(row)

        if (
            batched_noise
            and fused_scores is not None
            and self.rng_state is not None
            and len(groups) == 1
            and _HAS_TRITON
            and torch.version.hip is None
            and fused_scores.is_cuda
            and fused_scores.dtype == torch.float32
            and fused_scores.ndim == 2
            and fused_scores.shape[-1] == VOCAB_SIZE
            and fused_scores.is_contiguous()
            and self.rng_state.shape == (2, fused_scores.shape[0])
            and self.rng_state.dtype == torch.int64
            and self.rng_state.is_cuda
            and self.rng_state.device == fused_scores.device
            and self.rng_state.is_contiguous()
        ):
            stochastic, top_k, top_p, _stop_ids = next(iter(groups))
            if stochastic and 0 < top_k <= 32 and 0.0 < top_p < 1.0:
                from .ops.codec_nucleus import fused_nucleus_philox_draw

                sampled_ids = fused_nucleus_philox_draw(
                    fused_scores,
                    top_k,
                    top_p,
                    self.rng_state,
                    cursor=getattr(self, "_replay_cursor", None),
                    frame=frame,
                )
                return self.advance(sampled_ids, frame, eos_token_id)
            if stochastic and top_k == 0 and top_p == 1.0:
                from .ops.codec_nucleus import fused_softmax_philox_draw

                sampled_ids = fused_softmax_philox_draw(
                    fused_scores,
                    self.rng_state,
                    cursor=getattr(self, "_replay_cursor", None),
                    frame=frame,
                )
                return self.advance(sampled_ids, frame, eos_token_id)

        history = self.history
        lengths = None
        if fused_scores is None:
            lengths = (history >= 0).sum(dim=1)
            positions = torch.arange(HISTORY_WINDOW, device=logits.device)[None, :] + HISTORY_WINDOW - lengths[:, None]
            history = history.gather(1, positions.remainder(HISTORY_WINDOW)).clamp_min(0)

        filtered = [None] * len(generators)
        for (stochastic, top_k, top_p, stop_ids), rows in groups.items():
            if len(rows) == len(sampling):

                def select(tensor):
                    return tensor
            else:
                index = torch.empty(len(rows), dtype=torch.long, device=logits.device)
                for local_row, row in enumerate(rows):
                    index[local_row].fill_(row)

                def select(tensor):
                    return tensor.index_select(0, index)

            if fused_scores is not None:
                scores = _truncate_codec_logits(select(fused_scores), top_k=top_k, top_p=top_p)
            else:
                group_state = TalkerCodecDeviceState(
                    history=select(history),
                    history_len=select(lengths),
                    step=select(self.steps),
                    max_tokens=select(self.max_tokens),
                    finished=select(self.finished),
                )
                scores = prepare_codec_logits(
                    select(logits),
                    group_state,
                    select(self.min_tokens),
                    select(self.temperatures) if stochastic else self.temperatures.new_ones(len(rows)),
                    select(self.penalties),
                    eos_token_id=eos_token_id,
                    top_k=top_k,
                    top_p=top_p,
                    min_tokens_stop_ids=stop_ids,
                    fused_prelude=False,
                )
            for local_row, row in enumerate(rows):
                filtered[row] = scores[local_row : local_row + 1]

        if batched_noise:
            if self.exponential_noise is None:
                raise RuntimeError("batched codec sampling lost both fused nucleus eligibility and exponential noise")
            scores = scores if len(groups) == 1 else torch.cat(filtered)
            probabilities = scores.softmax(dim=-1)
            cursor = getattr(self, "_replay_cursor", None)
            if cursor is None:
                sampled_ids = (probabilities / self.exponential_noise[frame]).argmax(dim=-1)
            else:
                from .ops.codec_nucleus import draw_frame_noise

                sampled_ids = draw_frame_noise(probabilities, self.exponential_noise, cursor)
            return self.advance(sampled_ids, frame, eos_token_id)

        sampled = []
        for row, (config, generator) in enumerate(zip(sampling, generators)):
            temperature = config[0]
            scores = filtered[row]
            if temperature:
                token = _sample_cuda(scores.softmax(-1), generator)
            else:
                token = scores.argmax(dim=-1)
            sampled.append(token)
        return self.advance(torch.cat(sampled), frame, eos_token_id)

    def advance(self, sampled: torch.Tensor, frame: int, eos_token_id: int) -> torch.Tensor:
        if (
            self._native_prelude_eos == eos_token_id
            and sampled.is_cuda
            and torch.version.hip is None
            and sampled.is_contiguous()
        ):
            with torch.accelerator.device_index(sampled.device.index):
                _advance_codec_frame[(sampled.numel(),)](
                    sampled,
                    self.history,
                    self.steps,
                    self.finished,
                    self.last_tokens,
                    self.max_tokens,
                    self.stop_mask,
                    self.row_ids,
                    self.tokens[frame],
                    self.emits[frame],
                    self.stops[frame],
                    eos_id=eos_token_id,
                    vocab=VOCAB_SIZE,
                    window=HISTORY_WINDOW,
                    num_warps=1,
                )
            return self.last_tokens
        was_finished = self.finished.clone()
        next_step = self.steps + 1
        stop = (sampled == eos_token_id) | self.stop_mask[self.row_ids, sampled] | (next_step >= self.max_tokens)
        emit = (
            ~was_finished
            & (sampled != eos_token_id)
            & ~self.stop_mask[self.row_ids, sampled]
            & (next_step < self.max_tokens)
        )
        self.tokens[frame].copy_(sampled)
        self.emits[frame].copy_(emit)
        self.finished.logical_or_(stop)
        self.stops[frame].copy_(self.finished)
        self.steps.copy_(torch.where(was_finished, self.steps, next_step))
        self.last_tokens.copy_(torch.where(emit, sampled, self.last_tokens))
        next_history = torch.cat((self.history[:, 1:], sampled[:, None]), dim=1)
        self.history.copy_(torch.where(emit[:, None], next_history, self.history))
        return self.last_tokens


_SCALAR_I32_PINNED_BUFFERS: dict[int, tuple[list[PinnedHostBuffer], list[int]]] = {}
_SCALAR_I32_RING_SLOTS = 8


def _get_scalar_i32_ring(device_idx: int) -> tuple[list[PinnedHostBuffer], list[int]]:
    entry = _SCALAR_I32_PINNED_BUFFERS.get(device_idx)
    if entry is None:
        entry = ([PinnedHostBuffer() for _ in range(_SCALAR_I32_RING_SLOTS)], [0])
        _SCALAR_I32_PINNED_BUFFERS[device_idx] = entry
    return entry


def prewarm_scalar_i32_pinned_buffers(device: torch.device) -> None:
    """Pre-allocate scalar setup pinned buffers so live make_device_state never blocks on cudaHostAlloc."""
    if device.type != "cuda" or torch.version.hip is not None or torch.cuda.is_current_stream_capturing():
        return
    idx = device.index if device.index is not None else torch.accelerator.current_device_index()
    ring, _ = _get_scalar_i32_ring(idx)
    for buf in ring:
        with buf.stage((3,), torch.int32, device, min_elements=16):
            pass


def _stage_owned_i32_scalars(values: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """Copy 3 scalar setup ints to an owned CUDA tensor via a reusable pinned host ring."""
    if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return index_to_device(values, device, dtype=torch.int32)
    idx = device.index if device.index is not None else torch.accelerator.current_device_index()
    ring, cursor_box = _get_scalar_i32_ring(idx)
    n_ring = len(ring)
    start = cursor_box[0]
    chosen = -1
    for off in range(n_ring):
        cand = (start + off) % n_ring
        cbuf = ring[cand]
        hbuf = cbuf._host
        done = cbuf._done
        if hbuf is not None and hbuf.dtype == torch.int32 and hbuf.numel() >= 3 and (done is None or done.query()):
            chosen = cand
            break
    if chosen < 0:
        chosen = start
        for off in range(n_ring):
            cand = (start + off) % n_ring
            done = ring[cand]._done
            if done is None or done.query():
                chosen = cand
                break
    buf = ring[chosen]
    cursor_box[0] = (chosen + 1) % n_ring
    out = torch.empty((len(values),), dtype=torch.int32, device=device)
    with buf.stage((len(values),), torch.int32, device, min_elements=16) as host_view:
        host_view[0] = values[0]
        host_view[1] = values[1]
        host_view[2] = values[2]
        out.copy_(host_view, non_blocking=True)
    return out


def make_device_state(
    codes: torch.Tensor,
    *,
    step: int,
    max_tokens: int,
    finished: bool,
    full_bins: torch.Tensor | None = None,
) -> TalkerCodecDeviceState:
    """Create one persistent B=1 state at request/segment setup time."""
    recent = codes.reshape(-1)[-HISTORY_WINDOW:].to(dtype=torch.int32)
    history = torch.zeros((1, HISTORY_WINDOW), dtype=torch.int32, device=codes.device)
    if recent.numel():
        history[0, : recent.numel()].copy_(recent)
    if codes.is_cuda:
        # Pack the 3 scalar setup ints into one reusable pinned non-blocking H2D
        # upload instead of per-call cudaHostAlloc or blocking pageable copies,
        # and omit rep_counts when the CUDA fused prelude bypasses it.
        scalars = _stage_owned_i32_scalars((int(recent.numel()), int(step), int(max_tokens)), codes.device)
        finished_t = torch.full((1,), bool(finished), dtype=torch.bool, device=codes.device)
        rep_counts = (
            None
            if (_CUDA_FUSED_PRELUDE_OK and full_bins is None and torch.version.hip is None)
            else torch.zeros((1, VOCAB_SIZE), dtype=torch.float32, device=codes.device)
        )
        return TalkerCodecDeviceState(
            history=history,
            history_len=scalars[0:1],
            step=scalars[1:2],
            max_tokens=scalars[2:3],
            finished=finished_t,
            full_bins=full_bins,
            rep_counts=rep_counts,
        )
    return TalkerCodecDeviceState(
        history=history,
        history_len=torch.tensor([recent.numel()], dtype=torch.int32, device=codes.device),
        step=torch.tensor([step], dtype=torch.int32, device=codes.device),
        max_tokens=torch.tensor([max_tokens], dtype=torch.int32, device=codes.device),
        finished=torch.tensor([finished], dtype=torch.bool, device=codes.device),
        full_bins=full_bins,
        rep_counts=torch.zeros((1, VOCAB_SIZE), dtype=torch.float32, device=codes.device),
    )


def sample_kstep_controls_cuda(
    logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    seq_lens: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused single-kernel K-step control packing + num_sampled/num_rejected on CUDA."""
    global _CUDA_KSTEP_CONTROLS_OK
    if (
        not _CUDA_KSTEP_CONTROLS_OK
        or not _HAS_TRITON
        or not logits.is_cuda
        or torch.version.hip is not None
        or logits.ndim != 2
        or logits.shape[1] != 2
        or logits.shape[0] <= 0
        or width <= 0
        or width > 256
    ):
        return None
    device = logits.device
    num_reqs = int(idx_mapping.shape[0])
    if (
        num_reqs <= 0
        or not cu_num_logits.is_cuda
        or cu_num_logits.device != device
        or not cu_num_logits.is_contiguous()
        or cu_num_logits.shape[0] != num_reqs + 1
        or not seq_lens.is_cuda
        or seq_lens.device != device
        or not seq_lens.is_contiguous()
        or seq_lens.shape[0] < num_reqs
        or not idx_mapping.is_cuda
        or idx_mapping.device != device
        or not idx_mapping.is_contiguous()
        or not prefill_len.is_cuda
        or prefill_len.device != device
        or not prefill_len.is_contiguous()
    ):
        return None
    packed = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
    num_sampled = torch.empty((num_reqs,), dtype=seq_lens.dtype, device=device)
    num_rejected = torch.empty((num_reqs,), dtype=seq_lens.dtype, device=device)
    block = triton.next_power_of_2(width)
    try:
        with torch.accelerator.device_index(device.index):
            _cuda_sample_kstep_controls_kernel[(num_reqs,)](
                logits,
                logits.stride(0),
                logits.stride(1),
                cu_num_logits,
                seq_lens,
                idx_mapping,
                prefill_len,
                packed,
                num_sampled,
                num_rejected,
                int(logits.shape[0]),
                width=int(width),
                block=block,
                num_warps=1,
            )
    except Exception as exc:
        _CUDA_KSTEP_CONTROLS_OK = False
        logger.warning("fused CUDA K-step control sampler disabled after a kernel failure: %s", exc)
        return None
    return packed, num_sampled, num_rejected


def warmup_kstep_controls(device: torch.device, width: int) -> None:
    """Precompile the K-step control packing Triton kernel outside live serving."""
    global _CUDA_KSTEP_CONTROLS_WARMED
    if (
        _CUDA_KSTEP_CONTROLS_WARMED
        or not _CUDA_KSTEP_CONTROLS_OK
        or not _HAS_TRITON
        or device.type != "cuda"
        or torch.version.hip is not None
        or width <= 0
        or width > 256
    ):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    _CUDA_KSTEP_CONTROLS_WARMED = True
    logits = torch.zeros((max(1, width), 2), dtype=torch.float32, device=device)
    cu = torch.tensor([0, max(1, width)], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([max(1, width)], dtype=torch.int32, device=device)
    idx_map = torch.tensor([0], dtype=torch.int32, device=device)
    prefill_len = torch.tensor([1], dtype=torch.int32, device=device)
    sample_kstep_controls_cuda(logits, cu, seq_lens, idx_map, prefill_len, int(width))


def _stop_id_tuple(eos_token_id: int, min_tokens_stop_ids: tuple[int, ...]) -> tuple[int, ...]:
    """The censored stop set, codec EOS first and de-duplicated in a stable order.

    Taken from the engine's ``all_stop_token_ids`` (``sampling_params.py:537``,
    ``:676``, ``:688``). An empty ``min_tokens_stop_ids`` keeps the
    codec-EOS-only behaviour, which is what the K-step path used before this
    knob existed.
    """
    return tuple(dict.fromkeys((int(eos_token_id), *min_tokens_stop_ids)))


# The censoring step runs once per codec frame and the K-step loop calls it
# once per frame per decode step, so rebuilding the index tensor from the
# Python tuple with torch.tensor(...) -- a blocking H2D copy -- is the
# dominant single host cost of this path under py-spy sampling. stop_ids is
# an immutable tuple of ints and the tensor is only ever consumed as an index
# (index_select/index_copy read it, never write it), so one tensor per
# (stop set, device) can be shared across frames and requests; the persistent
# storage also gives graph capture a stable address.
_STOP_INDEX_CACHE: OrderedDict[tuple[tuple[int, ...], str], torch.Tensor] = OrderedDict()
_STOP_INDEX_CACHE_MAX = 256


def _stop_index_tensor(stop_ids: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """One device index tensor per (stop set, device), built on first use."""
    key = (stop_ids, str(device))
    cached = _STOP_INDEX_CACHE.get(key)
    if cached is not None:
        _STOP_INDEX_CACHE.move_to_end(key)
        return cached
    with torch.inference_mode(False):
        cached = torch.tensor(stop_ids, dtype=torch.long, device=device)
    _STOP_INDEX_CACHE[key] = cached
    while len(_STOP_INDEX_CACHE) > _STOP_INDEX_CACHE_MAX:
        _STOP_INDEX_CACHE.popitem(last=False)
    return cached


def _censor_stop_logits(
    logits: torch.Tensor,
    state: TalkerCodecDeviceState,
    min_tokens: torch.Tensor,
    *,
    stop_ids: tuple[int, ...],
    eos_window_masked: bool,
) -> torch.Tensor:
    """Censor every stop id while the request is below its ``min_tokens`` floor.

    The engine's ``MinTokensLogitsProcessor`` masks ``all_stop_token_ids``
    (eos + ``stop_token_ids`` + extra eos ids) and lifts the mask by a spec-aware
    counter (``builtin.py:196-207`` / ``:296-373``); here the counter is the
    state's frame step, which the single-frame path uses as well
    (``minicpmo_4_5_omni_tts.py``'s ``mask_eos_rows``). ``eos_window_masked``
    overrides the floor for the duplex turn-end drain window, which the
    ``step < min_tokens`` criterion cannot express.
    """
    if logits.is_cuda and torch.cuda.is_current_stream_capturing():
        stop_index = torch.empty(len(stop_ids), dtype=torch.long, device=logits.device)
        for index, token in enumerate(stop_ids):
            stop_index[index].fill_(token)
    else:
        stop_index = _stop_index_tensor(stop_ids, logits.device)
    stop_logits = logits.index_select(-1, stop_index)
    if eos_window_masked:
        censored = torch.full_like(stop_logits, float("-inf"))
    else:
        censored = torch.where(
            (state.step < min_tokens).reshape(-1, 1),
            torch.full_like(stop_logits, float("-inf")),
            stop_logits,
        )
    return logits.index_copy(-1, stop_index, censored)


def _filter_codec_logits(
    logits: torch.Tensor,
    state: TalkerCodecDeviceState,
    min_tokens: torch.Tensor,
    *,
    stop_ids: tuple[int, ...],
    eos_window_masked: bool,
) -> torch.Tensor:
    """The stop censoring both sampling paths share.

    The engine blanks every ``all_stop_token_ids`` entry before its penalties
    (``sampler.py:393-405``), so the K-step path does the same here.
    """
    return _censor_stop_logits(
        logits,
        state,
        min_tokens,
        stop_ids=stop_ids,
        eos_window_masked=eos_window_masked,
    )


def _repetition_penalty_scaling(
    logits: torch.Tensor,
    state: TalkerCodecDeviceState,
    repetition_penalty: torch.Tensor,
) -> torch.Tensor:
    """Repetition penalty over the codec history window (engine step 6a).

    ``alpha = penalty ** frequency`` with the sign-dependent branch, matching the
    model's single-frame codec-window penalty.
    """
    positions = torch.arange(HISTORY_WINDOW, dtype=torch.int32, device=logits.device).reshape(1, -1)
    valid = positions < state.history_len.reshape(-1, 1)
    safe_tokens = torch.where(valid, state.history, torch.zeros_like(state.history)).to(torch.long)
    if state.rep_counts is not None:
        # Review P3-6: reuse the per-request histogram buffer instead of
        # allocating a VOCAB_SIZE-wide tensor every frame. zero_() re-runs
        # under graph replay, so no stale count survives a replay.
        counts = state.rep_counts.zero_()
    else:
        counts = torch.zeros_like(logits, dtype=torch.float32)
    counts.scatter_add_(1, safe_tokens, valid.to(torch.float32))
    alpha = torch.pow(repetition_penalty.reshape(-1, 1), counts)
    return torch.where(logits < 0, logits * alpha, logits / alpha)


def _apply_stream_penalties(
    logits: torch.Tensor,
    state: TalkerCodecDeviceState,
    frequency_penalty: float,
    presence_penalty: float,
) -> torch.Tensor:
    """Whole-stream frequency and presence penalties (engine steps 6b/6c).

    Straight from ``model_executor/layers/utils.py:86-87``:

        logits -= frequency_penalties * output_bin_counts
        logits -= presence_penalties * output_mask

    ``output_bin_counts`` is the occurrence count over the whole prompt+output
    sequence and ``output_mask`` is its ``> 0`` image; both come from the
    request's stream record. Skipped entirely when the request set neither, or
    when the record is absent (nothing to subtract from).
    """
    if state.full_bins is None:
        return logits
    if not frequency_penalty and not presence_penalty:
        return logits
    bins = state.full_bins.reshape(1, -1)
    if frequency_penalty:
        logits = logits - bins * frequency_penalty
    if presence_penalty:
        logits = logits - (bins > 0).to(logits.dtype) * presence_penalty
    return logits


def _rep_pen_temp_fused(
    logits: torch.Tensor,
    state: TalkerCodecDeviceState,
    repetition_penalty: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor | None:
    """Fused rep-penalty + temperature prologue on NPU; None if unsupported."""
    global _FUSED_PRELUDE_OK
    if not _HAS_TRITON or logits.device.type != "npu":
        return None
    vocab = logits.shape[-1]
    flat = logits.reshape(1, vocab)
    out = torch.empty_like(flat)
    grid = (triton.cdiv(vocab, _PRELUDE_BLOCK),)
    try:
        _rep_pen_temp_kernel[grid](
            flat,
            state.history,
            state.history_len,
            repetition_penalty.reshape(1, 1),
            temperature.reshape(1, 1),
            out,
            vocab_size=vocab,
            hist_len=HISTORY_WINDOW,
            block_size=_PRELUDE_BLOCK,
            num_warps=4,
        )
    except Exception as exc:
        # Compile or launch failure. The latch is process-wide and permanent: every
        # later step in this process takes the eager chain. Failures inside an
        # already captured graph replay never reach this handler.
        _FUSED_PRELUDE_OK = False
        logger.warning("fused talker codec prelude disabled after a kernel failure: %s", exc)
        return None
    return out.reshape(logits.shape)


def _cuda_censor_rep_pen_temp_fused(
    logits: torch.Tensor,
    state: TalkerCodecDeviceState,
    min_tokens: torch.Tensor,
    repetition_penalty: torch.Tensor,
    temperature: torch.Tensor,
    *,
    eos_token_id: int,
    eos_window_masked: bool,
) -> torch.Tensor | None:
    """Fused CUDA censor + rep-penalty + temperature (0-ULP vs eager torch.pow / div)."""
    global _CUDA_FUSED_PRELUDE_OK
    if (
        not _CUDA_FUSED_PRELUDE_OK
        or not _HAS_TRITON
        or _triton_libdevice is None
        or not logits.is_cuda
        or torch.version.hip is not None
        or logits.ndim != 2
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or not state.history.is_cuda
        or state.history.device != logits.device
        or not state.history.is_contiguous()
        or state.history.shape != (logits.shape[0], HISTORY_WINDOW)
        or not state.history_len.is_cuda
        or state.history_len.device != logits.device
        or not state.history_len.is_contiguous()
        or state.history_len.numel() != logits.shape[0]
        or not state.step.is_cuda
        or state.step.device != logits.device
        or not state.step.is_contiguous()
        or state.step.numel() != logits.shape[0]
        or not min_tokens.is_cuda
        or min_tokens.device != logits.device
        or not min_tokens.is_contiguous()
        or min_tokens.numel() != logits.shape[0]
        or not repetition_penalty.is_cuda
        or repetition_penalty.device != logits.device
        or not repetition_penalty.is_contiguous()
        or repetition_penalty.numel() != logits.shape[0]
        or not temperature.is_cuda
        or temperature.device != logits.device
        or not temperature.is_contiguous()
        or temperature.numel() != logits.shape[0]
    ):
        return None
    batch, vocab = int(logits.shape[0]), int(logits.shape[1])
    if batch <= 0 or vocab <= 0:
        return None
    out = torch.empty_like(logits)
    grid = (batch, triton.cdiv(vocab, _PRELUDE_BLOCK))
    try:
        with torch.accelerator.device_index(logits.device.index):
            _cuda_censor_rep_pen_temp_kernel[grid](
                logits,
                state.history,
                state.history_len,
                state.step,
                min_tokens,
                repetition_penalty,
                temperature,
                out,
                eos_id=int(eos_token_id),
                eos_window_masked=bool(eos_window_masked),
                vocab_size=vocab,
                hist_len=HISTORY_WINDOW,
                block_size=_PRELUDE_BLOCK,
                num_warps=4,
            )
    except Exception as exc:
        _CUDA_FUSED_PRELUDE_OK = False
        logger.warning("fused CUDA talker codec prelude disabled after a kernel failure: %s", exc)
        return None
    return out


def _cuda_codec_state_advance_fused(
    state: TalkerCodecDeviceState,
    sampled_token: torch.Tensor,
    *,
    eos_token_id: int,
    ignore_eos: bool,
) -> TalkerCodecSampleResult | None:
    """Single-kernel B=1 CUDA codec device-state transition (0-ULP)."""
    global _CUDA_STATE_ADVANCE_OK
    if (
        not _CUDA_STATE_ADVANCE_OK
        or not _HAS_TRITON
        or not sampled_token.is_cuda
        or torch.version.hip is not None
        or state.full_bins is not None
        or not state.history.is_cuda
        or state.history.device != sampled_token.device
        or not state.history.is_contiguous()
        or state.history.shape != (1, HISTORY_WINDOW)
        or state.history.dtype not in (torch.int32, torch.int64)
        or state.history_len.device != sampled_token.device
        or state.history_len.numel() != 1
        or state.step.device != sampled_token.device
        or state.step.numel() != 1
        or state.max_tokens.device != sampled_token.device
        or state.max_tokens.numel() != 1
        or state.finished.device != sampled_token.device
        or state.finished.numel() != 1
        or state.finished.dtype != torch.bool
    ):
        return None
    sampled = sampled_token.reshape(1).to(torch.int32)
    hist_out = torch.empty_like(state.history)
    hlen_out = torch.empty_like(state.history_len)
    step_out = torch.empty_like(state.step)
    fin_out = torch.empty_like(state.finished)
    emit_out = torch.empty_like(state.finished)
    try:
        with torch.accelerator.device_index(sampled.device.index):
            _cuda_codec_state_advance_kernel[(1,)](
                state.history,
                state.history_len,
                state.step,
                state.max_tokens,
                state.finished,
                sampled,
                hist_out,
                hlen_out,
                step_out,
                fin_out,
                emit_out,
                eos_id=int(eos_token_id),
                ignore_eos=bool(ignore_eos),
                hist_len=HISTORY_WINDOW,
                num_warps=1,
            )
    except Exception as exc:
        _CUDA_STATE_ADVANCE_OK = False
        logger.warning("fused CUDA talker codec state advance disabled after a kernel failure: %s", exc)
        return None
    next_state = TalkerCodecDeviceState(
        hist_out,
        hlen_out,
        step_out,
        state.max_tokens,
        fin_out,
        state.full_bins,
        state.rep_counts,
    )
    return TalkerCodecSampleResult(sampled_token=sampled, state=next_state, emit=emit_out)


def warmup_fused_prelude(device: torch.device, enabled: bool = True) -> None:
    """Compile the fused kernel once, before any graph capture.

    The first launch pays the Triton compile; running it here settles
    ``_FUSED_PRELUDE_OK`` outside capture, so a compile failure downgrades the
    process instead of poisoning a capture that just saw a failed launch.
    Idempotent, and a no-op off NPU/CUDA, without Triton, or when disabled -- an
    eager-only configuration must never touch the kernel, because after a
    CANN/torch_npu upgrade a broken kernel can fault the device instead of
    raising.
    """
    global _FUSED_PRELUDE_WARMED, _CUDA_FUSED_PRELUDE_WARMED
    if not enabled or not _HAS_TRITON:
        return
    if device.type == "cuda" and torch.version.hip is None:
        if _CUDA_FUSED_PRELUDE_WARMED:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        _CUDA_FUSED_PRELUDE_WARMED = True
        state = TalkerCodecDeviceState(
            history=torch.zeros((1, HISTORY_WINDOW), dtype=torch.int32, device=device),
            history_len=torch.zeros(1, dtype=torch.int32, device=device),
            step=torch.zeros(1, dtype=torch.int32, device=device),
            max_tokens=torch.ones(1, dtype=torch.int32, device=device),
            finished=torch.zeros(1, dtype=torch.bool, device=device),
        )
        logits = torch.zeros(1, VOCAB_SIZE, dtype=torch.float32, device=device)
        min_t = torch.zeros(1, dtype=torch.int32, device=device)
        ones = torch.ones(1, dtype=torch.float32, device=device)
        for eos_wm in (False, True):
            _cuda_censor_rep_pen_temp_fused(
                logits,
                state,
                min_t,
                ones,
                ones,
                eos_token_id=VOCAB_SIZE - 1,
                eos_window_masked=eos_wm,
            )
        sample_tok = torch.zeros(1, dtype=torch.int32, device=device)
        _cuda_codec_state_advance_fused(state, sample_tok, eos_token_id=VOCAB_SIZE - 1, ignore_eos=False)
        return
    if _FUSED_PRELUDE_WARMED or device.type != "npu":
        return
    _FUSED_PRELUDE_WARMED = True
    state = TalkerCodecDeviceState(
        history=torch.zeros(HISTORY_WINDOW, dtype=torch.long, device=device),
        history_len=torch.zeros(1, dtype=torch.int32, device=device),
        step=torch.zeros(1, dtype=torch.int32, device=device),
        max_tokens=torch.ones(1, dtype=torch.int32, device=device),
        finished=torch.zeros(1, dtype=torch.bool, device=device),
    )
    logits = torch.zeros(1, VOCAB_SIZE, device=device)
    _rep_pen_temp_fused(
        logits,
        state,
        torch.ones(1, device=device),
        torch.ones(1, device=device),
    )


def _topk_topp_fused(
    logits: torch.Tensor,
    top_k: int,
    top_p: float,
) -> torch.Tensor | None:
    """Fused top-k + top-p mask on NPU; ``None`` falls back to the eager chain.

    One ``torch.topk`` for the candidate set, one Triton kernel for both
    masks. The returned row matches the eager top-k/top-p pair on the kept
    count, the kept logits and the ``-inf`` elsewhere; with tied finite
    logits the kept *members* may differ, since neither this kernel's tie
    order (``torch.topk``'s) nor the eager one (``torch.sort``'s) is
    specified. The caller's softmax + ``torch.multinomial`` input is
    therefore unchanged in shape, dtype and RNG stream.

    The eager top-k keeps every logit at or above the kth value -- ties
    included -- so the candidate set is wider than ``keep``: up to
    ``_TAIL_MAX_CANDIDATES`` candidates are loaded and the kernel re-derives
    the kth value in-register (it runs inside graph capture, so no host-side
    data-dependent branch is possible) and keeps the whole tie group. A tie
    group larger than ``_TAIL_MAX_CANDIDATES`` cannot widen further on the
    host; the kernel then keeps the candidates that fit the capacity. The
    dropped members are indistinguishable from the kept ones in logit value,
    and a >64-wide group of *identical finite* logits does not occur in
    practice, while a tied ``-inf`` tail carries zero probability mass and
    does not change the normalized distribution the sampler sees.
    """
    global _TAIL_FUSION_OK
    if not _TAIL_FUSION_OK or logits.device.type != "npu":
        return None
    # The kernel's grid is (1,): it scatters into exactly one row of the host
    # pre-filled ``out``. Batched logits go to the eager chain instead.
    if logits.dim() != 2 or int(logits.shape[0]) != 1:
        return None
    keep = min(int(logits.shape[-1]), int(top_k))
    if keep > _TAIL_MAX_CANDIDATES:
        return None
    # One candidate means the kernel is instantiated at KP == 1, and the Ascend
    # Triton compiler aborts (ttir_to_linalg) on those degenerate reduction
    # shapes. An abort cannot be caught below, so defer that case to eager.
    if keep < 2:
        return None
    vocab = int(logits.shape[-1])
    # cand_n >= keep always here, so the kernel's kth read (position K - 1)
    # stays inside the loaded set.
    cand_n = min(vocab, _TAIL_MAX_CANDIDATES)
    vals, idx = torch.topk(logits, cand_n, dim=-1)
    out = torch.full_like(logits, float("-inf"))
    kp = 1 << (cand_n - 1).bit_length()
    try:
        _topk_topp_mask_kernel[(1,)](
            vals,
            idx,
            out,
            float(top_p),
            K=keep,
            KP=kp,
            CAND=cand_n,
            num_warps=8,
        )
    except Exception as exc:
        # Same latch contract as the prelude: process-wide, permanent, and a
        # failure inside an already captured graph replay never lands here.
        _TAIL_FUSION_OK = False
        logger.warning("fused talker codec tail disabled after a kernel failure: %s", exc)
        return None
    return out


def warmup_fused_tail(device: torch.device, enabled: bool = True) -> None:
    """Compile the fused tail kernel once, before any graph capture.

    Same contract as :func:`warmup_fused_prelude`: running it here settles
    ``_TAIL_FUSION_OK`` outside capture, so a compile failure downgrades the
    process instead of poisoning a capture that just saw a failed launch.
    Idempotent, and a no-op off NPU, without Triton, or when disabled.
    """
    global _TAIL_FUSION_WARMED
    if not enabled or _TAIL_FUSION_WARMED or not _HAS_TRITON or device.type != "npu":
        return
    _TAIL_FUSION_WARMED = True
    _topk_topp_fused(torch.zeros(1, VOCAB_SIZE, device=device), 25, 0.85)


def prepare_codec_logits(
    raw_logits: torch.Tensor,
    state: TalkerCodecDeviceState,
    min_tokens: torch.Tensor,
    temperature: torch.Tensor,
    repetition_penalty: torch.Tensor,
    *,
    eos_token_id: int,
    top_k: int,
    top_p: float,
    min_p: float = 0.0,
    min_tokens_stop_ids: tuple[int, ...] = (),
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    eos_window_masked: bool = False,
    fused_prelude: bool = True,
    fused_tail: bool = True,
) -> torch.Tensor:
    """Prepare and filter logits without changing native NPU RNG semantics.

    ``min_p`` mirrors the engine's argmax-invariant ``MinPLogitsProcessor``,
    which runs after temperature and before top-k/top-p (``builtin.py:102-113``).
    ``min_tokens_stop_ids`` widens the censored stop set beyond the codec EOS;
    ``frequency_penalty``/``presence_penalty`` subtract the whole-stream counts.
    ``fused_prelude=False`` (stage connector ``extra`` key
    ``talker_codec_fused_prelude``) forces the eager chain for accuracy triage;
    ``fused_tail=False`` (``talker_codec_fused_tail``) does the same for the
    top-k/top-p pair.
    Every one of them is a no-op at its default value.
    """
    stop_ids = _stop_id_tuple(eos_token_id, min_tokens_stop_ids)
    logits = raw_logits.float()
    cuda_fused = (
        _cuda_censor_rep_pen_temp_fused(
            logits,
            state,
            min_tokens,
            repetition_penalty,
            temperature,
            eos_token_id=eos_token_id,
            eos_window_masked=eos_window_masked,
        )
        if (
            fused_prelude
            and _CUDA_FUSED_PRELUDE_OK
            and not frequency_penalty
            and not presence_penalty
            and stop_ids == (int(eos_token_id),)
        )
        else None
    )
    if cuda_fused is not None:
        logits = cuda_fused
    else:
        # Engine step 3-4: stop censoring, before any penalty.
        logits = _filter_codec_logits(
            logits,
            state,
            min_tokens,
            stop_ids=stop_ids,
            eos_window_masked=eos_window_masked,
        )
        # Engine step 6a + 7b: repetition penalty then temperature. On NPU the
        # pair runs as one fused Triton kernel when the whole-stream penalties
        # are no-ops (they sit between the two in the eager order, so non-zero
        # penalty requests fall back to the eager chain below).
        fused = (
            _rep_pen_temp_fused(logits, state, repetition_penalty, temperature)
            if (fused_prelude and _FUSED_PRELUDE_OK and not frequency_penalty and not presence_penalty)
            else None
        )
        if fused is not None:
            logits = fused
        else:
            # Engine step 6a: repetition penalty over the codec history window.
            logits = _repetition_penalty_scaling(logits, state, repetition_penalty)
            # Engine steps 6b/6c: frequency and presence penalties over the whole stream.
            logits = _apply_stream_penalties(logits, state, frequency_penalty, presence_penalty)
            # Engine step 7b: temperature is applied after the penalties. The division
            # also gives the in-place masks below a tensor of their own.
            logits = logits / temperature.reshape(-1, 1)
    # Engine step 7c: min_p. The engine runs it as an argmax-invariant
    # processor, i.e. after temperature and before top-k/top-p, and the greedy
    # branch never sees it -- which is why greedy_codec_sample has no min_p.
    if min_p > 0.0:
        probabilities = torch.softmax(logits, dim=-1)
        min_p_threshold = probabilities.amax(dim=-1, keepdim=True) * min_p
        logits.masked_fill_(probabilities < min_p_threshold, float("-inf"))
    return _truncate_codec_logits(logits, top_k=top_k, top_p=top_p, fused_tail=fused_tail)


def _truncate_codec_logits(logits: torch.Tensor, *, top_k: int, top_p: float, fused_tail: bool = True) -> torch.Tensor:
    # Engine step 7d: top-k then top-p over the filtered distribution. On NPU
    # the pair runs as one Triton kernel when both filters are active (the
    # deployment pins top_k=25/top_p=0.85) -- the eager pair is dominated by
    # per-launch overhead at this vocab. Either path leaves the caller's
    # softmax + multinomial input identical in shape, dtype and RNG stream.
    if (
        fused_tail
        and _HAS_TRITON
        and logits.is_cuda
        and torch.version.hip is None
        and logits.dtype == torch.float32
        and logits.ndim == 2
        and logits.shape[0] > 0
        and logits.shape[-1] == VOCAB_SIZE
        and logits.is_contiguous()
        and 0 < top_k <= 32
        and 0.0 < top_p < 1.0
    ):
        from .ops.codec_nucleus import filter_codec_nucleus

        return filter_codec_nucleus(logits, top_k, top_p)
    tail = _topk_topp_fused(logits, top_k, top_p) if (fused_tail and top_k > 0 and 0.0 < float(top_p) < 1.0) else None
    if tail is not None:
        return tail
    # Engine step 7d: top-k first (topk_topp_sampler.py:392).
    if top_k > 0:
        keep = min(VOCAB_SIZE, int(top_k))
        threshold = torch.topk(logits, keep, dim=-1).values[..., -1, None]
        logits.masked_fill_(logits < threshold, float("-inf"))
    # Engine step 7d: top-p runs over the top-k-filtered distribution and keeps
    # at least one candidate (topk_topp_sampler.py:404/:415).
    if 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=False, dim=-1)
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cumulative_probs <= (1.0 - float(top_p))
        remove[..., -1:] = False
        remove = remove.scatter(-1, sorted_indices, remove)
        logits.masked_fill_(remove, float("-inf"))
    return logits


def _advance_full_bins(
    state: TalkerCodecDeviceState,
    sampled: torch.Tensor,
    emit: torch.Tensor,
) -> None:
    """Add one occurrence for the emitted id, in place.

    In-place on purpose: re-allocating a VOCAB_SIZE-wide tensor every frame would
    be an allocation per decode step. The tensor belongs to the request's state
    record, which is replaced every frame, so mutating it cannot be observed by
    an earlier state.
    """
    if state.full_bins is None:
        return
    state.full_bins.scatter_add_(
        0,
        sampled.reshape(-1).to(torch.long),
        emit.reshape(-1).to(state.full_bins.dtype),
    )


def advance_codec_device_state(
    state: TalkerCodecDeviceState,
    sampled_token: torch.Tensor,
    *,
    eos_token_id: int,
    ignore_eos: bool = False,
    stop_token_ids: tuple[int, ...] = (),
) -> TalkerCodecDeviceState:
    """Advance persistent stochastic state with graph-capturable tensor ops.

    ``stop_token_ids`` are the request's extra codec stop ids -- the
    ``stop_token_ids`` analogue for the self-sampled codec stream. They are
    request-level constants, so the Python loop unrolls into a fixed set of
    comparisons at capture time, the same way the pinned top-k/top-p values
    are baked into the per-request sampling graph.
    """
    sampled = sampled_token.reshape(1).to(torch.int32)
    is_eos, is_stop = _classify_stop(
        sampled,
        state,
        eos_token_id=eos_token_id,
        ignore_eos=ignore_eos,
        stop_token_ids=stop_token_ids,
    )
    next_state, _emit, _finished = _advance_classified(state, sampled, is_eos, is_stop)
    return next_state


def _classify_stop(
    sampled: torch.Tensor,
    state: TalkerCodecDeviceState,
    *,
    eos_token_id: int,
    ignore_eos: bool,
    stop_token_ids: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The eos / stop-id masks shared by every advance entry point."""
    if ignore_eos:
        # ``ignore_eos`` blanks the engine's ``_eos_token_id``
        # (vllm/sampling_params.py:670-671), so a sampled codec EOS is just
        # another frame and must not finish the request.
        is_eos = torch.zeros_like(state.finished)
    else:
        is_eos = sampled == int(eos_token_id)
    is_stop = torch.zeros_like(state.finished)
    for token_id in stop_token_ids:
        is_stop = is_stop | (sampled == int(token_id))
    return is_eos, is_stop


def _advance_classified(
    state: TalkerCodecDeviceState,
    sampled: torch.Tensor,
    is_eos: torch.Tensor,
    is_stop: torch.Tensor,
) -> tuple[TalkerCodecDeviceState, torch.Tensor, torch.Tensor]:
    """Single transition source: next state plus the emit/finished decision.

    Both entry points (``advance_codec_device_state`` and
    ``codec_sample_result``) route through here, so the eos/stop/limit
    transition and its emit mask are computed exactly once per frame
    (review P3-6: they used to be computed twice -- once in
    ``codec_sample_result`` and again inside ``advance_codec_device_state``).
    """
    active = ~state.finished
    next_step = torch.where(active, state.step + 1, state.step)
    reached_limit = active & (next_step >= state.max_tokens)
    finished = state.finished | is_eos | is_stop | reached_limit
    emit = active & (~is_eos) & (~is_stop) & (~reached_limit)
    shifted = torch.cat([state.history[:, 1:], sampled.reshape(1, 1)], dim=1)
    append_at = state.history_len.clamp(min=0, max=HISTORY_WINDOW - 1).to(torch.long).reshape(1, 1)
    appended = state.history.scatter(1, append_at, sampled.reshape(1, 1))
    candidate = torch.where((state.history_len >= HISTORY_WINDOW).reshape(1, 1), shifted, appended)
    history = torch.where(emit.reshape(1, 1), candidate, state.history)
    history_len = torch.clamp(state.history_len + emit.to(torch.int32), max=HISTORY_WINDOW)
    _advance_full_bins(state, sampled, emit)
    next_state = TalkerCodecDeviceState(
        history, history_len, next_step, state.max_tokens, finished, state.full_bins, state.rep_counts
    )
    return next_state, emit, finished


def codec_sample_result(
    state: TalkerCodecDeviceState,
    sampled_token: torch.Tensor,
    *,
    eos_token_id: int,
    ignore_eos: bool = False,
    stop_token_ids: tuple[int, ...] = (),
) -> TalkerCodecSampleResult:
    """Advance device state and retain the device-side emit decision."""
    if not stop_token_ids or (not ignore_eos and all(int(sid) == int(eos_token_id) for sid in stop_token_ids)):
        fused = _cuda_codec_state_advance_fused(
            state,
            sampled_token,
            eos_token_id=eos_token_id,
            ignore_eos=ignore_eos,
        )
        if fused is not None:
            return fused
    sampled = sampled_token.reshape(1).to(torch.int32)
    is_eos, is_stop = _classify_stop(
        sampled,
        state,
        eos_token_id=eos_token_id,
        ignore_eos=ignore_eos,
        stop_token_ids=stop_token_ids,
    )
    # One transition for state + emit (review P3-6): the emit mask here used
    # to be recomputed independently of the one inside
    # ``advance_codec_device_state``. Semantics unchanged: for an active
    # request ``~reached_limit`` == ``next_step < max_tokens``, and for an
    # already-finished one both forms emit False.
    next_state, emit, _finished = _advance_classified(state, sampled, is_eos, is_stop)
    return TalkerCodecSampleResult(sampled_token=sampled, state=next_state, emit=emit)


def greedy_codec_sample(
    raw_logits: torch.Tensor,
    state: TalkerCodecDeviceState,
    min_tokens: torch.Tensor,
    repetition_penalty: torch.Tensor,
    *,
    eos_token_id: int,
    min_tokens_stop_ids: tuple[int, ...] = (),
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    ignore_eos: bool = False,
    eos_window_masked: bool = False,
    stop_token_ids: tuple[int, ...] = (),
) -> TalkerCodecSampleResult:
    """Greedy codec sample in graph-capturable tensor ops.

    The engine's greedy branch returns the argmax after the censoring masks, the
    logit bias and the penalties, and skips temperature, min-p, top-k and top-p
    entirely, so no top-k mask belongs on
    this path -- masking candidates below the argmax cannot change the argmax
    itself. Every other filter is the same one the random path uses.

    ``eos_window_masked`` masks the codec EOS for this frame regardless of the
    step counter -- see prepare_codec_logits.
    """
    stop_ids = _stop_id_tuple(eos_token_id, min_tokens_stop_ids)
    penalized = raw_logits.float()
    # Engine step 3-4: same stop censoring as the random path.
    penalized = _filter_codec_logits(
        penalized,
        state,
        min_tokens,
        stop_ids=stop_ids,
        eos_window_masked=eos_window_masked,
    )
    # Engine steps 6a/6b/6c: same penalties as the random path.
    penalized = _repetition_penalty_scaling(penalized, state, repetition_penalty)
    penalized = _apply_stream_penalties(penalized, state, frequency_penalty, presence_penalty)
    sampled = torch.argmax(penalized, dim=-1).to(torch.int32)
    # The state advance / emit / finished transition lives in exactly one
    # place: codec_sample_result. The sampled id is already in [0, vocab), so
    # the random and greedy paths share it verbatim (RNG untouched: the
    # multinomial call lives in the caller, not here).
    return codec_sample_result(
        state,
        sampled,
        eos_token_id=eos_token_id,
        ignore_eos=ignore_eos,
        stop_token_ids=stop_token_ids,
    )
