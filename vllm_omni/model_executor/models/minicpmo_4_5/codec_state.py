# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Persistent V1 codec state; CUDA updates never require a host token read."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.utils.device_copy import index_to_device, to_device_nonblocking


@triton.jit
def _update_codec_state(
    ids_ptr,
    slots_ptr,
    decode_ptr,
    state_ptr,
    history_ptr,
    out_history_ptr,
    valid_ptr,
    done_ptr,
    masked_ptr,
    code_classes_ptr,
    eos: tl.constexpr,
    window: tl.constexpr,
    cadence: tl.constexpr,
    boundary_steps: tl.constexpr,
    silent_frames: tl.constexpr,
    quiet_stop_frames: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row)
    code = tl.load(ids_ptr + row)
    decode = tl.load(decode_ptr + row)
    base = state_ptr + slot * 5
    step = tl.load(base)
    finished = tl.load(base + 1) != 0
    limit = tl.load(base + 2)
    minimum = tl.load(base + 3)
    drain = tl.load(base + 4)
    valid = decode & ~finished & (code != eos)
    step += valid.to(tl.int64)
    done = finished | (decode & (code == eos)) | (step >= limit)
    offsets = tl.arange(0, window)
    # Load every old value before overwriting the history in place.
    old = tl.load(history_ptr + slot * window + tl.minimum(offsets + 1, window - 1))
    shifted = tl.where(offsets == window - 1, code, old)
    unchanged = tl.load(history_ptr + slot * window + offsets)
    updated = tl.where(valid, shifted, unchanged)
    # Turn-end drain kind (minicpmo_4_5_omni_tts._DRAIN_*): 1 masks the cadence
    # EOS after each boundary; 2 may stop only after `silent_frames` silent codes
    # in a row and must stop after `quiet_stop_frames` quiet ones. Only codes of
    # the current condition (the last `step` of the history) count. Code class
    # bits are minicpmo_4_5_omni_tts._CODEC_CLASS_* (1 silent, 2 quiet).
    classes = tl.load(code_classes_ptr + updated)
    current = offsets >= window - step
    silent = ((classes & 1) != 0) & current & (offsets >= window - silent_frames)
    quiet = ((classes & 2) != 0) & current & (offsets >= window - quiet_stop_frames)
    settled = tl.sum(silent.to(tl.int32), axis=0) == silent_frames
    until_silent = drain == 2
    done = done | (until_silent & (tl.sum(quiet.to(tl.int32), axis=0) == quiet_stop_frames))
    boundary = (drain == 1) & (step >= cadence) & ((step % cadence) < boundary_steps)
    masked = ~done & ((step < minimum) | boundary | (until_silent & ~settled))
    tl.store(history_ptr + slot * window + offsets, updated)
    tl.store(out_history_ptr + row * window + offsets, updated)
    tl.store(base, step)
    tl.store(base + 1, done.to(tl.int64))
    tl.store(valid_ptr + row, valid)
    tl.store(done_ptr + row, done)
    tl.store(masked_ptr + row, masked)


def _update_codec_state_torch(
    ids,
    slots,
    decode,
    state,
    history,
    out_history,
    valid_ptr,
    done_ptr,
    masked_ptr,
    code_classes,
    eos,
    cadence,
    boundary,
    silent_frames,
    quiet_stop_frames,
):
    """Eager twin of ``_update_codec_state`` for backends without Triton (NPU 310P).

    Same columns, same op order, and no host read of the per-step ids.
    """
    window = int(history.shape[1])
    previous = state.index_select(0, slots)
    finished = previous[:, 1] != 0
    limit, minimum, drain = previous[:, 2], previous[:, 3], previous[:, 4]
    valid = decode & ~finished & (ids != eos)
    step = previous[:, 0] + valid.to(torch.long)
    done = finished | (decode & (ids == eos)) | (step >= limit)
    unchanged = history.index_select(0, slots)
    offsets = torch.arange(window, device=history.device)
    old = unchanged.index_select(1, torch.clamp(offsets + 1, max=window - 1))
    shifted = torch.where(offsets == window - 1, ids.unsqueeze(1), old)
    updated = torch.where(valid.unsqueeze(1), shifted, unchanged)
    classes = code_classes[updated]
    current = offsets.unsqueeze(0) >= (window - step).unsqueeze(1)
    silent = ((classes & 1) != 0) & current & (offsets.unsqueeze(0) >= window - silent_frames)
    quiet = ((classes & 2) != 0) & current & (offsets.unsqueeze(0) >= window - quiet_stop_frames)
    settled = silent.sum(1) == silent_frames
    until_silent = drain == 2
    done = done | (until_silent & (quiet.sum(1) == quiet_stop_frames))
    at_boundary = (drain == 1) & (step >= cadence) & ((step % cadence) < boundary)
    masked = ~done & ((step < minimum) | at_boundary | (until_silent & ~settled))
    history.index_copy_(0, slots, updated)
    out_history.copy_(updated)
    state.index_copy_(0, slots, torch.stack((step, done.to(torch.long), limit, minimum, drain), dim=1))
    valid_ptr.copy_(valid)
    done_ptr.copy_(done)
    masked_ptr.copy_(masked)


@triton.jit
def _window_penalty(
    logits_ptr, histories_ptr, penalties_ptr, out_ptr, vocab: tl.constexpr, window: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    tokens = tl.program_id(1) * block + tl.arange(0, block)
    offsets = tl.arange(0, window)
    history = tl.load(histories_ptr + row * window + offsets)
    frequency = tl.sum((history[:, None] == tokens[None, :]).to(tl.int32), axis=0)
    penalty = tl.load(penalties_ptr + row).to(tl.float32)
    alpha = tl.exp(tl.log(penalty) * frequency.to(tl.float32))
    values = tl.load(logits_ptr + row * vocab + tokens, tokens < vocab, other=0).to(tl.float32)
    tl.store(out_ptr + row * vocab + tokens, tl.where(values < 0, values * alpha, values / alpha), tokens < vocab)


def _window_penalty_torch(logits, histories, penalties):
    """Eager twin of ``_window_penalty`` for backends without Triton.

    One flat scatter-add counts the window; padding ids (``vocab``) fold into
    column 0 and are dropped by ``counted``.
    """
    rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    counted = histories < vocab
    index = torch.where(counted, histories, torch.zeros_like(histories))
    stride = torch.arange(rows, device=histories.device).unsqueeze(1) * vocab
    frequency = torch.zeros(rows * vocab, dtype=torch.float32, device=logits.device)
    frequency.scatter_add_(0, (index + stride).reshape(-1), counted.reshape(-1).float())
    alpha = torch.exp(penalties.to(torch.float32).unsqueeze(1).log() * frequency.view(rows, vocab))
    scaled = torch.where(logits < 0, logits * alpha, logits / alpha)
    return scaled.to(logits.dtype)


def apply_window_penalty(logits, histories, penalties):
    if not HAS_TRITON:
        return _window_penalty_torch(logits, histories, penalties)
    output = torch.empty_like(logits)
    _window_penalty[(logits.shape[0], triton.cdiv(logits.shape[1], 128))](
        logits,
        histories,
        penalties,
        output,
        logits.shape[1],
        histories.shape[1],
        128,
    )
    return output


class CodecState:
    """Stable request slots, including across duplex prefill/recompute resets.

    State columns are frame count, finished, frame limit, minimum frames and
    turn-end drain kind. Kernels and slot reuse run on the runner's current stream.
    Per-step outputs own their storage so asynchronous payload copies cannot
    observe a subsequent state update.
    """

    def __init__(self, device, vocab_size, capacity=4096, window=16):
        self.device = device
        self.vocab_size = vocab_size
        self.window = window
        self.capacity = capacity
        self.state = torch.empty((capacity, 5), dtype=torch.long, device=device)
        self.history = torch.empty((capacity, window), dtype=torch.long, device=device)
        self.slots = {}
        self._index_cache = {}
        self.free_slots = list(range(capacity - 1, -1, -1))

    def prepare(self, rows):
        new_slots, configs, histories = [], [], []
        for request_id, state in rows:
            if "_gpu_slot" in state:
                continue
            slot = self.slots.get(request_id)
            if slot is None:
                if not self.free_slots:
                    # Preempted requests retain state but no longer count
                    # against max_num_seqs. Grow without reading it on CPU.
                    capacity = max(1, self.capacity * 2)
                    state_storage = self.state.new_empty((capacity, 5))
                    history_storage = self.history.new_empty((capacity, self.window))
                    state_storage[: self.capacity].copy_(self.state)
                    history_storage[: self.capacity].copy_(self.history)
                    self.state, self.history = state_storage, history_storage
                    self.free_slots.extend(range(capacity - 1, self.capacity - 1, -1))
                    self.capacity = capacity
                slot = self.free_slots.pop()
                self.slots[request_id] = slot
            state["_gpu_slot"] = slot
            new_slots.append(slot)
            configs.append(
                [
                    int(state.get("step", 0)),
                    bool(state.get("finished")),
                    int(state.get("max_tokens") or (2**31 - 1)) - 1,
                    int(state.get("min_tokens") or 0),
                    int(state.get("turn_end_drain") or 0),
                ]
            )
            recent = state.get("recent_codes", [])
            recent = to_device_nonblocking(torch.as_tensor(recent, dtype=torch.long), self.device).reshape(-1)
            padding = torch.full((self.window,), self.vocab_size, device=self.device, dtype=torch.long)
            histories.append(torch.cat([padding, recent])[-self.window :])
        if new_slots:
            slots = index_to_device(new_slots, self.device)
            self.state.index_copy_(0, slots, index_to_device(configs, self.device))
            self.history.index_copy_(0, slots, torch.stack(histories))

    def update(
        self,
        rows,
        ids,
        *,
        eos,
        cadence,
        boundary,
        code_classes,
        silent_frames,
        quiet_stop_frames,
    ):
        """Advance one decode step. ``code_classes`` (an int8 table per codec id,
        covering the padding id ``vocab_size``) and the two frame counts only
        affect rows drained until silent."""
        self.prepare([(request_id, state) for request_id, state, _ in rows])
        slots, decode = self.indices(
            tuple(state["_gpu_slot"] for _, state, _ in rows),
            tuple(code is not None for _, _, code in rows),
        )
        count = len(rows)
        history = torch.empty((count, self.window), dtype=torch.long, device=self.device)
        valid = torch.empty(count, dtype=torch.bool, device=self.device)
        done = torch.empty_like(valid)
        masked = torch.empty_like(valid)
        if not HAS_TRITON:
            _update_codec_state_torch(
                ids,
                slots,
                decode,
                self.state,
                self.history,
                history,
                valid,
                done,
                masked,
                code_classes,
                eos,
                cadence,
                boundary,
                silent_frames,
                quiet_stop_frames,
            )
            return history, valid, done, masked
        _update_codec_state[(count,)](
            ids,
            slots,
            decode,
            self.state,
            self.history,
            history,
            valid,
            done,
            masked,
            code_classes,
            eos,
            self.window,
            cadence,
            boundary,
            silent_frames,
            quiet_stop_frames,
        )
        return history, valid, done, masked

    def indices(self, slots, flags):
        key = (slots, flags)
        cached = self._index_cache.get(key)
        if cached is None:
            if len(self._index_cache) >= 16:
                self._index_cache.clear()
            cached = (index_to_device(slots, self.device), index_to_device(flags, self.device, dtype=torch.bool))
            self._index_cache[key] = cached
        return cached

    def mask_embeddings(self, embeds, slots, rows):
        slot_ids, _ = self.indices(tuple(slots), (True,) * len(slots))
        row_ids, _ = self.indices(tuple(rows), (True,) * len(rows))
        if not HAS_TRITON:
            finished = self.state.index_select(0, slot_ids)[:, 1] != 0
            finished_rows = row_ids[finished]
            embeds.index_copy_(0, finished_rows, embeds.index_select(0, finished_rows).zero_())
            return
        _mask_embeddings[(len(slots),)](
            embeds,
            slot_ids,
            row_ids,
            self.state,
            embeds.shape[1],
            triton.next_power_of_2(embeds.shape[1]),
        )

    def release(self, request_id):
        slot = self.slots.pop(request_id, None)
        if slot is not None:
            self.free_slots.append(slot)


@triton.jit
def _mask_logits(logits_ptr, forced_ptr, masked_ptr, vocab: tl.constexpr, eos: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    tokens = tl.program_id(1) * block + tl.arange(0, block)
    force = tl.load(forced_ptr + row)
    mask = tl.load(masked_ptr + row)
    values = tl.load(logits_ptr + row * vocab + tokens, tokens < vocab, other=0)
    values = tl.where(force, tl.where(tokens == eos, 0.0, float("-inf")), values)
    values = tl.where(mask & (tokens == eos), float("-inf"), values)
    tl.store(logits_ptr + row * vocab + tokens, values, tokens < vocab)


def mask_logits(logits, forced, masked, eos):
    if not HAS_TRITON:
        column = logits[:, eos]
        column = torch.where(forced.to(torch.bool), torch.zeros_like(column), column)
        logits[:, eos] = torch.where(masked.to(torch.bool), column.new_full((), float("-inf")), column)
        return logits
    _mask_logits[(logits.shape[0], triton.cdiv(logits.shape[1], 256))](
        logits,
        forced,
        masked,
        logits.shape[1],
        eos,
        256,
    )
    return logits


@triton.jit
def _mask_embeddings(embeds_ptr, slots_ptr, rows_ptr, state_ptr, hidden_size: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row)
    dest = tl.load(rows_ptr + row)
    finished = tl.load(state_ptr + slot * 5 + 1) != 0
    cols = tl.arange(0, block)
    values = tl.load(embeds_ptr + dest * hidden_size + cols, cols < hidden_size, other=0)
    tl.store(embeds_ptr + dest * hidden_size + cols, tl.where(finished, 0.0, values), cols < hidden_size)
