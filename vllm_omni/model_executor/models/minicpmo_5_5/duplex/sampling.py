# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-way turn decisions and within-unit text sampling."""

import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from vllm_omni.utils.device_copy import index_to_device

from ..graphs import UnitGraphs
from .config import DuplexOptions

_CONTROL_TOKENS = (
    "<|listen|>",
    "<|speak|>",
    "<|tts_bos|>",
    "<|tts_eos|>",
    "<|tts_pad|>",
    "<|chunk_eos|>",
    "<|chunk_tts_eos|>",
    "<|turn_eos|>",
    "<|interrupt|>",
    "<|draft|>",
    "<|spk_bos|>",
    "<unit>",
    "</unit>",
    "<user_video_slot>",
    "</user_video_slot>",
    "<user_audio_slot>",
    "</user_audio_slot>",
    "<ai_spoken_slot>",
    "</ai_spoken_slot>",
)


def must_end_spoken(generated: list[int], turn_eos: int, options: DuplexOptions) -> bool:
    """The decision and the final chunk EOS both count toward the spoken limit."""
    return generated[-1] == turn_eos or len(generated) >= options.max_new_speak_tokens_per_chunk - 1


def _sampling_logits(logits: torch.Tensor, options: DuplexOptions) -> torch.Tensor:
    if options.sampling_dtype == "float32" or not logits.is_floating_point():
        return logits.to(torch.float32, copy=True)
    return logits.clone()


@lru_cache(maxsize=16)
def _control_index(ids: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Cache only immutable tokenizer masks, never session token histories."""
    return index_to_device(ids, device)


class SpokenHistory:
    """Session-local dense set of IDs for the worker's replayable token list.

    While cached, only append() may mutate the list. Restore or reset by
    replacing state.generated_tokens so for_session() rebuilds the cache.
    """

    def __init__(self, tokens: list[int], window: int, logits: torch.Tensor):
        if window <= 0:
            raise ValueError("Spoken history window must be positive")
        self.tokens = tokens
        self.window = window
        self.counts = Counter(tokens[-window:])
        self.unique = list(self.counts)
        self.slots = {token: i for i, token in enumerate(self.unique)}
        self.buffer = logits.new_empty(min(window, logits.shape[-1]), dtype=torch.long)
        if self.unique:
            self.ids.copy_(index_to_device(self.unique, logits.device))

    @property
    def ids(self) -> torch.Tensor:
        return self.buffer[: len(self.unique)]

    @classmethod
    def for_session(cls, state, logits: torch.Tensor) -> "SpokenHistory | list[int]":
        options = state.options
        window = options.repetition_window_size
        if not window or options.repetition_penalty == 1:
            state.spoken_history = None
            return state.generated_tokens
        cache = getattr(state, "spoken_history", None)
        if (
            cache is None
            or cache.tokens is not state.generated_tokens
            or cache.window != window
            or cache.buffer.device != logits.device
        ):
            state.spoken_history = cache = cls(state.generated_tokens, window, logits)
        return cache

    def append(self, token: int) -> None:
        self.tokens.append(token)
        self.counts[token] += 1
        expired = self.tokens[-self.window - 1] if len(self.tokens) > self.window else None
        del self.tokens[: -self.window]
        if expired is not None:
            self.counts[expired] -= 1
        if expired is not None and not self.counts[expired]:
            del self.counts[expired]
            slot = self.slots.pop(expired)
            if token not in self.slots:
                self._write(slot, token)
                return
            last = self.unique.pop()
            if slot < len(self.unique):
                self._write(slot, last)
        if token not in self.slots:
            self.unique.append(token)
            self._write(len(self.unique) - 1, token)

    def _write(self, slot: int, token: int) -> None:
        self.unique[slot] = token
        self.slots[token] = slot
        self.buffer[slot].fill_(token)


def _penalize(logits: torch.Tensor, history: list[int] | SpokenHistory, options: DuplexOptions) -> None:
    if not options.repetition_window_size or options.repetition_penalty == 1:
        return
    if isinstance(history, SpokenHistory) and (
        history.window != options.repetition_window_size or history.buffer.device != logits.device
    ):
        history = history.tokens
    if isinstance(history, SpokenHistory):
        if not history.unique:
            return
        ids = history.ids
    elif history:
        ids = index_to_device(sorted(set(history[-options.repetition_window_size :])), logits.device)
    else:
        return
    values = logits.index_select(0, ids)
    factor = options.repetition_penalty
    logits.index_copy_(0, ids, torch.where(values > 0, values / factor, values * factor))


def _validate_logits(logits: torch.Tensor, phase: str) -> None:
    if not torch.isfinite(logits.max()):
        raise FloatingPointError(f"Invalid {phase} logits")


def _apply_length_penalty(values: torch.Tensor, turn_eos: int, length_penalty: float) -> None:
    if length_penalty != 1:
        eos = values[..., turn_eos]
        values[..., turn_eos] = torch.where(eos > 0, eos / length_penalty, eos * length_penalty)


def _apply_top_p(sorted_values: torch.Tensor, top_p: float) -> None:
    if top_p < 1:
        remove = sorted_values.softmax(dim=-1).cumsum(dim=-1) > top_p
        sorted_values[..., 1:].masked_fill_(remove[..., :-1], -torch.inf)


def _distribution(logits: torch.Tensor, options: DuplexOptions) -> torch.Tensor:
    values = logits / options.temperature
    if 0 < options.top_k < values.numel():
        cutoff = values.topk(options.top_k).values[-1]
        values.masked_fill_(values < cutoff, -torch.inf)
    if options.top_p < 1:
        sorted_values, indices = values.sort(descending=True)
        _apply_top_p(sorted_values, options.top_p)
        values.scatter_(0, indices, sorted_values)
    return values.softmax(-1)


def _draw(
    logits: torch.Tensor,
    options: DuplexOptions,
    generator: torch.Generator | None,
    graphs: UnitGraphs | None = None,
) -> int:
    if not options.temperature or (options.sampling_dtype == "float32" and options.top_k == 1):
        _validate_logits(logits, "sampling")
        return int(logits.argmax())
    if graphs is None:
        probs = _distribution(logits, options)
    else:
        key = (options.temperature, options.top_k, options.top_p)
        (probs,) = graphs.run(key, lambda x: (_distribution(x, options),), logits)
    _validate_logits(probs, "sampling")
    return int(torch.multinomial(probs, 1, generator=generator))


@dataclass(frozen=True)
class UnitSampler:
    listen: int
    speak: int
    chunk_eos: int
    turn_eos: int
    forbidden: tuple[int, ...]
    controls: frozenset[int]
    private_tokens: tuple[int, ...] = ()

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "UnitSampler":
        def token(name: str) -> int:
            value = tokenizer.convert_tokens_to_ids(f"<|{name}|>")
            if value is None or value == tokenizer.unk_token_id:
                raise ValueError(f"Missing duplex token {name}")
            return value

        controls = frozenset(
            token_id
            for name in _CONTROL_TOKENS
            if (token_id := tokenizer.convert_tokens_to_ids(name)) not in (None, tokenizer.unk_token_id)
        )
        return cls(
            token("listen"),
            token("speak"),
            token("chunk_eos"),
            token("turn_eos"),
            (token("tts_pad"), *(getattr(tokenizer, "bad_token_ids", None) or ())),
            controls,
            tuple(
                value
                for marker in ("<tool_call>", "</tool_call>", "<|non_spoken_hold|>")
                if (value := tokenizer.convert_tokens_to_ids(marker)) not in (None, tokenizer.unk_token_id)
            ),
        )

    def decision(
        self,
        logits: torch.Tensor,
        options: DuplexOptions,
        history: list[int],
        generator: torch.Generator | None,
    ) -> int:
        actions = (self.listen, self.speak)
        pair = torch.stack((logits[self.listen], logits[self.speak])).float()
        if options.ls_decision_mode == "binary":
            probability = pair.softmax(-1)[1].item()
            threshold = options.ls_speak_threshold
            if options.sampling_dtype == "float32":
                threshold = float(np.float32(threshold))
            if not math.isfinite(probability):
                raise FloatingPointError("Invalid listen/speak logits")
            return self.speak if probability > threshold else self.listen
        _validate_logits(pair, "listen/speak")
        _penalize(pair, history, options)
        action = int(pair.argmax()) if options.top_k == 1 else _draw(pair, options, generator)
        history.append(action)
        del history[: max(0, len(history) - options.repetition_window_size)]
        return actions[action]

    def text_logits(self, logits: torch.Tensor, options: DuplexOptions) -> torch.Tensor:
        values = _sampling_logits(logits, options)
        _apply_length_penalty(values, self.turn_eos, options.length_penalty)
        return values

    def text(
        self,
        logits: torch.Tensor,
        options: DuplexOptions,
        history: list[int] | SpokenHistory,
        slot_ids: tuple[int, ...],
        generator: torch.Generator | None,
        graphs: UnitGraphs | None = None,
    ) -> int:
        values = self.text_logits(logits, options)
        blocked = (self.listen, self.speak, *slot_ids, *self.private_tokens)
        values.index_fill_(0, _control_index(blocked, values.device), -torch.inf)
        _validate_logits(values, "chunk boundary")
        pre = (
            values.argmax()
            if not options.temperature
            else torch.multinomial(values.softmax(-1), 1, generator=generator)
        )
        if int(pre) == self.chunk_eos:
            return self.chunk_eos
        values.index_fill_(0, _control_index((self.chunk_eos, *self.forbidden), values.device), -torch.inf)
        _penalize(values, history, options)
        return _draw(values, options, generator, graphs)

    def sample_decision_batch(
        self,
        logits: torch.Tensor,
        row_idxs: list[int],
        options_list: list[DuplexOptions],
    ) -> list[int | None]:
        """Batch binary listen/speak decisions in one D2H transfer.

        Returns ``None`` for any row whose decision logits are non-finite so the
        caller can trigger its normal error fallback.
        """
        device = logits.device
        idx_t = index_to_device(row_idxs, device)
        ls_idx = _control_index((self.listen, self.speak), device)
        pairs = logits.index_select(0, idx_t).index_select(1, ls_idx).float()
        probs = pairs.softmax(dim=-1)[:, 1].cpu().tolist()
        out: list[int | None] = []
        for prob, options in zip(probs, options_list, strict=True):
            threshold = options.ls_speak_threshold
            if options.sampling_dtype == "float32":
                threshold = float(np.float32(threshold))
            if not math.isfinite(prob):
                out.append(None)
            else:
                out.append(self.speak if prob > threshold else self.listen)
        return out

    def sample_text_batch(
        self,
        logits: torch.Tensor,
        row_idxs: list[int],
        options: DuplexOptions,
        histories: list[list[int]],
        slot_ids: tuple[int, ...],
        generators: list[torch.Generator | None],
    ) -> list[int | None]:
        """Vectorized batched text sampling for uniform top-k/top-p duplex rows.

        Avoids per-row full-vocab sorting (248k elements) and collapses per-row
        host syncs into a single compact D2H transfer while preserving per-row
        generator isolation and exact ``chunk_eos`` marginal probability.
        Returns ``None`` for any row that needs single-row fallback (e.g. an
        exact top-k boundary tie or non-finite logits).
        """
        batch = len(row_idxs)
        vocab = int(logits.shape[-1])
        k = int(options.top_k)
        if not (batch > 0 and options.temperature > 0.0 and 0 < k < vocab) or (
            options.sampling_dtype == "float32" and k == 1
        ):
            return [None] * batch

        device = logits.device
        idx_t = index_to_device(row_idxs, device)
        values = _sampling_logits(logits.index_select(0, idx_t), options)
        _apply_length_penalty(values, self.turn_eos, options.length_penalty)

        blocked = (self.listen, self.speak, *slot_ids, *self.private_tokens)
        values.index_fill_(1, _control_index(blocked, device), -torch.inf)

        row_max = values.max(dim=-1).values
        # Exact marginal probability of drawing chunk_eos from softmax(values).
        lse = torch.logsumexp(values, dim=-1)
        p_ce = torch.exp(values[:, self.chunk_eos] - lse)

        values.index_fill_(1, _control_index((self.chunk_eos, *self.forbidden), device), -torch.inf)

        if options.repetition_window_size and options.repetition_penalty != 1:
            win = options.repetition_window_size
            dedup = [sorted(set(h[-win:])) if h else [] for h in histories]
            max_h = max((len(h) for h in dedup), default=0)
            if max_h > 0:
                # Pad with chunk_eos (already -inf and never in history) to prevent index collisions.
                pad_tok = self.chunk_eos
                ids_grid = [h + [pad_tok] * (max_h - len(h)) for h in dedup]
                valid_grid = [[True] * len(h) + [False] * (max_h - len(h)) for h in dedup]
                hist_ids = torch.tensor(ids_grid, dtype=torch.long, device=device)
                valid_mask = torch.tensor(valid_grid, dtype=torch.bool, device=device)
                h_vals = values.gather(1, hist_ids)
                factor = options.repetition_penalty
                penalized = torch.where(h_vals > 0, h_vals / factor, h_vals * factor)
                values.scatter_(1, hist_ids, torch.where(valid_mask, penalized, -torch.inf))

        scaled = values * (1.0 / options.temperature)
        top_vals, top_idx = torch.topk(scaled, k + 1, dim=-1, largest=True, sorted=True)
        has_tie = (top_vals[:, k - 1] == top_vals[:, k]) & torch.isfinite(top_vals[:, k])
        tv = top_vals[:, :k]
        ti = top_idx[:, :k]
        if options.top_p < 1:
            tv = tv.clone()
            _apply_top_p(tv, options.top_p)
        probs_final = tv.softmax(dim=-1)
        finite_ok = torch.isfinite(row_max) & torch.isfinite(probs_final.max(dim=-1).values)

        needs_cpu_probs = any(gen is None or gen.device.type == "cpu" for gen in generators)
        probs_cpu = probs_final.cpu() if needs_cpu_probs else None
        idx_cpu = ti.cpu()
        # Pack scalar per-row status into one compact D2H transfer.
        meta_cpu = torch.stack((p_ce.float(), finite_ok.float(), has_tie.float()), dim=-1).cpu().tolist()

        results: list[int | None] = []
        for j in range(batch):
            p_ce_val, ok_val, tie_val = meta_cpu[j]
            if not ok_val or tie_val:
                results.append(None)
                continue
            gen = generators[j]
            if gen is not None and gen.device.type != "cpu":
                u_ce = float(torch.rand((), device=gen.device, generator=gen).item())
                if u_ce < p_ce_val:
                    results.append(self.chunk_eos)
                    continue
                pos = int(torch.multinomial(probs_final[j], 1, generator=gen).item())
                results.append(int(idx_cpu[j, pos].item()))
            else:
                u_ce = float(torch.rand((), generator=gen).item())
                if u_ce < p_ce_val:
                    results.append(self.chunk_eos)
                    continue
                assert probs_cpu is not None
                pos = int(torch.multinomial(probs_cpu[j], 1, generator=gen).item())
                results.append(int(idx_cpu[j, pos].item()))
        return results
