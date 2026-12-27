# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eager ZONOS3 row sampling, adapted from Zyphra's MIT reference (LICENSE.Zyphra)."""

from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

import torch

NUM_CODEBOOKS = 10
EOA = 4096
PAD = 4097
CONTINUE_TOKEN = 0
STOP_TOKEN = 2
SILENCE_FRAMES = 3


class SamplingParams(Protocol):
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repetition_penalty: float
    seed: int | None
    extra_args: dict | None


def sample_row(
    logits: torch.Tensor,
    params: SamplingParams,
    recent: torch.Tensor | None,
    repetition_codebooks: int,
    generated: int,
    min_frames: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    logits = logits[:, : PAD + 1].to(dtype=torch.float32, copy=True)
    logits[:, PAD] = -torch.inf
    blocked = min(NUM_CODEBOOKS, max(0, min_frames + NUM_CODEBOOKS - 1 - generated))
    if min_frames > 0 and blocked:
        logits[-blocked:, EOA] = -torch.inf

    if recent is not None and repetition_codebooks and params.repetition_penalty != 1.0:
        ids = recent[:, :repetition_codebooks].T.long()
        valid = (ids >= 0) & (ids < EOA)
        counts = torch.zeros_like(logits[:repetition_codebooks], dtype=torch.int32)
        counts.scatter_add_(1, ids.clamp(0, EOA - 1), valid.int())
        books = logits[:repetition_codebooks]
        adjusted = torch.where(books > 0, books / params.repetition_penalty, books * params.repetition_penalty)
        logits[:repetition_codebooks] = torch.where(counts > 0, adjusted, books)

    if params.temperature == 0 or params.top_k == 1:
        return logits.argmax(-1).int()
    logits = logits / max(params.temperature, 1e-6)
    if 0 < params.top_k < logits.shape[-1]:
        kth = logits.topk(params.top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, -torch.inf)

    probs = logits.softmax(dim=-1)
    if 0 < params.top_p < 1:
        sorted_probs, indices = probs.sort(dim=-1, descending=True)
        kept = sorted_probs.masked_fill(sorted_probs.cumsum(-1) - sorted_probs > params.top_p, 0)
        probs = probs.scatter(-1, indices, kept)
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)
    if params.min_p > 0:
        probs = probs.masked_fill(probs < params.min_p * probs.amax(-1, keepdim=True), 0)
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)
    fallback = torch.zeros_like(probs).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
    probs = torch.where(probs.sum(-1, keepdim=True) <= 0, fallback, probs)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1).int()


@dataclass
class RequestAudio:
    params: SamplingParams
    has_audio_prefix: bool
    history: deque[torch.Tensor] = field(init=False)
    generator: torch.Generator | None = None
    last_row: torch.Tensor | None = None
    generated: int = 0
    countdown: torch.Tensor | None = None
    repetition_codebooks: int = field(init=False)
    min_frames: int = field(init=False)

    def __post_init__(self) -> None:
        extra = self.params.extra_args or {}
        self.history = deque(maxlen=max(0, int(extra.get("repetition_window", 96))))
        books = int(extra.get("repetition_codebooks", 6))
        self.repetition_codebooks = NUM_CODEBOOKS if books < 0 else min(books, NUM_CODEBOOKS)
        self.min_frames = int(extra.get("min_frames", 0))

    def step(self, logits: torch.Tensor) -> torch.Tensor:
        if self.generator is None and self.params.seed is not None:
            self.generator = torch.Generator(device=logits.device).manual_seed(self.params.seed)
        recent = torch.stack(list(self.history)) if self.history and self.params.repetition_penalty != 1.0 else None
        row = sample_row(
            logits, self.params, recent, self.repetition_codebooks, self.generated, self.min_frames, self.generator
        )
        if not self.has_audio_prefix:
            row[self.generated + 1 :] = PAD
        countdown = self.countdown if self.countdown is not None else row.new_full((), -1)
        countdown = torch.where((countdown < 0) & (row == EOA).any(), NUM_CODEBOOKS + 1, countdown)
        self.countdown = countdown - (countdown > 0).to(countdown.dtype)
        self.generated += 1
        self.last_row = row
        self.history.append(row)
        return self.countdown == 0
