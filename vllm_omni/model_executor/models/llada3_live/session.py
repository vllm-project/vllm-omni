# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build exact Thinker inputs for replay and incremental execution."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from transformers import WhisperFeatureExtractor

from .audio import HISTORY, STEPS, extract_mel
from .protocol import MAX_OUTPUT, Decision, DuplexProtocol


@dataclass(frozen=True)
class Append:
    ids: list[int]
    offset: int
    mel: torch.Tensor


class ThinkerSession:
    """One ordered conversation. Commit only complete blocks, including im_end."""

    def __init__(self, config, tokenizer, *, capacity=32768, system_prompt=None):
        self.protocol = DuplexProtocol(tokenizer, config)
        self.extractor = WhisperFeatureExtractor.from_dict(dict(config.duplex["feature_extractor"]))
        template = (system_prompt or "").strip() or config.duplex["system_prompt"]
        self.tokens = self.protocol.system(template)
        self.capacity = min(capacity, config.get_text_config().max_position_embeddings)
        self.audio: deque[torch.Tensor] = deque(maxlen=HISTORY)
        self.pending: Append | None = None
        self.closed = False

    def append(self, samples: np.ndarray, feedback: str = "") -> Append:
        if self.closed or self.pending is not None:
            raise RuntimeError("Session closed or awaiting a completion")
        ids, offset = self.protocol.chunk(not self.audio, feedback)
        if len(self.tokens) + len(ids) + MAX_OUTPUT > self.capacity:
            raise ValueError("Context exhausted")
        self.pending = Append(ids, offset, extract_mel(self.extractor, samples))
        return self.pending

    def streaming_prompt(self) -> dict:
        """For the synchronous AR scheduler, the last sampled ID is not cached.

        StreamingUpdate discards it. Re-submit it exactly once before the next
        user header. The audio offset is absolute in the resulting prompt.
        """
        if self.closed or self.pending is None:
            raise RuntimeError("Expected a pending append")
        prefix = self.tokens[-1:] if self.audio else self.tokens
        return {
            "prompt_token_ids": prefix + self.pending.ids,
            "model_intermediate_buffer": {
                "llada_audio": {
                    "prefix_length": len(prefix),
                    "offset": len(self.tokens) + self.pending.offset,
                    "prompt_length": len(self.tokens) + len(self.pending.ids),
                    "mel": torch.stack([*self.audio, self.pending.mel]).tolist(),
                }
            },
        }

    def queued_prompt(self, samples: np.ndarray) -> dict:
        """Prepare without consuming history. The prior output length is unknown until scheduled."""
        chunk = self.append(samples)
        prefix = [self.protocol.end] if self.audio else self.tokens
        return {
            "prompt_token_ids": prefix + chunk.ids,
            "model_intermediate_buffer": {
                "llada_audio": {
                    "prefix_length": len(prefix),
                    "offset_from_end": len(chunk.ids) - chunk.offset,
                    "mel": torch.stack([*self.audio, chunk.mel]).numpy().tobytes(),
                }
            },
        }

    def accept_queued_prompt(self):
        if self.pending is None:
            raise RuntimeError("No queued Thinker prompt")
        self.audio.append(self.pending.mel)
        self.pending = None

    def commit(self, output: list[int], *, cache_length: int | None = None) -> Decision:
        if self.closed or self.pending is None:
            raise RuntimeError("No pending append")
        chunk = self.pending
        try:
            if cache_length is not None and cache_length != len(self.tokens) + len(chunk.ids) + len(output):
                raise ValueError("Incorrect Thinker cache boundary")
            result = self.protocol.parse(output)
        except Exception:
            self.close()
            raise
        self.audio.append(chunk.mel)
        self.tokens.extend(chunk.ids)
        self.tokens.extend(output)
        self.pending = None
        return result

    def close(self):
        self.closed = True
        self.tokens.clear()
        self.audio.clear()
        self.pending = None
        self.protocol.task = None


def apply_audio(encoder, projector, embeds: torch.Tensor, audio: dict, start: int) -> torch.Tensor:
    """Replace only the placeholders overlapping this runner prefill slice."""
    offset, mel = audio["offset"], audio["mel"]
    lo, hi = max(offset, start), min(offset + STEPS, start + len(embeds))
    if lo >= hi:
        return embeds
    if isinstance(mel, bytes):
        # Queued duplex appends carry contiguous float32, oldest chunk first.
        bins = encoder.num_mel_bins
        if not isinstance(bins, int) or bins <= 0 or len(mel) % (bins * 40 * 4):
            raise ValueError("Invalid encoded mel window")
        if not 1 <= len(mel) // (bins * 40 * 4) <= HISTORY + 1:
            raise ValueError("Invalid Left8 audio window")
        mel = torch.frombuffer(bytearray(mel), dtype=torch.float32).reshape(-1, bins, 40)
    if not 1 <= len(mel) <= HISTORY + 1:
        raise ValueError("Invalid Left8 audio window")
    features = encoder(torch.as_tensor(mel, dtype=torch.float32))
    result = embeds.clone()
    result[lo - start : hi - start] = projector(features)[lo - offset : hi - offset]
    return result
