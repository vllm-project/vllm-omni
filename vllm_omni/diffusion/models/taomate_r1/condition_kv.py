# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Phase-keyed condition K/V of the TaoMate-R1 continuation bank.

Condition (text + reference) rows attend only to condition rows, and their
timesteps depend only on the forward phase: every chunk runs the same three
student sigmas and the sigma-zero clean commit. With one LoRA bank, a phase's
condition K/V are therefore the same in every chunk that uses the bank. The
first warm chunk stores them from its full forwards; later warm chunks run the
media rows only and restore the condition rows into the segmented staging.
"""

from __future__ import annotations

import torch

from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState


class R1ConditionKVCache:
    """Worker-wide storage for one session's condition K/V, one entry per forward phase.

    The storage holds ``capacity_rows`` rows of this rank's head shard for every
    layer and phase. A session whose condition rows exceed it runs uncached.
    """

    def __init__(
        self,
        *,
        phases: int,
        num_layers: int,
        capacity_rows: int,
        heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if phases <= 0 or num_layers <= 0 or capacity_rows <= 0:
            raise ValueError("Condition K/V cache needs positive phases, layers and capacity")
        self.phases = int(phases)
        self.num_layers = int(num_layers)
        self.capacity_rows = int(capacity_rows)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)
        self._storage: torch.Tensor | None = None
        self._owner: str | None = None
        self._rows = 0
        self._ready = [False] * self.phases

    @staticmethod
    def nbytes(
        *, phases: int, num_layers: int, capacity_rows: int, heads: int, head_dim: int, dtype: torch.dtype
    ) -> int:
        element = torch.empty((), dtype=dtype).element_size()
        return phases * num_layers * 2 * capacity_rows * heads * head_dim * element

    def claim(self, session_id: str, rows: int) -> bool:
        """Hand the cache to ``session_id``; False when its condition rows do not fit."""
        self._owner = None
        self._ready = [False] * self.phases
        if rows > self.capacity_rows:
            return False
        if self._storage is None:
            self._storage = torch.empty(
                (self.phases, self.num_layers, 2, self.capacity_rows, self.heads, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
        self._owner = session_id
        self._rows = int(rows)
        return True

    def release(self, session_id: str) -> None:
        if self._owner == session_id:
            self._owner = None
            self._ready = [False] * self.phases

    def owns(self, session_id: str) -> bool:
        return self._owner == session_id

    def ready(self, session_id: str, phase: int) -> bool:
        return self._owner == session_id and self._ready[phase]

    def store(self, session_id: str, phase: int, segmented: ARDiffusionSegmentedKVState) -> None:
        """Copy the condition rows a full forward left in the staging."""
        self._check_owner(session_id)
        assert self._storage is not None
        for layer in range(self.num_layers):
            key, value = segmented.condition_views(layer)
            self._check_rows(key)
            self._storage[phase, layer, 0, : self._rows].copy_(key)
            self._storage[phase, layer, 1, : self._rows].copy_(value)
        self._ready[phase] = True

    def restore(self, session_id: str, phase: int, segmented: ARDiffusionSegmentedKVState) -> None:
        """Write a stored phase into the staging before a media-only forward."""
        if not self.ready(session_id, phase):
            raise RuntimeError(f"Condition K/V phase {phase} is not stored for session {session_id!r}")
        assert self._storage is not None
        for layer in range(self.num_layers):
            key, value = segmented.condition_views(layer)
            self._check_rows(key)
            key.copy_(self._storage[phase, layer, 0, : self._rows])
            value.copy_(self._storage[phase, layer, 1, : self._rows])

    def _check_owner(self, session_id: str) -> None:
        if self._owner != session_id:
            raise RuntimeError(f"Condition K/V cache is not held by session {session_id!r}")

    def _check_rows(self, key: torch.Tensor) -> None:
        if int(key.shape[0]) != self._rows:
            raise RuntimeError(f"Staged condition rows {int(key.shape[0])} != cached rows {self._rows}")


__all__ = ["R1ConditionKVCache"]
