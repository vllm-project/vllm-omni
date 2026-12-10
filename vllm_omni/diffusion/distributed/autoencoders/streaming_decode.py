# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-owned state and protocol for incremental diffusion VAE decode."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch


@dataclass
class StreamingDecodeState:
    """Per-session decode progress and cache lifecycle.

    Concrete decoders own the cache layout. Releasing state discards the
    history needed to continue the stream and resets its progress.
    """

    session_id: str
    frames_decoded: int = field(default=0, kw_only=True)
    chunks_decoded: int = field(default=0, kw_only=True)

    def _cached_tensors(self) -> Iterable[torch.Tensor]:
        return ()

    def nbytes(self) -> int:
        """Resident bytes of the cache."""
        return sum(tensor.numel() * tensor.element_size() for tensor in self._cached_tensors())

    def nbytes_by_device(self) -> dict[str, int]:
        """Resident bytes grouped by device, for admission accounting."""
        totals: dict[str, int] = {}
        for tensor in self._cached_tensors():
            key = str(tensor.device)
            totals[key] = totals.get(key, 0) + tensor.numel() * tensor.element_size()
        return totals

    @property
    def started(self) -> bool:
        return self.frames_decoded > 0

    def release(self) -> None:
        """Drop the cache and return the session to its pre-stream state."""
        self.frames_decoded = 0
        self.chunks_decoded = 0


@runtime_checkable
class SupportsStreamingDecode(Protocol):
    """A decoder that can emit a session's chunks incrementally.

    The lifecycle mirrors the AR session's: ``new_decode_state`` at session
    creation, ``decode_chunk`` per committed chunk, and ``release`` on reset or
    close, so decoder state and KV state are released together rather than
    through two independent lifecycles.
    """

    def new_decode_state(self, session_id: str) -> StreamingDecodeState:
        """Create empty decoder state for a new session."""
        ...

    def decode_chunk(self, latent: torch.Tensor, state: StreamingDecodeState) -> torch.Tensor:
        """Decode one committed chunk, advancing ``state`` in place."""
        ...

    def declared_state_bytes(self, *, height: int, width: int, dtype: torch.dtype) -> int:
        """Upper bound on resident decoder bytes per session at this shape."""
        ...

    def release(self, state: StreamingDecodeState) -> None:
        """Drop ``state``'s cache and return it to its pre-stream state."""
        ...
