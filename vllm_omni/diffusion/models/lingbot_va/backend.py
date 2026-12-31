# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Interface between the LingBot-VA OpenPI adapter and the native model."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from vllm_omni.diffusion.models.lingbot_va.protocol import LingBotContextFeedback, LingBotObservation
from vllm_omni.diffusion.models.lingbot_va.session import LingBotPolicyIdentity


class LingBotBackendError(RuntimeError):
    """Raised when the native LingBot-VA backend cannot complete an operation."""


@runtime_checkable
class LingBotNativeBackend(Protocol):
    """Operations the adapter needs from one worker-resident native model.

    Implementations own checkpoint loading, device placement and native model
    caches. The adapter owns session admission, request order, OpenPI shaping
    and error accounting. ``infer_actions`` returns native float32
    ``(7, 4, 4)`` actions for the current chunk.
    """

    @property
    def policy_identity(self) -> LingBotPolicyIdentity:
        """Checkpoint identity used to bind a session generation to one model."""
        ...

    def reset(self, *, prompt: str, seed: int | None) -> None:
        """Clear native prompt, transformer and streaming-VAE caches."""
        ...

    def infer_actions(self, observation: LingBotObservation) -> np.ndarray:
        """Run the native action branch and return float32 ``(7, 4, 4)``."""
        ...

    def update_context(self, feedback: LingBotContextFeedback) -> None:
        """Commit key frames and the previous action chunk to the native KV caches."""
        ...

    def close(self) -> None:
        """Release native per-session caches; the worker may be reused after reset."""
        ...
