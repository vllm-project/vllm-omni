# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A model plans at most once for a forward pass."""

from collections.abc import Callable
from typing import Protocol

import torch

Step = Callable[..., torch.Tensor]


class MonoKernelExecutor(Protocol):
    def plan(self, *args, **kwargs) -> Step | None:
        """Return a callable for this pass, or None to run the original layer loop."""
        ...

    def invalidate(self) -> None:
        """Drop derived weights on reload or level 2 sleep."""
        ...
