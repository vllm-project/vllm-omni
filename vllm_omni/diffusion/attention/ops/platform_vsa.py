# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Platform-owned exact tile64 providers for FastH3."""

from typing import Protocol

import torch


class FastH3Provider(Protocol):
    supports_partial_tiles: bool

    def validate_device(self, device: torch.device) -> None:
        """Raise if the kernel or accelerator is unavailable."""
        ...

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_map: torch.Tensor,
        block_sizes: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        """Execute the current exact map and return BF16 BSHD before gate fusion."""
        ...


def is_platform_vsa(provider: str) -> bool:
    return isinstance(provider, str) and provider.startswith("platform:") and provider[9:].isidentifier()


def get_platform_vsa(provider: str) -> FastH3Provider:
    from vllm_omni.platforms import current_omni_platform

    if not is_platform_vsa(provider):
        raise ValueError(f"Invalid platform VSA provider {provider!r}")
    impl = current_omni_platform.get_fasth3_vsa_provider(provider[9:])
    if impl is None:
        raise ValueError(f"Unknown FastH3 provider {provider!r} on the active platform")
    return impl
