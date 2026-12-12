# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deployment-owned MiniMax-H3 encoder weight-transfer policy."""

from collections.abc import Mapping


def encoder_weight_transfer(additional_config: Mapping[str, object] | None) -> bool:
    """Enable immutable CPU masters for whole-component NPU encoder offload."""
    value = (additional_config or {}).get("encoder_weight_transfer", False)
    if not isinstance(value, bool):
        raise TypeError("additional_config.encoder_weight_transfer must be a boolean")
    return value
