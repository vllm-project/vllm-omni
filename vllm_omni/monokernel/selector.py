# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve a model's lazy factories without importing inactive backends."""

from collections.abc import Callable, Mapping
from typing import Any

from .base import MonoKernelExecutor


def select_executor(
    enabled: bool,
    additional_config: Mapping[str, Any],
    factories: Mapping[str, Callable[[], MonoKernelExecutor]],
    *,
    default: str,
) -> MonoKernelExecutor | None:
    name = additional_config.get("monokernel_plan")
    if not enabled:
        if name is not None:
            raise ValueError("monokernel_plan requires --monokernel")
        return None
    if name is None or name == "auto":
        name = default
    if not isinstance(name, str) or name not in factories:
        raise ValueError(f"Unsupported monokernel_plan {name!r}. Available plans: {', '.join(factories)}")
    return factories[name]()
