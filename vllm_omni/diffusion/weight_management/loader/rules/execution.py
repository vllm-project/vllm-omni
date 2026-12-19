# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Execute immutable rules through the existing construction/reader/writer seams."""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping
from typing import Protocol

import torch

from ...errors import ConstructionError
from .types import RuleTable, RuntimeDtype


class DtypeConfig(Protocol):
    """Configuration dtype consumed by an explicit constructor dtype rule."""

    dtype: torch.dtype | str | None


def constructor_dtype(
    table: RuleTable, config: Mapping[str, object] | DtypeConfig, argument: torch.dtype | str | None
) -> torch.dtype:
    """Resolve the explicit constructor dtype rule without inspecting model metadata."""
    value = argument
    if table.dtype.source == "fixed":
        value = table.dtype.dtype
    elif table.dtype.source == "config" or argument == "auto":
        if isinstance(config, Mapping):
            value = config.get("dtype", config.get("torch_dtype"))
        else:
            value = config.dtype
    if isinstance(value, str):
        value = getattr(torch, value.removeprefix("torch."), None)
    if value is None:
        value = torch.get_default_dtype()
    if not isinstance(value, torch.dtype) or not value.is_floating_point:
        raise ConstructionError("construction dtype must be a floating torch dtype", where=table.cls)
    return value


def _runtime_matches(rule: RuntimeDtype, name: str, platform: str) -> bool:
    """Match a parameter's module or any ancestor against a runtime dtype rule."""
    parts = name.split(".")[:-1]
    paths = ("", *(".".join(parts[:end]) for end in range(1, len(parts) + 1)))
    return (not rule.platforms or platform in rule.platforms) and any(
        fnmatch.fnmatchcase(path, rule.module) for path in paths
    )


def _dtype_override(table: RuleTable, name: str, stage: torch.dtype, platform: str) -> tuple[torch.dtype, str] | None:
    """The last runtime match overrides all checkpoint preservation rules."""
    for runtime in reversed(table.runtime_dtype):
        if _runtime_matches(runtime, name, platform):
            return runtime.dtype, runtime.value
    for rule in reversed(table.keep_fp32):
        if fnmatch.fnmatchcase(name, rule.pattern) and (not rule.stage_dtypes or stage in rule.stage_dtypes):
            return torch.float32, rule.value
    return None


def value_dtype(table: RuleTable, name: str, stage: torch.dtype, platform: str) -> tuple[torch.dtype, str]:
    """Resolve checkpoint dtype and rounding for both preflight and writes."""
    return _dtype_override(table, name, stage, platform) or (stage, "checkpoint")
