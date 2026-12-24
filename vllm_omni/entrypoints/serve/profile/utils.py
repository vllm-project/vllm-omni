# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Utilities for Omni profile control routes."""

from collections.abc import Sequence
from typing import Any

from vllm_omni.engine.messages import raise_for_collective_rpc_failure


def _should_enable_profiler_endpoints(stage_configs: list | None) -> bool:
    """Check whether any typed or legacy stage enables a profiler."""
    return bool(resolve_profile_stage_ids(stage_configs))


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def resolve_profile_stage_ids(stage_configs: list | None, requested: list[int] | None = None) -> list[int] | None:
    """Use an explicit selection or select the stages that configure a profiler."""
    if requested is not None or stage_configs is None:
        return requested
    enabled = []
    for index, stage in enumerate(stage_configs):
        config = _field(stage, "profiler_config")
        if config is None:
            config = _field(_field(stage, "engine_args"), "profiler_config")
        if _field(config, "profiler") is not None:
            enabled.append(_field(stage, "stage_id", index))
    return enabled


def raise_for_profile_rpc_failures(results: Sequence[object]) -> None:
    """Raise when a stage or worker reports a failed profiling RPC."""
    raise_for_collective_rpc_failure(results, lambda failure: str(failure.get("error") or failure))
