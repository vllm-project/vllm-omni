# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Utilities for Omni profile control routes."""

from collections.abc import Sequence


def _should_enable_profiler_endpoints(stage_configs: list | None) -> bool:
    """Check whether any typed or legacy stage enables a profiler."""
    return bool(resolve_profile_stage_ids(stage_configs))


def resolve_profile_stage_ids(stage_configs: list | None, requested: list[int] | None = None) -> list[int] | None:
    """Use an explicit selection or select the stages that configure a profiler."""
    if requested is not None or stage_configs is None:
        return requested
    enabled = []
    for index, stage in enumerate(stage_configs):
        profiler_config = (
            stage.get("profiler_config") if isinstance(stage, dict) else getattr(stage, "profiler_config", None)
        )
        if profiler_config is None:
            engine_args = stage.get("engine_args") if isinstance(stage, dict) else getattr(stage, "engine_args", None)
            profiler_config = (
                engine_args.get("profiler_config")
                if isinstance(engine_args, dict)
                else getattr(engine_args, "profiler_config", None)
            )
        if profiler_config is not None:
            profiler = (
                profiler_config.get("profiler")
                if isinstance(profiler_config, dict)
                else getattr(profiler_config, "profiler", None)
            )
            if profiler is not None:
                stage_id = (
                    stage.get("stage_id", index) if isinstance(stage, dict) else getattr(stage, "stage_id", index)
                )
                enabled.append(stage_id)
    return enabled


def raise_for_profile_rpc_failures(results: Sequence[object]) -> None:
    """Raise when a stage or worker reports a failed profiling RPC."""
    for result in results:
        if isinstance(result, (list, tuple)):
            raise_for_profile_rpc_failures(result)
        elif isinstance(result, dict) and (
            result.get("supported") is False or result.get("error") or result.get("todo")
        ):
            raise RuntimeError(str(result.get("error") or result))
