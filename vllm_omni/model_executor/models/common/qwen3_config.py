# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage options shared by Qwen3 launch planning and model workers."""

from typing import Any


def stage_options(connector_config: object, additional_config: object) -> dict[str, Any]:
    if isinstance(connector_config, dict):
        extra = connector_config.get("extra", connector_config)
    else:
        extra = getattr(connector_config, "extra", None)
    extra = extra if isinstance(extra, dict) else {}
    # Single-stage deployments can supply the same options without a connector.
    if isinstance(additional_config, dict) and additional_config:
        return {**additional_config, **extra}
    return extra


def parse_bool_config(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return isinstance(value, int) and bool(value)
