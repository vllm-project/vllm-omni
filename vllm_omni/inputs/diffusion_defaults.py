# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project


def resolve_true_cfg_scale(value: float | None, default: float) -> float:
    """Apply a model-owned default only when the request omits true CFG."""
    return default if value is None else value
