# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""Lazy SparkStreamer-H3 component config resolution."""

from __future__ import annotations


def sparkstreamer_transformer_config_subfolder(
    *,
    model: str | None,
    revision: str | None = None,
) -> str:
    if model is None:
        return "transformer"
    from vllm.transformers_utils.repo_utils import file_or_path_exists

    nested = "SolarWM-h3-33B-base/transformer"
    return nested if file_or_path_exists(model, f"{nested}/config.json", revision=revision) else "transformer"
