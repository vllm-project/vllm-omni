# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native DM1-Flash vision-language-action policy."""

from collections.abc import Mapping

__all__ = ["DM1FlashPipeline", "is_dm1_flash_config"]


def is_dm1_flash_config(cfg: Mapping[str, object]) -> bool:
    """Recognize the released policy without importing its model implementation."""
    architectures = cfg.get("architectures")
    return (
        cfg.get("model_type") == "dm1_flash"
        and isinstance(architectures, (list, tuple))
        and "DM1FlashForCausalLM" in architectures
    )


def __getattr__(name: str):
    if name == "DM1FlashPipeline":
        from .pipeline_dm1_flash import DM1FlashPipeline

        return DM1FlashPipeline
    raise AttributeError(name)
