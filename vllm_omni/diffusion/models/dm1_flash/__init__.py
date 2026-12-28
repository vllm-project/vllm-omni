# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native DM1-Flash vision-language-action policy."""

__all__ = ["DM1FlashPipeline"]


def __getattr__(name: str):
    if name == "DM1FlashPipeline":
        from .pipeline_dm1_flash import DM1FlashPipeline

        return DM1FlashPipeline
    raise AttributeError(name)
