# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duplex runtime helpers shared with the Python API."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.realtime.duplex.serving import OmniDuplexSessionHandler

__all__ = ["OmniDuplexSessionHandler"]


def __getattr__(name: str):
    if name == "OmniDuplexSessionHandler":
        from vllm_omni.entrypoints.openai.realtime.duplex.serving import OmniDuplexSessionHandler

        return OmniDuplexSessionHandler
    raise AttributeError(name)
