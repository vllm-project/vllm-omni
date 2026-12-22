# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .connection import OpenAIFullDuplexConnection

__all__ = ["OpenAIFullDuplexConnection"]


def __getattr__(name: str) -> type[OpenAIFullDuplexConnection]:
    if name == "OpenAIFullDuplexConnection":
        from .connection import OpenAIFullDuplexConnection

        return OpenAIFullDuplexConnection
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
