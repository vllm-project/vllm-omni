# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .code2wav import BreezeCode2Wav
    from .modeling_breeze import BreezeForConditionalGeneration

_LAZY_EXPORTS: dict[str, str] = {
    "BreezeCode2Wav": ".code2wav",
    "BreezeForConditionalGeneration": ".modeling_breeze",
}

__all__ = ["BreezeCode2Wav", "BreezeForConditionalGeneration"]


def __getattr__(name: str) -> object:
    if name in _LAZY_EXPORTS:
        module = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
