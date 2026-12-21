# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

__all__ = ["XPUOmniPlatform"]


def __getattr__(name: str):
    if name != "XPUOmniPlatform":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

    globals()[name] = XPUOmniPlatform
    return XPUOmniPlatform
