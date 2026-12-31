# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
OpenAI-compatible API entrypoints for vLLM-Omni.

Provides:
- omni_run_server: Main server entry point (auto-detects model type)
- OmniOpenAIServingChat: Unified chat completion handler for both LLM and diffusion models
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.api_server import (
        build_async_omni,
        omni_init_app_state,
        omni_run_server,
    )
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

__all__ = [
    # Server functions
    "omni_run_server",
    "build_async_omni",
    "omni_init_app_state",
    # Serving classes
    "OmniOpenAIServingChat",
]


def __getattr__(name: str) -> object:
    """Defer server imports so audio helpers can load without PyAV."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".serving_chat" if name == "OmniOpenAIServingChat" else ".api_server"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
