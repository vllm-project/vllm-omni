# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
OpenAI-compatible API entrypoints for vLLM-Omni.

Provides:
- omni_run_server: Main server entry point (auto-detects model type)
- OmniOpenAIServingChat: Unified chat completion handler for both LLM and diffusion models
"""

from __future__ import annotations

__all__ = [
    # Server functions
    "omni_run_server",
    "build_async_omni",
    "omni_init_app_state",
    # Serving classes
    "OmniOpenAIServingChat",
]

# Lazily re-exported from the heavy server modules (PEP 562). Importing
# this package must stay light: eagerly importing ``api_server`` pulled in
# ``serving_video`` -> ``diffusion.utils.media_utils`` -> ``av``, so merely
# importing a submodule such as ``audio_utils_mixin`` (used by
# DuplexOmni's ``encode_audio``) failed on the first call in processes
# without PyAV. See
# https://github.com/vllm-project/vllm-omni/issues/11879.
_LAZY_EXPORTS = {
    "omni_run_server": "vllm_omni.entrypoints.openai.api_server",
    "build_async_omni": "vllm_omni.entrypoints.openai.api_server",
    "omni_init_app_state": "vllm_omni.entrypoints.openai.api_server",
    "OmniOpenAIServingChat": "vllm_omni.entrypoints.openai.serving_chat",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        module = importlib.import_module(_LAZY_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
