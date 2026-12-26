# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Platform-capability and eager-mode gating for Breeze-TTS-2 torch.compile."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

import torch
from vllm.config.compilation import CompilationMode
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_CallableT = TypeVar("_CallableT", bound=Callable[..., Any])


def breeze_compile_disabled_reason(
    vllm_config: Any = None,
    *,
    enforce_eager: bool = False,
) -> str | None:
    """Return why Breeze must stay eager, or ``None`` if compile is allowed.

    Precedence mirrors diffusion/VAE compilation gating:
    1. Explicit ``enforce_eager`` flag (argument or ``vllm_config.model_config.enforce_eager``).
    2. Explicit ``vllm_config.compilation_config.mode == CompilationMode.NONE``.
    3. Platform capability via ``current_omni_platform.supports_torch_inductor()``
       (treating ``NotImplementedError`` on unspecified/CPU platforms as unsupported).
    """
    if enforce_eager or bool(getattr(getattr(vllm_config, "model_config", None), "enforce_eager", False)):
        return "enforce_eager is enabled"

    compilation_config = getattr(vllm_config, "compilation_config", None)
    if compilation_config is not None:
        mode = getattr(compilation_config, "mode", None)
        if mode is not None and not isinstance(mode, bool) and mode == CompilationMode.NONE:
            return "compilation_config.mode is NONE"

    try:
        supports_inductor = bool(current_omni_platform.supports_torch_inductor())
    except NotImplementedError:
        supports_inductor = False

    if not supports_inductor:
        platform_name = getattr(current_omni_platform, "device_name", None)
        if not platform_name:
            get_name = getattr(current_omni_platform, "get_platform_name", None)
            platform_name = get_name() if callable(get_name) else type(current_omni_platform).__name__
        return f"platform '{platform_name}' does not support torch.compile inductor"

    return None


def maybe_compile_breeze(
    fn: _CallableT,
    *,
    component: str,
    vllm_config: Any = None,
    enforce_eager: bool = False,
    fullgraph: bool = True,
    dynamic: bool = True,
    options: dict[str, Any] | None = None,
) -> _CallableT:
    """Compile ``fn`` with ``torch.compile`` when supported and not in eager mode."""
    reason = breeze_compile_disabled_reason(vllm_config, enforce_eager=enforce_eager)
    if reason is not None:
        logger.info("Skipping torch.compile for Breeze %s (%s); using eager execution.", component, reason)
        return fn

    compile_kwargs: dict[str, Any] = {
        "fullgraph": fullgraph,
        "dynamic": dynamic,
    }
    if options is not None:
        compile_kwargs["options"] = options
    return torch.compile(fn, **compile_kwargs)  # type: ignore[return-value]
