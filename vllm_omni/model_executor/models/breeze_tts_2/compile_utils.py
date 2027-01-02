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


def resolve_breeze_execution_settings(vllm_config: Any = None) -> tuple[bool, bool, str | None]:
    """Resolve ``(enforce_eager, use_compile, disabled_reason)`` once for Breeze.

    ``use_compile`` is enabled only when:
    1. ``enforce_eager`` is False,
    2. ``compilation_config.mode`` differs from ``CompilationMode.NONE``, and
    3. ``current_omni_platform.supports_torch_inductor()`` returns True
       (treating ``NotImplementedError`` on unspecified/CPU platforms as False).
    """
    enforce_eager = bool(getattr(getattr(vllm_config, "model_config", None), "enforce_eager", False))
    if enforce_eager:
        return True, False, "enforce_eager is enabled"

    compilation_config = getattr(vllm_config, "compilation_config", None)
    if compilation_config is not None:
        mode = getattr(compilation_config, "mode", None)
        if mode is not None and not isinstance(mode, bool) and mode == CompilationMode.NONE:
            return False, False, "compilation_config.mode is NONE"

    try:
        supports_inductor = bool(current_omni_platform.supports_torch_inductor())
    except NotImplementedError:
        supports_inductor = False

    if not supports_inductor:
        platform_name = getattr(current_omni_platform, "device_name", None)
        if not platform_name:
            get_name = getattr(current_omni_platform, "get_platform_name", None)
            platform_name = get_name() if callable(get_name) else type(current_omni_platform).__name__
        return False, False, f"platform '{platform_name}' does not support torch.compile inductor"

    return False, True, None


def maybe_compile_breeze(
    fn: _CallableT,
    *,
    component: str,
    use_compile: bool,
    disabled_reason: str | None = None,
    fullgraph: bool = True,
    dynamic: bool = True,
    options: dict[str, Any] | None = None,
) -> _CallableT:
    """Compile ``fn`` with ``torch.compile`` when ``use_compile`` is True."""
    if not use_compile:
        reason = disabled_reason or "compilation is disabled"
        logger.info("Skipping torch.compile for Breeze %s (%s); using eager execution.", component, reason)
        return fn

    compile_kwargs: dict[str, Any] = {
        "fullgraph": fullgraph,
        "dynamic": dynamic,
    }
    if options is not None:
        compile_kwargs["options"] = options
    return torch.compile(fn, **compile_kwargs)  # type: ignore[return-value]
