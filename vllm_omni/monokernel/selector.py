# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve a model component's implementation from its platform-specific plans."""

from importlib import import_module
from typing import TypeVar

_T = TypeVar("_T")


def resolve_monokernel_cls(config, native_cls: type[_T], *, model_package: str) -> type[_T]:
    """Return the native class or load the selected plan's class for the caller to instantiate."""
    options = getattr(config, "additional_config", None) or {}
    name = options.get("monokernel_plan")
    if not getattr(config, "monokernel", False):
        if name is not None:
            raise ValueError("monokernel_plan requires --monokernel")
        return native_cls

    from vllm_omni.platforms import current_omni_platform

    platform = current_omni_platform.get_platform_name()
    backend = f"{model_package}.{platform}"
    module = f"{backend}.monokernel"
    try:
        registry = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name not in (backend, module):
            raise
        raise ValueError(f"{native_cls.__name__} has no MonoKernel plans for {platform}. Omit --monokernel.") from exc

    if name is None or name == "auto":
        name = registry.DEFAULT_PLAN
    plans = registry.PLANS
    if not isinstance(name, str) or name not in plans:
        raise ValueError(f"Unsupported monokernel_plan {name!r} on {platform}. Available plans: {', '.join(plans)}")
    return plans[name]()
