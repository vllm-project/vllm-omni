# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in, process-local selection of the orchestrator and wire backends."""

import os
from importlib import import_module
from types import ModuleType


def _backend(key: str) -> ModuleType | None:
    choice = os.environ.get(key, "python")
    if choice == "python":
        return None
    if choice != "rust":
        raise ValueError(f"{key} must be 'python' or 'rust'")
    try:
        module = import_module("_omni_control")
    except ImportError as exc:
        raise RuntimeError(f"{key}=rust requires the optional _omni_control extension") from exc
    if getattr(module, "API_VERSION", None) != 1:
        raise RuntimeError("Incompatible _omni_control extension. Rebuild it from this checkout.")
    return module


def native_control() -> ModuleType | None:
    return _backend("OMNI_CONTROL_BACKEND")


def native_wire() -> ModuleType | None:
    return _backend("OMNI_WIRE_BACKEND")
