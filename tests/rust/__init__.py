# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep the Python-only suite usable without masking a broken native build."""

import os
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType

import pytest


def require_native() -> ModuleType:
    selected = "rust" in (os.getenv("OMNI_CONTROL_BACKEND"), os.getenv("OMNI_WIRE_BACKEND"))
    if not selected and find_spec("_omni_control") is None:
        pytest.skip("optional _omni_control extension is not installed", allow_module_level=True)
    return import_module("_omni_control")
