# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib.util
import sys
import types
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_SUPPORT_PATH = Path(__file__).parents[2] / "vllm_omni" / "platforms" / "rocm" / "aiter_support.py"
_SPEC = importlib.util.spec_from_file_location("test_rocm_aiter_support_module", _SUPPORT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
aiter_support = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(aiter_support)


@pytest.mark.parametrize(
    ("cdna_supported", "rdna_supported", "gfx1201", "gfx1250", "expected"),
    [
        (True, False, False, False, True),
        (False, True, True, False, True),
        (False, True, False, True, True),
        (False, True, False, False, False),
        (False, False, True, False, False),
    ],
)
def test_aiter_diffusion_architecture_gate(
    monkeypatch: pytest.MonkeyPatch,
    cdna_supported: bool,
    rdna_supported: bool,
    gfx1201: bool,
    gfx1250: bool,
    expected: bool,
) -> None:
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    aiter_ops = types.ModuleType("vllm._aiter_ops")
    aiter_ops.is_aiter_found_and_supported = lambda: cdna_supported
    aiter_ops.is_aiter_found_and_supported_on_rdna = lambda: rdna_supported
    platforms = types.ModuleType("vllm.platforms")
    platforms.__path__ = []
    rocm = types.ModuleType("vllm.platforms.rocm")
    rocm.on_gfx1201 = lambda: gfx1201
    rocm.on_gfx1250 = lambda: gfx1250

    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm._aiter_ops", aiter_ops)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm)

    assert aiter_support.is_aiter_supported_for_diffusion() is expected


@pytest.mark.parametrize("gfx1201", [False, True], ids=["gfx942", "gfx1201"])
def test_configure_gfx1201_miopen_solvers(monkeypatch: pytest.MonkeyPatch, gfx1201: bool) -> None:
    rocm = types.ModuleType("vllm.platforms.rocm")
    rocm.on_gfx1201 = lambda: gfx1201
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm)
    monkeypatch.setenv("MIOPEN_DEBUG_CONV_GEMM", "0")
    monkeypatch.setenv("MIOPEN_DEBUG_CONV_DIRECT", "0")

    aiter_support.configure_gfx1201_miopen_solvers()

    expected = "1" if gfx1201 else "0"
    assert __import__("os").environ["MIOPEN_DEBUG_CONV_GEMM"] == expected
    assert __import__("os").environ["MIOPEN_DEBUG_CONV_DIRECT"] == expected