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


def test_aiter_support_import_preserves_miopen_solvers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIOPEN_DEBUG_CONV_GEMM", "0")
    monkeypatch.setenv("MIOPEN_DEBUG_CONV_DIRECT", "1")
    spec = importlib.util.spec_from_file_location("test_rocm_aiter_support_import", _SUPPORT_PATH)
    assert spec is not None and spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    environ = __import__("os").environ
    assert environ["MIOPEN_DEBUG_CONV_GEMM"] == "0"
    assert environ["MIOPEN_DEBUG_CONV_DIRECT"] == "1"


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


@pytest.mark.parametrize(
    ("gemm", "direct"),
    [(None, None), ("0", "1"), ("1", "0")],
    ids=["unset", "explicit-0-1", "explicit-1-0"],
)
def test_aiter_capability_probe_preserves_miopen_solvers(
    monkeypatch: pytest.MonkeyPatch,
    gemm: str | None,
    direct: str | None,
) -> None:
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    aiter_ops = types.ModuleType("vllm._aiter_ops")
    aiter_ops.is_aiter_found_and_supported = lambda: False
    aiter_ops.is_aiter_found_and_supported_on_rdna = lambda: True
    platforms = types.ModuleType("vllm.platforms")
    platforms.__path__ = []
    rocm = types.ModuleType("vllm.platforms.rocm")
    rocm.on_gfx1201 = lambda: True
    rocm.on_gfx1250 = lambda: False

    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm._aiter_ops", aiter_ops)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm)

    for name, value in (
        ("MIOPEN_DEBUG_CONV_GEMM", gemm),
        ("MIOPEN_DEBUG_CONV_DIRECT", direct),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    assert aiter_support.is_aiter_supported_for_diffusion()

    environ = __import__("os").environ
    assert environ.get("MIOPEN_DEBUG_CONV_GEMM") == gemm
    assert environ.get("MIOPEN_DEBUG_CONV_DIRECT") == direct