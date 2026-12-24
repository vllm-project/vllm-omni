# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.rust import require_native

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]


@pytest.fixture
def loader():
    path = Path(__file__).resolve().parents[3] / "vllm_omni" / "_rust_control.py"
    spec = importlib.util.spec_from_file_location("_rust_control", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_never_imports_extension(loader, monkeypatch):
    for name in ("OMNI_CONTROL_BACKEND", "OMNI_WIRE_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(loader, "import_module", lambda _: pytest.fail("unexpected native import"))
    assert loader.native_control() is None
    assert loader.native_wire() is None


@pytest.mark.parametrize("control", ["python", "rust"])
@pytest.mark.parametrize("wire", ["python", "rust"])
def test_independent_backends(loader, monkeypatch, control, wire):
    native = require_native() if "rust" in (control, wire) else None

    monkeypatch.setenv("OMNI_CONTROL_BACKEND", control)
    monkeypatch.setenv("OMNI_WIRE_BACKEND", wire)
    assert loader.native_control() is (native if control == "rust" else None)
    assert loader.native_wire() is (native if wire == "rust" else None)


@pytest.mark.parametrize(
    "key, accessor", [("OMNI_CONTROL_BACKEND", "native_control"), ("OMNI_WIRE_BACKEND", "native_wire")]
)
def test_invalid_selection_fails_closed(loader, monkeypatch, key, accessor):
    def missing(name):
        raise ModuleNotFoundError(name)

    select = getattr(loader, accessor)
    monkeypatch.setenv(key, "other")
    with pytest.raises(ValueError, match=key):
        select()
    monkeypatch.setenv(key, "rust")
    monkeypatch.setattr(loader, "import_module", missing)
    with pytest.raises(RuntimeError, match=key):
        select()
    monkeypatch.setattr(loader, "import_module", lambda _: SimpleNamespace(API_VERSION=1))
    with pytest.raises(RuntimeError, match="Incompatible"):
        select()
