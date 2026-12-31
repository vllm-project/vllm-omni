# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tests.model_tests import conftest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_core_run_builds_tiny_model_after_full_model_run(tmp_path, monkeypatch):
    name = "MiniCPMO4_5"
    settings = conftest.OMNI_TEST_SETTINGS[name]
    tiny = tmp_path / "tiny"

    def build():
        tiny.mkdir()
        return str(tiny)

    monkeypatch.setitem(conftest._MODEL_SETTINGS, name, settings._replace(builder=build))
    item = SimpleNamespace(callspec=SimpleNamespace(params={"model_name": name}))
    request = SimpleNamespace(config=SimpleNamespace(), session=SimpleNamespace(items=[item]))
    (tmp_path / "pytest-0").mkdir()
    (tmp_path / "pytest-1").mkdir()
    paths = contextmanager(conftest.tiny_model_paths.__wrapped__)
    with paths(request, "advanced_model", SimpleNamespace(getbasetemp=lambda: tmp_path / "pytest-0")) as full:
        assert full[name] == settings.model
    with paths(request, "core_model", SimpleNamespace(getbasetemp=lambda: tmp_path / "pytest-1")) as core:
        assert core[name] == str(tiny)
        assert tiny.is_dir()
    assert not tiny.exists()
