# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""S2V checkpoint discovery must agree with the model path used by the fixtures."""

import pytest

from tests.helpers import kandinsky_s2v

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("source", ["hub", "local"])
def test_prefix_takes_precedence_over_unprefixed_checkpoint(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_PREFIX", str(tmp_path / "prefix"))
    monkeypatch.delenv("KANDINSKY_S2V_REQUIRE_WEIGHTS", raising=False)
    model = "org/model"
    index = "modular_model_index.json"
    if source == "local":
        (tmp_path / model).mkdir(parents=True)
        (tmp_path / model / index).touch()
    monkeypatch.setattr(kandinsky_s2v, "try_to_load_from_cache", lambda *_: "cached" if source == "hub" else None)

    assert not kandinsky_s2v.has_s2v_checkpoint(model)
    monkeypatch.setenv("KANDINSKY_S2V_REQUIRE_WEIGHTS", "1")
    with pytest.raises(pytest.UsageError, match="Required S2V checkpoint"):
        kandinsky_s2v.has_s2v_checkpoint(model)

    prefixed = tmp_path / "prefix" / model
    prefixed.mkdir(parents=True)
    with pytest.raises(pytest.UsageError):
        kandinsky_s2v.has_s2v_checkpoint(model)
    (prefixed / index).touch()
    assert kandinsky_s2v.has_s2v_checkpoint(model)


def test_unprefixed_checkpoint_accepts_local_or_cached_index(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_PREFIX", raising=False)
    monkeypatch.delenv("KANDINSKY_S2V_REQUIRE_WEIGHTS", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kandinsky_s2v, "try_to_load_from_cache", lambda *_: "cached")
    assert kandinsky_s2v.has_s2v_checkpoint("org/model")
    monkeypatch.setattr(kandinsky_s2v, "try_to_load_from_cache", lambda *_: None)
    assert not kandinsky_s2v.has_s2v_checkpoint("org/model")
    (tmp_path / "modular_model_index.json").touch()
    assert kandinsky_s2v.has_s2v_checkpoint(str(tmp_path))
