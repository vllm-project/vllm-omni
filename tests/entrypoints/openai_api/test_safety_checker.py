# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the NSFW SafetyChecker classifier wrapper."""

from argparse import Namespace
from types import SimpleNamespace

import pytest
from PIL import Image
from starlette.datastructures import State

from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.safety_checker import SafetyChecker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _labels(nsfw_score: float) -> list[dict]:
    return [{"label": "normal", "score": 1 - nsfw_score}, {"label": "nsfw", "score": nsfw_score}]


def _checker_with_pipeline(fake_pipeline) -> SafetyChecker:
    checker = SafetyChecker()
    checker._pipeline = fake_pipeline
    return checker


@pytest.mark.parametrize(
    ("nsfw_score", "expected_safe"),
    [(0.1, True), (0.49, True), (0.5, False), (0.9, False)],
)
def test_check_images_threshold(nsfw_score, expected_safe):
    checker = _checker_with_pipeline(lambda images: [_labels(nsfw_score) for _ in images])

    [(is_safe, score)] = checker.check_images([Image.new("RGB", (8, 8))])

    assert is_safe is expected_safe
    assert score == pytest.approx(nsfw_score)


def test_check_images_scores_each_image():
    scores = iter([0.1, 0.8])
    checker = _checker_with_pipeline(lambda images: [_labels(next(scores)) for _ in images])

    results = checker.check_images([Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))])

    assert [is_safe for is_safe, _ in results] == [True, False]


def test_check_images_empty_does_not_load_model():
    assert SafetyChecker().check_images([]) == []


def _fake_hf_pipeline(labels: list[str]):
    """A stand-in for ``transformers.pipeline`` whose model exposes ``labels`` as its id2label."""

    def fake_pipeline(task, model, device):
        assert task == "image-classification"
        config = SimpleNamespace(id2label=dict(enumerate(labels)))
        return SimpleNamespace(model=SimpleNamespace(config=config))

    return fake_pipeline


def test_ensure_loaded_accepts_model_with_nsfw_label(monkeypatch):
    monkeypatch.setattr("transformers.pipeline", _fake_hf_pipeline(["normal", "nsfw"]))
    checker = SafetyChecker()

    checker.ensure_loaded()

    assert checker._pipeline is not None


def test_ensure_loaded_rejects_model_without_nsfw_label(monkeypatch):
    monkeypatch.setattr("transformers.pipeline", _fake_hf_pipeline(["safe", "unsafe"]))
    checker = SafetyChecker()

    with pytest.raises(ValueError, match="no 'nsfw' label"):
        checker.ensure_loaded()

    assert checker._pipeline is None


def test_check_images_raises_when_output_has_no_nsfw_label():
    checker = _checker_with_pipeline(lambda images: [[{"label": "unsafe", "score": 0.99}] for _ in images])

    with pytest.raises(RuntimeError, match="no 'nsfw' label"):
        checker.check_images([Image.new("RGB", (8, 8))])


def test_init_safety_checker_disabled_by_default(monkeypatch):
    monkeypatch.setattr(SafetyChecker, "ensure_loaded", lambda self: pytest.fail("model must not load"))
    state = State()

    api_server._init_safety_checker(state, Namespace())

    assert state.safety_checker is None


def test_init_safety_checker_loads_checker_when_flag_set(monkeypatch):
    loaded = []
    monkeypatch.setattr(SafetyChecker, "ensure_loaded", lambda self: loaded.append(self))
    state = State()

    api_server._init_safety_checker(state, Namespace(safety_checker=True))

    assert isinstance(state.safety_checker, SafetyChecker)
    assert loaded == [state.safety_checker]


def test_init_safety_checker_aborts_startup_when_load_fails(monkeypatch):
    def fail(self):
        raise OSError("model download failed")

    monkeypatch.setattr(SafetyChecker, "ensure_loaded", fail)
    state = State()

    with pytest.raises(OSError, match="model download failed"):
        api_server._init_safety_checker(state, Namespace(safety_checker=True))

    assert state.safety_checker is None
