# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import contextlib
from threading import Lock
from unittest.mock import Mock

import pytest

from tests.helpers.mock import patch_hf_snapshot_download
from vllm_omni.diffusion.model_loader import hub_prefetch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_prefetch_subfolders_propagates_revision(monkeypatch, tmp_path):
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)

    patch_hf_snapshot_download(monkeypatch, fake_snapshot_download, hf_home=tmp_path)
    monkeypatch.setattr(hub_prefetch, "_repo_prefetch_lock", lambda _model: contextlib.nullcontext())

    hub_prefetch.prefetch_subfolders(
        "org/model",
        ["transformer"],
        revision="pinned-revision",
    )

    assert calls == [
        {
            "repo_id": "org/model",
            "revision": "pinned-revision",
            "allow_patterns": ["transformer/*", "transformer/**", "*.json", "*.txt"],
        }
    ]


def test_snapshot_retry_releases_repo_lock_during_backoff(monkeypatch, tmp_path):
    lock = Lock()
    events = []

    def download(*, repo_id, revision, allow_patterns):
        events.append(("download", lock.locked()))
        if len(events) == 1:
            raise OSError("partial cache")
        return str(tmp_path)

    def backoff(seconds):
        events.append(("backoff", lock.locked()))

    patch_hf_snapshot_download(monkeypatch, download, hf_home=tmp_path)
    monkeypatch.setattr(hub_prefetch, "_repo_prefetch_lock", lambda model: lock)
    monkeypatch.setattr(hub_prefetch.time, "sleep", backoff)

    path = hub_prefetch.download_snapshot_with_retry("org/model", revision="v1", allow_patterns=["vae/*"])
    assert path == str(tmp_path)
    assert events == [("download", True), ("backoff", False), ("download", True)]
    assert not lock.locked()


@pytest.mark.parametrize(("message", "attempts"), [("partial cache", 3), ("403 Client Error", 1)])
def test_required_snapshot_raises_but_prefetch_is_best_effort(monkeypatch, tmp_path, message, attempts):
    error = OSError(message)
    download = Mock(side_effect=error)
    patch_hf_snapshot_download(monkeypatch, download, hf_home=tmp_path)
    monkeypatch.setattr(hub_prefetch, "_PREFETCH_BACKOFF_BASE_S", 0)

    with pytest.raises(OSError) as exc_info:
        hub_prefetch.download_snapshot_with_retry("org/model", revision="v1", allow_patterns=["vae/*"])
    assert exc_info.value is error
    assert download.call_count == attempts

    download.reset_mock()
    hub_prefetch.prefetch_subfolders("org/model", ["vae"], revision="v1")
    assert download.call_count == attempts


def test_from_pretrained_retry_preserves_revision(monkeypatch):
    factory_calls = []
    prefetch_calls = []

    def fake_factory(model, **kwargs):
        factory_calls.append((model, kwargs))
        if len(factory_calls) == 1:
            raise OSError("partial cache")
        return "loaded"

    def fake_prefetch(model, subfolders, **kwargs):
        prefetch_calls.append((model, tuple(subfolders), kwargs))

    monkeypatch.setattr(hub_prefetch, "prefetch_subfolders", fake_prefetch)
    monkeypatch.setattr(hub_prefetch.time, "sleep", lambda _seconds: None)

    result = hub_prefetch.from_pretrained_with_prefetch(
        fake_factory,
        "org/model",
        subfolder="transformer",
        prefetch_list=["transformer", "vae"],
        revision="pinned-revision",
        max_attempts=2,
    )

    assert result == "loaded"
    assert len(factory_calls) == 2
    assert all(call[1]["revision"] == "pinned-revision" for call in factory_calls)
    assert prefetch_calls == [
        (
            "org/model",
            ("transformer", "vae"),
            {"local_files_only": False, "revision": "pinned-revision"},
        )
    ]
