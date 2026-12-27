# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU checks for the Helios weight prefetch that runs before server startup."""

import pytest
from huggingface_hub import constants as hf_constants

# Import the module, not the test function, so pytest does not collect the GPU test here.
import tests.e2e.accuracy.test_video_streaming_output_similarity as helios_e2e
from tests.helpers.mock import patch_hf_snapshot_download

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _StopAtServerError(Exception):
    """Raised by the fake ``OmniServer`` so nothing after construction runs."""


@pytest.fixture
def events(monkeypatch, tmp_path):
    """Record prefetch and server calls, in order, for a remote online run."""
    recorded = []

    def fake_prefetch(**kwargs):
        recorded.append(("prefetch", kwargs))

    def fake_server(model, *args, **kwargs):
        recorded.append(("server", model))
        raise _StopAtServerError

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MODEL_PREFIX", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    patch_hf_snapshot_download(monkeypatch, fake_prefetch, hf_home=tmp_path)
    monkeypatch.setattr(helios_e2e, "OmniServer", fake_server)
    return recorded


def _run(tmp_path):
    helios_e2e.test_helios_streaming_output_matches_non_streaming(
        model=helios_e2e.MODEL,
        run_level="full_model",
        tmp_path=tmp_path,
        record_property=lambda *args: None,
    )


def test_remote_model_is_prefetched_before_server_start(events, tmp_path):
    with pytest.raises(_StopAtServerError):
        _run(tmp_path)

    assert events == [
        ("prefetch", {"repo_id": helios_e2e.MODEL, "allow_patterns": helios_e2e.PREFETCH_PATTERNS}),
        ("server", helios_e2e.MODEL),
    ]


@pytest.mark.parametrize("guard", ["model_prefix", "local_path", "offline"])
def test_prefetch_is_skipped(guard, events, monkeypatch, tmp_path):
    server_model = helios_e2e.MODEL
    if guard == "model_prefix":
        monkeypatch.setenv("MODEL_PREFIX", "/models")
        server_model = "/models/" + helios_e2e.MODEL
    elif guard == "local_path":
        (tmp_path / helios_e2e.MODEL).mkdir(parents=True)
    else:
        monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)

    with pytest.raises(_StopAtServerError):
        _run(tmp_path)

    assert events == [("server", server_model)]


def test_prefetch_failure_propagates_before_server_start(events, monkeypatch, tmp_path):
    def failing_prefetch(**kwargs):
        raise OSError("prefetch failed")

    patch_hf_snapshot_download(monkeypatch, failing_prefetch)

    with pytest.raises(OSError, match="prefetch failed"):
        _run(tmp_path)

    assert events == []
