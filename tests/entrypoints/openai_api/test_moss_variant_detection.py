# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MOSS-TTS variant detection keys on the repo name, not on where it is cached."""

import os
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.moss_tts import MossTTSAdapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_SHA = "0123456789abcdef0123456789abcdef01234567"
_REPOS = [
    ("OpenMOSS-Team/MOSS-TTS", "tts"),
    ("OpenMOSS-Team/MOSS-TTS-v1.5", "tts"),
    ("OpenMOSS-Team/MOSS-TTSD-v1.0", "ttsd"),
    ("OpenMOSS-Team/MOSS-TTS-Local-Transformer", "local"),
    ("OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", "local"),
    ("OpenMOSS-Team/MOSS-TTS-Realtime", "realtime"),
    ("OpenMOSS-Team/MOSS-SoundEffect", "sound_effect"),
    ("OpenMOSS-Team/MOSS-VoiceGenerator", "voice_generator"),
]


def _variant(model: str) -> str:
    engine_client = SimpleNamespace(model_config=SimpleNamespace(model=model))
    return MossTTSAdapter(SpeechServingContext(server=None, engine_client=engine_client))._moss_variant


def _snapshot(cache: str, repo: str) -> str:
    return os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots", _SHA)


@pytest.mark.parametrize("repo,variant", _REPOS)
def test_repo_id(repo, variant):
    assert _variant(repo) == variant


@pytest.mark.parametrize("cache", ["/local_disk0/hf/hub", "/home/user/.local/share/huggingface/hub"])
@pytest.mark.parametrize("repo,variant", _REPOS)
def test_hf_cache_snapshot_path(cache, repo, variant):
    assert _variant(_snapshot(cache, repo)) == variant
    assert _variant(_snapshot(cache, repo) + "/") == variant


@pytest.mark.parametrize(
    "path,variant",
    [
        ("/ckpt/MOSS-TTSD-v1.0/checkpoint-500", "ttsd"),
        ("/models/moss-tts-realtime/hf", "realtime"),
        ("/models/MOSS-SoundEffect", "sound_effect"),
    ],
)
def test_explicit_local_path_matches_as_before(path, variant):
    assert _variant(path) == variant
