# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A stage reads its model from the local Hub cache while its config keeps the repo ID."""

import json
import os
from types import SimpleNamespace

import huggingface_hub
import pytest
from huggingface_hub import ResolvedRevision
from transformers import LlamaConfig
from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.config.utils import hash_config

from vllm_omni.config.model import OmniModelConfig
from vllm_omni.model_executor.model_loader.weight_utils import cached_snapshot_or_repo_id

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REPO_ID = "org/tiny-llama"
OLD, NEW = "a" * 40, "b" * 40


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A Hub cache whose ``main`` ref is ``OLD``; online revision lookups are recorded and refused."""
    repo = tmp_path / "models--org--tiny-llama"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(OLD)
    state = SimpleNamespace(repo=repo, requests=[])
    resolve = huggingface_hub.HfApi.resolve_revision

    def resolve_revision(api, repo_id, *, revision=None, local_files_only=False, **kwargs):
        if local_files_only or isinstance(revision, ResolvedRevision):
            return resolve(api, repo_id, revision=revision, local_files_only=local_files_only, **kwargs)
        state.requests.append(revision)
        raise ConnectionError("unexpected Hub request")

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(huggingface_hub.HfApi, "resolve_revision", resolve_revision)
    return state


def _cache_snapshot(repo, commit):
    snapshot = repo / "snapshots" / commit
    LlamaConfig(architectures=["LlamaForCausalLM"], dtype="float32").save_pretrained(snapshot)
    (repo / "blobs").mkdir(exist_ok=True)
    (repo / "blobs" / commit).write_bytes(b"weights")
    (snapshot / "model.safetensors").symlink_to(repo / "blobs" / commit)
    files = {name: {"size": 1, "blob_id": "0" * 40} for name in ("config.json", "model.safetensors")}
    (repo / "trees").mkdir(exist_ok=True)
    (repo / "trees" / f"{commit}.json").write_text(json.dumps({"format_version": 1, "files": files}))
    return snapshot


def _config(model=REPO_ID, revision=None):
    with pytest.MonkeyPatch.context() as offline:
        offline.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
        model_config = ModelConfig(model=model, skip_tokenizer_init=True)
        config = VllmConfig(
            model_config=OmniModelConfig.from_vllm_model_config(model_config),
            device_config=DeviceConfig(device="cpu"),
        )
    if revision is not None:
        config.model_config.revision = revision
    return config


def test_snapshot_lookup_leaves_the_config_and_its_compile_hash_alone(hub):
    snapshot = _cache_snapshot(hub.repo, OLD)
    config = _config()
    expected = hash_config(config)

    assert cached_snapshot_or_repo_id(config) == str(snapshot)

    derived = config.with_hf_config(config.model_config.hf_config)
    assert config.model_config.model == derived.model_config.model == REPO_ID
    assert hash_config(config) == expected
    assert hash_config(_config(str(snapshot))) != expected
    assert hub.requests == []


@pytest.mark.parametrize("damage", ["config", "blob", "tree", "snapshot"])
def test_incomplete_snapshot_keeps_the_repo_id(hub, damage):
    snapshot = _cache_snapshot(hub.repo, OLD)
    config = _config()
    if damage == "snapshot":
        snapshot.rename(hub.repo / "moved")
    else:
        damaged = {
            "config": snapshot / "config.json",
            "blob": hub.repo / "blobs" / OLD,
            "tree": hub.repo / "trees" / f"{OLD}.json",
        }
        os.remove(damaged[damage])

    assert cached_snapshot_or_repo_id(config) == REPO_ID
    assert hub.requests == []


@pytest.mark.parametrize(
    ("revision", "expected"),
    [
        (ResolvedRevision(NEW, "main", REPO_ID), NEW),
        (ResolvedRevision("c" * 40, "main", REPO_ID), None),
        ("main", None),
    ],
    ids=["moved-and-cached", "moved-not-cached", "unresolved"],
)
def test_outdated_cached_ref_is_not_used(hub, revision, expected):
    snapshots = {commit: str(_cache_snapshot(hub.repo, commit)) for commit in (OLD, NEW)}
    config = _config(revision=revision)

    assert cached_snapshot_or_repo_id(config) == snapshots.get(expected, REPO_ID)
    assert hub.requests == []


def test_local_directory_is_returned_as_is(hub):
    snapshot = _cache_snapshot(hub.repo, OLD)

    assert cached_snapshot_or_repo_id(_config(str(snapshot))) == str(snapshot)
    assert hub.requests == []


def test_download_dir_without_the_snapshot_keeps_the_repo_id(hub, tmp_path):
    _cache_snapshot(hub.repo, OLD)
    config = _config()
    config.load_config.download_dir = str(tmp_path / "weights")

    assert cached_snapshot_or_repo_id(config) == REPO_ID
