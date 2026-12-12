# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Tag / Flash pipeline and the thinker class are resolved from the checkpoint's sub-configs, whether the model
is a local folder or a Hugging Face repo id (read from the hub cache at the root config's revision)."""

import json
from pathlib import Path

import huggingface_hub.constants
import pytest
from transformers import PretrainedConfig

from vllm_omni.model_executor.models.sophon_realtime import pipeline as P

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

FLASH_TALKER = {"model_type": "qwen3_tts"}
TAG_TALKER = {"model_type": "cosyvoice3"}
VISION_THINKER = {"model_type": "ultravox", "vision_config": {}}
AUDIO_THINKER = {"model_type": "ultravox"}


def _write(root, talker, thinker):
    for sub, cfg in (("talker", talker), ("thinker", thinker)):
        (root / sub).mkdir(parents=True, exist_ok=True)
        (root / sub / "config.json").write_text(json.dumps(cfg))


def _config(name_or_path, **extra):
    cfg = PretrainedConfig(**extra)
    cfg.model_type = "sophon_realtime"
    cfg._name_or_path = str(name_or_path)
    return cfg


def _stage_archs(pipeline):
    return [s.model_arch for s in pipeline.stages]


@pytest.fixture
def hub_cache(tmp_path, monkeypatch):
    """A Hugging Face cache holding one snapshot of a repo; offline, so nothing is fetched."""
    cache = tmp_path / "hub"
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # huggingface_hub reads the variable at import, so the constant is what turns offline mode on.
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

    def make(repo_id, talker, thinker, commit="0123456789abcdef0123456789abcdef01234567"):
        repo = cache / ("models--" + repo_id.replace("/", "--"))
        _write(repo / "snapshots" / commit, talker, thinker)
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(commit)
        return commit

    return make


REPO = "adventists-ai/Sophon-Realtime-4B-Flash"


def test_flash_by_repo_id_resolves_to_flash(hub_cache):
    hub_cache(REPO, FLASH_TALKER, AUDIO_THINKER)
    p = P.resolve_sophon_realtime_pipeline(_config(REPO))
    assert _stage_archs(p) == _stage_archs(P._flash_pipeline(P.THINKER_ARCH))


def test_tag_with_vision_by_repo_id(hub_cache):
    hub_cache("adventists-ai/Sophon-Realtime-32B-Tag", TAG_TALKER, VISION_THINKER)
    p = P.resolve_sophon_realtime_pipeline(_config("adventists-ai/Sophon-Realtime-32B-Tag"))
    assert _stage_archs(p) == _stage_archs(P._tag_pipeline(P.THINKER_VISION_ARCH))


def test_repo_id_is_read_at_the_requested_revision(hub_cache):
    """Two snapshots in the cache, ``main`` pointing at the newer one: the sub-configs come from the revision the
    root config was loaded at."""
    old = hub_cache(REPO, TAG_TALKER, VISION_THINKER, commit="a" * 40)
    repo = Path(huggingface_hub.constants.HF_HUB_CACHE) / "models--adventists-ai--Sophon-Realtime-4B-Flash"
    _write(repo / "snapshots" / ("b" * 40), FLASH_TALKER, AUDIO_THINKER)
    (repo / "refs" / "main").write_text("b" * 40)
    cfg = _config(REPO)
    assert _stage_archs(P.resolve_sophon_realtime_pipeline(cfg)) == _stage_archs(P._flash_pipeline(P.THINKER_ARCH))
    pinned = P.resolve_sophon_realtime_pipeline(cfg, revision=old)
    assert _stage_archs(pinned) == _stage_archs(P._tag_pipeline(P.THINKER_VISION_ARCH))


def test_revision_reaches_the_resolver_through_the_factory(hub_cache, mocker):
    """``StageConfigFactory.get_pipeline_config(..., revision=...)`` resolves the sub-configs at that revision, with
    and without ``pipeline: sophon_realtime`` in the deploy config."""
    from vllm_omni.config import config_factory
    from vllm_omni.config.config_factory import StageConfigFactory

    old = hub_cache(REPO, TAG_TALKER, VISION_THINKER, commit="a" * 40)
    repo = Path(huggingface_hub.constants.HF_HUB_CACHE) / "models--adventists-ai--Sophon-Realtime-4B-Flash"
    _write(repo / "snapshots" / ("b" * 40), FLASH_TALKER, AUDIO_THINKER)
    (repo / "refs" / "main").write_text("b" * 40)
    mocker.patch.object(config_factory, "get_config", side_effect=lambda *a, **k: _config(REPO))
    StageConfigFactory.get_hf_config.cache_clear()
    StageConfigFactory.try_infer_model_type.cache_clear()
    tag = _stage_archs(P._tag_pipeline(P.THINKER_VISION_ARCH))
    flash = _stage_archs(P._flash_pipeline(P.THINKER_ARCH))
    get = StageConfigFactory.get_pipeline_config
    assert _stage_archs(get(REPO, trust_remote_code=False, revision=old)) == tag
    assert _stage_archs(get(REPO, trust_remote_code=False)) == flash
    assert _stage_archs(get(REPO, False, deploy_config_path="sophon_realtime_flash.yaml", revision=old)) == tag
    assert _stage_archs(get(REPO, False, deploy_config_path="sophon_realtime_flash.yaml")) == flash


def test_local_folder_still_works(tmp_path):
    _write(tmp_path, FLASH_TALKER, AUDIO_THINKER)
    p = P.resolve_sophon_realtime_pipeline(_config(tmp_path))
    assert _stage_archs(p) == _stage_archs(P._flash_pipeline(P.THINKER_ARCH))


def test_talker_kind_in_the_root_config_wins(tmp_path):
    _write(tmp_path, TAG_TALKER, VISION_THINKER)
    assert P._talker_kind(_config(tmp_path, talker_kind="qwen3_tts")) == "qwen3_tts"


def _plain(hf_config):
    return hf_config


def _positional_revision(hf_config, revision="stable", /):
    return (hf_config, revision)


@pytest.mark.parametrize(
    ("resolver", "expected"),
    [(_plain, "cfg"), (_positional_revision, ("cfg", "stable"))],
)
def test_resolvers_without_a_revision_keyword_keep_working(resolver, expected):
    """Only a resolver that accepts ``revision`` as a keyword gets it; the one-argument call still works for the
    rest, including a positional-only ``revision`` that used to get its default."""
    from vllm_omni.config import pipeline_registry as R

    R.OMNI_PIPELINES["_test_plain"] = resolver
    try:
        assert R.resolve_pipeline_config("_test_plain", "cfg", revision="x") == expected
    finally:
        del R.OMNI_PIPELINES["_test_plain"]


def test_plugin_vision_flag_agrees_with_the_resolver_for_a_repo_id(hub_cache, monkeypatch):
    from vllm_omni.model_executor.models.sophon_realtime.duplex import env

    monkeypatch.delenv("SOPHON_VISION", raising=False)
    monkeypatch.delenv("SOPHON_MODEL", raising=False)
    old = hub_cache(REPO, TAG_TALKER, VISION_THINKER, commit="a" * 40)
    repo = Path(huggingface_hub.constants.HF_HUB_CACHE) / "models--adventists-ai--Sophon-Realtime-4B-Flash"
    _write(repo / "snapshots" / ("b" * 40), FLASH_TALKER, AUDIO_THINKER)
    (repo / "refs" / "main").write_text("b" * 40)
    monkeypatch.setattr("sys.argv", ["vllm", "serve", REPO, "--omni"])
    assert env.vision() is False
    monkeypatch.setattr("sys.argv", ["vllm", "serve", REPO, "--omni", "--revision", old])
    assert env.vision() is True


def test_plugin_reads_the_serve_config_file(hub_cache, monkeypatch, tmp_path):
    """Revision, port, host and TLS given in ``vllm serve --config`` reach the vision flag and the turn checker."""
    from vllm_omni.model_executor.models.sophon_realtime.duplex import env

    monkeypatch.delenv("SOPHON_VISION", raising=False)
    monkeypatch.delenv("SOPHON_MODEL", raising=False)
    monkeypatch.delenv("SOPHON_PORT", raising=False)
    monkeypatch.delenv("SOPHON_SELF_HOST", raising=False)
    old = hub_cache(REPO, TAG_TALKER, VISION_THINKER, commit="a" * 40)
    repo = Path(huggingface_hub.constants.HF_HUB_CACHE) / "models--adventists-ai--Sophon-Realtime-4B-Flash"
    _write(repo / "snapshots" / ("b" * 40), FLASH_TALKER, AUDIO_THINKER)
    (repo / "refs" / "main").write_text("b" * 40)
    config = tmp_path / "serve.yaml"
    config.write_text(f"revision: {old}\nport: 9123\nhost: 10.0.0.5\nssl_keyfile: /etc/key.pem\n")
    monkeypatch.setattr("sys.argv", ["vllm", "serve", REPO, "--omni", "--config", str(config)])
    assert env.vision() is True
    assert env.base_url() == "https://127.0.0.1:9123"
    monkeypatch.setattr("sys.argv", ["vllm", "serve", REPO, "--omni", "--config", str(config), "--port", "9200"])
    assert env.base_url() == "https://127.0.0.1:9200"
