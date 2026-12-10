# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def qwen3_thinker_checkpoint(monkeypatch):
    """A checkpoint whose upstream ``get_config`` returns the bare thinker config.

    ``audio_by_revision`` maps a revision to the top-level ``enable_audio_output``
    stored in that revision's ``config.json`` (default True).
    """
    import transformers
    from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerConfig

    from vllm_omni.config import config_factory

    factory = config_factory.StageConfigFactory
    cached = (factory.get_hf_config, factory.get_top_level_hf_config, factory.try_infer_model_type)
    for method in cached:
        method.cache_clear()
    calls = SimpleNamespace(get_config=[], config_json=[], audio_by_revision={})

    def fake_get_config(model, trust_remote_code, revision=None, **kwargs):
        calls.get_config.append((model, trust_remote_code, revision))
        return Qwen3OmniMoeThinkerConfig(name_or_path=str(model))

    def fake_get_hf_file_to_dict(file_name, model, revision=None):
        calls.config_json.append((file_name, model, revision))
        return Qwen3OmniMoeConfig(enable_audio_output=calls.audio_by_revision.get(revision, True)).to_dict()

    def fail_unpinned_reload(*args, **kwargs):
        pytest.fail("top-level config was reloaded without the pinned source")

    monkeypatch.setattr(config_factory, "get_config", fake_get_config)
    monkeypatch.setattr(config_factory, "get_hf_file_to_dict", fake_get_hf_file_to_dict)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fail_unpinned_reload)
    yield calls
    for method in cached:
        method.cache_clear()


def test_qwen3_omni_unwrapped_thinker_uses_pinned_revision(qwen3_thinker_checkpoint):
    """The variant signal must come from the requested revision, read once."""
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import (
        QWEN3_OMNI_PIPELINE,
        QWEN3_OMNI_THINKER_ONLY_PIPELINE,
    )

    calls = qwen3_thinker_checkpoint
    calls.audio_by_revision["captioner-rev"] = False
    model = "Qwen/Qwen3-Omni-Pinned-Revision-Test"

    pinned = StageConfigFactory.get_pipeline_config(model, trust_remote_code=True, revision="captioner-rev")
    default = StageConfigFactory.get_pipeline_config(model, trust_remote_code=True)

    assert pinned is QWEN3_OMNI_THINKER_ONLY_PIPELINE
    assert default is QWEN3_OMNI_PIPELINE
    assert calls.get_config == [(model, True, "captioner-rev"), (model, True, None)]
    assert calls.config_json == [("config.json", model, "captioner-rev"), ("config.json", model, None)]


def test_qwen3_omni_unwrapped_thinker_uses_materialized_object_storage(qwen3_thinker_checkpoint, monkeypatch):
    """Object-storage checkpoints resolve from the locally materialized configs."""
    from vllm_omni.config import config_factory
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_THINKER_ONLY_PIPELINE

    calls = qwen3_thinker_checkpoint
    calls.audio_by_revision[None] = False
    uri = "s3://qwen3-tts-models/Qwen3-Omni-Captioner"
    local = "/materialized/model_streamer/captioner"
    monkeypatch.setattr(
        config_factory,
        "_materialize_object_storage_configs",
        lambda model: local if model == uri else model,
    )

    pipeline = config_factory.StageConfigFactory.get_pipeline_config(uri, trust_remote_code=False)

    assert pipeline is QWEN3_OMNI_THINKER_ONLY_PIPELINE
    assert calls.get_config == [(local, False, None)]
    assert calls.config_json == [("config.json", local, None)]


def test_qwen3_omni_resumable_deploy_route_skips_top_level_read(qwen3_thinker_checkpoint):
    """An explicit resumable pipeline is static: no variant lookup, no extra read."""
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.config.stage_config import DeployConfig
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_RESUMABLE_PIPELINE

    calls = qwen3_thinker_checkpoint
    calls.audio_by_revision[None] = False

    pipeline = StageConfigFactory.get_pipeline_config(
        "Qwen/Qwen3-Omni-Resumable-Route-Test",
        trust_remote_code=False,
        user_deploy_config=DeployConfig(pipeline="qwen3_omni_moe_resumable"),
    )

    assert pipeline is QWEN3_OMNI_RESUMABLE_PIPELINE
    assert calls.config_json == []


def test_qwen3_omni_bare_thinker_resolver_never_refetches(qwen3_thinker_checkpoint, tmp_path):
    """Called directly, the resolver reads a local directory or keeps the default."""
    import json

    from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerConfig

    from vllm_omni.model_executor.models.qwen3_omni.pipeline import (
        QWEN3_OMNI_PIPELINE,
        QWEN3_OMNI_THINKER_ONLY_PIPELINE,
        resolve_qwen3_omni_pipeline,
    )

    (tmp_path / "config.json").write_text(json.dumps({"enable_audio_output": False}))
    local_thinker = Qwen3OmniMoeThinkerConfig(name_or_path=str(tmp_path))
    hub_thinker = Qwen3OmniMoeThinkerConfig(name_or_path="Qwen/Qwen3-Omni-Not-A-Local-Directory")

    assert resolve_qwen3_omni_pipeline(local_thinker) is QWEN3_OMNI_THINKER_ONLY_PIPELINE
    assert resolve_qwen3_omni_pipeline(hub_thinker) is QWEN3_OMNI_PIPELINE
    assert resolve_qwen3_omni_pipeline(Qwen3OmniMoeConfig(enable_audio_output=False)) is (
        QWEN3_OMNI_THINKER_ONLY_PIPELINE
    )
