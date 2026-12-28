# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for TeaCache model-specific defaults (coefficients and estimator adapters)."""

from typing import Any

import pytest

from vllm_omni.diffusion.cache.teacache.coefficient_estimator import (
    _MODEL_ADAPTERS,
    DataCollectionHook,
    ZImageAdapter,
)
from vllm_omni.diffusion.cache.teacache.config import _MODEL_COEFFICIENTS, TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.extractors import extract_zimage_context

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_zimage_has_calibrated_coefficients():
    """Z-Image must not fall back to the Qwen-Image placeholder polynomial (#8270)."""
    zimage = _MODEL_COEFFICIENTS["ZImageTransformer2DModel"]
    assert zimage != _MODEL_COEFFICIENTS["QwenImageTransformer2DModel"]
    # Pin the calibrated fit so a recalibration has to update this test deliberately.
    assert zimage == pytest.approx([-7.54613422e01, -9.23596156e01, 5.75318402e01, -3.76790311e00, 2.27176809e-01])

    config = TeaCacheConfig(transformer_type="ZImageTransformer2DModel")
    assert config.coefficients == zimage
    assert config.rel_l1_thresh == 0.2


def test_zimage_estimator_adapter_registered():
    assert _MODEL_ADAPTERS["ZImage"] is ZImageAdapter
    assert ZImageAdapter.model_class_name == "ZImagePipeline"
    assert ZImageAdapter.uses_tf_config is True


def test_data_collection_hook_resolves_extractor_at_init():
    """The estimator hook binds its extractor in __init__, so an unknown type fails before any forward."""
    hook = DataCollectionHook("ZImageTransformer2DModel")
    assert hook.extractor_fn is extract_zimage_context
    assert hook.current_trajectory == []

    with pytest.raises(ValueError, match="Unknown model type"):
        DataCollectionHook("NotARegisteredTransformer")


def test_default_adapter_load_pipeline_propagates_download_dir(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_omni.diffusion.cache.teacache import coefficient_estimator as module

    seen: dict[str, Any] = {}

    class _FakeConfig:
        @classmethod
        def from_kwargs(cls, **kwargs):
            seen["config_kwargs"] = kwargs
            return SimpleNamespace(**kwargs)

    class _FakeLoadConfig:
        def __init__(self, **kwargs):
            self.download_dir = kwargs.get("download_dir")
            seen["load_config_kwargs"] = kwargs

    class _FakeLoader:
        def __init__(self, load_config, od_config):
            seen["loader_download_dir"] = load_config.download_dir
            seen["loader_od_config"] = od_config

        def load_model(self, *, load_device):
            seen["load_device"] = load_device
            return "pipeline"

    class _TestAdapter(module.DefaultAdapter):
        model_class_name = "TestPipeline"
        uses_tf_config = False

    monkeypatch.setattr(module, "OmniDiffusionConfig", _FakeConfig)
    monkeypatch.setattr(module, "LoadConfig", _FakeLoadConfig)
    monkeypatch.setattr(module, "DiffusersPipelineLoader", _FakeLoader)

    pipeline = _TestAdapter.load_pipeline("repo/model", "cpu", torch.bfloat16, download_dir="/custom-hf-cache")

    assert pipeline == "pipeline"
    assert seen["config_kwargs"]["download_dir"] == "/custom-hf-cache"
    assert seen["load_config_kwargs"] == {"download_dir": "/custom-hf-cache"}
    assert seen["loader_download_dir"] == "/custom-hf-cache"
    assert seen["loader_od_config"].download_dir == "/custom-hf-cache"


def test_teacache_estimator_forwards_download_dir(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_omni.diffusion.cache.teacache import coefficient_estimator as module

    seen: dict[str, Any] = {}

    class _FakeAdapter:
        @classmethod
        def load_pipeline(cls, model_path, device, dtype, *, download_dir=None):
            seen["load_pipeline"] = (model_path, device, dtype, download_dir)
            return SimpleNamespace()

        @staticmethod
        def get_transformer(pipeline):
            return pipeline, "FakeTransformer"

        @staticmethod
        def install_hook(transformer, hook):
            pass

    monkeypatch.setattr(module, "_MODEL_ADAPTERS", {"Fake": _FakeAdapter})
    monkeypatch.setattr(module, "DataCollectionHook", lambda transformer_type: SimpleNamespace())

    module.TeaCacheCoefficientEstimator(
        "repo/model",
        model_type="Fake",
        device="cpu",
        dtype=torch.float32,
        download_dir="/custom-hf-cache",
    )

    assert seen["load_pipeline"] == ("repo/model", "cpu", torch.float32, "/custom-hf-cache")
