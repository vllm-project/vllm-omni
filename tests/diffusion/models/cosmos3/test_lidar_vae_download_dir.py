# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Focused regression tests for LiDAR component cache-dir propagation."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.models.cosmos3 import lidar_vae

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _DummyLidar(lidar_vae._LidarComponent):
    _unused_prefixes = ()
    _component_name = "dummy"

    def __init__(self, config):
        super().__init__()
        self.config = config


def test_lidar_from_pretrained_uses_od_config_download_dir(monkeypatch, tmp_path):
    import vllm.config.load as vllm_load_config

    import vllm_omni.diffusion.model_loader.diffusers_loader as diffusers_loader_module

    seen: dict[str, Any] = {}

    class _FakeLoadConfig:
        def __init__(self, **kwargs):
            self.download_dir = kwargs.get("download_dir")
            self.ignore_patterns = None
            seen["load_config_kwargs"] = kwargs
            seen["load_config"] = self

    class _FakeComponentSource:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeLoader:
        ComponentSource = _FakeComponentSource

        def __init__(self, load_config, od_config):
            seen["loader_load_config"] = load_config
            seen["loader_od_config"] = od_config

        def load_weights(self, model):
            seen["loaded_model"] = model

    model_dir = tmp_path / "cosmos3"
    config_dir = model_dir / "lidar_vae"
    config_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text("{}")

    monkeypatch.setattr(vllm_load_config, "LoadConfig", _FakeLoadConfig)
    monkeypatch.setattr(diffusers_loader_module, "DiffusersPipelineLoader", _FakeLoader)
    monkeypatch.setattr(lidar_vae, "_validate_lidar_vae_config", lambda component_config, config: None)

    od_config = SimpleNamespace(download_dir="/custom-hf-cache", revision=None)
    model = _DummyLidar.from_pretrained(
        str(model_dir),
        {"dummy": True},
        torch.device("cpu"),
        od_config=od_config,
    )

    assert seen["load_config_kwargs"] == {"download_dir": "/custom-hf-cache"}
    assert seen["loader_load_config"].download_dir == "/custom-hf-cache"
    assert seen["loader_od_config"] is od_config
    assert seen["loaded_model"] is model
