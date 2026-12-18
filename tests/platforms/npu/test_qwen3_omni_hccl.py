# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm_ascend")

from vllm.config import CUDAGraphMode

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config
from vllm_omni.platforms.npu.worker import npu_ar_worker as worker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("profile", ["qwen3_omni_moe.yaml", "qwen3_omni_duplex.yaml"])
def test_only_npu_thinker_prefers_hccl_aiv(profile):
    path = get_deploy_config_path(profile)
    for platform, expected in (("npu", [0]), ("cuda", [])):
        deploy = _apply_platform_overrides(load_deploy_config(path), platform)
        assert [
            stage.stage_id
            for stage in deploy.stages
            if stage.engine_extras.get("additional_config", {}).get("prefer_hccl_aiv") is True
        ] == expected


def test_thinker_can_override_hccl_preference():
    deploy = load_deploy_config(get_deploy_config_path("qwen3_omni_moe.yaml"))
    settings = {"prefer_hccl_aiv": False, "other_setting": 1}
    deploy.stages[0].engine_extras["additional_config"] = settings.copy()
    thinker = _apply_platform_overrides(deploy, "npu").stages[0]
    assert thinker.engine_extras["additional_config"] == settings


@pytest.mark.parametrize(
    "case",
    ["enabled", "override", "unset", "disabled", "tp1", "tp4", "eager", "no_graph", "a2"],
)
def test_hccl_aiv_preference(monkeypatch, case):
    key = "HCCL_OP_EXPANSION_MODE"
    monkeypatch.setattr(os, "environ", {})
    if case == "override":
        monkeypatch.setenv(key, "AI_CPU")
    device = worker.AscendDeviceType.A2 if case == "a2" else worker.AscendDeviceType.A3
    monkeypatch.setattr(worker, "get_ascend_device_type", lambda: device)
    config = SimpleNamespace(
        additional_config={} if case == "unset" else {"prefer_hccl_aiv": case != "disabled"},
        model_config=SimpleNamespace(enforce_eager=case == "eager"),
        parallel_config=SimpleNamespace(tensor_parallel_size={"tp1": 1, "tp4": 4}.get(case, 2)),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE if case == "no_graph" else CUDAGraphMode.PIECEWISE,
        ),
    )
    worker._configure_hccl(config)
    assert os.getenv(key) == {"enabled": "AIV", "override": "AI_CPU"}.get(case)
