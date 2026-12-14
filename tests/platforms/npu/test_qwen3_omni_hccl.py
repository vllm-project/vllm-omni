# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm_ascend")

from vllm.config import CUDAGraphMode

from vllm_omni.platforms.npu.worker import npu_ar_worker as worker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "case",
    ["default", "override", "talker", "other_model", "tp1", "tp4", "eager", "no_graph", "a2"],
)
def test_thinker_hccl_default(monkeypatch, case):
    key = "HCCL_OP_EXPANSION_MODE"
    monkeypatch.setattr(os, "environ", {})
    if case == "override":
        monkeypatch.setenv(key, "HOST")
    device = worker.AscendDeviceType.A2 if case == "a2" else worker.AscendDeviceType.A3
    monkeypatch.setattr(worker, "get_ascend_device_type", lambda: device)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model_stage="talker" if case == "talker" else "thinker",
            architectures=["Other" if case == "other_model" else "Qwen3OmniMoeForConditionalGeneration"],
            enforce_eager=case == "eager",
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size={"tp1": 1, "tp4": 4}.get(case, 2)),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE if case == "no_graph" else CUDAGraphMode.PIECEWISE,
        ),
    )
    worker._configure_thinker_hccl(config)
    assert os.getenv(key) == {"default": "AIV", "override": "HOST"}.get(case)
