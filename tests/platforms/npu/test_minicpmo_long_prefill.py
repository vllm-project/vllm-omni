# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vllm_ascend")

from vllm_omni.platforms.npu.models import minicpmo_prefill_graph as prefill_graph
from vllm_omni.platforms.npu.models import minicpmo_runner
from vllm_omni.platforms.npu.models.minicpmo_runner import MiniCPMONPUARModelRunner, _minicpmo_mixed_long_prefill
from vllm_omni.worker_v2.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("lengths", "prefilling", "enabled", "stage", "expected"),
    [
        ([39958], [True], None, "llm", False),
        ([39958, 39925], [True, True], None, "llm", False),
        ([39958, 39925], [True, False], None, "llm", True),
        ([8192, 39925], [True, False], None, "llm", False),
        ([39958, 39925], [True, False], False, "llm", False),
        ([39958, 39925], [True, False], None, "tts", False),
    ],
)
def test_only_active_long_prefill_with_a_decode_peer_uses_eager(lengths, prefilling, enabled, stage, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage=stage, architectures=["MiniCPMO45OmniForConditionalGeneration"]),
        additional_config={} if enabled is None else {"eager_for_mixed_long_prefill": enabled},
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
    )
    batch = SimpleNamespace(
        has_prefill=any(prefilling),
        is_dummy=False,
        is_prefilling_np=np.array(prefilling),
        prefill_len_np=np.array(lengths),
    )
    assert _minicpmo_mixed_long_prefill(config, batch) is expected


@pytest.mark.parametrize(("graph_hit", "eager_enabled"), [(False, True), (True, True), (False, False)])
def test_kstep_talker_prefill_skips_compile_for_graph_reference_and_fallback(monkeypatch, graph_hit, eager_enabled):
    runner = object.__new__(MiniCPMONPUARModelRunner)
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage="tts", architectures=["MiniCPMO45OmniForConditionalGeneration"]),
        additional_config={} if eager_enabled else {"minicpmo_talker_short_prefill_eager": False},
    )
    runner._talker_prefill_startup_path = "startup-marker"
    runner._kstep_ran_last = True
    context = SimpleNamespace(skip_compiled=False)
    monkeypatch.setattr(minicpmo_runner, "get_forward_context", lambda: context)

    def replay(*args, startup_path):
        assert context.skip_compiled is eager_enabled
        assert startup_path == "startup-marker"
        return "graph" if graph_hit else None

    def eager(*args, **kwargs):
        assert context.skip_compiled and eager_enabled
        assert not graph_hit
        return "eager"

    monkeypatch.setattr(prefill_graph, "run_prefill", replay)
    monkeypatch.setattr(OmniGPUModelRunner, "_call_model", eager)
    batch = SimpleNamespace(is_dummy=False, num_reqs=1, num_tokens=12)
    inputs: dict[str, list[dict[str, object]]] = {"model_intermediate_buffer": [{}]}
    expected = "graph" if graph_hit else "eager" if eager_enabled else None
    assert runner._call_talker_prefill(inputs, batch, None) == expected
    assert runner._kstep_ran_last is (expected is None)
    assert not context.skip_compiled
