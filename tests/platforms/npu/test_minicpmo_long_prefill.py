# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("vllm_ascend")

from vllm_omni.platforms.npu.worker import npu_omni_v2_model_runner, prefill_graph
from vllm_omni.platforms.npu.worker.npu_omni_v2_model_runner import NPUOmniARModelRunner, _minicpmo_mixed_long_prefill
from vllm_omni.platforms.npu.worker.talker_context import hybrid_enabled, talker_optimization_enabled
from vllm_omni.worker import talker_multiframe
from vllm_omni.worker_v2.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("lengths", "prefilling", "enabled", "stage", "expected"),
    [
        ([39958], [True], True, "llm", False),
        ([39958, 39925], [True, True], True, "llm", False),
        ([39958, 39925], [True, False], True, "llm", True),
        ([8192, 39925], [True, False], True, "llm", False),
        ([39958, 39925], [True, False], False, "llm", False),
        ([39958, 39925], [True, False], True, "tts", False),
    ],
)
def test_only_active_long_prefill_with_a_decode_peer_uses_eager(lengths, prefilling, enabled, stage, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage=stage, architectures=["MiniCPMO45OmniForConditionalGeneration"]),
        additional_config={"minicpmo_long_prefill_eager": enabled},
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
    )
    batch = SimpleNamespace(
        has_prefill=any(prefilling),
        is_dummy=False,
        is_prefilling_np=np.array(prefilling),
        prefill_len_np=np.array(lengths),
    )
    assert _minicpmo_mixed_long_prefill(config, batch) is expected


@pytest.mark.parametrize(
    ("options", "stage", "architecture", "expected"),
    [
        ({}, "tts", "MiniCPMO45OmniForConditionalGeneration", True),
        ({"example": False}, "tts", "MiniCPMO45OmniForConditionalGeneration", False),
        ({}, "llm", "MiniCPMO45OmniForConditionalGeneration", False),
        ({}, "tts", "AnotherTTSModel", False),
        ({"example": True}, "tts", "AnotherTTSModel", True),
    ],
)
def test_talker_optimization_default_and_override(options, stage, architecture, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage=stage, architectures=[architecture]), additional_config=options
    )
    assert talker_optimization_enabled(config, "example") is expected


@pytest.mark.parametrize(
    ("capacity", "enabled", "expected"), [(4096, True, True), (4096, False, False), (8192, True, False)]
)
def test_talker_hybrid_context_preserves_capacity_and_override(capacity, enabled, expected):
    model = SimpleNamespace(
        max_model_len=capacity, model_stage="tts", architectures=["MiniCPMO45OmniForConditionalGeneration"]
    )
    options = {} if enabled else {"minicpmo_talker_hybrid_context": False}
    runner = SimpleNamespace(
        model_config=model, vllm_config=SimpleNamespace(model_config=model, additional_config=options)
    )
    assert hybrid_enabled(runner) is expected


@pytest.mark.parametrize("graph_hit", [False, True])
@pytest.mark.parametrize("eager_enabled", [False, True])
def test_kstep_talker_prefill_skips_compile_for_graph_reference_and_fallback(monkeypatch, graph_hit, eager_enabled):
    runner = object.__new__(NPUOmniARModelRunner)
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage="tts", architectures=["MiniCPMO45OmniForConditionalGeneration"]),
        additional_config={} if eager_enabled else {"minicpmo_talker_short_prefill_eager": False},
    )
    monkeypatch.setenv("MINICPMO_NPU_TALKER_PREFILL_STARTUP", "startup-marker")
    runner._kstep_ran_last = True
    context = SimpleNamespace(skip_compiled=False)
    monkeypatch.setattr(npu_omni_v2_model_runner, "get_forward_context", lambda: context)

    def replay(*args, startup_path):
        assert context.skip_compiled is eager_enabled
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


@pytest.mark.parametrize(
    ("configured", "override", "forwards"),
    [(True, None, 1), (True, "0", 3), (False, None, 3), (False, "1", 1)],
)
def test_kstep_terminal_tail_preserves_environment_override(monkeypatch, configured, override, forwards):
    key = "MINICPMO_NPU_KSTEP_SKIP_TERMINAL_TAIL"
    if override is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, override)
    output = SimpleNamespace(text_hidden_states=object())
    model = Mock()
    model.make_omni_output.return_value = output
    model.terminal_kstep_tail.return_value = (output, model.take_batch_stop_logits.return_value)
    run_model = Mock()
    monkeypatch.setattr(talker_multiframe, "_write_frame_embeddings", Mock())
    talker_multiframe.run(
        model=model,
        run_model=run_model,
        after_forward=Mock(),
        inputs_embeds=Mock(device=SimpleNamespace(type="npu")),
        input_ids=None,
        frames=3,
        model_kwargs={},
        model_kwargs_extra={"request_token_spans": [(0, 3)], "model_intermediate_buffer": [{}]},
        skip_terminal_tail=configured,
    )
    assert run_model.call_count == forwards
