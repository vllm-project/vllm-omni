# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend 310P runs MRv2 on vllm-ascend's Triton-free runner, not the 910B one."""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm_ascend")

from vllm_omni.platforms.npu.worker import npu_omni_model_runner as runner_mod

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_generation_v2_runner_shares_the_arch_selected_base():
    """Both V2 runners must use the same ``NPUModelRunner`` binding.

    The generation runner imports the alias, so a 310P host gets the Triton-free
    base there as well; importing the 910B class directly would silently stage
    Triton writes on a SoC without Triton.
    """
    from vllm_omni.platforms.npu.worker.npu_generation_model_runner import (
        NPUGenerationModelRunnerV2,
    )

    assert runner_mod.NPUModelRunner in NPUGenerationModelRunnerV2.__mro__


def test_310p_dummy_batch_uses_the_310p_input_batch(monkeypatch):
    from vllm_ascend._310p.worker.v2.input_batch import Ascend310PInputBatch
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch

    calls = []
    sentinel = object()

    def make_310p(num_reqs, num_tokens, input_buffers, max_query_len=None):
        calls.append(("310p", num_reqs, num_tokens, input_buffers, max_query_len))
        return sentinel

    def make_910b(num_reqs, num_tokens, input_buffers, max_query_len=None):
        calls.append(("910b", num_reqs, num_tokens, input_buffers, max_query_len))
        return sentinel

    monkeypatch.setattr(Ascend310PInputBatch, "make_dummy", make_310p)
    monkeypatch.setattr(AscendInputBatch, "make_dummy", make_910b)
    runner = object.__new__(runner_mod.NPUOmniARModelRunner)
    runner.input_buffers = SimpleNamespace()

    monkeypatch.setattr(runner_mod, "is_310p", lambda *args: True)
    assert runner._make_dummy_input_batch(2, 5, max_query_len=3, is_padding=False) is sentinel
    assert calls == [("310p", 2, 5, runner.input_buffers, 3)]

    monkeypatch.setattr(runner_mod, "is_310p", lambda *args: False)
    assert runner._make_dummy_input_batch(2, 5, max_query_len=3, is_padding=False) is sentinel
    assert calls[-1] == ("910b", 2, 5, runner.input_buffers, 3)


def test_factory_composes_the_310p_model_state(monkeypatch):
    from vllm_omni.platforms.npu import _310p
    from vllm_omni.platforms.npu.models import omni_310p_model_state, omni_model_state

    monkeypatch.setattr(_310p, "is_310p", lambda *args: True)
    seen = []
    monkeypatch.setattr(
        omni_310p_model_state.NPUOmni310PModelState,
        "__init__",
        lambda self, *args: seen.append(args),
    )
    config, model, cache, device = object(), object(), object(), object()
    state = omni_model_state.create_npu_omni_model_state(config, model, cache, device)
    assert type(state) is omni_310p_model_state.NPUOmni310PModelState
    assert seen == [(config, model, cache, device)]
