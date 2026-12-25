# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generic model opt-in contracts; no model checkpoints required."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker.model_states.omni_model_state import OmniModelState
from vllm_omni.worker.omni_ar_model_runner import _merge_payload_trees

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("hook", ["make_omni_output_from_batch", "make_omni_output_mrv2"])
def test_device_output_hook_receives_live_batch_and_request_state(hook):
    state = object.__new__(OmniModelState)
    state.have_multimodal_outputs = True
    batch, requests, buffers = object(), object(), [{"req_id": "r"}]
    hidden = torch.ones(1, 2)
    seen = []

    def make_output(value, **kwargs):
        seen.append((value, kwargs))
        return OmniOutput(text_hidden_states=value, multimodal_outputs={"codes": {"audio": value}})

    state.model = SimpleNamespace(**{hook: make_output})
    state.intermediate_buffer = SimpleNamespace(gather=lambda value: buffers)
    result_hidden, payload = state.postprocess_model_output(hidden, batch, requests)
    assert result_hidden is hidden
    assert payload["codes"]["audio"] is hidden
    assert seen == [(hidden, {"input_batch": batch, "req_states": requests, "model_intermediate_buffer": buffers})]


def test_sampled_embeddings_merge_preserves_sibling_fields_and_input():
    prefill, sampled = torch.ones(2, 3), torch.zeros(1, 3)
    base = {"embed": {"prefill": prefill}, "meta": {"finished": False}}
    merged = _merge_payload_trees(base, {"embed": {"sampled": [sampled]}})
    assert merged["embed"]["prefill"] is prefill
    assert merged["embed"]["sampled"] == [sampled]
    assert "sampled" not in base["embed"]
    assert merged["meta"] == {"finished": False}


def test_sampler_hook_prefers_canonical_attribute_even_when_disabled(monkeypatch):
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    class ExternalModel:
        def mrv2_custom_sampler(self, sampler):
            return sampler, "legacy"

    state = object.__new__(OmniModelState)
    state.model = ExternalModel()
    sampler = object()
    assert state.custom_sampler(sampler) == (sampler, "legacy")
    monkeypatch.setattr(state.model, "create_custom_sampler", lambda original: (original, "canonical"), raising=False)
    assert state.custom_sampler(sampler) == (sampler, "canonical")
    monkeypatch.setattr(state.model, "create_custom_sampler", None)
    monkeypatch.setattr(DefaultModelState, "custom_sampler", lambda self, original: (original, "parent"))
    assert state.custom_sampler(sampler) == (sampler, "parent")


def test_get_model_capability_resolves_subclass_mro_and_proxy_wrappers():
    from vllm_omni.model_executor.models.interfaces import get_model_capability

    class MigratedBase:
        def create_custom_sampler(self, sampler):
            return sampler, "base"

        def create_model_state(self, *args):
            return "base-state"

    class LegacyOverrideSub(MigratedBase):
        def mrv2_custom_sampler(self, sampler):
            return sampler, "sub-legacy"

        def create_mrv2_model_state(self, *args):
            return "sub-legacy-state"

    class DisabledSub(LegacyOverrideSub):
        create_custom_sampler = None

    class LegacyProxy:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

    sub = LegacyOverrideSub()
    assert get_model_capability(sub, "create_custom_sampler")("s") == ("s", "sub-legacy")
    assert get_model_capability(type(sub), "create_model_state")(sub) == "sub-legacy-state"
    assert get_model_capability(DisabledSub(), "create_custom_sampler") is None
    assert (
        get_model_capability(
            LegacyProxy(SimpleNamespace(mrv2_custom_sampler="proxied")),
            "create_custom_sampler",
        )
        == "proxied"
    )
    assert (
        get_model_capability(
            SimpleNamespace(supports_mrv2_prefix_cache_outputs=True),
            "supports_prefix_cache_outputs",
        )
        is True
    )


def test_custom_sampler_falls_back_to_parent(monkeypatch):
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    state = object.__new__(OmniModelState)
    state.model = SimpleNamespace()
    sampler, marker = object(), object()
    monkeypatch.setattr(DefaultModelState, "custom_sampler", lambda self, original: (original, marker))
    assert state.custom_sampler(sampler) == (sampler, marker)


def test_model_sampler_hook_returning_none_keeps_runner_samplers():
    # Upstream load_model builds its own sampler and rejection sampler when
    # custom_sampler returns a falsy value.
    state = object.__new__(OmniModelState)
    state.model = SimpleNamespace(create_custom_sampler=lambda sampler: None)
    assert state.custom_sampler(object()) is None


def test_logits_vocab_is_adopted_before_parent_sampler_initialization(monkeypatch):
    import vllm.v1.worker.gpu.model_runner as upstream
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    from vllm_omni.worker import omni_model_runner as module

    runner = object.__new__(module.OmniGPUModelRunner)
    runner.jit_warmup_registry = JitWarmupRegistry(None)
    runner.vocab_size = 100
    runner.req_states = SimpleNamespace(vocab_size=100)
    runner.model_config = SimpleNamespace(model_arch_config=SimpleNamespace(vocab_size=100))
    model = SimpleNamespace(logits_vocab_size=32)
    original_initializer = upstream.init_model_state
    sentinel = object()
    monkeypatch.setattr(module, "init_omni_model_state", lambda *args: sentinel)

    def load(parent):
        assert upstream.init_model_state(None, model, None, None) is sentinel
        assert parent.vocab_size == parent.req_states.vocab_size == 32
        assert parent.model_config.model_arch_config.vocab_size == 32
        raise RuntimeError("stop before sampler allocation")

    monkeypatch.setattr(upstream.GPUModelRunner, "load_model", load)
    with pytest.raises(RuntimeError, match="stop before sampler allocation"):
        runner.load_model()
    assert upstream.init_model_state is original_initializer


@pytest.mark.parametrize("enabled", [False, True])
def test_load_model_binds_request_rng_model(monkeypatch, mocker, enabled):
    import vllm.v1.worker.gpu.model_runner as upstream
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    from vllm_omni.worker import omni_model_runner as module

    class RequestRNGModel(torch.nn.Module):
        supports_mm_request_rng = enabled

    runner = object.__new__(module.OmniGPUModelRunner)
    runner.jit_warmup_registry = JitWarmupRegistry(None)
    runner.use_aux_hidden_state_outputs = False
    runner.vllm_config = None
    model = RequestRNGModel()
    model.bind_mm_rng_provider = mocker.Mock()
    model.advance_mm_rng = mocker.Mock(side_effect=AssertionError("Loading must not draw request RNG"))
    original_initializer = upstream.init_model_state
    model_state = object()
    monkeypatch.setattr(module, "init_omni_model_state", lambda *args: model_state)

    def load(parent):
        parent.model = model
        parent.model_state = upstream.init_model_state(None, model, None, None)

    monkeypatch.setattr(upstream.GPUModelRunner, "load_model", load)
    runner.load_model()
    assert runner.model is model and runner.model_state is model_state
    if enabled:
        model.bind_mm_rng_provider.assert_called_once_with(runner._mm_rng_state.provider)
    else:
        assert runner._mm_rng_state is None
        model.bind_mm_rng_provider.assert_not_called()
    model.advance_mm_rng.assert_not_called()
    assert upstream.init_model_state is original_initializer
