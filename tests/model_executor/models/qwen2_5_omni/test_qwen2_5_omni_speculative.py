# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from prometheus_client import CollectorRegistry, generate_latest
from torch import nn
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3, supports_eagle3

import vllm_omni.metrics.stat_logger as stat_logger_module
from tests.helpers.spec_metrics import parse_stage0_spec_counters
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni import (
    Qwen2_5OmniForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker import (
    Qwen2_5OmniEagle3Mixin,
    Qwen2_5OmniThinkerForConditionalGeneration,
)
from vllm_omni.model_executor.stage_input_processors.qwen2_5_omni import (
    thinker2talker_full_payload,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeDecoder(nn.Module, EagleModelMixin):
    def __init__(self, num_layers: int = 28) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity() for _ in range(num_layers)])
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self._forward_output = None

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.aux_hidden_state_layers = tuple(layers)

    def forward(self, *args, **kwargs):
        return self._forward_output


class _FakeLanguageModel(nn.Module):
    def __init__(self, num_layers: int = 28) -> None:
        super().__init__()
        self.model = _FakeDecoder(num_layers=num_layers)


class _FakeThinker(nn.Module):
    def __init__(self, output) -> None:
        super().__init__()
        self.language_model = _FakeLanguageModel()
        self.weight = nn.Parameter(torch.zeros(1))
        self._output = output

    def get_language_model(self) -> nn.Module:
        return self.language_model

    def forward(self, **kwargs):
        return self._output


def _bare_omni(stage: str, thinker: nn.Module | None = None) -> Qwen2_5OmniForConditionalGeneration:
    model = object.__new__(Qwen2_5OmniForConditionalGeneration)
    nn.Module.__init__(model)
    model.have_multimodal_outputs = True
    model.model_stage = stage
    model._returns_aux_hidden_states = False
    model._num_aux_hidden_states = 0
    model.thinker = thinker
    model.talker = None
    model.token2wav = None
    model.model = thinker
    return model


def test_qwen2_5_omni_declares_supports_eagle3() -> None:
    assert supports_eagle3(Qwen2_5OmniForConditionalGeneration)
    assert supports_eagle3(Qwen2_5OmniThinkerForConditionalGeneration)
    assert issubclass(Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniEagle3Mixin)
    assert issubclass(Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniEagle3Mixin)
    assert isinstance(_bare_omni("thinker"), SupportsEagle3)


def test_set_aux_hidden_state_layers_arms_thinker_and_rejects_other_stages() -> None:
    from vllm_omni.worker.omni_model_runner import _needs_capture_tensor_unwrap

    thinker = _FakeThinker(output=torch.zeros(2, 4))
    model = _bare_omni("thinker", thinker=thinker)

    assert model.mrv2_forward_returns_tensor is True
    assert model.mrv2_forward_returns_native_aux is False
    assert _needs_capture_tensor_unwrap(model) is False
    assert model.get_eagle3_default_aux_hidden_state_layers() == (2, 14, 25)
    model.set_aux_hidden_state_layers((2, 14, 25))
    assert thinker.language_model.model.aux_hidden_state_layers == (2, 14, 25)
    assert model._returns_aux_hidden_states is True
    assert model._num_aux_hidden_states == 3
    assert model.mrv2_forward_returns_tensor is False
    assert model.mrv2_forward_returns_native_aux is True
    assert _needs_capture_tensor_unwrap(model) is False

    for non_thinker in ("talker", "code2wav"):
        other = _bare_omni(non_thinker)
        assert other.mrv2_forward_returns_native_aux is False
        assert other.mrv2_forward_returns_tensor is (non_thinker == "talker")
        assert _needs_capture_tensor_unwrap(other) is (non_thinker == "code2wav")
        with pytest.raises(NotImplementedError, match="thinker"):
            other.get_eagle3_default_aux_hidden_state_layers()
        with pytest.raises(NotImplementedError, match="thinker"):
            other.set_aux_hidden_state_layers((2, 14, 25))


def test_set_aux_hidden_state_layers_empty_disarms_aux_output() -> None:
    hidden = torch.randn(2, 8)
    thinker = _FakeThinker(output=hidden)
    model = _bare_omni("thinker", thinker=thinker)

    model.set_aux_hidden_state_layers((2, 14, 25))
    assert model._returns_aux_hidden_states is True

    model.set_aux_hidden_state_layers(())
    assert thinker.language_model.model.aux_hidden_state_layers == ()
    assert model._returns_aux_hidden_states is False
    assert model._num_aux_hidden_states == 0
    assert model.mrv2_forward_returns_tensor is True
    assert model.mrv2_forward_returns_native_aux is False

    out_hidden = model.forward(
        input_ids=torch.tensor([1, 2]),
        positions=torch.arange(2).expand(3, 2),
    )
    torch.testing.assert_close(out_hidden, hidden)


def test_aux_layers_when_language_model_is_the_eagle_decoder() -> None:
    thinker = _FakeThinker(output=None)
    decoder = _FakeDecoder()
    decoder.model = nn.Identity()
    thinker.language_model = decoder
    model = _bare_omni("thinker", thinker=thinker)

    model.set_aux_hidden_state_layers((2, 14, 25))

    assert decoder.aux_hidden_state_layers == (2, 14, 25)
    assert model._num_aux_hidden_states == 3


def test_standalone_thinker_arms_aux_hidden_states_and_mrv2_contract() -> None:
    from vllm_omni.worker.omni_model_runner import _needs_capture_tensor_unwrap

    thinker = object.__new__(Qwen2_5OmniThinkerForConditionalGeneration)
    nn.Module.__init__(thinker)
    thinker.language_model = _FakeLanguageModel()

    assert thinker.mrv2_forward_returns_tensor is True
    assert thinker.mrv2_forward_returns_native_aux is False
    assert _needs_capture_tensor_unwrap(thinker) is False

    thinker.set_aux_hidden_state_layers((2, 14, 25))
    assert thinker.language_model.model.aux_hidden_state_layers == (2, 14, 25)
    assert thinker._returns_aux_hidden_states is True
    assert thinker._num_aux_hidden_states == 3
    assert thinker.mrv2_forward_returns_tensor is False
    assert thinker.mrv2_forward_returns_native_aux is True
    assert _needs_capture_tensor_unwrap(thinker) is False

    hidden = torch.randn(3, 8)
    aux = [torch.randn(3, 8) for _ in range(3)]
    thinker.language_model.model._forward_output = (hidden, aux)
    out_hidden, out_aux = thinker.forward(
        input_ids=torch.tensor([1, 2, 3]),
        positions=torch.arange(3),
    )
    torch.testing.assert_close(out_hidden, hidden)
    assert out_aux is aux


def test_thinker_forward_preserves_aux_hidden_states_when_armed() -> None:
    hidden = torch.randn(3, 8)
    aux = [torch.randn(3, 8) for _ in range(3)]
    thinker = _FakeThinker(output=(hidden, aux))
    model = _bare_omni("thinker", thinker=thinker)
    model.set_aux_hidden_state_layers((2, 14, 25))

    out_hidden, out_aux = model.forward(
        input_ids=torch.tensor([1, 2, 3]),
        positions=torch.arange(3).expand(3, 3),
    )
    torch.testing.assert_close(out_hidden, hidden)
    assert out_aux is aux


def test_thinker_forward_rejects_mismatched_aux_layer_count() -> None:
    hidden = torch.randn(2, 8)
    thinker = _FakeThinker(output=(hidden, [torch.randn(2, 8)]))
    model = _bare_omni("thinker", thinker=thinker)
    model.set_aux_hidden_state_layers((2, 14, 25))

    with pytest.raises(RuntimeError, match="list of length 1.*3 target layers"):
        model.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.arange(2).expand(3, 2),
        )


def test_thinker_forward_rejects_non_pair_or_non_sequence_aux_when_armed() -> None:
    hidden = torch.randn(2, 8)
    thinker = _FakeThinker(output=hidden)
    model = _bare_omni("thinker", thinker=thinker)
    model.set_aux_hidden_state_layers((2, 14, 25))

    with pytest.raises(RuntimeError, match=r"Tensor instead of \(hidden_states, aux_hidden_states\)"):
        model.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.arange(2).expand(3, 2),
        )

    thinker._output = (hidden,)
    with pytest.raises(RuntimeError, match=r"tuple of length 1 instead of \(hidden_states, aux_hidden_states\)"):
        model.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.arange(2).expand(3, 2),
        )

    thinker._output = (hidden, [hidden], hidden)
    with pytest.raises(RuntimeError, match=r"tuple of length 3 instead of \(hidden_states, aux_hidden_states\)"):
        model.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.arange(2).expand(3, 2),
        )

    thinker._output = (hidden, (hidden,))
    with pytest.raises(RuntimeError, match="tuple of length 1 for the drafter's 3 target layers"):
        model.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.arange(2).expand(3, 2),
        )

    thinker._output = (hidden, hidden)
    with pytest.raises(RuntimeError, match="Tensor for the drafter's 3 target layers"):
        model.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.arange(2).expand(3, 2),
        )


def test_thinker2talker_full_payload_trims_verified_eos_draft_row() -> None:
    prompt = [1, 2, 3]
    output = [10, 11, 12]
    request = SimpleNamespace(
        request_id="r-spec-eos",
        prompt_token_ids=prompt,
        output_token_ids=output,
        all_token_ids=[*prompt, *output],
        status=SimpleNamespace(name="FINISHED_STOPPED"),
        sampling_params=None,
    )
    hidden = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
    payload = thinker2talker_full_payload(transfer_manager=None, pooling_output={"hidden": hidden}, request=request)

    assert payload is not None
    assert payload["ids"]["output"] == [10, 11]
    torch.testing.assert_close(payload["embed"]["prefill"], hidden[:3])
    torch.testing.assert_close(payload["hidden_states"]["output"], hidden[3:5])


def test_eagle3_deploy_overlay_enables_stage0_spec_without_changing_default(monkeypatch) -> None:
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
    from vllm_omni.model_executor.models.qwen2_5_omni.pipeline import QWEN2_5_OMNI_PIPELINE
    from vllm_omni.platforms import current_omni_platform

    if current_omni_platform.is_unspecified():
        monkeypatch.setattr(current_omni_platform, "get_omni_ar_worker_cls", lambda: "unused")

    default_deploy = load_deploy_config(get_deploy_config_path("qwen2_5_omni.yaml"))
    default_stages = merge_pipeline_deploy(QWEN2_5_OMNI_PIPELINE, default_deploy)
    assert "speculative_config" not in default_stages[0].yaml_engine_args

    eagle_deploy = load_deploy_config(get_deploy_config_path("qwen2_5_omni_eagle3.yaml"))
    eagle_stages = merge_pipeline_deploy(QWEN2_5_OMNI_PIPELINE, eagle_deploy)
    spec = eagle_stages[0].yaml_engine_args["speculative_config"]
    assert spec["method"] == "eagle3"
    assert spec["num_speculative_tokens"] >= 1
    assert "speculative_config" not in eagle_stages[1].yaml_engine_args
    assert "speculative_config" not in eagle_stages[2].yaml_engine_args

    structured = VllmOmniConfig.from_pipeline_config(QWEN2_5_OMNI_PIPELINE, user_deploy_config=eagle_deploy)
    stage0_args = build_engine_args_dict_from_omni_stage_config(structured.stage_by_id(0), model="unused")
    assert stage0_args["speculative_config"]["method"] == "eagle3"


def test_stage0_spec_counter_scraper_matches_omni_prometheus_relabeler(monkeypatch) -> None:
    registry = CollectorRegistry()
    monkeypatch.setitem(stat_logger_module._ENGINE_INDEX_MAP, 0, ("0", "0"))
    monkeypatch.setitem(stat_logger_module._ENGINE_INDEX_MAP, 1, ("1", "0"))

    drafts = stat_logger_module._RelabelCounter(
        name="vllm:spec_decode_num_drafts",
        documentation="spec drafts",
        labelnames=["model_name", "engine"],
        registry=registry,
    )
    draft_tokens = stat_logger_module._RelabelCounter(
        name="vllm:spec_decode_num_draft_tokens",
        documentation="spec draft tokens",
        labelnames=["model_name", "engine"],
        registry=registry,
    )
    accepted_tokens = stat_logger_module._RelabelCounter(
        name="vllm:spec_decode_num_accepted_tokens",
        documentation="spec accepted tokens",
        labelnames=["model_name", "engine"],
        registry=registry,
    )

    drafts.labels(model_name="m", engine=0).inc(2)
    draft_tokens.labels(model_name="m", engine=0).inc(6)
    accepted_tokens.labels(model_name="m", engine=0).inc(4)
    draft_tokens.labels(model_name="m", engine=1).inc(99)
    accepted_tokens.labels(model_name="m", engine=1).inc(1)

    exposition = generate_latest(registry).decode("utf-8")
    parsed = parse_stage0_spec_counters(exposition)
    assert parsed == {"drafts": 2.0, "draft_tokens": 6.0, "accepted_tokens": 4.0}
