# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from dataclasses import dataclass, field

import numpy as np
import pytest
import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.sequence import IntermediateTensors

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import unpack_handoff_tensor
from vllm_omni.model_executor.models.minicpmo_5_5 import TURN_TTS_STOP_IDS
from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration
from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import llm2tts
from vllm_omni.platforms import current_omni_platform
from vllm_omni.worker import staged_writes
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

DSPARK_TARGET_LAYER_IDS = (3, 11, 19, 27, 35)
DSPARK_AUX_LAYER_IDS = tuple(layer_id + 1 for layer_id in DSPARK_TARGET_LAYER_IDS)


@dataclass
class _StubGraphMode:
    name: str = "FULL_AND_PIECEWISE"

    def has_full_cudagraphs(self) -> bool:
        return self.name in {"FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"}


@dataclass
class _StubCompilationConfig:
    cudagraph_mode: _StubGraphMode | None = field(default_factory=_StubGraphMode)
    use_breakable_cudagraph: bool = True


@dataclass
class _StubParallelConfig:
    world_size: int = 1


@dataclass
class _StubSpeculativeConfig:
    method: str = "dspark"
    num_speculative_tokens: int = 15


@dataclass
class _StubModelConfig:
    session_mode: str = "turn"
    has_downstream_stages: bool = True
    enforce_eager: bool = False
    max_model_len: int = 4096
    model: str = "openbmb/MiniCPM-o-5_5"
    hf_config: PretrainedConfig = field(
        default_factory=lambda: PretrainedConfig(model_type="minicpmo", text_model_type="qwen3_5_moe_text")
    )
    multimodal_config: object = None


@dataclass
class _StubVllmConfig:
    model_config: _StubModelConfig = field(default_factory=_StubModelConfig)
    compilation_config: _StubCompilationConfig = field(default_factory=_StubCompilationConfig)
    parallel_config: _StubParallelConfig = field(default_factory=_StubParallelConfig)
    speculative_config: _StubSpeculativeConfig | None = field(default_factory=_StubSpeculativeConfig)
    quant_config: object = None
    additional_config: dict[str, object] = field(default_factory=dict)


class _CustomSetterDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 8)
        self.aux_hidden_state_layers: tuple[int, ...] = ()


class _CustomSetterLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _CustomSetterDecoder()
        self.lm_head = nn.Linear(8, 32, bias=False)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = layers


class _StubDuplexThinker(nn.Module):
    def __init__(self, *, vllm_config: object, prefix: str = "", language_model: nn.Module | None = None) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.language_model = language_model if language_model is not None else _CustomSetterLanguageModel()
        self.next_output: object = torch.ones((3, 8), dtype=torch.float32)

    def get_language_model(self) -> nn.Module:
        return self.language_model

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return IntermediateTensors({})

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> object:
        return self.next_output


@dataclass
class _StubPrefillGraphs:
    called: bool = False

    def run(
        self,
        thinker: object,
        inputs_embeds: torch.Tensor | None,
        positions: torch.Tensor,
        seq_token_counts: list[int] | None,
    ) -> torch.Tensor:
        self.called = True
        return torch.zeros((3, 8), dtype=torch.float32)


@dataclass
class _StubInputBatch:
    input_ids: torch.Tensor
    positions: torch.Tensor
    num_reqs: int = 1
    is_prefilling_np: np.ndarray = field(default_factory=lambda: np.array([False]))
    num_computed_prefill_tokens_np: np.ndarray = field(default_factory=lambda: np.array([0]))
    num_scheduled_tokens: np.ndarray = field(default_factory=lambda: np.array([1]))
    prefill_len_np: np.ndarray = field(default_factory=lambda: np.array([0]))


@dataclass
class _StubCompletionOutput:
    token_ids: list[int]
    cumulative_token_ids: list[int]
    text: str
    multimodal_output: dict[str, object]


@dataclass
class _StubRequestOutput:
    request_id: str
    prompt_token_ids: list[int]
    outputs: list[_StubCompletionOutput]
    multimodal_output: dict[str, object] | None = None


def _build_thinker_stage(
    monkeypatch: pytest.MonkeyPatch,
    vllm_config: _StubVllmConfig | None = None,
    language_model: nn.Module | None = None,
) -> MiniCPMO55OmniForConditionalGeneration:
    cfg = vllm_config if vllm_config is not None else _StubVllmConfig()
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_5_5.thinker.DuplexThinker",
        lambda *, vllm_config, prefix="": _StubDuplexThinker(
            vllm_config=vllm_config,
            prefix=prefix,
            language_model=language_model,
        ),
    )
    return MiniCPMO55OmniForConditionalGeneration(vllm_config=cfg)  # type: ignore[arg-type]


@pytest.mark.parametrize("platform_name", ["cuda", "npu"])
@pytest.mark.parametrize("mode", ["turn_dspark", "thinker_turn_dspark"])
def test_deploy_profiles_turn_dspark(monkeypatch: pytest.MonkeyPatch, platform_name: str, mode: str) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", platform_name)
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", mode)
    monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_DSPARK_MODEL", raising=False)
    hf_cfg = PretrainedConfig(model_type="minicpmo", text_model_type="qwen3_5_moe_text", architectures=["MiniCPMO"])
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **kw: hf_cfg)
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **kw: "minicpmo")

    path = get_deploy_config_path("minicpmo_5_5.yaml")
    discovered = StageConfigFactory.get_pipeline_config("checkpoint", True)
    pipeline = StageConfigFactory.get_pipeline_config("checkpoint", True, path)
    assert discovered.default_deploy_config_name == "minicpmo_5_5.yaml"
    assert discovered.model_type == pipeline.model_type
    assert discovered.stages == pipeline.stages

    deploy = load_deploy_config(path)
    stages = merge_pipeline_deploy(pipeline, deploy)

    assert deploy.session_mode == "turn"
    assert stages[0].yaml_engine_args["speculative_config"] == {
        "method": "dspark",
        "model": "openbmb/MiniCPM-o-5_5-VL-only-DSpark",
        "num_speculative_tokens": 15,
        "enable_adaptive_verification": False,
    }
    assert stages[0].yaml_engine_args["compilation_config"]["pass_config"] == {"fuse_allreduce_rms": False}
    assert stages[0].sampling_constraints == {"detokenize": True, "stop_token_ids": list(TURN_TTS_STOP_IDS)}

    if mode == "turn_dspark":
        assert deploy.pipeline == "minicpmo_5_5_turn"
        assert len(stages) == 3
    else:
        assert deploy.pipeline == "minicpmo_5_5_turn_thinker_only"
        assert resolve_pipeline_config("minicpmo_5_5_turn_thinker_only", hf_cfg) is not None
        assert len(stages) == 1

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_DSPARK_MODEL", "/models/custom-dspark")
    override_stages = merge_pipeline_deploy(pipeline, load_deploy_config(path))
    assert override_stages[0].yaml_engine_args["speculative_config"]["model"] == "/models/custom-dspark"


def test_init_rejects_dspark_outside_turn_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    duplex_dspark = _StubVllmConfig(
        model_config=_StubModelConfig(session_mode="duplex"),
        compilation_config=_StubCompilationConfig(cudagraph_mode=_StubGraphMode("FULL_DECODE_ONLY")),
        speculative_config=_StubSpeculativeConfig(method="dspark", num_speculative_tokens=15),
    )
    with pytest.raises(ValueError, match="requires session_mode='turn'"):
        _build_thinker_stage(monkeypatch, duplex_dspark)


def test_aux_hidden_states_and_runner_cudagraph_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _build_thinker_stage(monkeypatch)
    prefill_graphs = _StubPrefillGraphs()
    stage._prefill_graphs = prefill_graphs  # type: ignore[assignment]
    stage.set_aux_hidden_state_layers((36, 4, 20, 12, 28, 4))
    assert stage.get_language_model().model.aux_hidden_state_layers == DSPARK_AUX_LAYER_IDS
    assert stage.mrv2_forward_returns_tensor is False
    assert stage.mrv2_forward_returns_native_aux is True

    hidden_3d = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    aux = [torch.full((3, 8), float(layer_id)) for layer_id in DSPARK_TARGET_LAYER_IDS]
    stage.thinker.next_output = (hidden_3d, aux)
    out_hidden, out_aux = stage(input_ids=torch.tensor([1, 2, 3]), positions=torch.tensor([0, 1, 2]))
    assert prefill_graphs.called is False
    assert torch.equal(out_hidden, hidden_3d.squeeze(0))
    assert out_aux is aux

    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    runner.model = stage
    runner.use_aux_hidden_state_outputs = True
    runner._configure_cudagraph_output_contract()
    assert runner._exclude_full_graph is False
    assert runner._aux_hidden_state_contract_conflicts() is False


def test_turn_llm2tts_strips_rejected_dspark_draft_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _build_thinker_stage(monkeypatch)
    stage.set_aux_hidden_state_layers(DSPARK_AUX_LAYER_IDS)

    prefill_out = stage.make_omni_output_mrv2(
        torch.tensor([[0.0, 0.1], [1.0, 1.1], [2.0, 2.1]]),
        input_batch=_StubInputBatch(
            input_ids=torch.tensor([10, 11, 248100], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2], dtype=torch.int64),
        ),
        req_states=None,
        model_intermediate_buffer=[],
    )
    spec_step1_out = stage.make_omni_output_mrv2(
        torch.tensor([[3.0, 3.1], [4.0, 4.1], [91.0, 91.1], [92.0, 92.1]]),
        input_batch=_StubInputBatch(
            input_ids=torch.tensor([31, 32, 991, 992], dtype=torch.int32),
            positions=torch.tensor([3, 4, 5, 6], dtype=torch.int64),
        ),
        req_states=None,
        model_intermediate_buffer=[],
    )
    spec_step2_out = stage.make_omni_output_mrv2(
        torch.tensor([[5.0, 5.1], [6.0, 6.1], [7.0, 7.1]]),
        input_batch=_StubInputBatch(
            input_ids=torch.tensor([33, 34, TURN_TTS_STOP_IDS[0]], dtype=torch.int32),
            positions=torch.tensor([5, 6, 7], dtype=torch.int64),
        ),
        req_states=None,
        model_intermediate_buffer=[],
    )

    accumulated = {
        key: torch.cat(
            [
                prefill_out.multimodal_outputs[key],
                spec_step1_out.multimodal_outputs[key],
                spec_step2_out.multimodal_outputs[key],
            ],
            dim=0,
        )
        for key in ("latent", "latent_input_ids", "latent_positions")
    }
    generated = [31, 32, 33, 34, TURN_TTS_STOP_IDS[0]]
    source = _StubRequestOutput(
        request_id="req-turn-dspark",
        prompt_token_ids=[10, 11, 248100],
        outputs=[
            _StubCompletionOutput(
                token_ids=generated,
                cumulative_token_ids=generated,
                text="hello",
                multimodal_output=accumulated,
            )
        ],
    )

    (tts_prompt,) = llm2tts([source], prompt=[{}])
    handoff = tts_prompt["model_intermediate_buffer"]
    assert handoff["ids"]["tts"] == [31, 32, 33, 34]
    expected_hidden = torch.tensor([[3.0, 3.1], [4.0, 4.1], [5.0, 5.1], [6.0, 6.1]], dtype=torch.float32)
    assert torch.equal(unpack_handoff_tensor(handoff["hidden_states"]["tts"]), expected_hidden)
