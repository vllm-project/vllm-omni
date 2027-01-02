# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from dataclasses import dataclass, field

import numpy as np
import pytest
import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.model_executor.models.interfaces import EagleModelMixin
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
from vllm_omni.worker.omni_ar_model_runner import _iter_pooler_payloads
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


class _EagleDecoder(nn.Module, EagleModelMixin):
    def __init__(self, *, keep_aux_attr: bool = True) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 8)
        self.layers = nn.ModuleList([nn.Identity() for _ in range(40)])
        if keep_aux_attr:
            self.aux_hidden_state_layers: tuple[int, ...] | None = ()
        else:
            self.aux_hidden_state_layers = None


class _EagleLanguageModel(nn.Module):
    def __init__(self, *, keep_aux_attr: bool = True) -> None:
        super().__init__()
        self.model = _EagleDecoder(keep_aux_attr=keep_aux_attr)
        self.lm_head = nn.Linear(8, 32, bias=False)


class _NoEagleLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.lm_head = nn.Linear(8, 32, bias=False)


class _StubDuplexThinker(nn.Module):
    def __init__(self, *, vllm_config: object, prefix: str = "", language_model: nn.Module | None = None) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.language_model = language_model if language_model is not None else _EagleLanguageModel()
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


@pytest.mark.parametrize("mode", ["turn", "thinker_turn"])
def test_deploy_profiles_turn_and_thinker_turn_dspark(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", mode)
    monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_TURN_SPEC_METHOD", raising=False)
    monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_DSPARK_MODEL", raising=False)
    hf_cfg = PretrainedConfig(model_type="minicpmo", text_model_type="qwen3_5_moe_text", architectures=["MiniCPMO"])
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **kw: hf_cfg)
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **kw: "minicpmo")
    path = get_deploy_config_path("minicpmo_5_5.yaml")

    expected_dspark = {
        "method": "dspark",
        "model": "openbmb/MiniCPM-o-5_5-VL-only-DSpark",
        "num_speculative_tokens": 15,
        "enable_adaptive_verification": False,
    }

    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    npu_implicit = StageConfigFactory.create_from_model(
        "checkpoint",
        trust_remote_code=True,
        cli_overrides={},
        deploy_config_path=None,
    )
    npu_explicit = StageConfigFactory.create_from_model(
        "checkpoint",
        trust_remote_code=True,
        cli_overrides={},
        deploy_config_path=path,
    )
    assert npu_implicit is not None and npu_explicit is not None
    assert npu_implicit.stage_by_id(0).speculative_config is None
    assert npu_explicit.stage_by_id(0).speculative_config is None
    assert npu_explicit.stage_by_id(0).parallel_config.tensor_parallel_size == 2
    assert npu_explicit.stage_by_id(0).model_config.enforce_eager is True

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_TURN_SPEC_METHOD", "dspark")
    for deploy_arg in (None, path):
        with pytest.raises(ValueError, match="supported on CUDA only"):
            StageConfigFactory.create_from_model(
                "checkpoint",
                trust_remote_code=True,
                cli_overrides={},
                deploy_config_path=deploy_arg,
            )
    npu_pipeline = StageConfigFactory.get_pipeline_config("checkpoint", True, path)
    assert npu_pipeline is not None
    with pytest.raises(ValueError, match="supported on CUDA only"):
        merge_pipeline_deploy(npu_pipeline, load_deploy_config(path))

    monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_TURN_SPEC_METHOD", raising=False)
    for deploy_arg in (None, path):
        with pytest.raises(ValueError, match="supported on CUDA only"):
            StageConfigFactory.create_from_model(
                "checkpoint",
                trust_remote_code=True,
                cli_overrides={"stage_0_speculative_config": expected_dspark},
                deploy_config_path=deploy_arg,
            )
        with pytest.raises(ValueError, match="supported on CUDA only"):
            StageConfigFactory.create_legacy_stage_configs_from_model(
                "checkpoint",
                trust_remote_code=True,
                cli_overrides={"stage_0_speculative_config": expected_dspark},
                deploy_config_path=deploy_arg,
            )

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    discovered = StageConfigFactory.get_pipeline_config("checkpoint", True)
    pipeline = StageConfigFactory.get_pipeline_config("checkpoint", True, path)
    assert discovered is not None and pipeline is not None
    assert discovered.default_deploy_config_name == "minicpmo_5_5.yaml"
    assert discovered.model_type == pipeline.model_type
    assert discovered.stages == pipeline.stages

    default_stages = merge_pipeline_deploy(pipeline, load_deploy_config(path))
    assert default_stages[0].yaml_engine_args["speculative_config"] == {
        "method": "ngram",
        "num_speculative_tokens": 15,
        "prompt_lookup_min": 1,
        "prompt_lookup_max": 4,
    }

    override_cfg = StageConfigFactory.create_from_model(
        "checkpoint",
        trust_remote_code=True,
        cli_overrides={"stage_0_speculative_config": expected_dspark},
        deploy_config_path=path,
    )
    assert override_cfg is not None
    assert override_cfg.stage_by_id(0).speculative_config == expected_dspark
    legacy_stages, _ = StageConfigFactory.create_legacy_stage_configs_from_model(
        "checkpoint",
        trust_remote_code=True,
        cli_overrides={"stage_0_speculative_config": expected_dspark},
        deploy_config_path=path,
    )
    assert legacy_stages is not None
    assert dict(legacy_stages[0].to_omegaconf().engine_args.speculative_config) == expected_dspark

    tuned_ngram = StageConfigFactory.create_from_model(
        "checkpoint",
        trust_remote_code=True,
        cli_overrides={"stage_0_speculative_config": {"num_speculative_tokens": 7}},
        deploy_config_path=path,
    )
    assert tuned_ngram is not None
    assert tuned_ngram.stage_by_id(0).speculative_config == {
        "method": "ngram",
        "num_speculative_tokens": 7,
        "prompt_lookup_min": 1,
        "prompt_lookup_max": 4,
    }

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_TURN_SPEC_METHOD", "none")
    nospec_stages = merge_pipeline_deploy(pipeline, load_deploy_config(path))
    assert nospec_stages[0].yaml_engine_args.get("speculative_config") is None

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_TURN_SPEC_METHOD", "dspark")
    deploy = load_deploy_config(path)
    stages = merge_pipeline_deploy(pipeline, deploy)

    assert deploy.session_mode == "turn"
    assert stages[0].yaml_engine_args["speculative_config"] == expected_dspark
    assert stages[0].yaml_engine_args["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert "pass_config" not in stages[0].yaml_engine_args["compilation_config"]
    assert stages[0].sampling_constraints == {"detokenize": True, "stop_token_ids": list(TURN_TTS_STOP_IDS)}

    if mode == "turn":
        assert deploy.pipeline == "minicpmo_5_5_turn"
        assert len(stages) == 3
        assert deploy.cuda_mps is True
        assert deploy.async_chunk is True
        assert stages[1].yaml_engine_args["speculative_config"]["method"] == "ngram"
        assert stages[2].yaml_runtime["env"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "50"
        assert deploy.connectors is not None
        conn_extra = deploy.connectors["connector_of_shared_memory"]["extra"]
        assert conn_extra["enable_hift_graph"] is True
        assert conn_extra["enable_cfm_graph"] is True
        assert conn_extra["token2wav_float16"] is True
    else:
        assert deploy.pipeline == "minicpmo_5_5_turn_thinker_only"
        assert resolve_pipeline_config("minicpmo_5_5_turn_thinker_only", hf_cfg) is not None
        assert len(stages) == 1
        assert deploy.cuda_mps is False
        assert deploy.async_chunk is False
        assert not deploy.connectors

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_DSPARK_MODEL", "/models/custom-dspark")
    override_stages = merge_pipeline_deploy(pipeline, load_deploy_config(path))
    assert override_stages[0].yaml_engine_args["speculative_config"]["model"] == "/models/custom-dspark"

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "duplex")
    with pytest.raises(ValueError, match="supports session_mode='turn' only"):
        StageConfigFactory.create_from_model(
            "checkpoint",
            trust_remote_code=True,
            cli_overrides={"stage_0_speculative_config": expected_dspark},
            deploy_config_path=path,
        )


def test_init_rejects_dspark_outside_turn_or_non_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    duplex_dspark = _StubVllmConfig(
        model_config=_StubModelConfig(session_mode="duplex"),
        compilation_config=_StubCompilationConfig(cudagraph_mode=_StubGraphMode("FULL_DECODE_ONLY")),
        speculative_config=_StubSpeculativeConfig(method="dspark", num_speculative_tokens=15),
    )
    with pytest.raises(ValueError, match="requires session_mode='turn'"):
        _build_thinker_stage(monkeypatch, duplex_dspark)

    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    with pytest.raises(ValueError, match="supported on CUDA only"):
        _build_thinker_stage(monkeypatch, _StubVllmConfig())


def test_eagle_mixin_aux_hidden_states_and_runner_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    stage = _build_thinker_stage(monkeypatch)
    prefill_graphs = _StubPrefillGraphs()
    stage._prefill_graphs = prefill_graphs  # type: ignore[assignment]

    stage.set_aux_hidden_state_layers((36, 4, 20, 12, 28, 4))
    assert stage.get_language_model().model.aux_hidden_state_layers == DSPARK_AUX_LAYER_IDS
    assert stage._num_aux_hidden_states == 5
    assert stage._returns_aux_hidden_states is True
    assert stage.mrv2_forward_returns_tensor is False
    assert stage.mrv2_forward_returns_native_aux is True

    hidden_2d = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    aux = [torch.full((3, 8), float(layer_id)) for layer_id in DSPARK_TARGET_LAYER_IDS]
    stage.thinker.next_output = (hidden_2d, aux)
    out_hidden, out_aux = stage(input_ids=torch.tensor([1, 2, 3]), positions=torch.tensor([0, 1, 2]))
    assert prefill_graphs.called is False
    assert torch.equal(out_hidden, hidden_2d)
    assert out_aux is aux

    pp_intermediate = IntermediateTensors({"hidden_states": torch.ones((3, 8))})
    stage.thinker.next_output = pp_intermediate
    assert stage(input_ids=torch.tensor([1, 2, 3]), positions=torch.tensor([0, 1, 2])) is pp_intermediate

    stage.thinker.next_output = torch.ones((3, 8))
    with pytest.raises(RuntimeError, match="instead of \\(hidden_states, aux_hidden_states\\)"):
        stage(input_ids=torch.tensor([1, 2, 3]), positions=torch.tensor([0, 1, 2]))

    stage.thinker.next_output = (torch.ones((3, 8)), aux[:4])
    with pytest.raises(RuntimeError, match="returned 4 tensors for the drafter's 5 target layers"):
        stage(input_ids=torch.tensor([1, 2, 3]), positions=torch.tensor([0, 1, 2]))

    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    runner.model = stage
    runner.use_aux_hidden_state_outputs = True
    runner._configure_cudagraph_output_contract()
    assert runner._exclude_full_graph is False
    assert runner._aux_hidden_state_contract_conflicts() is False

    stage.set_aux_hidden_state_layers(())
    assert stage.get_language_model().model.aux_hidden_state_layers == ()
    assert stage._num_aux_hidden_states == 0
    assert stage._returns_aux_hidden_states is False
    assert stage.mrv2_forward_returns_tensor is True
    assert stage.mrv2_forward_returns_native_aux is False
    assert torch.equal(stage(input_ids=torch.tensor([1, 2, 3]), positions=torch.tensor([0, 1, 2])), torch.zeros((3, 8)))
    assert prefill_graphs.called is True

    unsupported = _build_thinker_stage(monkeypatch, language_model=_NoEagleLanguageModel())
    with pytest.raises(AssertionError, match="EagleModelMixin"):
        unsupported.set_aux_hidden_state_layers(DSPARK_AUX_LAYER_IDS)

    missing_attr = _build_thinker_stage(monkeypatch, language_model=_EagleLanguageModel(keep_aux_attr=False))
    monkeypatch.setattr(missing_attr.get_language_model().model, "_set_aux_hidden_state_layers", lambda _layers: None)
    with pytest.raises(RuntimeError, match="keeps no aux_hidden_state_layers"):
        missing_attr.set_aux_hidden_state_layers(DSPARK_AUX_LAYER_IDS)


def _run_mrv2_step_and_split(
    stage: MiniCPMO55OmniForConditionalGeneration,
    req_ids: list[str],
    spans: list[tuple[list[int], list[int], list[list[float]]]],
) -> dict[str, dict[str, torch.Tensor]]:
    flat_ids = [tok for ids, _, _ in spans for tok in ids]
    flat_pos = [pos for _, positions, _ in spans for pos in positions]
    flat_hidden = [row for _, _, rows in spans for row in rows]
    counts = np.array([len(ids) for ids, _, _ in spans], dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(counts)))
    batch = _StubInputBatch(
        input_ids=torch.tensor(flat_ids, dtype=torch.int32),
        positions=torch.tensor(flat_pos, dtype=torch.int64),
        num_reqs=len(req_ids),
        num_scheduled_tokens=counts,
    )
    omni_out = stage.make_omni_output_mrv2(
        torch.tensor(flat_hidden, dtype=torch.float32),
        input_batch=batch,
        req_states=None,
        model_intermediate_buffer=[],
    )
    total_tokens = int(starts[-1])
    payloads = list(
        _iter_pooler_payloads(
            omni_out.multimodal_outputs,
            starts,
            counts,
            len(req_ids),
            total_tokens,
            total_tokens,
            req_ids,
            "latent",
            owned_snapshot=True,
        )
    )
    return {req_id: payload for req_id, payload in zip(req_ids, payloads) if payload is not None}


def test_turn_llm2tts_mixed_acceptance_and_batch_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    stage = _build_thinker_stage(monkeypatch)
    stage.set_aux_hidden_state_layers(DSPARK_AUX_LAYER_IDS)

    step0 = _run_mrv2_step_and_split(
        stage,
        ["req-a", "req-b"],
        [
            ([10, 11, 248100], [0, 1, 2], [[100.0, 100.1], [101.0, 101.1], [102.0, 102.1]]),
            ([20, 21, 248100], [0, 1, 2], [[200.0, 200.1], [201.0, 201.1], [202.0, 202.1]]),
        ],
    )
    step1 = _run_mrv2_step_and_split(
        stage,
        ["req-a", "req-b"],
        [
            (
                [31, 32, 33, TURN_TTS_STOP_IDS[0]],
                [3, 4, 5, 6],
                [[103.0, 103.1], [104.0, 104.1], [105.0, 105.1], [106.0, 106.1]],
            ),
            (
                [41, 42, 991, 992],
                [3, 4, 5, 6],
                [[203.0, 203.1], [204.0, 204.1], [991.0, 991.1], [992.0, 992.1]],
            ),
        ],
    )
    step2 = _run_mrv2_step_and_split(
        stage,
        ["req-b"],
        [
            (
                [43, 44, TURN_TTS_STOP_IDS[0]],
                [5, 6, 7],
                [[205.0, 205.1], [206.0, 206.1], [207.0, 207.1]],
            ),
        ],
    )

    keys = ("latent", "latent_input_ids", "latent_positions")
    acc_a: dict[str, object] = {k: torch.cat([step0["req-a"][k], step1["req-a"][k]], dim=0) for k in keys}
    acc_b: dict[str, object] = {
        k: torch.cat([step0["req-b"][k], step1["req-b"][k], step2["req-b"][k]], dim=0) for k in keys
    }
    gen_a = [31, 32, 33, TURN_TTS_STOP_IDS[0]]
    gen_b = [41, 42, 43, 44, TURN_TTS_STOP_IDS[0]]

    sources = [
        _StubRequestOutput(
            request_id="req-a",
            prompt_token_ids=[10, 11, 248100],
            outputs=[
                _StubCompletionOutput(token_ids=gen_a, cumulative_token_ids=gen_a, text="a", multimodal_output=acc_a)
            ],
        ),
        _StubRequestOutput(
            request_id="req-b",
            prompt_token_ids=[20, 21, 248100],
            outputs=[
                _StubCompletionOutput(token_ids=gen_b, cumulative_token_ids=gen_b, text="b", multimodal_output=acc_b)
            ],
        ),
    ]
    tts_a, tts_b = llm2tts(sources, prompt=[{}, {}])
    handoff_a = tts_a["model_intermediate_buffer"]
    handoff_b = tts_b["model_intermediate_buffer"]

    assert handoff_a["ids"]["tts"] == [31, 32, 33]
    assert torch.equal(
        unpack_handoff_tensor(handoff_a["hidden_states"]["tts"]),
        torch.tensor([[103.0, 103.1], [104.0, 104.1], [105.0, 105.1]], dtype=torch.float32),
    )
    assert handoff_b["ids"]["tts"] == [41, 42, 43, 44]
    assert torch.equal(
        unpack_handoff_tensor(handoff_b["hidden_states"]["tts"]),
        torch.tensor([[203.0, 203.1], [204.0, 204.1], [205.0, 205.1], [206.0, 206.1]], dtype=torch.float32),
    )
