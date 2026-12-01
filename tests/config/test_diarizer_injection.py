# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

import vllm_omni.config.pipeline_registry  # noqa: F401  (populate registry)
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES as _PIPELINE_REGISTRY
from vllm_omni.config.stage_config import DeployConfig, StageExecutionType
from vllm_omni.config.transcription import transcription_diarizer_config
from vllm_omni.model_executor.stage_input_processors.diarizer import DIARIZATION_MODALITY
from vllm_omni.utils.diarizer import DIARIZER_ARCHITECTURE, inject_diarizer_stage
from vllm_omni.utils.forced_aligner import inject_forced_aligner_stage

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ALIGNER = {"forced_aligner": "/models/Qwen3-ForcedAligner-0.6B"}
DIARIZER = {"diarizer": "/models/pyannote-diarization-3.1", "diarizer_device": "1"}


def _asr_with_aligner():
    return inject_forced_aligner_stage(_PIPELINE_REGISTRY["qwen3_asr"], DeployConfig(), ALIGNER)


def test_inject_appends_diarizer_after_the_asr_aligner():
    pipeline, deploy = _asr_with_aligner()

    extended, extended_deploy = inject_diarizer_stage(pipeline, deploy, DIARIZER)

    assert len(pipeline.stages) == 2 and len(deploy.stages) == 1
    diarizer = extended.stages[2]
    assert diarizer.execution_type == StageExecutionType.LLM_GENERATION
    assert diarizer.input_sources == (1,)
    assert diarizer.final_output is True
    assert diarizer.final_output_type == DIARIZATION_MODALITY
    assert diarizer.model_arch == DIARIZER_ARCHITECTURE
    assert diarizer.custom_process_input_func.endswith("diarizer.aligner2diarizer")
    stage_deploy = extended_deploy.stages[-1]
    assert stage_deploy.devices == "1"
    assert stage_deploy.engine_extras["model"] == "/models/pyannote-diarization-3.1"
    assert stage_deploy.engine_extras["dtype"] == "float32"


def test_inject_is_a_no_op_without_diarizer():
    pipeline, deploy = _asr_with_aligner()

    assert inject_diarizer_stage(pipeline, deploy, {}) == (pipeline, deploy)


@pytest.mark.parametrize("model_type", ["qwen3_asr", "qwen3_tts"])
def test_diarizer_requires_an_asr_aligner(model_type):
    pipeline = _PIPELINE_REGISTRY[model_type]
    deploy = DeployConfig()
    if model_type == "qwen3_tts":
        pipeline, deploy = inject_forced_aligner_stage(pipeline, deploy, ALIGNER)

    with pytest.raises(ValueError, match="--forced-aligner"):
        inject_diarizer_stage(pipeline, deploy, DIARIZER)


def test_registry_resolution_injects_aligner_then_diarizer():
    from vllm_omni.config.config_factory import StageConfigFactory

    resolution = StageConfigFactory._resolve_legacy_from_registry(
        _PIPELINE_REGISTRY["qwen3_asr"],
        {"model": "/models/Qwen3-ASR-1.7B", **ALIGNER, **DIARIZER},
        user_deploy_config=DeployConfig(async_chunk=False),
    )

    stages = [stage.to_omegaconf() for stage in resolution.stage_configs]
    assert [stage.custom_process_input_func for stage in stages[1:]] == [
        "vllm_omni.model_executor.stage_input_processors.forced_aligner.asr2aligner",
        "vllm_omni.model_executor.stage_input_processors.diarizer.aligner2diarizer",
    ]
    assert stages[2].engine_args.model == "/models/pyannote-diarization-3.1"
    assert stages[2].engine_args.skip_tokenizer_init is True
    assert stages[2].engine_args.dtype == "float32"
    assert stages[2].runtime.devices == "1"


def _capability_inputs(diarizer_type=DIARIZATION_MODALITY):
    pipeline, deploy = inject_diarizer_stage(*_asr_with_aligner(), DIARIZER)
    stages = list(pipeline.stages)
    metadata = [SimpleNamespace(final_output=s.final_output, final_output_type=s.final_output_type) for s in stages]
    metadata[2].final_output_type = diarizer_type
    hf_config = SimpleNamespace(window_seconds=10.0)
    vllm_configs = [None, None, SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))]
    return stages, metadata, vllm_configs, hf_config


def test_transcription_diarizer_config_finds_the_diarizer_stage():
    stages, metadata, vllm_configs, hf_config = _capability_inputs()

    assert transcription_diarizer_config(stages, metadata, vllm_configs) is hf_config


def test_transcription_diarizer_config_is_none_without_a_diarization_output():
    stages, metadata, vllm_configs, _ = _capability_inputs(diarizer_type="audio")

    assert transcription_diarizer_config(stages, metadata, vllm_configs) is None
