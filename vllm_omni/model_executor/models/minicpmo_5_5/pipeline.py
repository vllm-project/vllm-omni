# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from collections.abc import Mapping
from dataclasses import replace

from vllm_omni.config.stage_config import (
    _DEPLOY_DIR,
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.config.yaml_util import load_yaml_config
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
from vllm_omni.model_executor.models.minicpmo_5_5 import TURN_TTS_STOP_IDS
from vllm_omni.platforms import current_omni_platform

MINICPMO55_ARCH = "MiniCPMO55OmniForConditionalGeneration"
MINICPMO55_VERIFIED_DRAFT_START_KEY = "_minicpmo55_verified_draft_start"


def _is_o55(config: object) -> bool:
    return getattr(config, "text_model_type", "") == "qwen3_5_moe_text"


def validate_minicpmo_5_5_thinker_engine_args(
    session_mode: str,
    engine_args: Mapping[str, object],
) -> None:
    spec_cfg = engine_args.get("speculative_config")
    method = spec_cfg.get("method") if isinstance(spec_cfg, Mapping) else getattr(spec_cfg, "method", None)
    if method != "dspark":
        return
    if session_mode != "turn":
        raise ValueError(
            "MiniCPM-o 5.5 DSpark speculative decoding supports session_mode='turn' only; "
            f"got session_mode={session_mode!r}."
        )
    if current_omni_platform.device_name != "cuda":
        raise ValueError(
            "MiniCPM-o 5.5 DSpark speculative decoding is supported on CUDA only; "
            f"got platform={current_omni_platform.device_name!r}."
        )


MINICPMO_5_5_THINKER_ONLY_PIPELINE = PipelineConfig(
    model_type="minicpmo_5_5_thinker_only",
    model_arch=MINICPMO55_ARCH,
    capabilities=MINICPMO_4_5_PIPELINE.capabilities,
    hf_config_predicate=_is_o55,
    duplex_plugin="vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin.MiniCPMO55DuplexPlugin",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            recompute_preemption="fail",
            model_stage="llm",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="latent",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            engine_args_validator=validate_minicpmo_5_5_thinker_engine_args,
            sampling_constraints={
                "detokenize": True,
                "ignore_eos": True,
                "stop_token_ids": [248102, 248114, 248116],
            },
        ),
    ),
)


MINICPMO_5_5_AUDIO_PIPELINE = replace(
    MINICPMO_5_5_THINKER_ONLY_PIPELINE,
    model_type="minicpmo_5_5_audio",
    default_deploy_config_name="minicpmo_5_5_audio.yaml",
    stages=(
        MINICPMO_5_5_THINKER_ONLY_PIPELINE.stages[0],
        replace(
            MINICPMO_4_5_PIPELINE.stages[1],
            model_arch=MINICPMO_4_5_PIPELINE.model_arch,
            custom_process_input_func="vllm_omni.model_executor.stage_input_processors.minicpmo_5_5.llm2tts",
            async_chunk_process_next_stage_input_func=(
                "vllm_omni.model_executor.stage_input_processors.minicpmo_5_5.tts2code2wav"
            ),
        ),
        replace(MINICPMO_4_5_PIPELINE.stages[2], model_arch="MiniCPMO55Code2Wav"),
    ),
)

MINICPMO_5_5_TURN_PIPELINE = replace(
    MINICPMO_5_5_AUDIO_PIPELINE,
    model_type="minicpmo_5_5_turn",
    default_deploy_config_name=None,
    duplex_plugin=None,
    chat_generate_hook=(
        "vllm_omni.model_executor.models.minicpmo_5_5.turn_verify.maybe_create_turn_greedy_verify_generator"
    ),
    stages=(
        replace(
            MINICPMO_5_5_AUDIO_PIPELINE.stages[0],
            sampling_constraints={"detokenize": True, "stop_token_ids": list(TURN_TTS_STOP_IDS)},
        ),
        replace(
            MINICPMO_5_5_AUDIO_PIPELINE.stages[1],
            async_chunk_process_next_stage_input_func=(
                MINICPMO_4_5_PIPELINE.stages[1].async_chunk_process_next_stage_input_func
            ),
        ),
        MINICPMO_5_5_AUDIO_PIPELINE.stages[2],
    ),
)

MINICPMO_5_5_TURN_THINKER_ONLY_PIPELINE = replace(
    MINICPMO_5_5_THINKER_ONLY_PIPELINE,
    model_type="minicpmo_5_5_turn_thinker_only",
    default_deploy_config_name=None,
    duplex_plugin=None,
    stages=(MINICPMO_5_5_TURN_PIPELINE.stages[0],),
)


def resolve_minicpmo_5_5_pipeline(hf_config: object | None) -> PipelineConfig | None:
    """Discover the same topology as an explicit launch of the default YAML."""
    if hf_config is not None and not _is_o55(hf_config):
        return None

    name = "minicpmo_5_5.yaml"
    selected = load_yaml_config(_DEPLOY_DIR / name).pipeline
    pipeline = {
        "minicpmo_5_5_audio": MINICPMO_5_5_AUDIO_PIPELINE,
        "minicpmo_5_5_turn": MINICPMO_5_5_TURN_PIPELINE,
        "minicpmo_5_5_turn_thinker_only": MINICPMO_5_5_TURN_THINKER_ONLY_PIPELINE,
        "minicpmo_5_5_thinker_only": MINICPMO_5_5_THINKER_ONLY_PIPELINE,
    }[selected]
    return replace(
        pipeline,
        hf_architectures=("MiniCPMO", "MiniCPMO5_5", MINICPMO55_ARCH),
        default_deploy_config_name=name,
    )
