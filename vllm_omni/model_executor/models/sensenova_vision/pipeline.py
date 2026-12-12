# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Vision-7B-MoT pipeline topologies.

Two-stage (default):
  Stage 0: Thinker — multimodal understanding + text generation (AR)
  Stage 1: DiT     — diffusion image generation

Both two-stage registrations transfer KV at completion. Image-only requests
use max_tokens=1; caption and thinking requests decode before diffusion.
The single-stage variant decodes locally in the diffusion pipeline.
"""

from dataclasses import replace

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

# Stage-0 CFG expansion is SenseNova-Vision-specific: the shared BAGEL
# expanders assume single-image img2img, while this model's recon3d formatter
# conditions on N views under multi_modal_data['img2img'] (vLLM's prompt-update
# matcher rejects a companion whose <|fim_middle|> count does not match the
# number of img2img items).  See vllm_omni/model_executor/models/sensenova_vision/cfg_expand.py.
_PROC = "vllm_omni.model_executor.models.sensenova_vision.cfg_expand"
_BAGEL_PROC = "vllm_omni.model_executor.stage_input_processors.bagel"
_SNV_PROMPT = "vllm_omni.model_executor.models.sensenova_vision.prompt_utils"

SENSENOVA_VISION_PIPELINE = PipelineConfig(
    model_type="sensenova_vision",
    default_deploy_config_name="sensenova_vision.yaml",
    model_arch="OmniSenseNovaVisionForConditionalGeneration",
    hf_architectures=(),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            model_arch="OmniSenseNovaVisionForConditionalGeneration",
            engine_output_type="text",
            prompt_expand_func=f"{_PROC}.expand_sensenova_cfg_prompts_think",
            omni_kv_config={"need_send_cache": True},
            sampling_constraints={"detokenize": True},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(0,),
            final_output=True,
            final_output_type="image",
            cfg_kv_collect_func=f"{_BAGEL_PROC}.collect_cfg_kv_caches",
            omni_kv_config={"need_recv_cache": True},
            # Lift the AR stage's decoded think text into the DiT request's
            # extra_args['text_output'] so _merge_mixed_task_text surfaces it
            # under the existing {image, text} contract (no new payload keys).
            custom_process_input_func=(f"{_SNV_PROMPT}.bridge_think_text_to_image"),
        ),
    ),
)

# Keep the legacy deployment name and its sampling defaults.
SENSENOVA_VISION_THINK_PIPELINE = replace(
    SENSENOVA_VISION_PIPELINE,
    model_type="sensenova_vision_think",
    default_deploy_config_name="sensenova_vision_think.yaml",
)

SENSENOVA_VISION_SINGLE_STAGE_PIPELINE = PipelineConfig(
    model_type="sensenova_vision_single_stage",
    default_deploy_config_name="sensenova_vision_single_stage.yaml",
    model_arch="SenseNovaVisionForConditionalGeneration",
    hf_architectures=(),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="image",
        ),
    ),
)
