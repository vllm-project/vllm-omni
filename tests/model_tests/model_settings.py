# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from tests.model_tests import model_builders
from tests.model_tests.config_types import (
    ModelAccs,
    ModelTasks,
    ModelTestOpts,
    ModelTypeMarker,
)
from tests.model_tests.model_builders.model_params import BAGEL_IMAGE_PARAMS, QWEN_OMNI_PARAMS, QWEN_TTS_PARAMS
from tests.model_tests.model_builders.model_prompts import format_qwen_omni_prompt, format_qwen_tts_prompt

# This object defines the (tiny) model configurations for common tests.
#
# TO ADD A NEW MODEL:
# Map the pipeline name (i.e., the name of the pipeline in _DIFFUSION_MODELS)
# to a ModelTestOpts and define the supported tasks. A base case with no
# accelerations is always run. Use extra_test_groups to define additional
# acceleration configurations to run a basic smoke test for (i.e., simple inference).
#
# The model will only be loaded once per test group, and will execute each of its
# supported tasks as a pytest subtest. The base case also runs additional checks
# that are independent of accelerations, e.g., for determinism and compatibility with
# multi-output, unless explicitly disabled in the test settings.
#
# TO RUN A SUBSET OF THE TESTS:
# These tests should be fast, but if you'd like to run a subset of the tests, you can do so
# with `-k`; the IDs of the tests are the name of the pipeline joined by +.
#
# Example:
# $ pytest test_common_offline.py -k test_pipeline_on_supported_tasks[Flux2KleinPipeline]
#   ^ Runs only the base (no accelerations) case for Flux2KleinPipeline
#
# $ pytest test_common_offline.py -k test_pipeline_on_supported_tasks[Flux2KleinPipeline
#   ^ Runs all test groups for Flux2KleinPipeline only
DIFFUSION_TEST_SETTINGS: dict[str, ModelTestOpts] = {
    "AnimaPipeline": ModelTestOpts(
        model=model_builders.real_anima_model,
        builder=model_builders.tiny_anima_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        checkpoint_filename=model_builders.CHECKPOINT_FILENAME,
    ),
    "Flux2KleinPipeline": ModelTestOpts(
        model="black-forest-labs/FLUX.2-klein-4B",
        builder=model_builders.tiny_flux2_klein_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE, ModelTasks.IMAGE_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.HSDP, ModelAccs.TEA_CACHE],
            [ModelAccs.SEQUENCE_PARALLEL, ModelAccs.CACHE_DIT, ModelAccs.LAYERWISE_OFFLOAD],
            [ModelAccs.CFG_PARALLEL, ModelAccs.TENSOR_PARALLEL, ModelAccs.CPU_OFFLOAD],
        ],
        # ROCm multi-GPU cold starts repeatedly straddle the default 600s
        # deadline while succeeding just beyond it. Keep a finite 50% margin.
        offline_init_timeout_s=900,
    ),
    "LTX2Pipeline": ModelTestOpts(
        model="Lightricks/LTX-2",
        builder=model_builders.tiny_ltx2_builder,
        supported_tasks=[ModelTasks.TEXT_TO_VIDEO, ModelTasks.IMAGE_TO_VIDEO],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.HSDP, ModelAccs.CACHE_DIT],
            [ModelAccs.SEQUENCE_PARALLEL, ModelAccs.CACHE_DIT, ModelAccs.LAYERWISE_OFFLOAD],
            [ModelAccs.CFG_PARALLEL, ModelAccs.TENSOR_PARALLEL, ModelAccs.CPU_OFFLOAD],
        ],
    ),
    "LTX2TextToAudioPipeline": ModelTestOpts(
        model="Lightricks/LTX-2",
        builder=model_builders.tiny_ltx2_audio_builder,
        supported_tasks=[ModelTasks.TEXT_TO_AUDIO],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        check_multi_output=False,
        check_determinism=False,
    ),
    "SanaVideoPipeline": ModelTestOpts(
        model="Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
        builder=model_builders.tiny_sana_video_builder,
        supported_tasks=[ModelTasks.TEXT_TO_VIDEO],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.TENSOR_PARALLEL],
            [ModelAccs.CFG_PARALLEL],
            [ModelAccs.TENSOR_PARALLEL, ModelAccs.CFG_PARALLEL],
            [ModelAccs.SEQUENCE_PARALLEL],
            [ModelAccs.SEQUENCE_PARALLEL, ModelAccs.CFG_PARALLEL],
            [ModelAccs.TENSOR_PARALLEL, ModelAccs.SEQUENCE_PARALLEL],
            [ModelAccs.CACHE_DIT],
            [ModelAccs.CPU_OFFLOAD],
            [ModelAccs.LAYERWISE_OFFLOAD],
            [ModelAccs.CACHE_DIT, ModelAccs.CPU_OFFLOAD],
            [ModelAccs.CACHE_DIT, ModelAccs.LAYERWISE_OFFLOAD],
        ],
        check_multi_output=False,
    ),
    "SanaImageToVideoPipeline": ModelTestOpts(
        model="Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
        builder=model_builders.tiny_sana_video_i2v_builder,
        supported_tasks=[ModelTasks.IMAGE_TO_VIDEO],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.CFG_PARALLEL],
            [ModelAccs.TENSOR_PARALLEL, ModelAccs.CFG_PARALLEL],
            [ModelAccs.SEQUENCE_PARALLEL],
            [ModelAccs.SEQUENCE_PARALLEL, ModelAccs.CFG_PARALLEL],
        ],
        check_i2v_t2v_divergence=False,
        check_multi_output=False,
    ),
    "WanPipeline": ModelTestOpts(
        model="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        builder=model_builders.tiny_wan_builder,
        supported_tasks=[ModelTasks.TEXT_TO_VIDEO],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.PIPELINE_PARALLEL],
            [ModelAccs.TENSOR_PARALLEL],
        ],
    ),
    "QwenImagePipeline": ModelTestOpts(
        model="Qwen/Qwen-Image",
        builder=model_builders.tiny_qwen_image_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
    ),
    "LongCatImagePipeline": ModelTestOpts(
        model="meituan-longcat/LongCat-Image",
        builder=model_builders.tiny_longcat_image_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.TEA_CACHE],
            [ModelAccs.SEQUENCE_PARALLEL, ModelAccs.CACHE_DIT, ModelAccs.LAYERWISE_OFFLOAD],
            [ModelAccs.CFG_PARALLEL, ModelAccs.TENSOR_PARALLEL, ModelAccs.CPU_OFFLOAD],
        ],
    ),
    "LongCatImageEditPipeline": ModelTestOpts(
        model="meituan-longcat/LongCat-Image-Edit",
        builder=model_builders.tiny_longcat_image_edit_builder,
        supported_tasks=[ModelTasks.IMAGE_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        offline_init_timeout_s=900,
        extra_test_groups=[
            [ModelAccs.TEA_CACHE],
            [ModelAccs.SEQUENCE_PARALLEL, ModelAccs.CACHE_DIT, ModelAccs.LAYERWISE_OFFLOAD],
            [ModelAccs.CFG_PARALLEL, ModelAccs.TENSOR_PARALLEL, ModelAccs.CPU_OFFLOAD],
        ],
    ),
    "FluxPipeline": ModelTestOpts(
        model="black-forest-labs/FLUX.1-schnell",
        builder=model_builders.tiny_flux_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
    ),
    "FluxKontextPipeline": ModelTestOpts(
        model="black-forest-labs/FLUX.1-Kontext-dev",
        builder=model_builders.tiny_flux_kontext_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE, ModelTasks.IMAGE_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.TENSOR_PARALLEL, ModelAccs.CPU_OFFLOAD],
            [ModelAccs.CFG_PARALLEL, ModelAccs.CPU_OFFLOAD],
            [ModelAccs.TENSOR_PARALLEL, ModelAccs.CPU_OFFLOAD, ModelAccs.CACHE_DIT],
        ],
    ),
    "Flux2Pipeline": ModelTestOpts(
        model="black-forest-labs/FLUX.2-dev",
        builder=model_builders.tiny_flux2_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.CACHE_DIT, ModelAccs.LAYERWISE_OFFLOAD],
            [ModelAccs.CFG_PARALLEL, ModelAccs.SEQUENCE_PARALLEL, ModelAccs.CPU_OFFLOAD],
            [ModelAccs.TENSOR_PARALLEL, ModelAccs.VAE_PATCH_PARALLEL],
        ],
    ),
    "QwenImageEditPipeline": ModelTestOpts(
        model="Qwen/Qwen-Image-Edit",
        builder=model_builders.tiny_qwen_image_edit_builder,
        supported_tasks=[ModelTasks.IMAGE_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
    ),
    "QwenImageEditPlusPipeline": ModelTestOpts(
        model="Qwen/Qwen-Image-Edit-2511",
        builder=model_builders.tiny_qwen_image_edit_plus_builder,
        supported_tasks=[ModelTasks.IMAGE_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
    ),
    "StableDiffusion3Pipeline": ModelTestOpts(
        model="stabilityai/stable-diffusion-3.5-medium",
        builder=model_builders.tiny_sd3_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[
            [ModelAccs.CACHE_DIT, ModelAccs.LAYERWISE_OFFLOAD],
            [ModelAccs.CFG_PARALLEL, ModelAccs.TENSOR_PARALLEL, ModelAccs.CPU_OFFLOAD],
        ],
    ),
    "Krea2Pipeline": ModelTestOpts(
        model="krea/Krea-2-Turbo",
        builder=model_builders.tiny_krea2_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
    ),
    "StableDiffusionXLPipeline": ModelTestOpts(
        model="stabilityai/stable-diffusion-xl-base-1.0",
        builder=model_builders.tiny_sdxl_builder,
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        model_type_marker=ModelTypeMarker.DIFFUSION,
        extra_test_groups=[[ModelAccs.CPU_OFFLOAD]],
    ),
}

OMNI_MODEL_SETTINGS: dict[str, ModelTestOpts] = {
    "bagel": ModelTestOpts(
        model="ByteDance-Seed/BAGEL-7B-MoT",
        builder=model_builders.tiny_bagel_builder,
        sampling_params={ModelTasks.TEXT_TO_IMAGE: BAGEL_IMAGE_PARAMS},
        supported_tasks=[ModelTasks.TEXT_TO_IMAGE],
        check_determinism=False,
        check_multi_output=False,
        model_type_marker=ModelTypeMarker.DIFFUSION,
    ),
    "qwen3_omni_thinker": ModelTestOpts(
        model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        builder=model_builders.tiny_qwen3_omni_thinker_builder,
        prompt_formatter=format_qwen_omni_prompt,
        supported_tasks=[ModelTasks.TEXT_TO_TEXT],
        check_determinism=False,
        check_multi_output=False,
        model_type_marker=ModelTypeMarker.OMNI,
    ),
    "qwen3_omni_moe": ModelTestOpts(
        model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        builder=model_builders.tiny_qwen3_omni_builder,
        prompt_formatter=format_qwen_omni_prompt,
        sampling_params={ModelTasks.TEXT_TO_TEXT: QWEN_OMNI_PARAMS, ModelTasks.TEXT_TO_AUDIO: QWEN_OMNI_PARAMS},
        supported_tasks=[ModelTasks.TEXT_TO_TEXT, ModelTasks.TEXT_TO_AUDIO],
        check_determinism=False,
        check_multi_output=False,
        model_type_marker=ModelTypeMarker.OMNI,
    ),
    "qwen3_tts": ModelTestOpts(
        model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        builder=model_builders.tiny_qwen3_tts_builder,
        prompt_formatter=format_qwen_tts_prompt,
        sampling_params={ModelTasks.TEXT_TO_AUDIO: QWEN_TTS_PARAMS},
        supported_tasks=[ModelTasks.TEXT_TO_AUDIO],
        check_determinism=False,
        check_multi_output=False,
        model_type_marker=ModelTypeMarker.TTS,
    ),
}

# TODO: This is probably silly, as practically these are always disjoint,
# But it's more convenient to compare against existing registries for now.
MODEL_TEST_SETTINGS = {**DIFFUSION_TEST_SETTINGS, **OMNI_MODEL_SETTINGS}
