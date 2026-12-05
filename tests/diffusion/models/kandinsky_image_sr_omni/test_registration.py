# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Registration of Kandinsky ImageSR in the diffusion, metadata, extras, LoRA and environment tables."""

import pytest

from vllm_omni.config.environment_variable_inventory import (
    ENVIRONMENT_VARIABLE_INVENTORY,
    EnvironmentVariableCategory,
)
from vllm_omni.diffusion.model_metadata import _DIFFUSION_MODEL_METADATA
from vllm_omni.diffusion.registry import (
    _DIFFUSION_MODELS,
    _DIFFUSION_POST_PROCESS_FUNCS,
    _DIFFUSION_PRE_PROCESS_FUNCS,
    _NO_CACHE_ACCELERATION,
    DiffusionModelRegistry,
)
from vllm_omni.entrypoints.openai.diffusion_request_utils import normalize_diffusion_request_args
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat
from vllm_omni.lora.capability import DIFFUSION_MERGED_LORA_REGISTRY, MergedLoRACapabilityStatus
from vllm_omni.model_extras import registry as extras_registry
from vllm_omni.model_extras.registry import get_extra_body_params, get_output_tensor_range

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

NAME = "KandinskyImageSRPipeline"


def test_registry_entries():
    assert _DIFFUSION_MODELS[NAME] == ("kandinsky_image_sr", "pipeline_kandinsky_image_sr", "KandinskyImageSRPipeline")
    assert NAME in _NO_CACHE_ACCELERATION
    assert _DIFFUSION_PRE_PROCESS_FUNCS[NAME] == "get_kandinsky_image_sr_pre_process_func"
    assert _DIFFUSION_POST_PROCESS_FUNCS[NAME] == "get_kandinsky_image_sr_post_process_func"


def test_metadata_extras_lora_env():
    meta = _DIFFUSION_MODEL_METADATA[NAME]
    assert (meta.final_output_type, meta.max_multimodal_image_inputs, meta.supports_multimodal_inputs) == (
        "image",
        1,
        True,
    )
    assert get_extra_body_params(NAME) == {"upscale_factor", "creativity", "one_step_t", "overlap", "n"}
    assert extras_registry.enforces_max_generated_image_size(NAME) is True
    assert extras_registry.enforces_max_generated_image_size("QwenImageEditPipeline") is False
    assert get_output_tensor_range(NAME) == "zero_to_one"
    assert DIFFUSION_MERGED_LORA_REGISTRY[NAME].status is not MergedLoRACapabilityStatus.SUPPORTED
    entry = ENVIRONMENT_VARIABLE_INVENTORY["VLLM_OMNI_KANDINSKY_IMAGE_SR_MAX_OUTPUT_PIXELS"]
    assert entry.category is EnvironmentVariableCategory.MODEL_SPECIFIC


def test_pipeline_class_resolves_lazily():
    from vllm_omni.diffusion.models.kandinsky_image_sr import KandinskyImageSRPipeline

    assert DiffusionModelRegistry._try_load_model_cls(NAME) is KandinskyImageSRPipeline


def test_chat_routes_n_to_extra_args():
    """The chat API keeps ``n`` out of the diffusion request unless the model declares it; ImageSR declares it, so
    ``n=2`` reaches the pre-process (and is rejected there) instead of being dropped. Declared fields also stay in
    the request args, which the chat API reads by name only (it never reads ``n`` there)."""
    extra_args, request_args = normalize_diffusion_request_args(
        explicit_root_args={"n": 2, "height": 400, "width": 600},
        serving_root_fields=OmniOpenAIServingChat._diffusion_serving_root_fields,
        registered_extra_fields=get_extra_body_params(NAME),
        root_field_aliases=OmniOpenAIServingChat._diffusion_root_field_aliases,
    )
    assert extra_args == {"n": 2}
    assert (request_args["height"], request_args["width"]) == (400, 600)
