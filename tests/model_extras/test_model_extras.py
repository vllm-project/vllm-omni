# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import sys
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from pytest_mock import MockerFixture

from vllm_omni.diffusion.utils.param_utils import apply_declared_extra_args
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_extras import (
    build_image_to_image_prompt,
    build_image_to_video_prompt,
    build_robot_observations,
    build_text_to_image_prompt,
    build_x_to_text_prompt,
    get_extra_body_params,
    get_extra_output_params,
    get_output_tensor_range,
    get_worker_extension_class,
    get_x_to_text_model_family,
    process_robot_actions,
    should_init_extra_args_for_non_diffusion_stages,
    should_preserve_reference_image_size,
)


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"model_type": "bagel"}, "bagel"),
        ({"architectures": ["HunyuanImage3ForConditionalGeneration"]}, "hunyuan_image3"),
        ({"model_type": "mammothmoda2"}, "mammoth_moda2"),
        ({"model_type": "qwen2_vl"}, "generic"),
    ],
)
def test_x_to_text_model_family(monkeypatch: pytest.MonkeyPatch, config: dict[str, object], expected: str) -> None:
    monkeypatch.setattr("vllm.transformers_utils.config.get_hf_file_to_dict", lambda *args: config)
    assert get_x_to_text_model_family("unused") == expected


@pytest.mark.core_model
@pytest.mark.cpu
def test_bagel_x_to_text_prompt_builder() -> None:
    prompt, stop_token_ids = build_x_to_text_prompt("bagel", "unused", "Describe it.", has_image=True)
    assert prompt == {
        "prompt": "<|image_pad|><|im_start|>Describe it.<|im_end|><|im_start|>",
        "modalities": ["text"],
    }
    assert stop_token_ids is None


@pytest.mark.core_model
@pytest.mark.cpu
def test_mammoth_x_to_text_prompt_builder() -> None:
    prompt, stop_token_ids = build_x_to_text_prompt("mammoth_moda2", "unused", "Hello.", has_image=False)
    assert prompt == {
        "prompt": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nHello.<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        "modalities": ["text"],
        "additional_information": {"omni_task": ["chat"]},
    }
    assert stop_token_ids is None


@pytest.mark.core_model
@pytest.mark.cpu
def test_generic_x_to_text_prompt_builder() -> None:
    assert build_x_to_text_prompt("generic", "unused", "Hello.", has_image=False) == (
        {"prompt": "Hello.", "modalities": ["text"]},
        None,
    )


@pytest.mark.core_model
@pytest.mark.cpu
def test_bagel_extra_registry_declares_request_and_response_params() -> None:
    assert get_extra_body_params("BagelPipeline") == frozenset(
        {
            "cfg_text_scale",
            "cfg_img_scale",
            "cfg_interval",
            "cfg_renorm_type",
            "cfg_renorm_min",
            "negative_prompt",
            "think",
            "max_think_tokens",
            "do_sample",
            "text_temperature",
            "timestep_shift",
        }
    )
    assert get_extra_output_params("BagelPipeline") == frozenset({"text_output", "think_text"})
    assert should_init_extra_args_for_non_diffusion_stages("BagelPipeline") is True


@pytest.mark.core_model
@pytest.mark.cpu
def test_sensenova_extra_registry_declares_request_and_response_params() -> None:
    assert get_extra_body_params("SenseNovaU1Pipeline") == frozenset(
        {
            "think",
            "cfg_scale",
            "cfg_norm",
            "timestep_shift",
            "t_eps",
            "img_cfg_scale",
            "max_tokens",
        }
    )
    assert get_extra_output_params("SenseNovaU1Pipeline") == frozenset({"think_text"})
    assert should_init_extra_args_for_non_diffusion_stages("SenseNovaU1Pipeline") is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_lingbot_extra_registry_declares_request_params() -> None:
    assert get_extra_body_params("LingBotVideoPipeline") == frozenset(
        {
            "batch_cfg",
            "duration",
            "flow_shift",
            "negative_prompt",
            "null_cond_clone_zero",
            "offload_vae_during_denoise",
            "output_type",
            "refiner_sigma_tail_steps",
            "resolution",
            "ratio",
            "shift",
            "t_thresh",
        }
    )
    assert get_extra_output_params("LingBotVideoPipeline") == frozenset()
    assert get_output_tensor_range("LingBotVideoPipeline") == "zero_to_one"
    assert get_output_tensor_range("WanPipeline") == "negative_one_to_one"
    assert should_init_extra_args_for_non_diffusion_stages("LingBotVideoPipeline") is False


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("pipeline_name", ["Cosmos3OmniDiffusersPipeline", "Cosmos3OmniPipeline"])
def test_cosmos3_extra_registry_declares_request_and_response_params(pipeline_name: str) -> None:
    assert get_extra_body_params(pipeline_name) == frozenset(
        {
            "flow_shift",
            "max_sequence_length",
            "use_resolution_template",
            "use_duration_template",
            "negative_metadata_mode",
            "use_system_prompt",
            "system_prompt",
            "negative_prompt",
            "guardrails",
            "condition_frame_indexes_vision",
            "condition_video_keep",
            "generate_sound",
            "sound_gen",
            "sound_duration",
            "audio_duration",
            "action_mode",
            "action",
            "domain_name",
            "domain_id",
            "raw_action_dim",
            "action_chunk_size",
            "action_space",
            "action_fps",
            "image_height",
            "image_width",
            "history_length",
            "conditioning_fps",
            "resolution",
            "image_size",
            "use_state",
            "format_prompt_as_json",
            "observation",
            "robot_obs",
            "deterministic_seed",
            "session_id",
        }
    )
    assert get_extra_output_params(pipeline_name) == frozenset(
        {
            "action",
            "raw_action_dim",
            "domain_id",
            "action_mode",
        }
    )
    assert should_init_extra_args_for_non_diffusion_stages(pipeline_name) is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_magi2_extra_registry_is_preview_only() -> None:
    assert get_extra_body_params("Magi2Pipeline") == frozenset(
        {
            "seconds",
            "resolution",
            "image_path",
            "output_width",
            "output_height",
            "deterministic",
        }
    )
    assert get_extra_output_params("Magi2Pipeline") == frozenset()
    assert should_init_extra_args_for_non_diffusion_stages("Magi2Pipeline") is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_ltx_extra_registry_declares_official_guidance_params() -> None:
    expected = frozenset(
        {
            "video_cfg_scale",
            "audio_cfg_scale",
            "video_cfg_guidance_scale",
            "audio_cfg_guidance_scale",
            "video_stg_scale",
            "audio_stg_scale",
            "video_stg_guidance_scale",
            "audio_stg_guidance_scale",
            "video_modality_scale",
            "audio_modality_scale",
            "a2v_guidance_scale",
            "v2a_guidance_scale",
            "video_rescale_scale",
            "audio_rescale_scale",
            "video_stg_blocks",
            "audio_stg_blocks",
            "sigmas",
            "stage_1_sigmas",
            "stage_2_sigmas",
            "image_crf",
        }
    )

    for pipeline_name in (
        "LTX2Pipeline",
        "LTX2TwoStagePipeline",
        "LTX2DistilledOneStagePipeline",
        "LTX2DistilledTwoStagePipeline",
        "LTX2DistilledPipeline",
    ):
        assert get_extra_body_params(pipeline_name) == expected
        assert get_extra_output_params(pipeline_name) == frozenset()


@pytest.mark.core_model
@pytest.mark.cpu
def test_ltx_t2a_extra_registry_omits_inapplicable_modality_scale() -> None:
    params = get_extra_body_params("LTX2TextToAudioPipeline")

    assert "audio_modality_scale" not in params
    assert "audio_cfg_scale" in params


@pytest.mark.parametrize(
    ("model_version", "expected"),
    [("2", False), ("2.3", False), ("2.5", True)],
)
def test_ltx_reference_image_size_policy(tmp_path, model_version: str, expected: bool) -> None:
    (tmp_path / "model_index.json").write_text(
        '{"_class_name": "LTX2Pipeline", "model_version": "' + model_version + '"}'
    )

    assert (
        should_preserve_reference_image_size(
            None,
            model=str(tmp_path),
        )
        is expected
    )


def test_reference_image_size_policy_threads_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_policy(*, model, revision=None):
        captured.update(model=model, revision=revision)
        return True

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.ltx2.ltx2_components.preserves_reference_image_size",
        fake_policy,
    )

    assert should_preserve_reference_image_size(
        "LTX2Pipeline",
        model="org/model",
        revision="pinned-revision",
    )
    assert captured == {"model": "org/model", "revision": "pinned-revision"}


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("model_class_name", "preserves"),
    [
        ("Cosmos3OmniDiffusersPipeline", True),
        ("Cosmos3OmniPipeline", True),
        # Sim-Bimanual uses the requested output geometry as given.
        ("Cosmos3NanoSimBimanualPipeline", False),
    ],
)
def test_cosmos3_reference_image_size_policy(model_class_name: str, preserves: bool) -> None:
    assert should_preserve_reference_image_size(model_class_name, model="nvidia/Cosmos3-Nano") is preserves


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("model_class_name", ["MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline"])
def test_minimax_h3_preserves_reference_image_size(model_class_name: str) -> None:
    assert should_preserve_reference_image_size(
        model_class_name,
        model="MiniMaxAI/MiniMax-H3",
    )


@pytest.mark.core_model
@pytest.mark.cpu
def test_ming_flash_omni_extra_registry_declares_request_and_response_params() -> None:
    assert get_extra_body_params("MingImagePipeline") == frozenset(
        {
            "height",
            "width",
            "steps",
            "cfg",
            "seed",
            "byte5_text",
            "negative_prompt",
        }
    )
    assert get_extra_output_params("MingImagePipeline") == frozenset()
    assert should_init_extra_args_for_non_diffusion_stages("MingImagePipeline") is True


@pytest.mark.core_model
@pytest.mark.cpu
def test_ming_flash_omni_declared_extra_args_route_into_sampling_params() -> None:
    params = OmniDiffusionSamplingParams()
    declared = get_extra_body_params("MingImagePipeline")
    apply_declared_extra_args(
        params,
        declared,
        {
            "steps": 6,
            "cfg": 1.5,
            "byte5_text": ["理解与生成统一"],
            "negative_prompt": "ugly, blurry",
            "unknown": "ignored",
        },
    )
    assert params.extra_args == {
        "steps": 6,
        "cfg": 1.5,
        "byte5_text": ["理解与生成统一"],
        "negative_prompt": "ugly, blurry",
    }


@pytest.mark.core_model
@pytest.mark.cpu
def test_ming_flash_omni_text_to_image_prompt_builder() -> None:
    assert build_text_to_image_prompt(
        "MingImagePipeline",
        {
            "prompt": "Please draw a cute cat.",
            "modalities": ["image"],
            "negative_prompt": "ugly, blurry",
        },
        height=512,
        width=768,
    ) == {
        "prompt": "Please draw a cute cat.",
        "modalities": ["image"],
        "mm_processor_kwargs": {
            "modalities": ["image"],
            "target_h": 512,
            "target_w": 768,
        },
        "negative_prompt": "ugly, blurry",
    }
    # target_h/w are omitted when height/width are not supplied so the
    # pipeline's 1024x1024 default still applies.
    assert build_text_to_image_prompt(
        "MingImagePipeline",
        {"prompt": "Draw a poster.", "modalities": ["image"]},
    ) == {
        "prompt": "Draw a poster.",
        "modalities": ["image"],
        "mm_processor_kwargs": {"modalities": ["image"]},
    }


@pytest.mark.core_model
@pytest.mark.cpu
def test_ming_flash_omni_image_to_image_prompt_builder() -> None:
    dummy_image = Image.new("RGB", (64, 64))
    result = build_image_to_image_prompt(
        "MingImagePipeline",
        prompt="Change the background to a sandy beach at sunset.",
        negative_prompt=None,
        input_image=dummy_image,
        height=256,
        width=256,
    )
    assert result["modalities"] == ["img2img"]
    assert result["multi_modal_data"]["img2img"] is dummy_image
    assert result["mm_processor_kwargs"] == {
        "modalities": ["img2img"],
        "target_h": 256,
        "target_w": 256,
    }
    assert "negative_prompt" not in result


@pytest.mark.core_model
@pytest.mark.cpu
def test_helios_extra_registry_declares_request_and_response_params() -> None:
    expected_body = frozenset(
        {
            "is_enable_stage2",
            "pyramid_num_stages",
            "pyramid_num_inference_steps_list",
            "is_amplify_first_chunk",
            "is_skip_first_chunk",
            "use_cfg_zero_star",
            "use_zero_init",
            "zero_steps",
            "image",
            "video",
            "add_noise_to_image_latents",
            "image_noise_sigma_min",
            "image_noise_sigma_max",
            "add_noise_to_video_latents",
            "video_noise_sigma_min",
            "video_noise_sigma_max",
        }
    )
    # Both the base and pyramid class names resolve to the same declaration.
    for cls in ("HeliosPipeline", "HeliosPyramidPipeline"):
        assert get_extra_body_params(cls) == expected_body
        assert get_extra_output_params(cls) == frozenset()
        assert should_init_extra_args_for_non_diffusion_stages(cls) is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_vace_extra_registry_has_no_pipeline_params() -> None:
    assert get_extra_body_params("WanVACEPipeline") == frozenset()
    assert get_extra_output_params("WanVACEPipeline") == frozenset()
    assert should_init_extra_args_for_non_diffusion_stages("WanVACEPipeline") is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_unknown_pipeline_has_empty_extra_registry() -> None:
    assert get_extra_body_params("UnknownPipeline") == frozenset()
    assert get_extra_output_params("UnknownPipeline") == frozenset()
    assert (
        should_preserve_reference_image_size(
            "UnknownPipeline",
            model="org/model",
        )
        is False
    )
    assert get_worker_extension_class("UnknownPipeline") is None
    assert should_init_extra_args_for_non_diffusion_stages("UnknownPipeline") is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_flux3_extra_registry_declares_contract() -> None:
    assert get_extra_body_params("Flux3Pipeline") == frozenset({"flow_shift"})
    assert get_extra_output_params("Flux3Pipeline") == frozenset()
    assert should_preserve_reference_image_size("Flux3Pipeline", model="org/flux3") is True
    assert should_init_extra_args_for_non_diffusion_stages("Flux3Pipeline") is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_process_robot_actions_unknown_pipeline_raises() -> None:
    with pytest.raises(NotImplementedError, match="action_output_processor"):
        process_robot_actions("UnknownPipeline", object())


@pytest.mark.core_model
@pytest.mark.cpu
def test_bagel_text_to_image_prompt_builder() -> None:
    assert build_text_to_image_prompt(
        "BagelPipeline",
        {
            "prompt": "a cat",
            "modalities": ["image"],
            "negative_prompt": "blurry",
        },
        height=512,
        width=768,
    ) == {
        "prompt": "<|im_start|>a cat<|im_end|>",
        "modalities": ["image"],
        "mm_processor_kwargs": {
            "target_h": 512,
            "target_w": 768,
            "modalities": ["image"],
        },
        "negative_prompt": "blurry",
    }


@pytest.mark.core_model
@pytest.mark.cpu
def test_bagel_image_to_image_prompt_builder() -> None:
    dummy_image = Image.new("RGB", (64, 64))
    result = build_image_to_image_prompt(
        "BagelPipeline",
        prompt="paint it",
        negative_prompt="ugly",
        input_image=dummy_image,
        height=256,
        width=256,
    )
    assert result["prompt"] == "<|fim_middle|><|im_start|>paint it<|im_end|>"
    assert result["modalities"] == ["img2img"]
    assert result["multi_modal_data"]["img2img"] is dummy_image
    assert result["mm_processor_kwargs"]["target_h"] == 256
    assert result["mm_processor_kwargs"]["target_w"] == 256
    assert result["negative_prompt"] == "ugly"


@pytest.mark.core_model
@pytest.mark.cpu
def test_qwen_image_21_extra_registry_declares_sigmas() -> None:
    assert get_extra_body_params("QwenImage21Pipeline") == frozenset({"sigmas"})
    assert get_extra_output_params("QwenImage21Pipeline") == frozenset()
    assert should_init_extra_args_for_non_diffusion_stages("QwenImage21Pipeline") is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_qwen_image_21_image_to_image_prompt_builder() -> None:
    dummy_image = Image.new("RGBA", (64, 64))
    result = build_image_to_image_prompt(
        "QwenImage21Pipeline",
        prompt="make it dance",
        negative_prompt="blurry",
        input_image=dummy_image,
        height=1024,
        width=768,
    )
    assert result == {
        "prompt": "make it dance",
        "multi_modal_data": {"image": dummy_image},
        "height": 1024,
        "width": 768,
        "negative_prompt": "blurry",
    }


@pytest.mark.core_model
@pytest.mark.cpu
def test_unknown_pipeline_preserves_canonical_text_to_image_prompt() -> None:
    canonical_prompt = {"prompt": "a cat", "modalities": ["image"]}
    assert (
        build_text_to_image_prompt(
            "UnknownPipeline",
            canonical_prompt,
            height=512,
            width=512,
        )
        is canonical_prompt
    )


@pytest.mark.core_model
@pytest.mark.cpu
def test_unknown_pipeline_uses_default_image_to_image_prompt() -> None:
    dummy_image = Image.new("RGB", (64, 64))
    result = build_image_to_image_prompt(
        "UnknownPipeline",
        prompt="edit",
        negative_prompt=None,
        input_image=dummy_image,
    )
    assert result == {
        "prompt": "edit",
        "multi_modal_data": {"image": dummy_image},
    }


def _build_vace_prompt(media_inputs: dict[str, Any], *, num_frames: int = 5) -> dict:
    return build_image_to_video_prompt(
        "WanVACEPipeline",
        {
            "prompt": "a bird flying",
            "modalities": ["video"],
            "multi_modal_data": media_inputs,
        },
        height=16,
        width=320,
        num_frames=num_frames,
    )


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    "media_inputs",
    [
        {"image": Image.new("RGB", (320, 16), "red")},
        {"last_image": Image.new("RGB", (320, 16), "blue")},
        {
            "image": Image.new("RGB", (320, 16), "red"),
            "last_image": Image.new("RGB", (320, 16), "blue"),
        },
        {"image": Image.new("RGB", (320, 16), "red"), "mask": Image.new("L", (320, 16), 0)},
        {"reference_images": [Image.new("RGB", (64, 64), "red")]},
    ],
    ids=["i2v", "v2lf", "flf2v", "inpaint", "r2v"],
)
def test_vace_image_to_video_prompt_builder(media_inputs: dict[str, Any]) -> None:
    result = _build_vace_prompt(media_inputs)
    mmd = result["multi_modal_data"]
    if "reference_images" in mmd:
        assert mmd["reference_images"] is media_inputs["reference_images"]
    else:
        assert len(mmd["video"]) == len(mmd["mask"]) == 5


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("media_inputs", "message"),
    [
        ({}, "requires a conditioning media input"),
        ({"mask": Image.new("L", (320, 16))}, "mask input requires an image"),
        ({"control_image": Image.new("RGB", (320, 16))}, "Unsupported VACE media input"),
    ],
)
def test_vace_rejects_invalid_media_combinations(media_inputs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _build_vace_prompt(media_inputs)


@pytest.mark.core_model
@pytest.mark.cpu
def test_declared_extra_args_apply_to_existing_sampling_params() -> None:
    params = OmniDiffusionSamplingParams(extra_args={"existing": 1})

    declared_extra_params: frozenset[str] = frozenset({"cfg_text_scale", "think"})
    apply_declared_extra_args(
        params,
        declared_extra_params,
        {
            "cfg_text_scale": 4.0,
            "think": False,
            "unknown": "ignored",
        },
    )

    assert params.extra_args == {
        "existing": 1,
        "cfg_text_scale": 4.0,
        "think": False,
    }


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_extra_registry_declares_request_and_response_params() -> None:
    assert get_extra_body_params("HunyuanImage3Pipeline") == frozenset(
        {
            "bot_task",
            "use_system_prompt",
            "system_prompt",
            "negative_prompt",
        }
    )
    assert get_extra_output_params("HunyuanImage3Pipeline") == frozenset()
    assert should_init_extra_args_for_non_diffusion_stages("HunyuanImage3Pipeline") is True


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_extra_registry_matches_runtime_model_class_name() -> None:
    # od_config.model_class_name resolves to "HunyuanImage3ForCausalMM" at
    # runtime; "HunyuanImage3Pipeline" is kept only as a compatibility alias.
    assert get_extra_body_params("HunyuanImage3ForCausalMM") == get_extra_body_params("HunyuanImage3Pipeline")
    assert get_extra_output_params("HunyuanImage3ForCausalMM") == get_extra_output_params("HunyuanImage3Pipeline")
    assert should_init_extra_args_for_non_diffusion_stages(
        "HunyuanImage3ForCausalMM"
    ) == should_init_extra_args_for_non_diffusion_stages("HunyuanImage3Pipeline")


class _FakeHunyuanTokenizer:
    """Minimal tokenizer with distinct ids so AR token assertions are unambiguous."""

    SPECIAL = {
        "<|startoftext|>": 1,
        "<img>": 2,
        "<think>": 3,
        "<recaption>": 4,
    }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.SPECIAL.get(tok, 0)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Offset well above the special-id range to avoid collisions.
        return [500 + len(text)]


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_ar_input_builder_registered() -> None:
    from vllm_omni.model_extras import get_ar_input_builder

    builder = get_ar_input_builder("HunyuanImage3Pipeline")
    assert builder is not None
    assert get_ar_input_builder("HunyuanImage3ForCausalMM") is builder
    # Models without the hook return None.
    assert get_ar_input_builder("WanVACEPipeline") is None
    assert get_ar_input_builder(None) is None


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_ar_tokenizer_validator_registered() -> None:
    from vllm_omni.model_extras import get_ar_tokenizer_validator

    validator = get_ar_tokenizer_validator("HunyuanImage3Pipeline")
    assert validator is not None
    assert get_ar_tokenizer_validator("HunyuanImage3ForCausalMM") is validator
    # Models without the hook return None.
    assert get_ar_tokenizer_validator("WanVACEPipeline") is None
    assert get_ar_tokenizer_validator(None) is None


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_build_ar_stage_inputs_t2i_string_fallback() -> None:
    from vllm_omni.model_extras.hunyuan_image3 import build_ar_stage_inputs

    ar = build_ar_stage_inputs(
        prompt="a red panda",
        tokenizer=None,
        extra_body={"bot_task": "recaption"},
        num_images=0,
        height=1024,
        width=1024,
    )
    # No tokenizer -> string prompt form; image modality; recaption + explicit
    # size stops at </recaption> only.
    assert ar.prompt_token_ids is None
    assert ar.prompt and "a red panda" in ar.prompt
    assert ar.modalities == ["image"]
    assert ar.use_system_prompt
    assert len(ar.stop_token_ids) == 1
    # stop_token_ids belong to stage 0 (HunyuanImage3's single AR stage) --
    # declared explicitly, not inferred by the caller from stage type.
    assert ar.stage_indices == [0]


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_build_ar_stage_inputs_t2i_tokenizer_parity() -> None:
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import build_prompt_tokens
    from vllm_omni.model_extras.hunyuan_image3 import build_ar_stage_inputs

    ar = build_ar_stage_inputs(
        prompt="a red panda",
        tokenizer=_FakeHunyuanTokenizer(),
        extra_body={"bot_task": "think"},
        num_images=0,
    )
    expected = build_prompt_tokens("a red panda", _FakeHunyuanTokenizer(), task="t2i", bot_task="think")
    assert ar.prompt is None
    assert ar.prompt_token_ids == expected.token_ids
    assert ar.modalities == ["image"]


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_build_ar_stage_inputs_it2i_inserts_image_placeholders() -> None:
    from vllm_omni.model_extras.hunyuan_image3 import build_ar_stage_inputs

    ar = build_ar_stage_inputs(
        prompt="edit it",
        tokenizer=_FakeHunyuanTokenizer(),
        extra_body={},
        num_images=2,
    )
    # Two reference images -> two <img> placeholder ids (2) in the AR prefill.
    assert ar.prompt_token_ids is not None
    assert ar.prompt_token_ids.count(_FakeHunyuanTokenizer.SPECIAL["<img>"]) == 2


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_build_ar_stage_inputs_comprehension_text_output() -> None:
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import (
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS,
    )
    from vllm_omni.model_extras.hunyuan_image3 import build_ar_stage_inputs

    # t2t (no image, text output) -> text modality, stop on <answer>.
    ar_t2t = build_ar_stage_inputs("hi", tokenizer=None, extra_body={}, num_images=0, text_output=True)
    assert ar_t2t.modalities == ["text"]
    assert ar_t2t.stop_token_ids == [HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["<answer>"]]

    # i2t (image, text output) -> single <img> placeholder in the prefill.
    ar_i2t = build_ar_stage_inputs(
        "describe", tokenizer=_FakeHunyuanTokenizer(), extra_body={}, num_images=1, text_output=True
    )
    assert ar_i2t.modalities == ["text"]
    assert ar_i2t.prompt_token_ids.count(_FakeHunyuanTokenizer.SPECIAL["<img>"]) == 1


class _RealIdHunyuanTokenizer:
    """Mirrors HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS exactly, so validate_ar_tokenizer
    accepts it -- unlike _FakeHunyuanTokenizer above, whose ids are deliberately
    wrong to exercise the drift-detection failure path."""

    unk_token_id = -1

    def convert_tokens_to_ids(self, tok: str) -> int:
        from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import (
            HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS,
        )

        return HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [900 + len(text)]


def _patch_hunyuan_autotokenizer(monkeypatch: pytest.MonkeyPatch, tokenizer: object) -> list[str]:
    """Patch the ``AutoTokenizer`` that ``hunyuan_image3.build_x_to_text_prompt``
    imports locally, recording the models it was asked to load."""
    calls: list[str] = []

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model: str, trust_remote_code: bool = False) -> object:
            calls.append(model)
            assert trust_remote_code is True
            return tokenizer

    fake_transformers = type(sys)("transformers")
    setattr(fake_transformers, "AutoTokenizer", _FakeAutoTokenizer)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return calls


@pytest.mark.core_model
@pytest.mark.cpu
def test_mammothmoda2_extra_registry_declares_request_and_response_params() -> None:
    for model_class_name in (
        "MammothModa2DiTPipeline",
        "MammothModa2ForConditionalGeneration",
        "Mammothmoda2Model",
    ):
        assert get_extra_body_params(model_class_name) == frozenset(
            {
                "text_guidance_scale",
                "cfg_range",
                "num_inference_steps",
            }
        )
        assert get_extra_output_params(model_class_name) == frozenset()
        assert should_init_extra_args_for_non_diffusion_stages(model_class_name) is True

    wrapper_prompt = build_text_to_image_prompt(
        "MammothModa2ForConditionalGeneration",
        {"prompt": "a cat", "modalities": ["image"]},
        height=256,
        width=256,
    )
    assert wrapper_prompt["additional_information"]["omni_task"] == ["t2i"]


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_x_to_text_prompt_builder_t2t(monkeypatch: pytest.MonkeyPatch) -> None:
    """t2t (no image) routes through build_ar_stage_inputs and stops on <answer>."""
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import (
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS,
    )
    from vllm_omni.model_extras.hunyuan_image3 import build_x_to_text_prompt as hunyuan_build_x_to_text_prompt

    calls = _patch_hunyuan_autotokenizer(monkeypatch, _RealIdHunyuanTokenizer())
    prompt_dict, stop_token_ids = hunyuan_build_x_to_text_prompt(
        "tencent/HunyuanImage-3.0-Instruct", "What is the capital of France?", has_image=False
    )

    assert calls == ["tencent/HunyuanImage-3.0-Instruct"]
    assert prompt_dict["modalities"] == ["text"]
    assert prompt_dict["prompt_token_ids"] is not None
    assert prompt_dict["prompt_token_ids"].count(HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["<img>"]) == 0
    assert stop_token_ids == [HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["<answer>"]]


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_x_to_text_prompt_builder_i2t(monkeypatch: pytest.MonkeyPatch) -> None:
    """i2t (image) inserts exactly one <img> placeholder and still stops on <answer>."""
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import (
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS,
    )
    from vllm_omni.model_extras.hunyuan_image3 import build_x_to_text_prompt as hunyuan_build_x_to_text_prompt

    _patch_hunyuan_autotokenizer(monkeypatch, _RealIdHunyuanTokenizer())
    prompt_dict, stop_token_ids = hunyuan_build_x_to_text_prompt(
        "tencent/HunyuanImage-3.0-Instruct", "Describe this image.", has_image=True
    )

    assert prompt_dict["modalities"] == ["text"]
    assert prompt_dict["prompt_token_ids"].count(HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["<img>"]) == 1
    assert stop_token_ids == [HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["<answer>"]]


@pytest.mark.core_model
@pytest.mark.cpu
def test_hunyuan_image3_x_to_text_prompt_builder_validates_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tokenizer whose special-token ids have drifted must be rejected here too --
    x_to_text.py (unlike text_to_image.py/image_edit.py) has no registry-driven
    ar_tokenizer_validator wiring of its own, so this seam must self-validate."""
    from vllm_omni.model_extras.hunyuan_image3 import build_x_to_text_prompt as hunyuan_build_x_to_text_prompt

    _patch_hunyuan_autotokenizer(monkeypatch, _FakeHunyuanTokenizer())
    with pytest.raises(ValueError, match="no longer match"):
        hunyuan_build_x_to_text_prompt("tencent/HunyuanImage-3.0-Instruct", "Hello.", has_image=False)


@pytest.mark.core_model
@pytest.mark.cpu
def test_mammothmoda2_text_to_image_prompt_builder() -> None:
    # Image dims are converted to the AR grid (width/16 x height/16); the negative
    # prompt is ignored (MammothModa2 t2i uses CFG, not an explicit negative path).
    assert build_text_to_image_prompt(
        "MammothModa2DiTPipeline",
        {
            "prompt": "a cat",
            "modalities": ["image"],
            "negative_prompt": "blurry",
        },
        height=512,
        width=768,
    ) == {
        "prompt": (
            "<|im_start|>system\nYou are a helpful image generator.<|im_end|>\n"
            "<|im_start|>user\na cat<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<|image start|>48*32<|image token|>"
        ),
        "additional_information": {
            "omni_task": ["t2i"],
            "ar_width": [48],
            "ar_height": [32],
            "image_height": [512],
            "image_width": [768],
            "eol_token_id": [152064],
            "visual_token_start_id": [152072],
            "visual_token_end_id": [168456],
        },
    }


@pytest.mark.core_model
@pytest.mark.cpu
def test_dreamzero_registry_declares() -> None:
    assert get_extra_body_params("DreamZeroPipeline") == frozenset(
        {
            "robot_obs",
            "reset",
            "session_id",
        }
    )
    assert get_extra_output_params("DreamZeroPipeline") == frozenset()
    assert get_worker_extension_class("DreamZeroPipeline") == (
        "vllm_omni.diffusion.models.dreamzero.video_export_worker.DreamZeroVideoExportWorkerExtension"
    )


@pytest.mark.core_model
@pytest.mark.cpu
def test_dreamzero_build_observations_shape(tmp_path) -> None:
    num_frames = 24
    height, width = 10, 12
    CAMERA_FILES = {
        "observation/exterior_image_0_left": "exterior_image_1_left.mp4",
        "observation/exterior_image_1_left": "exterior_image_2_left.mp4",
        "observation/wrist_image_left": "wrist_image_left.mp4",
    }

    for file_name in CAMERA_FILES.values():
        writer = cv2.VideoWriter(
            str(tmp_path / file_name),
            cv2.VideoWriter_fourcc(*"mp4v"),
            15.0,
            (width, height),
        )
        for _ in range(num_frames):
            writer.write(np.zeros((height, width, 3), dtype=np.uint8))
        writer.release()

    observations, metadata = build_robot_observations("DreamZeroPipeline", "model/dir", "pick up the cup", tmp_path)

    camera_key = next(iter(CAMERA_FILES.keys()))
    assert metadata == {}
    assert len(observations) == 2
    assert observations[0]["robot_obs"][camera_key].shape == (height, width, 3)
    assert observations[1]["robot_obs"][camera_key].shape == (4, height, width, 3)


@pytest.mark.core_model
@pytest.mark.cpu
def test_dreamzero_repeat_chunk_observations_pads_to_num_chunks(tmp_path) -> None:
    height, width = 10, 12
    camera_files = {
        "observation/exterior_image_0_left": "exterior_image_1_left.mp4",
        "observation/exterior_image_1_left": "exterior_image_2_left.mp4",
        "observation/wrist_image_left": "wrist_image_left.mp4",
    }

    for file_name in camera_files.values():
        writer = cv2.VideoWriter(
            str(tmp_path / file_name),
            cv2.VideoWriter_fourcc(*"mp4v"),
            15.0,
            (width, height),
        )
        for _ in range(24):
            writer.write(np.zeros((height, width, 3), dtype=np.uint8))
        writer.release()

    num_chunks = 15
    observations, _ = build_robot_observations(
        "DreamZeroPipeline",
        "model/dir",
        "pick up the cup",
        tmp_path,
        num_chunks=num_chunks,
        repeat_chunk_observations=True,
    )

    # 24 frames schedule only the initial frame plus one 4-frame chunk; the
    # padding path must still reach 1 initial + num_chunks AR steps.
    assert len(observations) == num_chunks + 1
    assert all(obs["session_id"] == observations[0]["session_id"] for obs in observations)
    assert [obs["reset"] for obs in observations] == [True] + [False] * num_chunks


@pytest.fixture
def make_dreamzero_output(mocker: MockerFixture):
    def _make_output(actions, latent):
        out = mocker.MagicMock()
        out.multimodal_output = {"actions": actions}
        out.images = [latent] if latent is not None else []
        return out

    return _make_output


@pytest.mark.core_model
@pytest.mark.cpu
def test_dreamzero_process_robot_actions_5d_latent(make_dreamzero_output):
    actions = np.array([[1.0, 2.0]])
    latent = torch.zeros(1, 4, 3, 8, 8)
    result = process_robot_actions("DreamZeroPipeline", make_dreamzero_output(actions, latent))
    np.testing.assert_array_equal(result["actions"], actions)
    assert result["metadata"]["video_latents"].shape == (1, 4, 3, 8, 8)


@pytest.mark.core_model
@pytest.mark.cpu
def test_dreamzero_process_robot_actions_4d_latent_gets_unsqueezed(make_dreamzero_output):
    latent = torch.zeros(4, 3, 8, 8)
    result = process_robot_actions("DreamZeroPipeline", make_dreamzero_output(np.zeros((1, 2)), latent))
    assert result["metadata"]["video_latents"].shape == (1, 4, 3, 8, 8)


@pytest.mark.core_model
@pytest.mark.cpu
def test_dreamzero_process_robot_actions_transpose_when_t_lt_c(make_dreamzero_output):
    latent = torch.zeros(1, 3, 8, 8, 8)
    result = process_robot_actions("DreamZeroPipeline", make_dreamzero_output(np.zeros((1, 2)), latent))
    assert result["metadata"]["video_latents"].shape == (1, 8, 3, 8, 8)


@pytest.mark.core_model
@pytest.mark.cpu
def test_dreamzero_process_robot_actions_raises_when_no_images(make_dreamzero_output):
    with pytest.raises(RuntimeError, match="video latents"):
        process_robot_actions("DreamZeroPipeline", make_dreamzero_output(np.zeros((1, 2)), None))


@pytest.mark.core_model
@pytest.mark.cpu
def test_dreamzero_process_robot_actions_raises_on_non_tensor_latent(make_dreamzero_output):
    with pytest.raises(TypeError):
        process_robot_actions("DreamZeroPipeline", make_dreamzero_output(np.zeros((1, 2)), np.zeros((1, 4, 3, 8, 8))))
