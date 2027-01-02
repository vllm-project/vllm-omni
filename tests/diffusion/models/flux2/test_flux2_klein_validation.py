# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.image_processor import VaeImageProcessor
from PIL import Image

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.flux2_klein import pipeline_flux2_klein as klein
from vllm_omni.diffusion.models.flux2_klein.pipeline_flux2_klein import (
    Flux2ImageProcessor,
    Flux2KleinPipeline,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    ("metadata", "overrides", "use_cfg"),
    [
        ({"is_distilled": True}, {}, False),
        ({"is_distilled": False}, {}, True),
        ({}, {}, True),
        (None, {}, True),
        pytest.param(ValueError("invalid model index"), {}, True, id="index-read-error"),
        ({"is_distilled": True}, {"is_distilled": False}, True),
        ({"is_distilled": False}, {"is_distilled": True}, False),
    ],
)
def test_guidance_respects_checkpoint_and_explicit_override(tmp_path, mocker, metadata, overrides, use_cfg):
    config = OmniDiffusionConfig(model=str(tmp_path), revision="release")
    if isinstance(metadata, dict):
        index = {"_class_name": "Flux2KleinPipeline", **metadata}
        (tmp_path / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    else:
        read_file = mocker.patch(
            "vllm_omni.diffusion.utils.hf_utils.get_hf_file_to_dict", return_value=None, side_effect=metadata
        )

    mocker.patch.object(klein, "get_local_device", return_value=torch.device("cpu"))
    mocker.patch.object(klein, "prefetch_subfolders")
    mocker.patch.object(klein.FlowMatchEulerDiscreteScheduler, "from_pretrained")
    mocker.patch.object(klein.Qwen2TokenizerFast, "from_pretrained")
    mocker.patch.object(klein, "Flux2Transformer2DModel")
    load = mocker.patch.object(klein, "from_pretrained_with_prefetch")
    load.return_value.to.return_value.config.block_out_channels = (1, 1, 1, 1)
    pipe = Flux2KleinPipeline(od_config=config, **overrides)

    if not isinstance(metadata, dict):
        read_file.assert_any_call("model_index.json", str(tmp_path), revision="release")
    pipe._guidance_scale = 3.5
    assert pipe.do_classifier_free_guidance is use_cfg
    pipe._guidance_scale = 1.0
    assert not pipe.do_classifier_free_guidance


def _make_pipeline():
    pipeline = object.__new__(Flux2KleinPipeline)
    pipeline.vae_scale_factor = 8
    pipeline.is_distilled = True
    pipeline._guidance_scale = 0.0
    return pipeline


def _check(pipeline, prompt, prompt_embeds=None):
    pipeline.check_inputs(
        prompt=prompt,
        height=512,
        width=512,
        prompt_embeds=prompt_embeds,
        num_inference_steps=4,
        guidance_scale=0.0,
    )


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "   ",
    ],
)
def test_rejects_empty_or_whitespace_prompt(prompt):
    pipe = _make_pipeline()
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        _check(pipe, prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        ["valid prompt", ""],
        ["valid prompt", "   "],
        ["   "],
    ],
)
def test_rejects_list_with_empty_or_whitespace_element(prompt):
    pipe = _make_pipeline()
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        _check(pipe, prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "valid prompt",
        ["valid prompt", "another valid prompt"],
    ],
)
def test_accepts_valid_prompts(prompt):
    pipe = _make_pipeline()
    _check(pipe, prompt)


def test_rejects_none_without_embeds():
    pipe = _make_pipeline()
    with pytest.raises(ValueError):
        _check(pipe, None)


def test_accepts_none_with_prompt_embeds():
    pipe = _make_pipeline()
    _check(pipe, None, prompt_embeds=torch.randn(1, 256, 4096))


@pytest.mark.parametrize(("height", "width", "dimension"), [(16, 1, "width"), (1, 16, "height")])
def test_check_inputs_rejects_empty_output_grid(height, width, dimension):
    with pytest.raises(OmniClientError, match=rf"{dimension}.*at least 16") as exc:
        _make_pipeline().check_inputs(prompt="valid prompt", height=height, width=width)
    assert exc.value.status_code == 400


@pytest.mark.parametrize(("height", "width"), [(16, 16), (205, 333), (None, None)])
def test_check_inputs_accepts_nonempty_or_default_dimensions(height, width):
    _make_pipeline().check_inputs(prompt="valid prompt", height=height, width=width)


@pytest.fixture
def edit_pipeline(mocker):
    pipe = _make_pipeline()
    torch.nn.Module.__init__(pipe)
    pipe._execution_device = torch.device("cpu")
    pipe.latent_channels = 2
    pipe.image_processor = Flux2ImageProcessor(vae_scale_factor=16)
    pipe.mask_processor = VaeImageProcessor(
        vae_scale_factor=16, do_normalize=False, do_binarize=True, do_convert_grayscale=True
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler()
    pipe.transformer = mocker.Mock(dtype=torch.float32)
    pipe.transformer.config.in_channels = 8
    pipe.vae = mocker.Mock(dtype=torch.float32, bn=torch.nn.BatchNorm2d(8))
    pipe.vae.config.batch_norm_eps = 0.0
    pipe.encode_prompt = mocker.Mock(return_value=(torch.zeros(1, 1, 1), None))
    pipe.predict_noise_maybe_with_cfg = mocker.Mock()
    return pipe


@pytest.mark.parametrize(("inpaint", "width"), [(True, 64), (True, 128), (False, 64)])
def test_edit_encodes_only_the_source_image(edit_pipeline, inpaint, width):
    pipe = edit_pipeline
    pipe.scheduler_step_maybe_with_cfg = lambda noise, *_: noise
    latent_width = width // pipe.vae_scale_factor
    pipe.vae.encode.return_value.latent_dist.mode.return_value = torch.ones(1, 2, 8, latent_width)
    pipe.predict_noise_maybe_with_cfg.return_value = torch.zeros(2, 4 * (width // 16), 8)
    media = {"image": Image.new("RGB", (width, 64), "white")}
    if inpaint:
        mask = Image.new("L", (width, 64))
        mask.paste(255, (0, 0, width // 2, 64))
        media["mask_image"] = mask
    params = OmniDiffusionSamplingParams(
        height=64, width=width, num_inference_steps=1, num_outputs_per_prompt=2, output_type="latent", seed=42
    )
    req = OmniDiffusionRequest(
        prompt={"prompt": "paint", "multi_modal_data": media}, sampling_params=params, request_id="edit"
    )
    output = pipe.forward(DiffusionRequestBatch([req])).output

    pipe.vae.encode.assert_called_once()
    torch.testing.assert_close(pipe.vae.encode.call_args.args[0], torch.ones(1, 3, 64, width))
    expected = torch.zeros(2, 2, 8, latent_width)
    if inpaint:
        expected[..., latent_width // 2 :] = 1
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("preserved_noise", [(0.0, 0.0), (-0.5, 0.5)], ids=["zero", "pattern"])
def test_inpaint_uses_initial_noise_outside_mask(edit_pipeline, preserved_noise):
    pipe = edit_pipeline
    source = 1.0
    noise = torch.tensor(preserved_noise)
    latents = torch.zeros(1, 8, 4, 4)
    latents[..., 2:] = noise
    pipe.vae.encode.return_value.latent_dist.mode.return_value = torch.full((1, 2, 8, 8), source)
    pipe.predict_noise_maybe_with_cfg.return_value = torch.full((1, 16, 8), -2.0)
    mask = Image.new("L", (64, 64))
    mask.paste(255, (0, 0, 32, 64))
    req = OmniDiffusionRequest(
        prompt={"prompt": "paint", "multi_modal_data": {"image": Image.new("RGB", mask.size), "mask_image": mask}},
        sampling_params=OmniDiffusionSamplingParams(
            height=64, width=64, num_inference_steps=2, latents=latents, output_type="latent"
        ),
        request_id="inpaint",
    )

    output = pipe.forward(DiffusionRequestBatch([req])).output

    second_input = pipe.predict_noise_maybe_with_cfg.call_args_list[1].kwargs["positive_kwargs"]["hidden_states"]
    expected_grid = torch.ones(1, 4, 4, 8)
    sigma = 0.5
    expected_grid[:, :, 2:] = (1 - sigma) * source + sigma * noise[:, None]
    torch.testing.assert_close(second_input[:, :16], expected_grid.flatten(1, 2))

    expected_output = torch.full((1, 2, 8, 8), source)
    expected_output[..., :4] = 2.0
    torch.testing.assert_close(output, expected_output)


@pytest.mark.parametrize("with_reference", [False, True])
def test_inpaint_rejects_swapped_source_and_output_dimensions(edit_pipeline, with_reference):
    media = {"image": Image.new("RGB", (128, 64)), "mask_image": Image.new("L", (128, 64))}
    if with_reference:
        media["reference_image"] = Image.new("RGB", (64, 64))
    req = OmniDiffusionRequest(
        prompt={"prompt": "paint", "multi_modal_data": media},
        sampling_params=OmniDiffusionSamplingParams(
            height=128, width=64, num_inference_steps=1, output_type="latent", seed=42
        ),
        request_id="swapped",
    )

    with pytest.raises(OmniClientError, match="inpainting") as exc:
        edit_pipeline.forward(DiffusionRequestBatch([req]))
    edit_pipeline.vae.encode.assert_not_called()
    assert "128x64" in str(exc.value)
    assert "64x128" in str(exc.value)


def test_inpaint_conditions_on_source_and_reference(edit_pipeline, mocker):
    pipe = edit_pipeline
    pipe.scheduler_step_maybe_with_cfg = lambda noise, *_: noise
    pipe._encode_vae_image = mocker.Mock(side_effect=[torch.ones(1, 8, 4, 4), torch.full((1, 8, 4, 2), 2.0)])
    pipe.predict_noise_maybe_with_cfg.return_value = torch.zeros(1, 16, 8)
    mask = Image.new("L", (64, 64))
    mask.paste(255, (0, 0, 32, 64))
    media = {
        "image": Image.new("RGB", (64, 64), "white"),
        "reference_image": Image.new("RGB", (32, 64), "red"),
        "mask_image": mask,
    }
    req = OmniDiffusionRequest(
        prompt={"prompt": "paint", "multi_modal_data": media},
        sampling_params=OmniDiffusionSamplingParams(
            height=64,
            width=64,
            num_inference_steps=1,
            output_type="latent",
            latents=torch.zeros(1, 8, 4, 4),
            guidance_scale=3.5,
        ),
        request_id="inpaint-reference",
    )
    output = pipe.forward(DiffusionRequestBatch([req])).output

    assert [call.kwargs["image"].shape[-1] for call in pipe._encode_vae_image.call_args_list] == [64, 32]
    prediction = pipe.predict_noise_maybe_with_cfg.call_args.kwargs
    assert prediction["output_slice"] == 16
    pipe.encode_prompt.assert_called_once()
    assert not prediction["do_true_cfg"]
    assert prediction["negative_kwargs"] is None
    inputs = prediction["positive_kwargs"]
    torch.testing.assert_close(inputs["img_ids"][0, :, 0], torch.tensor([0] * 16 + [10] * 16 + [20] * 8))
    torch.testing.assert_close(inputs["hidden_states"][:, 16:32], torch.ones(1, 16, 8))
    torch.testing.assert_close(inputs["hidden_states"][:, 32:], torch.full((1, 8, 8), 2.0))
    expected = torch.zeros(1, 2, 8, 8)
    expected[..., 4:] = 1
    torch.testing.assert_close(output, expected)
