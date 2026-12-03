# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.io_support import supports_multimodal_input
from vllm_omni.diffusion.models.kandinsky_imagesr import pipeline_kandinsky_imagesr
from vllm_omni.diffusion.registry import _NO_CACHE_ACCELERATION, DiffusionModelRegistry
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def model_config(tmp_path, monkeypatch):
    model_index = {
        "_class_name": "KandinskyImageSRPipeline",
        "_diffusers_version": "0.41.0",
        "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "upscale_factors": [1, 2, 4],
    }
    (tmp_path / "model_index.json").write_text(json.dumps(model_index), encoding="utf-8")
    monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda self: 29500)
    config = OmniDiffusionConfig(
        model=str(tmp_path), dtype=torch.bfloat16, revision="test-revision", enforce_eager=True
    )
    config.enrich_config()
    return config


@pytest.fixture
def pipeline_and_vendor(monkeypatch, model_config):
    vendor = Mock()
    vendor.transformer = torch.nn.Identity()
    vendor.vae = torch.nn.Identity()
    module = ModuleType("kandinsky_image_sr")
    from_pretrained = Mock(return_value=vendor)
    vars(module)["KandinskyImageSRPipeline"] = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    pipeline = pipeline_kandinsky_imagesr.KandinskyImageSRPipeline(od_config=model_config)
    return pipeline, vendor, from_pretrained


def _request(prompt, extra_args=None):
    request = OmniDiffusionRequest(
        prompt=prompt,
        sampling_params=OmniDiffusionSamplingParams(extra_args=extra_args or {}, seed=42),
        request_id="imagesr-test",
    )
    return DiffusionRequestBatch([request])


def test_model_index_routes_to_image_input_pipeline(model_config):
    assert model_config.model_class_name == "KandinskyImageSRPipeline"
    assert (
        DiffusionModelRegistry._try_load_model_cls(model_config.model_class_name)
        is pipeline_kandinsky_imagesr.KandinskyImageSRPipeline
    )
    assert supports_multimodal_input(model_config) == (True, False)
    assert model_config.model_class_name in _NO_CACHE_ACCELERATION


def test_loads_original_vendor_pipeline(pipeline_and_vendor, model_config):
    _, _, from_pretrained = pipeline_and_vendor

    from_pretrained.assert_called_once_with(model_config.model, dtype=torch.bfloat16, revision="test-revision")


@pytest.mark.parametrize(
    ("as_list", "extra_args", "factor", "creativity"),
    [
        (False, {}, 4, None),
        (True, {"upscale_factor": 1, "creativity": 0}, 1, 0),
        (False, {"upscale_factor": 2, "creativity": 8}, 2, 8),
        (True, {"upscale_factor": 4, "creativity": 4}, 4, 4),
    ],
)
def test_returns_vendor_pil_at_requested_scale(pipeline_and_vendor, as_list, extra_args, factor, creativity):
    pipeline, vendor, _ = pipeline_and_vendor
    image = Image.new("RGB", (13, 9), "red")
    upscaled = Image.new("RGB", (13 * factor, 9 * factor), "orange")
    vendor.return_value = SimpleNamespace(images=[upscaled])
    request = _request({"prompt": "", "multi_modal_data": {"image": [image] if as_list else image}}, extra_args)

    output = pipeline(request)

    vendor.assert_called_once_with(image=image, upscale_factor=factor, creativity=creativity, output_type="pil")
    assert output.output[0] is upscaled
    assert output.output[0].size == (13 * factor, 9 * factor)


@pytest.mark.parametrize("count", [None, 0, 2])
def test_requires_exactly_one_image(pipeline_and_vendor, count):
    pipeline, vendor, _ = pipeline_and_vendor
    media = {} if count is None else {"image": [Image.new("RGB", (13, 9)) for _ in range(count)]}
    request = _request({"prompt": "", "multi_modal_data": media})

    with pytest.raises(ValueError, match="image"):
        pipeline(request)

    vendor.assert_not_called()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("upscale_factor", 3),
        ("upscale_factor", True),
        ("upscale_factor", 2.0),
        ("creativity", -1),
        ("creativity", 9),
        ("creativity", False),
        ("creativity", 4.0),
    ],
)
def test_rejects_invalid_scaling_options_before_calling_vendor(pipeline_and_vendor, key, value):
    pipeline, vendor, _ = pipeline_and_vendor
    request = _request({"prompt": "", "multi_modal_data": {"image": Image.new("RGB", (13, 9))}}, {key: value})

    with pytest.raises(ValueError, match=key):
        pipeline(request)

    vendor.assert_not_called()


def test_rejects_unsupported_step_count_before_calling_vendor(pipeline_and_vendor):
    pipeline, vendor, _ = pipeline_and_vendor
    request = _request({"prompt": "", "multi_modal_data": {"image": Image.new("RGB", (13, 9))}})
    request.sampling_params.num_inference_steps = 2

    with pytest.raises(OmniClientError, match="num_inference_steps=1"):
        pipeline(request)

    vendor.assert_not_called()


@pytest.mark.parametrize(("request_id", "num_inference_steps"), [("imagesr-test", 1), (DUMMY_DIFFUSION_REQUEST_ID, 2)])
def test_accepts_single_step_and_startup_warmup(pipeline_and_vendor, request_id, num_inference_steps):
    pipeline, vendor, _ = pipeline_and_vendor
    request = _request({"prompt": "", "multi_modal_data": {"image": Image.new("RGB", (13, 9))}})
    request.requests[0].request_id = request_id
    request.sampling_params.num_inference_steps = num_inference_steps

    pipeline(request)

    vendor.assert_called_once()
