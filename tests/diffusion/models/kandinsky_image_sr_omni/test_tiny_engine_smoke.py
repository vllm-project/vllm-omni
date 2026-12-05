# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Engine smoke test: a tiny random Kandinsky ImageSR bundle through ``Omni``, eager and compiled."""

import pytest
from PIL import Image

from tests.diffusion.models.kandinsky_image_sr_omni.tiny_bundle import write_tiny_bundle
from tests.helpers.mark import hardware_test
from tests.model_tests.diffusion.task_runners import run_and_validate_image_to_image_request
from vllm_omni.diffusion.models.kandinsky_image_sr.request_params import MAX_OUTPUT_PIXELS_ENV
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.local_model, pytest.mark.diffusion]


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize("eager", [True, False])
def test_engine_smoke(tmp_path, eager):
    bundle = write_tiny_bundle(tmp_path / "bundle", baked_visual_modulation=True)
    omni = Omni(model=str(bundle), enforce_eager=eager, diffusion_attention_backend="TORCH_SDPA")
    try:
        run_and_validate_image_to_image_request(omni)
        outputs = omni.generate(
            {"prompt": "", "multi_modal_data": {"image": Image.new("RGB", (96, 64))}},
            OmniDiffusionSamplingParams(extra_args={"upscale_factor": 2}),
        )
        assert outputs[0].images[0].size == (192, 128)
    finally:
        omni.close()


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_engine_starts_under_a_small_output_limit(tmp_path, monkeypatch):
    """An output limit below the engine's 512x512 startup warmup still lets ``Omni`` start and serve what fits."""
    monkeypatch.setenv(MAX_OUTPUT_PIXELS_ENV, str(200 * 200))
    bundle = write_tiny_bundle(tmp_path / "bundle", baked_visual_modulation=True)
    omni = Omni(model=str(bundle), enforce_eager=True, diffusion_attention_backend="TORCH_SDPA")
    try:
        outputs = omni.generate(
            {"prompt": "", "multi_modal_data": {"image": Image.new("RGB", (96, 64))}},
            OmniDiffusionSamplingParams(extra_args={"upscale_factor": 2}),
        )
        assert outputs[0].images[0].size == (192, 128)
    finally:
        omni.close()
