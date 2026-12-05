# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline Kandinsky ImageSR 2.0 through ``Omni.generate`` on the published checkpoint.

Needs ``KANDINSKY_IMAGE_SR_MODEL_DIR`` (a local snapshot of ``kandinskylab/Kandinsky-ImageSR-2.0``) and
``KANDINSKY_IMAGE_SR_POSTER`` (any RGB photo used as input); skipped without them.
"""

import os

import numpy as np
import pytest
import torch
from PIL import Image

from tests.e2e.accuracy.kandinsky_image_sr.cases import poster_crop
from tests.helpers.mark import hardware_test
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.local_model, pytest.mark.diffusion]

MODEL_DIR = os.environ.get("KANDINSKY_IMAGE_SR_MODEL_DIR")
POSTER = os.environ.get("KANDINSKY_IMAGE_SR_POSTER")


@pytest.fixture(scope="module")
def omni():
    if not MODEL_DIR or not POSTER:
        pytest.skip("KANDINSKY_IMAGE_SR_MODEL_DIR and KANDINSKY_IMAGE_SR_POSTER are required")
    engine = Omni(model=MODEL_DIR, enforce_eager=True, diffusion_attention_backend="TORCH_SDPA")
    yield engine
    engine.close()


def _photo(width: int, height: int) -> Image.Image:
    with Image.open(POSTER) as opened:
        return poster_crop(opened.convert("RGB"), (width, height))


def _generate(omni: Omni, image: Image.Image, **params):
    outputs = omni.generate({"prompt": "", "multi_modal_data": {"image": image}}, OmniDiffusionSamplingParams(**params))
    assert len(outputs) == 1
    return outputs[0].images[0]


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_default_is_x4(omni):
    assert _generate(omni, _photo(300, 200)).size == (1200, 800)


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_x1_keeps_size(omni):
    assert _generate(omni, _photo(512, 384), extra_args={"upscale_factor": 1}).size == (512, 384)


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_explicit_size_is_x2(omni):
    assert _generate(omni, _photo(300, 200), height=400, width=600).size == (600, 400)


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_creativity_changes_output(omni):
    image = _photo(300, 200)
    calm = np.asarray(_generate(omni, image, extra_args={"upscale_factor": 4, "creativity": 0}))
    bold = np.asarray(_generate(omni, image, extra_args={"upscale_factor": 4, "creativity": 8}))
    assert calm.shape == bold.shape == (800, 1200, 3)
    assert not np.array_equal(calm, bold)


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_pt_output(omni):
    tensor = _generate(omni, _photo(300, 200), output_type="pt", extra_args={"upscale_factor": 2})
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 400, 600)
    assert tensor.dtype == torch.float32
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_repeatable(omni):
    image = _photo(300, 200)
    first = np.asarray(_generate(omni, image, extra_args={"upscale_factor": 2}))
    second = np.asarray(_generate(omni, image, extra_args={"upscale_factor": 2}))
    assert np.array_equal(first, second)
