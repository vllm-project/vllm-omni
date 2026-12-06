# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-case parity thresholds and output checks of the Kandinsky ImageSR reference comparison."""

import math

import pytest
import torch
from PIL import Image

from tests.e2e.accuracy.kandinsky_image_sr.cases import case_failure, compare_output, parity_threshold, quantize

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

THRESHOLDS = (math.inf, 45.0, None)


def _reference() -> torch.Tensor:
    return torch.rand(1, 3, 6, 4, generator=torch.Generator().manual_seed(0))


def _pil(image: torch.Tensor) -> Image.Image:
    return Image.fromarray(quantize(image[0]).permute(1, 2, 0).numpy())


def test_eager_sdpa_must_match_bit_for_bit():
    assert parity_threshold("eager_sdpa", {"cudnn_sdpa_spread": {"psnr": 39.27}}) == math.inf
    assert parity_threshold("eager_sdpa", {}) == math.inf


@pytest.mark.parametrize("profile", ["default", "tp2"])
def test_compiled_profiles_allow_the_reference_kernel_spread(profile):
    assert parity_threshold(profile, {"cudnn_sdpa_spread": {"psnr": 62.81}}) == 45.0
    assert parity_threshold(profile, {"cudnn_sdpa_spread": {"psnr": 39.27}}) == pytest.approx(36.27)
    assert parity_threshold(profile, {"cudnn_sdpa_spread": {"psnr": math.inf}}) == 45.0
    assert parity_threshold(profile, {}) == 45.0


def test_fp8_is_report_only():
    assert parity_threshold("fp8", {"cudnn_sdpa_spread": {"psnr": 50.0}}) is None


def test_identical_output_passes_every_threshold():
    reference = _reference()
    entry = compare_output(reference.clone(), reference, as_uint8=False)
    assert entry["identical"] and entry["psnr"] == math.inf
    assert all(case_failure(entry, threshold) is None for threshold in THRESHOLDS)


def test_bit_exact_threshold_compares_values_not_psnr():
    reference = _reference()
    entry = compare_output(reference + 1e-6, reference, as_uint8=False)
    assert not entry["identical"] and entry["psnr"] > 100.0
    assert case_failure(entry, math.inf) is not None
    assert case_failure(entry, 45.0) is None


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_output_fails_every_profile(value):
    reference = _reference()
    candidate = reference.clone()
    candidate[0, 1, 2, 3] = value
    entry = compare_output(candidate, reference, as_uint8=False)
    assert all(case_failure(entry, threshold) is not None for threshold in THRESHOLDS)


@pytest.mark.parametrize(
    "change",
    [
        lambda image: image[0],
        lambda image: image.permute(0, 2, 3, 1).contiguous(),
        lambda image: image.transpose(2, 3).contiguous(),
        lambda image: image.double(),
        lambda image: _pil(image),
    ],
    ids=["no-batch-dim", "channels-last", "transposed", "float64", "pil"],
)
def test_float_output_must_have_the_reference_shape_and_dtype(change):
    reference = _reference()
    entry = compare_output(change(reference), reference, as_uint8=False)
    assert all(case_failure(entry, threshold) is not None for threshold in THRESHOLDS)


def test_large_outputs_are_compared_as_rgb_images_of_the_reference_size():
    reference = _reference()
    entry = compare_output(_pil(reference), reference, as_uint8=True)
    assert entry["identical"] and case_failure(entry, math.inf) is None
    for wrong in (_pil(reference).resize((6, 4)), _pil(reference).convert("RGBA"), reference):
        assert case_failure(compare_output(wrong, reference, as_uint8=True), 45.0) is not None
