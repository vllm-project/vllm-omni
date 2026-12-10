# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HiFT upsampling TF32 is opt-in and scoped to the transposed convolutions."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from tests.model_executor.models.cosyvoice3.test_cosyvoice3_incremental_hift import _make_hift

pytestmark = [pytest.mark.core_model]


def test_upsample_tf32_defaults_off():
    """Every deployed recipe keeps IEEE FP32 rounding unless it opts in."""
    hift = _make_hift()
    assert hift._hift_upsample_tf32 is False


def test_enable_upsample_tf32_sets_flag():
    hift = _make_hift()
    hift.enable_upsample_tf32()
    assert hift._hift_upsample_tf32 is True


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_upsample_tf32_keeps_waveform_inside_fp16_bound():
    """TF32 changes rounding, so the bound is the documented one, not equality.

    The scope is the upsampling transposed convolutions only: the f0 predictor,
    source module and input/output convolutions stay FP32.
    """
    hift = _make_hift().cuda().eval()
    hift.remove_weight_norm()
    hift.f0_predictor.remove_weight_norm()
    mel = torch.randn(1, 80, 30, device="cuda", generator=torch.Generator(device="cuda").manual_seed(11))
    source = torch.randn(1, 1, 30 * 480, device="cuda", generator=torch.Generator(device="cuda").manual_seed(12))
    expected = hift.decode(mel, source)
    hift.enable_upsample_tf32()
    actual = hift.decode(mel, source)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
