# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch.nn import functional as F

from vllm_omni.model_executor.models.indextts2.s2mel.modules import encodec
from vllm_omni.model_executor.models.indextts2.s2mel.modules.encodec import SConv1d, pad1d

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("mode", ["reflect", "replicate", "constant"])
def test_pad1d_zero_padding_returns_input_without_calling_pad(monkeypatch, mode):
    x = torch.randn(2, 3, 5)

    def fail_pad(*args, **kwargs):
        raise AssertionError("F.pad should not be called for zero padding")

    monkeypatch.setattr(encodec.F, "pad", fail_pad)

    out = pad1d(x, (0, 0), mode=mode)

    assert torch.equal(out, x)
    assert out is x


@pytest.mark.parametrize(
    "mode, value",
    [
        ("reflect", 0.0),
        ("replicate", 0.0),
        ("constant", 0.5),
    ],
)
def test_pad1d_nonzero_padding_matches_reference(mode, value):
    x = torch.randn(2, 3, 5)

    out = pad1d(x, (2, 1), mode=mode, value=value)
    expected = F.pad(x, (2, 1), mode, value)

    assert torch.equal(out, expected)


def test_sconv1d_kernel_size_one_skips_padding(monkeypatch):
    conv = SConv1d(3, 4, kernel_size=1, pad_mode="reflect").eval()
    x = torch.randn(2, 3, 5)

    def fail_pad(*args, **kwargs):
        raise AssertionError("F.pad should not be called for kernel_size=1 SConv1d")

    monkeypatch.setattr(encodec.F, "pad", fail_pad)

    with torch.no_grad():
        out = conv(x)
        expected = conv.conv(x)

    assert torch.equal(out, expected)
