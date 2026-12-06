# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.helpers.bagel_tolerance import _img2img_pixel_tolerance


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("platform", "capability", "error", "expected"),
    [
        pytest.param("rocm", None, None, 25, id="rocm"),
        pytest.param("cpu", None, None, 10, id="cpu"),
        pytest.param("cuda", (9, 0), None, 12, id="sm90"),
        pytest.param("cuda", (8, 9), None, 10, id="sm89"),
        pytest.param("cuda", (10, 0), None, 10, id="sm100"),
        pytest.param("cuda", None, None, 10, id="nvml-no-capability"),
        pytest.param("cuda", None, RuntimeError("NVML unavailable"), 10, id="nvml-error"),
    ],
)
def test_img2img_pixel_tolerance(monkeypatch, platform, capability, error, expected):
    from vllm_omni import platforms

    platform_stub = SimpleNamespace(is_rocm=lambda: platform == "rocm", is_cuda=lambda: platform == "cuda")
    monkeypatch.setattr(platforms, "current_omni_platform", platform_stub)
    result = None if capability is None else SimpleNamespace(major=capability[0], minor=capability[1])
    lookup = Mock(return_value=result, side_effect=error)
    nvml_platform = SimpleNamespace(get_device_capability=lookup)
    monkeypatch.setitem(sys.modules, "vllm.platforms.cuda", SimpleNamespace(NvmlCudaPlatform=nvml_platform))

    assert _img2img_pixel_tolerance() == expected
    if platform == "cuda":
        lookup.assert_called_once_with(0)
    else:
        lookup.assert_not_called()
