# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device placement of ``kaiser_sinc_filter1d`` on NPU / XPU, without the hardware.

Regression tests for https://github.com/vllm-project/vllm-omni/issues/11465: the
filter must build whether or not the default device is the accelerator.
IndexTTS-2.5 builds its BigVGAN vocoder outside the model loader's device
context, with the default device still on CPU.

The ``meta`` device stands in for the accelerator: it needs no hardware and
still rejects mixed-device operands.
"""

import pytest
import torch

from vllm_omni.model_executor.models.common import alias_free_activation as fir

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ENV = "VLLM_OMNI_NPU_ANTIALIAS_MAX_CONV_LENGTH"
STAND_IN = "meta"
FILTER_ARGS = [
    pytest.param(0.25, 0.3, 12, id="even_kernel"),
    pytest.param(0.25, 0.3, 11, id="odd_kernel"),
]


def cpu_reference(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    """The filter from the generic branch, computed entirely on CPU."""
    with pytest.MonkeyPatch.context() as patch, torch.device("cpu"):
        patch.setattr(fir.current_omni_platform, "is_npu", lambda: False)
        patch.setattr(fir.current_omni_platform, "is_xpu", lambda: False)
        return fir.kaiser_sinc_filter1d(cutoff, half_width, kernel_size)


def assert_matches_reference(filt: torch.Tensor, reference: torch.Tensor) -> None:
    """Compare shape and dtype always, and values unless ``filt`` is a data-less meta tensor."""
    assert filt.shape == reference.shape and filt.dtype == reference.dtype
    if filt.device.type != "meta":
        torch.testing.assert_close(filt.cpu(), reference, rtol=1e-5, atol=1e-6)


@pytest.fixture(params=["npu", "xpu"])
def accelerator(request, monkeypatch) -> torch.device:
    """Report NPU / XPU as the current platform and land ``.to("<platform>")`` on the stand-in."""
    platform = request.param
    monkeypatch.setattr(fir.current_omni_platform, "is_npu", lambda: platform == "npu")
    monkeypatch.setattr(fir.current_omni_platform, "is_xpu", lambda: platform == "xpu")
    monkeypatch.delenv(ENV, raising=False)
    real_to = torch.Tensor.to

    def redirected_to(self, *args, **kwargs):
        args = tuple(STAND_IN if isinstance(arg, str) and arg == platform else arg for arg in args)
        if kwargs.get("device") == platform:
            kwargs["device"] = STAND_IN
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", redirected_to)
    return torch.device(STAND_IN)


@pytest.mark.parametrize("cutoff,half_width,kernel_size", FILTER_ARGS)
def test_filter_outside_device_context(accelerator, cutoff, half_width, kernel_size):
    """Issue #11465: the platform is NPU / XPU but the default device is still CPU."""
    with torch.device("cpu"):
        filt = fir.kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
    assert_matches_reference(filt, cpu_reference(cutoff, half_width, kernel_size))


@pytest.mark.parametrize(
    "build",
    [fir.UpSample1d, fir.DownSample1d, lambda: fir.AliasFreeActivation1d(torch.nn.Identity())],
    ids=["upsample", "downsample", "alias_free_activation"],
)
def test_resampler_init_outside_device_context(accelerator, build):
    """The crash site in the issue: BigVGAN builds its resblocks first and moves them afterwards."""
    with torch.device("cpu"):
        module = build()
    module.to(accelerator)
    filters = [buffer for name, buffer in module.named_buffers() if name.endswith("filter")]
    assert filters and all(buffer.device.type == accelerator.type for buffer in filters)


@pytest.mark.parametrize("cutoff,half_width,kernel_size", FILTER_ARGS)
def test_filter_inside_device_context(accelerator, cutoff, half_width, kernel_size):
    """Control: under the model loader's ``with target_device:`` every operand is already co-located."""
    with torch.device(accelerator):
        filt = fir.kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
    assert filt.device.type == accelerator.type
    assert_matches_reference(filt, cpu_reference(cutoff, half_width, kernel_size))
