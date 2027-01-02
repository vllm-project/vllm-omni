# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real-device reproduction of issue #11465 on Ascend NPU and Intel XPU; no checkpoints.

Each case is skipped unless that platform is the current one. The hardware-free
variant lives in ``test_kaiser_sinc_filter_device.py``.
"""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from tests.model_executor.models.common.test_kaiser_sinc_filter_device import (
    FILTER_ARGS,
    assert_matches_reference,
    cpu_reference,
)
from vllm_omni.model_executor.models.common import alias_free_activation as fir

pytestmark = [pytest.mark.core_model]

DEVICES = [
    pytest.param(
        "npu",
        id="npu",
        marks=[
            *hardware_marks(res={"npu": "A3"}, num_cards=1),
            pytest.mark.skipif(not fir.current_omni_platform.is_npu(), reason="requires Ascend NPU"),
        ],
    ),
    pytest.param(
        "xpu",
        id="xpu",
        marks=[
            *hardware_marks(res={"xpu": "B60"}, num_cards=1),
            pytest.mark.skipif(not fir.current_omni_platform.is_xpu(), reason="requires Intel XPU"),
        ],
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cutoff,half_width,kernel_size", FILTER_ARGS)
def test_filter_outside_device_context(device, cutoff, half_width, kernel_size):
    """Outside the loader's device context: the platform is the accelerator, the default device is CPU."""
    with torch.device("cpu"):
        filt = fir.kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
    assert_matches_reference(filt, cpu_reference(cutoff, half_width, kernel_size))


@pytest.mark.parametrize("device", DEVICES)
def test_alias_free_activation_init_outside_device_context(device):
    """BigVGAN's order of operations: construct on the default device, then move the module."""
    with torch.device("cpu"):
        module = fir.AliasFreeActivation1d(torch.nn.Identity())
    module.to(device)
    filters = [buffer for name, buffer in module.named_buffers() if name.endswith("filter")]
    assert filters and all(buffer.device.type == device for buffer in filters)
