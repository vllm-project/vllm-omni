# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the NPU MonoKernel layout, routing and precision contracts."""

import pytest
import torch

from vllm_omni.platforms.npu.monokernel import pack_zn, runtime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("name", "cube", "vector", "expected"),
    [
        ("Ascend910B2", 24, 48, 24),
        ("Ascend910B4", 20, 40, 20),
        ("Ascend910B2", 24, 40, 20),
        ("Ascend910B2", 20, 48, 20),
        ("Ascend910B2", 19, 48, None),
        ("Ascend910B4", 20, 39, None),
        ("Ascend910B", 24, 48, None),
        ("Ascend910_9391", 24, 48, None),
        ("Ascend950", 32, 64, None),
    ],
)
def test_select_core_count(name, cube, vector, expected):
    assert runtime.select_core_count(name, cube, vector) == expected


@pytest.mark.parametrize(("dtype", "lanes"), [(torch.bfloat16, 16), (torch.int8, 32)])
def test_zn_panels(dtype, lanes):
    w = (torch.arange(64 * 48).reshape(48, 64) % 127).to(dtype).T
    packed = pack_zn(w)
    assert packed.shape == (64 // lanes, 48, lanes)
    assert packed.is_contiguous()
    for i in range(64):
        assert torch.equal(packed[i // lanes, :, i % lanes], w[i])


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [((16, 16), torch.int8), ((32, 15), torch.bfloat16), ((0, 16), torch.int8), ((32, 16), torch.float32)],
)
def test_zn_invalid_weights(shape, dtype):
    with pytest.raises(ValueError):
        pack_zn(torch.empty(shape, dtype=dtype))
