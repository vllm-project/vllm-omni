# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ROCm qualification for the bounded LTX-2.5 DiffVAE Triton fallback."""

import subprocess
import sys

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("shape", [(7, 8, 9), (13, 12, 17)])
@torch.inference_mode()
def test_triton_na3d_matches_explicit_inward_shift_mask_on_rocm(shape: tuple[int, int, int]):
    from vllm_omni.diffusion.models.ltx2.ops.na3d import na3d

    generator = torch.Generator(device="cuda").manual_seed(43)
    query, key, value = [
        torch.randn(1, *shape, 4, 64, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)
    ]
    query = query * 0.125
    coordinates = torch.stack(
        torch.meshgrid(*(torch.arange(n, device="cuda") for n in shape), indexing="ij"), dim=-1
    ).reshape(-1, 3)
    window = torch.tensor(tuple(min(11, dimension) for dimension in shape), device="cuda")
    start = (coordinates - window // 2).clamp_min(0).minimum(torch.tensor(shape, device="cuda") - window)
    mask = ((coordinates[None] >= start[:, None]) & (coordinates[None] < start[:, None] + window)).all(-1)
    with sdpa_kernel(SDPBackend.MATH):
        expected = (
            torch.nn.functional.scaled_dot_product_attention(
                *(tensor.flatten(1, 3).transpose(1, 2).float() for tensor in (query, key, value)),
                attn_mask=mask,
                scale=1.0,
            )
            .transpose(1, 2)
            .reshape(query.shape)
        )
    actual = na3d(query, key, value, kernel_size=(11, 11, 11), scale=1.0).float()

    assert actual.isfinite().all()
    assert float((actual - expected).norm() / expected.norm()) < 0.005
    torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.025)


_MORE_THAN_2_31_ELEMENTS_CHECK = """
import math
import resource

import torch

from vllm_omni.diffusion.models.ltx2.ops.na3d import na3d

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
shape = (1, 80, 272, 480, 4, 64)
assert math.prod(shape) > 2**31 > math.prod(shape) // shape[4]
with torch.inference_mode():
    generator = torch.Generator(device="cuda").manual_seed(0)
    query, key, value = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)]
    expected = torch.empty_like(query)
    for head in range(shape[4]):
        expected[..., head : head + 1, :] = na3d(
            *(tensor[..., head : head + 1, :].contiguous() for tensor in (query, key, value)),
            kernel_size=(11, 11, 11),
        )
    actual = na3d(query, key, value, kernel_size=(11, 11, 11))
    torch.cuda.synchronize()
assert torch.equal(actual, expected)
"""


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_triton_na3d_handles_more_than_2_31_elements_on_rocm():
    result = subprocess.run([sys.executable, "-c", _MORE_THAN_2_31_ELEMENTS_CHECK], capture_output=True, text=True)
    assert result.returncode == 0, f"exit code {result.returncode}:\n{result.stderr[-3000:]}"
