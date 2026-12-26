# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check local MX weight preparation against an independent CPU decode."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms.npu.quant.mx_weight import GroupedMXWeightSpec

pytestmark = [
    pytest.mark.advanced_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]

pytest.importorskip("torch_npu")


def _decode(data, scale, method):
    if method == "mxfp4":
        codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2).long()
        table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        values = table[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    else:
        values = data.float()
    return values * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=-1)


@pytest.mark.parametrize("method,alg", [("mxfp8", 0), ("mxfp4", 0), ("mxfp4", 2)])
def test_grouped_mx_weight_on_a5(method, alg):
    from vllm_omni.platforms.npu import is_a5

    if not is_a5():
        pytest.skip("MX weights require Ascend 950")

    spec = GroupedMXWeightSpec(method, scale_alg=alg, act_quant="fp8")
    x = torch.randn(3, 128, 64, generator=torch.Generator().manual_seed(42)).transpose(1, 2)
    x = (x * torch.tensor([0.125, 1.0, 8.0])[:, None, None]).bfloat16()
    local = x.to("npu")
    data, scales = spec.prepare(local)
    assert (data.shape, scales.shape) == spec.storage_shapes(tuple(x.shape))
    assert data.dtype == (torch.uint8 if method == "mxfp4" else torch.float8_e4m3fn)
    assert scales.dtype == torch.uint8
    for group in range(len(x)):
        w, s = spec.prepare(local[group])
        assert torch.equal(w.view(torch.uint8).cpu(), data[group].view(torch.uint8).cpu())
        assert torch.equal(s.cpu(), scales[group].cpu())

    decoded = _decode(data.cpu(), scales.cpu(), method)
    relative_error = (decoded - x.float()).flatten(1).norm(dim=1) / x.float().flatten(1).norm(dim=1)
    assert (relative_error < (0.16 if method == "mxfp4" else 0.04)).all(), relative_error
    if method == "mxfp4":
        w4a4 = GroupedMXWeightSpec(method, scale_alg=alg, act_quant="fp4")
        data_a4, scales_a4 = w4a4.prepare(local)
        assert torch.equal(data_a4.cpu(), data.cpu())
        assert torch.equal(scales_a4.cpu(), scales.cpu())
        offline = GroupedMXWeightSpec(method, offline=True)
        loaded, loaded_scales = offline.prepare(data, scales)
        assert loaded.data_ptr() == data.data_ptr()
        assert loaded_scales.data_ptr() == scales.data_ptr()
