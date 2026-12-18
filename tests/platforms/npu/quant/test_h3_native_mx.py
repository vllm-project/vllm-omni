# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real A5 MX kernels, activation dtypes, padding, and output chunking."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.native_mx import native_mx_linear, quantize_mx_weight
from vllm_omni.diffusion.models.minimax_h3.offline_quantization import reconstruct_mx_weight

pytestmark = [pytest.mark.advanced_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]
torch_npu = pytest.importorskip("torch_npu")
if not torch.npu.is_available() or "Ascend950" not in torch.npu.get_device_name():
    pytest.skip("H3 native MX kernels require an Ascend950 NPU", allow_module_level=True)


def _reference_matmul(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    padded_k = q.shape[1] * (2 if bits == 4 else 1)
    xp = torch.nn.functional.pad(x.reshape(-1, x.shape[-1]).bfloat16(), (0, padded_k - x.shape[-1]))
    dt = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    xq, xs = torch_npu.npu_dynamic_mx_quant(xp, dst_type=dt)
    xd = reconstruct_mx_weight(xq.cpu(), xs.cpu().reshape(xp.shape[0], -1))
    wd = reconstruct_mx_weight(q.cpu() if bits == 4 else q.cpu().view(torch.float8_e4m3fn), scale.cpu().flatten(1))
    return (xd @ wd.T).bfloat16()


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("input_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(2, 3, 24), (7, 32), (3, 64)])
@torch.inference_mode()
def test_native_mx_matches_independently_decoded_operands(bits, input_dtype, shape):
    torch.manual_seed(43)
    dev = torch.device("npu:0")
    x, bias = torch.randn(shape, dtype=input_dtype, device=dev), torch.randn(128, dtype=input_dtype, device=dev)
    q, scale = quantize_mx_weight(torch.randn(128, shape[-1], dtype=torch.bfloat16), bits, dev)
    actual = native_mx_linear(x, q, scale, bits, bias)
    expected = _reference_matmul(x, q, scale, bits).to(input_dtype) + bias.cpu()
    torch.npu.synchronize()
    assert actual.dtype == x.dtype and tuple(actual.shape) == (*shape[:-1], 128) and torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu().reshape_as(expected), expected, rtol=0.025, atol=0.125)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize(("out_features", "prefix_rows"), [(128, 7), (96768, 0)])
@torch.inference_mode()
def test_native_mx_nonuniform_weights_with_storage_offsets(bits, out_features, prefix_rows):
    torch.manual_seed(113)
    dev = torch.device("npu:0")
    x, w = torch.randn(5, 128, dtype=torch.bfloat16, device=dev), torch.randn(out_features, 128, dtype=torch.bfloat16)
    sf = torch.pow(2.0, (torch.arange(out_features) % 9 - 4).float()).bfloat16().unsqueeze(-1)
    q, scale = quantize_mx_weight(w * sf, bits, dev)
    if prefix_rows:
        q = torch.cat((torch.zeros_like(q[:prefix_rows]), q))[prefix_rows:]
        scale = torch.cat((torch.zeros_like(scale[:prefix_rows]), scale))[prefix_rows:]
        assert q.storage_offset() != 0 and q.is_contiguous()
    expected, actual = _reference_matmul(x, q, scale, bits), native_mx_linear(x, q, scale, bits, None)
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.025, atol=0.125)
