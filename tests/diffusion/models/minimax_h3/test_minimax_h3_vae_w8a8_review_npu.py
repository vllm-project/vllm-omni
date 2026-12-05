# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn

from tests.diffusion.models.minimax_h3 import test_minimax_h3_vae_w8a8_swiglu as contracts
from tests.diffusion.models.minimax_h3 import test_minimax_h3_vae_w8a8_swiglu_npu as residency
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.vae_w8a8_swiglu import install_video_vae_w8a8_swiglu
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=1)]


@pytest.fixture
def npu():
    if not current_omni_platform.is_npu():
        pytest.skip("The W8A8 review regression requires Ascend NPU")
    torch_npu = pytest.importorskip("torch_npu")
    pytest.importorskip("mindiesd.layers._custom_ops")
    original_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT").decode()
    torch.npu.config.allow_internal_format = True
    try:
        yield torch_npu
    finally:
        torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": original_format})


@pytest.mark.parametrize("width", [16, 32])
@pytest.mark.parametrize("rows", [1, 256, 257, 1797])
def test_supported_nz_width_preserves_split_bits(npu, width, rows):
    device = torch.device("npu", torch.npu.current_device())
    torch.manual_seed(11409)
    decoder = contracts._decoder()
    ff = decoder.transformer_blocks[0].ff
    ff.w1 = nn.Linear(32, 2 * width)
    ff.w2 = nn.Linear(width, 32)
    decoder.to(device)
    install_video_vae_w8a8_swiglu(decoder)
    x = torch.randn(rows, 32, device=device, dtype=torch.float16)
    quantized, token = npu.npu_dynamic_quant(x)
    projected = npu.npu_quant_matmul(
        quantized, ff.w1.weight.T, ff.w1.scale, pertoken_scale=token, bias=ff.w1.bias, output_dtype=torch.float16
    )
    expected = npu.npu_swiglu(projected, dim=-1)
    actual = ff.w1(x)
    torch.npu.synchronize()
    assert npu.get_npu_format(ff.w1.weight) == 29
    assert actual.shape == (rows, width)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_residency_success_restores_disabled_format(npu):
    torch.npu.config.allow_internal_format = False
    residency.test_byte_storage_residency_packs_real_nz_and_preserves_output()
    assert npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"disable"
