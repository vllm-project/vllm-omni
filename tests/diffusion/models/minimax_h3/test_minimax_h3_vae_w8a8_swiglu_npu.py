# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.vae_w8a8_swiglu import _W8A8SwiGLU
from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=1)]


def test_byte_storage_residency_packs_real_nz_and_preserves_output():
    if not current_omni_platform.is_npu():
        pytest.skip("The Video VAE fusion residency contract requires Ascend NPU")
    torch_npu = pytest.importorskip("torch_npu")
    pytest.importorskip("mindiesd.layers._custom_ops")
    if not hasattr(torch.ops.mindiesd, "eagle_quant_batch_matmul_swiglu_vae"):
        pytest.skip("The paired MindIE-SD VAE operator is required")
    original_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT").decode()
    torch.npu.config.allow_internal_format = True
    try:
        device = torch.device("npu", torch.npu.current_device())
        module = _W8A8SwiGLU(nn.Linear(32, 64))
        identity = id(module.weight)
        stager = PinnedModuleStager(module, device)
        with torch.inference_mode():
            stager.load()
            assert torch_npu.get_npu_format(module.weight) == 2
            x = torch.randn(2, 3, 32, device=device, dtype=torch.float16)
            expected = module(x).cpu()
            assert torch_npu.get_npu_format(module.weight) == 29
            stager.offload()
            assert module.weight.device.type == "cpu"
            stager.load()
            actual = module(x).cpu()
            assert torch_npu.get_npu_format(module.weight) == 29
            assert id(module.weight) == identity
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
            stager.offload()
    finally:
        torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": original_format})
