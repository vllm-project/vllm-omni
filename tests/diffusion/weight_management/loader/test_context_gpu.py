# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real CUDA default-device construction preserves meta parameters and live buffers."""

import pytest
import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


def test_outer_cuda_default_device_preserves_structure_and_restores_patches():
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 1:
        pytest.skip("requires an allocated CUDA device")
    device = current_omni_platform.get_torch_device(0)

    class SpecialParameter(nn.Parameter):
        pass

    originals = (nn.Module.register_parameter, nn.Module.to, nn.Module.cuda, torch.load)
    with torch.device(device), set_default_torch_dtype(torch.float64):
        with StructureContext():
            parameter = SpecialParameter(torch.ones(2), requires_grad=False)
            parameter.weight_loader = object()
            weight_loader = parameter.weight_loader
            model = nn.Module()
            model.weight = parameter
            model.alias = parameter
            model.register_buffer("buffer", torch.ones(2))
            assert type(model.weight) is SpecialParameter
            assert model.weight is model.alias is parameter
            assert model.weight.is_meta and model.weight.dtype == torch.float64
            assert model.weight.weight_loader is weight_loader and not model.weight.requires_grad
            assert model.buffer.device == device
            assert model.to("cpu", dtype=torch.float32) is model
            assert model.weight.is_meta and model.weight.dtype == torch.float32
            assert model.buffer.device == device and model.buffer.dtype == torch.float32
            assert model.cuda() is model.cpu() is model
            assert model.weight.is_meta
    assert (nn.Module.register_parameter, nn.Module.to, nn.Module.cuda, torch.load) == originals
