# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Behavior of the process-wide structure context and its meta postchecks."""

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError
from vllm_omni.diffusion.weight_management.loader.context import StructureContext, current_context

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_registration_preserves_parameter_identity_attrs_and_ties():
    class SpecialParameter(nn.Parameter):
        pass

    original = nn.Module.register_parameter
    with StructureContext() as context:
        parameter = SpecialParameter(torch.ones(2), requires_grad=False)
        parameter.weight_loader = object()
        loader = parameter.weight_loader
        model = nn.Module()
        model.first = parameter
        model.second = parameter
        model.register_buffer("buffer", torch.ones(2))
        assert model.first is parameter is model.second
        assert type(parameter) is SpecialParameter
        assert parameter.is_meta and not parameter.requires_grad
        assert parameter.weight_loader is loader
        assert model.buffer.device.type == "cpu"
        assert current_context() is context
        with pytest.raises(LifecycleError, match="already"):
            StructureContext().__enter__()
        context.seal()
        assert nn.Module.register_parameter is original
    assert current_context() is None
    assert nn.Module.register_parameter is original


def test_movement_keeps_devices_but_applies_dtype_and_memory_format():
    original = nn.Module.to
    with StructureContext():
        model = nn.Conv2d(2, 2, 3)
        model.register_buffer("buffer", torch.ones(1))
        parameter = model.weight
        assert model.to("cuda", dtype=torch.float64, memory_format=torch.channels_last) is model
        assert model.weight.is_meta and model.weight.dtype == torch.float64
        assert model.weight.is_contiguous(memory_format=torch.channels_last)
        assert model.buffer.device.type == "cpu" and model.buffer.dtype == torch.float64
        assert model.cuda() is model.cpu()
        model.to(torch.empty(0, dtype=torch.float32))
        assert model.weight.dtype == torch.float32
        with pytest.raises(ConstructionError, match="to_empty"):
            model.to_empty(device="cpu")
        assert parameter.shape == model.weight.shape
    assert nn.Module.to is original


def test_registration_containers_and_failure_restore():
    original = nn.Module.register_parameter
    with pytest.raises(ValueError, match="constructor"):
        with StructureContext():
            parameters = nn.ParameterList([nn.Parameter(torch.ones(1))])
            mapping = nn.ParameterDict({"p": nn.Parameter(torch.ones(1))})
            assert parameters[0].is_meta and mapping["p"].is_meta
            raise ValueError("constructor")
    assert nn.Module.register_parameter is original
    assert current_context() is None


def test_sealed_context_rejects_reentry_and_double_sealing():
    context = StructureContext()
    with context:
        context.seal()
        with pytest.raises(LifecycleError):
            context.seal()
    context.close()
    with pytest.raises(LifecycleError):
        context.__enter__()


def test_default_dtype_context_does_not_materialize_registered_parameters():
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with StructureContext():
            model = nn.Linear(2, 2)
            model.register_buffer("buffer", torch.ones(2))
            assert model.weight.is_meta and model.weight.dtype == torch.float64
            assert model.buffer.device.type == "cpu" and model.buffer.dtype == torch.float64
    finally:
        torch.set_default_dtype(original)


@pytest.mark.parametrize("preserve_vllm", [False, True])
def test_transformers_helpers_materialize_only_outside_structure(preserve_vllm, tmp_path):
    from vllm_omni.diffusion.models.utils import (
        create_transformers_model,
        create_transformers_model_with_vllm_linears,
    )

    class ConfigurableEmbedding:
        @classmethod
        def from_config(cls, config, **kwargs):
            return nn.Embedding(4, 2)

    od_config = OmniDiffusionConfig(
        model=str(tmp_path), model_class_name="TinyPipeline", dtype=torch.float32, quantization_config=None
    )

    def construct():
        if preserve_vllm:
            return create_transformers_model_with_vllm_linears(
                ConfigurableEmbedding, None, None, torch.float32, torch.device("cpu")
            )
        return create_transformers_model(
            ConfigurableEmbedding,
            od_config,
            None,
            device=torch.device("cpu"),
        )

    with StructureContext():
        assert construct().weight.is_meta
    assert construct().weight.device.type == "cpu"
