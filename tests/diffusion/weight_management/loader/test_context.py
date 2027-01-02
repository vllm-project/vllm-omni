# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Behavior of the process-wide structure context and its meta postchecks."""

import multiprocessing

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError
from vllm_omni.diffusion.weight_management.loader.context import StructureContext, current_context

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_registration_preserves_parameter_identity_attrs_and_ties():
    class SpecialParameter(nn.Parameter):
        __slots__ = ("metadata_slot", "unset")

        def __init__(self, *args, **kwargs):
            self.metadata_slot = object()

    original = nn.Module.register_parameter
    with StructureContext() as context:
        parameter = SpecialParameter(torch.ones(2), requires_grad=False)
        parameter.weight_loader = object()
        slot = parameter.metadata_slot
        loader = parameter.weight_loader
        model = nn.Module()
        model.first = parameter
        model.register_parameter(name="second", param=parameter)
        model.register_buffer("buffer", torch.ones(2))
        assert model.first is parameter is model.second
        assert type(parameter) is SpecialParameter
        assert parameter.is_meta and not parameter.requires_grad
        assert parameter.weight_loader is loader
        assert parameter.metadata_slot is slot
        assert not hasattr(parameter, "unset")
        assert model.buffer.device.type == "cpu"
        assert current_context() is context
        with pytest.raises(LifecycleError, match="already.*reuse the outer context"):
            StructureContext().__enter__()
        context.seal()
        assert nn.Module.register_parameter is original
    assert current_context() is None
    assert nn.Module.register_parameter is original


def test_integer_parameter_subclass_stays_non_trainable():
    class QuantizedParameter(nn.Parameter):
        pass

    weight = QuantizedParameter(torch.ones(2, dtype=torch.uint8), requires_grad=False)
    with StructureContext():
        module = nn.Module()
        module.weight = weight
        assert module.weight is weight and type(weight) is QuantizedParameter
        assert weight.is_meta and weight.dtype == torch.uint8 and not weight.requires_grad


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
            model = nn.Embedding(4, 2, dtype=torch.float32)
            model.register_buffer("scale", torch.ones(2, dtype=torch.float32))
            return model

    od_config = OmniDiffusionConfig(
        model=str(tmp_path), model_class_name="TinyPipeline", dtype=torch.float32, quantization_config=None
    )

    def construct():
        if preserve_vllm:
            return create_transformers_model_with_vllm_linears(
                ConfigurableEmbedding, None, None, torch.bfloat16, torch.device("cpu")
            )
        return create_transformers_model(
            ConfigurableEmbedding,
            od_config,
            None,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )

    with StructureContext() as context:
        model = construct()
        assert model.weight.is_meta and model.weight.dtype == torch.bfloat16
        assert model.scale.device.type == "cpu" and model.scale.dtype == torch.float32
        context.seal()
        assert construct().weight.device.type == "cpu"
    materialized = construct()
    assert materialized.weight.device.type == "cpu" and materialized.weight.dtype == torch.bfloat16


def test_saved_module_methods_follow_current_construction_phase():
    layer = nn.Module()
    with StructureContext() as context:
        allocate = layer.to_empty
        register = layer.register_parameter
        context.seal()
        register("sealed", nn.Parameter(torch.ones(1)))
        assert not layer.sealed.is_meta
        allocate(device="cpu")
        layer.to_empty(device="cpu")
    register("closed", nn.Parameter(torch.ones(1)))
    assert not layer.closed.is_meta
    allocate(device="cpu")
    layer.to_empty(device="cpu")
    with StructureContext():
        register("again", nn.Parameter(torch.ones(1)))
        assert layer.again.is_meta
        with pytest.raises(ConstructionError):
            allocate(device="cpu")


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_shared_weight_container_rejected_before_registration(monkeypatch, device):
    from vllm.model_executor import parameter

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    with torch.device(device):
        weight = parameter.SharedWeightParameter(weight_loader=lambda *args: None)
    module = nn.Module()
    with pytest.raises(ConstructionError, match="SharedWeightParameter.*legacy"):
        with StructureContext():
            module.register_parameter("weight", weight)
    assert "weight" not in module._parameters
    assert weight.device.type == device
    module.register_parameter("weight", weight)
    assert module.weight is weight


def test_registration_composes_with_vllm_meta_construction():
    from vllm.model_executor.models.transformers.utils import init_on_device_without_buffers

    with StructureContext(), init_on_device_without_buffers("meta"):
        layer = nn.Linear(2, 2)
        assert layer.weight.is_meta


def _check_forked_child(load, register):
    assert current_context() is None
    assert torch.load is load
    assert nn.Module.register_parameter is register
    assert nn.Linear(2, 2).weight.device.type == "cpu"
    with StructureContext():
        assert nn.Linear(2, 2).weight.is_meta
        with pytest.raises(ConstructionError):
            torch.load("no-checkpoint")


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_fork_drops_parent_patches_and_trust():
    child = multiprocessing.get_context("fork").Process(
        target=_check_forked_child, args=(torch.load, nn.Module.register_parameter)
    )
    with StructureContext() as context:
        with context.trap.trusted():
            child.start()
            child.join(timeout=20)
            if child.is_alive():
                child.kill()
                child.join()
            assert child.exitcode == 0
        assert current_context() is context
        assert nn.Linear(2, 2).weight.is_meta
        with pytest.raises(ConstructionError):
            torch.load("no-checkpoint")
