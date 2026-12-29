# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.models.minimax_h3.encoder_config import encoder_weight_transfer
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.offloader import module_residency
from vllm_omni.diffusion.offloader.module_residency import BoundedAllocatorCache
from vllm_omni.diffusion.offloader.sequential_backend import (
    SequentialOffloadHook,
    sequential_offload_staging_active,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "config,expected",
    [
        (None, False),
        ({}, False),
        ({"encoder_weight_transfer": False}, False),
        ({"encoder_weight_transfer": True}, True),
    ],
)
def test_transfer_boolean(config, expected):
    assert encoder_weight_transfer(config) is expected


@pytest.mark.parametrize("value", ["off", "packed", None, 0, 1])
def test_transfer_rejects_non_boolean(value):
    with pytest.raises(TypeError, match="encoder_weight_transfer must be a boolean"):
        encoder_weight_transfer({"encoder_weight_transfer": value})


@pytest.mark.parametrize(
    "mode,components,device,local,enabled,expected",
    [
        ("module", ["text_encoder"], "npu", True, True, True),
        ("module", ["text_encoder"], "npu", True, False, False),
        (None, [], "npu", True, True, True),
        ("module", ["dit"], "npu", True, True, False),
        ("layer", ["text_encoder"], "npu", True, True, True),
        ("layer", ["dit"], "npu", True, True, False),
        ("layer", ["text_encoder"], "npu", True, False, False),
        ("dlo", [], "npu", True, True, True),
        ("submodule", [], "npu", True, True, False),
        ("none", [], "npu", True, True, False),
        ("module", ["text_encoder"], "cuda", True, True, False),
        ("module", ["text_encoder"], "npu", False, True, False),
    ],
)
def test_pipeline_enables_only_selected_encoder(mocker, mode, components, device, local, enabled, expected):
    mocker.patch.object(pipeline_minimax_h3, "get_local_device", return_value=mocker.Mock(type=device))
    stop = RuntimeError("stop before checkpoint loading")
    mocker.patch.object(pipeline_minimax_h3, "is_minimax_h3_modular", side_effect=stop)
    config = OmniDiffusionConfig(
        parallel_config=DiffusionParallelConfig(),
        diffusion_attention_schedule=None,
        additional_config={"encoder_weight_transfer": enabled},
        model_loaded={"text_encoder": local},
        diffusion_offload_config={"mode": mode, "components": components} if mode in ("module", "layer") else None,
        enable_cpu_offload=mode is None,
        enable_distributed_layerwise_offload=mode == "dlo",
        enable_submodule_offload=mode == "submodule",
        model=None,
        revision=None,
    )
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    with pytest.raises(RuntimeError) as error:
        pipeline.__init__(od_config=config)
    assert error.value is stop
    assert pipeline._encoder_weight_transfer is expected
    assert pipeline._offload_plan.encoder_block_attrs == (
        MiniMaxH3Pipeline._offload_plan.encoder_block_attrs if local else {}
    )


@pytest.fixture
def encoder(mocker):
    obj = MiniMaxH3Qwen3VLEncoder("unused", device=torch.device("cpu"), load_model=False)
    obj.device_target = mocker.Mock(type="npu")
    obj.vision = torch.nn.Module()
    obj.vision.patch_embed = torch.nn.Linear(2, 2)
    obj.vision.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    obj.text_model = torch.nn.Module()
    obj.text_model.embed_tokens = torch.nn.Embedding(4, 2)
    obj.text_model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    obj.text_model.block_offloader = None
    return obj


def test_prepare_stages_all_weights_without_device_retention(mocker, encoder):
    cache = mocker.Mock(spec=BoundedAllocatorCache)
    mocker.patch.object(encoder_module, "BoundedAllocatorCache", return_value=cache)
    factory = mocker.patch.object(encoder_module, "PinnedModuleStager")
    assert encoder.prepare_weight_offload(pin_memory=False) is factory.return_value
    factory.assert_called_once_with(
        [
            encoder.vision.patch_embed,
            encoder.text_model.embed_tokens,
            *encoder.vision.blocks,
            *encoder.text_model.layers,
        ],
        encoder.device_target,
        pin_memory=False,
        fallback_to_pageable=True,
        cache_retention=cache,
        retain_device_storage=False,
    )


@pytest.mark.parametrize("available", [False, True])
def test_encoder_optional_pinning_preserves_pageable_masters(mocker, encoder, available):
    mocker.patch.object(module_residency, "current_omni_platform", is_rocm=lambda: False)
    mocker.patch.object(torch.Tensor, "is_pinned", return_value=False)
    mocker.patch.object(encoder_module, "is_pin_memory_available", return_value=available)
    original = [p.data_ptr() for p in encoder.parameters()]
    pin = mocker.patch.object(
        torch.Tensor,
        "pin_memory",
        side_effect=[
            encoder.vision.patch_embed.weight.detach().clone().view(torch.uint8).flatten(),
            RuntimeError("MallocHost failed"),
        ],
    )
    stager = encoder.prepare_weight_offload(pin_memory=True)
    assert pin.call_count == (2 if available else 0)
    assert [p.data_ptr() for p in encoder.parameters()] == original
    assert stager.cache_retention is not None
    assert not stager.retain_device_storage


def test_encoder_pinning_propagates_unrelated_errors(mocker, encoder):
    mocker.patch.object(module_residency, "current_omni_platform", is_rocm=lambda: False)
    mocker.patch.object(encoder_module, "is_pin_memory_available", return_value=True)
    mocker.patch.object(torch.Tensor, "is_pinned", return_value=False)
    mocker.patch.object(torch.Tensor, "pin_memory", side_effect=RuntimeError("invalid device"))
    with pytest.raises(RuntimeError, match="invalid device"):
        encoder.prepare_weight_offload(pin_memory=True)


@pytest.mark.parametrize("block_offload", [False, True])
def test_prepare_rejects_layer_offload(encoder, block_offload):
    encoder._omni_layerwise_enabled = not block_offload
    encoder.text_model.block_offloader = object() if block_offload else None
    with pytest.raises(RuntimeError, match="requires whole-component offload"):
        encoder.prepare_weight_offload(pin_memory=False)


@pytest.mark.parametrize("fail", [False, True])
def test_sequential_stager_owns_encoder_load_and_release(mocker, encoder, fail):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = encoder.device_target
    pipeline.text_encoder = encoder
    pipeline.transformer = torch.nn.Linear(2, 2)
    pipeline.video_vae, pipeline.audio_vae = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    pipeline._encoder_weight_transfer = True
    stager = mocker.Mock()
    stager.retain_device_storage = False
    prepare = mocker.patch.object(encoder, "prepare_weight_offload", return_value=stager)
    mocker.patch.object(pipeline_minimax_h3.current_omni_platform, "synchronize")
    mocker.patch.object(pipeline_minimax_h3.current_omni_platform, "get_free_memory", return_value=0)
    moves = mocker.spy(SequentialOffloadHook, "_move_params")
    pipeline.enable_omni_model_cpu_offload(device=torch.device("cpu"), pin_memory=False, use_hsdp=False)
    hook = encoder._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    assert hook._stager is stager
    assert not sequential_offload_staging_active(encoder)
    prepare.assert_called_once_with(pin_memory=False)
    hidden = torch.ones(2)
    encode = mocker.patch.object(
        encoder, "encode_ids", return_value=hidden, side_effect=RuntimeError("encode failed") if fail else None
    )
    for _ in range(2):
        if fail:
            with pytest.raises(RuntimeError, match="encode failed"):
                pipeline._encode_text_hidden(torch.arange(2), {})
        else:
            assert pipeline._encode_text_hidden(torch.arange(2), {}) is hidden
    offload = mocker.call.offload(force_cache_release=True) if fail else mocker.call.offload()
    assert stager.method_calls == [mocker.call.load(), offload] * 2
    assert encode.call_args.kwargs["return_on_device"] is True
    assert all(call.args[0] is not encoder for call in moves.call_args_list)
    pipeline.disable_omni_model_cpu_offload()
    assert encoder._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME) is None


def test_default_layerwise_staging_does_not_retain_cache(mocker, encoder):
    encoder._omni_layerwise_enabled = True
    encoder._omni_layerwise_hooks = []
    factory = mocker.patch.object(encoder_module, "BoundedAllocatorCache")
    stager = mocker.patch.object(encoder_module, "PinnedModuleStager")
    encoder.load_to_device()
    factory.assert_not_called()
    assert stager.call_args.kwargs.get("cache_retention") is None
    stager.return_value.load.assert_called_once_with()


@pytest.mark.parametrize("shared_cache", [False, True])
def test_layerwise_staging_excludes_blocks_and_reuses_cache(mocker, encoder, shared_cache):
    encoder._omni_layerwise_enabled = True
    hook = mocker.Mock(pin_memory=False)
    encoder._omni_layerwise_hooks = [hook]
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = encoder.device_target
    pipeline.text_encoder = encoder
    pipeline._encoder_weight_transfer = True
    mocker.patch.object(pipeline, "_uses_manual_component_offload", return_value=True)
    mocker.patch.object(encoder, "encode_ids")
    factory = mocker.patch.object(pipeline_minimax_h3, "BoundedAllocatorCache")
    cache = mocker.Mock() if shared_cache else factory.return_value
    pipeline._dlo_component_cache = cache if shared_cache else None
    if shared_cache:
        encoder.set_omni_component_cache(cache)
    stager = mocker.patch.object(encoder_module, "PinnedModuleStager")
    for _ in range(2):
        pipeline._encode_text_hidden(torch.arange(2), {})
    assert factory.call_count == int(not shared_cache)
    stager.assert_called_once_with(
        [encoder.vision.patch_embed, encoder.text_model.embed_tokens],
        encoder.device_target,
        pin_memory=False,
        cache_retention=cache,
    )
    assert stager.return_value.method_calls == [mocker.call.load(), mocker.call.offload()] * 2
    assert hook.offload_layer.call_count == 2


def test_staging_failure_restores_dit_and_removes_hooks(mocker, encoder):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.text_encoder = encoder
    pipeline.transformer = torch.nn.Linear(2, 2)
    pipeline.video_vae = torch.nn.Linear(2, 2)
    pipeline.audio_vae = torch.nn.Linear(2, 2)
    pipeline._encoder_weight_transfer = True
    weight = mocker.Mock()
    original = mocker.Mock(device=torch.device("cuda:0"))
    host = mocker.Mock(device=torch.device("cpu"))
    original.to.return_value = host
    host.to.return_value = original
    weight.data = original
    type(weight).device = mocker.PropertyMock(side_effect=lambda: weight.data.device)
    mocker.patch.object(pipeline.transformer, "parameters", return_value=[weight])
    mocker.patch.object(pipeline_minimax_h3.current_omni_platform, "empty_cache")

    def fail_preparation(*, pin_memory: bool) -> None:
        assert weight.data is host
        raise RuntimeError("staging failed")

    mocker.patch.object(encoder, "prepare_weight_offload", side_effect=fail_preparation)
    with pytest.raises(RuntimeError, match="staging failed"):
        pipeline.enable_omni_model_cpu_offload(device=original.device, pin_memory=False, use_hsdp=False)
    assert weight.data is original
    host.to.assert_called_once_with(original.device)
    for module in (pipeline.transformer, encoder, pipeline.video_vae, pipeline.audio_vae):
        assert module._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME) is None


@pytest.mark.parametrize("failure", ["encode", "offload", "both"])
def test_layerwise_failure_flushes_encoder_cache_and_preserves_error(mocker, encoder, failure):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = encoder.device_target
    pipeline.text_encoder = encoder
    pipeline._encoder_weight_transfer = True
    pipeline._dlo_component_cache = None
    encoder._omni_layerwise_enabled = True
    encoder._omni_layerwise_hooks = []
    mocker.patch.object(pipeline, "_uses_manual_component_offload", return_value=True)
    cache = mocker.patch.object(pipeline_minimax_h3, "BoundedAllocatorCache").return_value
    stager = mocker.patch.object(encoder_module, "PinnedModuleStager")
    encode = mocker.patch.object(encoder, "encode_ids")
    encode_error = RuntimeError("encode failed")
    offload_error = RuntimeError("offload failed")
    if failure != "offload":
        encode.side_effect = encode_error
    if failure != "encode":
        stager.return_value.offload.side_effect = offload_error
    with pytest.raises(RuntimeError) as error:
        pipeline._encode_text_hidden(torch.arange(2), {})
    assert error.value is (offload_error if failure == "offload" else encode_error)
    assert stager.call_args.kwargs["cache_retention"] is cache
    cache.release_if_needed.assert_called_once_with(force=True)
    encode.side_effect = None
    stager.return_value.offload.side_effect = None
    pipeline._encode_text_hidden(torch.arange(2), {})
    assert stager.call_count == 1
    assert cache.release_if_needed.call_count == 1
