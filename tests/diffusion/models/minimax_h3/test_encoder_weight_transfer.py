# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.models.minimax_h3.encoder_config import EncoderWeightTransfer, encoder_weight_transfer
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.offloader.config import OffloadStrategy
from vllm_omni.diffusion.offloader.module_residency import BoundedAllocatorCache

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "config,expected",
    [
        (None, "off"),
        ({}, "off"),
        ({"encoder_weight_transfer": "off"}, "off"),
        ({"encoder_weight_transfer": "packed"}, "packed"),
    ],
)
def test_transfer_modes(config, expected):
    assert encoder_weight_transfer(config) is EncoderWeightTransfer(expected)


@pytest.mark.parametrize(
    "value,error", [("invalid", ValueError), ("PACKED", ValueError), (None, TypeError), (True, TypeError)]
)
def test_invalid_transfer_modes(value, error):
    with pytest.raises(error, match="encoder_weight_transfer"):
        encoder_weight_transfer({"encoder_weight_transfer": value})


@pytest.mark.parametrize("unsupported", ["cpu", "external_encoder", "no_layer_offload", "unselected_encoder"])
def test_pipeline_rejects_unsupported_transfer_before_loading_weights(mocker, unsupported):
    mocker.patch.object(
        pipeline_minimax_h3, "get_local_device", return_value=mocker.Mock(type="cpu" if unsupported == "cpu" else "npu")
    )
    mocker.patch.object(pipeline_minimax_h3, "offload_streams_blocks", return_value=unsupported != "no_layer_offload")
    mocker.patch.object(
        pipeline_minimax_h3, "should_offload_component", return_value=unsupported != "unselected_encoder"
    )
    config = mocker.Mock(
        parallel_config=mocker.Mock(cfg_parallel_size=1),
        diffusion_attention_schedule=None,
        additional_config={"encoder_weight_transfer": "packed"},
        model_loaded={"text_encoder": unsupported != "external_encoder"},
        diffusion_offload_config={"mode": "layer", "components": ["dit"]},
    )
    with pytest.raises(ValueError, match="local MiniMax-H3 NPU text encoder selected for layer offload"):
        MiniMaxH3Pipeline(od_config=config)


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


@pytest.mark.parametrize("layerwise,supplied_cache", [(True, False), (False, True)])
def test_prepare_packed_offload_reuses_cache_and_selects_modules(mocker, encoder, layerwise, supplied_cache):
    cache = mocker.Mock(spec=BoundedAllocatorCache)
    factory = mocker.patch.object(encoder_module, "BoundedAllocatorCache", return_value=cache)
    stager = mocker.patch.object(encoder_module, "PinnedModuleStager", return_value=mocker.Mock(pack_by_dtype=True))
    encoder._omni_layerwise_enabled = layerwise
    encoder._omni_layerwise_hooks = [mocker.Mock(pin_memory=False)] if layerwise else []
    if supplied_cache:
        encoder.set_omni_component_cache(cache)

    encoder.prepare_packed_offload()
    encoder.prepare_packed_offload()

    modules = [encoder.vision.patch_embed, encoder.text_model.embed_tokens]
    if not layerwise:
        modules += [*encoder.vision.blocks, *encoder.text_model.layers]
    stager.assert_called_once_with(
        modules, encoder.device_target, pin_memory=not layerwise, cache_retention=cache, pack_by_dtype=True
    )
    assert factory.call_count == int(not supplied_cache)
    assert encoder._omni_component_cache is cache


def test_prepare_packed_offload_rejects_existing_non_packed_stager(mocker, encoder):
    encoder._omni_non_block_stager = mocker.Mock(pack_by_dtype=False)
    with pytest.raises(RuntimeError, match="packed encoder offload must be prepared"):
        encoder.prepare_packed_offload()


@pytest.mark.parametrize(
    "mode,strategy,legacy,selected,expected",
    [
        ("packed", OffloadStrategy.LAYER_WISE, True, False, True),
        ("packed", OffloadStrategy.LAYER_WISE, False, True, True),
        ("off", OffloadStrategy.LAYER_WISE, False, True, False),
        ("off", OffloadStrategy.DISTRIBUTED_LAYER_WISE, False, True, True),
        ("off", OffloadStrategy.SUBMODULE, False, False, False),
    ],
)
def test_component_cache_registration_and_packed_failure_cleanup(
    mocker, encoder, mode, strategy, legacy, selected, expected
):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = encoder.device_target
    pipeline._encoder_weight_transfer = EncoderWeightTransfer(mode)
    pipeline.text_encoder = encoder
    pipeline.video_vae, pipeline.audio_vae = mocker.Mock(), mocker.Mock()
    cache = mocker.Mock(spec=BoundedAllocatorCache)
    factory = mocker.patch.object(pipeline_minimax_h3, "BoundedAllocatorCache", return_value=cache)
    mocker.patch.object(pipeline_minimax_h3, "should_offload_component", return_value=selected)
    mocker.patch.object(pipeline_minimax_h3, "resolve_offload_strategy", return_value=strategy)
    pipeline._init_component_cache(mocker.Mock(), legacy_manual_components=legacy)

    assert factory.call_count == int(expected)
    assert pipeline._dlo_component_cache is (cache if expected else None)
    assert getattr(encoder, "_omni_component_cache", None) is (cache if expected else None)
    for component in (pipeline.video_vae, pipeline.audio_vae):
        assert component.set_omni_component_cache.call_args_list == (
            [mocker.call(cache)] if expected and legacy else []
        )
    if mode == "packed":
        stager = mocker.patch.object(encoder_module, "PinnedModuleStager")
        encoder.prepare_packed_offload()
        assert stager.call_args.kwargs["cache_retention"] is cache
        pipeline._model_cpu_offload_modules = []
        pipeline._uses_manual_component_offload = mocker.Mock(return_value=True)
        with pytest.raises(RuntimeError, match="encode failed"):
            with pipeline._component_on_device(encoder):
                raise RuntimeError("encode failed")
        stager.return_value.offload.assert_called_once_with()
        cache.release_if_needed.assert_called_once_with(force=True)


def test_default_layerwise_staging_preserves_unpacked_policy(mocker, encoder):
    encoder._omni_layerwise_enabled = True
    encoder._omni_layerwise_hooks = []
    factory = mocker.patch.object(encoder_module, "BoundedAllocatorCache")
    stager = mocker.patch.object(encoder_module, "PinnedModuleStager")
    encoder.load_to_device()
    factory.assert_not_called()
    assert stager.call_args.kwargs.get("cache_retention") is None
    assert not stager.call_args.kwargs.get("pack_by_dtype", False)
    stager.return_value.load.assert_called_once_with()
