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


@pytest.mark.parametrize("config", [None, {}, {"other_setting": 1}])
def test_default_preserves_original_weight_transfer(config):
    assert encoder_weight_transfer(config) is EncoderWeightTransfer.OFF


@pytest.mark.parametrize("mode", list(EncoderWeightTransfer))
def test_modes_are_resolved_without_mutating_deployment(mode):
    config = {"encoder_weight_transfer": mode.value, "other_setting": 1}
    assert encoder_weight_transfer(config) is mode
    assert config == {"encoder_weight_transfer": mode.value, "other_setting": 1}


@pytest.mark.parametrize("value", ["packed_prefetch", "prefetch", "on", "PACKED", "", "packed "])
def test_unknown_modes_are_rejected(value):
    with pytest.raises(ValueError, match="off or packed"):
        encoder_weight_transfer({"encoder_weight_transfer": value})


@pytest.mark.parametrize("value", [None, True, 1, ["packed"], {"mode": "packed"}])
def test_non_string_modes_are_rejected(value):
    with pytest.raises(TypeError, match="must be a string"):
        encoder_weight_transfer({"encoder_weight_transfer": value})


@pytest.mark.parametrize("unsupported", ["cpu", "external_encoder", "no_layer_offload", "unselected_encoder"])
def test_pipeline_rejects_unsupported_transfer_before_loading_weights(mocker, unsupported):
    mocker.patch.object(
        pipeline_minimax_h3,
        "get_local_device",
        return_value=mocker.Mock(type="cpu" if unsupported == "cpu" else "npu"),
    )
    mocker.patch.object(pipeline_minimax_h3, "offload_streams_blocks", return_value=unsupported != "no_layer_offload")
    mocker.patch.object(
        pipeline_minimax_h3, "should_offload_component", return_value=unsupported != "unselected_encoder"
    )
    config = mocker.Mock(
        parallel_config=mocker.Mock(cfg_parallel_size=1),
        diffusion_attention_schedule=None,
        additional_config={"encoder_weight_transfer": EncoderWeightTransfer.PACKED.value},
        model_loaded={"text_encoder": unsupported != "external_encoder"},
        diffusion_offload_config={"mode": "layer", "components": ["dit"]},
    )
    with pytest.raises(ValueError, match="local MiniMax-H3 NPU text encoder selected for layer offload"):
        MiniMaxH3Pipeline(od_config=config)


def _bare_layerwise_encoder(mocker):
    encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.text_model = torch.nn.Identity()
    encoder.text_model.block_offloader = None
    encoder.device_target = mocker.Mock(type="npu")
    encoder._omni_non_block_stager = None
    encoder._omni_layerwise_enabled = True
    encoder._omni_layerwise_hooks = ()
    encoder._omni_component_cache = None
    mocker.patch.object(encoder, "_omni_non_block_modules", return_value=[mocker.sentinel.module])
    return encoder


@pytest.mark.parametrize("supplied_cache", [False, True])
def test_packed_staging_reuses_supplied_cache_or_creates_bounded_policy(mocker, supplied_cache):
    existing = mocker.sentinel.component_cache if supplied_cache else None
    factory = mocker.patch.object(encoder_module, "BoundedAllocatorCache", return_value=mocker.sentinel.bounded_cache)
    stager = mocker.patch.object(encoder_module, "PinnedModuleStager")
    encoder = _bare_layerwise_encoder(mocker)
    encoder._omni_component_cache = existing
    encoder.prepare_packed_offload()
    stager.assert_called_once_with(
        [mocker.sentinel.module],
        encoder.device_target,
        pin_memory=True,
        cache_retention=existing if supplied_cache else factory.return_value,
        pack_by_dtype=True,
    )
    assert stager.call_args.kwargs["cache_retention"] is (existing if supplied_cache else factory.return_value)
    assert stager.call_args.kwargs["pack_by_dtype"] is True
    assert "retain_device_storage" not in stager.call_args.kwargs, (
        "cache reuse must not turn into live GPU weight residency"
    )
    if supplied_cache:
        factory.assert_not_called()
    else:
        factory.assert_called_once_with(encoder.device_target)
    assert encoder._omni_component_cache is (existing if supplied_cache else factory.return_value)


@pytest.mark.parametrize(
    ("mode", "strategy", "legacy_manual", "offloads_encoder", "expect_cache"),
    [
        (EncoderWeightTransfer.PACKED, OffloadStrategy.LAYER_WISE, False, True, True),
        (EncoderWeightTransfer.PACKED, OffloadStrategy.LAYER_WISE, True, False, True),
        (EncoderWeightTransfer.OFF, OffloadStrategy.LAYER_WISE, False, True, False),
        (EncoderWeightTransfer.OFF, OffloadStrategy.DISTRIBUTED_LAYER_WISE, False, True, True),
        (EncoderWeightTransfer.OFF, OffloadStrategy.SUBMODULE, False, False, False),
    ],
)
def test_pipeline_component_cache_covers_packed_encoder(
    mocker, mode, strategy, legacy_manual, offloads_encoder, expect_cache
):
    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline._encoder_weight_transfer = mode
    pipeline.text_encoder = mocker.Mock()
    pipeline.video_vae = mocker.Mock()
    pipeline.audio_vae = mocker.Mock()
    config = mocker.Mock()
    mocker.patch.object(pipeline_minimax_h3, "should_offload_component", return_value=offloads_encoder)
    mocker.patch.object(pipeline_minimax_h3, "resolve_offload_strategy", return_value=strategy)

    pipeline._init_component_cache(config, legacy_manual_components=legacy_manual)

    if not expect_cache:
        assert pipeline._dlo_component_cache is None
        pipeline.text_encoder.set_omni_component_cache.assert_not_called()
        return
    cache = pipeline._dlo_component_cache
    assert isinstance(cache, BoundedAllocatorCache) and cache.device == pipeline.device
    pipeline.text_encoder.set_omni_component_cache.assert_called_once_with(cache)
    for component in (pipeline.video_vae, pipeline.audio_vae):
        if legacy_manual:
            component.set_omni_component_cache.assert_called_once_with(cache)
        else:
            component.set_omni_component_cache.assert_not_called()


def test_packed_encoder_failure_force_releases_registered_component_cache(mocker):
    cache = mocker.Mock(spec=BoundedAllocatorCache)
    encoder = _bare_layerwise_encoder(mocker)
    encoder.set_omni_component_cache(cache)
    stager = mocker.patch.object(encoder_module, "PinnedModuleStager")
    encoder.prepare_packed_offload()
    assert stager.call_args.kwargs["cache_retention"] is cache

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._model_cpu_offload_modules = []
    pipeline._dlo_component_cache = cache
    pipeline._uses_manual_component_offload = lambda component: True
    with pytest.raises(RuntimeError, match="encode failed"):
        with pipeline._component_on_device(encoder):
            raise RuntimeError("encode failed")
    cache.release_if_needed.assert_called_once_with(force=True)


def test_default_unpacked_layerwise_staging_does_not_enable_new_cache_policy(mocker):
    factory = mocker.patch.object(encoder_module, "BoundedAllocatorCache")
    stager = mocker.patch.object(encoder_module, "PinnedModuleStager")
    encoder = _bare_layerwise_encoder(mocker)
    encoder.load_to_device()
    assert stager.call_args.kwargs["cache_retention"] is None
    assert "pack_by_dtype" not in stager.call_args.kwargs
    factory.assert_not_called()
    stager.return_value.load.assert_called_once_with()


@pytest.mark.parametrize("has_stager", [False, True])
def test_file_backed_encoder_uses_its_own_residency_path(mocker, has_stager):
    encoder = _bare_layerwise_encoder(mocker)
    offloader = mocker.Mock()
    encoder.text_model.block_offloader = offloader
    stager = mocker.Mock()
    encoder._omni_non_block_stager = stager if has_stager else None
    create_stager = mocker.patch.object(encoder_module, "PinnedModuleStager")

    encoder.load_to_device()
    encoder.offload_to_cpu()

    offloader.activate.assert_called_once_with()
    offloader.deactivate.assert_called_once_with()
    create_stager.assert_not_called()
    stager.load.assert_not_called()
    stager.offload.assert_not_called()
