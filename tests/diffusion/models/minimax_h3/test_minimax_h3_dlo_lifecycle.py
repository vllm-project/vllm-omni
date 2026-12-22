# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _OffloadAbort(BaseException):
    pass


def _legacy_distributed_offload_config() -> SimpleNamespace:
    return SimpleNamespace(
        diffusion_offload_config=None,
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
        dlo_resident_layers=0,
        dlo_host_registration_limit_gib=0.0,
        host_weight_runtime_mode="disabled",
        pin_cpu_memory=True,
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )


def test_no_allgather_example_selects_distributed_backend():
    from examples.offline_inference.minimax_h3.dlo_lifecycle import engine_kwargs
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.offloader.base import OffloadConfig
    from vllm_omni.diffusion.offloader.config import OffloadStrategy

    args = SimpleNamespace(
        model="/fake/MiniMax-H3/FL2VA",
        mode="dlo-no-allgather",
        dp_size=2,
        tp_size=2,
        batch_wait_ms=500.0,
        init_timeout=1800.0,
    )
    kwargs = engine_kwargs(args)
    od_config = OmniDiffusionConfig(
        enable_distributed_layerwise_offload=kwargs["enable_distributed_layerwise_offload"],
        dlo_use_allgather=kwargs["dlo_use_allgather"],
        dlo_resident_layers=kwargs["dlo_resident_layers"],
        parallel_config=DiffusionParallelConfig(data_parallel_size=kwargs["data_parallel_size"]),
    )

    config = OffloadConfig.from_od_config(od_config)

    assert config.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
    assert config.dlo_resident_layers == 0
    assert not config.uses_allgather("dit")
    assert config.chunk_size_bytes == 64 * 1024 * 1024


@pytest.fixture
def encoder():
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

    model = object.__new__(MiniMaxH3Qwen3VLEncoder)
    torch.nn.Module.__init__(model)
    model.device_target = torch.device("cpu")
    model.vision = torch.nn.Module()
    model.vision.patch_embed = torch.nn.Linear(2, 2)
    model.vision.blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(2))
    model.text_model = torch.nn.Module()
    model.text_model.block_offloader = None
    model.text_model.embed_tokens = torch.nn.Embedding(4, 2)
    model.text_model.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(4))
    return model


def test_encoder_non_block_children_use_one_shared_snapshot_stager(encoder, monkeypatch, mocker):
    from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module

    hook = mocker.Mock()
    hook.pin_memory = False
    encoder._omni_layerwise_hooks = [hook]
    encoder._omni_layerwise_enabled = True
    cache = mocker.Mock()
    encoder.set_omni_component_cache(cache)
    stager = mocker.Mock()
    stager_cls = mocker.Mock(return_value=stager)
    monkeypatch.setattr(encoder_module, "PinnedModuleStager", stager_cls)

    encoder.load_to_device()
    encoder.offload_to_cpu()

    stager_cls.assert_called_once_with(
        [encoder.vision.patch_embed, encoder.text_model.embed_tokens],
        torch.device("cpu"),
        pin_memory=False,
        cache_retention=cache,
    )
    stager.load.assert_called_once_with()
    stager.offload.assert_called_once_with()
    hook.offload_layer.assert_called_once_with()


@pytest.mark.parametrize("dit_transfer", ["rank-local", "allgather"])
@pytest.mark.parametrize("count", [2, 4])
@torch.inference_mode()
def test_encoder_resident_layers_survive_repeated_staging(encoder, monkeypatch, dit_transfer, count):
    from tests.diffusion.offloader.helpers import _SingleBlockModel, patch_offload_runtime
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
    from vllm_omni.diffusion.offloader import DistributedLayerwiseOffloadBackend, LayerWiseOffloadBackend, OffloadConfig
    from vllm_omni.platforms import current_omni_platform

    patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
    pipeline = object.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.text_encoder = encoder
    pipeline.transformer = _SingleBlockModel()
    pipeline.vae = torch.nn.Identity()
    pipeline.od_config = SimpleNamespace(
        dlo_chunk_size_mb=64,
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit", "text_encoder"],
            "pin_memory": False,
            "layer_options": {"dit": {"weight_transfer": dit_transfer}, "text_encoder": {"resident_layers": count}},
        },
    )
    config = OffloadConfig.from_od_config(pipeline.od_config)
    backend_cls = DistributedLayerwiseOffloadBackend if dit_transfer == "allgather" else LayerWiseOffloadBackend
    backend = backend_cls(config, encoder.device_target)
    layers = encoder.text_model.layers

    def encode(ids):
        x = encoder.text_model.embed_tokens(ids)
        for layer in layers:
            x = layer(x)
        return x

    weights = {name: p.clone() for name, p in encoder.named_parameters()}
    samples = [(ids, encode(ids)) for ids in (torch.tensor([0, 1]), torch.tensor([2, 3]))]
    backend.enable(pipeline)
    try:
        for ids, output in samples:
            with pipeline._component_on_device(encoder):
                assert encoder._omni_non_block_stager.loaded
                assert torch.equal(encode(ids), output)
            assert not encoder._omni_non_block_stager.loaded
            for index, layer in enumerate(layers[:count]):
                assert layer.weight.untyped_storage().nbytes() > 0
                assert torch.equal(layer.weight, weights[f"text_model.layers.{index}.weight"])
            for layer in (*encoder.vision.blocks, *layers[count:]):
                assert layer.weight.untyped_storage().nbytes() == 0
    finally:
        backend.disable()

    for name, p in encoder.named_parameters():
        assert torch.equal(p, weights[name])


def test_manual_component_failure_forces_retained_cache_release(mocker):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = _legacy_distributed_offload_config()
    pipeline._model_cpu_offload_modules = []
    pipeline._dlo_component_cache = mocker.Mock()
    component = mocker.Mock()
    component.offload_to_cpu.side_effect = _OffloadAbort("offload failed")

    with pytest.raises(RuntimeError, match="component failed"):
        with pipeline._component_on_device(component):
            raise RuntimeError("component failed")

    component.load_to_device.assert_called_once_with()
    component.offload_to_cpu.assert_called_once_with()
    pipeline._dlo_component_cache.release_if_needed.assert_called_once_with(force=True)


def test_manual_component_offload_failure_forces_retained_cache_release(mocker):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = _legacy_distributed_offload_config()
    pipeline._model_cpu_offload_modules = []
    pipeline._dlo_component_cache = mocker.Mock()
    component = mocker.Mock()
    component.offload_to_cpu.side_effect = [None, _OffloadAbort("offload failed")]

    with pipeline._component_on_device(component):
        pass
    with pytest.raises(_OffloadAbort, match="offload failed"):
        with pipeline._component_on_device(component):
            pass

    assert component.load_to_device.call_count == 2
    assert component.offload_to_cpu.call_count == 2
    pipeline._dlo_component_cache.release_if_needed.assert_called_once_with(force=True)
