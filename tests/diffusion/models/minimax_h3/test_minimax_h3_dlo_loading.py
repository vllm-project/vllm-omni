# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check MiniMax-H3's generic DLO checkpoint and staged component loading."""

import json
import weakref
from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.fixture
def tiny_h3_partition(tmp_path, monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    class TinyDiT(nn.Module):
        _layerwise_offload_blocks_attrs = ["blocks"]

        def __init__(self, *args, **kwargs):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16) for _ in range(3)])

    def make_encoder(*args, **kwargs):
        encoder = nn.Module()
        encoder.vision = nn.Module()
        encoder.vision.blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16) for _ in range(2)])
        encoder.text_model = nn.Module()
        encoder.text_model.layers = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16) for _ in range(2)])
        encoder.set_omni_component_cache = MagicMock()
        encoder.load_to_device = MagicMock()
        encoder.offload_to_cpu = MagicMock()
        return encoder

    partition = tmp_path / "FL2VA"
    partition.mkdir()
    (partition / "model_index.json").write_text('{"_minimax_h3": {"partition": "fl2va"}}')
    (partition / "text_encoder").mkdir()
    (partition / "text_encoder" / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    monkeypatch.setattr(module, "get_local_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True, is_npu=lambda: False))
    monkeypatch.setattr(module, "MiniMaxH3DiTModel", TinyDiT)
    monkeypatch.setattr(module, "MiniMaxH3Qwen3VLEncoder", make_encoder)
    monkeypatch.setattr(module, "MiniMaxH3VideoVAE", MagicMock())
    monkeypatch.setattr(module, "MiniMaxH3AudioVAE", MagicMock())
    monkeypatch.setattr(module.Qwen2TokenizerFast, "from_pretrained", MagicMock())
    monkeypatch.setattr(module.Qwen3VLProcessor, "from_pretrained", MagicMock())
    return partition


@pytest.fixture
def rank_local_components():
    return {
        "mode": "layer",
        "components": ["dit", "text_encoder"],
        "layer_options": {
            "dit": {"weight_transfer": "rank-local", "resident_layers": 1},
            "text_encoder": {"weight_transfer": "rank-local"},
        },
    }


@pytest.mark.cpu
def test_minimax_h3_rank_local_dlo_preserves_dit_source_and_encoder_ownership(tiny_h3_partition, rank_local_components):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
    from vllm_omni.diffusion.offloader import OffloadConfig, resolve_offload_plan

    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=True,
        diffusion_offload_config=rank_local_components,
    )
    pipeline = module.MiniMaxH3Pipeline(od_config=config)
    assert pipeline._requires_checkpoint_mmap
    assert [source.prefix for source in pipeline.weights_sources] == ["transformer.", "text_encoder."]
    assert all(param.is_meta for param in pipeline.parameters())
    assert pipeline.video_vae is pipeline.audio_vae is None
    media = SimpleNamespace(images=[], videos=[torch.zeros((1, 32, 32, 3))])
    assert pipeline._predict_visual_condition_shapes(media) == ()
    assert len(pipeline._file_backed_vae_factories) == 2
    module.MiniMaxH3VideoVAE.assert_not_called()
    module.MiniMaxH3AudioVAE.assert_not_called()
    plan = resolve_offload_plan(pipeline, OffloadConfig.from_od_config(config))
    blocks = tuple(pipeline.transformer.blocks)
    assert plan.dits[0].stacks[0].resident == blocks[:1]
    assert plan.dits[0].stacks[0].streaming == blocks[1:]
    assert plan.encoders[0].one_shot and plan.encoders[0].stacks
    assert not plan.vaes


@pytest.mark.cpu
def test_rank_local_dlo_preserves_staged_vae_dtype_and_profiling(tiny_h3_partition, rank_local_components, monkeypatch):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
    from vllm_omni.diffusion.profiler import diffusion_pipeline_profiler as profiler
    from vllm_omni.metrics.utils import extract_diffusion_vae_decode_ms

    class Decoder(nn.Module):
        def decode_latent(self, latent):
            return latent

    def make_decoder(*args, **kwargs):
        assert torch.get_default_dtype() == config.dtype
        return Decoder()

    module.MiniMaxH3VideoVAE.side_effect = make_decoder
    module.MiniMaxH3AudioVAE.side_effect = make_decoder
    monkeypatch.setattr(profiler, "_sync_if_useful", lambda: None)
    monkeypatch.setattr(profiler, "time", SimpleNamespace(perf_counter=count().__next__))
    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        dtype=torch.bfloat16,
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=True,
        diffusion_offload_config=rank_local_components,
        enable_diffusion_pipeline_profiler=True,
    )
    pipeline = module.MiniMaxH3Pipeline(od_config=config)
    monkeypatch.setattr(pipeline, "_release_stage_cache", lambda: None)
    latent = torch.zeros(1)
    for expected_seconds in (1, 2):
        with pipeline._file_backed_vaes():
            assert torch.get_default_dtype() == latent.dtype
            video, audio = weakref.ref(pipeline.video_vae), weakref.ref(pipeline.audio_vae)
            pipeline.video_vae.decode_latent(latent)
            pipeline.audio_vae.decode_latent(latent)

        assert video() is audio() is None
        assert pipeline.stage_durations == {
            "MiniMaxH3Pipeline.video_vae.decode_latent": expected_seconds,
            "MiniMaxH3Pipeline.audio_vae.decode_latent": expected_seconds,
        }
        assert extract_diffusion_vae_decode_ms(pipeline) == 2000 * expected_seconds


@pytest.mark.cpu
@pytest.mark.parametrize("compact", [True, False])
def test_rank_local_dlo_dit_only_keeps_encoder_and_vae_loading(tiny_h3_partition, compact, rank_local_components):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    rank_local_components["components"] = ["dit"]
    del rank_local_components["layer_options"]["text_encoder"]
    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=True,
        enable_distributed_layerwise_offload=not compact,
        dlo_use_allgather=compact,
        diffusion_offload_config=rank_local_components if compact else None,
    )
    pipeline = module.MiniMaxH3Pipeline(od_config=config)
    assert all(p.is_meta for p in pipeline.transformer.parameters())
    assert not any(p.is_meta for p in pipeline.text_encoder.parameters())
    assert pipeline.video_vae is module.MiniMaxH3VideoVAE.return_value
    assert pipeline.audio_vae is module.MiniMaxH3AudioVAE.return_value


@pytest.mark.cpu
@pytest.mark.parametrize("require_direct_io", [False, True])
def test_rank_local_dlo_partial_plan_keeps_mapped_dit(
    tiny_h3_partition, monkeypatch, require_direct_io, rank_local_components
):
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.model_loader import diffusers_loader
    from vllm_omni.diffusion.model_loader.host_weight_plan import HostWeightPlan, HostWeightPlanResult
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    if require_direct_io:
        rank_local_components["checkpoint_read_backend"] = "direct_io"
    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=True,
        diffusion_offload_config=rank_local_components,
    )
    pipeline = MiniMaxH3Pipeline(od_config=config)
    dit = pipeline.transformer
    encoder = pipeline.text_encoder
    cache = pipeline._dlo_component_cache
    assert cache is not None
    encoder.set_omni_component_cache.assert_called_once_with(cache)
    assert all(p.is_meta for p in encoder.parameters())
    loader = diffusers_loader.DiffusersPipelineLoader(LoadConfig(), config)
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap", bindings={}, planned_source_prefixes=frozenset({"transformer."})
    )

    def load_encoder(model, *, sources, planned_weights):
        assert [source.prefix for source in sources] == ["text_encoder."]
        for param in model.text_encoder.parameters():
            assert param.device.type == "cpu"
            param.data.copy_(torch.full(param.shape, 7.0, dtype=torch.float32))

    monkeypatch.setattr(loader, "_init_from_load_format", lambda *args, **kwargs: pipeline)
    monkeypatch.setattr(
        diffusers_loader,
        "build_checkpoint_mmap_plan",
        lambda *args, **kwargs: HostWeightPlanResult(plan, "encoder dtype mismatch"),
    )
    monkeypatch.setattr(loader, "load_weights", load_encoder)
    monkeypatch.setattr(loader, "_apply_skip_softmax_calibration", lambda model: None)
    if require_direct_io:
        with pytest.raises(RuntimeError, match="encoder dtype mismatch"):
            loader.load_model(load_device="cpu")
        return
    model = loader.load_model(load_device="cpu")
    assert loader.take_host_weight_plan() is plan
    assert model.transformer is dit and all(p.is_meta for p in dit.parameters())
    assert model.text_encoder is not encoder
    model.text_encoder.set_omni_component_cache.assert_called_once_with(cache)
    for param in model.text_encoder.parameters():
        torch.testing.assert_close(param, torch.full(param.shape, 7.0, dtype=torch.bfloat16))


@pytest.mark.cpu
@pytest.mark.parametrize("remote_component", ["video_vae", "audio_vae"])
def test_minimax_h3_rank_local_dlo_checks_vae_trust_before_deferring_load(
    tiny_h3_partition, remote_component, rank_local_components
):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    for name in ("video_vae", "audio_vae"):
        path = tiny_h3_partition / name
        path.mkdir()
        metadata = {"latent_channels": 1, "latents_mean": [0.0], "latents_std": [1.0]}
        if name == remote_component:
            metadata["auto_map"] = {"AutoModel": "modeling_vae.VAE"}
        (path / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=False,
        diffusion_offload_config=rank_local_components,
    )
    with pytest.raises(ValueError, match=rf"{remote_component}.*--trust-remote-code"):
        module.MiniMaxH3Pipeline(od_config=config)
    module.MiniMaxH3VideoVAE.assert_not_called()
    module.MiniMaxH3AudioVAE.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("allgather", "init_kwargs"),
    [(True, {}), (False, {"force_canonical_load": True})],
)
def test_minimax_h3_standard_component_loading(tiny_h3_partition, allgather, init_kwargs):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=allgather,
    )
    pipeline = module.MiniMaxH3Pipeline(od_config=config, **init_kwargs)
    assert [source.prefix for source in pipeline.weights_sources] == ["transformer.", "text_encoder."]
    assert not any(param.is_meta for param in pipeline.parameters())
    assert pipeline.video_vae is module.MiniMaxH3VideoVAE.return_value
    assert pipeline.audio_vae is module.MiniMaxH3AudioVAE.return_value


@pytest.mark.cpu
def test_minimax_h3_yields_dlo_step_cache_and_releases_it_on_failure():
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    controller = MagicMock()
    pipeline._dlo_residency_controller = controller
    with pytest.raises(RuntimeError, match="denoise failed"), pipeline._resident_dit_layers_on_device() as cache:
        assert cache is controller.load_resident_layers.return_value
        raise RuntimeError("denoise failed")
    controller.offload_resident_layers.assert_called_once_with()
