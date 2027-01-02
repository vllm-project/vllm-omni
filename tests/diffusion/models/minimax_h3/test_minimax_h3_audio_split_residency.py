# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression coverage for audio encoder-component staging."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE, _VAEPartProxy
from vllm_omni.diffusion.offloader import module_residency
from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderMediaInput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def cpu_residency_runtime(monkeypatch, mocker):
    platform = module_residency.current_omni_platform
    stream = mocker.Mock()

    @contextmanager
    def use_stream(_stream):
        yield

    monkeypatch.setattr(platform, "Stream", lambda: stream)
    monkeypatch.setattr(platform, "Event", mocker.Mock())
    monkeypatch.setattr(platform, "current_stream", lambda: stream)
    monkeypatch.setattr(platform, "stream", use_stream)
    monkeypatch.setattr(platform, "empty_cache", mocker.Mock())
    monkeypatch.setattr(platform, "synchronize", mocker.Mock())


class _AudioModel(nn.Module):
    def __init__(self, *, projection: bool = True):
        super().__init__()
        self.decoder = nn.Linear(8, 8)
        self.decoder.register_buffer("filter", torch.ones(8))
        self.encoder = nn.Linear(4, 4)
        if projection:
            self.pre_block = nn.Linear(4, 4)
            self.pre_block.register_buffer("scale", torch.ones(4))
        self.mean_proj = nn.Linear(4, 4)
        self.preprocess_proj = nn.Linear(4, 4)
        self.logs_proj = nn.Linear(4, 4)
        self.dec_in_proj = nn.Linear(4, 4)


@pytest.mark.parametrize("alias", [False, True])
def test_encode_only_loads_retained_children(tmp_path, mocker, alias):
    class CheckpointModel(_AudioModel):
        def __init__(self, **kwargs):
            super().__init__()
            if alias:
                self.preprocess_proj = self.pre_block

    source = SimpleNamespace(
        DacAudioVAE=CheckpointModel,
        _load_yaml=lambda path: {"model_config": {"decoder_dim": 8, "vae_latent_channels": 4}},
    )
    mocker.patch.object(vae_module, "get_class_from_dynamic_module", return_value=lambda model: model)
    mocker.patch.object(vae_module, "importlib").import_module.return_value = source
    config = {
        "auto_map": {"AutoModel": "audio.Component"},
        "source_config_path": "config.yaml",
        "source_metadata_path": "metadata.json",
        "source_safetensors_path": "audio.safetensors",
    }
    kwargs = {
        "encoder_rates": [2],
        "decoder_rates": [2],
        "attn_proj": False,
        "decoder_type": "test",
        "sample_rate": 32000,
    }
    (tmp_path / "metadata.json").write_text(json.dumps({"metadata": {"kwargs": kwargs}}))
    weights = {key: torch.ones_like(tensor) for key, tensor in CheckpointModel().state_dict().items()}
    save_file(weights, tmp_path / "audio.safetensors")

    model = vae_module._load_audio_vae_encoder(str(tmp_path), config)

    expected = {k: v for k, v in weights.items() if not k.startswith(("decoder.", "dec_in_proj.", "logs_proj."))}
    torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)


class _Remote(nn.Module):
    def __init__(self, *, projection: bool = True):
        super().__init__()
        self.model = _AudioModel(projection=projection)


def _vae(
    *,
    projection: bool = True,
    root_buffer: bool = False,
    extra_remote_child: bool = False,
    encode_only: bool = False,
    tied_storage: bool = False,
    extra_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
    parameterless_encoder: bool = False,
):
    vae = object.__new__(MiniMaxH3AudioVAE)
    nn.Module.__init__(vae)
    vae.remote = _Remote(projection=projection)
    vae.model = vae.remote.model
    if parameterless_encoder:
        vae.model.encoder = nn.Identity()
    if extra_remote_child:
        vae.remote.projection = nn.Linear(4, 4)
    if root_buffer:
        vae.model.register_buffer("root", torch.ones(1))
    if encode_only:
        del vae.model.decoder
    if tied_storage:
        vae.model.decoder.weight = nn.Parameter(vae.model.encoder.weight.detach())
    if extra_buffers is not None:
        encoder_buffer, decoder_buffer = extra_buffers
        vae.model.encoder.register_buffer("extra", encoder_buffer)
        vae.model.decoder.register_buffer("extra", decoder_buffer)
    vae._device_target = torch.device("cpu")
    vae._pin_memory = False
    vae._stager = vae._encoder_stager = vae._decoder_stager = None
    vae._build_residency_stagers(torch.device("cpu"))
    vae.encoder_component = _VAEPartProxy(vae, "encoder")
    return vae


def _pointer(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage().data_ptr()


@pytest.mark.parametrize("projection", [False, True])
def test_encoder_load_preserves_all_decoder_storage(projection):
    vae = _vae(projection=projection)
    modules = [vae.model.decoder, vae.model.dec_in_proj, vae.model.logs_proj]
    decoder = [tensor for module in modules for tensor in (*module.parameters(), *module.buffers())]
    pointers = [_pointer(tensor) for tensor in decoder]
    encoder_pointer = _pointer(vae.model.encoder.weight)
    mean_pointer = _pointer(vae.model.mean_proj.weight)
    preprocess_pointer = _pointer(vae.model.preprocess_proj.weight)
    vae.encoder_component.load_to_device()
    assert vae._encoder_stager.loaded
    assert not vae._decoder_stager.loaded
    assert _pointer(vae.model.encoder.weight) != encoder_pointer
    assert _pointer(vae.model.mean_proj.weight) != mean_pointer
    assert _pointer(vae.model.preprocess_proj.weight) != preprocess_pointer
    assert [_pointer(tensor) for tensor in decoder] == pointers
    vae.encoder_component.offload_to_cpu()
    assert _pointer(vae.model.encoder.weight) == encoder_pointer
    assert _pointer(vae.model.mean_proj.weight) == mean_pointer
    assert _pointer(vae.model.preprocess_proj.weight) == preprocess_pointer


def test_whole_component_retains_full_load_contract_and_values():
    vae = _vae()
    expected = {name: tensor.clone() for name, tensor in vae.model.state_dict().items()}
    pointers = {name: _pointer(tensor) for name, tensor in vae.model.named_parameters()}
    vae._stats_cache = {("cpu", torch.float32): (torch.ones(1), torch.zeros(1))}
    vae.load_to_device()
    assert vae._encoder_stager.loaded and vae._decoder_stager.loaded
    for name, tensor in vae.model.named_parameters():
        assert _pointer(tensor) != pointers[name]
    vae.offload_to_cpu()
    assert not vae._stats_cache
    for name, tensor in vae.model.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("decoder_error", [None, RuntimeError("decoder release failed")])
def test_whole_offload_restores_decoder_after_encoder_cache_failure(mocker, decoder_error):
    vae = _vae()
    original = _pointer(vae.model.decoder.weight)
    vae.load_to_device()
    cache = mocker.Mock()
    cache.release_if_needed.side_effect = [RuntimeError("encoder release failed"), decoder_error]
    vae.set_omni_component_cache(cache)

    with pytest.raises(RuntimeError, match="encoder release failed"):
        vae.offload_to_cpu()

    assert cache.release_if_needed.call_count == 2
    assert not vae._encoder_stager.loaded
    assert not vae._decoder_stager.loaded
    assert _pointer(vae.model.decoder.weight) == original


@pytest.mark.parametrize("options", [{"root_buffer": True}, {"encode_only": True}, {"tied_storage": True}])
def test_root_state_and_partial_adapters_keep_whole_staging(options):
    vae = _vae(**options)
    assert vae._stager is not None
    assert vae._encoder_stager is vae._decoder_stager is None
    vae.encoder_component.load_to_device()
    assert vae._stager.loaded
    vae.encoder_component.offload_to_cpu()
    assert not vae._stager.loaded


def test_extra_remote_child_stages_with_the_whole_adapter():
    vae = _vae(extra_remote_child=True)
    assert vae._encoder_stager is vae._decoder_stager is None
    weight = vae.remote.projection.weight
    master = _pointer(weight)
    vae.encoder_component.load_to_device()
    assert _pointer(weight) != master
    vae.encoder_component.offload_to_cpu()
    assert _pointer(weight) == master


@pytest.mark.parametrize("storage", ["independent", "same_tensor", "shared_backing"])
def test_empty_buffers_only_fall_back_when_shared(storage):
    encoder_buffer = torch.ones(1) if storage == "shared_backing" else torch.empty(0)
    if storage == "independent":
        decoder_buffer = torch.empty(0)
    elif storage == "same_tensor":
        decoder_buffer = encoder_buffer
    else:
        decoder_buffer = encoder_buffer[:0]

    vae = _vae(extra_buffers=(encoder_buffer, decoder_buffer))
    if storage == "independent":
        assert vae._stager is None
        assert vae._encoder_stager is not None
        assert vae._decoder_stager is not None
    else:
        assert vae._stager is not None
        assert vae._encoder_stager is vae._decoder_stager is None


@pytest.mark.parametrize(
    ("encoder_group_name", "decoder_group_name"),
    [
        ("encoder", "decoder"),
        ("pre_block", "dec_in_proj"),
        ("mean_proj", "logs_proj"),
        ("preprocess_proj", "dec_in_proj"),
    ],
)
def test_dual_registered_module_falls_back_to_whole_staging(encoder_group_name, decoder_group_name):
    """One module registered under both an encoder-group and a decoder-group name.

    ``named_children`` deduplicates, so the repeated object disappears from one
    side of the partition while the remaining stager still drives the same
    parameters. Whole staging must own the shared module exactly once.
    """
    vae = _vae()
    shared = getattr(vae.model, encoder_group_name)
    assert shared is not getattr(vae.model, decoder_group_name)
    setattr(vae.model, decoder_group_name, shared)

    vae._stager = vae._encoder_stager = vae._decoder_stager = None
    vae._build_residency_stagers(torch.device("cpu"))

    assert vae._stager is not None
    assert vae._encoder_stager is vae._decoder_stager is None

    expected = {name: tensor.clone() for name, tensor in vae.model.state_dict().items()}
    vae.load_to_device()
    assert vae._stager.loaded
    vae.offload_to_cpu()
    assert not vae._stager.loaded
    for name, tensor in vae.model.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)


def _pipeline(vae):
    pipeline = object.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.audio_vae = vae
    return pipeline


@pytest.mark.parametrize("module_encoder", [False, True])
def test_encode_waveform_uses_model_device_for_parameterless_encoder(module_encoder):
    vae = _vae()
    vae._stager = vae._encoder_stager = vae._decoder_stager = None
    del vae.model.encoder
    vae.model.encoder = nn.Identity() if module_encoder else lambda value: value
    vae.model.preprocess = lambda waveform, sample_rate: waveform
    vae.config_dict = {"latent_channels": 4, "latents_mean": [0] * 4, "latents_std": [1] * 4}

    rows, length = vae.encode_waveform(torch.zeros(2, 4), 32000)

    assert rows.shape == (2, 4)
    assert length == 1


@pytest.mark.parametrize("parameterless_encoder", [False, True])
def test_encode_waveform_uses_split_encoder_device(parameterless_encoder):
    vae = _vae(projection=False, parameterless_encoder=parameterless_encoder)
    vae.model.decoder.to("meta")
    vae.config_dict = {"latent_channels": 4, "latents_mean": [0] * 4, "latents_std": [1] * 4}

    def preprocess(waveform, sample_rate):
        assert waveform.device == vae.model.mean_proj.weight.device
        return vae.model.preprocess_proj(waveform)

    vae.model.preprocess = preprocess
    pipeline = _pipeline(vae)
    pipeline._uses_manual_component_offload = lambda component: True
    assert next(vae.model.parameters()).device.type == "meta"

    with pipeline._audio_encoding_component_on_device(vae):
        assert vae._encoder_stager.loaded
        assert not vae._decoder_stager.loaded
        rows, length = vae.encode_waveform(torch.zeros(2, 4), 32000)

    assert rows.shape == (2, 4)
    assert length == 1
    assert not vae._encoder_stager.loaded


@pytest.mark.parametrize("entry_point", ["reference", "silence"])
def test_production_audio_entry_points_stage_only_encoder(monkeypatch, entry_point):
    vae = _vae()
    pipeline = _pipeline(vae)
    pipeline._uses_manual_component_offload = lambda component: True
    calls = []

    def encode_waveform(waveform, sample_rate):
        assert vae._encoder_stager.loaded
        assert not vae._decoder_stager.loaded
        assert sample_rate == 32000
        calls.append(waveform)
        return torch.zeros(80, 96), 80

    vae.encode_waveform = encode_waveform
    if entry_point == "reference":
        pipeline.video_vae = SimpleNamespace(is_distributed_enabled=lambda: False)
        monkeypatch.setattr(pipeline_module, "_dit_cpu_rank_world", lambda: (None, 0, 1))
        media = MiniMaxH3EncoderMediaInput(
            task="ref2va",
            height=32,
            width=32,
            num_frames=96,
            latent_t=24,
            audio_t=160,
            audios=((torch.zeros(64000), 32000),),
        )
        assert pipeline._encode_local_media(media).audio_condition_lengths == (80,)
    else:
        assert pipeline._regenerate_silence_rows(48, 80).shape == (80, 96)

    assert len(calls) == 1
    assert not vae._encoder_stager.loaded
    assert not vae._decoder_stager.loaded


def test_regenerate_silence_uses_canvas_length_with_encoder_staging():
    vae = _vae()
    pipeline = _pipeline(vae)
    pipeline._uses_manual_component_offload = lambda component: True
    calls = []

    def encode_waveform(waveform, sample_rate):
        assert vae._encoder_stager.loaded
        assert not vae._decoder_stager.loaded
        assert sample_rate == 32000
        calls.append(waveform.shape[-1])
        encoded_t = -(-waveform.shape[-1] // 800)
        return torch.zeros(2 * encoded_t, 32), encoded_t

    vae.encode_waveform = encode_waveform
    assert pipeline._regenerate_silence_rows(362, 603).shape == (1206, 32)
    assert pipeline._regenerate_silence_rows(362, 603).shape == (1206, 32)
    assert calls == [482400]
    assert not vae._encoder_stager.loaded
    assert not vae._decoder_stager.loaded


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("encode_fails", [False, True])
def test_distributed_media_keeps_video_encoder_scope(monkeypatch, mocker, rank, encode_fails):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_vae_split_residency import _vae as video_vae

    audio = _vae()
    video = video_vae()
    pipeline = _pipeline(audio)
    pipeline.video_vae = video
    pipeline._uses_manual_component_offload = lambda component: True
    events = []
    monkeypatch.setattr(video, "is_distributed_enabled", lambda: True)
    monkeypatch.setattr(pipeline_module, "_dit_cpu_rank_world", lambda: (None, rank, 2))
    monkeypatch.setattr(pipeline, "_distribute_media_inputs", lambda media: media)
    load = mocker.spy(video._encoder_stager, "load")
    release = mocker.spy(video._encoder_stager, "offload")
    decoder_load = mocker.spy(video._decoder_stager, "load")
    audio_load = mocker.spy(audio._encoder_stager, "load")

    def encode_video(frames):
        assert video._encoder_stager.loaded
        assert not video._decoder_stager.loaded
        if encode_fails:
            raise RuntimeError("video encode failed")
        return torch.ones(1, 96), (1, 1, 1)

    def gather(errors, error, group):
        assert not video._encoder_stager.loaded
        events.append("status")
        errors[rank] = error

    def broadcast(conditioning):
        events.append("output")
        return conditioning

    monkeypatch.setattr(video, "encode_video", encode_video)
    monkeypatch.setattr(pipeline_module.dist, "all_gather_object", gather)
    monkeypatch.setattr(pipeline, "_broadcast_media_conditioning", broadcast)
    media = MiniMaxH3EncoderMediaInput(
        task="ref2va",
        height=32,
        width=32,
        num_frames=4,
        latent_t=1,
        audio_t=7,
        videos=(torch.zeros(4, 32, 32, 3, dtype=torch.uint8),),
        video_audios=(None,),
    )
    if encode_fails:
        with pytest.raises(RuntimeError, match="video encode failed"):
            pipeline._encode_local_media(media)
        assert events == ["status"]
    else:
        pipeline._encode_local_media(media)
        assert events == ["status", "output"]
    assert load.call_count == release.call_count == 1
    decoder_load.assert_not_called()
    audio_load.assert_not_called()


def test_encoding_scope_releases_encoder_after_failure():
    vae = _vae()
    pipeline = _pipeline(vae)
    pipeline._uses_manual_component_offload = lambda component: True
    with pytest.raises(RuntimeError, match="encode failed"):
        with pipeline._audio_encoding_component_on_device(vae):
            assert vae._encoder_stager.loaded
            assert not vae._decoder_stager.loaded
            raise RuntimeError("encode failed")
    assert not vae._encoder_stager.loaded
    assert not vae._decoder_stager.loaded


def test_sequential_encoding_unwraps_to_hooked_audio_module(monkeypatch):
    vae = _vae()
    pipeline = _pipeline(vae)
    pipeline._model_cpu_offload_modules = [vae]
    seen = []

    @contextmanager
    def sequential(component):
        seen.append(component)
        yield

    monkeypatch.setattr(pipeline_module, "sequential_offload_component", sequential)
    with pipeline._audio_encoding_component_on_device(vae):
        pass
    assert seen == [vae]


def test_resident_scope_and_unrelated_components_preserve_placement():
    vae = _vae()
    pipeline = _pipeline(vae)
    pipeline._uses_manual_component_offload = lambda component: False
    with pipeline._audio_encoding_component_on_device(vae):
        assert not vae._encoder_stager.loaded
        assert not vae._decoder_stager.loaded
    other = nn.Linear(2, 2)
    seen = []

    @contextmanager
    def component_scope(component):
        seen.append(component)
        yield

    pipeline._component_on_device = component_scope
    with pipeline._audio_encoding_component_on_device(other):
        pass
    assert seen == [other]


def test_proxy_and_cache_have_one_owner():
    vae = _vae()
    assert list(vae.encoder_component.parameters()) == []
    assert vae.encoder_component.sequential_offload_target is vae
    cache = object()
    vae.encoder_component.set_omni_component_cache(cache)
    assert vae._encoder_stager.cache_retention is cache
    assert vae._decoder_stager.cache_retention is cache


def test_unknown_part_fails_before_loading():
    vae = _vae()
    with pytest.raises(ValueError, match="unknown audio VAE part"):
        vae._load_part_to_device("unknown")
