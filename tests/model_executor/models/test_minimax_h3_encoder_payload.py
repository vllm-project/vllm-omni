# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import subprocess
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call

import pytest
import torch

from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MINIMAX_H3_ENCODER_LAYOUT_KEY,
    STAGE_SCHEMA_VERSION,
    MiniMaxH3EncoderConditioning,
    MiniMaxH3EncoderMediaConditioning,
    MiniMaxH3EncoderMediaInput,
)
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
    _canonical_audio_edit_mask,
    _canonical_video_edit_mask,
)
from vllm_omni.model_executor.stage_input_processors.minimax_h3 import encoder2diffusion

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_edit_mask_boundary_canonicalizes_supported_request_shapes() -> None:
    video_token = torch.arange(168, dtype=torch.float32).reshape(7, 4, 6) / 168
    video_full = video_token.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    video_kwargs = {"latent_t": 7, "latent_h": 8, "latent_w": 12, "num_frames": 22}
    for value in (video_token.flatten()[None, None], video_token[None], video_full[None]):
        torch.testing.assert_close(_canonical_video_edit_mask(value, **video_kwargs), video_full)
    torch.testing.assert_close(
        _canonical_video_edit_mask(torch.tensor([[[0.25]]]), **video_kwargs),
        torch.full((7, 8, 12), 0.25),
    )

    audio_temporal = torch.arange(37, dtype=torch.float32) / 37
    audio_full = audio_temporal.repeat(2, 1)
    for value in (audio_temporal[None, None], audio_full.flatten()[None], audio_full[None]):
        torch.testing.assert_close(_canonical_audio_edit_mask(value, audio_t=37), audio_full)
    torch.testing.assert_close(
        _canonical_audio_edit_mask(torch.tensor([[[0.25]]]), audio_t=37),
        torch.full((2, 37), 0.25),
    )


def test_edit_mask_resizes_raw_spatial_and_frame_space_masks() -> None:
    video_kwargs = {"latent_t": 7, "latent_h": 8, "latent_w": 12, "num_frames": 22}

    spatial = torch.full((16, 24), 0.5)
    spatial_grid = _canonical_video_edit_mask(spatial, **video_kwargs)
    assert spatial_grid.shape == (7, 8, 12)
    torch.testing.assert_close(spatial_grid, torch.full((7, 8, 12), 0.5))

    frame_space = torch.zeros(22, 16, 24)
    frame_space[7] = 1.0  # frame 7 -> token 2
    frame_grid = _canonical_video_edit_mask(frame_space, **video_kwargs)
    assert frame_grid.shape == (7, 8, 12)
    assert bool(torch.all(frame_grid[2] > 0.5).item())
    assert bool(torch.all(frame_grid[0] == 0.0).item())


@pytest.mark.parametrize(
    ("canonicalize", "value", "kwargs", "message"),
    [
        (
            _canonical_video_edit_mask,
            [True],
            {"latent_t": 7, "latent_h": 8, "latent_w": 12, "num_frames": 22},
            "booleans",
        ),
        (_canonical_audio_edit_mask, float("nan"), {"audio_t": 37}, "finite"),
        (_canonical_audio_edit_mask, 10**400, {"audio_t": 37}, "finite"),
        (_canonical_audio_edit_mask, 1.01, {"audio_t": 37}, r"\[0, 1\]"),
        (
            _canonical_video_edit_mask,
            [0.0, 0.5],
            {"latent_t": 7, "latent_h": 8, "latent_w": 12, "num_frames": 22},
            "shape",
        ),
    ],
)
def test_edit_mask_boundary_rejects_invalid_values(canonicalize, value, kwargs, message) -> None:
    from vllm_omni.errors import OmniClientError

    with pytest.raises(OmniClientError, match=message):
        canonicalize(value, **kwargs)


def test_encoder_elides_all_generate_masks_but_requires_sources(monkeypatch) -> None:
    from vllm_omni.errors import OmniClientError
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing as processing

    monkeypatch.setattr(processing, "resolve_minimax_h3_shape", lambda *_args: (64, 96, 22, 7, 37))
    sampling = SimpleNamespace(extra_args={"task": "t2va"})
    prepared = processing.prepare_encoder_inputs(
        {
            "prompt": "generate",
            "multi_modal_data": {"video_noise_mask": 1.0, "audio_noise_mask": 1.0},
        },
        sampling,
    )
    assert prepared.media.video_edit is None
    assert prepared.media.audio_edit is None

    with pytest.raises(OmniClientError, match="video_noise_mask requires source_video"):
        processing.prepare_encoder_inputs(
            {"prompt": "edit", "multi_modal_data": {"video_noise_mask": 0.5}},
            sampling,
        )


def test_pipeline_owns_three_encoders_then_dit_and_decoders() -> None:
    from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_PIPELINE

    encoder, diffusion = MINIMAX_H3_PIPELINE.stages
    assert encoder.model_arch == "MiniMaxH3Encoder"
    assert encoder.custom_process_next_stage_input_func == (
        "vllm_omni.model_executor.stage_input_processors.minimax_h3.encoder2diffusion_full_payload"
    )
    assert diffusion.model_arch == "MiniMaxH3Pipeline"
    assert diffusion.stage_input_payload_keys == ("encoder_output",)
    assert diffusion.requires_multimodal_data is False
    assert diffusion.requires_full_payload_input is False


def _patch_encoder_constructors(monkeypatch, *, rank: int):
    from vllm_omni.model_executor.models.minimax_h3 import encoder as encoder_module

    group = SimpleNamespace(rank_in_group=rank, world_size=2, device_group=object())

    class FakeVideoVAE(torch.nn.Module):
        def __init__(self, path, *, device, load_device, pin_memory, encode_only, trust_remote_code):
            super().__init__()
            self.load_device = load_device
            self.pin_memory = pin_memory
            self.path = path
            self.parallel_args = None
            self.trust_remote_code = trust_remote_code

        def set_parallel_size(self, size, *, process_group):
            self.parallel_args = (size, process_group)

    class FakeAudioVAE(torch.nn.Module):
        def __init__(self, path, *, device, load_device, pin_memory, encode_only, trust_remote_code):
            super().__init__()
            self.load_device = load_device
            self.pin_memory = pin_memory
            self.path = path
            self.trust_remote_code = trust_remote_code

    def init_backbone(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)

    monkeypatch.setattr(encoder_module.MiniMaxH3TextEncoderBackbone, "__init__", init_backbone)
    monkeypatch.setattr(encoder_module, "get_tp_group", lambda: group)
    monkeypatch.setattr(encoder_module, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(encoder_module, "MiniMaxH3VideoVAE", FakeVideoVAE)
    monkeypatch.setattr(encoder_module, "MiniMaxH3AudioVAE", FakeAudioVAE)
    return encoder_module, group


def _component_root(tmp_path):
    root = tmp_path / "FL2VA"
    for name in ("text_encoder", "video_vae", "audio_vae"):
        (root / name).mkdir(parents=True)
    return root


def _encoder_config(root, *, video_mode="patch", roles=None, trust_remote_code=True):
    components = (
        {
            "text_encoder": {"parallel_mode": "tp"},
            "video_vae": {"parallel_mode": video_mode},
            "audio_vae": {"parallel_mode": "leader"},
        }
        if roles is None
        else roles
    )
    return SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(
            enforce_eager=True,
            model=str(root / "text_encoder"),
            hf_config=SimpleNamespace(minimax_h3_encoder_components=components),
            trust_remote_code=trust_remote_code,
        ),
    )


def test_encoder_requires_exactly_three_components(monkeypatch, tmp_path) -> None:
    encoder_module, _ = _patch_encoder_constructors(monkeypatch, rank=0)
    root = tmp_path / "FL2VA"
    (root / "text_encoder").mkdir(parents=True)
    (root / "video_vae").mkdir()
    config = _encoder_config(root)

    with pytest.raises(RuntimeError, match=r"requires all three encoders.*audio_vae"):
        encoder_module.MiniMaxH3Encoder(vllm_config=config)


@pytest.mark.parametrize(("rank", "has_audio_vae"), [(0, True), (1, False)])
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_encoder_uses_tp_patch_and_leader_on_the_same_rank_set(
    monkeypatch,
    tmp_path,
    rank,
    has_audio_vae,
    trust_remote_code,
) -> None:
    encoder_module, group = _patch_encoder_constructors(monkeypatch, rank=rank)
    root = _component_root(tmp_path)
    config = _encoder_config(root, trust_remote_code=trust_remote_code)

    model = encoder_module.MiniMaxH3Encoder(vllm_config=config)

    assert model.component_config.text_parallel_mode == "tp"
    assert model.component_config.video_parallel_mode == "patch"
    assert model.component_config.audio_parallel_mode == "leader"
    assert model.video_vae.parallel_args == (2, group.device_group)
    assert model.video_vae.trust_remote_code is trust_remote_code
    assert (model.audio_vae is not None) is has_audio_vae
    if has_audio_vae:
        assert model.audio_vae.trust_remote_code is trust_remote_code


@pytest.mark.parametrize("component", ["video", "audio"])
@pytest.mark.parametrize("trusted", [False, True])
def test_encoder_only_vae_requires_remote_code_trust(monkeypatch, component, trusted) -> None:
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    config = {"auto_map": {"AutoModel": "modeling.RemoteVAE"}, "sample_rate": 32000}
    monkeypatch.setattr(vae_module, "_load_component_config", lambda _path: config)
    remote = torch.nn.Module()
    remote.model = torch.nn.Module()
    calls = []

    def load_encoder(path, config_dict):
        calls.append((path, config_dict))
        return remote

    monkeypatch.setattr(vae_module, f"_load_{component}_vae_encoder", load_encoder)
    vae_cls = vae_module.MiniMaxH3VideoVAE if component == "video" else vae_module.MiniMaxH3AudioVAE
    if trusted:
        model = vae_cls("unused", device=torch.device("cpu"), encode_only=True, trust_remote_code=True)
        assert model.remote is remote
        assert calls == [("unused", config)]
    else:
        with pytest.raises(ValueError, match="trust-remote-code"):
            vae_cls("unused", device=torch.device("cpu"), encode_only=True)
        assert calls == []


def test_encoder_requires_all_role_policies(monkeypatch, tmp_path) -> None:
    encoder_module, _ = _patch_encoder_constructors(monkeypatch, rank=0)
    root = _component_root(tmp_path)
    config = _encoder_config(
        root,
        roles={
            "text_encoder": {"parallel_mode": "tp"},
            "video_vae": {"parallel_mode": "patch"},
        },
    )

    with pytest.raises(ValueError, match=r"requires exactly.*audio_vae"):
        encoder_module.MiniMaxH3Encoder(vllm_config=config)


def test_encoder_does_not_infer_role_policies(monkeypatch, tmp_path) -> None:
    encoder_module, _ = _patch_encoder_constructors(monkeypatch, rank=0)
    root = _component_root(tmp_path)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(root / "text_encoder"),
            hf_config=SimpleNamespace(),
        )
    )

    with pytest.raises(ValueError, match="requires explicit minimax_h3_encoder_components"):
        encoder_module.MiniMaxH3Encoder(vllm_config=config)


def test_video_leader_policy_skips_nonleader(monkeypatch, tmp_path) -> None:
    encoder_module, _ = _patch_encoder_constructors(monkeypatch, rank=1)
    root = _component_root(tmp_path)
    model = encoder_module.MiniMaxH3Encoder(vllm_config=_encoder_config(root, video_mode="leader"))

    assert model.video_vae is None
    assert model.audio_vae is None
    assert (
        model._encode_media(
            MiniMaxH3EncoderMediaInput(
                task="ref2va",
                height=32,
                width=32,
                num_frames=48,
                latent_t=1,
                audio_t=80,
                images=(torch.zeros(32, 32, 3, dtype=torch.uint8),),
            )
        )
        is None
    )


@pytest.mark.parametrize("offload_vae", [False, True])
def test_encoder_runs_video_and_audio_components_on_ar_model(offload_vae: bool) -> None:
    from vllm_omni.model_executor.models.minimax_h3.encoder import MiniMaxH3Encoder

    vaes = Mock()
    vaes.video.encode_image.return_value = torch.ones(1, 96)
    vaes.video.encode_video.return_value = torch.full((1, 96), 2.0), (1, 2, 2)
    vaes.audio.encode_waveform.side_effect = lambda waveform, _: (torch.ones(160, 32), waveform.shape[-1] // 800)

    model = MiniMaxH3Encoder.__new__(MiniMaxH3Encoder)
    torch.nn.Module.__init__(model)
    model._component_leader = True
    model._offload_vae = offload_vae
    model.video_vae = vaes.video
    model.audio_vae = vaes.audio
    media = MiniMaxH3EncoderMediaInput(
        task="ref2va",
        height=32,
        width=32,
        num_frames=48,
        latent_t=1,
        audio_t=80,
        images=(torch.zeros(32, 32, 3, dtype=torch.uint8),),
        videos=(torch.zeros(1, 32, 32, 3, dtype=torch.uint8),),
        video_audios=((torch.zeros(64_000), 32_000),),
    )

    conditioning = model._encode_media(media)

    if offload_vae:
        assert vaes.mock_calls == [
            call.video.load_to_device(),
            call.video.encode_image(ANY),
            call.video.encode_video(ANY),
            call.video.offload_to_cpu(),
            call.audio.load_to_device(),
            call.audio.encode_waveform(ANY, 32_000),
            call.audio.offload_to_cpu(),
        ]
    else:
        assert vaes.mock_calls == [
            call.video.encode_image(ANY),
            call.video.encode_video(ANY),
            call.audio.encode_waveform(ANY, 32_000),
        ]
    assert conditioning is not None
    assert conditioning.visual_condition_shapes == ((1, 2, 2), (1, 2, 2))
    assert conditioning.audio_condition_lengths == (80,)
    assert conditioning.ref_blocks[1]["kind"] == "video_audio"


@pytest.mark.parametrize("decoded", [False, True], ids=["transcoded", "decoded"])
def test_prepare_encoder_inputs_resizes_tiered_reference_videos_with_pil_lanczos(monkeypatch, decoded) -> None:
    from concurrent.futures import Future

    import numpy as np
    from PIL import Image

    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing as processing

    frames = torch.randint(0, 256, (3, 48, 80, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    frames = frames.numpy()
    expected = np.stack([np.asarray(Image.fromarray(f).resize((64, 32), Image.Resampling.LANCZOS)) for f in frames])
    sampled = []
    monkeypatch.setattr(processing, "resolve_minimax_h3_shape", lambda *_args: (32, 32, 240, 60, 400))
    item: dict[str, object] = {
        "prepared_path": None if decoded else "prepared.mp4",
        "original_path": "reference.mp4",
        "input_has_audio": False,
    }
    requested = []
    if decoded:
        future: Future[torch.Tensor] = Future()
        future.set_result(torch.from_numpy(expected.copy()))
        item["frames"] = future
    else:
        item["resize"] = (64, 32)

        def load(path, *, resize=None):
            requested.append((path, resize))
            return np.stack([np.asarray(Image.fromarray(f).resize(resize, Image.Resampling.LANCZOS)) for f in frames])

        monkeypatch.setattr(processing, "load_video_frames", load)
    monkeypatch.setattr(processing, "prepare_reference_videos", lambda *_args, **_kwargs: [item])

    def sample(*_args, decoded_frames, **_kwargs):
        sampled.append(decoded_frames)
        return {"frames": [decoded_frames[0]], "block_timestamps": [[0.0]]}

    monkeypatch.setattr(processing, "sample_reference_video_frames", sample)
    prepared = processing.prepare_encoder_inputs(
        {"prompt": "reference", "multi_modal_data": {"video": "reference.mp4"}},
        OmniDiffusionSamplingParams(extra_args={"task": "ref2va"}),
    )

    assert np.array_equal(prepared.media.videos[0].numpy(), expected)
    assert np.array_equal(sampled[0], expected)
    assert requested == ([] if decoded else [("prepared.mp4", (64, 32))])


def test_prepare_encoder_inputs_keeps_reference_audio_budgets_separate(monkeypatch) -> None:
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing as processing

    frames = torch.zeros(1, 32, 32, 3, dtype=torch.uint8).numpy()
    waveform = torch.zeros(320_000)
    monkeypatch.setattr(processing, "resolve_minimax_h3_shape", lambda *_args: (32, 32, 240, 60, 400))
    monkeypatch.setattr(
        processing,
        "prepare_reference_videos",
        lambda *_args, **_kwargs: [
            {"prepared_path": "prepared.mp4", "original_path": "reference.mp4", "input_has_audio": True}
        ],
    )
    monkeypatch.setattr(processing, "load_video_frames", lambda _path: frames)
    monkeypatch.setattr(
        processing,
        "sample_reference_video_frames",
        lambda *_args, **_kwargs: {"frames": [frames[0]], "block_timestamps": [[0.0]]},
    )
    monkeypatch.setattr(processing, "load_video_audio", lambda *_args, **_kwargs: (waveform, 32_000))

    prepared = processing.prepare_encoder_inputs(
        {
            "prompt": "reference",
            "multi_modal_data": {"video": "reference.mp4", "audio": (waveform, 32_000)},
        },
        SimpleNamespace(extra_args={"task": "ref2va"}),
    )

    assert prepared.media.video_audios[0][0].shape[-1] == 320_000
    assert prepared.media.audios[0][0].shape[-1] == 320_000
    assert prepared.condition_labels == [("audio", 1), ("video", 1), ("audio", 2)]


@pytest.mark.parametrize(
    ("source_key", "mask_key", "mask_shape", "decoder"),
    [
        ("source_video", "video_noise_mask", (7, 4, 6), "prepare_edit_video"),
        ("source_audio", "audio_noise_mask", (37,), "load_audio_file"),
        ("source_video", "audio_noise_mask", (37,), "load_video_audio"),
    ],
)
def test_prepare_encoder_inputs_maps_corrupt_edit_media_to_client_error(
    monkeypatch,
    source_key,
    mask_key,
    mask_shape,
    decoder,
) -> None:
    from vllm_omni.errors import OmniClientError
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing as processing

    def fail_decode(*_args, **_kwargs):
        raise subprocess.CalledProcessError(1, ["ffmpeg"])

    monkeypatch.setattr(processing, "resolve_minimax_h3_shape", lambda *_args: (64, 96, 22, 7, 37))
    monkeypatch.setattr(processing, decoder, fail_decode)

    with pytest.raises(OmniClientError, match=f"could not decode {source_key}"):
        processing.prepare_encoder_inputs(
            {
                "prompt": "edit",
                "multi_modal_data": {
                    source_key: "corrupt.media",
                    mask_key: torch.zeros(mask_shape),
                },
            },
            SimpleNamespace(extra_args={"task": "t2va"}),
        )


@pytest.mark.parametrize(
    ("embedded_lengths", "standalone_lengths", "valid"),
    [((400,), (400,), True), ((320, 320), (400,), False), ((400,), (320, 320), False)],
)
def test_encode_media_keeps_audio_budgets_and_component_residency_separate(
    embedded_lengths, standalone_lengths, valid
) -> None:
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import encode_media

    active = None
    scopes = []

    class VideoVAE:
        def encode_image(self, _image):
            assert active is self
            return torch.ones(1, 96)

        def encode_video(self, _frames):
            assert active is self
            return torch.ones(1, 96), (1, 2, 2)

    class AudioVAE:
        def encode_waveform(self, waveform, _sample_rate):
            assert active is self
            length = waveform.shape[-1] // 800
            return torch.ones(2 * length, 32), length

    @contextmanager
    def component_scope(component):
        nonlocal active
        assert active is None
        active = component
        scopes.append(component)
        try:
            yield
        finally:
            active = None

    video_vae = VideoVAE()
    audio_vae = AudioVAE()
    media = MiniMaxH3EncoderMediaInput(
        task="ref2va",
        height=32,
        width=32,
        num_frames=360,
        latent_t=90,
        audio_t=600,
        images=(torch.zeros(32, 32, 3, dtype=torch.uint8),),
        videos=tuple(torch.zeros(1, 32, 32, 3, dtype=torch.uint8) for _ in embedded_lengths),
        video_audios=tuple((torch.zeros(length * 800), 32_000) for length in embedded_lengths),
        audios=tuple((torch.zeros(length * 800), 32_000) for length in standalone_lengths),
    )
    kwargs = dict(video_vae=video_vae, audio_vae=audio_vae, emit_conditioning=True, component_scope=component_scope)
    if valid:
        conditioning = encode_media(media, **kwargs)
        assert conditioning.audio_condition_lengths == embedded_lengths + standalone_lengths
        assert [block["kind"] for block in conditioning.ref_blocks] == ["image", "video_audio", "audio"]
        conditioning.to_omni_components()
    else:
        with pytest.raises(ValueError, match="at most 15 seconds"):
            encode_media(media, **kwargs)
    assert scopes == ([video_vae, audio_vae] if valid else [])


class _OrderVideoVAE:
    def encode_image(self, image):
        return torch.full(((image.height // 32) * (image.width // 32), 96), float(image.getpixel((0, 0))[0]))

    def encode_video(self, frames):
        return torch.full((2, 96), float(frames[0, 0, 0, 0])), (2, 2, 2)

    def predict_video_latent_shape(self, _frames):
        return (2, 2, 2)


class _OrderAudioVAE:
    def encode_waveform(self, waveform, _sample_rate):
        length = waveform.shape[-1] // 800
        return torch.full((2 * length, 32), float(waveform[0])), length


@pytest.mark.parametrize(
    ("audio_mode", "order", "kinds", "audio_t", "visual", "audio", "lengths"),
    [
        (
            "native",
            (),
            ["image", "image", "video_audio", "video", "audio"],
            [0, 0, 400, 0, 200],
            [11.0, 12.0, 21.0, 22.0],
            [0.25, 0.5],
            (400, 200),
        ),
        (
            "native",
            ("audio", "video", "image", "video", "image"),
            ["audio", "video_audio", "image", "video", "image"],
            [200, 400, 0, 0, 0],
            [21.0, 11.0, 22.0, 12.0],
            [0.5, 0.25],
            (200, 400),
        ),
        (
            "lock_source",
            ("video", "image", "video", "image"),
            ["video_audio", "image", "video", "image"],
            [400, 0, 0, 0],
            [21.0, 11.0, 22.0, 12.0],
            [0.25, 0.5],
            (400, 200),
        ),
    ],
)
def test_encode_media_packs_references_in_request_order(
    audio_mode, order, kinds, audio_t, visual, audio, lengths
) -> None:
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import encode_media

    media = MiniMaxH3EncoderMediaInput(
        task="ref2va",
        height=32,
        width=32,
        num_frames=360,
        latent_t=90,
        audio_t=600,
        images=(torch.full((32, 64, 3), 11, dtype=torch.uint8), torch.full((64, 32, 3), 12, dtype=torch.uint8)),
        videos=(torch.full((1, 32, 32, 3), 21, dtype=torch.uint8), torch.full((1, 32, 32, 3), 22, dtype=torch.uint8)),
        video_audios=((torch.full((400 * 800,), 0.25), 32_000), None),
        audios=((torch.full((200 * 800,), 0.5), 32_000),),
        audio_mode=audio_mode,
        reference_order=order,
    )
    conditioning = encode_media(media, video_vae=_OrderVideoVAE(), audio_vae=_OrderAudioVAE(), emit_conditioning=True)

    assert [block["kind"] for block in conditioning.ref_blocks] == kinds
    assert [block.get("ref_audio_t", 0) for block in conditioning.ref_blocks] == audio_t
    assert conditioning.visual_condition[:, 0].unique_consecutive().tolist() == visual
    assert conditioning.audio_condition_lengths == lengths
    assert conditioning.audio_condition[:, 0].unique_consecutive().tolist() == audio
    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline.video_vae = _OrderVideoVAE()
    assert pipeline._predict_visual_condition_shapes(media) == conditioning.visual_condition_shapes


def test_encoder_output_reuses_encoder_handoff_and_round_trips(monkeypatch) -> None:
    expected = MiniMaxH3EncoderConditioning(
        hidden_states=torch.randn(3, 5120, dtype=torch.bfloat16),
        token_tags=torch.tensor([1, 0, 1], dtype=torch.int64),
        task="t2va",
        height=256,
        width=448,
        num_frames=17,
        latent_t=5,
        audio_t=10,
        video_edit_clean_rows=torch.zeros(5 * 8 * 14, 96),
        video_edit_mask=torch.zeros(5, 16, 28),
    )

    def fail_value_scan(*_args, **_kwargs):
        raise AssertionError("wire must trust encoder-boundary value validation")

    monkeypatch.setattr(torch, "isfinite", fail_value_scan)

    source = SimpleNamespace(
        finished=True,
        request_id="request-1",
        outputs=[SimpleNamespace(multimodal_output=flatten_payload(expected.to_omni_payload()))],
    )
    prompt = {
        "prompt": "hello",
        "additional_information": {"global_request_id": ["request-1"]},
    }

    result = encoder2diffusion([source], prompt)

    assert result is not None
    payload = result["additional_information"]["encoder_output"]
    actual = MiniMaxH3EncoderConditioning.from_omni_payload(payload)
    monkeypatch.undo()
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.token_tags, expected.token_tags)
    torch.testing.assert_close(actual.video_edit_mask, expected.video_edit_mask)

    layout = payload["kv_metadata"][MINIMAX_H3_ENCODER_LAYOUT_KEY]
    assert int(layout[1]) == STAGE_SCHEMA_VERSION
    legacy_layout = layout.clone()
    legacy_layout[1] = STAGE_SCHEMA_VERSION - 1
    payload["kv_metadata"][MINIMAX_H3_ENCODER_LAYOUT_KEY] = legacy_layout

    with pytest.raises(ValueError, match=rf"unsupported MiniMax H3 encoder wire schema 1:{STAGE_SCHEMA_VERSION - 1}"):
        MiniMaxH3EncoderConditioning.from_omni_payload(payload)


def test_encoder_releases_workspace_after_cpu_payload(monkeypatch) -> None:
    from vllm_omni.model_executor.models.minimax_h3 import encoder as encoder_module

    model = encoder_module.MiniMaxH3Encoder.__new__(encoder_module.MiniMaxH3Encoder)
    torch.nn.Module.__init__(model)
    model._component_leader = True
    model._token_tags = torch.tensor([1])
    info = {
        "meta": {"minimax_h3_encoder_request": {}},
        "_minimax_h3_encoder_media_conditioning": MiniMaxH3EncoderMediaConditioning(
            task="t2va",
            height=256,
            width=448,
            num_frames=17,
            latent_t=5,
            audio_t=10,
        ),
    }
    empty_cache_calls = 0

    def empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    monkeypatch.setattr(torch.accelerator, "empty_cache", empty_cache)
    output = model.make_omni_output(
        torch.zeros(1, 5120),
        model_intermediate_buffer=[info],
        request_sample_eligible=[True],
    )

    assert empty_cache_calls == 1
    assert output.multimodal_outputs is not None
    assert output.multimodal_outputs["embed"]["embedding"][0].device.type == "cpu"


def _bare_encoder(*, leader: bool = True):
    from vllm_omni.model_executor.models.minimax_h3 import encoder as encoder_module

    model = encoder_module.MiniMaxH3Encoder.__new__(encoder_module.MiniMaxH3Encoder)
    torch.nn.Module.__init__(model)
    model._component_leader = leader
    model._token_tags = torch.tensor([1])
    return model


def _cached_encoder_info():
    return {
        "req_id": "request-1",
        "meta": {"minimax_h3_encoder_request": {}},
        "_minimax_h3_encoder_media_conditioning": MiniMaxH3EncoderMediaConditioning(
            task="t2va",
            height=256,
            width=448,
            num_frames=17,
            latent_t=5,
            audio_t=10,
        ),
    }


def test_make_omni_output_mixed_warmup_and_real_request_metadata(monkeypatch) -> None:
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    model = _bare_encoder()
    real = _cached_encoder_info()
    output = model.make_omni_output(
        torch.zeros(2, 5120),
        model_intermediate_buffer=[{"req_id": "_warmup_0_"}, real],
        request_sample_eligible=[False, True],
    )
    multimodal = output.multimodal_outputs
    assert multimodal is not None
    embed = multimodal["embed"]["embedding"]
    assert len(embed) == 2
    assert embed[0].numel() == 0  # skipped warmup slot placeholder
    assert embed[1] is not None

    fresh = _bare_encoder()
    with pytest.raises(RuntimeError, match="request metadata is missing from the runner"):
        fresh.make_omni_output(
            torch.zeros(2, 5120),
            model_intermediate_buffer=[{"req_id": "_warmup_0_"}, {"req_id": "request-1"}],
            request_sample_eligible=[False, True],
        )

    # All-ineligible batch: do not emit embed / layout keys. The mixed case
    # above already covers the eligible emit and missing-metadata raise.
    skipped = _bare_encoder().make_omni_output(
        torch.zeros(1, 5120),
        model_intermediate_buffer=[{"req_id": "chunked_prefill"}],
        request_sample_eligible=[False],
    )
    skipped_mm = skipped.multimodal_outputs or {}
    assert "embed" not in skipped_mm
    assert "kv_metadata.minimax_h3_encoder_layout" not in skipped_mm


def test_driving_audio_is_not_a_short_reference_and_survives_stage_transport():
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing as processing

    sampling = OmniDiffusionSamplingParams(
        width=64,
        height=64,
        fps=24,
        extra_args={
            "aspect_ratio": "1:1",
            "duration": 20,
            "long_video": True,
            "audio_mode": "lock_source",
        },
    )
    prepared = processing.prepare_encoder_inputs(
        {"prompt": "A singer", "multi_modal_data": {"audio": (torch.zeros(75 * 800), 800)}}, sampling
    )
    media = MiniMaxH3EncoderMediaInput.from_mm_tensors(prepared.media.to_mm_tensors(), prepared.media.to_metadata())
    assert media.task == "t2va"
    assert media.audio_mode == "lock_source"
    assert prepared.condition_labels == []

    class FakeAudioVAE:
        def encode_waveform(self, waveform: torch.Tensor, sample_rate: int) -> tuple[torch.Tensor, int]:
            return torch.ones(6000, 32), 3000

    audio_vae = FakeAudioVAE()
    conditioning = processing.encode_media(media, video_vae=None, audio_vae=audio_vae, emit_conditioning=True)
    assert conditioning.audio_condition_lengths == (3000,)
    assert conditioning.ref_blocks == ()


def test_driving_audio_does_not_override_fl2va_task_inference():
    from PIL import Image

    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing as processing

    sampling = OmniDiffusionSamplingParams(
        width=64,
        height=64,
        fps=24,
        num_frames=124,
        extra_args={"audio_mode": "lock_source"},
    )
    prepared = processing.prepare_encoder_inputs(
        {
            "prompt": "A singer",
            "multi_modal_data": {
                "image": Image.new("RGB", (256, 256)),
                "audio": (torch.zeros(5 * 800), 800),
            },
        },
        sampling,
    )

    assert prepared.media.task == "fl2va"
    assert prepared.media.audio_mode == "lock_source"
    assert prepared.condition_labels == [("image", 1)]


def test_audio_edit_mask_rejects_raw_temporal_lengths() -> None:
    from vllm_omni.errors import OmniClientError

    for value in (torch.zeros(100), torch.zeros(1, 100), torch.zeros(2, 100), torch.zeros(3, 37)):
        with pytest.raises(OmniClientError, match="shape"):
            _canonical_audio_edit_mask(value, audio_t=37)


def test_temporal_group_max_pool_rejects_count_mismatch() -> None:
    from vllm_omni.errors import OmniClientError
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
        _temporal_group_max_pool,
    )

    with pytest.raises(OmniClientError, match="does not map"):
        _temporal_group_max_pool(torch.zeros(34, 1, 1), latent_t=6)


def test_video_edit_mask_aligns_frame_space_mask_to_num_frames() -> None:
    video_kwargs = {"latent_t": 7, "latent_h": 8, "latent_w": 12, "num_frames": 22}
    mask = torch.zeros(17, 16, 24)
    mask[0] = 1.0
    grid = _canonical_video_edit_mask(mask, **video_kwargs)
    assert grid.shape == (7, 8, 12)
    assert bool(torch.all(grid[0] > 0.5).item())
    assert bool(torch.all(grid[1] == 0.0).item())


def test_temporal_group_max_pool_causal_boundaries() -> None:
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
        _temporal_group_max_pool,
    )

    def lit(frame: int) -> list[int]:
        mask = torch.zeros(34, 1, 1)
        mask[frame] = 1.0
        out = _temporal_group_max_pool(mask, latent_t=7)
        return [i for i in range(out.shape[0]) if out[i, 0, 0].item() > 0]

    assert lit(0) == [0]
    assert lit(4) == [1]
    assert lit(5) == [2]


@pytest.mark.parametrize("enforce_eager", [False, True])
@pytest.mark.parametrize("pin", [False, True])
def test_encoder_loads_vaes_on_cpu_for_staged_requests(monkeypatch, tmp_path, enforce_eager, pin):
    encoder, _ = _patch_encoder_constructors(monkeypatch, rank=0)
    monkeypatch.setattr(encoder, "get_local_device", lambda: torch.device("cuda"))
    config = _encoder_config(_component_root(tmp_path))
    config.model_config.enforce_eager = enforce_eager
    config.additional_config["_h3_pin_cpu_memory"] = pin
    config.additional_config["_h3_staged_components"] = ["vae", "text_encoder"]
    model = encoder.MiniMaxH3Encoder(vllm_config=config)
    assert model.video_vae.load_device == model.audio_vae.load_device == torch.device("cpu")
    assert model._offload_text is enforce_eager
    assert model.video_vae.pin_memory is model.audio_vae.pin_memory is pin
    if enforce_eager:
        model.language_model = torch.nn.Identity()
        model.visual = torch.nn.Identity()
        stager = Mock()
        monkeypatch.setattr(encoder, "PinnedModuleStager", stager)
        with model._text_on_device():
            assert stager.call_args.kwargs["pin_memory"] is pin


def test_cancelled_prefill_releases_text_without_sampling():
    model = _bare_encoder()
    model._text_stager = Mock()
    for _ in range(2):
        model._token_tags = torch.tensor([1])
        model.make_omni_output(torch.zeros(1, 5120), request_sample_eligible=[False])
    model._text_stager.offload.assert_not_called()
    model.on_requests_finished({"cancelled"})
    model._text_stager.offload.assert_called_once_with()


@pytest.mark.parametrize("completed", [[True], [False, True]])
def test_chunked_prefill_keeps_text_until_a_request_finishes(completed):
    model = _bare_encoder()
    model._text_stager = Mock()
    model.make_omni_output(torch.zeros(1, 5120), request_sample_eligible=[False])
    model._text_stager.offload.assert_not_called()
    model._token_tags = torch.tensor([1])
    model.make_omni_output(torch.zeros(1, 5120), request_sample_eligible=completed)
    model._text_stager.offload.assert_called_once_with()


@pytest.mark.parametrize(
    ("entrypoint", "kwargs"),
    [
        ("embed_multimodal", {}),
        ("embed_input_ids", {"input_ids": None}),
        ("forward", {"input_ids": None, "positions": None}),
    ],
)
def test_encoder_stages_weights_before_each_entrypoint(monkeypatch, entrypoint, kwargs):
    from vllm_omni.model_executor.models.minimax_h3.text_encoder import MiniMaxH3TextEncoderBackbone

    model = _bare_encoder()
    model._offload_text = True
    model._text_stager = Mock()

    def check_residency(self, *args, **kwargs):
        self._text_stager.load.assert_called_once_with()
        return 17

    monkeypatch.setattr(MiniMaxH3TextEncoderBackbone, entrypoint, check_residency)
    assert getattr(model, entrypoint)(**kwargs) == 17


def test_encoder_unloads_components_on_error():
    model = _bare_encoder()
    model._offload_text = True
    model._text_stager = Mock()
    with pytest.raises(RuntimeError, match="test failure"), model._text_on_device():
        raise RuntimeError("test failure")
    model._text_stager.load.assert_called_once_with()
    model._text_stager.offload.assert_called_once_with()
    vae = Mock()
    with pytest.raises(RuntimeError, match="test failure"), model._stage_vae(vae):
        raise RuntimeError("test failure")
    vae.load_to_device.assert_called_once_with()
    vae.offload_to_cpu.assert_called_once_with()


@pytest.mark.parametrize("supports_release", [False, True])
def test_worker_releases_opt_in_model_after_warmup(supports_release):
    from vllm_omni.worker.mixins import OmniWorkerMixin

    calls = []

    class BaseWorker:
        def compile_or_warm_up_model(self):
            calls.append("warmup")
            return 17

    class Worker(OmniWorkerMixin, BaseWorker):
        pass

    worker = object.__new__(Worker)
    model = SimpleNamespace()
    if supports_release:
        model.release_idle_weights = lambda: calls.append("offload")
    worker.model_runner = SimpleNamespace(model=model)
    assert worker.compile_or_warm_up_model() == 17
    assert calls == (["warmup", "offload"] if supports_release else ["warmup"])
