# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MiniMaxH3EncoderMediaInput,
    MiniMaxH3TimelineGuide,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _media(**kwargs):
    return MiniMaxH3EncoderMediaInput(
        task="ref2va", height=768, width=1344, num_frames=124, latent_t=37, audio_t=207, **kwargs
    )


@pytest.mark.parametrize(
    ("media", "expected"),
    [
        (_media(), False),
        (_media(audios=((torch.ones(32), 16_000),)), True),
        (_media(video_audios=((torch.ones(32), 16_000),)), True),
        (_media(audio_edit=(torch.ones(32), 16_000)), True),
        (
            _media(timeline_guides=(MiniMaxH3TimelineGuide(start=0, audio=(torch.ones(32), 16_000)),)),
            True,
        ),
    ],
)
def test_file_backed_media_requires_audio_encoder(media, expected):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    assert MiniMaxH3Pipeline._media_requires_audio_encoder(media) is expected


@pytest.mark.parametrize("encode_audio", [False, True])
def test_file_backed_encode_only_vae_stages_audio_on_demand(encode_audio):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    video_vae = Mock()
    audio_vae = Mock()
    video_factory = Mock(return_value=video_vae)
    audio_factory = Mock(return_value=audio_vae)
    pipeline = SimpleNamespace(
        video_vae=None,
        audio_vae=None,
        vae=None,
        _file_backed_vae_factories=(video_factory, audio_factory),
        _release_stage_cache=Mock(),
    )
    pipeline._file_backed_vaes = MiniMaxH3Pipeline._file_backed_vaes.__get__(pipeline)

    with pipeline._file_backed_vaes(encode_only=True, encode_audio=encode_audio):
        assert pipeline.video_vae is video_vae
        if encode_audio:
            assert pipeline.audio_vae is audio_vae
        else:
            assert pipeline.audio_vae is None

    video_factory.assert_called_once_with(
        encode_only=True,
        decode_only=False,
        decoder_source=None,
        pin_memory=False,
    )
    if encode_audio:
        audio_factory.assert_called_once_with(encode_only=True, decode_only=False, pin_memory=False)
    else:
        audio_factory.assert_not_called()
    assert pipeline.video_vae is pipeline.audio_vae is pipeline.vae is None
    pipeline._release_stage_cache.assert_called_once_with()


def test_file_backed_vaes_are_recognized_as_manual_offload_stages():
    """Per-stage VAEs must be staged even though the shared policy omits them."""
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3.vae import (
        MiniMaxH3AudioVAE,
        MiniMaxH3VideoVAE,
        _VideoVAEPartProxy,
    )

    pipeline = SimpleNamespace(
        _unified_weights=False,
        od_config=SimpleNamespace(diffusion_offload_config={}),
        _file_backed_vae_factories=(object(), object()),
        text_encoder=None,
    )
    pipeline._uses_manual_component_offload = MiniMaxH3Pipeline._uses_manual_component_offload.__get__(pipeline)

    video_vae = object.__new__(MiniMaxH3VideoVAE)
    audio_vae = object.__new__(MiniMaxH3AudioVAE)
    assert pipeline._uses_manual_component_offload(video_vae) is True
    assert pipeline._uses_manual_component_offload(audio_vae) is True
    assert pipeline._uses_manual_component_offload(_VideoVAEPartProxy(video_vae, "decoder")) is True
    assert pipeline._uses_manual_component_offload(torch.nn.Linear(1, 1)) is False


def test_h3_full_pipeline_profiler_includes_local_encoding():
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    targets = MiniMaxH3Pipeline._PROFILER_TARGETS
    assert targets == [
        "encode_prompt",
        "_encode_local_media",
        "diffuse",
        "decode",
        "video_vae.decode_latent",
        "_decode_video_to_mp4",
        "audio_vae.decode_latent",
        "prepare_encode",
        "denoise_step",
        "post_decode",
    ]
    assert "_encode_video_conditions" not in targets
    assert "_encode_video_audio_conditions" not in targets
    assert "_encode_audio_conditions" not in targets


def test_decoded_output_is_unchanged_without_active_model_offload():
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._model_cpu_offload_modules = []
    output = Mock()

    assert pipeline._offload_model_cpu_stage_output(output) is output
    output.cpu.assert_not_called()


def test_reply_rank_copies_decoded_output_to_host(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._model_cpu_offload_modules = [Mock()]
    monkeypatch.setattr(pipeline, "_is_output_owner_rank", lambda: True)
    output = Mock()
    host_output = Mock()
    output.cpu.return_value = host_output

    assert pipeline._offload_model_cpu_stage_output(output) is host_output
    output.cpu.assert_called_once_with()


def test_non_reply_rank_drops_decoded_output_storage(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._model_cpu_offload_modules = [Mock()]
    monkeypatch.setattr(pipeline, "_is_output_owner_rank", lambda: False)
    output = torch.ones((2, 3), dtype=torch.float16)

    placeholder = pipeline._offload_model_cpu_stage_output(output)

    assert placeholder.device.type == "meta"
    assert placeholder.shape == output.shape
    assert placeholder.dtype == output.dtype


@pytest.mark.parametrize("count", [0, 1, 3])
@pytest.mark.parametrize("owner", [False, True])
def test_unified_output_release_depends_only_on_request_count(monkeypatch, count, owner):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = SimpleNamespace(
        _unified_weights=True,
        _release_stage_outputs=count > 1,
        _model_cpu_offload_modules=[object()],
        _is_output_owner_rank=lambda: owner,
    )
    original = torch.ones(2, 3, dtype=torch.uint8)
    copies = []
    cpu = torch.Tensor.cpu

    def copy_to_cpu(tensor):
        copies.append(tensor)
        return cpu(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", copy_to_cpu)
    result = MiniMaxH3Pipeline._offload_model_cpu_stage_output(pipeline, original)
    assert len(copies) == int(count > 1 and owner)
    assert result.is_meta == (count > 1 and not owner)
    if count <= 1:
        assert result is original


@pytest.mark.parametrize("entry", ["forward", "decoder", "step"])
@pytest.mark.parametrize("owner", [False, True])
def test_unified_output_entry_resets_multi_output_release(monkeypatch, entry, owner):
    """Drive real output consumers across a multi-output to single-output boundary."""
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline

    monkeypatch.setattr(module.current_omni_platform, "create_autocast_context", lambda **kwargs: nullcontext())
    pipeline = SimpleNamespace(
        device=torch.device("cpu"),
        _unified_weights=True,
        _release_stage_outputs=True,
        _model_cpu_offload_modules=[],
        _is_output_owner_rank=lambda: owner,
        load_vae_decoder=True,
        od_config=SimpleNamespace(),
        video_vae=SimpleNamespace(
            decoder_component=object(),
            decode_dtype=torch.float32,
            decode_latent=lambda latent: torch.zeros(1, 3, 2, 4, 4),
        ),
        audio_vae=SimpleNamespace(decode_latent=lambda latent: torch.zeros(1, 8)),
        _component_on_device=lambda component: nullcontext(),
        _release_stage_cache=lambda: None,
        _denoise_kwargs=lambda context: {},
        diffuse=lambda **kwargs: (torch.zeros(1), torch.zeros(1)),
        _unpack_denoised_rows=lambda *args, **kwargs: (torch.zeros(1), torch.zeros(1)),
    )
    pipeline._offload_model_cpu_stage_output = MiniMaxH3Pipeline._offload_model_cpu_stage_output.__get__(pipeline)
    pipeline._file_backed_vaes = MiniMaxH3Pipeline._file_backed_vaes.__get__(pipeline)
    pipeline.decode = MiniMaxH3Pipeline.decode.__get__(pipeline)
    copies = []
    cpu = torch.Tensor.cpu

    def copy_to_cpu(tensor):
        copies.append(tensor)
        return cpu(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", copy_to_cpu)
    for count in (3, 1):
        copies.clear()
        context = {"num_outputs": count, "seed": 41, "height": 4, "width": 4, "preencode_mp4": False}
        if entry == "forward" or (entry == "step" and count > 1):
            pipeline._prepare_request_inputs = lambda *args, **kwargs: context
            request = SimpleNamespace(prompts=["a prompt"], sampling_params=SimpleNamespace())
            result = MiniMaxH3Pipeline.forward(pipeline, request)
        elif entry == "decoder":
            payload = {
                **context,
                "video_latents": [torch.zeros(1)] * count,
                "audio_latents": [torch.zeros(1)] * count,
            }
            request = SimpleNamespace(prompts=[{"additional_information": {"minimax_h3_decode": payload}}])
            result = MiniMaxH3DecoderPipeline.forward(pipeline, request)
        else:
            state = SimpleNamespace(
                latents=torch.zeros(1),
                extra={
                    module._STEP_BRANCH: object(),
                    module._STEP_AUDIO_ROWS: torch.zeros(1),
                    module._STEP_SHAPE: {
                        **context,
                        "latent_t": 1,
                        "latent_h": 1,
                        "latent_w": 1,
                        "audio_t": 1,
                    },
                },
            )
            result = MiniMaxH3Pipeline.post_decode(pipeline, state)
        assert len(copies) == (2 * count if count > 1 and owner else 0)
        assert all(tensor.is_meta == (count > 1 and not owner) for tensor in result.output)
        assert result.output[0].dtype == torch.uint8


def test_decode_releases_only_audio_before_return(monkeypatch):
    """Video is released by the callers of ``decode`` -- after quantization."""
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    video = torch.ones((1, 1, 4, 4))
    audio = torch.ones((1, 8))
    pipeline = SimpleNamespace(
        device=torch.device("cpu"),
        video_vae=Mock(decode_latent=Mock(return_value=video)),
        audio_vae=Mock(decode_latent=Mock(return_value=audio)),
        _component_on_device=lambda component: nullcontext(),
        _offload_model_cpu_stage_output=Mock(side_effect=lambda value: value),
        _release_stage_cache=Mock(),
    )
    monkeypatch.setattr(
        module.current_omni_platform,
        "create_autocast_context",
        lambda **kwargs: nullcontext(),
    )

    actual_video, actual_audio = MiniMaxH3Pipeline.decode(
        pipeline,
        torch.zeros(1),
        torch.zeros(1),
        height=2,
        width=3,
    )

    assert actual_video.shape[-2:] == (2, 3)
    assert actual_audio is audio
    calls = pipeline._offload_model_cpu_stage_output.call_args_list
    assert len(calls) == 1
    assert calls[0].args[0] is audio


def _recording_release(events, releases):
    """Stand-in for ``_offload_model_cpu_stage_output`` that records what it got."""

    def release(value):
        events.append("release")
        releases.append(value)
        return value

    return release


def test_forward_releases_video_after_quantization_and_before_next_seed(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    # MiniMaxH3VideoVAE.decode_latent ends in frames.float(), so this is what
    # the release hook would see if it ran before the quantizer.
    decoded_dtype = torch.float32
    events: list[str] = []
    releases: list[torch.Tensor] = []

    def diffuse(**kwargs):
        events.append(f"diffuse:{kwargs['seed']}")
        return torch.zeros(1), torch.zeros(1)

    def decode(video_latent, audio_latent, *, height, width):
        events.append("decode")
        return (
            torch.zeros((1, 3, 2, height, width), dtype=decoded_dtype),
            torch.zeros((1, 8)),
        )

    # ``forward`` indexes ``preencode_mp4`` (#7018): this test drives the
    # tensor-decode branch, which is the one the release hook wraps.
    context = {"num_outputs": 2, "seed": 41, "height": 4, "width": 4, "preencode_mp4": False}
    pipeline = SimpleNamespace(
        load_vae_decoder=True,
        od_config=SimpleNamespace(),
        _extract_prompt=lambda raw: ("a prompt", {}),
        _extract_text_conditioning=lambda raw: None,
        _extract_prepared_reference_videos=lambda raw: None,
        _prepare_request_inputs=lambda *args, **kwargs: context,
        _denoise_kwargs=lambda ctx: {},
        diffuse=diffuse,
        decode=decode,
        _offload_model_cpu_stage_output=_recording_release(events, releases),
        _release_stage_cache=lambda: None,
    )
    pipeline._file_backed_vaes = MiniMaxH3Pipeline._file_backed_vaes.__get__(pipeline)
    request = SimpleNamespace(prompts=["a prompt"], sampling_params=SimpleNamespace())

    output = MiniMaxH3Pipeline.forward(pipeline, request)

    # The release must see the quantized frames, not the decoded floats.
    assert len(releases) == 2
    assert [tensor.dtype for tensor in releases] == [torch.uint8, torch.uint8]
    assert decoded_dtype is not torch.uint8
    # ... and it must still happen before the next seed reloads the DiT.
    assert events == ["diffuse:41", "decode", "release", "diffuse:42", "decode", "release"]
    assert output.output[0].dtype is torch.uint8


def test_forward_drops_the_decoded_video_before_the_next_seed_diffuses(monkeypatch):
    """Releasing the copy is not enough if a local still pins the original.

    ``_offload_model_cpu_stage_output`` hands back a *new* tensor, so the
    decoded frames stay alive for as long as anything still references them.
    The whole point of this branch is that they are gone before the next seed
    reloads the DiT, and ``diffuse`` is where that reload happens.
    """
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    decoded_refs: list[weakref.ref] = []
    alive_at_diffuse: list[int] = []

    def diffuse(**kwargs):
        alive_at_diffuse.append(sum(1 for ref in decoded_refs if ref() is not None))
        return torch.zeros(1), torch.zeros(1)

    def decode(video_latent, audio_latent, *, height, width):
        video = torch.zeros((1, 3, 2, height, width), dtype=torch.float32)
        decoded_refs.append(weakref.ref(video))
        return video, torch.zeros((1, 8))

    # ``forward`` indexes ``preencode_mp4`` (#7018): this test drives the
    # tensor-decode branch, which is the one the release hook wraps.
    context = {"num_outputs": 2, "seed": 41, "height": 4, "width": 4, "preencode_mp4": False}
    pipeline = SimpleNamespace(
        load_vae_decoder=True,
        od_config=SimpleNamespace(),
        _extract_prompt=lambda raw: ("a prompt", {}),
        _extract_text_conditioning=lambda raw: None,
        _extract_prepared_reference_videos=lambda raw: None,
        _prepare_request_inputs=lambda *args, **kwargs: context,
        _denoise_kwargs=lambda ctx: {},
        diffuse=diffuse,
        decode=decode,
        _offload_model_cpu_stage_output=lambda value: value.clone(),
        _release_stage_cache=lambda: None,
    )
    pipeline._file_backed_vaes = MiniMaxH3Pipeline._file_backed_vaes.__get__(pipeline)
    request = SimpleNamespace(prompts=["a prompt"], sampling_params=SimpleNamespace())

    MiniMaxH3Pipeline.forward(pipeline, request)

    assert len(decoded_refs) == 2
    # Seed 1's diffuse sees nothing decoded yet; seed 2's must not see seed 1's
    # decoded frames still resident.
    assert alive_at_diffuse == [0, 0]


def test_post_decode_releases_video_after_quantization(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    events: list[str] = []
    releases: list[torch.Tensor] = []

    def decode(video_latent, audio_latent, *, height, width):
        events.append("decode")
        return (
            torch.zeros((1, 3, 2, height, width), dtype=torch.float16),
            torch.zeros((1, 8)),
        )

    pipeline = SimpleNamespace(
        od_config=SimpleNamespace(),
        _unpack_denoised_rows=lambda *args, **kwargs: (torch.zeros(1), torch.zeros(1)),
        load_vae_decoder=True,
        decode=decode,
        _offload_model_cpu_stage_output=_recording_release(events, releases),
        _release_stage_cache=lambda: None,
    )
    state = SimpleNamespace(
        latents=torch.zeros(1),
        extra={
            module._STEP_BRANCH: object(),
            module._STEP_AUDIO_ROWS: torch.zeros(1),
            module._STEP_SHAPE: {
                "latent_t": 1,
                "latent_h": 1,
                "latent_w": 1,
                "audio_t": 1,
                "height": 4,
                "width": 4,
            },
        },
    )

    output = MiniMaxH3Pipeline.post_decode(pipeline, state)

    assert events == ["decode", "release"]
    assert len(releases) == 1
    assert releases[0].dtype is torch.uint8
    assert output.output[0] is releases[0]


@pytest.mark.parametrize(
    ("available", "initialized", "rank", "expected"),
    [(False, False, 7, True), (True, False, 7, True), (True, True, 0, True), (True, True, 1, False)],
)
def test_output_owner_rank_matches_executor_contract(monkeypatch, available, initialized, rank, expected):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    monkeypatch.setattr(module.dist, "is_available", lambda: available)
    monkeypatch.setattr(module.dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(module.dist, "get_rank", lambda: rank)

    assert MiniMaxH3Pipeline._is_output_owner_rank() is expected


@pytest.mark.parametrize("load_text_encoder", [True, False])
def test_h3_model_cpu_offload_registers_direct_vae_stages(monkeypatch, load_text_encoder):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = torch.nn.Linear(2, 2)
    pipeline.transformers_ref = torch.nn.Linear(2, 2)
    pipeline.video_vae = torch.nn.Linear(2, 2)
    pipeline.audio_vae = torch.nn.Linear(2, 2)
    pipeline._encoder_modules = ["text_encoder"] if load_text_encoder else []
    if load_text_encoder:
        pipeline.text_encoder = torch.nn.Linear(2, 2)
    apply_offload = Mock()
    remove_offload = Mock()
    monkeypatch.setattr(module, "apply_sequential_offload", apply_offload)
    monkeypatch.setattr(module, "remove_sequential_offload", remove_offload)

    pipeline.enable_omni_model_cpu_offload(
        device=torch.device("cpu"),
        pin_memory=False,
        use_hsdp=False,
    )

    dits = [pipeline.transformer, pipeline.transformers_ref]
    stages = [*([pipeline.text_encoder] if load_text_encoder else []), pipeline.video_vae, pipeline.audio_vae]
    apply_offload.assert_called_once_with(
        dit_modules=dits,
        encoder_modules=stages,
        device=torch.device("cpu"),
        pin_memory=False,
        use_hsdp=False,
        offload_initial_dits=True,
    )

    pipeline.disable_omni_model_cpu_offload()

    remove_offload.assert_called_once_with([*dits, *stages])


def test_h3_model_cpu_offload_keeps_unselected_vaes_resident(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = torch.nn.Linear(2, 2)
    pipeline.transformers_ref = torch.nn.Linear(2, 2)
    pipeline.text_encoder = torch.nn.Linear(2, 2)
    pipeline.video_vae = torch.nn.Linear(2, 2)
    pipeline.audio_vae = torch.nn.Linear(2, 2)
    apply_offload = Mock()
    monkeypatch.setattr(module, "apply_sequential_offload", apply_offload)

    pipeline.enable_omni_model_cpu_offload(
        device=torch.device("cpu"),
        pin_memory=False,
        use_hsdp=False,
        offload_components=frozenset({"dit", "text_encoder"}),
    )

    dits = [pipeline.transformer, pipeline.transformers_ref]
    stages = [pipeline.text_encoder, pipeline.video_vae, pipeline.audio_vae]
    apply_offload.assert_called_once_with(
        dit_modules=dits,
        encoder_modules=stages,
        device=torch.device("cpu"),
        pin_memory=False,
        use_hsdp=False,
        offload_initial_dits=True,
        offload_dit_modules=dits,
        offload_encoder_modules=[pipeline.text_encoder],
    )


def test_h3_model_cpu_offload_rejects_unloaded_selected_encoder(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = torch.nn.Linear(2, 2)
    pipeline.transformers_ref = torch.nn.Linear(2, 2)
    pipeline.text_encoder = None
    pipeline.video_vae = torch.nn.Linear(2, 2)
    pipeline.audio_vae = torch.nn.Linear(2, 2)
    apply_offload = Mock()
    monkeypatch.setattr(module, "apply_sequential_offload", apply_offload)

    with pytest.raises(ValueError, match="no loaded text encoder"):
        pipeline.enable_omni_model_cpu_offload(
            device=torch.device("cpu"),
            pin_memory=False,
            use_hsdp=False,
            offload_components=frozenset({"text_encoder"}),
        )

    apply_offload.assert_not_called()


@pytest.mark.parametrize("decode_fails", [False, True])
def test_h3_model_cpu_offload_scopes_direct_vae_call(monkeypatch, decode_fails):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    component = torch.nn.Linear(2, 2)
    events: list[tuple[Any, ...]] = []

    @contextmanager
    def record_component(value):
        events.append(("activate", value))
        try:
            yield
        finally:
            events.append(("offload", value))

    monkeypatch.setattr(module, "sequential_offload_component", record_component)
    pipeline._model_cpu_offload_modules = [component]

    def decode():
        with pipeline._component_on_device(component):
            events.append(("decode", component))
            if decode_fails:
                raise RuntimeError("decode failed")

    if decode_fails:
        with pytest.raises(RuntimeError, match="decode failed"):
            decode()
    else:
        decode()

    assert events == [
        ("activate", component),
        ("decode", component),
        ("offload", component),
    ]


@pytest.fixture
def media_pipeline(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
    from vllm_omni.diffusion.models.minimax_h3.vae import _VideoVAEPartProxy

    pipeline = object.__new__(module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.video_vae = Mock(spec=module.MiniMaxH3VideoVAE)
    pipeline.video_vae.is_distributed_enabled.return_value = False
    pipeline.video_vae.encoder_component = _VideoVAEPartProxy(pipeline.video_vae, "encoder")
    pipeline.audio_vae = Mock()
    pipeline._model_cpu_offload_modules = [pipeline.video_vae, pipeline.audio_vae]
    monkeypatch.setattr(module, "_dit_cpu_rank_world", lambda: (None, 0, 1))
    return pipeline


@pytest.mark.parametrize("encode_fails", [False, True])
def test_h3_model_cpu_offload_batches_visual_reference_scope(monkeypatch, media_pipeline, encode_fails):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    pipeline = media_pipeline
    events = []

    @contextmanager
    def record_component(value):
        events.append(("activate", value))
        try:
            yield
        finally:
            events.append(("offload", value))

    def encode_image(image):
        events.append(("encode", image.size))
        if encode_fails and image.width == 32:
            raise RuntimeError("encode failed")
        return torch.ones(image.width // 16, 4)

    pipeline.video_vae.encode_image.side_effect = encode_image
    monkeypatch.setattr(module, "sequential_offload_component", record_component)
    images = (torch.zeros(16, 16, 3, dtype=torch.uint8), torch.zeros(16, 32, 3, dtype=torch.uint8))

    if encode_fails:
        with pytest.raises(RuntimeError, match="encode failed"):
            pipeline._encode_local_media(_media(images=images))
    else:
        result = pipeline._encode_local_media(_media(images=images))
        assert result.visual_condition.shape == (3, 4)
        assert result.visual_condition_shapes == ((1, 1, 1), (1, 1, 2))

    assert events == [
        ("activate", pipeline.video_vae),
        ("encode", (16, 16)),
        ("encode", (32, 16)),
        ("offload", pipeline.video_vae),
    ]


def test_h3_model_cpu_offload_shares_image_and_video_scope(monkeypatch, mocker, media_pipeline):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    pipeline = media_pipeline
    events = []

    @contextmanager
    def record_component(value):
        events.append(("activate", value))
        try:
            yield
        finally:
            events.append(("offload", value))

    def encode_image(image):
        events.append(("image", image.size))
        return torch.ones(1, 4)

    def encode_video(frames):
        events.append(("video", frames.shape))
        return torch.ones(3, 4), (3, 2, 2)

    pipeline.video_vae.encode_image.side_effect = encode_image
    pipeline.video_vae.encode_video.side_effect = encode_video
    monkeypatch.setattr(module, "sequential_offload_component", record_component)
    media = _media(
        images=(torch.zeros(16, 16, 3, dtype=torch.uint8), torch.zeros(16, 32, 3, dtype=torch.uint8)),
        videos=(torch.zeros(12, 32, 32, 3, dtype=torch.uint8),),
        video_audios=(None,),
    )
    scope = mocker.spy(pipeline, "_component_on_device")
    result = pipeline._encode_local_media(media)

    scope.assert_called_once_with(pipeline.video_vae.encoder_component)
    assert result.visual_condition.shape == (5, 4)
    assert result.visual_condition_shapes == ((1, 1, 1), (1, 1, 2), (3, 2, 2))
    assert events == [
        ("activate", pipeline.video_vae),
        ("image", (16, 16)),
        ("image", (32, 16)),
        ("video", (12, 32, 32, 3)),
        ("offload", pipeline.video_vae),
    ]


@pytest.mark.parametrize("encode_fails", [False, True])
def test_h3_model_cpu_offload_shares_embedded_and_standalone_audio_scope(monkeypatch, media_pipeline, encode_fails):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    pipeline = media_pipeline
    events: list[tuple] = []

    @contextmanager
    def record_component(value):
        events.append(("activate", value))
        try:
            yield
        finally:
            events.append(("offload", value))

    def encode_waveform(waveform, sample_rate):
        events.append(("audio", int(waveform[0]), sample_rate))
        if encode_fails:
            raise RuntimeError("audio encode failed")
        return torch.ones(80, 32), 80

    pipeline.audio_vae.encode_waveform.side_effect = encode_waveform
    monkeypatch.setattr(module, "sequential_offload_component", record_component)

    media = _media(audios=((torch.ones(32_000), 16_000),))

    if encode_fails:
        with pytest.raises(RuntimeError, match="audio encode failed"):
            pipeline._encode_local_media(media)
    else:
        result = pipeline._encode_local_media(media)
        assert result.audio_condition.shape == (80, 32)
        assert result.audio_condition_lengths == (80,)
        assert events[1:-1] == [("audio", 1, 16_000)]

    assert events[0] == ("activate", pipeline.audio_vae)
    assert events[-1] == ("offload", pipeline.audio_vae)
    assert events.count(("activate", pipeline.audio_vae)) == 1
    assert events.count(("offload", pipeline.audio_vae)) == 1


@pytest.mark.parametrize("distributed", [False, True])
def test_manual_component_offload_wins_over_requested_model_offload(distributed):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(
        diffusion_offload_config=None,
        enable_cpu_offload=True,
        enable_layerwise_offload=not distributed,
        enable_distributed_layerwise_offload=distributed,
    )
    pipeline._model_cpu_offload_modules = []
    pipeline.text_encoder = Mock()
    expected = torch.ones(2, 3)
    pipeline.text_encoder.encode_ids.return_value = expected
    component = Mock()

    actual = pipeline._encode_text_hidden(torch.tensor([1, 2]), {})
    with pipeline._component_on_device(component):
        component.load_to_device.assert_called_once_with()
        component.offload_to_cpu.assert_not_called()

    assert actual is expected
    pipeline.text_encoder.load_to_device.assert_called_once_with()
    pipeline.text_encoder.offload_to_cpu.assert_called_once_with()
    component.offload_to_cpu.assert_called_once_with()


def test_requested_model_offload_without_backend_uses_resident_components():
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(
        diffusion_offload_config=None,
        enable_cpu_offload=True,
        enable_layerwise_offload=False,
        enable_distributed_layerwise_offload=False,
    )
    pipeline._model_cpu_offload_modules = []
    pipeline.text_encoder = Mock()
    expected = torch.ones(2, 3)
    pipeline.text_encoder.encode_ids.return_value = expected

    actual = pipeline._encode_text_hidden(torch.tensor([1, 2]), {})

    assert actual is expected
    pipeline.text_encoder.load_to_device.assert_called_once_with()
    pipeline.text_encoder.encode_ids.assert_called_once()
