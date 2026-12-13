# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""IC release grids, independent noise, sequential fusion and real sampler inputs."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.data import resolve_model_class_name
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_pack_audio_latent
from vllm_omni.diffusion.models.minimax_h3.sampling import MiniMaxH3Model, MiniMaxH3ModelBatch
from vllm_omni.diffusion.models.regenerate_ic import adapter as ic
from vllm_omni.diffusion.sampler import ModelEvaluation, SamplingState
from vllm_omni.errors import OmniClientError
from vllm_omni.model_extras import get_video_generation_defaults
from vllm_omni.model_extras.regenerate_ic import IC_MODEL_ID

from .test_minimax_h3_step_execution import _make_branch, _SegmentMeanModel

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "steps,expected",
    [
        (3, [0.834942, 0.696852, 0.468753, 0]),
        (4, [0.923077, 0.834942, 0.696852, 0.468753, 0]),
        (8, [1.0, 0.99391, 0.984288, 0.966064, 0.923077, 0.834942, 0.696852, 0.468753, 0]),
    ],
)
def test_ic_release_grids(steps, expected):
    assert ic.ic_shifted_sigmas(steps) == pytest.approx(expected, abs=1e-6)


def test_ic_noise_matches_released_reference_then_target_order():
    reference = torch.ones(12, 96)
    anchor, target = ic.ic_initial_noise(reference, rows=48, seed=42, device=torch.device("cpu"))
    rng = torch.Generator().manual_seed(42)
    expected_anchor = 0.999 * reference + 0.001 * torch.randn(12, 96, generator=rng)
    expected_target = torch.randn(1, 48, 96, generator=rng)[0]
    assert torch.equal(anchor, expected_anchor)
    assert torch.equal(target, expected_target)


def test_refinement_places_prior_rows_on_each_noise_device():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    video, audio = MiniMaxH3Pipeline._renoise_rows(
        (torch.zeros(1, 24, 2, 8, 12), torch.zeros(2, 32, 3)),
        noise_video=torch.empty(48, 96, device="meta"),
        noise_audio=torch.zeros(6, 32),
        sigma_video=0.8,
        sigma_audio=0.3,
    )
    assert video.device.type == "meta"
    assert audio.device.type == "cpu"
    assert torch.equal(audio, torch.zeros_like(audio))


def _ic_pipeline(adapter):
    from vllm_omni.diffusion.models.minimax_h3.latent_upscaler import MiniMaxH3LatentUpscaleTarget
    from vllm_omni.diffusion.models.regenerate_ic.pipeline import RegenerateH3Pipeline

    pipeline = object.__new__(RegenerateH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.default_video_shift = 12.0
    pipeline.default_audio_shift = 3.0
    pipeline.load_vae_encoder = True
    pipeline.od_config = SimpleNamespace(cache_backend="none", additional_config={}, step_execution=False)
    pipeline._refinement_adapter = adapter
    pipeline._quality_policy = SimpleNamespace(resolve=lambda **_kwargs: SimpleNamespace(cache_dit=None))
    pipeline._cache_dit_runtime = SimpleNamespace(prepare=lambda _plan: None)
    pipeline._validate_refine_token_budget = lambda **_kwargs: None
    requested = {}

    def resolve_upscale(extra, *, latent_h, latent_w):
        requested["upscale"] = (extra["latent_upscale"], latent_h, latent_w)
        return MiniMaxH3LatentUpscaleTarget(latent_height=8, latent_width=12, scale=2.0)

    pipeline._resolve_latent_upscale = resolve_upscale
    return pipeline, requested


def _draft_conditioning(*, video_mask=None, audio=True):
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning

    latent_t, height, width, audio_t = 2, 64, 96, 3
    rows = latent_t * (height // 32) * (width // 32)
    return MiniMaxH3EncoderConditioning(
        hidden_states=torch.zeros(5, 4, dtype=torch.bfloat16),
        token_tags=torch.ones(5, dtype=torch.long),
        task="ref2va",
        height=height,
        width=width,
        num_frames=124,
        latent_t=latent_t,
        audio_t=audio_t,
        video_edit_clean_rows=torch.linspace(-1, 1, rows * 96).reshape(rows, 96),
        video_edit_mask=torch.zeros(latent_t, 4, 6) if video_mask is None else video_mask,
        audio_edit_clean_rows=torch.full((2 * audio_t, 32), 0.75) if audio else None,
        audio_edit_mask=torch.zeros(2, audio_t) if audio else None,
        audio_edit_source_t=audio_t if audio else 0,
    )


def _sampling(**extra):
    return SimpleNamespace(
        extra_args=extra,
        quality=None,
        seed=17,
        num_outputs_per_prompt=1,
        lora_request=None,
        lora_scale=1.0,
        num_inference_steps=None,
    )


def _bundle(root):
    targets = {
        "attn.to_q": (8, 8),
        "attn.to_k": (8, 8),
        "attn.to_v": (8, 8),
        "attn.to_out.0": (8, 8),
        "ff.net.0.proj": (32, 8),
        "ff.net.2": (8, 16),
    }
    roots = ("transformer_blocks.0", "transformer_blocks.1", "token_refiner.refiner_blocks.0")
    generator = torch.Generator().manual_seed(0)
    lora = {}
    for layer in roots:
        for target, (out_features, in_features) in targets.items():
            stem = f"transformer.{layer}.{target}"
            lora[stem + ".lora_A.weight"] = torch.randn(384, in_features, generator=generator)
            lora[stem + ".lora_B.weight"] = torch.randn(out_features, 384, generator=generator) / 128
    (root / "lora").mkdir()
    upscaler = root / ic.IC_UPSCALER_FILE
    upscaler.parent.mkdir()
    upscaler.touch()

    save_file(lora, str(root / ic.IC_LORA_FILE), metadata={"format": "lora"})
    (root / "config.json").write_text(
        json.dumps({"name": "Open-H3-Regenerate-2K-IC", "base_component": "transformer_ref"})
    )
    (root / "assets").mkdir()
    save_file({"audio_latents": torch.zeros(2, 32, 3)}, str(root / ic.IC_SILENCE_FILE))
    hf = {k: (v[:256] if k.endswith(".lora_A.weight") else v[:, :256]) * 0.125 for k, v in lora.items()}
    for stem, shape in [("linear_1", (8, 4)), ("linear_2", (4, 8))]:
        for target in ("time_embedder", "endpoint_time_embedder"):
            hf[f"transformer.{target}.{stem}.lora_A.weight"] = torch.ones(256, shape[1]) * 0.01
            hf[f"transformer.{target}.{stem}.lora_B.weight"] = (
                torch.ones(shape[0], 256) * (0.03 if target.startswith("endpoint") else 0.02) * (3 / 256)
            )
    save_file(
        hf,
        str(root / ic.IC_HYPERFLOW_FILE),
        metadata={
            "hyperflow": "true",
            "hyperflow_version": "1.0",
            "hyperflow_video_shift": "12.0",
            "time_embedder_dtype": "fp32",
            "hyperflow_sigmas": json.dumps(ic.IC_RAW_SIGMAS),
            "lora_rank": "256",
            "lora_alpha": "256",
            "hyperflow_gate": ".25",
        },
    )
    sharp = {}
    for i in range(2):
        prefix = f"diffusion_model.blocks.{i}"
        sharp[prefix + ".attn.qkv_proj.lora_A.weight"] = torch.ones(64, 8) * 0.05
        sharp[prefix + ".attn.qkv_proj.lora_B.weight"] = torch.arange(24 * 64).reshape(24, 64).float() * 0.001
        sharp[prefix + ".adaln_proj.linear.lora_A.weight"] = torch.ones(64, 8)
        sharp[prefix + ".adaln_proj.linear.lora_B.weight"] = torch.zeros(144, 64)
    save_file(sharp, str(root / ic.IC_SHARP_FILE))
    return ic.MiniMaxH3RegenerateICAdapter.from_path(root, head_dim=4, num_blocks=2, num_refiner_blocks=1)


def test_ic_fusion_preserves_original_endpoint_weights_and_merge_order(tmp_path):
    adapter = _bundle(tmp_path)
    for fusion in (adapter.hyperflow, adapter.sharp, adapter.fusion):
        fusion._device = torch.device("cpu")
    source = torch.full((8, 4), 0.1)
    loaded = dict(adapter.apply([("time_embedder.proj_in.weight", source)]))
    delta = torch.full_like(source, 0.0006)
    torch.testing.assert_close(loaded["hyperflow_endpoint.proj_in.weight"], source + 1.5 * delta)
    torch.testing.assert_close(loaded["time_embedder.proj_in.weight"], source + delta)
    assert loaded["hyperflow_endpoint.proj_in.weight"].data_ptr() != loaded["time_embedder.proj_in.weight"].data_ptr()


def test_ic_uses_released_silence_and_rejects_other_durations(tmp_path):
    adapter = _bundle(tmp_path)
    assert torch.equal(
        adapter.silence_rows(num_frames=124, audio_t=3), minimax_h3_pack_audio_latent(torch.zeros(2, 32, 3))
    )
    with pytest.raises(OmniClientError, match="124"):
        adapter.silence_rows(num_frames=125, audio_t=3)


@pytest.mark.parametrize(
    "width,height,aligned,top",
    [(3840, 2160, 2176, 8), (1920, 1080, 1088, 4), (2560, 1440, 1440, 0)],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_ic_output_keeps_center_rows_of_the_aligned_canvas(tmp_path, width, height, aligned, top, legacy):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import _minimax_h3_output_canvas

    pipeline, _ = _ic_pipeline(_bundle(tmp_path))
    del pipeline._resolve_latent_upscale
    pipeline.latent_upscaler = object()
    source = _draft_conditioning()
    sampling = _sampling(latent_upscale={"height": height, "width": width}) if legacy else _sampling()
    output_size = None if legacy else (width, height)
    context = pipeline._prepare_refinement_inputs(source, sampling, num_steps=3, output_size=output_size)
    target = context["latent_upscale"]
    assert (target.height, target.width) == (aligned, width)
    assert _minimax_h3_output_canvas(context, target) == (height, width)
    assert context["crop_top"] == top


def test_ic_crops_an_already_aligned_canvas_without_upscaling():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import _minimax_h3_output_canvas

    pipeline, _ = _ic_pipeline(None)
    del pipeline._resolve_latent_upscale
    pipeline.latent_upscaler = object()
    target, crop_top = pipeline._resolve_refinement_canvas(None, output_size=(1920, 1080), latent_h=68, latent_w=120)
    assert target is None
    assert _minimax_h3_output_canvas({"height": 1088, "width": 1920, "crop_top": crop_top}, target) == (1080, 1920)


def test_sampler_delivers_next_sigma_endpoint_and_clean_audio_timestep():
    branch, video, audio = _make_branch(text_len=5, latent_t=2, latent_h=4, latent_w=6, audio_t=3, seed=42)

    class RecordingModel(_SegmentMeanModel):
        hyperflow_gate = 0.25

        def __call__(self, **kwargs):
            self.last = kwargs
            return super().__call__(**kwargs)

    model = RecordingModel()
    branch.locked_audio_rows = torch.zeros_like(audio)
    state = SamplingState((video[branch.update_mask_dev], audio), ([0.8, 0.4, 0], [0.6, 0.2, 0]))
    adapter = MiniMaxH3Model(model, branch, (video, audio))
    outputs = MiniMaxH3ModelBatch({state: adapter})([ModelEvaluation(state, state.latents, (0.8, 0.6))])
    assert len(outputs) == 1
    call = model.last
    times = call["unique_timesteps"]
    assert torch.equal(call["endpoint_timesteps"], torch.where(torch.isclose(times, times.new_tensor(0.2)), 0.6, times))
    assert not bool(torch.isclose(times, times.new_tensor(0.4)).any())


def test_direct_ic_routing_and_default_refinement_are_up3():
    assert resolve_model_class_name(IC_MODEL_ID) == "RegenerateH3Pipeline"
    defaults = get_video_generation_defaults("RegenerateH3Pipeline")
    assert (defaults.width, defaults.height, defaults.num_inference_steps) == (1344, 768, 3)


def test_regenerate_preserved_audio_is_ready_for_the_decoder_device(tmp_path):
    pipeline, _ = _ic_pipeline(_bundle(tmp_path))
    pipeline.device = torch.device("meta")
    context = pipeline._prepare_refinement_inputs(_draft_conditioning(), _sampling(), num_steps=3)
    assert context["source_audio_latent"].device == pipeline.device


def test_ic_registry_formats_native_video_audio_and_metadata(tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.registry import get_diffusion_post_process_func

    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="RegenerateH3Pipeline")
    postprocess = get_diffusion_post_process_func(config)
    assert postprocess is not None
    video = torch.zeros(1, 2, 4, 6, 3, dtype=torch.uint8)
    audio = torch.zeros(1, 2, 16)
    output = postprocess((video, audio), output_type="pt")
    assert output["video"] is video
    assert output["audio"] is audio
    assert output["fps"] == 24
    assert output["audio_sample_rate"] == 32000


def test_ic_wrapper_preserves_caller_media_and_sampling(monkeypatch):
    from vllm_omni.diffusion.models.regenerate_ic.pipeline import (
        MiniMaxH3Pipeline,
        RegenerateH3Pipeline,
    )

    pipeline = object.__new__(RegenerateH3Pipeline)
    pipeline._refinement_adapter = SimpleNamespace(check_request=lambda _: 3)
    prepared_calls = []

    def local(self, prompt, sampling, *, refine_source_video):
        prepared_calls.append((prompt, sampling, refine_source_video))
        return _draft_conditioning(), None

    monkeypatch.setattr(MiniMaxH3Pipeline, "_prepare_local_conditioning", local)
    monkeypatch.setattr(RegenerateH3Pipeline, "_prepare_refinement_inputs", lambda self, *_args, **_kw: {})
    sampling = _sampling()
    original_extra = dict(sampling.extra_args)
    prompt = {"prompt": "A home video of a workbench", "multi_modal_data": {"source_video": "camera.mp4"}}
    pipeline._prepare_request_inputs(prompt, sampling)
    prepared, prepared_sampling, is_refinement = prepared_calls[0]
    assert prompt["multi_modal_data"] == {"source_video": "camera.mp4"}
    assert sampling.extra_args == original_extra
    assert prepared["multi_modal_data"]["video"] == ["camera.mp4"]
    assert prepared_sampling.extra_args["task"] == "ref2va"
    assert is_refinement


@pytest.mark.parametrize("typed_cache", [False, True])
def test_ic_constructor_disables_adaln_cache_for_both_config_forms(tmp_path, monkeypatch, typed_cache):
    from vllm_omni.diffusion.data import DiffusionCacheConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.regenerate_ic.pipeline import (
        MiniMaxH3Pipeline,
        RegenerateH3Pipeline,
    )

    base = tmp_path / "Ref2VA"
    (base / "transformer").mkdir(parents=True)
    (base / "model_index.json").write_text("{}")
    (base / "transformer/config.json").write_text("{}")
    config = OmniDiffusionConfig(model=str(tmp_path), additional_config={"regenerate_base_model_path": str(tmp_path)})
    config.cache_config = DiffusionCacheConfig() if typed_cache else {"minimax_h3_adaln_cache": True}

    def init(self, **kwargs):
        self.load_text_encoder = True
        self.load_vae_encoder = True
        self._refinement_adapter = object()

    monkeypatch.setattr(MiniMaxH3Pipeline, "__init__", init)
    RegenerateH3Pipeline(od_config=config)
    assert config.cache_config["minimax_h3_adaln_cache"] is False
    assert config.cache_config["minimax_h3_adaln_offload"] is False
    assert config.task_type == "ref2va"
    assert config.lora_path is None


def test_native_embedding_interpolates_the_distinct_endpoint_profile():
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

    class Projection(torch.nn.Module):
        def forward(self, x):
            return x, None

    class Refiner(torch.nn.Module):
        def forward(self, x, **kwargs):
            return x

    class Embedding(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, x):
            return self.scale * x[:, None]

    model = object.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.hidden_size = 2
    model.video_patch_proj = Projection()
    model.audio_patch_proj = Projection()
    model.condition_proj = Projection()
    model.token_refiner = Refiner()
    model.time_embedder = Embedding(3)
    model.hyperflow_endpoint = Embedding(5)
    model.hyperflow_gate = 0.25
    times = torch.tensor([0.2, 1.0])
    endpoints = torch.tensor([0.6, 1.0])
    _, embedded = model._embed(
        x=torch.ones(1, 4, 2),
        audio_x=torch.ones(1, 4, 2),
        text_embeddings_selected=torch.ones(2, 2),
        unique_timesteps=times,
        endpoint_timesteps=endpoints,
        img_pos=torch.tensor([0]),
        audio_pos=torch.tensor([1]),
        text_pos=torch.tensor([2, 3]),
        refiner_cu_seqlens=torch.tensor([0, 2, 2], dtype=torch.int32),
        refiner_max_seqlen=2,
        seq_len=4,
        device=torch.device("cpu"),
        local_span=(0, 4),
    )
    expected = 3 * times + 0.25 * (5 * endpoints - 3 * times)
    torch.testing.assert_close(embedded[:, 0], expected)


def test_ic_build_and_denoise_keep_reference_anchor_and_audio_fixed(tmp_path):
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_denoise_loop

    adapter = _bundle(tmp_path)
    pipeline, _ = _ic_pipeline(adapter)

    class HyperflowModel(_SegmentMeanModel):
        hyperflow_gate = 0.25

    model = HyperflowModel()
    pipeline.transformer = model
    pipeline._transformer_for_task = lambda _: model
    pipeline.partition = "ref2va"
    source = _draft_conditioning()
    counted = {}
    pipeline._validate_refine_token_budget = lambda **kwargs: counted.update(kwargs)
    context = pipeline._prepare_refinement_inputs(source, _sampling(), num_steps=3)
    assert context["task"] == "ref2va"
    assert context["video_shift"] == 12.0
    assert context["num_steps"] == 3
    assert torch.equal(context["visual_condition"], source.video_edit_clean_rows)
    assert context["ref_blocks"] == [{"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 0}]
    assert counted["ref_blocks"] == context["ref_blocks"]
    assert torch.equal(context["source_audio_latent"], torch.full((2, 32, 3), 0.75))

    kwargs = pipeline._denoise_kwargs(context)
    kwargs.update(latent_h=8, latent_w=12)
    built = pipeline._build_denoise_inputs(
        **kwargs,
        init_latents=(torch.zeros(1, 24, 2, 8, 12), torch.zeros(2, 32, 3)),
        refine=context["latent_refine"],
    )
    branch = built["branch"]
    expected_anchor, _ = ic.ic_initial_noise(source.video_edit_clean_rows, rows=48, seed=17, device=pipeline.device)
    assert torch.equal(built["cond_anchor"], expected_anchor)
    video, audio = minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        initial_video_rows=built["video_rows"],
        initial_audio_rows=built["audio_rows"],
        keyframe_cond_rows=built["cond_anchor"],
        audio_ref_rows=None,
        sigmas_video=built["sigmas_video"],
        sigmas_audio=built["sigmas_audio"],
        device=pipeline.device,
    )
    assert len(model.calls) == 3
    assert torch.isfinite(video).all()
    assert torch.equal(video[~branch.update_mask_dev], expected_anchor)
    assert torch.equal(audio, torch.zeros_like(audio))


def test_ic_refuses_custom_grids_and_cfg(tmp_path):
    adapter = _bundle(tmp_path)
    assert adapter.check_request(_sampling()) == 3
    for key, value in [("sigmas", [1.0, 0.0]), ("guidance_scale", 2.0)]:
        sampling = _sampling()
        setattr(sampling, key, value)
        with pytest.raises(OmniClientError):
            adapter.check_request(sampling)


def test_prepare_edit_video_cover_crops_instead_of_stretching(monkeypatch, tmp_path):
    from vllm_omni.model_executor.models.minimax_h3 import reference_video

    commands: list[list[str]] = []
    monkeypatch.setattr(reference_video, "_probe_video", lambda _path: {"frame_count": 121, "audio_codecs": ()})
    monkeypatch.setattr(reference_video.subprocess, "run", lambda command, **_kwargs: commands.append(command))
    for cover in (False, True):
        reference_video.prepare_edit_video(
            tmp_path / "draft.mp4",
            target_width=1344,
            target_height=768,
            target_frame_count=124,
            workdir=str(tmp_path / "prepared"),
            cover=cover,
        )
    stretched, covered = (command[command.index("-vf") + 1] for command in commands)
    assert "scale=1344:768:flags=lanczos" in stretched and "crop" not in stretched
    assert "scale=1344:768:force_original_aspect_ratio=increase:flags=bilinear,crop=1344:768" in covered
    assert covered.endswith("tpad=stop_mode=clone:stop=-1")


def test_draft_is_upscaled_once_for_every_output_seed():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.load_vae_decoder = False
    draft, silence = torch.zeros(1, 24, 2, 4, 6), torch.zeros(2, 32, 3)
    target = SimpleNamespace(height=128, width=192)
    pipeline._prepare_request_inputs = lambda _prompt, _sampling: {
        "num_outputs": 2,
        "seed": 5,
        "latent_upscale": target,
        "latent_refine": object(),
        "refine_source_latents": (draft, silence),
        "source_audio_latent": None,
        "preencode_mp4": False,
    }
    pipeline._denoise_kwargs = lambda _context: {}
    upscaled, refined = [], []

    def upscale(video_latent, requested):
        assert video_latent is draft and requested is target
        upscaled.append(torch.ones(1, 24, 2, 8, 12))
        return upscaled[-1]

    def refine(video_latent, audio_latent, *, context, seed):
        assert video_latent is upscaled[0] and audio_latent is silence
        refined.append(seed)
        return video_latent + seed, audio_latent

    pipeline._upscaled_latent = upscale
    pipeline._refined_latents = refine
    output = pipeline.forward(SimpleNamespace(prompts=["draft"], sampling_params=SimpleNamespace()))

    assert len(upscaled) == 1 and refined == [5, 6]
    videos = output.output["payload"]["trajectory"]["latents"]["video"]
    assert [float(video[0, 0, 0, 0, 0]) for video in videos] == [6.0, 7.0]
