# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""IC release factors, sampler inputs and media contracts."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.data import resolve_model_class_name
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_denoise_loop
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import _minimax_h3_output_canvas
from vllm_omni.diffusion.models.regenerate_ic import adapter as ic
from vllm_omni.diffusion.models.regenerate_ic.config import IC_MODEL_ID, resolve_ic_output_size
from vllm_omni.diffusion.models.regenerate_ic.pipeline import RegenerateH3Pipeline
from vllm_omni.diffusion.registry import DiffusionModelRegistry
from vllm_omni.errors import OmniClientError
from vllm_omni.model_extras import get_video_generation_defaults

from .test_minimax_h3_regenerate import _draft_conditioning, _sampling, _write_bundle
from .test_minimax_h3_step_execution import _SegmentMeanModel

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def adapter(tmp_path):
    original = _write_bundle(tmp_path)

    def factors(rank, scale):
        return {
            key: torch.ones(rank, value.shape[1])
            if key.endswith(".lora_A.weight")
            else torch.full((value.shape[0], rank), scale)
            for key, value in original.items()
        }

    save_file(factors(384, -0.5), tmp_path / ic.IC_LORA_FILE, metadata={"format": "lora"})
    (tmp_path / "config.json").write_text(
        json.dumps({"name": "Open-H3-Regenerate-2K-IC", "base_component": "transformer_ref"})
    )
    (tmp_path / "assets").mkdir()
    save_file({"audio_latents": torch.zeros(2, 32, 3)}, tmp_path / ic.IC_SILENCE_FILE)
    hf = factors(256, 0.75)
    for layer, rows, cols in [("linear_1", 8, 4), ("linear_2", 4, 8)]:
        for target, delta in [("time_embedder", 2.0), ("endpoint_time_embedder", 3.0)]:
            prefix = f"transformer.{target}.{layer}"
            hf[prefix + ".lora_A.weight"] = torch.ones(256, cols)
            hf[prefix + ".lora_B.weight"] = torch.full((rows, 256), delta / 256)
    save_file(
        hf,
        tmp_path / ic.IC_HYPERFLOW_FILE,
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
        sharp[prefix + ".attn.qkv_proj.lora_A.weight"] = torch.ones(64, 8)
        sharp[prefix + ".attn.qkv_proj.lora_B.weight"] = torch.cat(
            [torch.full((8, 64), delta / 64) for delta in (0.5, 2.5, 4.5)]
        )
        sharp[prefix + ".adaln_proj.linear.lora_A.weight"] = torch.ones(64, 8)
        sharp[prefix + ".adaln_proj.linear.lora_B.weight"] = torch.zeros(144, 64)
    save_file(sharp, tmp_path / ic.IC_SHARP_FILE)
    return ic.MiniMaxH3RegenerateICAdapter.from_path(tmp_path, head_dim=4, num_blocks=2, num_refiner_blocks=1)


def test_ic_fuses_distinct_endpoints_and_rounds_after_each_adapter(adapter):
    for fusion in (adapter.hyperflow, adapter.sharp, adapter.fusion):
        fusion._device = torch.device("cpu")
    source = torch.full((8, 4), 0.125)
    qkv = torch.ones(24, 8, dtype=torch.bfloat16)
    loaded = dict(adapter.apply([("time_embedder.proj_in.weight", source), ("blocks.0.attn.qkv_proj.weight", qkv)]))
    torch.testing.assert_close(loaded["hyperflow_endpoint.proj_in.weight"], source + 3)
    torch.testing.assert_close(loaded["time_embedder.proj_in.weight"], source + 2)
    expected = torch.tensor([2, 4, 6], dtype=qkv.dtype).repeat_interleave(4).repeat(2)
    torch.testing.assert_close(loaded["blocks.0.attn.qkv_proj.weight"], expected[:, None].expand_as(qkv))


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


def test_ic_model_id_loads_source_video_refiner():
    model_class_name = resolve_model_class_name(IC_MODEL_ID)
    assert model_class_name == "RegenerateH3Pipeline"
    assert DiffusionModelRegistry._try_load_model_cls(model_class_name) is RegenerateH3Pipeline


def test_ic_defaults_and_fixed_sampler(adapter):
    defaults = get_video_generation_defaults("RegenerateH3Pipeline")
    assert resolve_ic_output_size({}) == (2560, 1440)
    assert (defaults.width, defaults.height, defaults.num_inference_steps) == (1344, 768, 3)
    assert adapter.check_request(_sampling()) == 3
    for key, value in [("sigmas", [1.0, 0.0]), ("guidance_scale", 2.0), ("num_inference_steps", 5)]:
        sampling = _sampling()
        setattr(sampling, key, value)
        with pytest.raises(OmniClientError):
            adapter.check_request(sampling)
    with pytest.raises(OmniClientError, match="124"):
        adapter.silence_rows(num_frames=125, audio_t=3)


@pytest.fixture
def pipeline(adapter):
    pipe = object.__new__(RegenerateH3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.default_audio_shift = 3.0
    pipe.od_config = SimpleNamespace(cache_backend="none", additional_config={}, step_execution=False)
    pipe._regenerate = adapter
    pipe._quality_policy = SimpleNamespace(resolve=lambda **kwargs: SimpleNamespace(cache_dit=None))
    pipe._cache_dit_runtime = SimpleNamespace(prepare=lambda _: None)
    pipe.latent_upscaler = object()
    return pipe


@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
def test_ic_refuses_latent_continuation(pipeline, key):
    with pytest.raises(OmniClientError, match=f"IC does not support {key}"):
        pipeline._prepare_request_inputs({"prompt": "Refine."}, _sampling(**{key: "video_gen_source"}))


@pytest.mark.parametrize("width,height,top", [(3840, 2160, 8), (1920, 1080, 4), (2560, 1440, 0)])
def test_ic_delivery_crops_after_budgeting_the_aligned_canvas(pipeline, width, height, top):
    counted = {}
    pipeline._validate_refine_token_budget = lambda **kwargs: counted.update(kwargs)
    source = replace(_draft_conditioning(), task="ref2va", num_frames=124)
    context = pipeline._prepare_refinement_inputs(source, _sampling(), num_steps=3, output_size=(width, height))
    assert counted["target"].height == height + 2 * top
    assert counted["ref_blocks"] == [{"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 0}]
    assert _minimax_h3_output_canvas(context, context["latent_upscale"]) == (height, width)
    assert context["crop_top"] == top
    assert torch.equal(context["regenerate_output_audio"], torch.full((2, 32, 3), 0.75))


def test_ic_denoise_preserves_reference_and_uses_clean_audio_with_next_sigma(pipeline):
    class HyperflowModel(_SegmentMeanModel):
        hyperflow_gate = 0.25

        def __call__(self, **kwargs):
            index = len(self.calls)
            times = kwargs["unique_timesteps"]
            current, endpoint = 1 - sigmas[index], 1 - sigmas[index + 1]
            expected = torch.where(torch.isclose(times, times.new_tensor(current)), endpoint, times)
            torch.testing.assert_close(kwargs["endpoint_timesteps"], expected)
            return super().__call__(**kwargs)

    model = HyperflowModel()
    pipeline.transformer = model
    pipeline._transformer_for_task = lambda _: model
    pipeline.partition = "ref2va"
    pipeline._validate_refine_token_budget = lambda **kwargs: None
    source = replace(_draft_conditioning(), task="ref2va", num_frames=124)
    context = pipeline._prepare_refinement_inputs(
        source, _sampling(), num_steps=3, output_size=resolve_ic_output_size({})
    )
    kwargs = pipeline._denoise_kwargs(context)
    kwargs.update(latent_h=8, latent_w=12)
    built = pipeline._build_denoise_inputs(
        **kwargs,
        init_latents=(torch.zeros(1, 24, 2, 8, 12), torch.zeros(2, 32, 3)),
        refine=context["latent_refine"],
    )
    branch = built["branch"]
    sigmas = built["sigmas_video"]
    rng = torch.Generator().manual_seed(17)
    anchor = 0.999 * source.video_edit_clean_rows + 0.001 * torch.randn(12, 96, generator=rng)
    assert torch.equal(built["cond_anchor"], anchor)
    expected_target = torch.randn(1, 48, 96, generator=rng)[0] * sigmas[0]
    torch.testing.assert_close(built["video_rows"][branch.update_mask_dev], expected_target)
    video, audio = minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        initial_video_rows=built["video_rows"],
        initial_audio_rows=built["audio_rows"],
        keyframe_cond_rows=anchor,
        audio_ref_rows=None,
        sigmas_video=sigmas,
        sigmas_audio=built["sigmas_audio"],
        device=pipeline.device,
    )
    assert len(model.calls) == 3
    assert torch.isfinite(video).all()
    assert torch.equal(video[~branch.update_mask_dev], anchor)
    assert torch.equal(audio, torch.zeros_like(audio))
