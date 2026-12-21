# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tiled one-step Kandinsky ImageSR pipeline on a tiny random bundle, through the public pre/post-process path."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.models.kandinsky_image_sr_omni.tiny_bundle import write_tiny_bundle
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, OmniDiffusionConfig
from vllm_omni.diffusion.models.kandinsky_image_sr.pipeline_kandinsky_image_sr import (
    KandinskyImageSRPipeline,
    get_kandinsky_image_sr_post_process_func,
    get_kandinsky_image_sr_pre_process_func,
    normalize_request,
)
from vllm_omni.diffusion.models.kandinsky_image_sr.request_params import (
    MAX_OUTPUT_PIXELS_ENV,
    KandinskyImageSRBundleConfig,
    KandinskyImageSRParams,
)
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams as P

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

LIMIT = 8192 * 8192


def _image(width: int, height: int, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


def _bundle_weights(bundle: Path) -> list[tuple[str, torch.Tensor]]:
    weights: list[tuple[str, torch.Tensor]] = []
    for component in ("transformer", "vae"):
        state = load_file(bundle / component / "diffusion_pytorch_model.safetensors")
        weights.extend((f"{component}.{name}", tensor) for name, tensor in state.items())
    return weights


class Tiny:
    """A tiny pipeline with its config and bundle, driven like the engine drives it."""

    def __init__(self, bundle: Path, profiler: bool = False):
        self.bundle = bundle
        self.od_config = OmniDiffusionConfig(
            model=str(bundle),
            dtype=torch.float32,
            diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
            enable_diffusion_pipeline_profiler=profiler,
        )
        with set_default_torch_dtype(torch.float32), set_current_diffusion_config(self.od_config):
            self.pipeline = KandinskyImageSRPipeline(od_config=self.od_config)
        self.pipeline.load_weights(_bundle_weights(bundle))
        self.pipeline.eval()
        self.pre = get_kandinsky_image_sr_pre_process_func(self.od_config)
        self.post = get_kandinsky_image_sr_post_process_func(self.od_config)

    def request(self, image, request_id: str = "r1", prompt: str = "", **params) -> OmniDiffusionRequest:
        return OmniDiffusionRequest(
            prompt={"prompt": prompt, "multi_modal_data": {"image": image}},
            sampling_params=P(**params),
            request_id=request_id,
        )

    def run_request(self, request: OmniDiffusionRequest):
        request = self.pre(request)
        with torch.inference_mode():
            output = self.pipeline.forward(DiffusionRequestBatch(requests=[request]))
        return self.post(output.output, sampling_params=request.sampling_params)

    def run(self, image, **params):
        return self.run_request(self.request(image, **params))


@pytest.fixture
def make_tiny(tmp_path, dist_env):
    counter = iter(range(1000))

    def _make(*, baked: bool = True, profiler: bool = False, **overrides) -> Tiny:
        bundle = write_tiny_bundle(
            tmp_path / f"bundle{next(counter)}", baked_visual_modulation=baked, model_index_overrides=overrides
        )
        return Tiny(bundle, profiler=profiler)

    return _make


@pytest.fixture
def tiny(make_tiny) -> Tiny:
    return make_tiny(baked=True)


@pytest.mark.parametrize(
    "f,size,extra",
    [
        (1, (70, 50), {}),
        (2, (40, 33), {"creativity": 0}),
        (4, (17, 9), {"one_step_t": 0.17}),
        (4, (130, 20), {"overlap": 0.5}),
    ],
)
def test_matches_reference_pipeline_on_cpu(make_tiny, reference_rotary, f, size, extra):
    ref_mod = pytest.importorskip("kandinsky_image_sr")
    tiny = make_tiny(baked=False)
    image = _image(*size)
    ref = ref_mod.KandinskyImageSRPipeline.from_pretrained(str(tiny.bundle), torch_dtype=torch.float32)
    expected = ref(image, upscale_factor=f, **extra, output_type="pt").images
    ours = tiny.run(image, output_type="pt", extra_args={"upscale_factor": f, **extra})
    assert ours.shape == (1, 3, size[1] * f, size[0] * f)
    torch.testing.assert_close(ours, expected, rtol=1e-4, atol=1e-4)


def _record_encoder_inputs(monkeypatch, vae) -> list[tuple[tuple[int, ...], torch.Tensor]]:
    """Record the strides and a copy of every tensor ``vae.encode`` receives."""
    seen: list[tuple[tuple[int, ...], torch.Tensor]] = []
    encode = vae.encode

    def recording_encode(x, *args, **kwargs):
        seen.append((x.stride(), x.detach().clone()))
        return encode(x, *args, **kwargs)

    monkeypatch.setattr(vae, "encode", recording_encode)
    return seen


@pytest.mark.parametrize("f,size", [(1, (64, 64)), (1, (130, 70)), (2, (40, 33))])
def test_encoder_input_matches_reference_layout(make_tiny, monkeypatch, f, size):
    """The VAE encoder gets the reference's tiles with the reference's strides, not only the same values.

    cuDNN picks convolution kernels by memory layout. An x1 tile is a view of the HWC-ordered input, and an
    elementwise op on it can return channels_last, while the reference's ``torch.cat(tiles)`` returns NCHW.
    In BF16 on CUDA the two layouts give different outputs.
    """
    ref_mod = pytest.importorskip("kandinsky_image_sr")
    tiny = make_tiny(baked=False)
    image = _image(*size)
    ref = ref_mod.KandinskyImageSRPipeline.from_pretrained(str(tiny.bundle), torch_dtype=torch.float32)
    expected = _record_encoder_inputs(monkeypatch, ref.vae)
    ref(image, upscale_factor=f, tile_batch_size=1, output_type="pt")
    seen = _record_encoder_inputs(monkeypatch, tiny.pipeline.vae)
    tiny.run(image, output_type="pt", extra_args={"upscale_factor": f})
    assert [stride for stride, _ in seen] == [stride for stride, _ in expected]
    assert all(torch.equal(ours, theirs) for (_, ours), (_, theirs) in zip(seen, expected, strict=True))


@pytest.mark.parametrize("factor,size,overlap", [(1, 2046, 0.001), (4, 511, 0.001), (1, 2048, 1e-17), (4, 512, 1e-17)])
def test_constant_tiles_blend_to_the_same_constant(make_tiny, monkeypatch, factor, size, overlap):
    """White tiles stay white after blending, also where 1024-pixel tiles overlap by only a few pixels.

    With ``overlap=0.001`` the 2x2 tile grid overlaps by 2 output pixels at x1 and by 4 at x4. Where the four tile
    corners meet, their Hann weights sum to about 1e-9, and the blend must still divide by that sum. With
    ``overlap=1e-17``, ``1 - overlap`` rounds to 1; the tiles must still overlap by at least one pixel, or the seam
    between two abutting tiles gets no weight at all.
    """
    pipeline = make_tiny().pipeline
    tile = 1024
    monkeypatch.setattr(pipeline, "config", dataclasses.replace(pipeline.config, tile_size=tile))
    monkeypatch.setattr(pipeline, "_encode", lambda pixels: torch.zeros(pixels.shape[0], 16, tile // 8, tile // 8))
    monkeypatch.setattr(pipeline, "diffuse", lambda lq, timestep_index: torch.zeros_like(lq))
    monkeypatch.setattr(pipeline, "_decode", lambda latents: torch.ones(latents.shape[0], 3, tile, tile))
    params = KandinskyImageSRParams(
        upscale_factor=factor, one_step_t=0.05, timestep_index=0, overlap=overlap, output_type="pt"
    )
    pixels = torch.rand(1, 3, size, size, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        out = pipeline.upscale(pixels, params)
    assert out.shape == (1, 3, size * factor, size * factor)
    assert torch.equal(out, torch.ones_like(out))


@pytest.mark.parametrize("size", [(1, 7), (7, 1), (64, 64), (65, 64)])
@pytest.mark.parametrize("f", [1, 2, 4])
def test_output_size_is_exact(tiny, size, f):
    images = tiny.run(_image(*size), extra_args={"upscale_factor": f})
    assert len(images) == 1
    assert images[0].size == (size[0] * f, size[1] * f)
    assert images[0].mode == "RGB"


@pytest.mark.parametrize("f", [1, 2])
def test_photo_300x200_size(tiny, f):
    assert tiny.run(_image(300, 200), extra_args={"upscale_factor": f})[0].size == (300 * f, 200 * f)


def test_pil_is_truncated_float(tiny):
    image = _image(40, 30)
    pil = tiny.run(image, extra_args={"upscale_factor": 2})[0]
    pt = tiny.run(image, output_type="pt", extra_args={"upscale_factor": 2})
    expected = (pt[0].permute(1, 2, 0) * 255.0).clamp(0.0, 255.0).to(torch.uint8).numpy()
    assert np.array_equal(np.asarray(pil), expected)


def test_np_layout(tiny):
    out = tiny.run(_image(20, 10), output_type="np", extra_args={"upscale_factor": 2})
    assert isinstance(out, np.ndarray)
    assert out.shape == (1, 20, 40, 3)
    assert out.dtype == np.float32


def test_deterministic(tiny):
    image = _image(33, 21)
    first = tiny.run(image, output_type="pt", extra_args={"upscale_factor": 4})
    second = tiny.run(image, output_type="pt", extra_args={"upscale_factor": 4})
    assert torch.equal(first, second)


def test_image_list_of_one_with_size_auto_is_x4(tiny):
    image = _image(20, 10)
    params = {"height": 10, "width": 20, "height_not_provided": True, "width_not_provided": True}
    assert tiny.run([image], **params)[0].size == (80, 40)


def test_two_images_are_rejected(tiny):
    with pytest.raises(OmniClientError, match="one"):
        tiny.pre(tiny.request([_image(8, 8), _image(8, 8)]))


@pytest.mark.parametrize("bad", [None, "image.png", 3])
def test_bad_image_values_are_rejected(tiny, bad):
    with pytest.raises(OmniClientError):
        tiny.pre(tiny.request(bad))


def test_normalize_request_is_idempotent(tiny):
    config = KandinskyImageSRBundleConfig.from_bundle(tiny.bundle)
    request = tiny.request(_image(20, 10), extra_args={"upscale_factor": 2, "creativity": 8})
    first = normalize_request(request, config, LIMIT)
    assert "creativity" not in request.sampling_params.extra_args
    assert request.sampling_params.extra_args["one_step_t"] == first.one_step_t == 0.30
    second = normalize_request(request, config, LIMIT)
    assert second == first


def test_dummy_request_without_image(tiny):
    request = OmniDiffusionRequest(
        prompt={"prompt": "warmup"}, sampling_params=P(height=256, width=256), request_id=DUMMY_DIFFUSION_REQUEST_ID
    )
    images = tiny.run_request(request)
    assert images[0].size == (512, 512)


def test_engine_warmup_request_fits_a_small_output_limit(make_tiny, monkeypatch):
    """The engine warms up with a 512x512 image and an explicit 512x512 size (``_make_dummy_request`` of
    ``DiffusionEngine``). Under a lower output limit the warmup must still pass, on a black x1 image that fits it."""
    monkeypatch.setenv(MAX_OUTPUT_PIXELS_ENV, str(100 * 100))
    tiny = make_tiny()
    request = OmniDiffusionRequest(
        prompt={"prompt": "dummy run", "multi_modal_data": {"image": Image.new("RGB", (512, 512))}},
        sampling_params=P(
            height=512,
            width=512,
            num_inference_steps=2,
            guidance_scale=0.0,
            num_outputs_per_prompt=1,
            extra_args={"cfg_text_scale": 1.0, "cfg_img_scale": 1.0},
        ),
        request_id=DUMMY_DIFFUSION_REQUEST_ID,
    )
    images = tiny.run_request(request)
    assert len(images) == 1
    assert images[0].width * images[0].height <= 100 * 100


def test_ignored_fields_do_not_change_output(tiny):
    image = _image(30, 20)
    baseline = tiny.run(image, output_type="pt", extra_args={"upscale_factor": 2})
    noisy = tiny.run(
        image,
        prompt="a photo",
        output_type="pt",
        num_inference_steps=4,
        guidance_scale=7.5,
        seed=1,
        extra_args={"upscale_factor": 2},
    )
    assert torch.equal(baseline, noisy)


def test_profiler_reports_stage_durations(make_tiny):
    """With the pipeline profiler on, the output carries the time of the tiled loop and of each stage in it."""
    tiny = make_tiny(profiler=True)
    request = tiny.pre(tiny.request(_image(70, 50), extra_args={"upscale_factor": 2}))
    with torch.inference_mode():
        output = tiny.pipeline.forward(DiffusionRequestBatch(requests=[request]))
    stages = {name.removeprefix("KandinskyImageSRPipeline."): value for name, value in output.stage_durations.items()}
    assert {"upscale", "vae.encode", "diffuse", "vae.decode"} <= set(stages)
    assert all(value > 0 for value in stages.values())
    assert stages["upscale"] >= stages["vae.encode"] + stages["diffuse"] + stages["vae.decode"]


def test_missing_buffer_fails_loading(tiny):
    weights = [
        (name, tensor) for name, tensor in _bundle_weights(tiny.bundle) if name != "transformer.time_embed_table"
    ]
    with set_default_torch_dtype(torch.float32), set_current_diffusion_config(tiny.od_config):
        fresh = KandinskyImageSRPipeline(od_config=tiny.od_config)
    with pytest.raises(ValueError, match="time_embed_table"):
        fresh.load_weights(weights)


def test_tile_size_mismatch_fails_init(make_tiny):
    with pytest.raises(ValueError, match="tile_size"):
        make_tiny(tile_size=128)
