# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""BAGEL img2img must sample the source-image VAE posterior from the request seed.

The AR stage encodes the img2img source image with the Flux VAE and samples
``mean + std * noise``. With a request seed the noise comes from the MRv2
request generator, so the latent does not depend on the worker's global RNG
or on earlier requests, and the CFG companions of one request see the same
latent (https://github.com/vllm-project/vllm-omni/issues/12068).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem, PlaceholderRange
from vllm.multimodal.utils import group_and_batch_mm_kwargs, strip_covered_mm_data
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from vllm_omni.diffusion.models.bagel.autoencoder import AutoEncoderParams
from vllm_omni.model_executor.mm_request_rng import MM_RNG_ITEM_KEY, RequestRNGProvider, supports_mm_request_rng
from vllm_omni.model_executor.models.bagel.bagel import (
    VAE_GENERATOR_SEED,
    VAE_PIXEL_HW,
    OmniBagelDataParser,
    OmniBagelDummyInputsBuilder,
    OmniBagelForConditionalGeneration,
    OmniBagelMultiModalProcessor,
    OmniBagelProcessingInfo,
    OmniBagelProcessor,
    VAEEncoder,
)
from vllm_omni.model_executor.stage_input_processors.bagel import expand_cfg_prompts, expand_cfg_prompts_think
from vllm_omni.worker_v2.mm_request_rng import MMRequestRNGState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TINY_AE = AutoEncoderParams(
    resolution=32,
    in_channels=3,
    downsample=8,
    ch=32,
    out_ch=3,
    ch_mult=[1, 1, 1, 1],
    num_res_blocks=1,
    z_channels=4,
    scale_factor=0.3611,
    shift_factor=0.1159,
)


def _hf_processor(calls: list[dict]) -> OmniBagelProcessor:
    processor = object.__new__(OmniBagelProcessor)

    class Tokenizer:
        init_kwargs: dict = {}

        def __call__(self, text, **kwargs):
            return {"input_ids": [[0] * len(text)]}

    processor.tokenizer = Tokenizer()

    def merge_kwargs(*args, **kwargs):
        calls.append(kwargs)
        return {"text_kwargs": {}}

    processor._merge_kwargs = merge_kwargs
    return processor


def _mm_processor(calls: list[dict]) -> OmniBagelMultiModalProcessor:
    info = object.__new__(OmniBagelProcessingInfo)
    config = SimpleNamespace(
        vae_config={"downsample": 8},
        latent_patch_size=2,
        max_latent_size=64,
        vit_config=SimpleNamespace(patch_size=14, image_size=224),
        vit_max_num_patch_per_side=70,
    )
    info.get_hf_config = lambda: config
    info.ctx = Mock()
    info.ctx.get_hf_processor = lambda cls, **kwargs: _hf_processor(calls)
    info.ctx.call_hf_processor = lambda hf_processor, data, kwargs: hf_processor(**data, **kwargs)
    processor = object.__new__(OmniBagelMultiModalProcessor)
    processor.info = info
    processor.dummy_inputs = OmniBagelDummyInputsBuilder(info)
    return processor


def _img2img_items(width: int = 96, height: int = 64):
    pixels = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
    return OmniBagelDataParser().parse_mm_data({"img2img": Image.fromarray(pixels)})


def test_seed_becomes_per_image_cpu_metadata_and_is_not_an_hf_kwarg():
    calls: list[dict] = []
    processor = _mm_processor(calls)

    out = processor._apply_hf_processor_main(_img2img_items(), {VAE_GENERATOR_SEED: 42, "modalities": ["img2img"]})

    assert out[VAE_GENERATOR_SEED].tolist() == [42] and out[VAE_GENERATOR_SEED].dtype == torch.long
    vae_pixels = out["pixel_values_img2img"][0]
    assert out[VAE_PIXEL_HW].tolist() == [list(vae_pixels.shape[-2:])]
    assert all(VAE_GENERATOR_SEED not in call for call in calls)
    fields = processor._get_mm_fields_config(out, {})
    for key in (VAE_GENERATOR_SEED, VAE_PIXEL_HW):
        assert fields[key].modality == "img2img" and fields[key].field.keep_on_cpu


def test_unseeded_requests_carry_no_rng_metadata():
    processor = _mm_processor([])

    out = processor._apply_hf_processor_main(_img2img_items(), {"modalities": ["img2img"]})

    assert VAE_GENERATOR_SEED not in out and VAE_PIXEL_HW not in out
    assert set(processor._get_mm_fields_config(out, {})) == {
        "pixel_values",
        "pixel_values_img2img",
        "vit_pixel_values_img2img",
    }


def test_seed_does_not_key_the_hf_processor_cache():
    info = object.__new__(OmniBagelProcessingInfo)
    info.ctx = Mock()

    info.get_hf_processor(**{VAE_GENERATOR_SEED: 42})

    info.ctx.get_hf_processor.assert_called_once_with(OmniBagelProcessor)


@pytest.mark.parametrize("seed", [-(2**63) - 1, 2**63, 1.5, "42", True])
def test_invalid_seed_is_rejected(seed):
    processor = _mm_processor([])
    inputs = SimpleNamespace(hf_processor_mm_kwargs={VAE_GENERATOR_SEED: seed})

    with pytest.raises(VLLMValidationError, match="vae_generator_seed"):
        processor.apply(inputs, None)


def _model() -> OmniBagelForConditionalGeneration:
    model = OmniBagelForConditionalGeneration.__new__(OmniBagelForConditionalGeneration)
    torch.nn.Module.__init__(model)
    torch.manual_seed(0)
    model.vae = VAEEncoder(TINY_AE).eval()
    model.downsample = TINY_AE.downsample
    model.latent_channel = TINY_AE.z_channels
    model.bind_mm_rng_provider(RequestRNGProvider(model.advance_mm_rng))
    return model


def _feature(height: int, width: int, seed: int) -> MultiModalFeatureSpec:
    data = MultiModalKwargsItem(
        {
            VAE_GENERATOR_SEED: _elem(VAE_GENERATOR_SEED, torch.tensor([seed])),
            VAE_PIXEL_HW: _elem(VAE_PIXEL_HW, torch.tensor([[height, width]])),
        }
    )
    return MultiModalFeatureSpec(
        data=data,
        modality="img2img",
        identifier=f"img-{seed}",
        mm_position=PlaceholderRange(offset=0, length=1),
    )


def _elem(key, value):
    from vllm.multimodal.inputs import MultiModalFieldConfig

    return MultiModalFieldConfig.batched("img2img", keep_on_cpu=True).build_elems(key, value)[0]


def _seeded_latent(model, pixels, seed, req_id="req"):
    provider = model._mm_rng_provider
    height, width = pixels.shape[-2:]
    handle = provider.register(req_id, seed, model.get_mm_rng_specs([_feature(height, width, seed)], seed))
    return model._encode_vae(pixels.unsqueeze(0), (handle, 0))


@torch.inference_mode()
def test_seeded_latent_follows_the_seed_not_the_global_rng():
    model = _model()
    assert supports_mm_request_rng(model)
    pixels = torch.rand(3, 32, 48) * 2 - 1

    torch.manual_seed(1)
    first = _seeded_latent(model, pixels, 42, "a")
    global_state = torch.get_rng_state()
    torch.manual_seed(2)
    torch.randn(1000)
    second = _seeded_latent(model, pixels, 42, "b")
    other = _seeded_latent(model, pixels, 7, "c")

    assert torch.equal(first, second)
    assert not torch.equal(first, other)
    torch.manual_seed(1)
    _seeded_latent(model, pixels, 42, "d")
    assert torch.equal(torch.get_rng_state(), global_state)

    moments = model.vae.encoder(pixels.unsqueeze(0))
    mean, logvar = moments.chunk(2, dim=1)
    noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(42))
    expected = TINY_AE.scale_factor * (mean + torch.exp(0.5 * logvar) * noise - TINY_AE.shift_factor)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_unseeded_latent_keeps_global_rng_sampling():
    model = _model()
    pixels = torch.rand(1, 3, 32, 32)

    torch.manual_seed(5)
    first = model._encode_vae(pixels, None)
    torch.manual_seed(5)
    second = model.vae.encode(pixels)

    assert torch.equal(first, second)


def test_rng_plan_matches_the_posterior():
    model = _model()
    specs = model.get_mm_rng_specs([_feature(32, 48, 3)], 3)

    with torch.inference_mode():
        mean = model.vae.encoder(torch.zeros(1, 3, 32, 48)).chunk(2, dim=1)[0]

    assert list(specs) == [0]
    assert specs[0].shape == tuple(mean.shape) and specs[0].dtype == mean.dtype


def test_rng_plan_rejects_inconsistent_metadata():
    model = _model()
    with pytest.raises(ValueError, match="does not match the request seed"):
        model.get_mm_rng_specs([_feature(32, 48, 3)], 4)
    missing = MultiModalFeatureSpec(
        data=MultiModalKwargsItem({}),
        modality="img2img",
        identifier="img",
        mm_position=PlaceholderRange(offset=0, length=1),
    )
    with pytest.raises(ValueError, match="VAE metadata"):
        model.get_mm_rng_specs([missing], 3)


def test_rng_items_must_accompany_seeds():
    model = _model()
    seeds = torch.tensor([42])

    assert model._img2img_rng_items({}, 1) is None
    assert model._img2img_rng_items({VAE_GENERATOR_SEED: seeds, MM_RNG_ITEM_KEY: torch.tensor([[3, 0]])}, 1) == [(3, 0)]
    with pytest.raises(ValueError, match="request RNG context"):
        model._img2img_rng_items({VAE_GENERATOR_SEED: seeds}, 1)
    with pytest.raises(ValueError, match="explicit processor seed"):
        model._img2img_rng_items({MM_RNG_ITEM_KEY: torch.tensor([[3, 0]])}, 1)


class _StopAfterVAEError(Exception):
    pass


@torch.inference_mode()
def test_runner_tagged_request_reaches_the_seeded_vae_draw(monkeypatch):
    model = _model()
    model.latent_patch_size = 2
    processor = _mm_processor([])
    out = processor._apply_hf_processor_main(_img2img_items(), {VAE_GENERATOR_SEED: 42, "modalities": ["img2img"]})
    fields = processor._get_mm_fields_config(out, {})
    item = MultiModalKwargsItem(
        {key: field.build_elems(key, out[key])[0] for key, field in fields.items() if field.modality == "img2img"}
    )
    feature = MultiModalFeatureSpec(
        data=item, modality="img2img", identifier="img", mm_position=PlaceholderRange(offset=0, length=1)
    )
    state = MMRequestRNGState(model)
    state.add_request("req", [feature])
    cache = EncoderCache()
    cache.mm_features["req"] = [feature]

    drawn = []
    encode_vae = model._encode_vae

    def spy(pixels, rng_item):
        drawn.append(encode_vae(pixels, rng_item))
        raise _StopAfterVAEError

    monkeypatch.setattr(model, "_encode_vae", spy)
    torch.manual_seed(3)
    with state.tagged_inputs({"req": [0]}, cache):
        tagged = cache.mm_features["req"][0].data
        for _, _, kwargs in group_and_batch_mm_kwargs([("img2img", tagged)]):
            with pytest.raises(_StopAfterVAEError):
                model.embed_multimodal(**kwargs)

    pixels = out["pixel_values_img2img"][0].unsqueeze(0)
    moments = model.vae.encoder(pixels)
    mean, logvar = moments.chunk(2, dim=1)
    noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(42))
    expected = TINY_AE.scale_factor * (mean + torch.exp(0.5 * logvar) * noise - TINY_AE.shift_factor)
    assert len(drawn) == 1
    torch.testing.assert_close(drawn[0], expected, rtol=0, atol=0)


def _readmitted(feature: MultiModalFeatureSpec) -> list[MultiModalFeatureSpec]:
    return strip_covered_mm_data([feature], num_computed_tokens=1, uses_mrope=False)


def test_readmission_after_prefix_hit_keeps_the_seeded_plan():
    model = _model()
    state = MMRequestRNGState(model)
    feature = _feature(32, 48, 42)
    state.add_request("req", [feature])
    plan = state.plans["req"]

    stripped = _readmitted(feature)
    assert stripped[0].data is None
    state.add_request("req", stripped)

    assert state.plans["req"] is plan and plan.seed == 42 and list(plan.specs) == [0]


def test_prefix_hit_admission_takes_the_seed_once_the_image_must_be_encoded():
    model = _model()
    state = MMRequestRNGState(model)
    feature = _feature(32, 48, 42)
    state.add_request("req", _readmitted(feature))
    assert state.plans["req"].seed is None

    state.add_request("req", [feature])

    assert state.plans["req"].seed == 42 and list(state.plans["req"].specs) == [0]


@pytest.mark.parametrize("strip_again", [False, True])
def test_prefix_hit_readmission_rejects_a_different_image(strip_again):
    state = MMRequestRNGState(_model())
    feature = _feature(32, 48, 42)
    state.add_request("req", _readmitted(feature))
    previous = state.plans["req"]
    replacement = replace(feature, identifier="another-image")

    with pytest.raises(ValueError, match="plan changed"):
        state.add_request("req", _readmitted(replacement) if strip_again else [replacement])
    assert state.plans["req"] is previous


def test_readmission_with_another_seed_is_still_rejected():
    model = _model()
    state = MMRequestRNGState(model)
    state.add_request("req", [_feature(32, 48, 42)])

    with pytest.raises(ValueError, match="plan changed"):
        state.add_request("req", [_feature(32, 48, 7)])


@pytest.mark.parametrize("expand", [expand_cfg_prompts, expand_cfg_prompts_think])
def test_img2img_companions_inherit_the_seed(expand):
    image = Image.new("RGB", (32, 32))
    prompt = {
        "prompt": "<|fim_middle|>add a hat",
        "modalities": ["img2img"],
        "multi_modal_data": {"img2img": image},
        "mm_processor_kwargs": {"target_h": 512, "vae_generator_seed": 42, "modalities": ["img2img"]},
    }

    companions = [ep.prompt for ep in expand(prompt, SimpleNamespace(extra_args={}))]

    with_image = [c for c in companions if "multi_modal_data" in c]
    assert with_image
    assert all(c["mm_processor_kwargs"] == {"vae_generator_seed": 42} for c in with_image)
    assert all("mm_processor_kwargs" not in c for c in companions if "multi_modal_data" not in c)


def test_unseeded_img2img_companions_get_no_processor_kwargs():
    prompt = {
        "prompt": "<|fim_middle|>add a hat",
        "modalities": ["img2img"],
        "multi_modal_data": {"img2img": Image.new("RGB", (32, 32))},
    }

    companions = [ep.prompt for ep in expand_cfg_prompts(prompt, SimpleNamespace(extra_args={}))]

    assert all("mm_processor_kwargs" not in c for c in companions)
