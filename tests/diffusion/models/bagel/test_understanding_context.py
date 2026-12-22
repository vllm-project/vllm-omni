# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stage image inputs must build the reference context.

The reference ``interleave_inference`` resizes an input image for the VAE with
``ImageTransform(1024, 512, 16)`` and, from that image, for the ViT with
``ImageTransform(980, 224, 14)``; both keep the aspect ratio. Understanding
requests (``understanding_output=True``) encode the ViT only; the VAE tokens
belong to image-generation requests (img2img).
"""

from __future__ import annotations

from functools import partial

import pytest
import torch
from PIL import Image
from pytest_mock import MockerFixture

from vllm_omni.diffusion.models.bagel.bagel_transformer import Bagel, NaiveCache, get_flattened_position_ids_extrapolate
from vllm_omni.diffusion.models.bagel.image_transforms import to_tensor
from vllm_omni.diffusion.models.bagel.pipeline_bagel import BagelPipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _ImageContextBuiltError(Exception):
    pass


def _pipeline(mocker: MockerFixture) -> BagelPipeline:
    pipeline = object.__new__(BagelPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = mocker.Mock(dtype=torch.float32)
    pipeline.tokenizer = mocker.sentinel.tokenizer
    pipeline.new_token_ids = {}
    pipeline.language_model = mocker.Mock(vocab_size=10)
    pipeline.vae = mocker.Mock()

    bagel = mocker.MagicMock()
    bagel.max_latent_size = 64
    bagel.latent_downsample = 16
    bagel.vit_patch_size = 14
    bagel.vit_max_num_patch_per_side = 70
    bagel.config.llm_config.num_hidden_layers = 1
    bagel.prepare_vae_images.return_value = ({}, [3], [1])
    bagel.prepare_vit_images.return_value = ({}, [5], [2])
    bagel.prepare_prompts.side_effect = _ImageContextBuiltError
    pipeline.bagel = bagel
    return pipeline


@pytest.mark.parametrize(
    ("modalities", "image_key", "vae_updates"),
    [(["text"], "image", 0), (["img2img"], "img2img", 1)],
    ids=["understanding", "img2img"],
)
def test_understanding_encodes_the_vit_only(
    mocker: MockerFixture,
    modalities: list[str],
    image_key: str,
    vae_updates: int,
) -> None:
    pipeline = _pipeline(mocker)
    prompt = {
        "prompt": "Describe this image in detail.",
        "modalities": modalities,
        "multi_modal_data": {image_key: Image.new("RGB", (256, 256))},
    }
    request = DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                prompt=prompt,
                sampling_params=OmniDiffusionSamplingParams(),
                request_id="test",
            )
        ]
    )

    with pytest.raises(_ImageContextBuiltError):
        pipeline.forward(request)

    assert pipeline.bagel.prepare_vae_images.call_count == vae_updates
    assert pipeline.bagel.forward_cache_update_vae.call_count == vae_updates
    pipeline.bagel.prepare_vit_images.assert_called_once()
    pipeline.bagel.forward_cache_update_vit.assert_called_once()


def _run_until_image_context(
    pipeline: BagelPipeline, modalities: list[str], image_key: str, image: Image.Image | list[Image.Image]
) -> None:
    prompt = {"prompt": "edit", "modalities": modalities, "multi_modal_data": {image_key: image}}
    request = DiffusionRequestBatch(
        requests=[OmniDiffusionRequest(prompt=prompt, sampling_params=OmniDiffusionSamplingParams(), request_id="test")]
    )
    with pytest.raises(_ImageContextBuiltError):
        pipeline.forward(request)


@pytest.mark.parametrize(
    ("source", "vae", "vit"),
    [((800, 1024), (800, 1024), (770, 980)), ((478, 640), (512, 688), (518, 686))],
    ids=["portrait", "short-edge-below-512"],
)
def test_img2img_uses_the_reference_aspect_preserving_sizes(
    mocker: MockerFixture,
    source: tuple[int, int],
    vae: tuple[int, int],
    vit: tuple[int, int],
) -> None:
    pipeline = _pipeline(mocker)

    _run_until_image_context(pipeline, ["img2img"], "img2img", Image.new("RGB", source, (40, 80, 120)))

    vae_call = pipeline.bagel.prepare_vae_images.call_args.kwargs
    assert vae_call["images"][0].size == vae
    assert vae_call["transforms"] is to_tensor
    vit_call = pipeline.bagel.prepare_vit_images.call_args.kwargs
    assert vit_call["images"][0].size == vae
    assert tuple(vit_call["transforms"](vit_call["images"][0]).shape) == (3, vit[1], vit[0])


def test_understanding_uses_the_reference_vit_size(mocker: MockerFixture) -> None:
    pipeline = _pipeline(mocker)

    _run_until_image_context(pipeline, ["text"], "image", Image.new("RGB", (500, 663)))

    vit_call = pipeline.bagel.prepare_vit_images.call_args.kwargs
    assert tuple(vit_call["transforms"](vit_call["images"][0]).shape) == (3, 672, 518)


@pytest.mark.parametrize("key", ["image", "img2img"])
def test_ordered_references_share_one_context(mocker: MockerFixture, key: str) -> None:
    pipeline = _pipeline(mocker)
    bagel = pipeline.bagel

    def pack(*, images, curr_kvlens, curr_rope, **kwargs):
        (image,) = images
        (length,) = curr_kvlens
        (position,) = curr_rope
        return {"color": image.getpixel((0, 0))[0]}, [length + 3], [position + 1]

    def append(cache, block):
        if not isinstance(cache, list):
            cache = []
        cache.append(block)
        return cache

    def text(*, prompts, curr_kvlens, curr_rope, **kwargs):
        return {"packed_text_ids": torch.tensor([1]), "text": prompts[0]}, [curr_kvlens[0] + 1], [curr_rope[0] + 1]

    bagel.prepare_vae_images.side_effect = pack
    bagel.prepare_vit_images.side_effect = pack
    bagel.forward_cache_update_vae.side_effect = lambda vae, cache, color: append(cache, ("vae", color))
    bagel.forward_cache_update_vit.side_effect = lambda cache, color: append(cache, ("vit", color))
    bagel.prepare_prompts.side_effect = text
    bagel.forward_cache_update_text.side_effect = lambda cache, text, **kw: append(cache, text)
    bagel.prepare_vae_latent.return_value = {
        name: torch.tensor([0]) for name in ("packed_text_ids", "packed_position_ids", "packed_vae_position_ids")
    }
    bagel.prepare_vae_latent_cfg.return_value = {"cfg_packed_position_ids": torch.tensor([0])}

    def prepare(colors, **kwargs):
        images = [Image.new("RGB", size, (color, 0, 0)) for color, size in zip(colors, [(768, 512), (512, 768)])]
        return pipeline._forward_single(
            {"prompt": "edit", "negative_prompt": "blur", "multi_modal_data": {key: images}},
            OmniDiffusionSamplingParams(seed=42, **kwargs),
            prepare_only=True,
        )

    assert prepare((10, 20), height=256, width=384)["image_shape"] == (256, 384)
    cases = [(10, 20), (10, 30), (20, 10), (30,)]
    states = [prepare(colors) for colors in cases]
    for state, colors in zip(states, cases):
        blocks = [(kind, color) for color in colors for kind in ("vae", "vit")]
        assert state["image_shape"] == (512, 768)
        for name, prompt in (("gen_context", "edit"), ("cfg_text_context", "blur")):
            assert state[name]["past_key_values"] == [*blocks, prompt]
            assert state[name]["kv_lens"] == [3 * len(blocks) + 1]
            assert state[name]["ropes"] == [len(blocks) + 1]
        assert state["cfg_img_context"]["past_key_values"] == ["edit"]


def test_too_many_references_fail_before_prefill(mocker: MockerFixture) -> None:
    pipeline = _pipeline(mocker)
    images = [Image.new("RGB", (32, 32))] * 5
    with pytest.raises(OmniClientError, match="at most 4"):
        _run_until_image_context(pipeline, ["image"], "image", images)
    pipeline.bagel.prepare_vae_images.assert_not_called()


def test_reference_packing_keeps_batch_boundaries(mocker: MockerFixture) -> None:
    pipeline = _pipeline(mocker)
    pipeline.new_token_ids = {"start_of_image": 0, "end_of_image": 1}
    bagel = pipeline.bagel
    bagel.vit_patch_size = 16
    bagel.get_flattened_position_ids = get_flattened_position_ids_extrapolate
    bagel.prepare_vae_images.side_effect = partial(Bagel.prepare_vae_images, bagel)
    bagel.prepare_vit_images.side_effect = partial(Bagel.prepare_vit_images, bagel)

    # Keep the real packers and cache layout, substituting one pixel for each
    # token's model projection so the originating image remains identifiable.
    def update(cache, pixels, packed_seqlens, **kwargs):
        tokens = pixels.flatten()[0].expand(int(packed_seqlens.item()), 1, 1)
        prev = cache.key_cache[0]
        cache.key_cache[0] = cache.value_cache[0] = tokens if prev is None else torch.cat([prev, tokens])
        return cache

    bagel.forward_cache_update_vae.side_effect = lambda vae, cache, padded_images, **kw: update(
        cache, padded_images, **kw
    )
    bagel.forward_cache_update_vit.side_effect = lambda cache, packed_vit_tokens, **kw: update(
        cache, packed_vit_tokens, **kw
    )

    def encode(images):
        ctx = {"past_key_values": NaiveCache(1), "kv_lens": [0], "ropes": [0]}
        for image in images:
            pipeline._append_reference_image(image, ctx, to_tensor, understanding=False)
        assert ctx["ropes"] == [2 * len(images)]
        assert ctx["kv_lens"] == [ctx["past_key_values"].seq_lens]
        return ctx["past_key_values"]

    black = Image.new("RGB", (32, 32), "black")
    white = Image.new("RGB", (48, 32), "white")
    batch = NaiveCache.merge([encode([black, white]), encode([white])])
    # Each encoder contributes one token per patch plus two image delimiters.
    assert batch.key_values_lens == [28, 16]
    torch.testing.assert_close(batch.key_cache[0].flatten(), torch.tensor([-1.0] * 12 + [1.0] * 32))
