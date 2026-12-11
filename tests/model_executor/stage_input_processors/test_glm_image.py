# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for GLM-Image stage input processor."""

from collections.abc import Mapping
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.data_entry_keys import unflatten_payload
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.inputs.preprocess import OmniRenderer
from vllm_omni.model_executor.models.glm_image.pipeline import GLM_IMAGE_PIPELINE
from vllm_omni.model_executor.stage_input_processors.glm_image import (
    _first_source_image,
    _has_source_image,
    _parse_generated_tokens,
    _upsample_token_ids,
    ar2diffusion,
    compute_max_tokens,
    prepare_ar_prompt,
)
from vllm_omni.outputs.mm_outputs import MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


# =============================================================================
# Helpers
# =============================================================================


def _source_output(token_ids: list[int], mm_output: Mapping | None = None):
    """Create a minimal AR output mock."""
    return SimpleNamespace(
        outputs=[SimpleNamespace(token_ids=token_ids, cumulative_token_ids=token_ids)],
        multimodal_output=mm_output,
    )


# =============================================================================
# Tests for _has_source_image
# =============================================================================


class TestHasSourceImage:
    def test_none_input(self):
        assert _has_source_image(None) is False

    def test_non_dict_input(self):
        assert _has_source_image("not_a_dict") is False

    def test_empty_dict(self):
        assert _has_source_image({}) is False

    def test_image_key_present(self):
        from PIL import Image

        img = Image.new("RGB", (64, 64))
        assert _has_source_image({"image": img}) is True

    def test_image_key_none(self):
        assert _has_source_image({"image": None}) is False

    def test_img2img_key_present(self):
        from PIL import Image

        img = Image.new("RGB", (64, 64))
        assert _has_source_image({"img2img": img}) is True

    def test_images_key_list(self):
        from PIL import Image

        imgs = [Image.new("RGB", (64, 64))]
        assert _has_source_image({"images": imgs}) is True

    def test_images_key_empty_list(self):
        assert _has_source_image({"images": []}) is False

    def test_images_key_single(self):
        from PIL import Image

        img = Image.new("RGB", (64, 64))
        assert _has_source_image({"images": img}) is True


# =============================================================================
# Tests for _first_source_image
# =============================================================================


class TestFirstSourceImage:
    def test_none_input(self):
        assert _first_source_image(None) is None

    def test_non_dict_input(self):
        assert _first_source_image("not_a_dict") is None

    def test_image_key_single(self):
        from PIL import Image

        img = Image.new("RGB", (64, 64))
        assert _first_source_image({"image": img}) is img

    def test_image_key_list(self):
        from PIL import Image

        img = Image.new("RGB", (64, 64))
        assert _first_source_image({"image": [img]}) is img

    def test_image_key_empty_list(self):
        assert _first_source_image({"image": []}) is None

    def test_img2img_key_single(self):
        from PIL import Image

        img = Image.new("RGB", (64, 64))
        assert _first_source_image({"img2img": img}) is img

    def test_images_key_list(self):
        from PIL import Image

        imgs = [Image.new("RGB", (64, 64))]
        assert _first_source_image({"images": imgs}) is imgs[0]

    def test_images_key_empty_list(self):
        assert _first_source_image({"images": []}) is None

    def test_images_key_single_not_list(self):
        from PIL import Image

        img = Image.new("RGB", (64, 64))
        assert _first_source_image({"images": img}) is img


# =============================================================================
# Tests for compute_max_tokens
# =============================================================================


class TestComputeMaxTokens:
    def test_t2i_1024x1024(self):
        # t2i: small_tokens + large_tokens + 1 (EOS)
        # token_h = 1024/32 = 32, token_w = 1024/32 = 32
        # large = 32*32 = 1024
        # ratio = 1.0, small_h = sqrt(1)*16 = 16, small_w = sqrt(1)*16 = 16, small = 256
        # total = 256 + 1024 + 1 = 1281
        result = compute_max_tokens(1024, 1024, is_i2i=False)
        assert result == 1281

    def test_i2i_1024x1024(self):
        # i2i: large_tokens + 1 (EOS)
        # large = 32*32 = 1024, total = 1025
        result = compute_max_tokens(1024, 1024, is_i2i=True)
        assert result == 1025

    def test_t2i_512x512(self):
        # token_h = 16, token_w = 16, large = 256
        # ratio = 1.0, small_h = 16, small_w = 16, small = 256
        # total = 256 + 256 + 1 = 513
        result = compute_max_tokens(512, 512, is_i2i=False)
        assert result == 513

    def test_i2i_512x512(self):
        # large = 256, total = 257
        result = compute_max_tokens(512, 512, is_i2i=True)
        assert result == 257

    def test_non_square_t2i(self):
        # 1024x512: token_h=32, token_w=16, large=512
        # ratio = 32/16 = 2.0
        # small_h = max(1, int(sqrt(2)*16)) = 22, small_w = max(1, int(sqrt(0.5)*16)) = 11
        # small = 22*11 = 242
        # total = 242 + 512 + 1 = 755
        result = compute_max_tokens(1024, 512, is_i2i=False)
        assert result == 242 + 512 + 1

    def test_custom_factor(self):
        # factor=16, 512x512: token_h=32, token_w=32, large=1024
        # ratio=1.0, small_h=8, small_w=8, small=64
        # total = 64 + 1024 + 1 = 1089
        result = compute_max_tokens(512, 512, factor=16, is_i2i=False)
        assert result == 1089

    def test_sizeless_resolves_to_default_grid(self):
        # The builder owns the size-less default: None resolves to the
        # processor's DEFAULT_TARGET_SIZE (1024x1024 -> 256 + 1024 + 1).
        # Fails with a TypeError before the builder resolved absent sizes.
        assert compute_max_tokens(None, None, is_i2i=False) == 1281
        assert compute_max_tokens(None, None, is_i2i=True) == 1025

    def test_i2i_smaller_than_t2i(self):
        t2i = compute_max_tokens(1024, 1024, is_i2i=False)
        i2i = compute_max_tokens(1024, 1024, is_i2i=True)
        assert i2i < t2i


class TestComputeMaxTokensMatchesParser:
    """The serving budget and the ar2diffusion parser share one grid contract.

    Serving sets the AR stage's per-request max_tokens from compute_max_tokens;
    these tests pin that budget to exactly what _parse_generated_tokens
    requires, so the two offsets cannot drift apart.
    """

    @pytest.mark.parametrize(
        "height,width",
        [
            (256, 256),
            (1024, 1024),
            (768, 768),
            (1536, 1536),
            (2048, 2048),
            (1024, 512),
            (1280, 720),
        ],
    )
    def test_t2i_budget_stream_parses_exactly(self, height, width):
        budget = compute_max_tokens(height, width, is_i2i=False)
        stream = list(range(budget))

        prior, out_h, out_w = _parse_generated_tokens(stream, height, width, is_i2i=False)
        assert (out_h, out_w) == (height, width)
        assert prior.shape[0] == (height // 32) * (width // 32) * 4

        # budget-1 (small+large, no EOS slot) still parses, but one token
        # below the small+large minimum must fail: the budget is exact.
        _parse_generated_tokens(stream[:-1], height, width, is_i2i=False)
        with pytest.raises(ValueError):
            _parse_generated_tokens(stream[:-2], height, width, is_i2i=False)

    @pytest.mark.parametrize(
        "height,width",
        [
            (1024, 1024),
            (768, 768),
            (1536, 1536),
        ],
    )
    def test_i2i_budget_stream_parses_exactly(self, height, width):
        budget = compute_max_tokens(height, width, is_i2i=True)
        stream = list(range(budget))

        prior, out_h, out_w = _parse_generated_tokens(stream, height, width, is_i2i=True)
        assert (out_h, out_w) == (height, width)
        assert prior.shape[0] == (height // 32) * (width // 32) * 4

        _parse_generated_tokens(stream[:-1], height, width, is_i2i=True)
        with pytest.raises(ValueError):
            _parse_generated_tokens(stream[:-2], height, width, is_i2i=True)


class TestArMaxTokensRegistry:
    """The serving path resolves GLM-Image's AR budget through the registry."""

    def test_glm_image_pipeline_declares_builder(self):
        from vllm_omni.model_extras.registry import get_ar_max_tokens_builder

        assert get_ar_max_tokens_builder("GlmImagePipeline") is compute_max_tokens
        # AR-only deploys surface the wrapper architecture name.
        assert get_ar_max_tokens_builder("GlmImageForConditionalGeneration") is compute_max_tokens


# =============================================================================
# Tests for _upsample_token_ids
# =============================================================================


class TestUpsampleTokenIds:
    def test_2x2_to_4x4(self):
        tokens = torch.tensor([1, 2, 3, 4])
        result = _upsample_token_ids(tokens, 2, 2)
        assert result.shape == (16,)  # 4 * 4 = 16 (2x each dim)

    def test_1x1_to_2x2(self):
        tokens = torch.tensor([7])
        result = _upsample_token_ids(tokens, 1, 1)
        assert result.shape == (4,)  # 2 * 2
        assert (result == 7).all()

    def test_4x4_to_8x8(self):
        tokens = torch.arange(16, dtype=torch.long)
        result = _upsample_token_ids(tokens, 4, 4)
        assert result.shape == (64,)

    def test_preserves_dtype(self):
        tokens = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        result = _upsample_token_ids(tokens, 2, 2)
        assert result.dtype == torch.long


# =============================================================================
# Tests for _parse_generated_tokens
# =============================================================================


class TestParseGeneratedTokens:
    def test_t2i_uses_preview_when_it_matches_diffusion_grid(self):
        preview = list(range(256))
        target = [1000] * 64
        prior, height, width = _parse_generated_tokens(preview + target + [16385], 256, 256)

        assert (height, width) == (256, 256)
        torch.testing.assert_close(prior, torch.tensor(preview))

    def test_t2i_standard(self):
        # 1024x1024, t2i: small(256) + large(1024) + EOS
        # Generate 256 + 1024 + 1 = 1281 tokens, last is EOS (16385)
        large_tokens = list(range(1024))
        small_tokens = list(range(1000, 1256))
        eos = [16385]
        token_ids = small_tokens + large_tokens + eos

        prior, h, w = _parse_generated_tokens(token_ids, 1024, 1024, is_i2i=False)
        assert h == 1024
        assert w == 1024
        # Prior tokens should be upsampled: 1024 tokens -> 4*1024 = 4096
        torch.testing.assert_close(prior, _upsample_token_ids(torch.tensor(large_tokens), 32, 32))

    @pytest.mark.parametrize(
        ("height", "width", "image_token_count", "terminal_eos", "expected_tokens"),
        [
            (256, 256, 321, True, 320),
            (256, 256, 322, False, 320),
            (768, 768, 1120, True, 832),
            (1536, 1536, 4353, False, 2560),
            (768, 768, 833, True, 832),
            (768, 768, 834, False, 832),
        ],
    )
    def test_t2i_rejects_token_overrun(self, height, width, image_token_count, terminal_eos, expected_tokens):
        token_ids = [1] * image_token_count + ([16385] if terminal_eos else [])

        with pytest.raises(
            ValueError,
            match=f"t2i token parse failed: actual_tokens={image_token_count}, expected_tokens={expected_tokens}",
        ):
            _parse_generated_tokens(token_ids, height, width)

    @pytest.mark.parametrize(
        ("height", "width", "preview_tokens", "target_tokens"),
        [
            (768, 768, 256, 576),
            (1024, 1024, 256, 1024),
            (1536, 1536, 256, 2304),
            (1024, 512, 242, 512),
        ],
    )
    @pytest.mark.parametrize("trailing_tokens", [[], [16385], [7]], ids=["exact", "eos", "eos_slot_non_eos"])
    def test_t2i_exact_grid_preserves_prior(self, height, width, preview_tokens, target_tokens, trailing_tokens):
        token_ids = [9] * preview_tokens + [1] * target_tokens + trailing_tokens

        prior, actual_height, actual_width = _parse_generated_tokens(token_ids, height, width)

        assert (actual_height, actual_width) == (height, width)
        assert prior.shape == (target_tokens * 4,)
        assert torch.all(prior == 1)

    @pytest.mark.parametrize(
        ("height", "width", "image_token_count", "terminal_eos", "expected_large"),
        [
            (768, 768, 1120, True, 576),
            (1536, 1536, 4353, False, 2304),
            (1024, 1024, 1281, True, 1024),
            (1024, 1024, 1282, False, 1024),
        ],
    )
    def test_i2i_rejects_token_overrun(self, height, width, image_token_count, terminal_eos, expected_large):
        token_ids = [1] * image_token_count + ([16385] if terminal_eos else [])

        with pytest.raises(
            ValueError,
            match=f"i2i token parse failed: actual_tokens={image_token_count}, expected_tokens={expected_large}",
        ):
            _parse_generated_tokens(token_ids, height, width, is_i2i=True)

    def test_i2i_standard(self):
        # 1024x1024, i2i: large(1024) + EOS
        large_tokens = list(range(1024))
        eos = [16385]
        token_ids = large_tokens + eos

        prior, h, w = _parse_generated_tokens(token_ids, 1024, 1024, is_i2i=True)
        assert h == 1024
        assert w == 1024
        assert prior.shape[0] == 1024 * 4

    def test_i2i_without_eos(self):
        # i2i without EOS marker
        large_tokens = list(range(1024))
        prior, h, w = _parse_generated_tokens(large_tokens, 1024, 1024, is_i2i=True)
        assert h == 1024
        assert w == 1024

    def test_i2i_too_few_tokens_raises(self):
        with pytest.raises(ValueError, match="i2i token parse failed"):
            _parse_generated_tokens([1, 2, 3], 1024, 1024, is_i2i=True)

    def test_t2i_too_few_tokens_raises(self):
        # Only large tokens, no small preview
        large_tokens = list(range(1024))
        with pytest.raises(ValueError, match="t2i token parse failed"):
            _parse_generated_tokens(large_tokens, 1024, 1024, is_i2i=False)

    def test_i2i_t2i_style_layout_fallback(self):
        # i2i but got t2i-style (small + large) tokens
        small_tokens = list(range(256))
        large_tokens = list(range(1024))
        token_ids = small_tokens + large_tokens

        prior, h, w = _parse_generated_tokens(token_ids, 1024, 1024, is_i2i=True)
        # Should extract the large portion
        assert h == 1024
        assert w == 1024


# =============================================================================
# Tests for ar2diffusion
# =============================================================================


class TestAr2Diffusion:
    @pytest.mark.parametrize("include_hidden", [False, True], ids=["tokens_only", "with_generic_hidden"])
    def test_t2i_token_id_output_preserves_cumulative_tokens(self, include_hidden):
        """DiT consumes the cumulative token sequence, not the generic tensor payload."""
        output_type = GLM_IMAGE_PIPELINE.stages[0].engine_output_type
        assert output_type == "token_ids"

        # Default GPU execution omits hidden; some runner paths still attach it.
        # The shared normalizer renames it without changing the tensor's values.
        mm_output = None
        if include_hidden:
            hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            mm_output = MultimodalPayload.from_raw({"hidden": hidden}, output_type)
            assert mm_output is not None
            assert set(mm_output) == {"token_ids"}
            torch.testing.assert_close(mm_output["token_ids"], hidden)

        # At 64x64 the AR sequence contains a 256-token preview, four target
        # image tokens, and EOS. The final emitted delta contains only EOS.
        token_ids = [9] * 256 + [1, 2, 3, 4] + [16385]
        source_output = _source_output(token_ids, mm_output)
        source_output.outputs[0].token_ids = [16385]
        prompt = {"prompt": "a cat", "mm_processor_kwargs": {"target_h": 64, "target_w": 64}}

        result = ar2diffusion([source_output], prompt=prompt)

        assert result is not None
        assert (result["prompt"], result["height"], result["width"]) == ("a cat", 64, 64)
        torch.testing.assert_close(
            result["extra"]["prior_token_ids"],
            torch.tensor([1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4]),
        )
        assert result["extra"]["prior_token_image_ids"] is None

    @pytest.mark.parametrize("include_hidden", [False, True], ids=["explicit_ids_only", "with_generic_hidden"])
    def test_i2i_token_id_output_preserves_source_image_tokens(self, include_hidden):
        """Explicit image IDs survive normalization with or without hidden output."""
        from PIL import Image

        output_type = GLM_IMAGE_PIPELINE.stages[0].engine_output_type
        assert output_type == "token_ids"

        prior_image_ids = torch.tensor([5, 6, 7, 8])
        raw_output = {"ids.prior_image": prior_image_ids}
        hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        if include_hidden:
            raw_output["hidden"] = hidden
        mm_output = MultimodalPayload.from_raw(raw_output, output_type)
        assert mm_output is not None
        # The output processor restores dotted runner keys before emitting
        # the payload consumed by the stage input processor.
        mm_output = MultimodalPayload.from_dict(unflatten_payload(mm_output.to_dict()))
        assert mm_output is not None
        assert set(mm_output) == ({"ids", "token_ids"} if include_hidden else {"ids"})
        torch.testing.assert_close(mm_output["ids"]["prior_image"], prior_image_ids)
        if include_hidden:
            torch.testing.assert_close(mm_output["token_ids"], hidden)

        source_output = _source_output([1, 2, 3, 4, 16385], mm_output)
        source_output.outputs[0].token_ids = [16385]
        image = Image.new("RGB", (64, 64))
        prompt = {
            "prompt": "edit this",
            "mm_processor_kwargs": {"target_h": 64, "target_w": 64},
            "multi_modal_data": {"image": image},
        }

        result = ar2diffusion([source_output], prompt=prompt, requires_multimodal_data=True)

        assert result is not None
        assert (result["prompt"], result["height"], result["width"]) == ("edit this", 64, 64)
        assert result["pil_image"] is image
        torch.testing.assert_close(
            result["extra"]["prior_token_ids"],
            torch.tensor([1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4]),
        )
        assert len(result["extra"]["prior_token_image_ids"]) == 1
        torch.testing.assert_close(result["extra"]["prior_token_image_ids"][0], prior_image_ids)

    def test_basic_t2i(self):
        """Test basic text-to-image pipeline: AR -> Diffusion."""
        # 1024x1024 t2i: small(256) + large(1024) + EOS
        token_ids = list(range(256)) + list(range(1024)) + [16385]
        source_outputs = [_source_output(token_ids)]

        prompt = {"prompt": "a cat", "mm_processor_kwargs": {"target_h": 1024, "target_w": 1024}}

        result = ar2diffusion(source_outputs, prompt=prompt)
        assert result["prompt"] == "a cat"
        assert result["height"] == 1024
        assert result["width"] == 1024
        assert "prior_token_ids" in result["extra"]

    def test_t2i_token_overrun_skips_diffusion(self, caplog):
        token_ids = [1] * 1120 + [16385]
        prompt = {"prompt": "a cat", "mm_processor_kwargs": {"target_h": 768, "target_w": 768}}

        result = ar2diffusion([_source_output(token_ids)], prompt=prompt)

        assert result is None
        assert "actual_tokens=1120, expected_tokens=832" in caplog.text

    def test_i2i_token_overrun_skips_diffusion(self, caplog):
        token_ids = [1] * 1120 + [16385]
        prompt = {
            "prompt": "edit this",
            "mm_processor_kwargs": {"target_h": 768, "target_w": 768},
            "modalities": ["img2img"],
        }

        result = ar2diffusion([_source_output(token_ids)], prompt=prompt)

        assert result is None
        assert "actual_tokens=1120, expected_tokens=576" in caplog.text

    def test_i2i_with_mm_output(self):
        """Test image-to-image with prior_token_image_ids from AR model."""
        token_ids = list(range(1024)) + [16385]
        mm_output = {"ids": {"prior_image": torch.tensor([1, 2, 3])}}
        source_outputs = [_source_output(token_ids, mm_output)]

        from PIL import Image

        img = Image.new("RGB", (64, 64))
        prompt = {
            "prompt": "edit this",
            "mm_processor_kwargs": {"target_h": 1024, "target_w": 1024},
            "multi_modal_data": {"image": img},
        }

        result = ar2diffusion(source_outputs, prompt=prompt)
        assert result["extra"]["prior_token_image_ids"] is not None

    def test_i2i_detected_via_modalities(self):
        """Test i2i mode detected via modalities field."""
        token_ids = list(range(1024)) + [16385]
        source_outputs = [_source_output(token_ids)]

        prompt = {
            "prompt": "edit this",
            "mm_processor_kwargs": {"target_h": 1024, "target_w": 1024},
            "modalities": ["img2img"],
        }

        result = ar2diffusion(source_outputs, prompt=prompt)
        assert result["prompt"] == "edit this"

    def test_empty_source_outputs_returns_none(self):
        assert ar2diffusion([], prompt=None) is None

    def test_default_dimensions(self):
        """When no height/width in prompt, defaults to 1024x1024."""
        token_ids = list(range(256)) + list(range(1024)) + [16385]
        source_outputs = [_source_output(token_ids)]

        prompt = {"prompt": "test"}
        result = ar2diffusion(source_outputs, prompt=prompt)
        assert result["height"] == 1024
        assert result["width"] == 1024

    def test_requires_multimodal_data_with_pil_image(self):
        """Test that pil_image is included when requires_multimodal_data=True."""
        token_ids = list(range(256)) + list(range(1024)) + [16385]
        source_outputs = [_source_output(token_ids)]

        from PIL import Image

        img = Image.new("RGB", (64, 64))
        prompt = {
            "prompt": "test",
            "multi_modal_data": {"image": img},
        }

        result = ar2diffusion(source_outputs, prompt=prompt, requires_multimodal_data=True)
        assert result["pil_image"] is img

    def test_extra_params_passed_through(self):
        """Test that seed, num_inference_steps, guidance_scale, negative_prompt are passed."""
        token_ids = list(range(256)) + list(range(1024)) + [16385]
        source_outputs = [_source_output(token_ids)]

        prompt = {
            "prompt": "test",
            "seed": 42,
            "num_inference_steps": 50,
            "guidance_scale": 7.5,
            "negative_prompt": "blurry",
        }

        result = ar2diffusion(source_outputs, prompt=prompt)
        assert result["prompt"] == "test"
        assert result["seed"] == 42
        assert result["num_inference_steps"] == 50
        assert result["guidance_scale"] == 7.5
        assert result["negative_prompt"] == "blurry"

    def test_multiple_source_outputs_uses_first_payload_only(self):
        """Test the GLM bridge keeps a single diffusion payload for one request."""
        tokens1 = list(range(256)) + list(range(1024)) + [16385]
        tokens2 = [1, 2, 3]
        source_outputs = [_source_output(tokens1), _source_output(tokens2)]

        prompt = {"prompt": "first", "mm_processor_kwargs": {"target_h": 1024, "target_w": 1024}}

        result = ar2diffusion(source_outputs, prompt=prompt)
        assert result["prompt"] == "first"
        assert result["height"] == 1024
        assert result["width"] == 1024


# =============================================================================
# Tests for prepare_ar_prompt (offline / size-less prompts, #7952)
# =============================================================================


def _t2i_64_tokens():
    # 64x64 target: 16x16 preview + 2x2 target + EOS.
    return [9] * 256 + [1, 2, 3, 4] + [16385]


class TestPrepareArPrompt:
    def test_stage0_registers_transform(self):
        assert GLM_IMAGE_PIPELINE.stages[0].prompt_transform_func.endswith("glm_image.prepare_ar_prompt")

    def test_bare_str_gets_size_from_diffusion_params(self):
        sp_list = [object(), OmniDiffusionSamplingParams(height=768, width=512)]
        out = prepare_ar_prompt("a cat", sp_list)
        assert out == {"prompt": "a cat", "mm_processor_kwargs": {"target_h": 768, "target_w": 512}}
        assert OmniRenderer._routes_no_media_kwargs(out)

    def test_bare_str_mirrors_size_into_ar_extra_args(self):
        # Decode M-RoPE positions read the AR params' extra_args (propagate_target_size).
        from vllm import SamplingParams

        sp_list = [SamplingParams(), OmniDiffusionSamplingParams(height=768, width=512)]
        prepare_ar_prompt("a cat", sp_list)
        assert sp_list[0].extra_args == {"target_h": 768, "target_w": 512}

    def test_defaults_to_1024_without_diffusion_params(self):
        out = prepare_ar_prompt({"prompt": "a cat"}, [object()])
        assert out["mm_processor_kwargs"] == {"target_h": 1024, "target_w": 1024}

    def test_explicit_target_kwargs_untouched(self):
        prompt = {"prompt": "a cat", "mm_processor_kwargs": {"target_h": 512, "target_w": 512}}
        sp_list = [object(), OmniDiffusionSamplingParams(height=768, width=768)]
        assert prepare_ar_prompt(prompt, sp_list) is prompt

    def test_does_not_mutate_input(self):
        prompt = {"prompt": "a cat", "mm_processor_kwargs": {"foo": 1}}
        out = prepare_ar_prompt(prompt, [])
        assert prompt == {"prompt": "a cat", "mm_processor_kwargs": {"foo": 1}}
        assert out["mm_processor_kwargs"] == {"foo": 1, "target_h": 1024, "target_w": 1024}

    @pytest.mark.parametrize("prompt", [{"prompt_embeds": torch.zeros(1)}, ["a", "b"], None])
    def test_passthrough(self, prompt):
        assert prepare_ar_prompt(prompt, []) is prompt

    def test_ar2diffusion_accepts_sampling_params_probe(self):
        import inspect

        # The orchestrator only passes the diffusion params when this name exists.
        assert "sampling_params" in inspect.signature(ar2diffusion).parameters

    def test_ar2diffusion_matches_transformed_size_for_bare_str(self):
        sp = OmniDiffusionSamplingParams(height=64, width=64)
        stamped = prepare_ar_prompt("a cat", [object(), sp])["mm_processor_kwargs"]

        # ar2diffusion sees the untransformed prompt; it must resolve the same size.
        result = ar2diffusion([_source_output(_t2i_64_tokens())], prompt="a cat", sampling_params=sp)

        assert result is not None
        assert (result["height"], result["width"]) == (stamped["target_h"], stamped["target_w"])
        assert result["prompt"] == "a cat"
