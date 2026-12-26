# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Vision-7B-MoT omni model.

SenseNova-Vision is a fork of Bagel with identical parameter-bearing modules.
This class reuses the MoT/ViT/VAE embedding logic from the BAGEL integration
and only overrides the SenseNovaVision checkpoint defaults plus the official
VAE/ViT resize chain (``ImageTransform(1024, 512, 16)`` then
``ImageTransform(980, 224, 14)``).  A request conditioning on more than one
img2img image (multi-view recon3d) switches to the upstream per-task recon3d
transforms: ``recon3d_vae_transform`` (``ImageTransform(512, 256, 16)``) for
the VAE stage and ``recon3d_vit_transform`` (``ImageTransform(448, 224, 14)``)
for the ViT stage, exactly like upstream ``reconstruct_3d``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch
from transformers import BatchFeature, SiglipImageProcessor
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import ImageEmbeddingItems, ImageProcessorItems, MultiModalDataItems
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails
from vllm.transformers_utils.processors.bagel import BagelProcessorKwargs
from vllm.transformers_utils.repo_utils import file_or_path_exists

from vllm_omni.model_executor.models.bagel.bagel import (
    Img2ImgProcessorItems,
    OmniBagelDummyInputsBuilder,
    OmniBagelForConditionalGeneration,
    OmniBagelMultiModalProcessor,
    OmniBagelProcessingInfo,
    OmniBagelProcessor,
    _image_tensors,
)
from vllm_omni.model_executor.models.sensenova_vision.configuration_sensenova_vision import (
    SENSENOVA_VISION_PREPROCESSOR_CONFIG,
)

logger = init_logger(__name__)

# Official SenseNova-Vision VAE image transform, transcribed from the upstream
# ``ImageTransform(1024, 512, 16)`` (``sensenova_vision.py`` ``vae_transform``).
SENSENOVA_VISION_VAE_MAX_SIZE = 1024
SENSENOVA_VISION_VAE_MIN_SIZE = 512
SENSENOVA_VISION_VAE_STRIDE = 16

# Per-task recon3d VAE transform (``sensenova_vision.py``
# ``recon3d_vae_transform``), applied when a request conditions on more than
# one img2img image (multi-view recon3d).  Upstream ``reconstruct_3d`` swaps
# in ``ImageTransform(512, 256, 16)`` for every conditioned view.
SENSENOVA_RECON3D_VAE_MAX_SIZE = 512
SENSENOVA_RECON3D_VAE_MIN_SIZE = 256

# Per-task recon3d ViT transform (``sensenova_vision.py``
# ``recon3d_vit_transform``): applied to the already-VAE-resized multi-view
# image.  The min side (224), stride (14) and max-pixels clamp are shared with
# the default ViT transform; only the long-edge cap changes (980 -> 448).
SENSENOVA_RECON3D_VIT_MAX_SIZE = 448

# Official SenseNova-Vision ViT image transform (``ImageTransform(980, 224, 14)``).
# Upstream applies this to the already-VAE-resized image.
SENSENOVA_VISION_VIT_MAX_SIZE = 980
SENSENOVA_VISION_VIT_MIN_SIZE = 224
SENSENOVA_VISION_VIT_STRIDE = 14
SENSENOVA_VISION_VIT_MAX_PIXELS = 14 * 14 * 9 * 1024

# Per-task image target side for recon3d generation output grid.
RECON3D_VAE_SIDE = 512
RECON3D_DEFAULT_NUM_VIEWS = 4

# SenseNova-Vision-7B-MoT defaults.
SENSENOVA_VISION_DEFAULT_LAYER_MODULE = "Qwen2MoTDecoderLayer"
SENSENOVA_VISION_DEFAULT_QK_NORM = True
SENSENOVA_VISION_DEFAULT_TIE_WORD_EMBEDDINGS = False
SENSENOVA_VISION_DEFAULT_VISUAL_GEN = True
SENSENOVA_VISION_DEFAULT_VISUAL_UND = True
SENSENOVA_VISION_DEFAULT_MAX_LATENT_SIZE = 64
SENSENOVA_VISION_DEFAULT_VIT_MAX_NUM_PATCH_PER_SIDE = 70


def _sensenova_vae_resize_dims(
    img_h: int,
    img_w: int,
    *,
    max_size: int = SENSENOVA_VISION_VAE_MAX_SIZE,
    min_size: int = SENSENOVA_VISION_VAE_MIN_SIZE,
) -> tuple[int, int]:
    """Stride-aligned ``(new_h, new_w)`` for ``ImageTransform(max, min, 16)``.

    Defaults reproduce the official ``ImageTransform(1024, 512, 16)`` VAE
    transform; the recon3d multi-view path passes ``(512, 256)`` (upstream
    ``recon3d_vae_transform``).
    """
    stride = SENSENOVA_VISION_VAE_STRIDE

    scale = min(max_size / max(img_h, img_w), 1.0)
    scale = max(scale, min_size / min(img_h, img_w))
    new_h = max(stride, int(round(img_h * scale / stride) * stride))
    new_w = max(stride, int(round(img_w * scale / stride) * stride))
    if max(new_h, new_w) > max_size:
        scale = max_size / max(new_h, new_w)
        new_h = max(stride, int(round(new_h * scale / stride) * stride))
        new_w = max(stride, int(round(new_w * scale / stride) * stride))
    return new_h, new_w


def _sensenova_make_divisible(value: int, stride: int) -> int:
    """Mirror ``MaxLongEdgeMinShortEdgeResize._make_divisible``."""
    return max(stride, int(round(value / stride)) * stride)


def _sensenova_vit_resize_dims(
    vae_h: int,
    vae_w: int,
    *,
    max_size: int = SENSENOVA_VISION_VIT_MAX_SIZE,
) -> tuple[int, int]:
    """Stride-aligned ``(vit_h, vit_w)`` for ``ImageTransform(max, 224, 14)``.

    Input is the already-VAE-resized image, matching upstream
    ``update_context_image``.  Defaults reproduce the official
    ``ImageTransform(980, 224, 14)`` ViT transform; the recon3d multi-view
    path passes ``max_size=448`` (upstream ``recon3d_vit_transform``).
    """
    min_size = SENSENOVA_VISION_VIT_MIN_SIZE
    stride = SENSENOVA_VISION_VIT_STRIDE

    def apply_scale(width: int, height: int, scale: float) -> tuple[int, int]:
        return (
            _sensenova_make_divisible(round(width * scale), stride),
            _sensenova_make_divisible(round(height * scale), stride),
        )

    scale = min(max_size / max(vae_h, vae_w), 1.0)
    scale = max(scale, min_size / min(vae_h, vae_w))
    vit_w, vit_h = apply_scale(vae_w, vae_h, scale)

    if vit_w * vit_h > SENSENOVA_VISION_VIT_MAX_PIXELS:
        shrink = SENSENOVA_VISION_VIT_MAX_PIXELS / (vit_w * vit_h)
        vit_w, vit_h = apply_scale(vit_w, vit_h, shrink)
    if max(vit_w, vit_h) > max_size:
        shrink = max_size / max(vit_w, vit_h)
        vit_w, vit_h = apply_scale(vit_w, vit_h, shrink)
    return vit_h, vit_w


def _sensenova_vit_patch_count(
    vae_h: int,
    vae_w: int,
    *,
    vit_max_size: int = SENSENOVA_VISION_VIT_MAX_SIZE,
) -> int:
    """Aspect-aware ViT patch count for a VAE-resized image."""
    vit_h, vit_w = _sensenova_vit_resize_dims(int(vae_h), int(vae_w), max_size=vit_max_size)
    return (vit_h // SENSENOVA_VISION_VIT_STRIDE) * (vit_w // SENSENOVA_VISION_VIT_STRIDE)


def _sensenova_understanding_patch_count(img_h: int, img_w: int) -> int:
    """Aspect-aware ViT patch count for an original understanding image.

    Mirrors the model chain: VAE transform then ViT transform.
    """
    vae_h, vae_w = _sensenova_vae_resize_dims(int(img_h), int(img_w))
    return _sensenova_vit_patch_count(vae_h, vae_w)


def _sensenova_img2img_token_counts(
    img_h: int,
    img_w: int,
    *,
    num_images: int = 1,
) -> tuple[int, int, int, int]:
    """Return ``(num_vae_total, num_vit_total, vae_h, vae_w)`` for one img2img item.

    Totals include the ``<|vision_start|>`` / ``<|vision_end|>`` marker slots.
    ``num_images`` mirrors the model-side gate: when the request conditions on
    more than one img2img image (multi-view recon3d), the VAE resize uses the
    upstream ``recon3d_vae_transform`` ``(512, 256, 16)`` target and the ViT
    resize the ``recon3d_vit_transform`` ``(448, 224, 14)`` target, instead of
    the default ``ImageTransform(1024, 512, 16)`` / ``(980, 224, 14)`` chain.
    """
    if num_images > 1:
        vae_h, vae_w = _sensenova_vae_resize_dims(
            int(img_h),
            int(img_w),
            max_size=SENSENOVA_RECON3D_VAE_MAX_SIZE,
            min_size=SENSENOVA_RECON3D_VAE_MIN_SIZE,
        )
        # Upstream recon3d pairs the recon3d VAE transform with
        # ``recon3d_vit_transform`` (``ImageTransform(448, 224, 14)``).
        num_vit_patches = _sensenova_vit_patch_count(vae_h, vae_w, vit_max_size=SENSENOVA_RECON3D_VIT_MAX_SIZE)
    else:
        vae_h, vae_w = _sensenova_vae_resize_dims(int(img_h), int(img_w))
        num_vit_patches = _sensenova_vit_patch_count(vae_h, vae_w)
    num_vae_patches = (vae_h // SENSENOVA_VISION_VAE_STRIDE) * (vae_w // SENSENOVA_VISION_VAE_STRIDE)
    return num_vae_patches + 2, num_vit_patches + 2, vae_h, vae_w


class OmniSenseNovaVisionProcessor(OmniBagelProcessor):
    """Pass original-res pixels for both understanding and img2img.

    The AR model applies the official VAE then ViT resize chain itself.
    """

    image_processor_class = "SiglipImageProcessor"
    tokenizer_class = "AutoTokenizer"

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        """Use the checkpoint's processor when supplied, otherwise build SigLIP in memory."""
        from vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision import (
            VLLMSenseNovaVisionTokenizer,
        )

        if any(
            file_or_path_exists(pretrained_model_name_or_path, name, revision=kwargs.get("revision"))
            for name in ("preprocessor_config.json", "processor_config.json")
        ):
            image_processor = SiglipImageProcessor.from_pretrained(pretrained_model_name_or_path, **kwargs)
        else:
            image_processor = SiglipImageProcessor.from_dict(SENSENOVA_VISION_PREPROCESSOR_CONFIG)

        # Use the same ID-preserving tokenizer as the diffusion stage.
        tokenizer = VLLMSenseNovaVisionTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
        return cls(image_processor=image_processor, tokenizer=tokenizer)

    def __call__(self, text=None, images=None, **kwargs):
        for key in ("is_img2img", "vae_max_size", "vae_stride", "vit_max_size", "vit_stride", "target_h", "target_w"):
            kwargs.pop(key, None)
        if images is None:
            return super().__call__(text, None, **kwargs)
        output_kwargs = self._merge_kwargs(
            BagelProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        image_kwargs = dict(output_kwargs["images_kwargs"])
        image_kwargs.update(do_resize=False, do_rescale=True, return_tensors="pt")
        if not isinstance(images, (list, tuple)):
            images = [images]
        output = dict(self.tokenizer(text, **output_kwargs["text_kwargs"])) if text is not None else {}
        output["pixel_values"] = [self.image_processor(image, **image_kwargs)["pixel_values"][0] for image in images]
        return BatchFeature(output)


class OmniSenseNovaVisionProcessingInfo(OmniBagelProcessingInfo):
    """Multi-modal limits for SenseNova-Vision."""

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": 10, "img2img": 10}

    def get_hf_processor(self, **kwargs: object):
        return self.ctx.get_hf_processor(OmniSenseNovaVisionProcessor, **kwargs)


class OmniSenseNovaVisionMultiModalProcessor(OmniBagelMultiModalProcessor):
    """Placeholder sizing locked to ``_sensenova_*_resize_dims``."""

    def apply(self, inputs, timing_ctx):
        count = inputs.mm_data_items.get_all_counts().get("img2img", 0)
        if count:
            kwargs = dict(inputs.hf_processor_mm_kwargs, img2img_recon3d=count > 1)
            inputs = replace(inputs, hf_processor_mm_kwargs=kwargs)
        return super().apply(inputs, timing_ctx)

    def _apply_hf_processor_main(self, mm_items, hf_kwargs):
        kwargs = dict(hf_kwargs)
        count = mm_items.get_all_counts().get("img2img", 0)
        recon = kwargs.pop("img2img_recon3d", count > 1)
        result = super()._apply_hf_processor_main(mm_items, kwargs)
        if count:
            result["img2img_recon3d"] = torch.full((count,), recon, dtype=torch.bool)
        return result

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        fields = super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs)
        fields["img2img_recon3d"] = MultiModalFieldConfig.batched("img2img", keep_on_cpu=True)
        return fields

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptReplacement]:
        tokenizer = self.info.get_tokenizer()
        replacements: list[PromptReplacement] = []

        image_token_id = tokenizer.get_vocab().get("<|image_pad|>")
        if image_token_id is not None:

            def get_image_replacement(item_idx: int):
                size = mm_items.get_items("image", ImageProcessorItems).get_image_size(item_idx)
                # Markers + ViT patches after the official VAE->ViT chain.
                count = _sensenova_understanding_patch_count(int(size.height), int(size.width)) + 2
                return [image_token_id] * count

            replacements.append(
                PromptReplacement(
                    modality="image",
                    target=[image_token_id],
                    replacement=get_image_replacement,
                )
            )

        img2img_token_id = tokenizer.get_vocab().get("<|fim_middle|>")
        if img2img_token_id is not None:
            vit_config = self.info.get_hf_config().vit_config
            default_h = default_w = int(vit_config.image_size)

            def get_img2img_replacement(item_idx: int):
                h, w = default_h, default_w
                num_images = 0
                if "img2img" in mm_items:
                    item = mm_items.get_items("img2img", (Img2ImgProcessorItems, ImageEmbeddingItems))
                    # Same gate as the runtime embeds (``_process_img2img_input``):
                    # more than one img2img item in the request switches the VAE
                    # resize to the recon3d transform, so placeholder token counts
                    # keep matching the embedded VAE patches.
                    num_images = item.get_count()
                    if hasattr(item, "get_image_size"):
                        size = item.get_image_size(item_idx)
                        h, w = int(size.height), int(size.width)

                num_vae_total, num_vit_total, _, _ = _sensenova_img2img_token_counts(h, w, num_images=num_images)
                # Keep BAGEL's separator so extract_embeds_range() yields two
                # distinct mm_prefix ranges (VAE vs ViT) for M-RoPE / MoT.
                total = num_vae_total + 1 + num_vit_total
                tokens = [img2img_token_id] * total
                embed_mask = [True] * num_vae_total + [False] + [True] * num_vit_total
                return PromptUpdateDetails(
                    full=tokens,
                    is_embed=lambda _full, _m=embed_mask: torch.tensor(_m, dtype=torch.bool),
                )

            replacements.append(
                PromptReplacement(
                    modality="img2img",
                    target=[img2img_token_id],
                    replacement=get_img2img_replacement,
                )
            )

        return replacements


@MULTIMODAL_REGISTRY.register_processor(
    OmniSenseNovaVisionMultiModalProcessor,
    info=OmniSenseNovaVisionProcessingInfo,
    dummy_inputs=OmniBagelDummyInputsBuilder,
)
class OmniSenseNovaVisionForConditionalGeneration(OmniBagelForConditionalGeneration):
    """SenseNova-Vision-7B-MoT omni model with official VAE/ViT resize dims."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        from vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision import (
            register_vllm_sensenova_vision_tokenizer,
        )

        register_vllm_sensenova_vision_tokenizer()
        config = vllm_config.model_config.hf_config
        self._apply_sensenova_vision_config_defaults(config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    @staticmethod
    def _apply_sensenova_vision_config_defaults(config) -> None:
        """Force SenseNovaVision checkpoint defaults on the HF config in place."""
        config.visual_gen = SENSENOVA_VISION_DEFAULT_VISUAL_GEN
        config.visual_und = SENSENOVA_VISION_DEFAULT_VISUAL_UND
        config.max_latent_size = SENSENOVA_VISION_DEFAULT_MAX_LATENT_SIZE
        config.vit_max_num_patch_per_side = SENSENOVA_VISION_DEFAULT_VIT_MAX_NUM_PATCH_PER_SIDE

        llm_config = config.llm_config
        llm_config.layer_module = SENSENOVA_VISION_DEFAULT_LAYER_MODULE
        llm_config.qk_norm = SENSENOVA_VISION_DEFAULT_QK_NORM
        llm_config.tie_word_embeddings = SENSENOVA_VISION_DEFAULT_TIE_WORD_EMBEDDINGS

    def create_omni_model_state(self, vllm_config, encoder_cache, device):
        from .model_state import SenseNovaVisionModelState

        return SenseNovaVisionModelState(vllm_config, self, encoder_cache, device)

    def get_raw_latent(self) -> None:
        """AR stage produces KV caches, never latents."""
        return None

    def get_mrope_input_positions(self, input_tokens: list[int], mm_features: list) -> tuple[torch.Tensor, int]:
        positions, delta = super().get_mrope_input_positions(input_tokens, mm_features)
        repeated = torch.zeros(len(input_tokens), dtype=torch.bool)
        for feature in mm_features:
            if feature.modality != "img2img":
                continue
            (vae_start, _), (vit_start, vit_end) = feature.mm_position.extract_embeds_range()
            # The separator shares the VAE position. ViT starts a new block.
            repeated[vae_start + 1 : vit_start] = True
            repeated[vit_start + 1 : vit_end + 1] = True
        positions -= repeated.cumsum(0)
        return positions, delta - int(repeated.sum())

    def _adjust_positions_for_img2img(
        self,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        seq_token_counts: Sequence[int],
        layouts,
    ) -> torch.Tensor:
        # MRv2 already supplies compressed positions. Only pack the patch mask.
        mask = torch.zeros_like(positions, dtype=torch.bool)
        patches = 0
        end = 0
        for count, layout in zip(seq_token_counts, layouts, strict=True):
            start = end
            end += int(count)
            metadata = {"ropes": [positions[end - 1] + 1]}
            if layout is not None:
                for left, right in layout.patch_ranges:
                    mask[start + left : start + right] = True
                    patches += right - left
                metadata.update(image_shape=list(layout.image_shape), prefill_position_count=layout.end)
            self._ropes_pending.append(metadata)
        self._vae_token_mask = mask if patches else None
        self._has_vae_tokens = patches > 0
        self._has_non_vae_tokens = patches < len(mask)
        return positions

    def _resize_to_stride(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Resize to the official SenseNova-Vision VAE grid.

        Overrides BAGEL's short-edge floor of ``min(256, max)`` with
        ``ImageTransform(1024, 512, 16)``.
        """
        h, w = pixel_values.shape[2], pixel_values.shape[3]
        new_h, new_w = _sensenova_vae_resize_dims(h, w)
        if new_h != h or new_w != w:
            pixel_values = torch.nn.functional.interpolate(
                pixel_values, size=(new_h, new_w), mode="bicubic", align_corners=False
            )
        return pixel_values

    def _resize_to_recon3d_vae(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Resize to the upstream recon3d VAE grid (``ImageTransform(512, 256, 16)``).

        Multi-view recon3d conditioning (>1 img2img image) uses the upstream
        per-task ``recon3d_vae_transform`` instead of the checkpoint default
        (see :meth:`_process_img2img_input`); the ViT stage correspondingly
        swaps to ``_resize_to_recon3d_vit``.
        """
        h, w = pixel_values.shape[2], pixel_values.shape[3]
        new_h, new_w = _sensenova_vae_resize_dims(
            h,
            w,
            max_size=SENSENOVA_RECON3D_VAE_MAX_SIZE,
            min_size=SENSENOVA_RECON3D_VAE_MIN_SIZE,
        )
        if new_h != h or new_w != w:
            pixel_values = torch.nn.functional.interpolate(
                pixel_values, size=(new_h, new_w), mode="bicubic", align_corners=False
            )
        return pixel_values

    def _resize_for_vit(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Resize an already-VAE-resized image with ``ImageTransform(980, 224, 14)``."""
        h, w = pixel_values.shape[2], pixel_values.shape[3]
        vit_h, vit_w = _sensenova_vit_resize_dims(h, w)
        if vit_h != h or vit_w != w:
            pixel_values = torch.nn.functional.interpolate(
                pixel_values, size=(vit_h, vit_w), mode="bicubic", align_corners=False
            )
        return pixel_values

    def _resize_to_recon3d_vit(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Resize an already-VAE-resized multi-view image with ``ImageTransform(448, 224, 14)``.

        Upstream ``reconstruct_3d`` pairs ``recon3d_vae_transform`` with
        ``recon3d_vit_transform``; the patch grid shrinks from the default
        ``ImageTransform(980, 224, 14)`` chain accordingly (e.g. 336x448 for
        the 384x512 recon3d VAE grid).
        """
        h, w = pixel_values.shape[2], pixel_values.shape[3]
        vit_h, vit_w = _sensenova_vit_resize_dims(h, w, max_size=SENSENOVA_RECON3D_VIT_MAX_SIZE)
        if vit_h != h or vit_w != w:
            pixel_values = torch.nn.functional.interpolate(
                pixel_values, size=(vit_h, vit_w), mode="bicubic", align_corners=False
            )
        return pixel_values

    def _parse_and_validate_multimodal_inputs(self, **kwargs):
        if kwargs.get("pixel_values_img2img") is not None:
            kwargs.setdefault("vit_pixel_values_img2img", None)
        inputs = super()._parse_and_validate_multimodal_inputs(**kwargs)
        if "img2img" in inputs and "img2img_recon3d" in kwargs:
            inputs["img2img"]["recon3d"] = kwargs["img2img_recon3d"]
        return inputs

    def get_img2img_encoded_size(self, height: int, width: int, num_images: int) -> tuple[int, int]:
        _, _, height, width = _sensenova_img2img_token_counts(height, width, num_images=num_images)
        return height, width

    def _process_img2text_input(self, multimodal_input) -> tuple[torch.Tensor, ...]:
        """Understanding path: VAE resize then ViT resize before SigLIP."""
        images = _image_tensors(multimodal_input["pixel_values"])
        vit_images = []
        for img in images:
            vae_resized = self._resize_to_stride(img[None])
            vit_images.append(self._resize_for_vit(vae_resized)[0])

        marker_ids = torch.tensor([self._start_of_image_id, self._end_of_image_id], device=images[0].device)
        start, end = self.language_model.model.embed_tokens(marker_ids).split(1)
        return tuple(torch.cat([start.to(e.dtype), e, end.to(e.dtype)]) for e in map(self._encode_vit, vit_images))

    def _process_img2img_input(self, multimodal_input):
        """img2img path: VAE encode at VAE dims; ViT encode at ViT-of-VAE dims."""
        pixel_values = _image_tensors(multimodal_input["pixel_values"])
        flags = multimodal_input.get("recon3d", [False] * len(pixel_values))
        p = self.latent_patch_size
        timestep = 0

        marker_ids = torch.tensor(
            [self._start_of_image_id, self._end_of_image_id],
            device=pixel_values[0].device,
        )
        start_embed, end_embed = self.language_model.model.embed_tokens(marker_ids).split(1)

        results = []
        for pv, recon in zip(pixel_values, flags, strict=True):
            single_pv = self._resize_to_recon3d_vae(pv[None]) if recon else self._resize_to_stride(pv[None])
            vit_input = self._resize_to_recon3d_vit(single_pv) if recon else self._resize_for_vit(single_pv)
            vit_emb = self._encode_vit(vit_input[0])
            h_px, w_px = single_pv.shape[2:]

            padded_latent = self.vae.encode(single_pv)
            h = h_px // self.latent_downsample
            w = w_px // self.latent_downsample

            latent = padded_latent[0][:, : h * p, : w * p]
            latent = latent.reshape(self.latent_channel, h, p, w, p)
            latent = torch.einsum("chpwq->hwpqc", latent).reshape(-1, p * p * self.latent_channel)

            vae_position_ids = self.get_flattened_position_ids(
                h_px,
                w_px,
                self.latent_downsample,
                max_num_patches_per_side=self.max_latent_size,
            )
            pos_embed = self.latent_pos_embed([vae_position_ids])
            packed_timesteps = torch.tensor([timestep], device=padded_latent.device)
            with torch.amp.autocast(self.device.type, dtype=torch.bfloat16):
                timestep_embeds = self.time_embedder(packed_timesteps.to(padded_latent))
            vae_embeds = self.vae2llm(latent) + timestep_embeds + pos_embed

            vit_emb = vit_emb.to(vae_embeds.dtype)
            se = start_embed.to(vae_embeds.dtype)
            ee = end_embed.to(vae_embeds.dtype)
            combined = torch.cat([se, vae_embeds, ee, se, vit_emb, ee], dim=0)
            results.append(combined)

        return tuple(results)
