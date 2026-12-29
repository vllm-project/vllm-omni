# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Vision-7B-MoT omni model.

SenseNova-Vision is a fork of Bagel with identical parameter-bearing modules.
The AR encoder uses the single-stage ViT patch projection and attention
with BAGEL's existing weights. It follows the official VAE/ViT resize
chain (``ImageTransform(1024, 512, 16)`` then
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
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature, SiglipImageProcessor
from transformers.image_transforms import to_pil_image
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.multimodal.parse import ImageEmbeddingItems, ImageProcessorItems, MultiModalDataItems
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails
from vllm.transformers_utils.processors.bagel import BagelProcessorKwargs
from vllm.transformers_utils.repo_utils import file_or_path_exists

from vllm_omni.diffusion.models.bagel.bagel_transformer import patchify
from vllm_omni.diffusion.models.bagel.image_transforms import to_tensor
from vllm_omni.diffusion.models.sensenova_vision.transforms_sensenova_vision import (
    max_long_edge_resize,
    resized_dimensions,
)
from vllm_omni.model_executor.models.bagel.bagel import (
    Img2ImgProcessorItems,
    OmniBagelDummyInputsBuilder,
    OmniBagelForConditionalGeneration,
    OmniBagelMultiModalProcessor,
    OmniBagelProcessingInfo,
    OmniBagelProcessor,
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
# image.  The min side (224) and stride (14) are shared with
# the default ViT transform; only the long-edge cap changes (980 -> 448).
SENSENOVA_RECON3D_VIT_MAX_SIZE = 448

# Official SenseNova-Vision ViT image transform (``ImageTransform(980, 224, 14)``).
# Upstream applies this to the already-VAE-resized image.
SENSENOVA_VISION_VIT_MAX_SIZE = 980
SENSENOVA_VISION_VIT_MIN_SIZE = 224
SENSENOVA_VISION_VIT_STRIDE = 14
SENSENOVA_CAMERA_VIT_SIZE = (560, 378, SENSENOVA_VISION_VIT_STRIDE)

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
    return resized_dimensions(img_h, img_w, max_size, min_size, SENSENOVA_VISION_VAE_STRIDE)


def _sensenova_vit_resize_dims(
    vae_h: int,
    vae_w: int,
    *,
    max_size: int = SENSENOVA_VISION_VIT_MAX_SIZE,
) -> tuple[int, int]:
    return resized_dimensions(vae_h, vae_w, max_size, SENSENOVA_VISION_VIT_MIN_SIZE, SENSENOVA_VISION_VIT_STRIDE)


def _sensenova_vit_patch_count(
    vae_h: int,
    vae_w: int,
    *,
    vit_max_size: int = SENSENOVA_VISION_VIT_MAX_SIZE,
) -> int:
    """Aspect-aware ViT patch count for a VAE-resized image."""
    vit_h, vit_w = _sensenova_vit_resize_dims(int(vae_h), int(vae_w), max_size=vit_max_size)
    return (vit_h // SENSENOVA_VISION_VIT_STRIDE) * (vit_w // SENSENOVA_VISION_VIT_STRIDE)


def _sensenova_understanding_patch_count(img_h: int, img_w: int, *, camera_pose: bool = False) -> int:
    """Aspect-aware ViT patch count for an original understanding image.

    Mirrors the model chain: VAE transform then ViT transform.
    """
    vae_h, vae_w = _sensenova_vae_resize_dims(int(img_h), int(img_w))
    if camera_pose:
        h, w = resized_dimensions(vae_h, vae_w, *SENSENOVA_CAMERA_VIT_SIZE)
        return (h // SENSENOVA_VISION_VIT_STRIDE) * (w // SENSENOVA_VISION_VIT_STRIDE)
    return _sensenova_vit_patch_count(vae_h, vae_w)


def _sensenova_img2img_token_counts(
    img_h: int,
    img_w: int,
    *,
    num_images: int = 1,
) -> tuple[int, int, int, int]:
    """Return ``(num_vae_total, num_vit_total, vae_h, vae_w)`` for one img2img item.

    Totals include the ``<|vision_start|>`` / ``<|vision_end|>`` marker slots.
    ``num_images`` mirrors the processor: when the request conditions on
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
    """Resize RGB pixels before normalization, matching the single-stage image prefix."""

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

    def __call__(self, text=None, images=None, *, camera_pose=False, **kwargs):
        is_img2img = kwargs.pop("is_img2img", False)
        for key in ("vae_max_size", "vae_stride", "vit_max_size", "vit_stride", "target_h", "target_w"):
            kwargs.pop(key, None)
        if images is None:
            return super().__call__(text, None, **kwargs)
        output_kwargs = self._merge_kwargs(
            BagelProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        if not isinstance(images, (list, tuple)):
            images = [images]
        output = dict(self.tokenizer(text, **output_kwargs["text_kwargs"])) if text is not None else {}
        recon = is_img2img and len(images) > 1
        resize_vae = max_long_edge_resize(
            SENSENOVA_RECON3D_VAE_MAX_SIZE if recon else SENSENOVA_VISION_VAE_MAX_SIZE,
            SENSENOVA_RECON3D_VAE_MIN_SIZE if recon else SENSENOVA_VISION_VAE_MIN_SIZE,
            SENSENOVA_VISION_VAE_STRIDE,
        )
        resize_vit = max_long_edge_resize(
            SENSENOVA_RECON3D_VIT_MAX_SIZE if recon else SENSENOVA_VISION_VIT_MAX_SIZE,
            SENSENOVA_VISION_VIT_MIN_SIZE,
            SENSENOVA_VISION_VIT_STRIDE,
        )
        if camera_pose and not is_img2img:
            resize_vit = max_long_edge_resize(*SENSENOVA_CAMERA_VIT_SIZE)
        # ViT sees the already resized VAE image, including its uint8 rounding.
        vae_images = [resize_vae(to_pil_image(image)) for image in images]
        vit_pixels = [to_tensor(resize_vit(image)) for image in vae_images]
        if is_img2img:
            output["pixel_values"] = [to_tensor(image) for image in vae_images]
            output["vit_pixel_values"] = vit_pixels
        else:
            output["pixel_values"] = vit_pixels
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
        # Only the encoder cache key needs the request's transform mode. BAGEL
        # sends all img2img views to the processor together before batching.
        kwargs.pop("img2img_recon3d", None)
        return super()._apply_hf_processor_main(mm_items, kwargs)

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
                count = (
                    _sensenova_understanding_patch_count(
                        int(size.height), int(size.width), camera_pose=bool(hf_processor_mm_kwargs.get("camera_pose"))
                    )
                    + 2
                )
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


class _LinearPatchEmbedding(nn.Module):
    """Match SiglipNaViTWrapper while keeping BAGEL's convolution-shaped checkpoint weights."""

    def __init__(self, projection: nn.Module):
        super().__init__()
        self.weight = projection.weight
        self.bias = projection.bias

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = pixels.shape
        size = self.weight.shape[-1]
        patches = patchify(pixels, size)
        features = F.linear(patches, self.weight.flatten(1), self.bias)
        return features.transpose(1, 2).reshape(batch, -1, height // size, width // size)


class _VisionSDPA(nn.Module):
    """Single-image SigLIP attention between vLLM's parallel QKV and output projections."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = q.shape
        q, k, v = (x.reshape(batch, tokens, self.num_heads, -1).transpose(1, 2) for x in (q, k, v))
        # The single-stage packed encoder supplies an additive mask. Omitting it
        # can select a different SDPA kernel and change close BF16 caption logits.
        # Each AR image is encoded independently, so every query shares one zero row.
        mask = q.new_zeros((1, 1, 1, tokens))
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return output.transpose(1, 2).reshape(batch, tokens, channels)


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

        vision = getattr(self.vit_model, "vision_model", None)
        if vision is not None:
            embeddings = vision.embeddings
            embeddings.patch_embedding = _LinearPatchEmbedding(embeddings.patch_embedding)
            for layer in vision.encoder.layers:
                attention = layer.self_attn
                attention.attn = _VisionSDPA(attention.num_heads_per_partition)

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
        adjustments = torch.zeros(len(input_tokens), dtype=torch.long)
        for feature in mm_features:
            if feature.modality == "image":
                # BAGEL collapses consecutive image pads. Adjacent camera views
                # each advance RoPE once, even without intervening text.
                start = feature.mm_position.offset
                if start and input_tokens[start - 1] == self._image_token_id:
                    adjustments[start] = 1
            if feature.modality != "img2img":
                continue
            (vae_start, _), (vit_start, vit_end) = feature.mm_position.extract_embeds_range()
            # The separator shares the VAE position. ViT starts a new block.
            adjustments[vae_start + 1 : vit_start] = -1
            adjustments[vit_start + 1 : vit_end + 1] = -1
        positions += adjustments.cumsum(0)
        return positions, delta + int(adjustments.sum())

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
