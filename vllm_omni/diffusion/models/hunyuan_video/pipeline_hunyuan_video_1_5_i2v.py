# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import logging
from typing import ClassVar, cast

import PIL.Image
import torch
from diffusers.video_processor import VideoProcessor
from transformers import SiglipImageProcessor, SiglipVisionModel

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch
from vllm_omni.diffusion.models.hunyuan_video.pipeline_hunyuan_video_1_5 import (
    _HunyuanVideo15PipelineBase,
    get_hunyuan_video_15_post_process_func,
    retrieve_latents,
)
from vllm_omni.diffusion.models.interface import SupportImageInput
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

logger = logging.getLogger(__name__)


def get_hunyuan_video_15_i2v_post_process_func(od_config: OmniDiffusionConfig):
    return get_hunyuan_video_15_post_process_func(od_config)


def get_hunyuan_video_15_i2v_pre_process_func(od_config: OmniDiffusionConfig):
    """Pre-process function for I2V: load and resize image."""

    max_area = 480 * 832
    divisor = 16  # Must be divisible by VAE spatial compression

    def pre_process_func(req: OmniDiffusionRequest) -> OmniDiffusionRequest:
        if not req.prompt:
            return req

        prompt_data = req.prompt
        if isinstance(prompt_data, str):
            return req

        multi_modal_data = prompt_data.get("multi_modal_data", {})
        raw_image = multi_modal_data.get("image", None)

        if raw_image is None:
            return req

        if isinstance(raw_image, list):
            raw_image = raw_image[0]

        if isinstance(raw_image, str):
            image = PIL.Image.open(raw_image).convert("RGB")
        elif isinstance(raw_image, PIL.Image.Image):
            image = raw_image.convert("RGB")
        else:
            return req

        height = req.sampling_params.height
        width = req.sampling_params.width

        if height is None or width is None:
            w, h = image.size
            aspect = w / h
            target_h = int((max_area / aspect) ** 0.5)
            target_w = int(target_h * aspect)
            height = height or ((target_h + divisor - 1) // divisor * divisor)
            width = width or ((target_w + divisor - 1) // divisor * divisor)
            req.sampling_params.height = height
            req.sampling_params.width = width

        return req

    return pre_process_func


class HunyuanVideo15I2VPipeline(_HunyuanVideo15PipelineBase, SupportImageInput):
    _encoder_modules: ClassVar[list[str]] = ["text_encoder", "text_encoder_2", "image_encoder"]

    support_image_input = True
    color_format = "RGB"

    def _load_image_encoder(
        self, model: str, hv_subfolders: list[str], local_files_only: bool, dtype: torch.dtype
    ) -> None:
        self.image_encoder = from_pretrained_with_prefetch(
            SiglipVisionModel.from_pretrained,
            model,
            subfolder="image_encoder",
            prefetch_list=hv_subfolders,
            local_files_only=local_files_only,
            torch_dtype=dtype,
        ).to(self.device)
        self.feature_extractor = SiglipImageProcessor.from_pretrained(
            model, subfolder="feature_extractor", local_files_only=local_files_only
        )

    def _get_input_image(self, req: DiffusionRequestBatch) -> PIL.Image.Image:
        multi_modal_data = req.prompts[0].get("multi_modal_data", {}) if not isinstance(req.prompts[0], str) else {}
        raw_image = multi_modal_data.get("image", None)
        if isinstance(raw_image, list):
            if len(raw_image) > 1:
                logger.warning("Received a list of images. Only the first image will be used.")
            raw_image = raw_image[0]

        if raw_image is None:
            raise ValueError(
                "Image is required for HunyuanVideo-1.5 I2V generation. Pass it via multi_modal_data={'image': <image>}"
            )

        if isinstance(raw_image, str):
            return PIL.Image.open(raw_image).convert("RGB")
        if isinstance(raw_image, PIL.Image.Image):
            return raw_image.convert("RGB")
        return cast(PIL.Image.Image, raw_image)

    def _get_image_embeds(
        self,
        image: PIL.Image.Image,
        device: torch.device,
    ) -> torch.Tensor:
        """Get semantic image embeddings from SigLIP."""
        image_encoder_dtype = next(self.image_encoder.parameters()).dtype
        pixel_values = self.feature_extractor(images=image, do_resize=True, return_tensors="pt").pixel_values.to(
            device=device, dtype=image_encoder_dtype
        )
        image_enc_hidden_states = self.image_encoder(pixel_values).last_hidden_state
        return image_enc_hidden_states

    def _get_image_latents(
        self,
        image: PIL.Image.Image,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Encode image to VAE latents for first-frame conditioning."""
        video_processor = VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)
        image_tensor = video_processor.preprocess(image, height=height, width=width)
        image_tensor = image_tensor.unsqueeze(2).to(device=device, dtype=self.vae.dtype)  # [B, C, 1, H, W]
        image_latents = retrieve_latents(self.vae.encode(image_tensor), sample_mode="argmax")
        image_latents = image_latents * self.vae.config.scaling_factor
        return image_latents

    def prepare_cond_latents_and_mask(
        self,
        latents: torch.Tensor,
        image: PIL.Image.Image,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare condition latents and mask for I2V: first frame = image, rest = zeros."""
        batch, channels, frames, lat_height, lat_width = latents.shape

        image_latents = self._get_image_latents(image, height, width, device)

        # Repeat image latent across all frames, then zero out non-first frames
        latent_condition = image_latents.repeat(batch, 1, frames, 1, 1)
        latent_condition[:, :, 1:, :, :] = 0
        latent_condition = latent_condition.to(device=device, dtype=dtype)

        # Mask: 1.0 for first frame (conditioned), 0.0 for rest (to denoise)
        latent_mask = torch.zeros(batch, 1, frames, lat_height, lat_width, dtype=dtype, device=device)
        latent_mask[:, :, 0, :, :] = 1.0

        return latent_condition, latent_mask
