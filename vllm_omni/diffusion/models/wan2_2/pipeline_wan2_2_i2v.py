# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterable
from typing import Any, ClassVar, cast

import numpy as np
import PIL.Image
import torch
import torchvision.transforms.functional as TF
from diffusers.utils.torch_utils import randn_tensor
from torch import nn
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel, UMT5EncoderModel
from vllm.sequence import IntermediateTensors

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin
from vllm_omni.diffusion.distributed.pipeline_parallel import AsyncLatents, PipelineParallelMixin
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.forward_context import (
    DenoiseProgressMixin,
    begin_scheduled_denoise,
    check_scheduler_sigmas,
    clear_scheduled_denoise_step_on_exit,
)
from vllm_omni.diffusion.lora.loader import WanLoraLoaderMixin
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch, prefetch_subfolders
from vllm_omni.diffusion.models.dmd2 import DMD2PipelineMixin
from vllm_omni.diffusion.models.interface import SupportImageInput, SupportsComponentDiscovery
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin, _is_rank_zero
from vllm_omni.diffusion.models.utils import _load_json
from vllm_omni.diffusion.models.wan2_2.chunked_mp4 import (
    resolve_wan_output_fps,
    resolve_wan_preencode_batch_frames,
    resolve_wan_preencode_mp4,
    resolve_wan_video_codec_options,
    wan_preencoded_mp4_payload,
)
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import (
    _WAN_TEXT_ENCODER_OFFLOAD_PLAN,
    build_wan_scheduler,
    create_transformer_from_config,
    load_transformer_config,
    load_wan_weights_with_optional_gate,
    refresh_cache_for_denoise_schedule,
    resolve_wan_boundary_ratio,
    resolve_wan_flow_shift,
    resolve_wan_guidance_scales,
    resolve_wan_sample_solver,
    retrieve_latents,
)
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformer3DModel
from vllm_omni.diffusion.postprocess import interpolate_video_tensor
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.chunked_video import decode_to_mp4
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch, split_diffusion_output_by_request
from vllm_omni.inputs.data import OmniTextPrompt
from vllm_omni.platforms import current_omni_platform

logger = logging.getLogger(__name__)
DEBUG_PERF = False


def get_wan22_i2v_post_process_func(
    od_config: OmniDiffusionConfig,
):
    from diffusers.video_processor import VideoProcessor

    video_processor = VideoProcessor(vae_scale_factor=8)

    def post_process_func(
        video: torch.Tensor,
        output_type: str = "np",
        sampling_params=None,
    ):
        if sampling_params is not None and sampling_params.output_type is not None:
            output_type = sampling_params.output_type
        if output_type == "latent":
            return video
        encoded = wan_preencoded_mp4_payload(video)
        if encoded is not None:
            return encoded
        video_metadata = {}
        if sampling_params is not None and getattr(sampling_params, "enable_frame_interpolation", False):
            video, multiplier = interpolate_video_tensor(
                video,
                exp=sampling_params.frame_interpolation_exp,
                scale=sampling_params.frame_interpolation_scale,
                model_path=sampling_params.frame_interpolation_model_path,
            )
            video_metadata["video_fps_multiplier"] = multiplier
        return {
            "payload": {"video": video_processor.postprocess_video(video, output_type=output_type)},
            "metadata": {"video": video_metadata} if video_metadata else {},
        }

    return post_process_func


def _normalize_i2v_last_image(
    value: str | PIL.Image.Image | torch.Tensor | list[object] | None,
) -> PIL.Image.Image | torch.Tensor | None:
    """Normalize the optional I2V last-frame condition for batching."""
    if value is None:
        return None

    if isinstance(value, list):
        if not value:
            return None
        if len(value) != 1:
            raise ValueError("I2V accepts at most one last_image.")
        value = value[0]

    if isinstance(value, str):
        value = PIL.Image.open(value).convert("RGB")

    if not isinstance(value, (PIL.Image.Image, torch.Tensor)):
        raise TypeError(
            f"Unsupported last_image format {value.__class__}. "
            "Expected a file path, PIL.Image.Image, torch.Tensor, or None."
        )

    return value


def get_wan22_i2v_pre_process_func(
    od_config: OmniDiffusionConfig,
):
    """Pre-process function for I2V: load and resize input image."""

    def pre_process_func(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        prompt = request.prompt
        multi_modal_data = prompt.get("multi_modal_data", {}) if not isinstance(prompt, str) else None
        raw_image = multi_modal_data.get("image", None) if multi_modal_data is not None else None
        if isinstance(prompt, str):
            prompt = OmniTextPrompt(prompt=prompt)
        if "additional_information" not in prompt:
            prompt["additional_information"] = {}

        if raw_image is None:
            raise ValueError(
                """No image is provided. This model requires an image to run.""",
                """Please correctly set `"multi_modal_data": {"image": <an image object or file path>, …}`""",
            )
        if not isinstance(raw_image, (str, PIL.Image.Image)):
            raise TypeError(
                f"""Unsupported image format {raw_image.__class__}.""",
                """Please correctly set `"multi_modal_data": {"image": <an image object or file path>, …}`""",
            )
        image = PIL.Image.open(raw_image).convert("RGB") if isinstance(raw_image, str) else raw_image
        last_image = _normalize_i2v_last_image(multi_modal_data.get("last_image"))  # type: ignore[union-attr]
        prompt["multi_modal_data"]["last_image"] = last_image  # type: ignore[index]
        request.batch_compatibility_key = ("wan22_i2v_last_image", last_image is not None)

        # Calculate dimensions based on aspect ratio if not provided
        if request.sampling_params.height is None or request.sampling_params.width is None:
            # Default max area for 480P
            max_area = 480 * 832
            aspect_ratio = image.height / image.width

            # Calculate dimensions maintaining aspect ratio
            mod_value = 16  # Must be divisible by 16
            height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
            width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value

            if request.sampling_params.height is None:
                request.sampling_params.height = height
            if request.sampling_params.width is None:
                request.sampling_params.width = width

        # Resize image to target dimensions
        image = image.resize(
            (request.sampling_params.width, request.sampling_params.height),  # type: ignore # Above has ensured that width & height are not None
            PIL.Image.Resampling.LANCZOS,
        )
        prompt["multi_modal_data"]["image"] = image  # type: ignore # key existence already checked above

        request.prompt = prompt
        return request

    return pre_process_func


class Wan22I2VPipeline(
    nn.Module,
    SupportImageInput,
    PipelineParallelMixin,
    CFGParallelMixin,
    ProgressBarMixin,
    DiffusionPipelineProfilerMixin,
    DenoiseProgressMixin,
    SupportsComponentDiscovery,
    WanLoraLoaderMixin,
):
    """
    Wan2.2 Image-to-Video Pipeline.

    Supports both Wan2.1-style I2V (with CLIP image embeddings) and
    Wan2.2-style I2V (with expand_timesteps for TI2V-5B).
    """

    # Both CFG branches share latents, timestep and the active expert; UMT5
    # prompts are zero-padded back to max_sequence_length.
    supports_cfg_batching = True
    supports_request_batch = True
    _dit_modules: ClassVar[list[str]] = ["transformer", "transformer_2"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder", "image_encoder"]
    _vae_modules: ClassVar[list[str]] = ["vae"]
    # Step count forward() uses when the request leaves it unset. The model runner
    # reads it to size the cache backend's context before forward() starts.
    default_num_inference_steps: ClassVar[int] = 40
    _offload_plan = _WAN_TEXT_ENCODER_OFFLOAD_PLAN

    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
    ):
        super().__init__()
        self.od_config = od_config

        self.device = get_local_device()
        dtype = getattr(od_config, "dtype", torch.bfloat16)

        model = od_config.model
        local_files_only = os.path.exists(model)

        # Set up weights sources for transformer(s)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=od_config.model,
                subfolder="transformer",
                revision=None,
                prefix="transformer.",
                fall_back_to_pt=True,
            ),
        ]

        # Load model_index.json to detect available components
        try:
            model_index = _load_json(model, "model_index.json", local_files_only)
        except Exception:
            model_index = {}

        # Check if this is a two-stage model (MoE with transformer_2)
        self.has_transformer_2 = "transformer_2" in model_index

        if self.has_transformer_2:
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=od_config.model,
                    subfolder="transformer_2",
                    revision=None,
                    prefix="transformer_2.",
                    fall_back_to_pt=True,
                )
            )

        # Image encoder (CLIP) - optional, for Wan2.1-style I2V
        self.has_image_encoder = "image_encoder" in model_index and model_index["image_encoder"][0] is not None

        # See ``hub_prefetch.py`` for the transformers v5 subfolder race. The
        # prefetch MUST run before any ``from_pretrained`` below - previously
        # the tokenizer / text_encoder were loaded ahead of this call, so they
        # never benefited from the prefetch and could hit the half-written
        # cache directly.
        subfolders = ["tokenizer", "text_encoder", "vae"]
        if self.has_image_encoder:
            subfolders.extend(["image_processor", "image_encoder"])
        prefetch_subfolders(model, subfolders, local_files_only=local_files_only)

        # Text encoder
        self.tokenizer = from_pretrained_with_prefetch(
            AutoTokenizer.from_pretrained,
            model,
            subfolder="tokenizer",
            prefetch_list=subfolders,
            local_files_only=local_files_only,
        )
        self.text_encoder = from_pretrained_with_prefetch(
            UMT5EncoderModel.from_pretrained,
            model,
            subfolder="text_encoder",
            prefetch_list=subfolders,
            local_files_only=local_files_only,
            torch_dtype=dtype,
        ).to(self.device)

        if self.has_image_encoder:
            self.image_processor = from_pretrained_with_prefetch(
                CLIPImageProcessor.from_pretrained,
                model,
                subfolder="image_processor",
                prefetch_list=subfolders,
                local_files_only=local_files_only,
            )
            self.image_encoder = from_pretrained_with_prefetch(
                CLIPVisionModel.from_pretrained,
                model,
                subfolder="image_encoder",
                prefetch_list=subfolders,
                local_files_only=local_files_only,
                torch_dtype=dtype,
            ).to(self.device)
        else:
            self.image_processor = None
            self.image_encoder = None

        # VAE
        self.vae = from_pretrained_with_prefetch(
            DistributedAutoencoderKLWan.from_pretrained,
            model,
            subfolder="vae",
            prefetch_list=subfolders,
            local_files_only=local_files_only,
            torch_dtype=dtype,
        ).to(self.device)

        # Transformers (weights loaded via load_weights)
        # Load config from model directory or HF Hub to get correct in_channels for I2V models
        transformer_config = load_transformer_config(model, "transformer", local_files_only)
        self.transformer = self._create_transformer(transformer_config, component="transformer")
        if self.has_transformer_2:
            transformer_2_config = load_transformer_config(model, "transformer_2", local_files_only)
            self.transformer_2 = self._create_transformer(transformer_2_config, component="transformer_2")
        else:
            self.transformer_2 = None

        self._sample_solver = "unipc"
        self._flow_shift = od_config.flow_shift if od_config.flow_shift is not None else 5.0
        self.scheduler = build_wan_scheduler(self._sample_solver, self._flow_shift)

        # VAE scale factors
        self.vae_scale_factor_temporal = self.vae.config.scale_factor_temporal if hasattr(self.vae, "config") else 4
        self.vae_scale_factor_spatial = self.vae.config.scale_factor_spatial if hasattr(self.vae, "config") else 8

        # MoE boundary ratio for two-stage denoising
        self.boundary_ratio = od_config.boundary_ratio

        # Whether to use expand_timesteps mode (for TI2V-5B style)
        self.expand_timesteps = getattr(od_config, "expand_timesteps", False)

        self._guidance_scale = None
        self._guidance_scale_2 = None
        self._num_timesteps = None
        self._current_timestep = None
        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=self.od_config.enable_diffusion_pipeline_profiler
        )

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale is not None and self._guidance_scale > 1.0

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    def supports_cached_step_resume(self, req: OmniDiffusionRequest) -> bool:
        # UniPC requires its multistep history. A recorded latent alone can
        # resume the deterministic Euler loop.
        return (
            type(self).forward is Wan22I2VPipeline.forward
            and type(self).diffuse is Wan22I2VPipeline.diffuse
            and resolve_wan_sample_solver(req) == "euler"
        )

    def diffuse(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None,
        image_embeds: torch.Tensor | None,
        guidance_low: float,
        guidance_high: float,
        boundary_timestep: float | None,
        dtype: torch.dtype,
        attention_kwargs: dict[str, Any],
        condition: torch.Tensor,
        first_frame_mask: torch.Tensor,
        resume_from_step: int = 0,
        resume_latents: torch.Tensor | None = None,
    ) -> torch.Tensor | AsyncLatents:
        if attention_kwargs is None:
            attention_kwargs = {}

        # Inter-request cache: seed latents from cache when resuming.
        if resume_from_step > 0 and resume_latents is not None:
            latents = resume_latents.to(device=latents.device, dtype=latents.dtype)
            self.scheduler._step_index = resume_from_step
            self.scheduler.set_begin_index(resume_from_step)
        # Tell the step-recorder hook (if any) to skip the cached steps.
        _recorder = getattr(self, "_step_latents_recorder", None)
        if _recorder is not None:
            _recorder.resume_from_step = resume_from_step

        # Checks a bound attention schedule against the actual sequence and returns its length; None
        # without a schedule, so unscheduled runs publish no total.
        total_steps = begin_scheduled_denoise(len(timesteps))
        with self.progress_bar(total=len(timesteps)) as pbar, clear_scheduled_denoise_step_on_exit(total_steps):
            for step_idx, t in enumerate(timesteps):
                self._current_timestep = t

                # Step hooks: callbacks may skip this step (e.g. resume).
                if not self.on_diffuse_step_begin(step_idx, t):
                    pbar.update()
                    continue

                # Select model and guidance scale based on timestep
                current_model = self.transformer
                current_guidance_scale = guidance_low
                if boundary_timestep is not None and t < boundary_timestep and self.transformer_2 is not None:
                    current_model = self.transformer_2
                    current_guidance_scale = guidance_high

                self.record_denoise_step(step_idx, t, total_steps=total_steps)

                # Prepare latent input
                if self.expand_timesteps:
                    # TI2V-5B style: blend condition with latents using mask
                    latent_model_input = (1 - first_frame_mask) * condition + first_frame_mask * latents
                    latent_model_input = latent_model_input.to(dtype)

                    # Expand timesteps for each patch
                    temp_ts = (first_frame_mask[0][0][:, ::2, ::2] * t).flatten()
                    timestep = temp_ts.unsqueeze(0).expand(latents.shape[0], -1)
                else:
                    # Wan2.1 style: concatenate condition with latents
                    latent_model_input = torch.cat([latents, condition], dim=1).to(dtype)
                    timestep = t.expand(latents.shape[0])

                do_true_cfg = current_guidance_scale > 1.0 and negative_prompt_embeds is not None
                # Prepare kwargs for positive and negative predictions
                positive_kwargs = {
                    "hidden_states": latent_model_input,
                    "timestep": timestep,
                    "encoder_hidden_states": prompt_embeds,
                    "encoder_hidden_states_image": image_embeds,
                    "attention_kwargs": attention_kwargs,
                    "return_dict": False,
                    "current_model": current_model,
                }
                if do_true_cfg:
                    negative_kwargs = {
                        "hidden_states": latent_model_input,
                        "timestep": timestep,
                        "encoder_hidden_states": negative_prompt_embeds,
                        "encoder_hidden_states_image": image_embeds,
                        "attention_kwargs": attention_kwargs,
                        "return_dict": False,
                        "current_model": current_model,
                    }
                else:
                    negative_kwargs = None

                # Predict noise with automatic CFG parallel handling
                noise_pred = self.predict_noise_maybe_with_cfg(
                    do_true_cfg=do_true_cfg,
                    true_cfg_scale=current_guidance_scale,
                    positive_kwargs=positive_kwargs,
                    negative_kwargs=negative_kwargs,
                    cfg_normalize=False,
                )

                # Compute the previous noisy sample x_t -> x_t-1 with automatic CFG sync
                latents = self.scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg)
                self.on_diffuse_step_end(step_idx, t, latents)
                pbar.update()

        return latents

    def encode_image(
        self,
        image: PIL.Image.Image | list[PIL.Image.Image],
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Encode image using CLIP image encoder."""
        device = device or self.device
        if self.image_encoder is None:
            raise ValueError("Image encoder not available for this model.")

        pixel_values = self.image_processor(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device=device, dtype=self.image_encoder.dtype)
        image_embeds = self.image_encoder(pixel_values, output_hidden_states=True)
        return image_embeds.hidden_states[-2]

    def _create_transformer(self, config: dict, component: str = "transformer") -> WanTransformer3DModel:
        """Create a transformer from a config dict. Respects od_config.quantization_config."""
        quant_config = getattr(self.od_config, "quantization_config", None)
        # Startup metadata describes the first expert, not a user policy for both.
        if getattr(self.od_config, "quantization_config_is_auto_detected", False):
            quant_config = None
        return create_transformer_from_config(config, quant_config=quant_config, component=component)

    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        sampling_params_list = req.sampling_params_list
        common = sampling_params_list[0]
        prompt_texts = [prompt if isinstance(prompt, str) else (prompt.get("prompt") or "") for prompt in req.prompts]
        negative_prompts = [
            None if isinstance(prompt, str) else prompt.get("negative_prompt") for prompt in req.prompts
        ]
        prompt_fields = DiffusionRequestBatch.collate_prompt_field_map(
            req.prompts,
            {
                "prompt_embeds": None,
                "negative_prompt_embeds": None,
            },
        )
        prompt_embeds = prompt_fields["prompt_embeds"]
        negative_prompt_embeds = prompt_fields["negative_prompt_embeds"]
        image_embeds: torch.Tensor | None = None
        prompt: list[str] | None = prompt_texts if prompt_embeds is None else None
        negative_prompt: list[str] | None = None
        if negative_prompt_embeds is None and any(value is not None for value in negative_prompts):
            negative_prompt = [value or "" for value in negative_prompts]
        if prompt is not None and not all(prompt):
            raise ValueError("Prompt is required for Wan2.2 I2V generation when prompt_embeds are not provided.")

        images: list[PIL.Image.Image | torch.Tensor] = []
        last_images: list[PIL.Image.Image | torch.Tensor | None] = []
        for request_prompt in req.prompts:
            multi_modal_data = request_prompt.get("multi_modal_data", {}) if not isinstance(request_prompt, str) else {}
            raw_image = multi_modal_data.get("image")
            if raw_image is None:
                raise ValueError("Image is required for I2V generation.")
            if isinstance(raw_image, list):
                if len(raw_image) > 1:
                    logger.warning("Received multiple images for one I2V request; using only the first image.")
                raw_image = raw_image[0]
            if isinstance(raw_image, str):
                raw_image = PIL.Image.open(raw_image).convert("RGB")
            images.append(cast(PIL.Image.Image | torch.Tensor, raw_image))

            last_image = multi_modal_data.get("last_image")
            if isinstance(last_image, str):
                last_image = PIL.Image.open(last_image).convert("RGB")
            last_images.append(cast(PIL.Image.Image | torch.Tensor | None, last_image))
        if any(image is not None for image in last_images) and not all(image is not None for image in last_images):
            raise ValueError("Cannot batch I2V requests with a mix of provided and missing last_image conditions.")

        height = common.height or 480
        width = common.width or 832
        num_frames = common.num_frames or 81
        num_steps = (
            self.default_num_inference_steps if common.num_inference_steps is None else common.num_inference_steps
        )

        output_type = common.output_type or "np"
        preencode_mp4 = resolve_wan_preencode_mp4(common, output_type=output_type)
        preencode_batch_frames = resolve_wan_preencode_batch_frames(common) if preencode_mp4 else 17
        num_outputs_per_prompt = common.num_outputs_per_prompt or 1
        attention_kwargs: dict | None = None

        guidance_low, guidance_high = resolve_wan_guidance_scales(common, default_guidance_scale=5.0)

        self._guidance_scale = guidance_low
        self._guidance_scale_2 = guidance_high

        boundary_ratio = resolve_wan_boundary_ratio(self.boundary_ratio, common, warn_context="I2V")

        # Validate inputs
        self.check_inputs(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=images,
            height=height,
            width=width,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            image_embeds=image_embeds,
            guidance_scale_2=guidance_high if boundary_ratio is not None else None,
            boundary_ratio=boundary_ratio,
        )

        # Adjust num_frames to be compatible with VAE temporal scaling
        if num_frames % self.vae_scale_factor_temporal != 1:
            num_frames = num_frames // self.vae_scale_factor_temporal * self.vae_scale_factor_temporal + 1
        num_frames = max(num_frames, 1)

        device = self.device
        dtype = self.transformer.dtype

        generator = req.collate_request_generators(num_outputs_per_prompt, None)
        request_latents = req.collate_request_tensors("latents", None)

        if DEBUG_PERF:
            # Sync GPU before timing to ensure accurate measurements
            current_omni_platform.synchronize()
            _t_pipeline_start = time.perf_counter()
            _t_text_enc_start = _t_pipeline_start

        do_classifier_free_guidance = guidance_low > 1.0 or guidance_high > 1.0
        if prompt_embeds is None:
            prompt_embeds, negative_prompt_embeds = self.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=do_classifier_free_guidance,
                num_videos_per_prompt=num_outputs_per_prompt,
                max_sequence_length=common.max_sequence_length or 512,
                device=device,
                dtype=dtype,
            )
        else:
            prompt_embeds = prompt_embeds.to(device=device, dtype=dtype)
            prompt_embeds = prompt_embeds.repeat_interleave(num_outputs_per_prompt, dim=0)
            if negative_prompt_embeds is not None:
                negative_prompt_embeds = negative_prompt_embeds.to(device=device, dtype=dtype)
                negative_prompt_embeds = negative_prompt_embeds.repeat_interleave(num_outputs_per_prompt, dim=0)
            elif do_classifier_free_guidance:
                _, negative_prompt_embeds = self.encode_prompt(
                    prompt=[""] * req.num_reqs,
                    negative_prompt=negative_prompt,
                    do_classifier_free_guidance=True,
                    num_videos_per_prompt=num_outputs_per_prompt,
                    max_sequence_length=common.max_sequence_length or 512,
                    device=device,
                    dtype=dtype,
                )

        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_text_enc_ms = (time.perf_counter() - _t_text_enc_start) * 1000

        batch_size = prompt_embeds.shape[0]

        if DEBUG_PERF:
            _t_img_enc_start = time.perf_counter()
        if self.has_image_encoder and self.transformer.config.image_dim is not None:
            if all(last_image is None for last_image in last_images):
                image_embeds = self.encode_image(images, device)
                image_embeds = image_embeds.repeat_interleave(num_outputs_per_prompt, dim=0)
            else:
                image_pairs = []
                for first_image, last_image in zip(images, last_images):
                    assert last_image is not None
                    image_pairs.extend([first_image, last_image])
                image_embeds = self.encode_image(image_pairs, device)
                image_embeds = image_embeds.view(req.num_reqs, 2, *image_embeds.shape[1:])
                image_embeds = image_embeds.repeat_interleave(num_outputs_per_prompt, dim=0)
                image_embeds = image_embeds.flatten(0, 1)
            image_embeds = image_embeds.to(dtype)
        else:
            image_embeds = None

        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_img_enc_ms = (time.perf_counter() - _t_img_enc_start) * 1000

        first_request = req.requests[0]
        sample_solver = resolve_wan_sample_solver(first_request)
        flow_shift = resolve_wan_flow_shift(first_request, self.od_config)
        if sample_solver != self._sample_solver or abs(flow_shift - self._flow_shift) > 1e-6:
            self.scheduler = build_wan_scheduler(sample_solver, flow_shift)
            self._sample_solver = sample_solver
            self._flow_shift = flow_shift

        # Timesteps
        if sample_solver == "unipc":
            self.scheduler.set_timesteps(num_steps, device=device, shift=flow_shift)
        else:
            self.scheduler.set_timesteps(num_steps, device=device)
            flow_shift = self._flow_shift
        timesteps = self.scheduler.timesteps
        self._num_timesteps = len(timesteps)
        # Bound sigma windows read these sigmas at every step; reject unusable ones before the first forward.
        check_scheduler_sigmas(self.scheduler.sigmas)

        boundary_timestep = None
        if boundary_ratio is not None:
            boundary_timestep = boundary_ratio * self.scheduler.config.num_train_timesteps
        refresh_cache_for_denoise_schedule(self, timesteps, boundary_timestep)

        # Prepare latents (use out_channels=16 for VAE latent, not in_channels=36)
        num_channels_latents = self.transformer.config.out_channels

        if DEBUG_PERF:
            _t_latent_prep_start = time.perf_counter()
        from diffusers.video_processor import VideoProcessor

        video_processor = VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)

        image_tensors = []
        for image in images:
            if isinstance(image, PIL.Image.Image):
                image = TF.to_tensor(image).to(device)
                image_tensor = video_processor.preprocess(image, height=height, width=width)
            else:
                image_tensor = image.unsqueeze(0) if image.ndim == 3 else image
            image_tensors.append(image_tensor.to(device=device, dtype=torch.float32))
        image_tensor = DiffusionRequestBatch.collate_tensors(image_tensors, "image condition", None)
        assert image_tensor is not None
        image_tensor = image_tensor.repeat_interleave(num_outputs_per_prompt, dim=0)

        last_image_tensor = None
        if all(last_image is not None for last_image in last_images):
            last_image_tensors = []
            for last_image in last_images:
                assert last_image is not None
                if isinstance(last_image, PIL.Image.Image):
                    last_image = TF.to_tensor(last_image).to(device)
                    current_last_image = video_processor.preprocess(last_image, height=height, width=width)
                else:
                    current_last_image = last_image.unsqueeze(0) if last_image.ndim == 3 else last_image
                last_image_tensors.append(current_last_image.to(device=device, dtype=torch.float32))
            last_image_tensor = DiffusionRequestBatch.collate_tensors(
                last_image_tensors,
                "last image condition",
                None,
            )
            assert last_image_tensor is not None
            last_image_tensor = last_image_tensor.repeat_interleave(num_outputs_per_prompt, dim=0)

        latents, condition, first_frame_mask = self.prepare_latents(
            image=image_tensor,
            batch_size=batch_size,
            num_channels_latents=num_channels_latents,
            height=height,
            width=width,
            num_frames=num_frames,
            dtype=torch.float32,
            device=device,
            generator=generator,
            latents=request_latents,
            last_image=last_image_tensor,
        )

        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_latent_prep_ms = (time.perf_counter() - _t_latent_prep_start) * 1000

        if attention_kwargs is None:
            attention_kwargs = {}

        if DEBUG_PERF:
            _t_denoise_start = time.perf_counter()
        resume_from_step, resume_latents = req.collate_resume_state()
        if resume_from_step and not self.supports_cached_step_resume(req.requests[0]):
            resume_from_step, resume_latents = 0, None
        latents = self.diffuse(
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            image_embeds=image_embeds,
            guidance_low=guidance_low,
            guidance_high=guidance_high,
            boundary_timestep=boundary_timestep,
            dtype=dtype,
            attention_kwargs=attention_kwargs,
            condition=condition,
            first_frame_mask=first_frame_mask,
            resume_from_step=resume_from_step,
            resume_latents=resume_latents,
        )

        # Wan2.2 is prone to out of memory errors when predicting large videos
        # so we empty the cache here to avoid OOM before vae decoding.
        if current_omni_platform.is_available():
            current_omni_platform.empty_cache()
        self._current_timestep = None

        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_denoise_ms = (time.perf_counter() - _t_denoise_start) * 1000

        # For expand_timesteps mode, blend final latents with condition
        if self.expand_timesteps:
            latents = (1 - first_frame_mask) * condition + first_frame_mask * latents

        if DEBUG_PERF:
            _t_decode_start = time.perf_counter()

        if output_type == "latent":
            output = latents
        else:
            latents = latents.to(self.vae.dtype)
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latents.device, latents.dtype
            )
            latents = latents / latents_std + latents_mean
            if preencode_mp4:
                output = decode_to_mp4(
                    self.vae,
                    latents,
                    fps=resolve_wan_output_fps(common),
                    batch_frames=preencode_batch_frames,
                    video_codec_options=resolve_wan_video_codec_options(common),
                )
            else:
                output = self.vae.decode(latents, return_dict=False)[0]

        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_decode_ms = (time.perf_counter() - _t_decode_start) * 1000
            _t_pipeline_wall_ms = (time.perf_counter() - _t_pipeline_start) * 1000
            _t_stages_sum = _t_text_enc_ms + _t_img_enc_ms + _t_latent_prep_ms + _t_denoise_ms + _t_decode_ms

            if _is_rank_zero():
                logger.info(
                    "Pipeline stage timing summary: "
                    "TextEncoding=%.2f ms, ImageEncoding=%.2f ms, "
                    "LatentPreparation=%.2f ms, Denoising=%.2f ms (%d steps), "
                    "Decoding=%.2f ms, StagesSum=%.2f ms, PipelineWall=%.2f ms, "
                    "Unaccounted=%.2f ms",
                    _t_text_enc_ms,
                    _t_img_enc_ms,
                    _t_latent_prep_ms,
                    _t_denoise_ms,
                    len(timesteps),
                    _t_decode_ms,
                    _t_stages_sum,
                    _t_pipeline_wall_ms,
                    _t_pipeline_wall_ms - _t_stages_sum,
                )

        return split_diffusion_output_by_request(
            DiffusionOutput(
                output=output,
                stage_durations=self.stage_durations if hasattr(self, "stage_durations") else None,
                execution_facts={"flow_shift": flow_shift},
            ),
            req,
            num_outputs_per_prompt=num_outputs_per_prompt,
        )

    def predict_noise(
        self,
        current_model: nn.Module | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        """
        Forward pass through transformer to predict noise.

        Args:
            current_model: The transformer model to use (transformer or transformer_2)
            **kwargs: Arguments to pass to the transformer

        Returns:
            Predicted noise tensor or IntermediateTensors on non-last PP stages.
        """
        if current_model is None:
            current_model = self.transformer
        result = current_model(**kwargs)
        return result if isinstance(result, IntermediateTensors) else result[0]

    def encode_prompt(
        self,
        prompt: str | list[str],
        negative_prompt: str | list[str] | None = None,
        do_classifier_free_guidance: bool = True,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """Encode text prompts using T5 text encoder."""
        device = device or self.device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt_clean = [self._prompt_clean(p) for p in prompt]
        batch_size = len(prompt_clean)

        text_inputs = self.tokenizer(
            prompt_clean,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(ids.to(device), mask.to(device)).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0
        )

        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        negative_prompt_embeds = None
        if do_classifier_free_guidance:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
            neg_text_inputs = self.tokenizer(
                [self._prompt_clean(p) for p in negative_prompt],
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            ids_neg, mask_neg = neg_text_inputs.input_ids, neg_text_inputs.attention_mask
            seq_lens_neg = mask_neg.gt(0).sum(dim=1).long()
            negative_prompt_embeds = self.text_encoder(ids_neg.to(device), mask_neg.to(device)).last_hidden_state
            negative_prompt_embeds = negative_prompt_embeds.to(dtype=dtype, device=device)
            negative_prompt_embeds = [u[:v] for u, v in zip(negative_prompt_embeds, seq_lens_neg)]
            negative_prompt_embeds = torch.stack(
                [
                    torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
                    for u in negative_prompt_embeds
                ],
                dim=0,
            )
            negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_videos_per_prompt, 1)
            negative_prompt_embeds = negative_prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        return prompt_embeds, negative_prompt_embeds

    @staticmethod
    def _prompt_clean(text: str) -> str:
        return " ".join(text.strip().split())

    def prepare_latents(
        self,
        image: torch.Tensor,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        num_frames: int,
        dtype: torch.dtype | None,
        device: torch.device | None,
        generator: torch.Generator | list[torch.Generator] | None,
        latents: torch.Tensor | None = None,
        last_image: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare latents for I2V generation.

        Returns:
            latents: Initial noise latents
            condition: Encoded image condition (concatenated with mask for non-expand mode)
            first_frame_mask: Mask for the first frame (1 for frames to denoise, 0 for condition)
        """
        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        latent_height = height // self.vae_scale_factor_spatial
        latent_width = width // self.vae_scale_factor_spatial

        shape = (batch_size, num_channels_latents, num_latent_frames, latent_height, latent_width)

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)

        # Prepare image condition
        image = image.unsqueeze(2)  # [batch, channels, 1, height, width]

        if self.expand_timesteps:
            # TI2V-5B style: only use first frame as condition
            video_condition = image
        elif last_image is None:
            # Pad with zeros for remaining frames
            video_condition = torch.cat(
                [image, image.new_zeros(image.shape[0], image.shape[1], num_frames - 1, height, width)], dim=2
            )
        else:
            # First and last frame conditioning
            last_image = last_image.unsqueeze(2)
            video_condition = torch.cat(
                [image, image.new_zeros(image.shape[0], image.shape[1], num_frames - 2, height, width), last_image],
                dim=2,
            )

        video_condition = video_condition.to(device=device, dtype=self.vae.dtype)

        # Encode through VAE
        latent_condition = retrieve_latents(self.vae.encode(video_condition), sample_mode="argmax")

        # Normalize latents
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latent_condition.device, latent_condition.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            latent_condition.device, latent_condition.dtype
        )
        latent_condition = (latent_condition - latents_mean) * latents_std
        latent_condition = latent_condition.to(dtype)

        if self.expand_timesteps:
            # TI2V-5B style: create mask where first frame is 0 (condition), rest is 1 (to denoise)
            first_frame_mask = torch.ones(
                batch_size, 1, num_latent_frames, latent_height, latent_width, dtype=dtype, device=device
            )
            first_frame_mask[:, :, 0] = 0
            return latents, latent_condition, first_frame_mask

        # Wan2.1 style: create mask and concatenate with condition
        mask_lat_size = torch.ones(
            batch_size, 1, num_frames, latent_height, latent_width, device=latent_condition.device
        )

        if last_image is None:
            mask_lat_size[:, :, 1:] = 0
        else:
            mask_lat_size[:, :, 1 : num_frames - 1] = 0

        first_frame_mask = mask_lat_size[:, :, 0:1]
        first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=2, repeats=self.vae_scale_factor_temporal)
        mask_lat_size = torch.concat([first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2)
        mask_lat_size = mask_lat_size.view(batch_size, -1, self.vae_scale_factor_temporal, latent_height, latent_width)
        mask_lat_size = mask_lat_size.transpose(1, 2)
        mask_lat_size = mask_lat_size.to(latent_condition.device)

        # Concatenate mask with condition for channel dimension
        condition = torch.concat([mask_lat_size, latent_condition], dim=1)

        # For non-expand mode, first_frame_mask is not used in the same way
        first_frame_mask = torch.ones(
            batch_size, 1, num_latent_frames, latent_height, latent_width, dtype=dtype, device=device
        )

        return latents, condition, first_frame_mask

    def check_inputs(
        self,
        prompt,
        negative_prompt,
        image,
        height,
        width,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        image_embeds=None,
        guidance_scale_2=None,
        boundary_ratio=None,
    ):
        if image is None and image_embeds is None:
            raise ValueError("Provide either `image` or `image_embeds`. Cannot leave both undefined.")

        if image is not None and image_embeds is not None:
            raise ValueError("Cannot forward both `image` and `image_embeds`. Please provide only one.")

        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 16 but are {height} and {width}.")

        if prompt is not None and prompt_embeds is not None:
            raise ValueError("Cannot forward both `prompt` and `prompt_embeds`. Please provide only one.")

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                "Cannot forward both `negative_prompt` and `negative_prompt_embeds`. Please provide only one."
            )

        if prompt is None and prompt_embeds is None:
            raise ValueError("Provide either `prompt` or `prompt_embeds`.")

        if boundary_ratio is None and guidance_scale_2 is not None:
            raise ValueError("`guidance_scale_2` is only supported when `boundary_ratio` is set.")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_wan_weights_with_optional_gate(self, weights)


# ---------------------------------------------------------------------------
# DMD2-distilled variant
# ---------------------------------------------------------------------------


class WanI2VDMD2Pipeline(DMD2PipelineMixin, Wan22I2VPipeline):
    """Wan 2.x I2V pipeline for FastGen DMD2-distilled models."""

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__(od_config=od_config, prefix=prefix)
        self.__init_dmd2__()
