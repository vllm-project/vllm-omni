# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan-Animate-2 end-to-end DiffusionEngine pipeline with driving-video KV cache."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np
import PIL.Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DPMSolverMultistepScheduler
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel, UMT5EncoderModel
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch, prefetch_subfolders
from vllm_omni.diffusion.models.interface import SupportImageInput, SupportsComponentDiscovery
from vllm_omni.diffusion.models.utils import _load_json
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import (
    _WAN_TEXT_ENCODER_OFFLOAD_PLAN,
    load_transformer_config,
    retrieve_latents,
)
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import (
    get_wan22_post_process_func as get_wan22_animate_post_process_func,  # noqa: F401
)
from vllm_omni.diffusion.models.wan2_2.wan2_2_animate_transformer import (
    _UNSET,
    WanAnimate2KVCache,
    WanAnimate2Transformer3DModel,
    _UnsetType,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest, resolve_video_num_frames
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

logger = init_logger(__name__)


def create_wan_animate2_transformer_from_config(config: dict[str, Any]) -> WanAnimate2Transformer3DModel:
    """Instantiate WanAnimate2Transformer3DModel from a Diffusers config.json dict."""
    kwargs: dict[str, Any] = {}
    key_map = {
        "patch_size": lambda v: tuple(v),
        "text_len": int,
        "in_dim": int,
        "dim": int,
        "ffn_dim": int,
        "freq_dim": int,
        "text_dim": int,
        "out_dim": int,
        "num_heads": int,
        "num_layers": int,
        "qk_norm": bool,
        "cross_attn_norm": bool,
        "eps": float,
        "use_img_emb": bool,
        "refer_offset_t": int,
        "refer_offset_h": int,
        "refer_offset_w": int,
        "refer_stride": int,
        "log_scale": float,
    }
    for key, cast in key_map.items():
        if key in config and config[key] is not None:
            kwargs[key] = cast(config[key])
    if "slg_layer_idx" in config:
        kwargs["slg_layer_idx"] = None if config["slg_layer_idx"] is None else int(config["slg_layer_idx"])
    return WanAnimate2Transformer3DModel(**kwargs)


def get_wan22_animate_pre_process_func(od_config: OmniDiffusionConfig):
    """Pre-process function for Wan-Animate-2: load reference image if passed as path."""

    def pre_process_func(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        prompt = request.prompt
        if isinstance(prompt, dict):
            mm = prompt.get("multi_modal_data")
            if isinstance(mm, dict) and isinstance(mm.get("image"), str):
                mm["image"] = PIL.Image.open(mm["image"]).convert("RGB")
        return request

    return pre_process_func


def _build_i2v_mask(
    lat_t: int,
    lat_h: int,
    lat_w: int,
    mask_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build 4-channel temporal mask matching official Wan-Animate-2 get_i2v_mask."""
    total_frames = (lat_t - 1) * 4 + 1
    msk = torch.zeros(1, total_frames, lat_h, lat_w, device=device, dtype=dtype)
    if mask_len > 0:
        msk[:, : min(mask_len, total_frames)] = 1
    msk = torch.cat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
    return msk.transpose(1, 2)  # [1, 4, lat_t, lat_h, lat_w]


def _image_to_tensor(image: PIL.Image.Image | torch.Tensor | np.ndarray, height: int, width: int) -> torch.Tensor:
    """Convert RGB reference image into [1, 3, 1, H, W] float32 tensor in [-1, 1]."""
    if isinstance(image, torch.Tensor):
        t = image.detach().float()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.ndim == 4:
            if t.shape[-1] == 3 and t.shape[1] != 3:
                t = t.permute(0, 3, 1, 2)
            t = F.interpolate(t, size=(height, width), mode="bicubic", align_corners=False)
            t = t.unsqueeze(2)
        elif t.ndim == 5:
            b, c, frames, _, _ = t.shape
            t = F.interpolate(
                t.permute(0, 2, 1, 3, 4).reshape(b * frames, c, t.shape[3], t.shape[4]),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            )
            t = t.view(b, frames, c, height, width).permute(0, 2, 1, 3, 4)
        if t.max() > 1.5:
            t = t / 127.5 - 1.0
        elif t.min() >= 0.0:
            t = t * 2.0 - 1.0
        return t.clamp(-1.0, 1.0)

    if isinstance(image, np.ndarray):
        image = PIL.Image.fromarray(image.astype(np.uint8)).convert("RGB")
    resized = image.convert("RGB").resize((width, height), PIL.Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)


def _video_to_tensor(
    video: torch.Tensor | list[PIL.Image.Image] | np.ndarray,
    num_frames: int,
    height: int,
    width: int,
) -> tuple[torch.Tensor, PIL.Image.Image]:
    """Convert driving video into ([1, 3, T, H, W] float32 in [-1, 1], first_frame_pil)."""
    if isinstance(video, torch.Tensor):
        t = video.detach().float()
        if t.ndim == 4:
            if t.shape[-1] == 3 and t.shape[1] != 3:
                t = t.permute(3, 0, 1, 2)
            t = t.unsqueeze(0)
        b, c, frames, _, _ = t.shape
        if frames >= num_frames:
            t = t[:, :, :num_frames]
        else:
            pad = t[:, :, -1:].repeat(1, 1, num_frames - frames, 1, 1)
            t = torch.cat([t, pad], dim=2)
        t = F.interpolate(
            t.permute(0, 2, 1, 3, 4).reshape(b * num_frames, c, t.shape[3], t.shape[4]),
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        )
        t = t.view(b, num_frames, c, height, width).permute(0, 2, 1, 3, 4)
        if t.max() > 1.5:
            t = t / 127.5 - 1.0
        elif t.min() >= 0.0:
            t = t * 2.0 - 1.0
        t = t.clamp(-1.0, 1.0)
        first_arr = ((t[0, :, 0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        return t, PIL.Image.fromarray(first_arr)

    if isinstance(video, np.ndarray):
        frames_list = [PIL.Image.fromarray(frame.astype(np.uint8)).convert("RGB") for frame in video]
    else:
        frames_list = [img.convert("RGB") for img in video]

    if not frames_list:
        raise ValueError("driving_video must contain at least one frame")
    if len(frames_list) >= num_frames:
        frames_list = frames_list[:num_frames]
    else:
        frames_list = frames_list + [frames_list[-1]] * (num_frames - len(frames_list))

    resized = [img.resize((width, height), PIL.Image.Resampling.BICUBIC) for img in frames_list]
    arr = np.stack([np.asarray(img, dtype=np.float32) for img in resized], axis=0) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, T, H, W]
    return tensor, resized[0]


class Wan22AnimatePipeline(nn.Module, SupportImageInput, SupportsComponentDiscovery):
    """End-to-end Wan-Animate-2 pipeline aligned with vLLM-Omni DiffusionEngine.

    Supports both Base (CFG + SLG) and 10-step Distillation checkpoints, using
    vLLM-Omni's built-in LayerwiseOffloadBackend for block-wise CPU offload.
    """

    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder", "image_encoder"]
    _vae_modules: ClassVar[list[str]] = ["vae"]
    default_num_inference_steps: ClassVar[int] = 20
    _offload_plan = _WAN_TEXT_ENCODER_OFFLOAD_PLAN

    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.od_config = od_config
        self.prefix = prefix
        self.device = get_local_device()
        self.dtype = getattr(od_config, "dtype", torch.bfloat16)

        model = od_config.model
        local_files_only = os.path.exists(model)

        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=od_config.model,
                subfolder="transformer",
                revision=None,
                prefix="transformer.",
                fall_back_to_pt=True,
            ),
        ]

        try:
            model_index = _load_json(model, "model_index.json", local_files_only)
        except Exception:
            model_index = {}

        self.has_image_encoder = "image_encoder" in model_index and model_index["image_encoder"][0] is not None
        subfolders = ["tokenizer", "text_encoder", "vae", "scheduler"]
        if self.has_image_encoder:
            subfolders.extend(["image_processor", "image_encoder"])
        prefetch_subfolders(model, subfolders, local_files_only=local_files_only)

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
            torch_dtype=self.dtype,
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
                torch_dtype=self.dtype,
            ).to(self.device)
        else:
            self.image_processor = None
            self.image_encoder = None

        self.vae = from_pretrained_with_prefetch(
            DistributedAutoencoderKLWan.from_pretrained,
            model,
            subfolder="vae",
            prefetch_list=subfolders,
            local_files_only=local_files_only,
            torch_dtype=self.dtype,
        ).to(self.device)

        transformer_config = load_transformer_config(model, "transformer", local_files_only)
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)
        try:
            self.transformer = create_wan_animate2_transformer_from_config(transformer_config)
        finally:
            torch.set_default_dtype(prev_dtype)

        self._flow_shift = od_config.flow_shift if od_config.flow_shift is not None else 5.0
        try:
            self.scheduler = from_pretrained_with_prefetch(
                DPMSolverMultistepScheduler.from_pretrained,
                model,
                subfolder="scheduler",
                prefetch_list=subfolders,
                local_files_only=local_files_only,
            )
        except Exception:
            self.scheduler = DPMSolverMultistepScheduler(
                num_train_timesteps=1000,
                flow_shift=self._flow_shift,
                use_flow_sigmas=True,
                prediction_type="flow_prediction",
                algorithm_type="dpmsolver++",
                solver_order=2,
            )

        self.vae_scale_factor_temporal = self.vae.config.scale_factor_temporal if hasattr(self.vae, "config") else 4
        self.vae_scale_factor_spatial = self.vae.config.scale_factor_spatial if hasattr(self.vae, "config") else 8
        self.cache_post_rope_k = True
        self.reuse_workspace = True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stripped = ((name.removeprefix("transformer."), tensor) for name, tensor in weights)
        return {f"transformer.{name}" for name in self.transformer.load_weights(stripped)}

    def encode_prompt(
        self,
        prompt: str | list[str],
        max_sequence_length: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        device = device or self.device
        dtype = dtype or self.text_encoder.dtype
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        text_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = text_inputs.input_ids.to(device)
        mask = text_inputs.attention_mask.to(device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        prompt_embeds = self.text_encoder(input_ids, mask).last_hidden_state.to(dtype=dtype, device=device)
        trimmed = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        padded = [
            torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
            if u.size(0) < max_sequence_length
            else u[:max_sequence_length]
            for u in trimmed
        ]
        return torch.stack(padded, dim=0)

    def encode_image(
        self,
        image: PIL.Image.Image,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        if self.image_encoder is None or self.image_processor is None:
            return None
        device = device or self.device
        dtype = dtype or self.image_encoder.dtype
        pixel_values = self.image_processor(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device=device, dtype=self.image_encoder.dtype)
        image_embeds = self.image_encoder(pixel_values, output_hidden_states=True)
        return image_embeds.hidden_states[-2].to(dtype=dtype, device=device)

    def _vae_norm_stats(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        z_dim = getattr(self.vae.config, "z_dim", 16)
        mean = torch.tensor(self.vae.config.latents_mean, device=device, dtype=dtype).view(1, z_dim, 1, 1, 1)
        std = torch.tensor(self.vae.config.latents_std, device=device, dtype=dtype).view(1, z_dim, 1, 1, 1)
        return mean, std

    def _encode_vae_latents(self, video: torch.Tensor) -> torch.Tensor:
        encoded = self.vae.encode(video.to(device=self.vae.device, dtype=self.vae.dtype))
        latents = retrieve_latents(encoded, sample_mode="argmax")
        mean, std = self._vae_norm_stats(latents.device, latents.dtype)
        return (latents - mean) / std

    def _decode_vae_latents(self, latents: torch.Tensor) -> torch.Tensor:
        # Drop prepended reference latent frame (index 0) before VAE decoding.
        video_latents = latents[:, :, 1:] if latents.size(2) > 1 else latents
        mean, std = self._vae_norm_stats(video_latents.device, video_latents.dtype)
        unnorm = (video_latents * std + mean).to(device=self.vae.device, dtype=self.vae.dtype)
        decoded = self.vae.decode(unnorm, return_dict=False)[0]
        return decoded

    @torch.no_grad()
    def denoise_latents(
        self,
        latents: torch.Tensor,
        y_cond: torch.Tensor,
        x_ref: torch.Tensor,
        context_cond: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        origin_len: int,
        origin_area: tuple[int, int],
        clip_fea: torch.Tensor | None = None,
        clip_fea_ref: torch.Tensor | None = None,
        context_ref: torch.Tensor | None = None,
        context_uncond: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        slg_layer_idx: int | None | _UnsetType = _UNSET,
        step_fn: Any = None,
    ) -> tuple[torch.Tensor, WanAnimate2KVCache]:
        """Run forward_ref once, then denoise over timesteps, clearing KV cache in finally."""
        device = latents.device
        dtype = latents.dtype
        pt, ph, pw = self.transformer.patch_size
        grid_sizes_gen = torch.tensor(
            [[latents.size(2) // pt, latents.size(3) // ph, latents.size(4) // pw]],
            dtype=torch.long,
        )
        do_cfg = guidance_scale > 1.0 and context_uncond is not None
        kv_cache = WanAnimate2KVCache()

        try:
            self.transformer.forward_ref(
                x_ref,
                grid_sizes_gen,
                kv_cache,
                context_ref if context_ref is not None else context_cond,
                timesteps[:1],
                clip_fea_ref=clip_fea_ref if clip_fea_ref is not None else clip_fea,
                cache_post_rope_k=self.cache_post_rope_k,
            )

            cur = latents
            for t in timesteps:
                t_batch = t.view(1).to(device=device)
                model_input = torch.cat([cur.to(dtype), y_cond.to(dtype)], dim=1)
                noise_pred = self.transformer.forward_gen(
                    model_input,
                    kv_cache,
                    context_cond,
                    t_batch,
                    origin_len=origin_len,
                    origin_area=origin_area,
                    clip_fea=clip_fea,
                    is_uncondition=False,
                    reuse_workspace=self.reuse_workspace,
                )
                if do_cfg:
                    noise_uncond = self.transformer.forward_gen(
                        model_input,
                        kv_cache,
                        context_uncond,
                        t_batch,
                        origin_len=origin_len,
                        origin_area=origin_area,
                        clip_fea=clip_fea,
                        is_uncondition=True,
                        reuse_workspace=self.reuse_workspace,
                        slg_layer_idx=slg_layer_idx,
                    )
                    noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)

                if step_fn is not None:
                    cur = step_fn(noise_pred, t, cur)
                else:
                    cur = self.scheduler.step(noise_pred.float(), t, cur.float(), return_dict=False)[0].to(dtype)
            return cur, kv_cache
        finally:
            kv_cache.clear()

    @torch.no_grad()
    def forward(
        self,
        req: DiffusionRequestBatch | OmniDiffusionRequest,
    ) -> list[DiffusionOutput] | DiffusionOutput:
        """Execute end-to-end Wan-Animate-2 generation for a DiffusionEngine request batch."""
        if isinstance(req, DiffusionRequestBatch):
            return [self._forward_single(r) for r in req.requests]
        return self._forward_single(req)

    def _forward_single(self, req: OmniDiffusionRequest) -> DiffusionOutput:
        """Execute end-to-end Wan-Animate-2 generation for one request."""
        prompt_item = req.prompt
        if isinstance(prompt_item, str):
            prompt = prompt_item
            negative_prompt = ""
            mm_data: dict[str, Any] = {}
        else:
            prompt = prompt_item.get("prompt", "") or ""
            negative_prompt = prompt_item.get("negative_prompt", "") or ""
            mm_data = prompt_item.get("multi_modal_data") or {}

        sp = req.sampling_params
        extra = sp.extra_args or {}
        is_dummy = OmniDiffusionRequest.is_dummy_run_request_id(req.request_id)
        height = sp.height or 480
        width = sp.width or 832
        num_frames = resolve_video_num_frames(
            sp.num_frames,
            default_num_frames=65,
            is_dummy_run=is_dummy,
        )
        num_inference_steps = sp.num_inference_steps or self.default_num_inference_steps
        guidance_scale = sp.guidance_scale if sp.guidance_scale is not None else 1.0
        flow_shift = extra.get("flow_shift", self._flow_shift)
        slg_layer_idx: int | None | _UnsetType = _UNSET
        if "slg_layer_idx" in extra:
            raw_slg = extra["slg_layer_idx"]
            slg_layer_idx = None if raw_slg is None else int(raw_slg)

        reference_image = mm_data.get("image") or extra.get("reference_image")
        driving_video = mm_data.get("video") or extra.get("driving_video")
        if reference_image is None:
            if is_dummy:
                reference_image = PIL.Image.new("RGB", (width, height), color=(0, 0, 0))
            else:
                raise ValueError("Wan22AnimatePipeline requires a reference image in multi_modal_data['image'].")
        if driving_video is None:
            if is_dummy:
                driving_video = [PIL.Image.new("RGB", (width, height), color=(0, 0, 0))] * num_frames
            else:
                raise ValueError(
                    "Wan22AnimatePipeline requires a driving video in "
                    "multi_modal_data['video'] or extra_args['driving_video']."
                )

        device = self.device
        dtype = self.dtype

        if isinstance(reference_image, str):
            reference_image = PIL.Image.open(reference_image).convert("RGB")
        ref_pixel = _image_to_tensor(reference_image, height=height, width=width)
        ref_pil = (
            reference_image
            if isinstance(reference_image, PIL.Image.Image)
            else PIL.Image.fromarray(
                ((ref_pixel[0, :, 0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            )
        )
        drv_pixel, drv_first_pil = _video_to_tensor(driving_video, num_frames=num_frames, height=height, width=width)

        # 1. Text & CLIP conditioning
        context_cond = self.encode_prompt(prompt, device=device, dtype=dtype)
        context_ref = (
            self.encode_prompt(extra["prompt_ref"], device=device, dtype=dtype)
            if extra.get("prompt_ref")
            else context_cond
        )
        context_uncond = (
            self.encode_prompt(negative_prompt, device=device, dtype=dtype) if guidance_scale > 1.0 else None
        )
        clip_fea = self.encode_image(ref_pil, device=device, dtype=dtype)
        clip_fea_ref = self.encode_image(drv_first_pil, device=device, dtype=dtype)

        # 2. VAE encode reference image, target zero-canvas, and driving video
        ref_latents = self._encode_vae_latents(ref_pixel).to(device=device, dtype=dtype)
        drv_latents = self._encode_vae_latents(drv_pixel).to(device=device, dtype=dtype)
        lat_t_ref = drv_latents.size(2)
        lat_h, lat_w = drv_latents.size(3), drv_latents.size(4)
        lat_t_gen = lat_t_ref + 1  # prepended reference frame

        mask_ref = _build_i2v_mask(1, lat_h, lat_w, mask_len=1, device=device, dtype=dtype)
        y_ref = torch.cat([mask_ref, ref_latents], dim=1)  # [1, 20, 1, lat_h, lat_w]

        zero_frames = torch.zeros(1, 3, num_frames, height, width, device=device, dtype=dtype)
        y_reft_lat = self._encode_vae_latents(zero_frames).to(device=device, dtype=dtype)
        mask_reft = _build_i2v_mask(lat_t_ref, lat_h, lat_w, mask_len=0, device=device, dtype=dtype)
        y_reft = torch.cat([mask_reft, y_reft_lat], dim=1)  # [1, 20, lat_t_ref, lat_h, lat_w]
        y_cond = torch.cat([y_ref, y_reft], dim=2)  # [1, 20, lat_t_gen, lat_h, lat_w]

        drv_mask = _build_i2v_mask(lat_t_ref, lat_h, lat_w, mask_len=num_frames, device=device, dtype=dtype)
        x_ref = torch.cat([drv_latents, drv_mask, drv_latents], dim=1)  # [1, 36, lat_t_ref, lat_h, lat_w]

        # 3. Scheduler & initial noise
        if hasattr(self.scheduler, "config") and hasattr(self.scheduler.config, "flow_shift"):
            self.scheduler.config.flow_shift = flow_shift
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        generator = torch.Generator(device="cpu")
        if sp.seed is not None and sp.seed >= 0:
            generator.manual_seed(int(sp.seed))
        latents = torch.randn(
            (1, self.transformer.out_dim, lat_t_gen, lat_h, lat_w),
            generator=generator,
            dtype=torch.float32,
        ).to(device=device, dtype=dtype)

        # 4. Denoise & decode
        denoised, _ = self.denoise_latents(
            latents,
            y_cond,
            x_ref,
            context_cond,
            timesteps,
            origin_len=num_frames,
            origin_area=(height, width),
            clip_fea=clip_fea,
            clip_fea_ref=clip_fea_ref,
            context_ref=context_ref,
            context_uncond=context_uncond,
            guidance_scale=guidance_scale,
            slg_layer_idx=slg_layer_idx,
        )
        video = self._decode_vae_latents(denoised)
        return DiffusionOutput(output=video)
