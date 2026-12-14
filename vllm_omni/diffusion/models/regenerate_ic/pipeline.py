# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serve Open-H3-Regenerate IC as a standalone source-video refiner."""

import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar

import torch

from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.utils.chunked_video import ChunkedVideoMP4Session
from vllm_omni.diffusion.utils.media_utils import normalize_preencode_batch_frames, normalize_video_codec_options
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_extras.regenerate_ic import (
    IC_MODEL_ID,
    IC_REVISION,
    resolve_ic_output_size,
)
from vllm_omni.platforms import current_omni_platform

from ..minimax_h3.latent_upscaler import MiniMaxH3LatentRefineSpec, MiniMaxH3LatentUpscaleTarget
from ..minimax_h3.packed_tokens import minimax_h3_unpack_audio_tokens, minimax_h3_unpatchify_video_tokens
from ..minimax_h3.pipeline_minimax_h3 import (
    MiniMaxH3EncoderConditioning,
    MiniMaxH3Pipeline,
    _broadcast_rank0_result,
    _dit_cpu_rank_world,
    _minimax_h3_execution_facts,
    _MiniMaxH3EncodedOutput,
    _resolve_minimax_h3_num_outputs,
    get_minimax_h3_post_process_func,
)
from . import windowed
from .adapter import (
    IC_HYPERFLOW_FILE,
    IC_LORA_FILE,
    IC_SHARP_FILE,
    IC_SILENCE_FILE,
    IC_UPSCALER_FILE,
    MiniMaxH3RegenerateICAdapter,
    ic_initial_noise,
    ic_shifted_sigmas,
)

IC_BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"

__all__ = ["RegenerateH3Pipeline", "get_minimax_h3_post_process_func"]


class RegenerateH3Pipeline(MiniMaxH3Pipeline):
    diffusion_lora_fixed_adapter: ClassVar[bool] = True
    default_num_inference_steps: ClassVar[int] = 3

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        if od_config.lora_path is not None or od_config.lora_scale != 1.0:
            raise ValueError("Regenerate IC bundles its three adapters; remove the startup LoRA override")
        root = Path(od_config.model)
        if not root.is_dir():
            if str(od_config.model).rstrip("/") != IC_MODEL_ID:
                raise ValueError(f"Expected {IC_MODEL_ID} or a local IC bundle")
            root = Path(
                download_weights_from_hf_specific(
                    model_name_or_path=IC_MODEL_ID,
                    cache_dir=None,
                    allow_patterns=[
                        "config.json",
                        IC_LORA_FILE,
                        IC_HYPERFLOW_FILE,
                        IC_SHARP_FILE,
                        IC_SILENCE_FILE,
                        IC_UPSCALER_FILE,
                        "lora/lora_config.json",
                        "LICENSE",
                        "NOTICE",
                    ],
                    revision=od_config.revision or IC_REVISION,
                    require_all=True,
                )
            )
        additional = od_config.additional_config or {}
        base = additional.get("regenerate_base_model_path")
        if base is None:
            base = download_weights_from_hf_specific(
                model_name_or_path="MiniMaxAI/MiniMax-H3",
                cache_dir=None,
                allow_patterns=["Ref2VA/**"],
                revision=IC_BASE_REVISION,
                require_all=True,
            )
        base = Path(base)
        if base.name != "Ref2VA":
            base = base / "Ref2VA"
        if not (base / "model_index.json").is_file():
            raise ValueError("IC needs the original native Ref2VA base")
        od_config.model = str(base)
        od_config.revision = None
        od_config.task_type = "ref2va"
        self._ic_bundle = root
        od_config.set_tf_model_config(
            TransformerConfig.from_dict(json.loads((base / "transformer/config.json").read_text()))
        )
        cache = od_config.cache_config
        cache = dict(cache) if isinstance(cache, dict) else asdict(cache)
        cache.update(cache.pop("_extra_params", {}))
        od_config.cache_config = {
            **cache,
            "minimax_h3_adaln_cache": False,
            "minimax_h3_adaln_offload": False,
        }
        super().__init__(od_config=od_config, prefix=prefix)
        if not self.load_text_encoder or not self.load_vae_encoder or self._refinement_adapter is None:
            raise ValueError("IC currently needs local text/vision and VAE encoding")

    @torch.no_grad()
    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        """Refine a whole draft as one MP4 without re-encoding the source soundtrack."""
        if len(request.prompts) != 1:
            raise OmniClientError("IC supports one request at a time")
        prompt = request.prompts[0]
        _, media = self._extract_prompt(prompt)
        source = media.get("source_video")
        if not isinstance(source, (str, Path)):
            raise OmniClientError("IC requires a local source_video")
        source = Path(source)
        check_request_cancellation()
        _, rank, world_size = _dit_cpu_rank_world()
        count = 0
        error = None
        if rank == 0:
            try:
                count = windowed.source_frame_count(source)
            except (OSError, ValueError) as exc:
                error = exc
        count = _broadcast_rank0_result(count, error)
        if count == windowed.WINDOW:
            return super().forward(request)
        sampling = copy.copy(request.sampling_params)
        if (
            world_size != 1
            or not self.load_vae_decoder
            or _resolve_minimax_h3_num_outputs(sampling.num_outputs_per_prompt) != 1
        ):
            raise OmniClientError("Windowed IC requires one GPU, local decoding and a single output")
        input_width, input_height = windowed.SOURCE_SIZE
        if (
            sampling.width not in (None, input_width)
            or sampling.height not in (None, input_height)
            or sampling.fps not in (None, windowed.FPS)
        ):
            raise OmniClientError("Windowed IC requires a 1344x768 input at 24 fps")
        extra = dict(sampling.extra_args or {})
        if (
            extra.get("preencode_mp4") is False
            or extra.get("video_encoder_backend", "pyav") != "pyav"
            or sampling.enable_frame_interpolation
        ):
            raise OmniClientError("Windowed IC requires preencoded PyAV MP4 output without frame interpolation")
        if any(extra.get(k) is not None for k in ("target", "duration_seconds", "start_time_seconds")):
            raise OmniClientError("Windowed IC follows the source timeline. Omit target and time overrides")
        frames = windowed.output_frames(count, sampling.num_frames, extra.pop("duration", None))
        sampling.num_frames = windowed.WINDOW
        sampling.width, sampling.height = windowed.SOURCE_SIZE
        sampling.extra_args = {**extra, "preencode_mp4": True}
        try:
            width, height = resolve_ic_output_size(extra)
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc
        starts = windowed.window_starts(frames)
        session = ChunkedVideoMP4Session(
            value_range=self.video_vae.chunk_value_range,
            fps=windowed.FPS,
            crop=(height, width),
            crop_top=(-height % 32) // 2,
            batch_frames=normalize_preencode_batch_frames(extra.get("preencode_batch_frames", 4)),
            video_codec_options=normalize_video_codec_options(extra.get("video_codec_options")),
        )
        joiner = windowed.WindowJoiner(frames, starts, session.push)
        try:
            for index, rgb in enumerate(windowed.source_windows(source, starts, frames)):
                chunk_prompt = {**prompt, "multi_modal_data": {**media, "source_video": rgb}}
                context = self._prepare_request_inputs(chunk_prompt, sampling)
                check_request_cancellation()
                joiner.begin(index, starts[index])
                self._refine_window(context, joiner)
                if joiner.pos != starts[index] + windowed.WINDOW:
                    raise RuntimeError("Incomplete IC decode window")
                del context
            check_request_cancellation()
            (video,) = session.finish()
            if session.frame_counts != [frames]:
                raise RuntimeError("IC output frame count differs from source")
        except BaseException:
            session.abort()
            raise
        finally:
            self._release_stage_cache()
        return DiffusionOutput(
            output=_MiniMaxH3EncodedOutput(
                video=windowed.copy_soundtrack(video, source, frames), frame_counts=[frames]
            ),
            post_process_func=get_minimax_h3_post_process_func(self.od_config),
            stage_durations=(self.stage_durations if hasattr(self, "_stage_durations") else {}),
            execution_facts=_minimax_h3_execution_facts(
                height,
                width,
                {"video_shift": self._refinement_adapter.video_shift, "audio_shift": self.default_audio_shift},
            ),
        )

    def _refine_window(self, context: dict[str, Any], joiner: windowed.WindowJoiner) -> None:
        video, audio = context["refine_source_latents"]
        upscaled = self._upscaled_latent(video, context["latent_upscale"])
        refined, _ = self._refined_latents(upscaled, audio, context=context, seed=context["seed"])
        check_request_cancellation()
        with self._file_backed_vaes(), self._component_on_device(self.video_vae.decoder_component):
            with current_omni_platform.create_autocast_context(
                device_type=self.device.type,
                dtype=self.video_vae.decode_dtype,
                enabled=self.video_vae.decode_dtype != torch.float32,
            ):
                self.video_vae.decode_with_chunks(refined, on_chunk=joiner)

    def _prepare_request_inputs(self, raw_prompt, sampling):
        sampling = copy.copy(sampling)
        extra = dict(sampling.extra_args or {})
        for key in ("continue_from", "continuation_prompts", "latent_cache_key", "keep_steps"):
            if extra.get(key) is not None:
                raise OmniClientError(f"IC does not support {key}")
        if extra.get("task", "ref2va") != "ref2va":
            raise OmniClientError("IC uses the Ref2VA task")
        if not isinstance(raw_prompt, dict):
            raise OmniClientError("IC needs a prompt with a source_video")
        media = dict(raw_prompt.get("multi_modal_data") or {})
        if media.get("source_video") is None:
            raise OmniClientError("IC needs source_video")
        if any(value is not None for key, value in media.items() if key != "source_video"):
            raise OmniClientError("IC accepts a scene prompt and one source_video")
        media["video"] = [media["source_video"]]
        try:
            output_size = resolve_ic_output_size(extra)
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc
        sampling.extra_args = {**extra, "task": "ref2va"}
        num_steps = self._refinement_adapter.check_request(sampling)
        conditioning, _ = self._prepare_local_conditioning(
            {**raw_prompt, "multi_modal_data": media}, sampling, refine_source_video=True
        )
        return self._prepare_refinement_inputs(conditioning, sampling, num_steps=num_steps, output_size=output_size)

    def _load_refinement_adapter(self, od_config):
        arch = self.transformer.arch
        adapter = MiniMaxH3RegenerateICAdapter.from_path(
            self._ic_bundle,
            head_dim=arch.attention_head_dim,
            num_blocks=arch.num_layers,
            num_refiner_blocks=arch.token_refiner_num_layers,
        )
        if adapter is None:
            raise ValueError("IC bundle is missing the released IC adapter")
        adapter.check_serving_contract(partition=self.partition, od_config=od_config)
        adapter.install(self.transformer)
        return adapter

    def _refinement_noise(self, *, visual_condition, init_latents, locked_audio_rows, num_steps, rows, audio_t, seed):
        if visual_condition is None or init_latents is None or locked_audio_rows is None:
            raise OmniClientError("IC needs a source video, refinement latents and fixed silence")
        anchor, video = ic_initial_noise(visual_condition, rows=rows, seed=seed, device=self.device)
        audio = torch.zeros(2 * audio_t, 32, device=self.device, dtype=torch.float32)
        return anchor, video, audio, ic_shifted_sigmas(num_steps)

    def _unpack_denoised_rows(self, branch, video_rows, audio_rows, **kwargs):
        return super()._unpack_denoised_rows(
            branch, video_rows.bfloat16().float(), audio_rows.bfloat16().float(), **kwargs
        )

    def _resolve_refinement_canvas(
        self,
        *,
        output_size: tuple[int, int],
        latent_h: int,
        latent_w: int,
    ) -> tuple[MiniMaxH3LatentUpscaleTarget | None, int]:
        width, height = output_size
        upscale = {"width": width, "height": height, "align": 32}
        target = self._resolve_latent_upscale({"latent_upscale": upscale}, latent_h=latent_h, latent_w=latent_w)
        canvas_w, canvas_h = (target.width, target.height) if target is not None else (latent_w * 16, latent_h * 16)
        if canvas_w != width or canvas_h < height:
            raise OmniClientError(f"IC could not prepare a canvas for output_size={width}x{height}.")
        return target, (canvas_h - height) // 2

    def _prepare_refinement_inputs(
        self,
        conditioning: MiniMaxH3EncoderConditioning,
        sampling: Any,
        *,
        num_steps: int,
        output_size: tuple[int, int],
    ) -> dict[str, Any]:
        """Prepare the encoded source and reference for one IC refine pass."""
        extra = sampling.extra_args or {}
        source = conditioning.video_edit_clean_rows
        if source is None or conditioning.video_edit_mask is None or bool(conditioning.video_edit_mask.any()):
            raise OmniClientError("Regenerate IC needs the draft as source_video and no video_noise_mask")
        if conditioning.audio_edit_mask is not None and bool(conditioning.audio_edit_mask.any()):
            raise OmniClientError("Regenerate IC does not take an audio_noise_mask")
        latent_t, latent_h, latent_w = conditioning.latent_t, conditioning.height // 16, conditioning.width // 16
        video_latent = minimax_h3_unpatchify_video_tokens(
            source.to(device=self.device, dtype=torch.float32),
            latent_shape=(latent_t, latent_h // 2, latent_w // 2, 24),
            patch_size=(1, 2, 2),
        )
        silence = self._refinement_adapter.silence_rows(
            num_frames=conditioning.num_frames, audio_t=conditioning.audio_t
        )
        audio_latent = minimax_h3_unpack_audio_tokens(silence, audio_t=2 * conditioning.audio_t, audio_channel=2)
        draft_audio = conditioning.audio_edit_clean_rows
        if draft_audio is not None:
            draft_audio = minimax_h3_unpack_audio_tokens(
                draft_audio.float(), audio_t=2 * conditioning.audio_t, audio_channel=2
            )
        target, crop_top = self._resolve_refinement_canvas(
            output_size=output_size, latent_h=latent_h, latent_w=latent_w
        )
        ic_blocks = [
            {"kind": "video", "latent_t": latent_t, "latent_h": latent_h, "latent_w": latent_w, "ref_audio_t": 0}
        ]
        self._validate_refine_token_budget(
            task=conditioning.task,
            target=target,
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
            audio_t=conditioning.audio_t,
            text_len=int(conditioning.hidden_states.shape[0]),
            keyframe_count=0,
            ref_blocks=ic_blocks,
        )
        quality_plan = self._quality_policy.resolve(
            quality=sampling.quality,
            num_inference_steps=num_steps,
            extra_args=extra,
        )
        if quality_plan.cache_dit is not None:
            raise OmniClientError("Regenerate IC requires uncached denoising; set quality=lossless")
        cache_backend = str(self.od_config.cache_backend or "none").lower()
        if cache_backend not in ("none", "cache_dit"):
            raise OmniClientError(f"Regenerate IC does not support --cache-backend {cache_backend}")
        self._cache_dit_runtime.prepare(None)
        self._prepare_adaln_adapter(sampling)
        return {
            "continuation": None,
            "control_rows": None,
            "control_context_scale": 1.0,
            "refine_source_latents": (video_latent, audio_latent),
            "crop_top": crop_top,
            "source_audio_latent": draft_audio.to(device=self.device) if draft_audio is not None else None,
            "task": conditioning.task,
            "latent_upscale": target,
            "latent_refine": MiniMaxH3LatentRefineSpec(strength=1.0),
            "keyframe_images": [],
            "height": conditioning.height,
            "width": conditioning.width,
            "num_frames": conditioning.num_frames,
            "latent_t": latent_t,
            "latent_h": latent_h,
            "latent_w": latent_w,
            "audio_t": conditioning.audio_t,
            "text_embeddings": conditioning.hidden_states.to(device=self.device, dtype=torch.bfloat16),
            "text_tags": conditioning.token_tags.to(device=self.device, dtype=torch.long),
            "visual_condition": source.to(device=self.device),
            "visual_condition_shape": (latent_t, latent_h, latent_w),
            "audio_condition": None,
            "ref_audio_t": None,
            "ref_blocks": ic_blocks,
            "visual_condition_shapes": [(latent_t, latent_h, latent_w)],
            "audio_condition_lengths": None,
            "locked_audio_rows": silence.to(device=self.device),
            "keyframe_frame_indices": None,
            "guide_blocks": None,
            "pad_seq_len": None,
            "seed": int(sampling.seed if sampling.seed is not None else 42),
            "sampler": "euler",
            "num_steps": num_steps,
            "video_shift": self._refinement_adapter.video_shift,
            "audio_shift": self.default_audio_shift,
            "base_schedule": self._refinement_adapter.schedule(num_steps).base_schedule,
            "num_outputs": _resolve_minimax_h3_num_outputs(sampling.num_outputs_per_prompt),
            "preencode_mp4": bool(extra.get("preencode_mp4", False)),
            "preencode_batch_frames": (
                normalize_preencode_batch_frames(extra.get("preencode_batch_frames", 17))
                if extra.get("preencode_mp4", False)
                else 17
            ),
            "video_codec_options": normalize_video_codec_options(
                extra.get("video_codec_options", {"preset": "ultrafast", "threads": "0"})
                if extra.get("preencode_mp4", False)
                else None
            ),
            "video_edit_clean_rows": None,
            "video_edit_mask_rows": None,
            "video_edit_restore_mask_rows": None,
            "audio_edit_clean_rows": None,
            "audio_edit_mask_rows": None,
            "audio_edit_restore_mask_rows": None,
        }
