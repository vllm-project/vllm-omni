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
from vllm_omni.diffusion.models.regenerate_ic.config import IC_MODEL_ID, IC_REVISION, resolve_ic_output_size
from vllm_omni.diffusion.utils.chunked_video import ChunkedVideoMP4Session
from vllm_omni.diffusion.utils.media_utils import normalize_preencode_batch_frames, normalize_video_codec_options
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_executor.models.minimax_h3.continuation_request import CONTINUE_FROM, CONTINUE_INTO
from vllm_omni.platforms import current_omni_platform

from ..minimax_h3 import pipeline_minimax_h3 as h3
from ..minimax_h3.pipeline_minimax_h3 import get_minimax_h3_post_process_func
from . import adapter as ic
from . import windowed

IC_BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"

__all__ = ["RegenerateH3Pipeline", "get_minimax_h3_post_process_func"]


class RegenerateH3Pipeline(h3.MiniMaxH3Pipeline):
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
                        ic.IC_LORA_FILE,
                        ic.IC_HYPERFLOW_FILE,
                        ic.IC_SHARP_FILE,
                        ic.IC_SILENCE_FILE,
                        ic.IC_UPSCALER_FILE,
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
        cache.update(minimax_h3_adaln_cache=False, minimax_h3_adaln_offload=False)
        od_config.cache_config = cache
        super().__init__(od_config=od_config, prefix=prefix)
        if not self.load_text_encoder or not self.load_vae_encoder or self._regenerate is None:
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
        _, rank, world_size = h3._dit_cpu_rank_world()
        count = 0
        error = None
        if rank == 0:
            try:
                count = windowed.source_frame_count(source)
            except (OSError, ValueError) as exc:
                error = exc
        count = h3._broadcast_rank0_result(count, error)
        if count == windowed.WINDOW:
            return super().forward(request)
        sampling = copy.copy(request.sampling_params)
        if (
            world_size != 1
            or not self.load_vae_decoder
            or h3._resolve_minimax_h3_num_outputs(sampling.num_outputs_per_prompt) != 1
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
        width, height = resolve_ic_output_size(extra)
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
        video = windowed.copy_soundtrack(video, source, frames)
        return DiffusionOutput(
            output=h3._MiniMaxH3EncodedOutput(video=video, frame_counts=[frames]),
            post_process_func=get_minimax_h3_post_process_func(self.od_config),
            stage_durations=(self.stage_durations if hasattr(self, "_stage_durations") else {}),
            execution_facts=h3._minimax_h3_execution_facts(
                height,
                width,
                {"video_shift": self._regenerate.video_shift, "audio_shift": self.default_audio_shift},
            ),
        )

    def _refine_window(self, context: dict[str, Any], joiner: windowed.WindowJoiner) -> None:
        video, audio = context["regenerate_source"]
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
        """Prepare ``raw_prompt``'s ``source_video`` as one Ref2VA refinement and return its denoise context.

        Raises:
            OmniClientError: ``sampling.extra_args`` sets ``continue_from``, ``continue_into``,
                ``continuation_prompts``, ``latent_cache_key`` or ``keep_steps``; the prompt is not one
                ``source_video`` with a scene prompt; or the request leaves IC's released Ref2VA refinement
                contract: the Ref2VA task, ``output_size`` instead of ``latent_upscale``, 124 frames at 24 fps,
                and the released sampler (no LoRA override, CFG 1, its own steps, sigmas, ``flow_shift``,
                ``sampler`` and refine pass).
        """
        sampling = copy.copy(sampling)
        extra = dict(sampling.extra_args or {})
        for key in (CONTINUE_FROM, CONTINUE_INTO, "continuation_prompts", "latent_cache_key", "keep_steps"):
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
        output_size = resolve_ic_output_size(extra)
        sampling.extra_args = {**extra, "task": "ref2va"}
        num_steps = self._regenerate.check_request(sampling)
        conditioning, _ = self._prepare_local_conditioning(
            {**raw_prompt, "multi_modal_data": media}, sampling, refine_source_video=True
        )
        return self._prepare_refinement_inputs(conditioning, sampling, num_steps=num_steps, output_size=output_size)

    def _load_refinement_adapter(self, od_config):
        arch = self.transformer.arch
        adapter = ic.MiniMaxH3RegenerateICAdapter.from_path(
            self._ic_bundle,
            head_dim=arch.attention_head_dim,
            num_blocks=arch.num_layers,
            num_refiner_blocks=arch.token_refiner_num_layers,
        )
        if adapter is None:
            raise ValueError("IC bundle is missing the released IC adapter")
        adapter.install(self.transformer)
        return adapter

    def _refinement_noise(self, *, visual_condition, init_latents, locked_audio_rows, num_steps, rows, audio_t, seed):
        if visual_condition is None or init_latents is None or locked_audio_rows is None:
            raise OmniClientError("IC needs a source video, refinement latents and fixed silence")
        anchor, video = ic.ic_initial_noise(visual_condition, rows=rows, seed=seed, device=self.device)
        audio = torch.zeros(2 * audio_t, 32, device=self.device, dtype=torch.float32)
        return anchor, video, audio, ic.ic_shifted_sigmas(num_steps)

    def _unpack_denoised_rows(self, branch, video_rows, audio_rows, **kwargs):
        return super()._unpack_denoised_rows(
            branch, video_rows.bfloat16().float(), audio_rows.bfloat16().float(), **kwargs
        )

    def _regenerate_silence_rows(self, num_frames: int, audio_t: int) -> torch.Tensor:
        return self._regenerate.silence_rows(num_frames=num_frames, audio_t=audio_t)
