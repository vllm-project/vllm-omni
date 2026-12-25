# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Realita V1.0 RefA2V: one reference image, a driving speech track and per-segment motion prompts
-> a talking video whose audio track is the driving speech, generated in causal 17-frame chunks.

The streaming plan, K/V cache, scheduler, VAE codecs and request schedule follow the official runtime
(OpenSenseNova/SenseNova-Realita@a1441c2); the text encoder and the DiT are the native MiniMax-H3 modules.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image
from torch import nn
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import SupportAudioInput, SupportImageInput
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.transformers_utils.repo_utils import hf_api

from .inputs import (
    FRAMES_PER_CHUNK,
    TAIL_FRAMES,
    audio_target_frames,
    build_segment_schedule,
    load_audio,
    prepare_reference_image,
)
from .kv_cache import KVCache
from .packing import (
    FPS,
    PIXEL_MEAN,
    PIXEL_STD,
    ImageReferenceGeometry,
    PackedSequence,
    audio_latent_num_frames,
    build_image_presentation,
    build_row_timesteps,
    patchify_video_latents,
    video_latent_num_frames,
)
from .policy import AttentionConfig
from .scheduler import H3Sigma, H3State, RenoiseScheduler
from .streaming import GLOBAL_KEY, REFERENCE_KEY, CacheKey, StreamingPlan, build_streaming_plan, chunk_key, prompt_key
from .transformer import RealitaTransformer
from .vae import CausalAudioEncoder, VAEHandler

TRANSFORMER_SUBFOLDER = "transformer_realita"
CHECKPOINT_PATTERNS = [
    "modular_model_index.json",
    f"{TRANSFORMER_SUBFOLDER}/*",
    "text_encoder/*",
    "tokenizer/*",
    "processor/*",
    "vae/*",
    "audio_vae/*",
]
AUDIO_SAMPLE_RATE = 32000
REFERENCE_NOISE_AUGMENTATION = 0.999
VIDEO_LATENT_CHANNELS = 24
AUDIO_LATENT_CHANNELS = 32
NUM_INFERENCE_STEPS = 4
VIDEO_FLOW_SHIFT = 5.0
AUDIO_FLOW_SHIFT = 3.0


def get_sensenova_realita_post_process_func(od_config: OmniDiffusionConfig) -> Callable[..., Any]:
    def post_process_func(output: Any) -> Any:
        """(video [1, 3, T, H, W] in [0, 1], waveform [S, 2], sample rate, fps) -> {video, audio, ...}."""
        if not (isinstance(output, tuple) and len(output) == 4):
            return output
        video, waveform, sample_rate, fps = output
        return {
            "video": video.permute(0, 2, 3, 4, 1).float().numpy(),
            "audio": waveform,
            "audio_sample_rate": sample_rate,
            "fps": fps,
        }

    return post_process_func


@dataclass
class PreparedInput:
    prompt_embeds: torch.Tensor
    tag_blocks: tuple[torch.Tensor, ...]
    geometry: torch.Tensor
    references: list[ImageReferenceGeometry]
    clean_reference_video: torch.Tensor
    segment_starts: tuple[int, ...]
    num_frames: int
    target_audio: torch.Tensor


class SenseNovaRealitaPipeline(nn.Module, SupportImageInput, SupportAudioInput):
    """Offline RefA2V: a reference image, driving speech and per-segment motion prompts to a talking video.

    The VAEs live in ``codecs`` rather than ``vae`` because the ROCm worker swaps the GroupNorm in
    ``pipeline.vae`` for AITER's, which the official reference-image encoding does not use.
    """

    support_image_input: ClassVar[bool] = True
    support_audio_input: ClassVar[bool] = True

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        super().__init__()
        parallel = od_config.parallel_config
        for name in ("tensor_parallel_size", "ulysses_degree", "ring_degree", "cfg_parallel_size"):
            if getattr(parallel, name) != 1:
                raise ValueError(f"SenseNova-Realita runs on one GPU; received {name}={getattr(parallel, name)}")
        self.od_config = od_config
        self.device = get_local_device()
        self.attention = AttentionConfig()
        root = Path(od_config.model)
        if not root.is_dir():
            root = Path(
                hf_api().snapshot_download(
                    od_config.model, revision=od_config.revision, allow_patterns=CHECKPOINT_PATTERNS
                )
            )
        config = json.loads((root / TRANSFORMER_SUBFOLDER / "config.json").read_text(encoding="utf-8"))
        self.transformer = RealitaTransformer(od_config, config)
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(root), subfolder="tokenizer")
        self.processor = Qwen3VLProcessor.from_pretrained(str(root), subfolder="processor", tokenizer_type="qwen2")
        with torch.device("cpu"):
            self.text_encoder = MiniMaxH3Qwen3VLEncoder(
                str(root / "text_encoder"),
                device=self.device,
                load_model=True,
                encoder_group=SimpleNamespace(rank_in_group=0, world_size=1),
            )
            self.codecs = VAEHandler(str(root), self.device)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(root),
                subfolder=TRANSFORMER_SUBFOLDER,
                revision=None,
                prefix="transformer.",
                fall_back_to_pt=False,
            ),
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(root),
                subfolder="text_encoder",
                revision=None,
                prefix="text_encoder.",
                fall_back_to_pt=False,
            ),
        ]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        for prefix, group in groupby(weights, key=lambda item: item[0].partition(".")[0]):
            entries = ((name.partition(".")[2], tensor) for name, tensor in group)
            if prefix == "transformer":
                self.transformer.load_weights(entries)
            elif prefix == "text_encoder":
                self.text_encoder.load_weights(entries)
            else:
                raise ValueError(f"Unknown SenseNova-Realita checkpoint source {prefix}")
        self.text_encoder.eval().requires_grad_(False).to(self.device)
        return None

    def _request(self, req: DiffusionRequestBatch) -> tuple[dict[str, Any], torch.Generator | int, int]:
        """Mirror the official manifest reader: the segment schedule, cut to the driving audio."""
        entry = req.prompts[0] if req.prompts else None
        if not isinstance(entry, dict):
            raise OmniClientError("SenseNova-Realita needs a prompt dict with multi_modal_data")
        global_text = (entry.get("prompt") or "").strip()
        media = entry.get("multi_modal_data") or {}
        image, audio = media.get("image"), media.get("audio")
        if not global_text or image is None or not isinstance(audio, (str, Path)):
            raise OmniClientError(
                "SenseNova-Realita RefA2V needs a prompt, multi_modal_data['image'] and an audio file path"
            )
        params = req.sampling_params
        if params.num_outputs_per_prompt != 1:
            raise OmniClientError(
                f"SenseNova-Realita generates one video per prompt, got num_outputs_per_prompt="
                f"{params.num_outputs_per_prompt}"
            )
        height, width = params.height, params.width
        if not height or not width or height % 32 or width % 32:
            raise OmniClientError(f"height and width must be set and 32-aligned, got {height}x{width}")
        if params.resolved_frame_rate not in (None, FPS):
            raise OmniClientError(f"SenseNova-Realita generates video at {FPS} fps")
        extra = params.extra_args or {}
        segments = extra.get("segments")
        if not isinstance(segments, list) or not segments or not all(isinstance(s, dict) for s in segments):
            raise OmniClientError("extra_args['segments'] must list {end_frame, motion_text} objects")
        motion_prompts = [str(segment.get("motion_text") or "").strip() for segment in segments]
        if not all(motion_prompts):
            raise OmniClientError("every segment needs a nonempty motion_text")
        try:
            _, segment_starts, target_frames = build_segment_schedule(
                [segment.get("end_frame") for segment in segments], float(extra.get("source_fps", FPS))
            )
        except ValueError as error:
            raise OmniClientError(str(error)) from error

        target_audio = load_audio(Path(audio), AUDIO_SAMPLE_RATE)
        target_frames = min(target_frames, audio_target_frames(target_audio.shape[-1], AUDIO_SAMPLE_RATE))
        target_chunks = (target_frames - TAIL_FRAMES) // FRAMES_PER_CHUNK
        active = [start < target_chunks for start in segment_starts]
        segment_starts = [start for start, keep in zip(segment_starts, active) if keep]
        motion_prompts = [text for text, keep in zip(motion_prompts, active) if keep]

        if not isinstance(image, Image.Image):
            image = Image.open(image)
        reference = prepare_reference_image(image, width, height)
        batch = {
            "prompt": global_text,
            "motion_prompts": motion_prompts,
            "segment_starts": tuple(segment_starts),
            "num_frames": target_frames,
            "height": height,
            "width": width,
            "reference": reference,
            "audio": target_audio,
        }
        steps = int(params.num_inference_steps or NUM_INFERENCE_STEPS)
        generator = params.generator
        if isinstance(generator, list):
            if len(generator) != 1:
                raise OmniClientError(f"SenseNova-Realita takes one generator, got {len(generator)}")
            generator = generator[0]
        if generator is not None:
            return batch, generator, steps
        return batch, int(params.seed if params.seed is not None else 42), steps

    def _encode(
        self,
        token_ids: list[int],
        token_tags: list[int],
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeds = self.text_encoder.encode_ids(
            torch.tensor(token_ids, dtype=torch.long), pixel_values=pixel_values, image_grid_thw=image_grid_thw
        )
        return embeds[None].to(self.device, torch.bfloat16), torch.tensor(token_tags, dtype=torch.long)

    def _encode_reference_prompt(self, prompt: str, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        vision = self.processor.image_processor(images=[image], return_tensors="pt")
        merge_size = self.processor.image_processor.merge_size**2
        counts = [int(grid.prod()) // merge_size for grid in vision["image_grid_thw"]]
        token_ids, token_tags = build_image_presentation(self.tokenizer, prompt, counts, 0)
        return self._encode(
            token_ids, token_tags, pixel_values=vision["pixel_values"], image_grid_thw=vision["image_grid_thw"]
        )

    def _encode_text(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        token_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        return self._encode(token_ids, [1] * len(token_ids))

    @torch.no_grad()
    def _encode_reference_image(self, image: Image.Image) -> tuple[torch.Tensor, ImageReferenceGeometry]:
        video_vae = self.codecs.vae
        pixel_mean = torch.tensor(PIXEL_MEAN, device=self.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(PIXEL_STD, device=self.device).view(1, -1, 1, 1, 1)
        latent_mean = torch.tensor(video_vae.config.latents_mean).view(1, -1, 1, 1, 1)
        latent_std = torch.tensor(video_vae.config.latents_std).view(1, -1, 1, 1, 1)
        pixels = torch.from_numpy(np.asarray(image).copy()).to(self.device)
        pixels = pixels.permute(2, 0, 1)[None, :, None].float().div(255)
        moments = video_vae._encode_clip((pixels - pixel_mean) / pixel_std)
        latents = DiagonalGaussianDistribution(moments).sample(generator=torch.Generator().manual_seed(42))
        latents = latents.to(torch.float16).float().cpu()
        if latents.shape[2] != 1:
            raise RuntimeError("reference image VAE must emit one latent frame")
        geometry = ImageReferenceGeometry(latent_height=latents.shape[3], latent_width=latents.shape[4])
        rows = patchify_video_latents((latents - latent_mean) / latent_std)
        return rows[None].to(self.device), geometry

    @torch.no_grad()
    def preprocess(self, batch: dict[str, Any]) -> PreparedInput:
        num_frames, height, width = batch["num_frames"], batch["height"], batch["width"]
        global_block = self._encode_reference_prompt(batch["prompt"], batch["reference"])
        blocks = (global_block, *(self._encode_text(text) for text in batch["motion_prompts"]))
        clean_reference, geometry = self._encode_reference_image(batch["reference"])
        shape = torch.tensor(
            [
                video_latent_num_frames(num_frames),
                height // 16,
                width // 16,
                audio_latent_num_frames(num_frames),
            ],
            device=self.device,
            dtype=torch.long,
        )
        target_samples = int(shape[3]) * self.codecs.audio_vae.hop_length
        audio = batch["audio"][..., :target_samples].to(self.device, torch.float32)
        audio = torch.nn.functional.pad(audio, (0, target_samples - audio.shape[-1]))
        audio = audio.expand(2, -1) if audio.shape[0] == 1 else audio[:2]
        return PreparedInput(
            prompt_embeds=torch.cat([block[0] for block in blocks], dim=1),
            tag_blocks=tuple(block[1] for block in blocks),
            geometry=shape,
            references=[geometry],
            clean_reference_video=clean_reference,
            segment_starts=batch["segment_starts"],
            num_frames=num_frames,
            target_audio=audio.unsqueeze(1).contiguous(),
        )

    def _plan(self, prepared: PreparedInput) -> StreamingPlan:
        nlf, height, width, audio = map(int, prepared.geometry.tolist())
        return build_streaming_plan(
            text_token_tags=prepared.tag_blocks,
            references=prepared.references,
            num_reference_audio_latents=0,
            num_latent_frames=nlf,
            latent_height=height,
            latent_width=width,
            num_audio_latents=audio,
            segment_starts=prepared.segment_starts,
            policy=self.attention,
        )

    def _noise_state(self, prepared: PreparedInput, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw the reference and video noise on the generator's device.

        The audio noise is drawn and discarded only to keep the generator in step with the official runtime.
        """
        reference_noise = []
        for reference in prepared.references:
            noise = torch.randn(
                (
                    1,
                    VIDEO_LATENT_CHANNELS,
                    reference.num_latent_frames,
                    reference.latent_height,
                    reference.latent_width,
                ),
                generator=generator,
                device=generator.device,
            )
            reference_noise.append(patchify_video_latents(noise.to(self.device)))
        condition_noise = torch.cat(reference_noise)[None]
        condition = (
            REFERENCE_NOISE_AUGMENTATION * prepared.clean_reference_video
            + (1.0 - REFERENCE_NOISE_AUGMENTATION) * condition_noise
        )
        nlf, height, width, audio = map(int, prepared.geometry.tolist())
        video = torch.randn(
            (1, VIDEO_LATENT_CHANNELS, nlf, height, width), generator=generator, device=generator.device
        )
        torch.randn((1, 2 * audio, AUDIO_LATENT_CHANNELS), generator=generator, device=generator.device)
        return patchify_video_latents(video)[None].cpu(), condition

    def _layout_to_device(self, layout: PackedSequence) -> PackedSequence:
        return PackedSequence(
            sequence_length=layout.sequence_length,
            position_ids=layout.position_ids.to(self.device),
            token_tags=layout.token_tags.to(self.device),
            video_indices=layout.video_indices.to(self.device),
            audio_indices=layout.audio_indices.to(self.device),
            text_indices=layout.text_indices.to(self.device),
            num_condition_video_rows=layout.num_condition_video_rows,
            num_condition_audio_rows=layout.num_condition_audio_rows,
        )

    def _run(
        self,
        cache: KVCache,
        layout_cpu: PackedSequence,
        timesteps: tuple[torch.Tensor, torch.Tensor],
        prefix_position_ids: torch.Tensor,
        *,
        text: torch.Tensor,
        video: torch.Tensor | None,
        audio: torch.Tensor | None,
        predict: bool,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        layout = self._layout_to_device(layout_cpu)
        values, indices = timesteps
        return self.transformer(
            video=video,
            audio=audio,
            text=text,
            timestep=values.to(self.device),
            timestep_indices=indices.to(self.device),
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            prefix_position_ids=prefix_position_ids,
            kv_cache=cache,
            predict=predict,
        )

    def _prefill(
        self,
        cache: KVCache,
        layout: PackedSequence,
        *,
        entry_key: CacheKey,
        prefix_keys: tuple[CacheKey, ...],
        text: torch.Tensor,
        video: torch.Tensor | None = None,
    ) -> None:
        timesteps = build_row_timesteps(
            layout,
            video_timestep=1.0,
            audio_timestep=1.0,
            condition_video_timestep=REFERENCE_NOISE_AUGMENTATION,
            condition_audio_timestep=1.0,
        )
        cache.prepare(entry_key, prefix_keys, persist=True)
        prefix = cache.condition_prefix_position_ids()
        self._run(cache, layout, timesteps, prefix, text=text, video=video, audio=None, predict=False)

    def _forward_chunk(
        self,
        cache: KVCache,
        plan: StreamingPlan,
        state: H3State,
        sigma: H3Sigma,
        chunk_index: int,
        *,
        clean: bool,
        empty_prompt: torch.Tensor,
    ) -> H3State | None:
        layout = plan.chunk_layout(chunk_index)
        video_t = 1.0 if clean else 1.0 - float(sigma.video[0])
        audio_t = 1.0 if clean else 1.0 - float(sigma.audio[0])
        timesteps = build_row_timesteps(layout, video_timestep=video_t, audio_timestep=audio_t)
        entry_key = chunk_key(chunk_index) if clean else ("noisy", chunk_index)
        prefix_keys = plan.clean_prefix_keys(chunk_index) if clean else plan.noisy_prefix_keys(chunk_index)
        cache.prepare(entry_key, prefix_keys, persist=clean)
        prefix = cache.prefix_position_ids(chunk_index)
        output = self._run(
            cache, layout, timesteps, prefix, text=empty_prompt, video=state.video, audio=state.audio, predict=not clean
        )
        if output is None:
            return None
        video, audio = output
        return H3State(video=-video, audio=-audio)

    @torch.no_grad()
    def generate(
        self, prepared: PreparedInput, rng: torch.Generator | int, num_steps: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the video [1, 3, T, H, W] in [0, 1] and the decoded stereo audio [1, 2, S].

        ``rng`` is the caller's generator, or a seed for a new generator on the pipeline's device.
        """
        plan = self._plan(prepared)
        lengths = tuple(tags.numel() for tags in prepared.tag_blocks)
        blocks = torch.split(prepared.prompt_embeds, lengths, dim=1)
        empty_prompt = blocks[0][:, :0]
        cache = KVCache(num_blocks=self.transformer.num_blocks, plan=plan)
        generator = rng if isinstance(rng, torch.Generator) else torch.Generator(self.device).manual_seed(rng)
        noise_video, condition_video = self._noise_state(prepared, generator)
        scheduler = RenoiseScheduler(video_shift=VIDEO_FLOW_SHIFT, audio_shift=AUDIO_FLOW_SHIFT)
        scheduler.set_timesteps(num_steps, self.device)

        self._prefill(cache, plan.global_layout(), entry_key=GLOBAL_KEY, prefix_keys=(), text=blocks[0])
        self._prefill(
            cache,
            plan.reference_layout(),
            entry_key=REFERENCE_KEY,
            prefix_keys=(GLOBAL_KEY,),
            text=empty_prompt,
            video=condition_video,
        )
        cache.finalize_condition()

        audio_encoder = CausalAudioEncoder(self.codecs.audio_vae, prepared.target_audio)
        video_decoder = self.codecs.create_video_decoder(prepared.geometry, prepared.num_frames)
        audio_decoder = self.codecs.create_audio_decoder(plan.num_audio_latents)
        video: torch.Tensor | None = None
        written = 0

        def store(frames: torch.Tensor) -> None:
            nonlocal video, written
            if video is None:
                video = torch.empty((*frames.shape[:2], prepared.num_frames, *frames.shape[3:]), dtype=frames.dtype)
            video[:, :, written : written + frames.shape[2]].copy_(frames)
            written += frames.shape[2]

        audio_outputs: list[torch.Tensor] = []
        active_segment = None
        try:
            for chunk_index in range(plan.num_chunks):
                segment = plan.segment_index(chunk_index)
                if segment != active_segment:
                    self._prefill(
                        cache,
                        plan.prompt_layout(segment),
                        entry_key=prompt_key(segment),
                        prefix_keys=plan.fixed_keys(),
                        text=blocks[segment + 1],
                    )
                    active_segment = segment

                video_slice, audio_slice = plan.chunk_slices(chunk_index)
                audio_state = audio_encoder.encode_until(audio_slice.stop)
                state = H3State(noise_video[:, video_slice].to(self.device), audio_state)
                for step_index in range(num_steps):
                    sigma = scheduler.sigma_at(step_index, 1)
                    next_sigma = scheduler.sigma_at(step_index + 1, 1)
                    sigma = H3Sigma(sigma.video, torch.zeros_like(sigma.audio))
                    next_sigma = H3Sigma(next_sigma.video, torch.zeros_like(next_sigma.audio))
                    prediction = self._forward_chunk(
                        cache, plan, state, sigma, chunk_index, clean=False, empty_prompt=empty_prompt
                    )
                    step_noise = H3State(
                        torch.randn(state.video.shape, generator=generator, device=self.device),
                        torch.randn(state.audio.shape, generator=generator, device=self.device),
                    )
                    state = scheduler.step(state, prediction, sigma, next_sigma, step_noise)
                    state = H3State(state.video, audio_state)

                clean_sigma = H3Sigma(torch.zeros(1, device=self.device), torch.zeros(1, device=self.device))
                self._forward_chunk(cache, plan, state, clean_sigma, chunk_index, clean=True, empty_prompt=empty_prompt)
                cache.finish_chunk(chunk_index)
                for frames in video_decoder.push(state.video):
                    store(frames)
                audio_outputs.extend(audio.cpu() for _, audio in audio_decoder.push(state.audio))

            store(video_decoder.finish())
            audio_outputs.append(audio_decoder.finish()[1].cpu())
            return video, torch.cat(audio_outputs, dim=-1)
        finally:
            cache.clear()

    @torch.no_grad()
    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        if req.is_dummy_run():
            return [DiffusionOutput(output=torch.zeros(1, 3, 1, 8, 8))]
        batch, rng, steps = self._request(req)
        video, audio = self.generate(self.preprocess(batch), rng, steps)
        samples = round(video.shape[2] * AUDIO_SAMPLE_RATE / FPS)
        waveform = audio[0, :, :samples].float()
        if waveform.shape[-1] < samples:
            waveform = torch.nn.functional.pad(waveform, (0, samples - waveform.shape[-1]))
        return [DiffusionOutput(output=(video, waveform.T.contiguous().numpy(), AUDIO_SAMPLE_RATE, FPS))]
