# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Soul-AILab/SoulX-FlashHead (8ca0f753, Apache-2.0) and
# sgl-project/sglang-omni (a4c04b84, Apache-2.0) for batched inference.
# Copyright 2024-2025 The Alibaba Wan Team Authors and Soul AI Lab.
"""FlashHead Lite. Each runner step produces up to 24 frames of one or more avatars."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from diffusers import AutoencoderKLLTXVideo
from diffusers.models.normalization import RMSNorm
from PIL import Image
from torch import nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
from vllm.multimodal.media.audio import load_audio

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.interaction.mixin import InteractionMixin
from vllm_omni.diffusion.interaction.modality_handlers.flashhead import AudioStream
from vllm_omni.diffusion.interaction.types import ChunkMediaSpec
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch
from vllm_omni.diffusion.models.flashhead.conditioning import (
    CHUNK_SAMPLES,
    CONTEXT_SAMPLES,
    FPS,
    GENERATED_FRAMES,
    MOTION_FRAMES,
    SAMPLE_RATE,
    VIDEO_SIZE,
    encode_audio,
    match_colors,
    output_frames,
    portrait_color_stats,
    prepare_portraits,
)
from vllm_omni.diffusion.models.flashhead.transformer import FlashHeadTransformer
from vllm_omni.diffusion.models.interface import SupportAudioInput, SupportAudioOutput, SupportImageInput
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState, StepWait
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

_AUDIO_MODEL = "facebook/wav2vec2-base-960h"
_AUDIO_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
_SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
_STEPS = 4


class _PixelNorm(nn.Module):
    """Keep the original LTX pixel norm's BF16 reduction and division order.

    Diffusers passes channels last to its non-affine RMSNorm and accumulates
    in FP32. That changes the portrait latents, then every subsequent chunk.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x.float() if x.dtype == torch.float16 else x
        return (values / (values.square().mean(dim=-1, keepdim=True) + 1e-8).sqrt()).to(x.dtype)


def _use_lite_pixel_norm(vae: AutoencoderKLLTXVideo) -> None:
    for name, norm in list(vae.named_modules()):
        if isinstance(norm, RMSNorm):
            if next(norm.parameters(), None) is not None:
                raise ValueError(f"Expected non-affine FlashHead VAE normalization in {name}")
            vae.set_submodule(name, _PixelNorm())


def _check_load(component: str, info: dict) -> None:
    failures = {k: list(v)[:4] for k, v in info.items() if v}
    if failures:
        raise ValueError(f"Unable to load FlashHead {component} completely: {failures}")


def _check_sampling(sp: OmniDiffusionSamplingParams) -> None:
    if sp.num_outputs_per_prompt != 1:
        raise OmniClientError("FlashHead supports one output per request")
    if sp.height not in (None, VIDEO_SIZE) or sp.width not in (None, VIDEO_SIZE):
        raise OmniClientError("FlashHead requires 512 x 512")
    if sp.fps not in (None, FPS) or sp.frame_rate not in (None, FPS):
        raise OmniClientError("FlashHead requires 25 fps")
    if sp.num_inference_steps not in (None, _STEPS) or sp.timesteps is not None or sp.sigmas is not None:
        raise OmniClientError("FlashHead uses the four distilled steps")
    if sp.guidance_scale not in (None, 1.0) or sp.guidance_scale_2 not in (None, 1.0):
        raise OmniClientError("FlashHead does not use classifier-free guidance")
    if sp.enable_frame_interpolation or sp.latents is not None:
        raise OmniClientError("FlashHead does not support frame interpolation or external latents")


def get_flashhead_pre_process_func(
    od_config: OmniDiffusionConfig,
) -> Callable[[OmniDiffusionRequest], OmniDiffusionRequest]:
    def pre_process(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        sp = request.sampling_params
        _check_sampling(sp)
        live = (sp.extra_args or {}).get("flashhead_live", False)
        if live:
            if not (od_config.step_execution and od_config.streaming_output) or sp.streaming_buffer_seconds is not None:
                raise OmniClientError("Live FlashHead requires unpaced streaming step execution")
        prompt = request.prompt
        media = prompt.get("multi_modal_data") if isinstance(prompt, Mapping) else None
        audio = media.get("audio") if isinstance(media, dict) else None
        if isinstance(audio, str):
            if live:
                raise OmniClientError("Live FlashHead requires a waveform, not a file")
            try:
                if not Path(audio).is_file():
                    raise ValueError("Expected a local audio file")
                wave, _ = load_audio(audio, sr=SAMPLE_RATE, mono=True, max_duration_s=60.0)
            except (OSError, RuntimeError, ValueError) as exc:
                raise OmniClientError("FlashHead requires a decodable audio file up to 60 seconds long") from exc
            media["audio"] = (wave, SAMPLE_RATE)
            request.use_step_execution = False
        sp.width = sp.height = VIDEO_SIZE
        sp.num_inference_steps = _STEPS
        sp.fps = FPS
        return request

    return pre_process


def _media(state: StepRequestState) -> tuple[Image.Image, np.ndarray]:
    prompt = state.prompt
    media = prompt.get("multi_modal_data") if isinstance(prompt, Mapping) else None
    if not isinstance(media, Mapping) or not isinstance(media.get("image"), Image.Image):
        raise OmniClientError("FlashHead requires one portrait in multi_modal_data.image")
    audio = media.get("audio")
    if (
        not isinstance(audio, (tuple, list))
        or len(audio) != 2
        or not isinstance(audio[1], int)
        or audio[1] != SAMPLE_RATE
    ):
        raise OmniClientError("FlashHead requires a (waveform, 16000) audio tuple")
    wave = audio[0]
    if isinstance(wave, torch.Tensor) and wave.is_floating_point() and wave.device.type == "cpu":
        wave = wave.detach().float().numpy()
    if not isinstance(wave, np.ndarray) or wave.ndim != 1 or not wave.size or wave.dtype.kind != "f":
        raise OmniClientError("FlashHead requires a nonempty mono floating-point waveform")
    wave = wave.astype(np.float32, copy=False)
    if not np.isfinite(wave).all():
        raise OmniClientError("FlashHead requires finite audio samples")
    count = (len(wave) + _SAMPLES_PER_FRAME - 1) // _SAMPLES_PER_FRAME
    if state.sampling.num_frames not in (None, 1, count):
        raise OmniClientError(f"FlashHead derives video length from audio, expected {count} frames")
    return media["image"], wave


@dataclass
class _Avatar:
    """One finite soundtrack and the state that must survive a scheduler boundary."""

    audio: np.ndarray
    samples: int
    motion: torch.Tensor
    colors: tuple[torch.Tensor, torch.Tensor]
    noise: torch.Generator
    posterior: torch.Generator
    pending: torch.Tensor | None = None
    live: bool = False
    chunk_samples: int = CHUNK_SAMPLES

    def context(self, index: int) -> np.ndarray:
        start = 0 if self.live else index * self.chunk_samples
        return self.audio[start : start + CONTEXT_SAMPLES]

    def soundtrack(self, index: int) -> np.ndarray:
        if self.live:
            index = 0
        start = CONTEXT_SAMPLES - self.chunk_samples + index * self.chunk_samples
        count = min(self.chunk_samples, self.samples - index * self.chunk_samples)
        return self.audio[start : start + count]


def _envelope(video: np.ndarray, audio: np.ndarray) -> dict:
    return {
        "payload": {"video": video, "audio": audio[:, None].copy()},
        "metadata": {"video": {"fps": float(FPS)}, "audio": {"sample_rate": SAMPLE_RATE}},
    }


class FlashHeadLitePipeline(nn.Module, InteractionMixin, SupportImageInput, SupportAudioInput, SupportAudioOutput):
    """Stream finite audio as avatar chunks, or return the whole result offline.

    The native model index names the backbone WanModelAudioProject for both
    variants. Only Model_Lite and VAE_LTX are loaded. The audio model defaults
    to the pinned Wav2Vec2 snapshot and can be overridden with the deployment's
    local model_config.wav2vec2_path.
    """

    supports_request_batch: ClassVar[bool] = False
    supports_step_execution: ClassVar[bool] = True
    supports_step_cache_dit: ClassVar[bool] = True
    denoise_step_updates_state: ClassVar[bool] = True
    dummy_run_num_frames: ClassVar[int] = 0

    chunk_samples = CHUNK_SAMPLES
    motion_frames = MOTION_FRAMES
    spatial_stride = 32
    num_latent_frames = 5
    transformer_folder = "Model_Lite"

    def __init__(self, *, od_config: OmniDiffusionConfig):
        super().__init__()
        parallel = od_config.parallel_config
        if parallel.world_size != parallel.ulysses_degree or parallel.use_hsdp:
            raise ValueError("FlashHead supports single-device or pure Ulysses parallelism")
        if parallel.ulysses_degree > 1:
            spatial = (VIDEO_SIZE // self.spatial_stride) ** 2
            heads = od_config.tf_model_config.get("num_heads")
            if spatial % parallel.ulysses_degree or heads % parallel.ulysses_degree:
                raise ValueError("The Ulysses degree must divide spatial tokens per frame and attention heads")
        if od_config.step_execution and not od_config.streaming_output:
            raise ValueError("FlashHead step execution requires streaming_output=True")
        if od_config.offload_enabled or od_config.quantization_config or od_config.lora_path:
            raise ValueError("FlashHead does not support offloading, quantization or LoRA")
        if od_config.cache_backend not in (None, "none", "cache_dit"):
            raise ValueError("FlashHead supports only the cache_dit backend")
        if od_config.cache_backend == "cache_dit" and (od_config.max_num_seqs != 1 or parallel.world_size > 1):
            raise ValueError("FlashHead requires one device and max_num_seqs=1 with Cache-DiT")
        self.device = get_local_device()
        model = od_config.model
        if not model:
            raise ValueError("FlashHead requires a model ID or snapshot directory")
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=model,
                revision=od_config.revision,
                subfolder=self.transformer_folder,
                prefix="transformer.",
                fall_back_to_pt=False,
                allow_patterns_overrides=["diffusion_pytorch_model.safetensors"],
            )
        ]
        self.transformer = FlashHeadTransformer(od_config.tf_model_config.to_dict()).to(
            device=self.device, dtype=od_config.dtype
        )
        self.vae = self._load_vae(od_config)
        self.vae.to(device=self.device).eval()
        path = od_config.model_config.get("wav2vec2_path")
        if path is not None and not Path(path).is_dir():
            raise ValueError("wav2vec2_path must point to a local facebook/wav2vec2-base-960h snapshot")
        audio_model = path or _AUDIO_MODEL
        revision = None if path else _AUDIO_REVISION
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(audio_model, revision=revision)
        speech, info = Wav2Vec2ForCTC.from_pretrained(
            audio_model,
            revision=revision,
            dtype=torch.float32,
            use_kernels=False,
            use_safetensors=True,
            mask_time_prob=0.0,
            output_loading_info=True,
        )
        _check_load("Wav2Vec2", info)
        if (
            speech.config.hidden_size != 768
            or speech.config.num_hidden_layers != 12
            or speech.config.do_stable_layer_norm
            or self.feature_extractor.sampling_rate != SAMPLE_RATE
        ):
            raise ValueError("Expected the facebook/wav2vec2-base-960h encoder")
        self.wav2vec = speech.wav2vec2.to(device=self.device, dtype=torch.float32).eval()
        t = torch.linspace(1, 0, _STEPS + 1, dtype=torch.float32, device=self.device)
        self.register_buffer("schedule", 5 * t / (1 + 4 * t) * 1000, persistent=False)

    def _load_vae(self, od_config: OmniDiffusionConfig) -> nn.Module:
        model = od_config.model
        vae, info = from_pretrained_with_prefetch(
            AutoencoderKLLTXVideo.from_pretrained,
            model,
            subfolder="VAE_LTX",
            prefetch_list=["VAE_LTX"],
            revision=od_config.revision,
            local_files_only=Path(model).is_dir(),
            use_safetensors=True,
            torch_dtype=od_config.dtype,
            output_loading_info=True,
        )
        _check_load("VAE_LTX", info)
        _use_lite_pixel_norm(vae)
        return vae

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        names = self.transformer.load_weights((name.removeprefix("transformer."), w) for name, w in weights)
        return {f"transformer.{name}" for name in names}

    def _encode(self, frames: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        z = self.vae.encode(frames).latent_dist.sample(generator=generator)
        return (z - self.vae.latents_mean.view(1, -1, 1, 1, 1)) / self.vae.latents_std.view(1, -1, 1, 1, 1)

    def prepare_encode(self, state: StepRequestState, **kwargs) -> StepRequestState:
        _check_sampling(state.sampling)
        image, wave = _media(state)
        live = (state.sampling.extra_args or {}).get("flashhead_live", False)
        if not isinstance(live, bool) or (live and wave.size != self.chunk_samples):
            raise OmniClientError(f"Live FlashHead requires an initial {self.chunk_samples}-sample packet")
        generator = state.sampling.generator
        if generator is None:
            seed = state.sampling.seed
            generator = torch.Generator(device=self.device).manual_seed(42 if seed is None else seed)
        elif not isinstance(generator, torch.Generator) or generator.device != self.device:
            raise OmniClientError("FlashHead requires a single generator on the model device")
        else:
            generator = generator.clone_state()
        posterior = torch.Generator(device=self.device).manual_seed(generator.initial_seed())
        try:
            portrait = prepare_portraits([image], device=self.device, dtype=self.vae.latents_mean.dtype)
        except (ValueError, OSError) as exc:
            raise OmniClientError(str(exc)) from exc
        reference = self._encode(portrait.repeat(1, 1, GENERATED_FRAMES, 1, 1), posterior)
        state.latents = reference
        state.total_chunks = (len(wave) + self.chunk_samples - 1) // self.chunk_samples
        state.timesteps = torch.arange(state.total_chunks, dtype=torch.float32)
        if live:
            state.total_chunks = None
            state.extra["audio_stream"] = AudioStream(self.chunk_samples)
        state.chunk_num_steps = 1
        state.extra["avatar"] = _Avatar(
            audio=np.pad(wave, (CONTEXT_SAMPLES - self.chunk_samples, (-len(wave)) % self.chunk_samples)),
            samples=len(wave),
            live=live,
            chunk_samples=self.chunk_samples,
            motion=reference[:, :, :1],
            colors=portrait_color_stats(portrait),
            noise=generator,
            posterior=posterior,
        )
        return state

    def peek_chunk_media(self, state: StepRequestState) -> ChunkMediaSpec:
        avatar: _Avatar = state.extra["avatar"]
        count = len(avatar.soundtrack(state.chunk_index))
        return ChunkMediaSpec(
            num_media_frames=(count + _SAMPLES_PER_FRAME - 1) // _SAMPLES_PER_FRAME,
            num_latent_frames=self.num_latent_frames,
            fps=float(FPS),
        )

    def prepare_next_chunk(self, state: StepRequestState) -> None:
        state.step_in_chunk = 0

        stream: AudioStream | None = state.extra.get("audio_stream")
        if stream is None:
            return
        stream.waiting = stream.pending is None
        if stream.pending is None:
            return
        wave, stream.ended = stream.pending
        stream.pending = None
        avatar: _Avatar = state.extra["avatar"]
        # Keep just the causal context. Roll into a new array so returned samples cannot alias it.
        avatar.audio = np.roll(avatar.audio, -self.chunk_samples)
        avatar.audio[-self.chunk_samples :] = 0
        avatar.audio[-self.chunk_samples :][: wave.size] = wave
        avatar.samples = wave.size
        state.step_index = 0
        if stream.ended:
            state.total_chunks = state.chunk_index + 1

    def ar_diffusion_step_wait(self, state: StepRequestState) -> StepWait | None:
        stream = state.extra.get("audio_stream")
        return StepWait() if stream is not None and stream.waiting else None

    def ar_diffusion_resume_step(self, state: StepRequestState, reason: str) -> None:
        if reason != "interaction" or state.extra["audio_stream"].pending is None:
            raise RuntimeError("Expected a FlashHead audio packet to resume the stream")
        self.prepare_next_chunk(state)

    def _refresh_cache(self) -> None:
        refresh = getattr(self, "_cache_dit_refresh_for_schedule", None)
        if refresh is not None:
            refresh(self, self.schedule[:-1], verbose=False)

    def release_step_request(self, state: StepRequestState) -> None:
        state.extra.pop("audio_stream", None)
        if state.extra.pop("avatar", None) is not None:
            self._refresh_cache()

    def _predict(self, reference: torch.Tensor, states: Sequence[StepRequestState]) -> None:
        avatars: list[_Avatar] = [state.extra["avatar"] for state in states]
        windows = np.stack([a.context(s.chunk_index) for a, s in zip(avatars, states, strict=True)])
        audio = encode_audio(windows, self.feature_extractor, self.wav2vec, dtype=reference.dtype)
        audio_kv = self.transformer.prepare_audio(audio, reference)

        def noise() -> torch.Tensor:
            return torch.stack(
                [
                    torch.randn(reference.shape[1:], device=reference.device, dtype=reference.dtype, generator=a.noise)
                    for a in avatars
                ]
            )

        def restore_motion(z: torch.Tensor) -> None:
            for row, avatar in enumerate(avatars):
                z[row, :, : avatar.motion.shape[2]] = avatar.motion[0]

        self._refresh_cache()
        latents = noise()
        for i in range(_STEPS):
            restore_motion(latents)
            t = self.schedule[i : i + 1]
            flow = self.transformer(latents, t, audio_kv, reference)
            sigma, next_sigma = (self.schedule[i : i + 2] / 1000).to(latents.dtype).unbind()
            latents = (1 - next_sigma) * (latents - flow * sigma) + next_sigma * noise()
        restore_motion(latents)
        for state, avatar, z in zip(states, avatars, latents.split(1), strict=True):
            avatar.pending = z
            state.step_index += 1
            state.step_in_chunk += 1

    def denoise_step(
        self, input_batch: InputBatch, *, states: Sequence[StepRequestState] | None = None
    ) -> dict[str, Exception | None]:
        if not input_batch.states or not isinstance(input_batch.latents, torch.Tensor):
            raise RuntimeError("FlashHead requires an assembled request batch")
        self._predict(input_batch.latents, input_batch.states)
        return {state.request_id: None for state in input_batch.states}

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        latents = z * self.vae.latents_std.view(1, -1, 1, 1, 1) + self.vae.latents_mean.view(1, -1, 1, 1, 1)
        return self.vae.decode(latents).sample

    def post_decode(self, state: StepRequestState, **kwargs) -> DiffusionOutput:
        avatar: _Avatar = state.extra["avatar"]
        z = avatar.pending
        if z is None:
            raise RuntimeError("Cannot decode FlashHead before denoising")
        avatar.pending = None
        index = state.chunk_index
        finished = index + 1 == state.total_chunks
        frames = match_colors(self._decode(z), *avatar.colors)
        if not finished:
            avatar.motion = self._encode(frames[:, :, -self.motion_frames :], avatar.posterior)
        count = self.peek_chunk_media(state).num_media_frames
        video = output_frames(frames, self.motion_frames)[0, :count].cpu().numpy()
        state.chunk_index += 1
        return DiffusionOutput(
            output=_envelope(video, avatar.soundtrack(index)),
            chunk_index=index,
            total_chunks=state.total_chunks,
            finished=finished,
        )

    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        if request.is_dummy_run():
            return DiffusionOutput(output=None)
        if request.num_reqs != 1:
            raise OmniClientError("Use step execution with streaming output to batch FlashHead requests")
        if (request.sampling_params.extra_args or {}).get("flashhead_live"):
            raise OmniClientError("Live FlashHead requires step execution")
        state = self.prepare_encode(StepRequestState(request.request_id, request.sampling_params, request.prompts[0]))
        frames = []
        while not state.request_denoise_completed:
            self._predict(state.latents, [state])
            result = self.post_decode(state)
            frames.append(result.output["payload"]["video"])
            self.prepare_next_chunk(state)
        avatar: _Avatar = state.extra["avatar"]
        start = CONTEXT_SAMPLES - self.chunk_samples
        return DiffusionOutput(output=_envelope(np.concatenate(frames), avatar.audio[start : start + avatar.samples]))
