# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from huggingface/diffusers@9904951e (modular_pipelines/kandinsky_s2v).
"""Kandinsky S2V 1.0: an avatar video from a reference frame and a speech track.

Text and speech conditioning come from Qwen2.5-Omni (Thinker hidden states for
the prompt, audio-tower features for the speech); CLIP-L supplies a pooled text
embedding. The video is generated in 5-second chunks: every chunk starts from
fresh noise, is conditioned on the reference frame, its own slice of the speech
and the FramePack memory of the chunks before it, and hands its tail on as the
next chunk's memory. The decoded chunks are trimmed to the speech, which the
output carries as its audio track.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable
from typing import Any, ClassVar

import numpy as np
import PIL.Image
import torch
import torch.distributed as dist
from diffusers import AutoencoderKLHunyuanVideo, FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor
from torch import nn
from tqdm.auto import tqdm
from transformers import (
    CLIPTextModel,
    CLIPTokenizer,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)
from typing_extensions import NotRequired, TypedDict
from vllm.logger import init_logger
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.multimodal.media.audio import load_audio

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator
from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device, sync_stage_errors
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch, prefetch_subfolders
from vllm_omni.diffusion.models.interface import (
    SupportAudioInput,
    SupportAudioOutput,
    SupportImageInput,
    SupportsComponentDiscovery,
)
from vllm_omni.diffusion.models.kandinsky_s2v.kandinsky_s2v_transformer import (
    KandinskyS2VTransformer3DModel,
    audio_group_lengths,
)
from vllm_omni.diffusion.models.kandinsky_s2v.scheduling_kandinsky_s2v import KandinskyS2VPiflowScheduler
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.tf_utils import get_transformer_config_kwargs
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniPromptType
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating "
    "text and speech."
)
DEFAULT_PROMPT = (
    "The video presents a stable medium close-up of a subject facing the camera directly. The subject "
    "exhibits natural, lifelike body dynamics: the head and shoulders move fluidly with the rhythm of "
    "speech. The lighting is even, maintaining a balanced natural exposure to clearly define facial "
    "features without washout. Throughout the sequence, the subject engages in continuous speech marked by "
    "precise, high-fidelity articulation. The lips move in a rhythmic, natural pattern: alternating "
    "between brief firm closures and relaxed openings. During these openings, the tips of the upper teeth "
    "are momentarily and realistically visible, exhibiting natural enamel texture. The upper lip lifts "
    "subtly over the teeth during enunciation, while the jaw performs minimal vertical oscillations "
    "synchronized with the speech cadence. Facial micro-expressions are active yet restrained; eyebrows "
    "rise and lower slightly with minute asymmetry. The eyes maintain a steady, engaged gaze forward, "
    "punctuated by smooth, deliberate blinks. "
)
BASE_CLASS = "KandinskyS2VModularPipeline"
DEFAULT_NEGATIVE_PROMPT = (
    "vivid color tones, static, motionless, frozen, subtitles, text, watermark, low quality, jpeg "
    "artifacts, blurred, malformed anatomy, deformed hands, extra limbs, mutation, disfigured, teeth, "
    "fangs, chaotic background, camera shake, painting, illustration "
)
RESOLUTION_BUCKETS = ((512, 512), (768, 512), (512, 768))
AUDIO_SAMPLE_RATE = 16000
AUDIO_TOKENS_PER_SECOND = 25
AUDIO_TOKEN_TOLERANCE = 0.95
TEMPORAL_COMPRESSION_RATIO = 4
SPATIAL_COMPRESSION_RATIO = 8
FPS = 25
NUM_LATENT_FRAMES = 32
DEFAULT_NUM_INFERENCE_STEPS = 16
ROPE_SCALE_FACTOR = (1.0, 2.0, 2.0)
CLIP_MAX_LENGTH = 77
SIZE_MULTIPLE = 16
MIN_SIZE = 64
MAX_SIZE = 2048


def align(size: int, multiple: int) -> int:
    """``size`` rounded down to a multiple of ``multiple``."""
    return (size // multiple) * multiple


def select_resolution(image: PIL.Image.Image) -> tuple[int, int]:
    """The ``(height, width)`` bucket closest in aspect ratio to the image."""
    aspect = image.width / image.height
    return min(RESOLUTION_BUCKETS, key=lambda res: abs(aspect - res[1] / res[0]))


def resize_and_crop(image: PIL.Image.Image, height: int, width: int) -> PIL.Image.Image:
    """Resize to cover the canvas and center-crop, with the rounding the model was trained with."""
    scale = max(width / image.width, height / image.height)
    scaled_width, scaled_height = round(image.width * scale), round(image.height * scale)
    left = round((scaled_width - width) / 2)
    top = round((scaled_height - height) / 2)
    if scaled_width * scaled_height > MAX_SIZE**2:
        box = (
            left * image.width / scaled_width,
            top * image.height / scaled_height,
            (left + width) * image.width / scaled_width,
            (top + height) * image.height / scaled_height,
        )
        return image.resize((width, height), resample=PIL.Image.Resampling.BILINEAR, box=box)
    resized = image.resize((scaled_width, scaled_height), resample=PIL.Image.Resampling.BILINEAR)
    return resized.crop((left, top, left + width, top + height))


def chunk_seconds(num_latent_frames: int = NUM_LATENT_FRAMES) -> float:
    """Length of one generated chunk: 125 frames at 25 fps."""
    return ((num_latent_frames - 1) * TEMPORAL_COMPRESSION_RATIO + 1) / FPS


def plan_num_chunks(track_seconds: float, num_latent_frames: int = NUM_LATENT_FRAMES) -> int:
    """How many chunks cover the speech track."""
    return max(1, math.ceil(track_seconds / chunk_seconds(num_latent_frames)))


def pad_waveform_with_silence(waveform: np.ndarray, target_duration: float) -> np.ndarray:
    """Append silence so a 16 kHz waveform covers ``target_duration``."""
    original = waveform.shape[0] / AUDIO_SAMPLE_RATE
    if target_duration <= original + 0.01:
        return waveform
    pad_samples = int((target_duration - original) * AUDIO_SAMPLE_RATE)
    return np.concatenate([waveform, np.zeros(pad_samples, dtype=waveform.dtype)])


def split_audio_embeds(audio_embeds: torch.Tensor, chunks: int) -> list[torch.Tensor]:
    """Split ``(S_audio, D)`` evenly over the chunks, dropping the ragged tail."""
    usable = (audio_embeds.shape[0] // chunks) * chunks
    if usable == 0:
        raise ValueError(f"{audio_embeds.shape[0]} speech tokens cannot be split into {chunks} chunks")
    return list(audio_embeds[:usable].view(chunks, -1, audio_embeds.shape[1]).unbind(0))


def audio_rope_pos(num_audio_tokens: int, duration: int, device: torch.device) -> torch.Tensor:
    """Speech token -> index of the latent frame it belongs to."""
    lengths = torch.tensor(audio_group_lengths(num_audio_tokens, duration), device=device)
    return torch.arange(duration, device=device).repeat_interleave(lengths).to(torch.int32)


def _memory_layout(transformer: KandinskyS2VTransformer3DModel) -> Iterable[tuple[int, tuple[int, int, int]]]:
    """``(frames, patch coefficients)`` of the FramePack memory, in ``[1x, 2x, 4x]`` order."""
    return zip(transformer.frame_buckets, transformer.memory_coefs, strict=True)


def init_memory(
    transformer: KandinskyS2VTransformer3DModel, height: int, width: int, device: torch.device
) -> list[torch.Tensor]:
    """Zero FramePack memory for the first chunk, in ``[1x, 2x, 4x]`` order."""
    patch_size = transformer.patch_size
    return [
        torch.zeros(
            frames,
            align(height, patch_size[1] * coef[1]),
            align(width, patch_size[2] * coef[2]),
            transformer.in_visual_dim,
            dtype=torch.float32,
            device=device,
        )
        for frames, coef in _memory_layout(transformer)
    ]


def roll_memory(transformer: KandinskyS2VTransformer3DModel, latents: torch.Tensor) -> list[torch.Tensor]:
    """The tail of this chunk becomes the next chunk's memory, in ``[1x, 2x, 4x]`` order."""
    patch_size = transformer.patch_size
    height, width = latents.shape[1], latents.shape[2]
    end = latents.shape[0]
    buffers = []
    for frames, coef in _memory_layout(transformer):
        window = latents[end - frames : end]
        end -= frames
        buffers.append(
            window[:, : align(height, patch_size[1] * coef[1]), : align(width, patch_size[2] * coef[2])].clone()
        )
    return buffers


def memory_rope_pos(
    transformer: KandinskyS2VTransformer3DModel, memory: list[torch.Tensor], device: torch.device
) -> list[list[torch.Tensor]]:
    """RoPE positions of the ``[1x, 2x, 4x]`` memory, which sits at negative temporal indices."""
    patch_size = transformer.patch_size
    out = []
    end = 0
    for buffer, (frames, coef) in zip(memory, _memory_layout(transformer), strict=True):
        start, end = end, end + frames
        out.append(
            [
                torch.arange(-end, -start, coef[0], device=device),
                torch.arange(0, buffer.shape[1] // patch_size[1], coef[1], device=device),
                torch.arange(0, buffer.shape[2] // patch_size[2], coef[2], device=device),
            ]
        )
    return out


class TransformerInputs(TypedDict):
    """Keyword inputs of ``KandinskyS2VTransformer3DModel.forward`` besides the latents and timestep:
    the request-wide ones from ``_transformer_inputs``, then the per-chunk speech and memory."""

    encoder_hidden_states: torch.Tensor
    pooled_projections: torch.Tensor
    text_rope_pos: torch.Tensor
    reference_hidden_states: torch.Tensor
    visual_rope_pos: list[torch.Tensor]
    reference_rope_pos: list[torch.Tensor]
    scale_factor: tuple[float, float, float]
    audio_hidden_states: NotRequired[torch.Tensor]
    memory_hidden_states: NotRequired[tuple[torch.Tensor, ...]]
    memory_rope_pos: NotRequired[tuple[list[torch.Tensor], ...]]
    audio_rope_pos: NotRequired[torch.Tensor]


def _prompt_text(prompt: OmniPromptType) -> str:
    """The request's prompt; an omitted or blank one means ``DEFAULT_PROMPT``.

    Diffusers uses ``DEFAULT_PROMPT`` for an omitted prompt; the entrypoints pass an
    omitted prompt as a blank one. Text conditioning is not optional: an empty prompt
    would leave the text cross-attention with no tokens.
    """
    text = prompt if isinstance(prompt, str) else prompt.get("prompt")
    return text if isinstance(text, str) and text.strip() else DEFAULT_PROMPT


def _check_request(prompt: OmniPromptType, sampling_params: OmniDiffusionSamplingParams) -> None:
    """Reject what Kandinsky S2V does not support before the workers start."""
    multi_modal_data = (prompt.get("multi_modal_data") or {}) if isinstance(prompt, dict) else {}
    image = multi_modal_data.get("image")
    if isinstance(image, list) and len(image) != 1:
        raise OmniClientError(f"Kandinsky S2V animates one reference image, got {len(image)}.")
    if isinstance(image, list):
        image = image[0]
    if not isinstance(image, (PIL.Image.Image, str)) or (isinstance(image, str) and not image.strip()):
        raise OmniClientError("Kandinsky S2V needs a reference image in multi_modal_data['image'].")
    audio = multi_modal_data.get("audio")
    if isinstance(audio, list) and len(audio) == 1:
        audio = audio[0]
    if not isinstance(audio, (str, np.ndarray)):
        raise OmniClientError("Kandinsky S2V needs one speech track in multi_modal_data['audio'].")
    if isinstance(audio, np.ndarray) and (audio.ndim != 1 or not np.issubdtype(audio.dtype, np.floating)):
        raise OmniClientError(
            f"A speech waveform must be a 1-D float array at {AUDIO_SAMPLE_RATE} Hz, "
            f"got shape {audio.shape} and dtype {audio.dtype}."
        )
    if isinstance(audio, np.ndarray) and not np.isfinite(audio).all():
        raise OmniClientError("Kandinsky S2V speech samples must be finite.")
    steps = sampling_params.num_inference_steps
    if steps is not None and (not isinstance(steps, int) or isinstance(steps, bool) or steps < 1):
        raise OmniClientError("Kandinsky S2V num_inference_steps must be a positive integer.")
    if sampling_params.num_outputs_per_prompt not in (None, 1):
        raise OmniClientError("Kandinsky S2V generates one video per request.")
    if sampling_params.num_frames not in (None, 1):
        raise OmniClientError(
            "Kandinsky S2V video lasts as long as the speech track; `num_frames` and `seconds` are not supported."
        )
    fps = sampling_params.resolved_frame_rate
    if fps is not None and fps != FPS:
        raise OmniClientError(f"Kandinsky S2V generates {FPS} fps video, got fps={fps:g}.")
    if (sampling_params.height is None) != (sampling_params.width is None):
        raise OmniClientError("Kandinsky S2V takes both `height` and `width`, or neither.")
    for name in ("height", "width"):
        value = getattr(sampling_params, name)
        if value is not None and (value % SIZE_MULTIPLE or not MIN_SIZE <= value <= MAX_SIZE):
            raise OmniClientError(
                f"Kandinsky S2V `{name}` must be a multiple of {SIZE_MULTIPLE} from {MIN_SIZE} to {MAX_SIZE}, "
                f"got {value}."
            )
    if sampling_params.sigmas is not None or sampling_params.timesteps is not None:
        raise OmniClientError("Kandinsky S2V uses its own schedule; custom sigmas/timesteps are not supported.")


def get_kandinsky_s2v_pre_process_func(
    od_config: OmniDiffusionConfig,
) -> Callable[[OmniDiffusionRequest], OmniDiffusionRequest]:
    """The engine-side request check; it also sets the default step count."""

    def pre_process_func(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        """Validates the request in the engine process, so the client gets a 400, not a worker error."""
        _check_request(request.prompt, request.sampling_params)
        negative_prompt = request.prompt.get("negative_prompt") if isinstance(request.prompt, dict) else None
        params = request.sampling_params
        if getattr(od_config, "model_class_name", None) == BASE_CLASS:
            if params.num_inference_steps is None:
                params.num_inference_steps = 50
            if params.num_inference_steps < 2:
                raise OmniClientError("Kandinsky S2V Euler sampling requires at least two timesteps.")
            if not params.guidance_scale_provided:
                params.guidance_scale = 3.0
            elif params.guidance_scale is None or not math.isfinite(params.guidance_scale):
                raise OmniClientError("Kandinsky S2V guidance_scale must be finite.")
            if negative_prompt is not None and (not isinstance(negative_prompt, str) or not negative_prompt.strip()):
                raise OmniClientError("Pass a non-empty negative prompt or omit it.")
        elif request.sampling_params.guidance_scale_provided or negative_prompt:
            logger.warning_once(
                "The distilled Kandinsky S2V checkpoints have guidance baked in: "
                "guidance_scale and negative_prompt are ignored."
            )
        if request.sampling_params.num_inference_steps is None:
            request.sampling_params.num_inference_steps = DEFAULT_NUM_INFERENCE_STEPS
        return request

    return pre_process_func


def get_kandinsky_s2v_post_process_func(od_config: OmniDiffusionConfig) -> Callable[..., dict[str, Any]]:
    """Adds the fixed 25 fps to the pipeline output."""

    def post_process_func(output: dict[str, Any], output_type: str = "np", sampling_params=None) -> dict[str, Any]:
        """``{"video", "audio", "audio_sample_rate"}`` -> the same plus ``"fps"``."""
        return {**output, "fps": float(FPS)}

    return post_process_func


class KandinskyS2VPipeline(
    nn.Module,
    ProgressBarMixin,
    DiffusionPipelineProfilerMixin,
    SupportImageInput,
    SupportAudioInput,
    SupportAudioOutput,
    SupportsComponentDiscovery,
):
    """Kandinsky S2V 1.0 Lite and Pro with Euler CFG or distilled PiFlow sampling.

    The request carries the reference image in ``multi_modal_data["image"]`` and
    the speech track (a path, or a 16 kHz waveform) in ``multi_modal_data["audio"]``.
    The video lasts as long as the speech, at 25 fps.

    ``dummy_run_num_frames = 0`` skips the startup warm-up request: a warm-up
    would generate a whole 5-second chunk.
    """

    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder", "text_encoder_2"]
    _vae_modules: ClassVar[list[str]] = ["vae"]
    dummy_run_num_frames: ClassVar[int] = 0

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        """Load the encoders, the VAE and the scheduler; the DiT weights load afterwards.

        Args:
            od_config: the engine's diffusion config; its model is a
                Kandinsky S2V checkpoint in the Diffusers layout.
            prefix: module prefix, unused.

        Raises:
            NotImplementedError: for a parallel layout or feature this model does not
                support: ring or all-gather SP, CFG-Parallel, pipeline parallel, text
                encoder TP, HSDP, VAE patch parallel, a cache backend, quantization, LoRA.
        """
        super().__init__()
        parallel_config = od_config.parallel_config
        if parallel_config.ring_degree > 1 or parallel_config.allgather_degree > 1:
            raise NotImplementedError(
                "Kandinsky S2V supports Ulysses sequence parallelism (--usp), not ring or all-gather attention."
            )
        if parallel_config.cfg_parallel_size > 1:
            raise NotImplementedError("Kandinsky S2V does not support CFG-Parallel.")
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError("Kandinsky S2V does not support pipeline parallel; use --usp or TP.")
        if parallel_config.text_encoder_tp_size > 1:
            raise NotImplementedError("Kandinsky S2V does not support text encoder tensor parallel.")
        if parallel_config.use_hsdp or parallel_config.vae_patch_parallel_size > 1:
            raise NotImplementedError("Kandinsky S2V does not support HSDP or VAE patch parallel.")
        if od_config.cache_backend not in (None, "none"):
            raise NotImplementedError("Kandinsky S2V does not support a diffusion cache backend.")
        if od_config.quantization_config is not None or od_config.lora_path:
            raise NotImplementedError("Kandinsky S2V does not support quantization or LoRA.")
        self.od_config = od_config
        self.device = get_local_device()
        dtype = getattr(od_config, "dtype", torch.bfloat16)

        model = od_config.model
        revision = od_config.revision
        local_files_only = os.path.exists(model)
        subfolders = ["tokenizer", "text_encoder", "tokenizer_2", "text_encoder_2", "vae", "scheduler"]
        prefetch_subfolders(model, subfolders, local_files_only=local_files_only, revision=revision)

        def load(factory: Callable[..., Any], subfolder: str, **kwargs: Any) -> Any:
            """``factory`` from ``subfolder`` of the checkpoint, through the prefetching loader."""
            return from_pretrained_with_prefetch(
                factory,
                model,
                subfolder=subfolder,
                prefetch_list=subfolders,
                local_files_only=local_files_only,
                revision=revision,
                **kwargs,
            )

        self.is_base = od_config.model_class_name == BASE_CLASS
        scheduler_cls = FlowMatchEulerDiscreteScheduler if self.is_base else KandinskyS2VPiflowScheduler
        self.scheduler = load(scheduler_cls.from_pretrained, "scheduler")
        self.tokenizer = load(Qwen2_5OmniProcessor.from_pretrained, "tokenizer")
        self.text_encoder = self._load_thinker(load, dtype)
        self.tokenizer_2 = load(CLIPTokenizer.from_pretrained, "tokenizer_2")
        self.text_encoder_2 = load(CLIPTextModel.from_pretrained, "text_encoder_2", torch_dtype=dtype).to(self.device)
        self.vae = load(AutoencoderKLHunyuanVideo.from_pretrained, "vae", torch_dtype=dtype).to(self.device)
        self.video_processor = VideoProcessor(vae_scale_factor=SPATIAL_COMPRESSION_RATIO)

        transformer_kwargs = get_transformer_config_kwargs(od_config.tf_model_config, KandinskyS2VTransformer3DModel)
        self.transformer = KandinskyS2VTransformer3DModel(**transformer_kwargs)
        self._validate_sequence_parallel()
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=model,
                subfolder="transformer",
                revision=revision,
                prefix="transformer.",
                fall_back_to_pt=True,
            )
        ]
        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=od_config.enable_diffusion_pipeline_profiler
        )

    def _load_thinker(self, load: Callable[..., Any], dtype: torch.dtype) -> nn.Module:
        """Builds the Qwen2.5-Omni Thinker on the CPU, as Diffusers does, then moves it.

        The audio tower's sinusoid table is a non-persistent buffer computed at
        init; built on the GPU, its ``exp``/``sin`` differ in the last bit.
        """
        with torch.device("cpu"):
            text_encoder = load(
                Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained, "text_encoder", torch_dtype=dtype
            )
        return text_encoder.to(self.device)

    def _validate_sequence_parallel(self) -> None:
        """Requires the Ulysses degree to divide the attention heads of a TP rank."""
        ulysses = self.od_config.parallel_config.ulysses_degree
        tp = self.od_config.parallel_config.tensor_parallel_size
        local_heads = self.transformer.num_heads // tp
        if local_heads % ulysses:
            raise ValueError(
                f"Kandinsky S2V has {self.transformer.num_heads} attention heads, {local_heads} per TP rank at "
                f"TP={tp}; the Ulysses degree ({ulysses}) must divide them."
            )

    def _slice_user_text(self, hidden_states: torch.Tensor, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Keep only the hidden states of the user's own text span."""
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))
        seq_len = input_ids.shape[1]
        tokenizer = self.tokenizer.tokenizer
        im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        audio_start_token_id = self.text_encoder.config.audio_start_token_id
        user_role_len = len(tokenizer("user\n", add_special_tokens=False).input_ids)

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        last_im_start = torch.where(input_ids == im_start_id, positions, -1).max(dim=1).values
        start = (last_im_start + 1 + user_role_len).unsqueeze(1)
        end = torch.where(input_ids == audio_start_token_id, positions, seq_len - 2).min(dim=1).values.unsqueeze(1)
        mask = (positions >= start) & (positions < end) & (attention_mask == 1)
        return hidden_states[mask]

    def encode_prompt_and_speech(
        self, prompt: str, waveform: np.ndarray | None, audio_end: float
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Qwen2.5-Omni Thinker hidden states of the prompt, and its audio-tower features of the speech."""
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if waveform is not None:
            content.append({"type": "audio", "audio": waveform, "audio_start": 0.0, "audio_end": audio_end})
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]
        chat_text = self.tokenizer.apply_chat_template([conversation], add_generation_prompt=False, tokenize=False)
        audios = None if waveform is None else [waveform[: int(AUDIO_SAMPLE_RATE * audio_end)]]
        inputs = self.tokenizer(
            text=chat_text, audio=audios, return_tensors="pt", padding=True, use_audio_in_video=False
        )
        inputs = inputs.to(self.device).to(self.text_encoder.dtype)
        output = self.text_encoder(**inputs, output_hidden_states=True, return_dict=True)
        prompt_embeds = self._slice_user_text(output.hidden_states[-1], inputs)
        if waveform is None:
            return prompt_embeds, None
        audio_embeds = self.text_encoder.get_audio_features(
            inputs["input_features"], inputs["feature_attention_mask"]
        ).last_hidden_state
        return prompt_embeds, audio_embeds

    def encode_pooled_prompt(self, prompt: str) -> torch.Tensor:
        """CLIP-L pooled embedding of the prompt, ``(1, D)``."""
        inputs = self.tokenizer_2(
            [prompt],
            max_length=CLIP_MAX_LENGTH,
            truncation=True,
            add_special_tokens=True,
            padding="max_length",
            return_tensors="pt",
        ).to(self.device)
        return self.text_encoder_2(**inputs)["pooler_output"]

    def encode_reference(
        self, image: PIL.Image.Image, height: int, width: int, generator: torch.Generator | None
    ) -> torch.Tensor:
        """The reference frame, resized and center-cropped to the canvas, as a scaled
        channel-last latent ``(1, H, W, C)``. The posterior is sampled with the
        request generator, as every other draw is."""
        pixels = self.video_processor.preprocess(resize_and_crop(image, height, width), height=height, width=width)
        pixels = pixels.to(device=self.device, dtype=self.vae.dtype).unsqueeze(2)
        latent = self.vae.encode(pixels).latent_dist.sample(generator).permute(0, 2, 3, 4, 1)
        return (latent * self.vae.config.scaling_factor).squeeze(1)

    def decode_chunk(self, latents: torch.Tensor) -> torch.Tensor:
        """``(T, H, W, C)`` latent -> ``(T*4-3, H*8, W*8, 3)`` uint8 frames: decoded under bf16 autocast as
        the native pipeline decodes, then denormalized and rounded as Diffusers' ``VideoProcessor`` does."""
        images = (latents[None] / self.vae.config.scaling_factor).permute(0, 4, 1, 2, 3)
        device_type = latents.device.type
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
            decoded = self.vae.decode(images.to(self.vae.dtype)).sample
        video = ((decoded[0].float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
        return video.permute(1, 2, 3, 0).contiguous()

    def _decode_group(self) -> GroupCoordinator | None:
        """The ranks that share this request, when there are several: all of them, unless
        data-parallel ranks serve different requests."""
        parallel = self.od_config.parallel_config
        if not dist.is_initialized() or parallel.data_parallel_size > 1 or parallel.hsdp_data_parallel:
            return None
        group = get_world_group()
        return group if group.world_size > 1 else None

    def decode_video(self, latent_chunks: list[torch.Tensor]) -> torch.Tensor:
        """The frames of every chunk, ``(T, H, W, 3)`` uint8 on the CPU.

        When several ranks share the request, rank ``r`` decodes chunks ``r, r + N, ...``
        and sends them to rank 0, the only rank whose output is returned; the other ranks
        return no frames. The ranks agree on the outcome before any frame is sent, and the
        frames travel from host memory over the CPU group, so the transfer needs no device
        memory.

        Raises:
            torch.OutOfMemoryError: on every rank, if the decode ran out of memory on a rank.
            RuntimeError: on every rank, if the decode failed otherwise on a rank.
        """
        group = self._decode_group()
        if group is None:
            return torch.cat([self.decode_chunk(latents).cpu() for latents in latent_chunks])
        rank, world_size = group.rank_in_group, group.world_size
        frames, height, width, _ = latent_chunks[0].shape
        chunk_frames = (frames - 1) * TEMPORAL_COMPRESSION_RATIO + 1
        total_frames = chunk_frames * len(latent_chunks) if rank == 0 else 0
        shape = (total_frames, height * SPATIAL_COMPRESSION_RATIO, width * SPATIAL_COMPRESSION_RATIO, 3)
        with sync_stage_errors("Kandinsky S2V decode", group.cpu_group, torch.zeros((), dtype=torch.int32)):
            output = torch.empty(shape, dtype=torch.uint8, device="cpu")
            if rank == 0:
                chunks = output.split(chunk_frames)
                for k in range(0, len(latent_chunks), world_size):
                    chunks[k].copy_(self.decode_chunk(latent_chunks[k]))
            else:
                pending = [self.decode_chunk(chunk).cpu() for chunk in latent_chunks[rank::world_size]]

        if rank == 0:
            for k, chunk in enumerate(chunks):
                owner = k % world_size
                if owner != 0:
                    dist.recv(chunk, src=group.ranks[owner], group=group.cpu_group)
        else:
            for chunk in pending:
                dist.send(chunk, dst=group.ranks[0], group=group.cpu_group)
        return output

    def _load_speech(self, audio: str | np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """The track at the encoder's 16 kHz, and at its own rate for the output video.

        A file is decoded twice: resampled for the encoder, and at its own rate for
        the output video's audio track. A waveform is taken as 16 kHz for both.
        """
        if isinstance(audio, np.ndarray):
            waveform = audio.astype(np.float32, copy=False)
            return waveform, waveform, AUDIO_SAMPLE_RATE
        waveform, _ = load_audio(audio, sr=AUDIO_SAMPLE_RATE, mono=True)
        speech, speech_rate = load_audio(audio, sr=None, mono=True)
        return waveform.astype(np.float32, copy=False), speech.astype(np.float32, copy=False), int(speech_rate)

    def _transformer_inputs(
        self, prompt_embeds: torch.Tensor, pooled: torch.Tensor, reference: torch.Tensor, num_frames: int
    ) -> TransformerInputs:
        """The DiT inputs every chunk and step shares; the reference frame is cut to whole patches,
        which sets the latent grid."""
        patch_size = self.transformer.patch_size
        reference = reference[:, : align(reference.shape[1], patch_size[1]), : align(reference.shape[2], patch_size[2])]
        grid_h, grid_w = reference.shape[1] // patch_size[1], reference.shape[2] // patch_size[2]
        device = self.device
        return TransformerInputs(
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled,
            text_rope_pos=torch.arange(prompt_embeds.shape[0], device=device),
            reference_hidden_states=reference,
            visual_rope_pos=[
                torch.arange(num_frames, device=device),
                torch.arange(grid_h, device=device),
                torch.arange(grid_w, device=device),
            ],
            reference_rope_pos=[
                torch.full((1,), self.transformer.index_rope_ref_image, device=device),
                torch.arange(grid_h, device=device),
                torch.arange(grid_w, device=device),
            ],
            scale_factor=ROPE_SCALE_FACTOR,
        )

    def _denoise_chunk(
        self,
        latents: torch.Tensor,
        inputs: TransformerInputs,
        num_inference_steps: int,
        dtype: torch.dtype,
        progress_bar: tqdm,
        negative: tuple[torch.Tensor, torch.Tensor] | None = None,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Denoise one chunk with Euler or PiFlow.

        The latents stay fp32 and only the DiT runs in ``dtype``; the prediction
        goes to the scheduler in fp32 so it does not hand back bf16 latents.
        """
        if self.is_base:
            grid = torch.linspace(1.0, 0.0, num_inference_steps, dtype=torch.float32, device="cpu")[:-1]
            self.scheduler.set_timesteps(sigmas=grid.numpy(), device=latents.device)
        else:
            self.scheduler.set_timesteps(num_inference_steps, device=latents.device)
        if negative is not None:
            unconditional = inputs.copy()
            unconditional.update(
                encoder_hidden_states=negative[0],
                pooled_projections=negative[1],
                text_rope_pos=torch.arange(negative[0].shape[0], device=latents.device),
                audio_hidden_states=torch.zeros_like(inputs["audio_hidden_states"]),
            )
        for t in self.scheduler.timesteps:
            noise_pred = self.transformer(
                hidden_states=latents.to(dtype), timestep=t.expand(1).to(latents.dtype), **inputs
            )
            if negative is not None:
                uncond = self.transformer(
                    hidden_states=latents.to(dtype), timestep=t.expand(1).to(latents.dtype), **unconditional
                )
                noise_pred = uncond + guidance_scale * (noise_pred - uncond)
            latents = self.scheduler.step(noise_pred.float(), t, latents, return_dict=False)[0]
            progress_bar.update()
        return latents

    @torch.no_grad()
    def forward(self, req: DiffusionRequestBatch) -> DiffusionOutput:
        """Generates the chunks one after another, each conditioned on the memory of the
        ones before it, then decodes them and trims the video to the speech.

        The request was validated by the pre-process function.

        Args:
            req: one request: the reference image and speech track in the prompt's
                ``multi_modal_data``, and its sampling parameters.

        Returns:
            The ``(1, T, H, W, 3)`` uint8 video (no frames on ranks other than 0), with
            the speech track and its sample rate as audio.

        Raises:
            OmniClientError: if the speech is shorter than one frame or longer than the
                speech encoder takes, or the prompt encodes to too many tokens.
            ValueError: for more than one prompt, or if the speech encoder returns too few tokens.
            torch.OutOfMemoryError: on every rank, if the decode ran out of memory on a rank.
            RuntimeError: on every rank, if the decode failed otherwise on a rank.
        """
        if len(req.prompts) != 1:
            raise ValueError("Kandinsky S2V takes one prompt per request.")
        prompt_data = req.prompts[0]
        sampling_params = req.sampling_params
        multi_modal_data = prompt_data.get("multi_modal_data") or {}
        image = multi_modal_data["image"]
        image = image[0] if isinstance(image, list) else image
        image = (PIL.Image.open(image) if isinstance(image, str) else image).convert("RGB")
        audio = multi_modal_data["audio"]
        audio = audio[0] if isinstance(audio, list) else audio
        prompt = _prompt_text(prompt_data)
        num_inference_steps = sampling_params.num_inference_steps
        if sampling_params.height is not None:
            height, width = sampling_params.height, sampling_params.width
        else:
            height, width = select_resolution(image)

        generator = req.collate_request_generators(1, None)
        if isinstance(generator, list):
            generator = generator[0]

        waveform, speech, speech_rate = self._load_speech(audio)
        if waveform.shape[0] < AUDIO_SAMPLE_RATE // FPS:
            raise OmniClientError("The speech track is shorter than one video frame.")
        track_seconds = waveform.shape[0] / AUDIO_SAMPLE_RATE
        num_chunks = plan_num_chunks(track_seconds)
        target_seconds = num_chunks * chunk_seconds()
        extractor = self.tokenizer.feature_extractor
        max_seconds = extractor.n_samples / extractor.sampling_rate
        if target_seconds > max_seconds + 0.01:
            raise OmniClientError(
                f"{track_seconds:.1f} s of speech needs {num_chunks} chunks ({target_seconds:g} s), but the "
                f"speech encoder truncates at {max_seconds:g} s; trim the track."
            )

        dtype = self.transformer.visual_transformer_blocks[0].self_attention.to_query.weight.dtype
        prompt_embeds, audio_embeds = self.encode_prompt_and_speech(
            prompt, pad_waveform_with_silence(waveform, target_seconds), target_seconds
        )
        if prompt_embeds.shape[0] > self.transformer.text_rope_max_pos:
            raise OmniClientError(
                f"The prompt encodes to {prompt_embeds.shape[0]} tokens; at most "
                f"{self.transformer.text_rope_max_pos} are supported."
            )
        expected_tokens = round(target_seconds * AUDIO_TOKENS_PER_SECOND)
        assert audio_embeds is not None
        if audio_embeds.shape[0] < expected_tokens * AUDIO_TOKEN_TOLERANCE:
            raise ValueError(
                f"The speech encoder returned {audio_embeds.shape[0]} tokens for {target_seconds:.1f} s, "
                f"expected about {expected_tokens}."
            )
        pooled = self.encode_pooled_prompt(prompt)
        negative = None
        guidance = sampling_params.guidance_scale if self.is_base else 1.0
        if guidance is None:
            guidance = 3.0
        if guidance != 1.0:
            text = prompt_data.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT
            neg_embeds, _ = self.encode_prompt_and_speech(text, None, 0.0)
            if neg_embeds.shape[0] > self.transformer.text_rope_max_pos:
                raise OmniClientError("Kandinsky S2V negative prompt exceeds the text context.")
            negative = (neg_embeds.to(dtype), self.encode_pooled_prompt(text).to(dtype))
        reference = self.encode_reference(image, height, width, generator)

        inputs = self._transformer_inputs(
            prompt_embeds.to(dtype), pooled.to(dtype), reference.to(dtype), NUM_LATENT_FRAMES
        )
        _, latent_h, latent_w, _ = inputs["reference_hidden_states"].shape
        audio_chunks = split_audio_embeds(audio_embeds.to(dtype), num_chunks)
        memory = init_memory(self.transformer, latent_h, latent_w, self.device)
        latent_chunks = []
        with self.progress_bar(total=num_chunks * (num_inference_steps - int(self.is_base))) as progress_bar:
            for k in range(num_chunks):
                chunk_audio = audio_chunks[k]
                latents = randn_tensor(
                    (NUM_LATENT_FRAMES, latent_h, latent_w, self.transformer.in_visual_dim),
                    generator=generator,
                    device=self.device,
                    dtype=torch.float32,
                )
                chunk_inputs = TransformerInputs(
                    **inputs,
                    audio_hidden_states=chunk_audio,
                    memory_hidden_states=tuple(m.to(dtype) for m in reversed(memory)),
                    memory_rope_pos=tuple(reversed(memory_rope_pos(self.transformer, memory, self.device))),
                    audio_rope_pos=audio_rope_pos(chunk_audio.shape[0], NUM_LATENT_FRAMES, self.device),
                )
                latents = self._denoise_chunk(
                    latents, chunk_inputs, num_inference_steps, dtype, progress_bar, negative, guidance
                )
                latent_chunks.append(latents)
                if k + 1 < num_chunks:
                    memory = roll_memory(self.transformer, latents)

        if current_omni_platform.is_available():
            current_omni_platform.empty_cache()
        frames = self.decode_video(latent_chunks)
        video = frames[None, : min(frames.shape[0], int(track_seconds * FPS))].numpy()
        return DiffusionOutput(output={"video": video, "audio": speech, "audio_sample_rate": speech_rate})

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Loads the transformer checkpoint; the other components load in ``__init__``."""
        return AutoWeightsLoader(self).load_weights(weights)


__all__ = [
    "KandinskyS2VPipeline",
    "get_kandinsky_s2v_post_process_func",
    "get_kandinsky_s2v_pre_process_func",
]
