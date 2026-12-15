# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build single-turn requests for the multimodal offline chat examples."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from vllm.assets.audio import AudioAsset
from vllm.assets.image import ImageAsset
from vllm.assets.video import VideoAsset, video_get_metadata, video_to_ndarrays
from vllm.multimodal.image import convert_image_mode
from vllm.multimodal.media.audio import load_audio

from vllm_omni.inputs.data import OmniTextPrompt

_QWEN_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
_MINICPM_SYSTEM = (
    "You are MiniCPM-o, a helpful multimodal assistant that can "
    "understand images, audio and video, and respond in text and speech."
)

_PLACEHOLDERS = {
    "qwen2_5_omni": {
        "audio": "<|audio_bos|><|AUDIO|><|audio_eos|>",
        "image": "<|vision_bos|><|IMAGE|><|vision_eos|>",
        "video": "<|vision_bos|><|VIDEO|><|vision_eos|>",
    },
    "qwen3_omni_moe": {
        "audio": "<|audio_start|><|audio_pad|><|audio_end|>",
        "image": "<|vision_start|><|image_pad|><|vision_end|>",
        "video": "<|vision_start|><|video_pad|><|vision_end|>",
    },
    "minicpmo": {
        "audio": "(<audio>./</audio>)\n",
        "image": "(<image>./</image>)\n",
        "video": "(<video>./</video>)\n",
    },
}

_QUERIES: dict[str, tuple[tuple[str, ...], str]] = {
    "text": ((), "Explain the system architecture for a scalable audio generation pipeline. Answer in 15 words."),
    "use_audio": (("audio",), "What is the content of this audio?"),
    "use_image": (("image",), "What is the content of this image?"),
    "use_video": (("video",), "Why is this video funny?"),
    "use_multi_audios": (("audio", "audio"), "Are these two audio clips the same?"),
    "use_mixed_modalities": (
        ("audio", "image", "video"),
        "What is recited in the audio? What is the content of this image? Why is this video funny?",
    ),
    "use_audio_in_video": (("video",), "Describe the content of the video, then convert what the baby say into text."),
}
QUERY_TYPES = tuple(_QUERIES)
_MODEL_QUESTIONS = {
    ("minicpmo", "text"): "Say hello, then introduce vLLM-Omni in one sentence.",
    ("qwen3_omni_moe", "use_audio_in_video"): (
        "Describe the content of the video in details, then convert what the baby say into text."
    ),
}


def _read_audio(path: str, sampling_rate: int) -> tuple[np.ndarray, float]:
    waveform, rate = load_audio(path, sr=sampling_rate)
    return waveform.astype(np.float32, copy=False), rate


def build_multimodal_prompt(
    model_type: str,
    query_type: str,
    *,
    question: str | None = None,
    audio_path: str | None = None,
    image_path: str | None = None,
    video_path: str | None = None,
    num_frames: int = 16,
    sampling_rate: int = 16000,
    use_tts: bool = True,
) -> OmniTextPrompt:
    """Render the example's single ChatML turn without loading a second model processor."""
    modalities, default_question = _QUERIES[query_type]
    placeholders = _PLACEHOLDERS[model_type]
    minicpm = model_type == "minicpmo"
    video_audio = query_type == "use_audio_in_video"
    if minicpm and video_audio:
        raise ValueError("The MiniCPM-o example does not support use_audio_in_video")
    if question is None:
        question = _MODEL_QUESTIONS.get((model_type, query_type), default_question)
    media_prefix = "".join(placeholders[modality] for modality in modalities)
    system = _MINICPM_SYSTEM if minicpm else _QWEN_SYSTEM
    assistant_prefix = "<|tts_bos|>" if minicpm and use_tts else ""
    prompt = OmniTextPrompt(
        prompt=(
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{media_prefix}{question}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        ),
    )
    for modality, path in (("video", video_path), ("image", image_path), ("audio", audio_path)):
        if modality in modalities and path and not Path(path).is_file():
            raise FileNotFoundError(f"{modality.capitalize()} file not found: {path}")

    media: dict[str, object] = {}
    if "video" in modalities:
        if video_path:
            frames = video_to_ndarrays(video_path, num_frames=num_frames)
            media["video"] = frames if minicpm else (frames, video_get_metadata(video_path, num_frames=num_frames))
            if video_audio:
                media["audio"] = _read_audio(video_path, sampling_rate)
        else:
            asset = VideoAsset(name="baby_reading", num_frames=num_frames)
            media["video"] = asset.np_ndarrays if minicpm else (asset.np_ndarrays, asset.metadata)
            if video_audio:
                media["audio"] = (asset.get_audio(sampling_rate=sampling_rate), sampling_rate)
        if video_audio:
            prompt["mm_processor_kwargs"] = {"use_audio_in_video": True}

    if "image" in modalities:
        if image_path:
            with Image.open(image_path) as image:
                image.load()
                media["image"] = convert_image_mode(image, "RGB")
        else:
            media["image"] = convert_image_mode(ImageAsset("cherry_blossom").pil_image, "RGB")

    if "audio" in modalities:
        two_clips = query_type == "use_multi_audios"
        if audio_path:
            audio = _read_audio(audio_path, sampling_rate)
        else:
            audio = AudioAsset("winning_call" if two_clips else "mary_had_lamb").audio_and_sample_rate
        media["audio"] = [audio, AudioAsset("mary_had_lamb").audio_and_sample_rate] if two_clips else audio
    if media:
        prompt["multi_modal_data"] = media
    return prompt
