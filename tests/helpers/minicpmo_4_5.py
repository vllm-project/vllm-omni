# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Requests shared by tiny and full MiniCPM-o 4.5 integration tests."""

from tests.helpers.media import generate_synthetic_audio, generate_synthetic_image, generate_synthetic_video

TEXT_PROMPT = "What is the capital of China? Answer in 20 words."


def mix_to_audio_request() -> dict:
    audio = generate_synthetic_audio(1, 1, 16000)["np_array"]
    if len(audio.shape) == 2:
        audio = audio.squeeze()
    image = generate_synthetic_image(16, 16)["np_array"]
    video = generate_synthetic_video(24, 24, 20)["np_array"]
    return {
        "prompts": "Describe what is in the image, video, and audio.",
        "audios": (audio, 16000),
        "images": image,
        "videos": video,
        "modalities": ["audio"],
    }


def image_chat_request(model: str) -> dict:
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (224, 224), (255, 0, 0)).save(buffer, format="JPEG")
    image_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": "What color is this image? Answer with one word."},
                ],
            }
        ],
        "stream": True,
        "modalities": ["text"],
        "key_words": {"text": ["red"]},
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
