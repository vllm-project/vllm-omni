# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import concurrent.futures
import os
from contextlib import ExitStack
from typing import NamedTuple

import requests
from openai import OpenAI
from vllm.assets.audio import AudioAsset

from vllm_omni.utils.pcm_wave import open_streaming_wav
from vllm_omni.utils.tracking_parser import TrackingArgumentParser


class QueryResult(NamedTuple):
    inputs: dict
    limit_mm_per_prompt: dict[str, int]


def make_audio_output_filename(request_id: str | None, index: int) -> str:
    """Build a stable output filename using request ID when available."""
    if not request_id:
        request_id = f"unknown_{index}"
    safe_request_id = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in request_id)
    return f"audio_{safe_request_id}_{index}.wav"


def encode_base64_content_from_url(content_url: str) -> str:
    """Encode a content retrieved from a remote url to base64 format."""

    with requests.get(content_url) as response:
        response.raise_for_status()
        result = base64.b64encode(response.content).decode("utf-8")

    return result


def encode_base64_content_from_file(file_path: str) -> str:
    """Encode a local file to base64 format."""
    with open(file_path, "rb") as f:
        content = f.read()
        result = base64.b64encode(content).decode("utf-8")
    return result


def get_video_url_from_path(video_path: str | None) -> str:
    """Convert a video path (local file or URL) to a video URL format for the API.

    If video_path is None or empty, returns the default URL.
    If video_path is a local file path, encodes it to base64 data URL.
    If video_path is a URL, returns it as-is.
    """
    if not video_path:
        # Default video URL
        return "https://huggingface.co/datasets/raushan-testing-hf/videos-test/resolve/main/sample_demo_1.mp4"

    # Check if it's a URL (starts with http:// or https://)
    if video_path.startswith(("http://", "https://")):
        return video_path

    # Otherwise, treat it as a local file path
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Detect video MIME type from file extension
    video_path_lower = video_path.lower()
    if video_path_lower.endswith(".mp4"):
        mime_type = "video/mp4"
    elif video_path_lower.endswith(".webm"):
        mime_type = "video/webm"
    elif video_path_lower.endswith(".mov"):
        mime_type = "video/quicktime"
    elif video_path_lower.endswith(".avi"):
        mime_type = "video/x-msvideo"
    elif video_path_lower.endswith(".mkv"):
        mime_type = "video/x-matroska"
    else:
        # Default to mp4 if extension is unknown
        mime_type = "video/mp4"

    video_base64 = encode_base64_content_from_file(video_path)
    return f"data:{mime_type};base64,{video_base64}"


def get_image_url_from_path(image_path: str | None) -> str:
    """Convert an image path (local file or URL) to an image URL format for the API.

    If image_path is None or empty, returns the default URL.
    If image_path is a local file path, encodes it to base64 data URL.
    If image_path is a URL, returns it as-is.
    """
    if not image_path:
        # Default image URL
        return "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/cherry_blossom.jpg"

    # Check if it's a URL (starts with http:// or https://)
    if image_path.startswith(("http://", "https://")):
        return image_path

    # Otherwise, treat it as a local file path
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # Detect image MIME type from file extension
    image_path_lower = image_path.lower()
    if image_path_lower.endswith((".jpg", ".jpeg")):
        mime_type = "image/jpeg"
    elif image_path_lower.endswith(".png"):
        mime_type = "image/png"
    elif image_path_lower.endswith(".gif"):
        mime_type = "image/gif"
    elif image_path_lower.endswith(".webp"):
        mime_type = "image/webp"
    else:
        # Default to jpeg if extension is unknown
        mime_type = "image/jpeg"

    image_base64 = encode_base64_content_from_file(image_path)
    return f"data:{mime_type};base64,{image_base64}"


def get_audio_url_from_path(audio_path: str | None) -> str:
    """Convert an audio path (local file or URL) to an audio URL format for the API.

    If audio_path is None or empty, returns the default URL.
    If audio_path is a local file path, encodes it to base64 data URL.
    If audio_path is a URL, returns it as-is.
    """
    if not audio_path:
        # Default audio URL
        return AudioAsset("mary_had_lamb").url

    # Check if it's a URL (starts with http:// or https://)
    if audio_path.startswith(("http://", "https://")):
        return audio_path

    # Otherwise, treat it as a local file path
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Detect audio MIME type from file extension
    audio_path_lower = audio_path.lower()
    if audio_path_lower.endswith((".mp3", ".mpeg")):
        mime_type = "audio/mpeg"
    elif audio_path_lower.endswith(".wav"):
        mime_type = "audio/wav"
    elif audio_path_lower.endswith(".ogg"):
        mime_type = "audio/ogg"
    elif audio_path_lower.endswith(".flac"):
        mime_type = "audio/flac"
    elif audio_path_lower.endswith(".m4a"):
        mime_type = "audio/mp4"
    else:
        # Default to wav if extension is unknown
        mime_type = "audio/wav"

    audio_base64 = encode_base64_content_from_file(audio_path)
    return f"data:{mime_type};base64,{audio_base64}"


def get_system_prompt():
    return {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": (
                    "You are Qwen, a virtual human developed by the Qwen Team, "
                    "Alibaba Group, capable of perceiving auditory and visual inputs, "
                    "as well as generating text and speech."
                ),
            }
        ],
    }


def _parse_csv_arg(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _build_prompt_for_query_type(
    query_type: str,
    custom_prompt: str | None,
    video_path: str | None,
    image_path: str | None,
    audio_path: str | None,
):
    query_func = query_map[query_type]
    if query_type == "use_video":
        return query_func(video_path=video_path, custom_prompt=custom_prompt)
    if query_type == "use_image":
        return query_func(image_path=image_path, custom_prompt=custom_prompt)
    if query_type == "use_audio":
        return query_func(audio_path=audio_path, custom_prompt=custom_prompt)
    if query_type == "text":
        return query_func(custom_prompt=custom_prompt)
    if query_type == "use_audio_in_video":
        return query_func(video_path=video_path, custom_prompt=custom_prompt)
    if query_type == "use_mixed_modalities":
        return query_func(
            video_path=video_path,
            image_path=image_path,
            audio_path=audio_path,
            custom_prompt=custom_prompt,
        )
    # use_multi_audios
    return query_func(custom_prompt=custom_prompt)


def get_text_query(custom_prompt: str | None = None):
    question = (
        custom_prompt or "Explain the system architecture for a scalable audio generation pipeline. Answer in 15 words."
    )
    prompt = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": f"{question}",
            }
        ],
    }
    return prompt


default_system = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba "
    "Group, capable of perceiving auditory and visual inputs, as well as "
    "generating text and speech."
)


def get_video_query(video_path: str | None = None, custom_prompt: str | None = None):
    question = custom_prompt or "Why is this video funny?"
    video_url = get_video_url_from_path(video_path)
    prompt = {
        "role": "user",
        "content": [
            {
                "type": "video_url",
                "video_url": {"url": video_url},
            },
            {
                "type": "text",
                "text": f"{question}",
            },
        ],
    }
    return prompt


def get_image_query(image_path: str | None = None, custom_prompt: str | None = None):
    question = custom_prompt or "What is the content of this image?"
    image_url = get_image_url_from_path(image_path)
    prompt = {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": image_url},
            },
            {
                "type": "text",
                "text": f"{question}",
            },
        ],
    }
    return prompt


def get_audio_query(audio_path: str | None = None, custom_prompt: str | None = None):
    question = custom_prompt or "What is the content of this audio?"
    audio_url = get_audio_url_from_path(audio_path)
    prompt = {
        "role": "user",
        "content": [
            {
                "type": "audio_url",
                "audio_url": {"url": audio_url},
            },
            {
                "type": "text",
                "text": f"{question}",
            },
        ],
    }
    return prompt


def get_mixed_modalities_query(
    video_path: str | None = None,
    image_path: str | None = None,
    audio_path: str | None = None,
    custom_prompt: str | None = None,
):
    """
    Online-friendly multimodal user message:
    - Uses URLs (or base64 data URLs) for audio / image / video.
    - Returns the OpenAI-style message dict directly (not the offline QueryResult).
    """
    question = (
        custom_prompt or "What is recited in the audio? What is the content of this image? Why is this video funny?"
    )

    audio_url = get_audio_url_from_path(audio_path)
    image_url = get_image_url_from_path(image_path)
    video_url = get_video_url_from_path(video_path)

    return {
        "role": "user",
        "content": [
            {"type": "audio_url", "audio_url": {"url": audio_url}},
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "video_url", "video_url": {"url": video_url}},
            {"type": "text", "text": question},
        ],
    }


def get_multi_audios_query(custom_prompt: str | None = None):
    """
    Online-friendly two-audio comparison request.
    - Encodes both audio clips as URLs (or data URLs).
    - Returns the OpenAI-style message dict.
    """
    question = custom_prompt or "Are these two audio clips the same?"
    # Use default demo clips; you can point to your own via --audio-path if needed.
    audio_url_1 = get_audio_url_from_path(AudioAsset("winning_call").url)
    audio_url_2 = get_audio_url_from_path(AudioAsset("mary_had_lamb").url)

    return {
        "role": "user",
        "content": [
            {"type": "audio_url", "audio_url": {"url": audio_url_1}},
            {"type": "audio_url", "audio_url": {"url": audio_url_2}},
            {"type": "text", "text": question},
        ],
    }


def get_use_audio_in_video_query(
    video_path: str | None = None,
    custom_prompt: str | None = None,
):
    """Query for use_audio_in_video mode.

    When use_audio_in_video=True, audio is automatically extracted from the video
    by the server. Do NOT send a separate audio_url - this would cause a mismatch
    between the number of audio and video items.
    """
    question = custom_prompt or (
        "Describe the content of the video in details, then convert what the baby say into text."
    )
    video_url = get_video_url_from_path(video_path)
    # Note: audio is extracted from video automatically when use_audio_in_video=True
    # Do not include a separate audio_url here
    return {
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": video_url}},
            {"type": "text", "text": question},
        ],
    }


query_map = {
    "text": get_text_query,
    "use_audio": get_audio_query,
    "use_image": get_image_query,
    "use_video": get_video_query,
    "use_mixed_modalities": get_mixed_modalities_query,
    "use_multi_audios": get_multi_audios_query,
    "use_audio_in_video": get_use_audio_in_video_query,
}


def run_multimodal_generation(args, client: OpenAI) -> None:
    model_name = args.model

    # Get paths and custom prompt from args
    video_path = getattr(args, "video_path", None)
    image_path = getattr(args, "image_path", None)
    audio_path = getattr(args, "audio_path", None)
    custom_prompt = getattr(args, "prompt", None)

    if args.modalities is not None:
        output_modalities = args.modalities.split(",")
    else:
        output_modalities = None

    # Test multiple concurrent completions
    num_concurrent_requests = args.num_concurrent_requests
    prompt_list = _parse_csv_arg(getattr(args, "prompts", None))
    speaker_list = _parse_csv_arg(getattr(args, "speakers", None))

    request_payloads = []
    for idx in range(num_concurrent_requests):
        per_req_prompt = (
            prompt_list[idx]
            if idx < len(prompt_list)
            else (custom_prompt if idx == 0 or not prompt_list else prompt_list[-1])
        )
        per_req_speaker = (
            speaker_list[idx]
            if idx < len(speaker_list)
            else (args.speaker if idx == 0 or not speaker_list else speaker_list[-1])
        )
        prompt = _build_prompt_for_query_type(
            query_type=args.query_type,
            custom_prompt=per_req_prompt,
            video_path=video_path,
            image_path=image_path,
            audio_path=audio_path,
        )
        extra_body = {
            # Optional; defaults come from the resolved pipeline and deploy config.
        }
        if args.query_type == "use_audio_in_video":
            extra_body["mm_processor_kwargs"] = {"use_audio_in_video": True}
        if per_req_speaker and per_req_speaker.strip():
            extra_body["speaker"] = per_req_speaker.strip()
        request_payloads.append({"prompt": prompt, "extra_body": extra_body})

    sampling_options: dict[str, int | float] = {}
    seed = getattr(args, "seed", None)
    temperature = getattr(args, "temperature", None)
    if seed is not None:
        sampling_options["seed"] = seed
    if temperature is not None:
        sampling_options["temperature"] = temperature

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_concurrent_requests) as executor:
        # Submit multiple completion requests concurrently
        futures = [
            executor.submit(
                client.chat.completions.create,
                messages=[
                    get_system_prompt(),
                    payload["prompt"],
                ],
                model=model_name,
                modalities=output_modalities,
                extra_body=payload["extra_body"],
                stream=args.stream,
                **sampling_options,
            )
            for payload in request_payloads
        ]

        # Wait for all requests to complete and collect results
        chat_completions = [future.result() for future in concurrent.futures.as_completed(futures)]

    assert len(chat_completions) == num_concurrent_requests
    count = 0
    if not args.stream:
        # Verify all completions succeeded
        for chat_completion in chat_completions:
            request_id = getattr(chat_completion, "id", None)
            for choice in chat_completion.choices:
                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason is not None:
                    print(f"Chat completion finish reason: {finish_reason}")
                if choice.message.audio:
                    audio_data = base64.b64decode(choice.message.audio.data)
                    audio_file_path = make_audio_output_filename(request_id=request_id, index=count)
                    with open(audio_file_path, "wb") as f:
                        f.write(audio_data)
                    print(f"Audio saved to {audio_file_path}")
                    count += 1
                # A choice can contain both audio and text.
                if choice.message.content:
                    print("Chat completion output from text:", choice.message.content)
    else:
        printed_content = False
        for chat_completion in chat_completions:
            # Each choice is one WAV stream: its first audio chunk contains
            # the header and later chunks contain PCM for the same file.
            audio_files = {}
            with ExitStack() as audio_stack:
                for chunk in chat_completion:
                    for choice in chunk.choices:
                        if hasattr(choice, "delta"):
                            content = getattr(choice.delta, "content", None)
                        else:
                            content = None

                        if getattr(chunk, "modality", None) == "audio" and content:
                            audio_data = base64.b64decode(content)
                            if choice.index not in audio_files:
                                request_id = getattr(chunk, "id", None)
                                audio_file_path = make_audio_output_filename(request_id=request_id, index=count)
                                audio_files[choice.index] = audio_stack.enter_context(
                                    open_streaming_wav(audio_file_path)
                                )
                                print(f"\nAudio saved to {audio_file_path}")
                                count += 1
                            audio_files[choice.index].write(audio_data)

                        elif getattr(chunk, "modality", None) == "text":
                            if not printed_content:
                                printed_content = True
                                print("\ncontent:", end="", flush=True)
                            print(content, end="", flush=True)


def parse_args():
    parser = TrackingArgumentParser(description="Demo on using vLLM for offline inference with audio language models")
    parser.add_argument(
        "--query-type",
        "-q",
        type=str,
        default="use_audio_in_video",
        choices=query_map.keys(),
        help="Query type.",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        help="Model Name / Path",
    )
    parser.add_argument(
        "--video-path",
        "-v",
        type=str,
        default=None,
        help="Path to local video file or URL. If not provided and query-type is 'use_video', uses default video URL.",
    )
    parser.add_argument(
        "--image-path",
        "-i",
        type=str,
        default=None,
        help="Path to local image file or URL. If not provided and query-type is 'use_image', uses default image URL.",
    )
    parser.add_argument(
        "--audio-path",
        "-a",
        type=str,
        default=None,
        help="Path to local audio file or URL. If not provided and query-type is 'use_audio', uses default audio URL.",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        default=None,
        help="Custom text prompt/question to use instead of the default prompt for the selected query type.",
    )
    parser.add_argument(
        "--modalities",
        type=str,
        default=None,
        help="Output modalities to use for the prompts.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the response.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional sampling seed. Omitted by default so the server controls sampling behavior.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature. Omitted by default so the server controls sampling behavior.",
    )
    parser.add_argument(
        "--num-concurrent-requests",
        type=int,
        default=1,
        help="Number of concurrent requests to send. Default is 1.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8091,
        help="Port of the vLLM Omni API server.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Host/IP of the vLLM Omni API server.",
    )
    parser.add_argument(
        "--speaker",
        type=str,
        default=None,
        help="TTS speaker/voice for audio output (e.g. Ethan, Vivian). Passed via extra_body to the talker stage.",
    )
    parser.add_argument(
        "--speakers",
        type=str,
        default=None,
        help=(
            "Comma-separated speakers for concurrent requests, e.g. "
            "'Ethan,Vivian,Ryan'. Overrides --speaker per request."
        ),
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default=None,
        help=(
            "Comma-separated prompts for concurrent requests. "
            "If fewer than --num-concurrent-requests, the last prompt is reused."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    host = args.host
    port = args.port
    openai_api_base = f"http://{host}:{port}/v1"
    client = OpenAI(
        api_key="EMPTY",
        base_url=openai_api_base,
    )
    run_multimodal_generation(args, client)
