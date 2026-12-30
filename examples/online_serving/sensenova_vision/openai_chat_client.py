#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
SenseNova-Vision OpenAI-compatible chat client.

Demonstrates the SenseNova-Vision modality matrix against an
``vllm-omni serve`` endpoint.  At minimum the client exercises:

- mixed (caption_generate): caption-conditioned segmentation image
- img2text: image understanding via the OpenAI chat completions API
- text2img: image generation

Usage:
    # Text-to-image
    python openai_chat_client.py --modality text2img \
        --prompt "A cute corgi astronaut on the moon, cinematic" \
        --output sensenova_vision_text2img.png

    # Image understanding (img2text)
    python openai_chat_client.py --modality img2text \
        --image-url /path/to/photo.jpg \
        --prompt "What are the main objects in this scene and their relationships?"

    # Caption-conditioned segmentation image (caption_generate)
    python openai_chat_client.py --modality mixed \
        --image-url /path/to/photo.jpg \
        --output sensenova_vision_mixed.png

    # Image editing (img2img)
    python openai_chat_client.py --modality img2img \
        --image-url /path/to/photo.jpg \
        --prompt "Turn this image into a vibrant cartoon-style illustration." \
        --output sensenova_vision_img2img.png

    # Text-to-text (chat)
    python openai_chat_client.py --modality text2text \
        --prompt "What is the capital of France?"
"""

import argparse
import base64
from pathlib import Path

import requests

CAMERA_POSE_PROMPT = (
    "With the first frame as the reference frame, output the relative pose of"
    " all subsequent frames (excluding the first frame) with respect to the"
    " first frame, following the input order and adhering to the strict format"
    " below:Rotation: Represented by a quaternion in the format"
    " <quat>[x,y,z,w], enclosed in <quat> tags;Translation: Represented by a"
    " unit vector (direction) in the format <offset>[x,y,z], enclosed in"
    " <offset> tags (the vector has no absolute physical meaning, only"
    " directional information);Scale: Represented by a numerical value in the"
    " format <scale>value</scale> tags, where the value denotes the magnitude"
    " of translation (corresponding to the length of the translation unit"
    " vector);Enclose the result of each frame in <frame> tags, with no extra"
    " characters, spaces, or line breaks outside the tags."
)

OCR_PROMPT = (
    "Perform word-level text detection and recognition on the entire image. "
    "Output a structured text list containing every detected word, its bounding "
    "box coordinates with <bbox> format, and the recognized text content."
)

# Keep the HTTP client standalone; contract tests compare these modes with the model.
_MODES = {
    "text2img": "generate",
    "img2img": "edit",
    "img2text": "understanding",
    "text2text": "understanding",
    "img2dense": "dense_perception",
    "dense_detection": "dense_detection",
    "dense_OCR": "dense_OCR",
    "multi-img2text": "understanding",
    "mixed": "caption_generate",
}

_IMAGE_TASKS = {"text2img", "img2img", "img2dense", "mixed"}


def _encode_image(image_url: str) -> str:
    """Encode a local file or URL to a base64 data URI."""
    if Path(image_url).exists():
        with open(image_url, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64_data}"
    return image_url


def _format_prompt(modality: str, prompt: str) -> str:
    """Apply the SenseNova-Vision scaffold required for image generation.

    The server renders text requests. Visual questions select the plain
    SenseNova template via chat_template_kwargs. Image generation bypasses
    chat rendering and needs its control tokens in the request.
    """
    im_start = "<|im_start|>"
    im_end = "<|im_end|>"

    if modality == "mixed":
        # caption_generate needs VAE+ViT conditioning followed by a bare BOS
        # from which the AR stage decodes the complete interleaved caption.
        # This is byte-for-byte the offline formatter's scaffold.
        text = prompt.replace("<image>", "").strip()
        return f"<|fim_middle|>{im_start}{text}{im_end}{im_start}"
    if modality in _IMAGE_TASKS:
        # Serving inserts the conditioning marker for ordinary image edits.
        return f"{im_start}{prompt}{im_end}"
    return prompt


def generate(
    prompt: str,
    server_url: str = "http://localhost:8092",
    image_url: str | list[str] | None = None,
    modality: str = "text2img",
    **kwargs: object,
) -> tuple[bytes | None, str | None]:
    """Send a request to the SenseNova-Vision server.

    Standard controls stay at the request root. SenseNova-specific options
    travel in extra_args, including the single-stage text limit.

    Returns:
        ``(image_bytes, text)``. Exactly one is non-None. The ``mixed``
        (``caption_generate``) mode requests the image because OpenAI serving
        does not serialize the intermediate caption alongside an image.
    """
    content = [{"type": "text", "text": _format_prompt(modality, prompt)}]

    image_urls = [image_url] if isinstance(image_url, str) else (image_url or [])
    for url in image_urls:
        content.append({"type": "image_url", "image_url": {"url": _encode_image(url)}})

    messages = [{"role": "user", "content": content}]
    payload: dict = {"messages": messages}

    # Mixed requests return the segmentation image, not a text-only response.
    payload["modalities"] = ["image" if modality in _IMAGE_TASKS else "text"]

    extras = dict(kwargs.pop("extra_args", None) or {})
    for key, val in kwargs.items():
        if val is None:
            continue
        if key in {"cfg_text_scale", "cfg_img_scale", "timestep_shift", "max_think_tokens"}:
            extras[key] = val
        else:
            payload[key] = val

    # Stage 0 uses the OpenAI budget; the local decoder reads extra_args.
    if modality in _IMAGE_TASKS and modality != "mixed":
        payload.pop("max_completion_tokens", None)
        payload["max_tokens"] = 1
    elif "max_completion_tokens" not in payload and extras.get("max_think_tokens") is not None:
        payload.setdefault("max_tokens", extras["max_think_tokens"])

    if modality in {"img2text", "multi-img2text", "dense_detection", "dense_OCR"}:
        payload["chat_template_kwargs"] = {**(payload.get("chat_template_kwargs") or {}), "sensenova_plain": True}
        if modality == "multi-img2text":
            payload["mm_processor_kwargs"] = {**(payload.get("mm_processor_kwargs") or {}), "camera_pose": True}
        if modality == "dense_OCR" and "max_completion_tokens" not in payload:
            payload.setdefault("max_tokens", 20000)

    payload["extra_args"] = {**extras, "sensenova_vision_mode": _MODES[modality]}

    try:
        print(f"Sending {modality} request to {server_url}...")
        response = requests.post(
            f"{server_url}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=600,
        )
        response.raise_for_status()
        data = response.json()

        metrics = data.get("metrics") or {}
        think_text = metrics.get("think_text")
        if think_text:
            print(f"\n[Think]\n{think_text}\n")

        image_bytes: bytes | None = None
        text: str | None = None

        choices = data.get("choices", [])
        for choice in choices:
            choice_content = choice.get("message", {}).get("content")
            if isinstance(choice_content, list):
                for item in choice_content:
                    if isinstance(item, dict) and "image_url" in item:
                        img_url_str = item["image_url"].get("url", "")
                        if img_url_str.startswith("data:image"):
                            _, b64_data = img_url_str.split(",", 1)
                            image_bytes = base64.b64decode(b64_data)
                    elif isinstance(item, dict) and item.get("type") == "text":
                        text = item.get("text") or text
            elif isinstance(choice_content, str) and choice_content:
                text = choice_content

        return image_bytes, text

    except Exception as e:
        print(f"Error: {e}")
        return None, None


def main():
    parser = argparse.ArgumentParser(description="SenseNova-Vision multimodal chat client")
    parser.add_argument("--prompt", "-p", default=None, help="Text prompt (official per-mode default if omitted)")
    parser.add_argument("--output", "-o", default="sensenova_vision_output.png", help="Output file (for image results)")
    parser.add_argument("--text-output", type=Path, help="Optional file for text-only results")
    parser.add_argument("--server", "-s", default="http://localhost:8092", help="Server URL")
    parser.add_argument("--image-url", "-i", nargs="+", help="Input image URL(s) or local path(s)")
    parser.add_argument(
        "--modality",
        "-m",
        default="text2img",
        choices=sorted(_MODES),
        help="Task modality",
    )
    parser.add_argument(
        "--dense-task",
        choices=["depth", "normal", "segmentation"],
        default="depth",
        help="Dense prediction task (used with --modality img2dense).",
    )
    # Standard generation parameters
    parser.add_argument(
        "--height", type=int, help="Output height (defaults to 1024 for text2img, otherwise inferred from the input)"
    )
    parser.add_argument(
        "--width", type=int, help="Output width (defaults to 1024 for text2img, otherwise inferred from the input)"
    )
    parser.add_argument("--num-steps", type=int, default=50, help="Inference steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    # Model-specific parameters forwarded via extra_args.
    parser.add_argument("--cfg-text-scale", type=float, default=None, help="Text CFG scale")
    parser.add_argument("--cfg-img-scale", type=float, default=None, help="Image CFG scale")
    parser.add_argument("--timestep-shift", type=float, default=None, help="Timestep shift")
    parser.add_argument(
        "--max-text-tokens", "--max-think-tokens", dest="max_think_tokens", type=int, help="Text or caption token limit"
    )

    args = parser.parse_args()

    default_prompts = {
        "text2img": "A cute corgi astronaut on the moon, cinematic",
        "img2img": "Turn this image into a vibrant cartoon-style illustration.",
        "img2text": "What are the main objects in this scene and their relationships?",
        "text2text": "What is the capital of France?",
        "img2dense": {
            "depth": "Estimate relative depth for each pixel in the image, with closer objects appearing brighter and distant objects appearing darker. Output is a grayscale image with pixel values ranging from 0-255.",
            "normal": "Generate an RGB normal map where R, G, B channels represent X, Y, Z surface directions. The output should show continuous color variations with no discrete regions, unlike segmentation results.",
            "segmentation": "Could you return the binary segmentation masks for the specified categories: <p>person furthest to the right</p>?",
        },
        "dense_detection": "Please detect all instances of <p>bird</p>, <p>boat</p>, <p>person</p>, <p>cell phone</p>, <p>backpack</p>, <p>handbag</p> in the image. Output the results as a structured text list with each detection including category and bounding box coordinates in <bbox> format.",
        "dense_OCR": OCR_PROMPT,
        "multi-img2text": CAMERA_POSE_PROMPT,
        "mixed": (
            "Please briefly describe the contents of the image. Please respond "
            "with interleaved segmentation masks for the corresponding parts of the answer."
        ),
    }
    default_prompt = default_prompts[args.modality]
    if args.modality == "img2dense":
        default_prompt = default_prompt[args.dense_task]
    prompt = args.prompt or default_prompt

    print(f"Mode: {args.modality}")
    if args.image_url:
        print(f"Input Image(s): {', '.join(args.image_url)}")

    extra: dict[str, object] = {
        "seed": args.seed,
    }
    if args.modality in _IMAGE_TASKS:
        # An explicit square canvas overrides the conditioning image's resized grid.
        default_side = 1024 if args.modality == "text2img" else None
        extra.update(
            height=args.height if args.height is not None else default_side,
            width=args.width if args.width is not None else default_side,
            num_inference_steps=args.num_steps,
        )
    if args.cfg_text_scale is not None:
        extra["cfg_text_scale"] = args.cfg_text_scale
    if args.cfg_img_scale is not None:
        extra["cfg_img_scale"] = args.cfg_img_scale
    if args.timestep_shift is not None:
        extra["timestep_shift"] = args.timestep_shift
    if args.max_think_tokens is not None:
        extra["max_think_tokens"] = args.max_think_tokens

    image_bytes, text = generate(
        prompt=prompt,
        server_url=args.server,
        image_url=args.image_url,
        modality=args.modality,
        **extra,
    )

    saved = False
    if image_bytes:
        output_path = Path(args.output)
        output_path.write_bytes(image_bytes)
        print(f"Image saved to: {output_path}")
        print(f"Size: {len(image_bytes) / 1024:.1f} KB")
        saved = True
    if text:
        print(f"[Response]\n{text}")
        if args.text_output:
            args.text_output.parent.mkdir(parents=True, exist_ok=True)
            args.text_output.write_text(text, encoding="utf-8")
            print(f"Text saved to: {args.text_output}")
        saved = True
    if not saved:
        print("Failed to generate response")
        exit(1)


if __name__ == "__main__":
    main()
