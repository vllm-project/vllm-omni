# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OpenAI-compatible image client for the agentic benchmark.

Like ``benchmarks.accuracy.common.VllmOmniImageClient``, plus ``extra``: model-specific
generation fields (e.g. ``true_cfg_scale``) passed through as-is. Named arguments win.
"""

from __future__ import annotations

import json
from typing import Any

import requests
from PIL import Image

from benchmarks.accuracy.common import build_openai_url, decode_base64_image, pil_to_png_bytes


class ImageClient:
    def __init__(self, base_url: str, api_key: str = "EMPTY", timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def generate_text_to_image(
        self,
        *,
        model: str,
        prompt: str,
        width: int,
        height: int,
        num_inference_steps: int = 20,
        guidance_scale: float | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Image.Image:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": 1,
            "size": f"{width}x{height}",
            "response_format": "b64_json",
            "num_inference_steps": num_inference_steps,
        }
        if guidance_scale is not None:
            payload["guidance_scale"] = guidance_scale
        if seed is not None:
            payload["seed"] = seed
        for key, value in (extra or {}).items():
            payload.setdefault(key, value)
        response = requests.post(
            build_openai_url(self.base_url, "/images/generations"),
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return decode_base64_image(response.json()["data"][0]["b64_json"])

    def generate_image_edit(
        self,
        *,
        model: str,
        prompt: str,
        images: Image.Image | list[Image.Image],
        width: int,
        height: int,
        num_inference_steps: int = 20,
        guidance_scale: float | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Image.Image:
        if not isinstance(images, list):
            images = [images]
        data: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": 1,
            "size": f"{width}x{height}",
            "response_format": "b64_json",
            "num_inference_steps": str(num_inference_steps),
        }
        if guidance_scale is not None:
            data["guidance_scale"] = str(guidance_scale)
        if seed is not None:
            data["seed"] = str(seed)
        for key, value in (extra or {}).items():
            data.setdefault(key, value if isinstance(value, str) else json.dumps(value))
        files = [
            ("image[]" if len(images) > 1 else "image", (f"image_{i}.png", pil_to_png_bytes(im), "image/png"))
            for i, im in enumerate(images)
        ]
        response = requests.post(
            build_openai_url(self.base_url, "/images/edits"),
            data=data,
            files=files,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            raise requests.HTTPError(f"{error}: {response.text}", response=response) from error
        return decode_base64_image(response.json()["data"][0]["b64_json"])
