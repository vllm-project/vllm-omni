# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request adapters for SenseNova-Vision offline inference and chat completions."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from vllm_omni.model_executor.models.sensenova_vision.tasks import TASKS


def build_x_to_text_prompt(model: str, prompt: str, has_image: bool) -> tuple[dict[str, Any], None]:
    """The shared runner attaches the actual image after building the prompt."""
    from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_plain_prompt, build_prompt

    if not has_image:
        return build_prompt("text2text", prompt), None
    return {"prompt": build_plain_prompt(prompt, 1), "mode": TASKS["img2text"].mode, "modalities": ["text"]}, None


def _token_budget(modality: str, limit: int | None) -> int | None:
    defaults = TASKS[modality].defaults
    if not defaults.decodes_text:
        return 1  # Plain image requests finish the AR stage at prefill.
    if limit is None and modality == "dense_OCR":
        return defaults.max_think_token_n
    return limit


def build_sampling_params(
    defaults: list[Any], modality: str, *, seed: int = 42, steps: int = 50, **extra_args: Any
) -> list[Any]:
    """Copy Omni stage defaults and apply task settings for a single request."""
    budget = _token_budget(modality, extra_args.get("max_think_tokens"))
    params = deepcopy(defaults)
    if len(params) > 1 and budget is not None:
        params[0].max_tokens = budget
    diffusion = params[-1]
    diffusion.seed = seed
    diffusion.num_inference_steps = steps
    if modality == "recon3d":
        diffusion.output_type = "raw_tensor"
        diffusion.height, diffusion.width = 256, 512
        extra_args.setdefault("cfg_text_scale", 4.0)
    diffusion.extra_args = {**(diffusion.extra_args or {}), **extra_args}
    return params


def build_chat_request(
    modality: str,
    prompt: str,
    image_urls: list[str] | None = None,
    *,
    seed: int = 42,
    steps: int = 50,
    height: int | None = None,
    width: int | None = None,
    max_completion_tokens: int | None = None,
    **extra_args: Any,
) -> dict[str, Any]:
    """Build a /v1/chat/completions JSON body from ordered image URLs or data URIs."""
    from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_prompt

    task = TASKS[modality]
    if modality == "recon3d" or modality.startswith("think-"):
        raise ValueError(f"{modality} requires offline inference")
    urls = image_urls or []
    offline = build_prompt(modality, prompt, urls)
    text_output = task.defaults.understanding_output
    if not text_output:
        # Serving inserts the image marker for edits, while mixed requests
        # require the entire caption scaffold, including its trailing BOS.
        prompt = offline["prompt"]
        if modality != "mixed":
            prompt = prompt.removeprefix("<|fim_middle|>")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend({"type": "image_url", "image_url": {"url": url}} for url in urls)
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": content}],
        "modalities": ["text" if text_output else "image"],
        "seed": seed,
        "extra_args": {**extra_args, "sensenova_vision_mode": task.mode},
    }
    if text_output and task.min_images:
        body["chat_template_kwargs"] = {"sensenova_plain": True}
        if "mm_processor_kwargs" in offline:
            body["mm_processor_kwargs"] = offline["mm_processor_kwargs"]
    if not text_output:
        body["num_inference_steps"] = steps
        for key, value in (("height", height), ("width", width)):
            if value is not None or modality == "text2img":
                body[key] = 1024 if value is None else value
    budget = _token_budget(modality, extra_args.get("max_think_tokens"))
    if task.defaults.decodes_text and max_completion_tokens is not None:
        body["max_completion_tokens"] = max_completion_tokens
    elif budget is not None:
        body["max_tokens"] = budget
    return body


def extract_text(req_output: Any) -> str | None:
    """Extract generated text from an OmniRequestOutput.

    Diffusion-side outputs (mixed/dense_perception) surface text under
    ``multimodal_output["text"]`` / ``metadata.text.text_output``; pure-AR
    text modalities (img2text, text2text, dense_detection, dense_OCR,
    multi-img2text) run entirely on the AR stage and carry the decoded text
    on the vLLM completion output at ``outputs[0].text``.
    """
    multimodal_output = getattr(req_output, "multimodal_output", {}) or {}
    metadata = multimodal_output.get("metadata", {}) if isinstance(multimodal_output, dict) else {}
    text_metadata = metadata.get("text", {}) if isinstance(metadata, dict) else {}
    text = (multimodal_output.get("text") if isinstance(multimodal_output, dict) else None) or (
        text_metadata.get("text_output") if isinstance(text_metadata, dict) else None
    )
    if not text:
        # AR-only text stages surface the decoded generation on the completion
        # output rather than any multimodal payload.
        outputs = getattr(req_output, "outputs", None) or []
        if outputs:
            first = outputs[0]
            text = getattr(first, "text", None) or getattr(first, "cumulative_text", None)
    return text or getattr(req_output, "output", None) or getattr(req_output, "text", None)
