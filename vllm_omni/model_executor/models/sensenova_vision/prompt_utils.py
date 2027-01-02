# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Vision task framing and AR-to-diffusion text handoff."""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger

from vllm_omni.model_executor.models.sensenova_vision.tasks import TASKS, THINK_TEXT_MODES

# Single source of truth for the think system prompts (shared with the AR
# stage's prompt-expansion module so the two stages never drift apart).
from vllm_omni.model_executor.stage_input_processors.bagel import (
    GEN_THINK_SYSTEM_PROMPT,
    VLM_THINK_SYSTEM_PROMPT,
)

logger = init_logger(__name__)

# Chat markers used by SenseNova-Vision / BAGEL.  These must appear verbatim in
# the built prompt so the tokenizer maps them to the checkpoint's control ids.
_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"


def build_think_prompt(content: str, mode: str = "generate", *, image_prefix: str = "") -> str:
    """Frame system and user terms separately, preserving the intervening image."""
    system = VLM_THINK_SYSTEM_PROMPT if mode == "think_understanding" else GEN_THINK_SYSTEM_PROMPT
    return f"{_IM_START}{system}{_IM_END}{image_prefix}{_IM_START}{content}{_IM_END}{_IM_START}"


def build_plain_prompt(text: str, count: int) -> str:
    question = text.replace("<image>", "").strip()
    return "<|image_pad|>" * count + f"{_IM_START}{question}{_IM_END}{_IM_START}"


def build_prompt(modality: str, text: str, images: list[Any] | None = None) -> dict[str, Any]:
    """Build one offline prompt, binding each marker to its input in view order."""
    task = TASKS[modality]
    images = images or []
    if len(images) < task.min_images:
        required = "one --image-path" if task.min_images == 1 else "two --image-path values"
        raise ValueError(f"--modality {modality} requires at least {required}")

    understanding = task.defaults.understanding_output
    result: dict[str, Any] = {"mode": task.mode}
    count = 0
    if task.min_images:
        key = "image" if understanding else "img2img"
        count = 1 if task.min_images == 1 else len(images)
        result["multi_modal_data"] = {key: images[0] if count == 1 else images}

    prefix = "<|fim_middle|>" * count
    if task.mode == "caption_generate":
        prompt = prefix + build_plain_prompt(text, 0)
    elif task.defaults.think:
        prompt = build_think_prompt(text.strip(), mode=task.mode, image_prefix=prefix)
    elif understanding and count:
        prompt = build_plain_prompt(text, count)
        if modality == "multi-img2text":
            result["mm_processor_kwargs"] = {"camera_pose": True}
    elif understanding:
        prompt = f"{_IM_START}user\n{text}{_IM_END}\n{_IM_START}assistant\n"
    else:
        prompt = f"{prefix}{_IM_START}{text}{_IM_END}"

    result["prompt"] = prompt
    result["modalities"] = ["text" if understanding else "img2img" if count else "image"]
    return result


def bridge_think_text_to_image(
    source_outputs: list[Any],
    prompt: Any | None = None,
    requires_multimodal_data: bool = False,  # noqa: ARG001
    sampling_params: Any | None = None,
) -> Any:
    """Stage-1 ``custom_process_input_func``: surface AR think text + pass prompt through.

    The orchestrator invokes this with ``(diffusion_source_outputs, prompt,
    requires_multimodal_data, sampling_params=diffusion_stage_params)`` before
    submitting the DiT request.  Two jobs:

    1. Decode the stage-0 (AR Thinker) generated text and record it on the
       diffusion stage's ``sampling_params.extra_args["text_output"]``.  The
       DiT pipeline's :meth:`SenseNovaVisionPipeline._merge_mixed_task_text`
       lifts exactly this key into ``payload["text"]`` so the final output stays
       ``{image, text}`` without new payload keys.
    2. Return ``prompt`` unchanged so the DiT still conditions on the original
       user prompt (the stage-0 KV cache carries the thinking).

    If no stage-0 text can be extracted, ``sampling_params`` has no
    ``extra_args``, or the request's mode is not a thinking mode (no AR text
    should be surfaced, e.g. dense_perception / recon3d), this is a no-op that
    still passes ``prompt`` through.
    """
    if sampling_params is None or resolve_mode(prompt, sampling_params) not in THINK_TEXT_MODES:
        return prompt
    outputs = getattr(source_outputs[0], "outputs", None) if source_outputs else None
    if not outputs:
        return prompt
    completion = outputs[0]
    text = getattr(completion, "text", None)
    if isinstance(text, str) and text.strip():
        extra = dict(getattr(sampling_params, "extra_args", None) or {})
        sampling_params.extra_args = extra
        # Do not clobber an explicitly supplied value.
        extra.setdefault("text_output", text)
        # The sampled stop token is part of the completion but may not have
        # reached the AR cache. Preserve token counts without re-tokenizing text.
        extra.pop("sensenova_ar_stop", None)
        token_ids = getattr(completion, "token_ids", None)
        if getattr(completion, "finish_reason", None) == "stop" and token_ids:
            extra["sensenova_ar_stop"] = {"token_id": token_ids[-1], "output_length": len(token_ids)}
        logger.debug(
            "bridge_think_text_to_image: staged stage-0 text (len=%d) into diffusion extra_args['text_output']",
            len(text),
        )
    return prompt


def resolve_mode(prompt: Any, sampling_params: Any) -> str:
    """Resolve prompt and serving selectors before applying any task defaults."""
    fields = prompt if isinstance(prompt, dict) else {}
    extra = getattr(sampling_params, "extra_args", None) or {}
    selectors = fields.get("mode"), fields.get("sensenova_vision_mode"), extra.get("sensenova_vision_mode")
    modes = [mode for mode in selectors if mode]
    if modes:
        if any(mode != modes[0] for mode in modes):
            raise ValueError(f"Conflicting SenseNova-Vision modes: {modes}")
        return modes[0]
    modalities = fields.get("modalities") or ()
    return "understanding" if "text" in modalities and "image" not in modalities else "generate"


__all__ = [
    "build_prompt",
    "build_plain_prompt",
    "resolve_mode",
    "build_think_prompt",
    "bridge_think_text_to_image",
    "THINK_TEXT_MODES",
    "GEN_THINK_SYSTEM_PROMPT",
    "VLM_THINK_SYSTEM_PROMPT",
]
