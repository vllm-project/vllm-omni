# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prompt construction + AR->DiT text bridging helpers for SenseNova-Vision.

The two-stage pipeline can split raw text into a system (think)
segment and a user segment so the AR (Thinker) stage decodes ``<thinking>``
tokens before the KV cache is handed to the DiT stage.  This module centralises
the two glue pieces that topology needs but that do not belong in the frozen
BAGEL core:

* :func:`build_think_prompt` — wrap raw user content with the think system
  prompt so the chat template sees a single ``system`` turn followed by the
  ``user`` turn.
* :func:`bridge_think_text_to_image` — the stage-1 ``custom_process_input_func``
  that lifts the AR stage's decoded text into the diffusion request's
  ``extra_args["text_output"]`` so :meth:`SenseNovaVisionPipeline._merge_mixed_task_text`
  surfaces it under the existing ``{image, text}`` output-modality contract.

System prompts
--------------
The system prompt text is imported verbatim from
``vllm_omni.model_executor.stage_input_processors.bagel``
(``GEN_THINK_SYSTEM_PROMPT`` / ``VLM_THINK_SYSTEM_PROMPT``) so the two stages
share a single source of truth and there is no copy drift.

Single-bos/eos limitation (empirical GPU check needed)
-------------------------------------------------------
Upstream SenseNova-Vision emits a separate ``bos``/``eos`` pair around *every*
prompt segment (``SenseNova-Vision/modeling/bagel/bagel.py:303-304``), i.e. one
``<|im_start|>``/``<|im_end|>`` pair for the system turn and another for the
user turn.  The vllm-omni port's :meth:`~vllm_omni.diffusion.models.bagel.bagel_transformer.Bagel.prepare_prompts`
(``bagel_transformer.py:1390-1391``) wraps the prompt with a single ``bos``/``eos``
pair per call, so it can only express **one** system turn inside one chat template.

To stay within that contract the helper emits a single chat string with the
system and user turns concatenated inside one ``<|im_start|>…<|im_end|>``
span.  Whether the checkpoint/DiT conditioning treats this identically to the
upstream per-segment bos/eos layout must be verified on GPU before relying on
it for parity — this is flagged for an empirical check rather than assumed.
"""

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

# Mode marker that selects the VLM (understanding) system prompt instead of the
# image-generation one.
_THINK_UNDERSTANDING_MODE = "think_understanding"


def build_think_prompt(content: str, mode: str = "generate") -> str:
    """Wrap ``content`` with the think system prompt for image-output modes.

    Produces a single chat string of the form::

        <|im_start|>system
        {system_prompt}<|im_end|>
        <|im_start|>user
        {content}

    ``system_prompt`` is :data:`GEN_THINK_SYSTEM_PROMPT` for image-output modes
    (default) and :data:`VLM_THINK_SYSTEM_PROMPT` when ``mode ==
    "think_understanding"``.  ``content`` is used as-is (no extra bos/eos is
    added here; ``prepare_prompts`` adds the port's single pair later).

    See the module docstring for the single-bos/eos caveat vs upstream.
    """
    system_prompt = VLM_THINK_SYSTEM_PROMPT if mode == _THINK_UNDERSTANDING_MODE else GEN_THINK_SYSTEM_PROMPT
    return f"{_IM_START}system\n{system_prompt}{_IM_END}\n{_IM_START}user\n{content}"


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

    plain_understanding = modality in {"img2text", "dense_detection", "multi-img2text"}
    if plain_understanding or task.mode == "caption_generate":
        # Upstream starts decoding from a bare BOS after the question's EOS.
        # Chat roles can change detection counts or end img2text early.
        text = text.replace("<image>", "").strip()
        prompt = f"{_IM_START}{text}{_IM_END}{_IM_START}"
    elif task.defaults.think:
        prompt = build_think_prompt(text, mode=task.mode)
    elif understanding:
        if count == 1:
            text = text.replace("<image>", "").strip()
        pads = "<|image_pad|>\n" * count
        prompt = f"{_IM_START}user\n{pads}{text}"
    else:
        prompt = f"{_IM_START}{text}{_IM_END}"

    if understanding:
        if plain_understanding:
            result["prompt"] = "<|image_pad|>" * count + prompt
            if modality == "multi-img2text":
                result["mm_processor_kwargs"] = {"camera_pose": True}
        else:
            result["prompt"] = f"{prompt}{_IM_END}\n{_IM_START}assistant\n"
        result["modalities"] = ["text"]
    else:
        result["prompt"] = "<|fim_middle|>" * count + prompt
        result["modalities"] = ["img2img" if count else "image"]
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
        extra = getattr(sampling_params, "extra_args", None)
        if extra is None:
            extra = {}
            sampling_params.extra_args = extra  # type: ignore[attr-defined]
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
    "resolve_mode",
    "build_think_prompt",
    "bridge_think_text_to_image",
    "THINK_TEXT_MODES",
    "GEN_THINK_SYSTEM_PROMPT",
    "VLM_THINK_SYSTEM_PROMPT",
]
