# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build SenseNova guidance contexts with the same terms as local prefill."""

from __future__ import annotations

from typing import Any

from vllm_omni.model_executor.stage_input_processors.bagel import (
    BOS,
    CFG_IMG_SUFFIX,
    CFG_TEXT_SUFFIX,
    EOS,
    IMG2IMG_PLACEHOLDER,
    ExpandedPrompt,
    _frame_text,
    _get_negative_prompt,
    expand_cfg_prompts_think,
)

__all__ = ["expand_sensenova_cfg_prompts_think"]


def expand_sensenova_cfg_prompts_think(
    prompt: dict[str, Any] | str,
    sampling_params: Any,
) -> list[ExpandedPrompt]:
    """Keep only the conditioning views in cfg_text and only text in cfg_img."""
    if not isinstance(prompt, dict):
        return []
    modalities = prompt.get("modalities", [])
    image_edit = "img2img" in modalities
    if not image_edit and not ("image" in modalities and prompt.get("mode") == "think_generate"):
        return expand_cfg_prompts_think(prompt, sampling_params)

    text = prompt.get("prompt", "")
    negative = _frame_text(_get_negative_prompt(prompt, sampling_params))
    if image_edit:
        items = (prompt.get("multi_modal_data") or {}).get("img2img")
        views = len(items) if isinstance(items, (list, tuple)) else 1
        prefix, marker, question = text.partition(IMG2IMG_PLACEHOLDER)
        if not marker:
            prefix, question = "", text
        cfg_text = {
            "prompt": prefix + IMG2IMG_PLACEHOLDER * views + negative,
            "modalities": ["img2img"],
        }
        if prompt.get("multi_modal_data"):
            cfg_text["multi_modal_data"] = prompt["multi_modal_data"]
    else:
        system, _, _ = text.partition(EOS)
        cfg_text = {"prompt": system + EOS + negative, "modalities": ["image"]}

    companions = [
        ExpandedPrompt(
            prompt=cfg_text,
            role="cfg_text",
            request_id_suffix=CFG_TEXT_SUFFIX,
            sampling_params_override={"max_tokens": 1},
        )
    ]
    if image_edit:
        user = question.replace(IMG2IMG_PLACEHOLDER, "").removesuffix(BOS)
        companions.append(
            ExpandedPrompt(
                prompt={"prompt": prefix + _frame_text(user), "modalities": ["img2img"]},
                role="cfg_img",
                request_id_suffix=CFG_IMG_SUFFIX,
                sampling_params_override={"max_tokens": 1},
            )
        )
    return companions
