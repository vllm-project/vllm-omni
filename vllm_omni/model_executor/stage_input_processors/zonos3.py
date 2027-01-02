# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import torch

from vllm_omni.model_executor.models.zonos3.prompt import SILENCE_FRAME, delayed_rows
from vllm_omni.model_executor.models.zonos3.sampling import EOA, NUM_CODEBOOKS, PAD, SILENCE_FRAMES


def shear_up(rows: torch.Tensor, pad: int = PAD) -> torch.Tensor:
    """Inverse of the training delay, with each book shifted up by its index."""
    out = torch.full_like(rows, pad)
    for book in range(min(rows.shape[0], rows.shape[1])):
        out[: len(rows) - book, book] = rows[book:, book]
    return out


def collect_frames(rows: torch.Tensor, primer_frames: int) -> torch.Tensor:
    rows = rows.reshape(-1, NUM_CODEBOOKS).long()
    if primer_frames:
        primer = rows.new_tensor(SILENCE_FRAME).repeat(primer_frames, 1)
        rows = torch.cat((delayed_rows(primer, PAD, flush=False), rows), dim=0)
    complete = max(0, len(rows) - NUM_CODEBOOKS + 1)
    frames = shear_up(rows)[:complete]
    eos = (frames == EOA).any(dim=1).nonzero()
    if eos.numel():
        frames = frames[: int(eos[0, 0])]
    return frames[((frames >= 0) & (frames < EOA)).all(dim=1)]


def talker2code2wav(
    source_outputs: list[Any],
    prompt: Any = None,
    _requires_multimodal_data: bool = False,
) -> list[Any]:
    from vllm_omni.inputs.data import OmniTokensPrompt

    inputs = []
    for output in source_outputs:
        if not output.finished:
            continue
        mm = getattr(output.outputs[0], "multimodal_output", None) or {}
        rows = mm.get("codes", {}).get("audio")
        info = prompt.get("additional_information", {}) if isinstance(prompt, dict) else {}
        primer_frames = int(info.get("silence_prefill_frames", SILENCE_FRAMES))
        if rows is None or (isinstance(rows, list) and not rows):
            rows = torch.empty((0, NUM_CODEBOOKS), dtype=torch.long)
        elif isinstance(rows, list):
            rows = torch.cat([torch.as_tensor(chunk).reshape(-1, NUM_CODEBOOKS) for chunk in rows])
        else:
            rows = torch.as_tensor(rows)
        frames = collect_frames(rows, primer_frames)
        inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=frames.flatten().tolist() or [0],
                additional_information={"primer_frames": min(primer_frames, len(frames))},
            )
        )
    return inputs
