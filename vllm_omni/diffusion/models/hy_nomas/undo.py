# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch

from vllm_omni.diffusion.models.hy_nomas.decoder import PixelUMMStreamingDecodeSession
from vllm_omni.diffusion.models.hy_nomas.history import HyNomasHistoryFrame
from vllm_omni.diffusion.models.hy_nomas.history_archive import HyNomasArchivedChunk


@dataclass(frozen=True)
class HyNomasUndoCheckpoint:
    chunk_index: int
    latent_frames: int
    segments: int
    emitted_frames: int
    decoder: PixelUMMStreamingDecodeSession
    generator_state: torch.Tensor
    noise_state: torch.Tensor
    history_mask: torch.Tensor
    history_frames: tuple[HyNomasHistoryFrame, ...]
    records: tuple[HyNomasArchivedChunk, ...]
    archive_bytes: int


def archived_rows(
    records: Sequence[HyNomasArchivedChunk], frames: Sequence[HyNomasHistoryFrame]
) -> list[tuple[HyNomasArchivedChunk, slice]]:
    rows = []
    record_index = 0
    for frame in frames:
        while record_index < len(records):
            record = records[record_index]
            end = record.frame_start + record.frame_count
            if frame.position < end:
                break
            record_index += 1
        else:
            raise ValueError("Hy-Nomas undo is missing archived KV for a retained frame.")
        last = frame.position + 1 == end
        text_tokens = record.text_tokens if last else 0
        if (
            frame.segment != record.segment
            or frame.text_tokens != text_tokens
            or frame.handle.num_tokens != record.tokens_per_frame + text_tokens
            or (text_tokens and frame.action_start != record.action_start)
        ):
            raise ValueError("Hy-Nomas undo metadata does not match the archived KV.")
        span = record.frame_rows(frame.position)
        rows.append((record, slice(span.start, span.stop + text_tokens)))
    return rows


def archived_layers(
    rows: Sequence[tuple[HyNomasArchivedChunk, slice]], num_layers: int
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    for layer in range(num_layers):
        yield (
            torch.cat([record.layers[layer][0][span] for record, span in rows]),
            torch.cat([record.layers[layer][1][span] for record, span in rows]),
        )
