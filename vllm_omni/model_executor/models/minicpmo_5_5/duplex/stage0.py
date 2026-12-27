# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Slot framing for streaming MiniCPM-o 5.5 input."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime

from .config import OPTIONS_KEY, DuplexOptions
from .geometry import vision_embedding_count
from .tools import CONTEXT
from .vision import prepare_frame


@dataclass(frozen=True)
class DuplexSlotTokenIds:
    """The six slot-protocol boundary tokens (ids 248144-248167 range)."""

    user_video_slot_start: int
    user_video_slot_end: int
    user_audio_slot_start: int
    user_audio_slot_end: int
    ai_spoken_slot_start: int
    ai_spoken_slot_end: int

    @classmethod
    def from_tokenizer(cls, tokenizer) -> DuplexSlotTokenIds:
        names = (
            "<user_video_slot>",
            "</user_video_slot>",
            "<user_audio_slot>",
            "</user_audio_slot>",
            "<ai_spoken_slot>",
            "</ai_spoken_slot>",
        )
        ids = []
        missing = []
        for name in names:
            value = tokenizer.convert_tokens_to_ids(name)
            unk = getattr(tokenizer, "unk_token_id", None)
            if value is None or (unk is not None and value == unk):
                missing.append(name)
            else:
                ids.append(int(value))
        if missing:
            raise ValueError(f"Missing duplex slot tokens: {missing}")
        return cls(*ids)


class MiniCPMO55Stage0DuplexRuntime(MiniCPMO45Stage0DuplexRuntime):
    def __init__(self, stage_model, *, model_path: str, device: str):
        super().__init__(stage_model, model_path=model_path, device=device)
        if self.processor is None:
            raise ValueError("MiniCPM-o 5.5 requires a streaming processor")
        self.slot_ids = None

    def _sync_session_runtime_config(self, state, runtime_config):
        super()._sync_session_runtime_config(state, runtime_config)
        state.tools_enabled = CONTEXT in runtime_config
        state.options = DuplexOptions.model_validate(runtime_config[OPTIONS_KEY])
        if state.options.slot_protocol and self.slot_ids is None:
            self.slot_ids = DuplexSlotTokenIds.from_tokenizer(self.tokenizer)

    def _prepare_session_context(self, state, session_config, *, runtime_config=None):
        if runtime_config and CONTEXT in runtime_config:
            self._sync_session_runtime_config(state, runtime_config)
            self._prepare_tool_context(state, runtime_config)
            return
        super()._prepare_session_context(state, session_config, runtime_config=runtime_config)
        # The inherited boundary IDs do not imply Canvas replay support.
        state.window_enabled = False
        unit_id = self._required_token_id("unit_token_id")
        placeholder = int(self._vision_embedding_placeholder_token_id())
        for name in ("context_token_ids", "context_prefix_token_ids"):
            ids = getattr(state, name, None)
            if isinstance(ids, list):
                setattr(state, name, [placeholder if token == unit_id else token for token in ids])

    def _prepare_tool_context(self, state, runtime):
        before, after = runtime[CONTEXT]
        ref = self._decode_ref_audio_from_session_config(runtime)
        embed = self._token_embedder()
        for index, ids in enumerate((before, after)):
            if index and ref is not None:
                audio = self._as_2d_tensor(self._stage_ref_audio_embeddings(ref, state=state))
                state.context_embeds.append(audio)
                state.context_token_ids.extend([self._vision_embedding_placeholder_token_id()] * len(audio))
            state.context_embeds.append(embed(torch.tensor(ids, device=self._model_device(), dtype=torch.long)))
            state.context_token_ids.extend(ids)

    def _preprocess_frames(self, frames: list[Image.Image]) -> list[dict]:
        return [prepare_frame(frame) for frame in frames]

    def _vision_block_length(self, grid: torch.Tensor) -> int:
        return vision_embedding_count((int(grid[0]), int(grid[1])))

    def _stage_prefill_steps(self, state, audio_waveform, **kwargs: Any):
        identity = (kwargs.get("epoch"), kwargs.get("seq"))
        cached = state.prepared_append_identity == identity and state.prepared_inputs_embeds is not None
        result = yield from super()._stage_prefill_steps(state, audio_waveform, **kwargs)
        if not cached and result.get("success") and state.options.slot_protocol:
            return self._insert_slot_tokens(result, state, len(kwargs.get("text_token_ids") or ()))
        return result

    def _slot_insertions(
        self, ids: list[int], slot: DuplexSlotTokenIds, *, tools_enabled=False, event_count=0
    ) -> Iterator[tuple[int, int]]:
        """Yield (offset, marker) in order, keeping the original embedding offsets."""
        unit = self._required_token_id("unit_token_id")
        unit_end = self._required_token_id("unit_end_token_id")
        image_start = self._required_optional_token_id("image_start_token_id")
        image_end = self._required_optional_token_id("image_end_token_id")
        # Only the previous append had a spoken slot. Internal chunks have no decode step.
        close_previous = not tools_enabled
        for i, token in enumerate(ids):
            if token == unit_end and close_previous:
                yield i, slot.ai_spoken_slot_end
                close_previous = False
            if token != unit:
                continue
            close_previous = False
            body = i + 1
            end = next((j for j in range(body, len(ids)) if ids[j] in (unit_end, unit)), len(ids))
            if end == len(ids):
                end -= event_count
            if body < end and ids[body] == image_start:
                yield body, slot.user_video_slot_start
                while body < end and ids[body] == image_start:
                    body = ids.index(image_end, body + 1, end) + 1
                yield body, slot.user_video_slot_end
            if body < end:
                yield body, slot.user_audio_slot_start
                yield end, slot.user_audio_slot_end
        yield len(ids), slot.ai_spoken_slot_start

    def _insert_slot_tokens(self, result: dict, state, event_count=0) -> dict:
        """Splice markers into both token IDs and embeddings once per append."""
        ids = list(result["input_token_ids"])
        embeds = result["inputs_embeds"]
        if self.slot_ids is None or not ids or len(embeds) != len(ids):
            raise ValueError("Invalid MiniCPM-o 5.5 slot prefill")
        out_ids: list[int] = []
        parts = []
        cursor = 0
        for offset, token in self._slot_insertions(
            ids, self.slot_ids, tools_enabled=getattr(state, "tools_enabled", False), event_count=event_count
        ):
            if offset > cursor:
                out_ids.extend(ids[cursor:offset])
                parts.append(embeds[cursor:offset])
            out_ids.append(token)
            parts.append(self._embed_token(token))
            cursor = offset
        new_embeds = torch.cat(parts, dim=0)
        updated = dict(result)
        updated["inputs_embeds"] = new_embeds
        updated["input_token_ids"] = out_ids
        updated["num_input_tokens"] = int(new_embeds.shape[0])
        if state is not None and getattr(state, "prepared_inputs_embeds", None) is not None:
            state.prepared_inputs_embeds = new_embeds
            state.prepared_input_token_ids = list(out_ids)
            prepared = getattr(state, "prepared_result", None)
            if isinstance(prepared, dict):
                prepared["num_input_tokens"] = updated["num_input_tokens"]
        return updated
