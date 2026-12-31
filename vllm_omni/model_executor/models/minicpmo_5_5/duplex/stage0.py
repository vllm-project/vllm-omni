# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Slot framing for streaming MiniCPM-o 5.5 input."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import astuple, dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, TypeVar

import torch
from PIL import Image

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime

from ..graphs import UnitGraphs
from .config import OPTIONS_KEY, DuplexOptions
from .geometry import vision_embedding_count
from .tools import CONTEXT
from .vision import normalize_pixels, prepare_frame, resize_filters, resize_rgb

if TYPE_CHECKING:
    from .epd import EncoderLookahead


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


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _on_encoder(
    fn: Callable[Concatenate[MiniCPMO55Stage0DuplexRuntime, _P], _T],
) -> Callable[Concatenate[MiniCPMO55Stage0DuplexRuntime, _P], _T]:
    """Run the tower on its device, leaving session caches there and returning only embeddings."""

    @wraps(fn)
    def dispatch(self: MiniCPMO55Stage0DuplexRuntime, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        if self.encoder_device is None:
            return fn(self, *args, **kwargs)
        with torch.cuda.stream(torch.cuda.current_stream(self.encoder_device)):
            return self.transfer_embeddings(fn(self, *args, **kwargs))

    return dispatch


class MiniCPMO55Stage0DuplexRuntime(MiniCPMO45Stage0DuplexRuntime):
    lookahead: EncoderLookahead | None = None
    encoder_device: torch.device | None = None
    decoder_device: torch.device | None = None
    _backend_text_opens_turn = False
    _reuse_running_vision = True
    _scaled_jpeg = False
    _pinned_camera_bytes = False
    _camera_lut: torch.Tensor | None = None
    _camera_graphs: UnitGraphs | None = None
    _marker_ids = frozenset()
    _cache_markers = False
    _cache_ref_audio = False
    _last_ref = None
    _silent_prefix = None

    def __init__(self, stage_model, *, model_path: str, device: str, early_cpu_preprocessing: bool = False):
        super().__init__(
            stage_model, model_path=model_path, device=device, early_cpu_preprocessing=early_cpu_preprocessing
        )
        if self.processor is None:
            raise ValueError("MiniCPM-o 5.5 requires a streaming processor")
        self.slot_ids = None
        self._marker_embeddings = {}
        no_lora = getattr(getattr(stage_model, "vllm_config", None), "lora_config", None) is None
        self._cache_markers = early_cpu_preprocessing and no_lora
        config = getattr(stage_model, "config", None)
        self._scaled_jpeg = getattr(config, "duplex_scaled_jpeg", False) is True
        self._overlap_camera_decode = self._scaled_jpeg
        self._pinned_camera_bytes = early_cpu_preprocessing and torch.device(device).type == "cuda"
        if self._pinned_camera_bytes and getattr(self.thinker, "_vision_graphs", None) is not None:
            self._camera_graphs = UnitGraphs("camera resize", 8)
        self._cache_ref_audio = no_lora and getattr(config, "duplex_cache_ref_audio", False) is True

        if no_lora and getattr(config, "duplex_cache_silent_prefix", False) is True:
            from .silent_prefix import SilentPrefix

            self._silent_prefix = SilentPrefix()

    def configure_split(self, decoder: torch.device, world_size: int) -> None:
        if decoder.type != "cuda" or decoder.index != 0 or world_size != 1 or torch.accelerator.device_count() != 2:
            raise ValueError(
                "MiniCPM-o 5.5 split encoding requires a TP=1 Thinker on cuda:0 and exactly two visible GPUs"
            )
        self.decoder_device = decoder
        self.encoder_device = torch.device(decoder.type, 1)
        self.device = str(self.encoder_device)

    def _model_device(self) -> torch.device | str:
        return self.decoder_device or super()._model_device()

    def transfer_embeddings(self, result: _T) -> _T:
        from torch.utils._pytree import tree_map_only

        def copy(t: torch.Tensor) -> torch.Tensor:
            if t.device != self.encoder_device:
                raise RuntimeError(f"Unexpected encoder output device {t.device}")
            return t.to(self.decoder_device, non_blocking=True)

        return tree_map_only(torch.Tensor, copy, result)

    def clear_weight_caches(self) -> None:
        self._marker_embeddings.clear()
        self._last_ref = None
        if self._silent_prefix is not None:
            self._silent_prefix.units.clear()

    @_on_encoder
    def _stage_audio_embeddings_batch(self, requests, *, streams=None):
        encode = super()._stage_audio_embeddings_batch
        prefix = self._silent_prefix
        if prefix is None:
            return encode(requests, streams=streams)
        if len(requests) == 1 and self._batched_audio_encoder() is not None:
            chunk = self._batched_audio_chunk(requests[0])
            if chunk is not None:
                return prefix.encode(requests[0], chunk, lambda: encode(requests, streams=streams))
        for request in requests:
            prefix.take_cursor(request.state)
        return encode(requests, streams=streams)

    def _sync_session_runtime_config(self, state, runtime_config):
        super()._sync_session_runtime_config(state, runtime_config)
        state.tools_enabled = CONTEXT in runtime_config
        state.options = DuplexOptions.model_validate(runtime_config[OPTIONS_KEY])
        if state.options.slot_protocol and self.slot_ids is None:
            self.slot_ids = DuplexSlotTokenIds.from_tokenizer(self.tokenizer)
            if self._cache_markers:
                self._marker_ids = frozenset(
                    (
                        *astuple(self.slot_ids),
                        self.unit_token_id,
                        self.unit_end_token_id,
                        self.image_start_token_id,
                        self.image_end_token_id,
                        self.audio_start_token_id,
                        self.audio_end_token_id,
                    )
                )

    def _embed_token(self, token_id):
        if token_id not in self._marker_ids:
            return super()._embed_token(token_id)
        if token_id not in self._marker_embeddings:
            self._marker_embeddings[token_id] = super()._embed_token(token_id)
        return self._marker_embeddings[token_id]

    def _prepare_session_context(self, state, session_config, *, runtime_config=None):
        if runtime_config and CONTEXT in runtime_config:
            self._sync_session_runtime_config(state, runtime_config)
            self._prepare_tool_context(state, runtime_config)
            return
        super()._prepare_session_context(state, session_config, runtime_config=runtime_config)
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

    @_on_encoder
    def _stage_ref_audio_embeddings(self, ref_audio, *, state=None):
        if not (
            self._cache_ref_audio
            and callable(getattr(self.processor, "process_audio", None))
            and callable(getattr(self.thinker, "get_audio_embedding", None))
        ):
            return super()._stage_ref_audio_embeddings(ref_audio, state=state)
        key = (ref_audio.dtype.str, ref_audio.shape, hashlib.sha256(ref_audio.tobytes()).digest())
        if self._last_ref is not None and self._last_ref[0] == key:
            return self._last_ref[1].clone()
        embeds = super()._stage_ref_audio_embeddings(ref_audio, state=state)
        if embeds is not None:
            self._last_ref = (key, embeds.clone())
        return embeds

    def _decode_video_frames_payload(self, payload):
        return super()._decode_video_frames_payload(payload, lazy_jpeg=self._scaled_jpeg)

    def _preprocess_frames(self, frames: list[Image.Image]) -> list[dict]:
        device = torch.device(self.device) if getattr(self, "device", None) is not None else None
        ctx = (
            torch.get_device_module(device.type).device(device)
            if self._pinned_camera_bytes and device is not None and device.type == "cuda"
            else nullcontext()
        )
        with ctx:
            return [
                prepare_frame(frame, scaled_jpeg=self._scaled_jpeg, pinned_bytes=self._pinned_camera_bytes)
                for frame in frames
            ]

    def _upload_camera_frame(self, frame):
        if self._camera_lut is None:
            values = torch.arange(256, device="cpu", dtype=torch.float32)
            self._camera_lut = normalize_pixels(values).to(self.device)
        pixels = frame["pixel_values"][0][0].to(self.device, non_blocking=True)
        if "camera_grid" in frame:
            rows, cols = frame["camera_grid"]

            filters = resize_filters(pixels, rows * 14, cols * 14)

            def pack(rgb, *axes):
                image = resize_rgb(rgb, rows * 14, cols * 14, axes)
                packed = image.view(rows, 14, cols, 14, 3).permute(4, 1, 0, 2, 3).reshape(3, 14, -1)
                return (self._camera_lut[packed.int()],)

            if self._camera_graphs is None:
                (normalized,) = pack(pixels, *filters)
            else:
                (normalized,) = self._camera_graphs.run((rows, cols), pack, pixels, *filters)
        else:
            normalized = self._camera_lut[pixels.int()]
        return {"tgt_sizes": frame["tgt_sizes"], "pixel_values": [[normalized]]}

    @_on_encoder
    def _encode_processed_vision_batch(self, processed):
        if self._pinned_camera_bytes:
            processed = [self._upload_camera_frame(frame) for frame in processed]
        return super()._encode_processed_vision_batch(processed)

    def prefetch_vision(self, appends):
        if self.lookahead is not None:
            appends = [d for d in appends if self.lookahead.vision(d) is None]
        super().prefetch_vision(appends)

    def take_prefetched_vision(self, duplex):
        if self.lookahead is not None and (encoded := self.lookahead.vision(duplex)) is not None:
            return encoded
        return super().take_prefetched_vision(duplex)

    def release_encoder_state(self, session_id):
        if self.lookahead is not None:
            self.lookahead.release(session_id)

    def _vision_block_length(self, grid: torch.Tensor) -> int:
        return vision_embedding_count((int(grid[0]), int(grid[1])))

    def _stage_prefill_steps(self, state, audio_waveform, **kwargs: Any):
        identity = (kwargs.get("epoch"), kwargs.get("seq"))
        cached = state.prepared_append_identity == identity and state.prepared_inputs_embeds is not None
        if self.lookahead is not None and not cached:
            self.lookahead.consume(state, identity, audio_waveform, kwargs)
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
