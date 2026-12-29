# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Slot framing for streaming MiniCPM-o 5.5 input."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import astuple, dataclass
from threading import BoundedSemaphore
from typing import Any

import torch
from PIL import Image

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.utils.base64_utils import b64decode

from ..graphs import UnitGraphs
from .config import OPTIONS_KEY, DuplexOptions
from .geometry import frame_grid, vision_embedding_count
from .tools import CONTEXT
from .vision import decode_jpeg_chw_u8, normalize_pixels, prepare_frame, resize_filters, resize_rgb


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
        config = getattr(stage_model, "config", None)
        cfg_early = getattr(config, "duplex_early_cpu_preprocessing", None)
        if isinstance(cfg_early, bool):
            early_cpu_preprocessing = cfg_early
        super().__init__(
            stage_model,
            model_path=model_path,
            device=device,
            early_cpu_preprocessing=early_cpu_preprocessing,
        )
        # MiniCPM-o 5.5 enables 0-ULP incremental fbank and default reference caching
        # out of the box unless LoRA is active or explicitly disabled in hf_overrides.
        no_lora = getattr(getattr(stage_model, "vllm_config", None), "lora_config", None) is None
        if getattr(config, "duplex_incremental_fbank", None) is None:
            self._incremental_fbank = True
        cfg_cache_ref = getattr(config, "duplex_cache_ref_audio", None)
        if not no_lora or cfg_cache_ref is False:
            self._cache_default_reference = False
        elif getattr(config, "duplex_cache_default_reference", None) is None:
            self._cache_default_reference = True
        if self.processor is None:
            raise ValueError("MiniCPM-o 5.5 requires a streaming processor")
        if getattr(self, "_vision_prefetch_workers", 0) > 0:
            batches = getattr(config, "duplex_vision_cpu_prefetch_batches", 0)
            if isinstance(batches, int) and not isinstance(batches, bool) and batches > 0:
                if batches != self._early_vision_capacity:
                    self._early_vision_capacity = batches
                    self._early_vision_slots = BoundedSemaphore(batches)
        self.slot_ids = None
        self._marker_embeddings = {}
        self._cache_markers = early_cpu_preprocessing and no_lora
        self._scaled_jpeg = getattr(config, "duplex_scaled_jpeg", False) is True
        self._overlap_camera_decode = self._scaled_jpeg
        self._pinned_camera_bytes = early_cpu_preprocessing and torch.device(device).type == "cuda"
        if self._pinned_camera_bytes and getattr(self.thinker, "_vision_graphs", None) is not None:
            self._camera_graphs = UnitGraphs("camera resize", 8)
        self._cache_ref_audio = no_lora and getattr(config, "duplex_cache_ref_audio", False) is True

        if no_lora and getattr(config, "duplex_cache_silent_prefix", False) is True:
            from .silent_prefix import SilentPrefix

            self._silent_prefix = SilentPrefix()

        self._slot_embed_cache: dict[tuple[int, str, torch.dtype | None], torch.Tensor] = {}
        self._slot_run_embed_cache: dict[tuple[tuple[int, ...], str, torch.dtype | None], torch.Tensor] = {}
        self._cached_token_embed_dtype: torch.dtype | None = None
        self._cached_token_embed_signature: tuple[object, ...] | None = None
        self._cached_slot_boundary_ids: tuple[int, int, int | None, int | None] | None = None
        self._tgt_size_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._batch_embed_cache_verified: bool = False
        self._batch_embed_device: torch.device | str | None = None
        self._batch_embed_device_str: str | None = None

    def clear_weight_caches(self) -> None:
        self._marker_embeddings.clear()
        self._last_ref = None
        self._last_ref_raw_key = None
        self._last_custom_ref_raw = None
        self._last_custom_session_context = None
        if self._silent_prefix is not None:
            self._silent_prefix.units.clear()
        for attr in ("_slot_embed_cache", "_slot_run_embed_cache", "_special_token_embed_cache"):
            cache = getattr(self, attr, None)
            if isinstance(cache, dict):
                cache.clear()
        self._cached_token_embed_dtype = None
        self._cached_token_embed_signature = None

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
        raw_options = runtime_config[OPTIONS_KEY]
        if isinstance(raw_options, DuplexOptions):
            state.options = raw_options
            state._cached_raw_options = None
        else:
            cached_raw = getattr(state, "_cached_raw_options", None)
            cached_opts = getattr(state, "options", None)
            if not (
                isinstance(cached_opts, DuplexOptions)
                and isinstance(raw_options, dict)
                and isinstance(cached_raw, dict)
                and cached_raw.keys() == raw_options.keys()
                and all(
                    type(cached_raw[key]) is type(value) and cached_raw[key] == value
                    for key, value in raw_options.items()
                )
            ):
                state.options = DuplexOptions.model_validate(raw_options)
                state._cached_raw_options = dict(raw_options) if isinstance(raw_options, dict) else None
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
            self._last_custom_ref_raw = None
            self._last_custom_session_context = None
        return embeds

    def _decode_video_frames_payload(self, payload):
        return super()._decode_video_frames_payload(payload, lazy_jpeg=self._scaled_jpeg)

    def _token_embedding_module(self):
        """Resolve the actual weights even when get_input_embeddings is a wrapper method."""
        decoder = getattr(getattr(self.thinker, "language_model", None), "model", None)
        embedding = getattr(decoder, "embed_tokens", None)
        return embedding if isinstance(getattr(embedding, "weight", None), torch.Tensor) else self._token_embedder()

    def _token_embedding_dtype(self) -> torch.dtype | None:
        self._refresh_token_embedding_cache()
        cached = getattr(self, "_cached_token_embed_dtype", None)
        if cached is not None:
            return cached
        weight = getattr(self._token_embedding_module(), "weight", None)
        dtype = weight.dtype if isinstance(weight, torch.Tensor) else super()._token_embedding_dtype()
        if dtype is not None:
            self._cached_token_embed_dtype = dtype
        return dtype

    def _token_embedding_signature(self) -> tuple[object, ...]:
        """Identify the token embedding storage used by the small runtime caches."""
        thinker = getattr(self, "thinker", None)
        if thinker is None:
            return (None, id(getattr(self, "_embed_token", None)))
        embedder = self._token_embedding_module()
        weight = getattr(embedder, "weight", None)
        if isinstance(weight, torch.Tensor):
            version = None if weight.is_inference() else int(getattr(weight, "_version", -1))
            return (
                id(thinker),
                id(embedder),
                id(weight),
                str(weight.device),
                weight.dtype,
                int(weight.data_ptr()),
                version,
            )
        try:
            parameter = next(thinker.parameters())
        except Exception:
            return (id(thinker), str(self._model_device()))
        version = None if parameter.is_inference() else int(getattr(parameter, "_version", -1))
        return (
            id(thinker),
            str(parameter.device),
            parameter.dtype,
            int(parameter.data_ptr()),
            version,
        )

    def _refresh_token_embedding_cache(self) -> tuple[object, ...]:
        """Drop cached token rows when the thinker or its embedding storage changes."""
        if getattr(self, "_batch_embed_cache_verified", False):
            sig = getattr(self, "_cached_token_embed_signature", None)
            if sig is not None:
                return sig
        signature = self._token_embedding_signature()
        if signature == getattr(self, "_cached_token_embed_signature", None):
            return signature
        for attr in ("_special_token_embed_cache", "_slot_embed_cache", "_slot_run_embed_cache", "_marker_embeddings"):
            cache = getattr(self, attr, None)
            if isinstance(cache, dict):
                cache.clear()
        self._cached_token_embed_dtype = None
        self._cached_token_embed_signature = signature
        return signature

    def stage_prefill_batch(self, appends, *, streams=None) -> None:
        if not appends:
            return
        self._refresh_token_embedding_cache()
        self._batch_embed_cache_verified = True
        try:
            super().stage_prefill_batch(appends, streams=streams)
        finally:
            self._batch_embed_cache_verified = False
            self._batch_embed_device = None
            self._batch_embed_device_str = None

    def _device_str_fast(self, dev: torch.device) -> str:
        if getattr(self, "_batch_embed_cache_verified", False):
            cached_dev = getattr(self, "_batch_embed_device", None)
            cached_str = getattr(self, "_batch_embed_device_str", None)
            if cached_str is not None and cached_dev == dev:
                return cached_str
            # A slot reference can be on a different device. Only _embed_token
            # may populate the model-device key, even on the first batch lookup.
        return str(dev)

    def _embed_token(self, token_id: int) -> torch.Tensor:
        marker_ids = getattr(self, "_marker_ids", ())
        if marker_ids:
            if token_id not in marker_ids:
                return super()._embed_token(token_id)
            if token_id not in self._marker_embeddings:
                self._marker_embeddings[token_id] = super()._embed_token(token_id)
            return self._marker_embeddings[token_id]
        if getattr(self, "_batch_embed_cache_verified", False):
            dev_str = getattr(self, "_batch_embed_device_str", None)
            if dev_str is None:
                dev = self._model_device()
                self._batch_embed_device = dev
                self._batch_embed_device_str = dev_str = str(dev)
        else:
            self._refresh_token_embedding_cache()
            dev_str = str(self._model_device())
        tid = int(token_id)
        cache = getattr(self, "_special_token_embed_cache", None)
        cache_key = (tid, dev_str)
        if isinstance(cache, dict) and cache_key in cache:
            return cache[cache_key]
        embeds = super()._embed_token(tid)
        if not isinstance(cache, dict):
            cache = {}
            self._special_token_embed_cache = cache
        if cache_key not in cache and len(cache) < 64:
            cache[cache_key] = embeds.detach()
        return embeds

    def _cached_tgt_size_tensor(self, rows: int, cols: int) -> torch.Tensor:
        cache = getattr(self, "_tgt_size_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._tgt_size_cache = cache
        key = (rows, cols)
        cached = cache.get(key)
        if cached is None:
            cached = torch.tensor([[rows, cols]], dtype=torch.long)
            if len(cache) < 64:
                cache[key] = cached
        return cached

    def _is_cuda_bf16_vision(self) -> bool:
        vpm = getattr(getattr(self, "thinker", None), "vpm", None)
        patch_embed = getattr(getattr(vpm, "embeddings", None), "patch_embedding", None)
        weight = getattr(patch_embed, "weight", None)
        return isinstance(weight, torch.Tensor) and weight.device.type == "cuda" and weight.dtype == torch.bfloat16

    def _prepare_inline_vision_frames(self, frames: tuple[object, ...]) -> list[Any] | None:
        """Reuse the batched JPEG path for CUDA BF16 appends that missed prefetch."""
        return self._prepare_vision_payload(frames) if (self._is_cuda_bf16_vision() and not self._scaled_jpeg) else None

    def _prepare_vision_payload(self, frames: tuple[object, ...]) -> list[Any] | None:
        """Decode standard RGB JPEGs directly to ``[3, H, W] uint8`` for GPU exact Pillow-BICUBIC.

        Eliminates PIL Python overhead and CPU bicubic resampling with 0/N bit difference;
        any non-JPEG, CMYK, grayscale, scaled_jpeg, or invalid frame falls back to PIL.
        """
        if self._is_cuda_bf16_vision() and not self._scaled_jpeg and frames:
            out: list[dict[str, Any]] = []
            for frame_b64 in frames:
                if not isinstance(frame_b64, str) or not frame_b64:
                    continue
                try:
                    raw = b64decode(frame_b64, validate=True)
                except Exception:
                    return None
                chw = decode_jpeg_chw_u8(raw)
                if chw is None:
                    out = []
                    break
                rows, cols = frame_grid(int(chw.shape[2]), int(chw.shape[1]))
                out.append({"raw_chw_u8": chw, "tgt_sizes": [self._cached_tgt_size_tensor(rows, cols)]})
            if out:
                return out
        return super()._prepare_vision_payload(frames)

    def _preprocess_frames(self, frames: list[Image.Image]) -> list[dict]:
        device = torch.device(self.device) if getattr(self, "device", None) is not None else None
        ctx = (
            torch.get_device_module(device.type).device(device)
            if self._pinned_camera_bytes and device is not None and device.type == "cuda"
            else nullcontext()
        )
        vpm = getattr(getattr(self, "thinker", None), "vpm", None)
        patch_embed = getattr(getattr(vpm, "embeddings", None), "patch_embedding", None)
        weight = getattr(patch_embed, "weight", None)
        target_dtype = (
            weight.dtype if isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16 else torch.float32
        )
        with ctx:
            return [
                prepare_frame(
                    frame,
                    dtype=target_dtype,
                    scaled_jpeg=self._scaled_jpeg,
                    pinned_bytes=self._pinned_camera_bytes,
                )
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

    def _encode_processed_vision_batch(self, processed):
        if self._pinned_camera_bytes:
            processed = [
                self._upload_camera_frame(frame)
                if isinstance(frame, dict) and "pixel_values" in frame and "raw_chw_u8" not in frame
                else frame
                for frame in processed
            ]
        return super()._encode_processed_vision_batch(processed)

    def _vision_block_length(self, grid: torch.Tensor) -> int:
        return vision_embedding_count((int(grid[0]), int(grid[1])))

    def _finalize_prefill_embed_parts(
        self,
        embed_parts: list[torch.Tensor],
        token_ids: list[int],
        state: Any,
        *,
        event_count: int = 0,
    ) -> tuple[list[torch.Tensor], list[int]]:
        """Splice slot markers directly into ``embed_parts`` before the single ``torch.cat``."""
        options = getattr(state, "options", None)
        if not (options is not None and getattr(options, "slot_protocol", False)):
            return embed_parts, token_ids
        if self.slot_ids is None or not token_ids or not embed_parts:
            raise ValueError("Invalid MiniCPM-o 5.5 slot prefill")
        insertions = list(
            self._slot_insertions(
                token_ids,
                self.slot_ids,
                tools_enabled=getattr(state, "tools_enabled", False),
                event_count=event_count,
            )
        )
        if not insertions:
            return embed_parts, token_ids
        norm_parts = [self._as_2d_tensor(p) for p in embed_parts]
        ref_embed = norm_parts[0]
        out_parts: list[torch.Tensor] = []
        out_ids: list[int] = []
        ins_idx = 0
        n_ins = len(insertions)
        pos = 0
        for part in norm_parts:
            part_len = int(part.shape[0])
            part_end = pos + part_len
            local_cursor = 0
            while ins_idx < n_ins and insertions[ins_idx][0] < part_end:
                offset, marker = insertions[ins_idx]
                local_off = offset - pos
                if local_off > local_cursor:
                    out_parts.append(part[local_cursor:local_off])
                    out_ids.extend(token_ids[pos + local_cursor : offset])
                    local_cursor = local_off
                out_parts.append(self._cached_slot_embed(marker, ref_embed))
                out_ids.append(marker)
                ins_idx += 1
            if local_cursor == 0:
                out_parts.append(part)
                out_ids.extend(token_ids[pos:part_end])
            elif local_cursor < part_len:
                out_parts.append(part[local_cursor:])
                out_ids.extend(token_ids[pos + local_cursor : part_end])
            pos = part_end
        if pos != len(token_ids):
            raise ValueError("Invalid MiniCPM-o 5.5 slot prefill")
        while ins_idx < n_ins:
            _offset, marker = insertions[ins_idx]
            out_parts.append(self._cached_slot_embed(marker, ref_embed))
            out_ids.append(marker)
            ins_idx += 1
        return self._coalesce_single_token_parts(out_parts, out_ids, ref_embed), out_ids

    def _coalesce_single_token_parts(
        self,
        parts: list[torch.Tensor],
        token_ids: list[int],
        ref_embed: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Coalesce adjacent 1-row cached special/slot embeddings into a single cached tensor."""
        if len(parts) <= 3:
            return parts
        special_cache = getattr(self, "_special_token_embed_cache", None)
        slot_cache = getattr(self, "_slot_embed_cache", None)
        if not isinstance(special_cache, dict) and not isinstance(slot_cache, dict):
            return parts
        dev = ref_embed.device
        dev_str = self._device_str_fast(dev)
        dtype = ref_embed.dtype
        run_cache = getattr(self, "_slot_run_embed_cache", None)
        if not isinstance(run_cache, dict):
            run_cache = {}
            self._slot_run_embed_cache = run_cache
        coalesced: list[torch.Tensor] = []
        run_parts: list[torch.Tensor] = []
        run_ids: list[int] = []

        def flush_run() -> None:
            if len(run_parts) == 1:
                coalesced.append(run_parts[0])
            else:
                key = (tuple(run_ids), dev_str, dtype)
                packed = run_cache.get(key)
                if packed is None:
                    packed = torch.cat(run_parts, dim=0).detach()
                    if len(run_cache) < 128:
                        run_cache[key] = packed
                coalesced.append(packed)
            run_parts.clear()
            run_ids.clear()

        pos = 0
        for part in parts:
            n_rows = int(part.shape[0])
            if n_rows == 1 and part.device == dev and part.dtype == dtype:
                tid = int(token_ids[pos])
                if (isinstance(special_cache, dict) and special_cache.get((tid, dev_str)) is part) or (
                    isinstance(slot_cache, dict) and slot_cache.get((tid, dev_str, dtype)) is part
                ):
                    run_parts.append(part)
                    run_ids.append(tid)
                    pos += 1
                    continue
            if run_parts:
                flush_run()
            coalesced.append(part)
            pos += n_rows
        if run_parts:
            flush_run()
        return coalesced

    def _stage_prefill_steps(self, state, audio_waveform, **kwargs: Any):
        """Only a fresh rollback returns before the normal pre-concatenation splice."""
        identity = (kwargs.get("epoch"), kwargs.get("seq"))
        cached = state.prepared_append_identity == identity and state.prepared_inputs_embeds is not None
        result = yield from super()._stage_prefill_steps(state, audio_waveform, **kwargs)
        window = kwargs.get("stage0_window")
        if (
            not cached
            and kwargs.get("interruption")
            and isinstance(window, dict)
            and isinstance(window.get("tail_rollback"), dict)
            and result.get("success")
            and state.options.slot_protocol
        ):
            return self._insert_slot_tokens(result, state, len(kwargs.get("text_token_ids") or ()))
        return result

    def _slot_insertions(
        self, ids: list[int], slot: DuplexSlotTokenIds, *, tools_enabled=False, event_count=0
    ) -> Iterator[tuple[int, int]]:
        """Yield (offset, marker) in order, keeping the original embedding offsets."""
        boundary = getattr(self, "_cached_slot_boundary_ids", None)
        if boundary is None:
            boundary = (
                self._required_token_id("unit_token_id"),
                self._required_token_id("unit_end_token_id"),
                self._required_optional_token_id("image_start_token_id"),
                self._required_optional_token_id("image_end_token_id"),
            )
            self._cached_slot_boundary_ids = boundary
        unit, unit_end, image_start, image_end = boundary
        n_ids = len(ids)

        def next_index(token: int, start: int, stop: int) -> int:
            try:
                return ids.index(token, start, stop)
            except ValueError:
                return stop

        next_unit = next_index(unit, 0, n_ids)
        if not tools_enabled and next_unit > 0:
            end_pos = next_index(unit_end, 0, next_unit)
            if end_pos < next_unit:
                yield end_pos, slot.ai_spoken_slot_end
        while next_unit < n_ids:
            body = next_unit + 1
            next_unit = next_index(unit, body, n_ids)
            end = next_index(unit_end, body, next_unit)
            if end == n_ids:
                end -= event_count
            if body < end and ids[body] == image_start:
                yield body, slot.user_video_slot_start
                while body < end and ids[body] == image_start:
                    body = ids.index(image_end, body + 1, end) + 1
                yield body, slot.user_video_slot_end
            if body < end:
                yield body, slot.user_audio_slot_start
                yield end, slot.user_audio_slot_end
        yield n_ids, slot.ai_spoken_slot_start

    def clear_reference_cache(self) -> None:
        super().clear_reference_cache()
        self.clear_weight_caches()
        cache = getattr(self, "_tgt_size_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        self._cached_slot_boundary_ids = None
        self._batch_embed_cache_verified = False
        self._batch_embed_device = None
        self._batch_embed_device_str = None

    def _cached_slot_embed(self, token: int, ref_embeds: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_batch_embed_cache_verified", False):
            self._refresh_token_embedding_cache()
        cache = getattr(self, "_slot_embed_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._slot_embed_cache = cache
        # The slot target can differ from the model embedding device.
        key = (int(token), self._device_str_fast(ref_embeds.device), ref_embeds.dtype)
        cached = cache.get(key)
        if cached is None:
            cached = self._embed_token(token).detach()
            if cached.device != ref_embeds.device or cached.dtype != ref_embeds.dtype:
                cached = cached.to(device=ref_embeds.device, dtype=ref_embeds.dtype)
            cache[key] = cached
        return cached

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
            parts.append(self._cached_slot_embed(token, embeds))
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
