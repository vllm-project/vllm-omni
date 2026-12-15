# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-1 acoustic decoder (2B FlowText2Music DiT + 48 kHz SpecDecoder) for ACE-Music-V1-Flash.

Consumes music-token chunks (``codes.audio`` of shape ``[T, 1]``) emitted by Stage 0,
maintains per-request :class:`Timeline` state keyed by ``req_id``, and emits delta
48 kHz stereo PCM waveforms shaped ``[2, N]`` (float32).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.model_executor.models.output_templates import OmniOutput

from .audio_decoder import AceMusicFlashAudioDecoder
from .constants import DEFAULT_DIT_SAMPLER, DEFAULT_DIT_STEPS, DEFAULT_REDO_FRAMES
from .dit import AceMusicFlashDiT
from .timeline import (
    CODEC_TAIL,
    SAMPLE_RATE,
    Timeline,
)

logger = init_logger(__name__)

OUTPUT_CHANNELS = 2


def _meta_int(value: object, default: int = 0) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.reshape(-1)[0].item()) if value.numel() else default
    if isinstance(value, (list, tuple)):
        return _meta_int(value[0], default) if value else default
    if isinstance(value, (int, float, str)):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _meta_bool(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.reshape(-1)[0].item()) if value.numel() else False
    if isinstance(value, (list, tuple)):
        return _meta_bool(value[0]) if value else False
    return bool(value)


def _meta_str(value: object) -> str | None:
    if isinstance(value, (list, tuple)):
        return _meta_str(value[0]) if value else None
    return value if isinstance(value, str) else None


@dataclass
class _RequestAcousticState:
    """Per-request streaming acoustic state (keyed by external request id)."""

    timeline: Timeline
    music_tokens: list[int] = field(default_factory=list)
    condition: dict[str, Any] = field(default_factory=dict)
    decoded_windows: int = 0

    def release(self) -> None:
        self.music_tokens.clear()
        self.condition.clear()
        self.timeline.release()


class AceMusicFlashAcousticForConditionalGeneration(nn.Module):
    """Stage-1 FlowText2Music 2B DiT + 48 kHz stereo SpecDecoder.

    Output contract (Invariant I1): emits **delta** stereo PCM ``[2, N]`` per step.
    Per-request state (Invariant I5): keyed strictly by ``req_id`` and freed in
    :meth:`on_requests_finished`.
    """

    input_modalities = "audio"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        del prefix
        self.vllm_config = vllm_config
        self.model_path = vllm_config.model_config.model

        self.have_multimodal_outputs = True
        self.has_preprocess = False
        self.has_postprocess = False
        self.enable_update_additional_information = True
        self.requires_raw_input_tokens = True

        extra = self._connector_extra_config()
        self.dit_steps = max(1, _meta_int(extra.get("dit_steps"), DEFAULT_DIT_STEPS))
        self.dit_sampler = str(extra.get("dit_sampler") or DEFAULT_DIT_SAMPLER)
        self.redo_frames = _meta_int(extra.get("redo_frames"), DEFAULT_REDO_FRAMES)
        self.fixed_window = _meta_bool(extra.get("fixed_window"))
        self.full_context = _meta_bool(extra.get("full_context"))

        self.dit: AceMusicFlashDiT | None = None
        self.decoder: AceMusicFlashAudioDecoder | None = None
        self._states: dict[str, _RequestAcousticState] = {}
        self._loaded = False

    def _connector_extra_config(self) -> dict[str, Any]:
        connector = getattr(self.vllm_config.model_config, "stage_connector_config", None)
        if isinstance(connector, dict):
            extra = connector.get("extra", connector)
            return extra if isinstance(extra, dict) else {}
        extra = getattr(connector, "extra", None)
        return extra if isinstance(extra, dict) else {}

    def embed_input_ids(self, input_ids: Tensor, **_: Any) -> Tensor:
        if input_ids.numel() == 0:
            return torch.empty((0, 1), device=input_ids.device, dtype=torch.float32)
        return torch.zeros((input_ids.shape[0], 1), device=input_ids.device, dtype=torch.float32)

    def compute_logits(self, hidden_states: Tensor | OmniOutput, sampling_metadata: Any = None) -> None:
        del hidden_states, sampling_metadata
        return None

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        # Stage 1 loads weights directly from `<root>/dit` and `<root>/decoder`;
        # avoid iterating the `lm/` safetensors generator.
        del weights
        return self._load_components()

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._load_components()

    def _resolve_root(self) -> Path:
        candidate = Path(self.model_path)
        if candidate.is_dir():
            if (candidate / "dit").is_dir() and (candidate / "decoder").is_dir():
                return candidate
            if (candidate.parent / "dit").is_dir() and (candidate.parent / "decoder").is_dir():
                return candidate.parent
            return candidate
        from vllm_omni.transformers_utils.repo_utils import hf_api

        local = hf_api().snapshot_download(
            self.model_path,
            revision=self.vllm_config.model_config.revision,
            cache_dir=self.vllm_config.load_config.download_dir,
            allow_patterns=["config.json", "dit/*", "decoder/*"],
        )
        return Path(local)

    def _load_components(self) -> set[str]:
        root = self._resolve_root()
        device = self.vllm_config.device_config.device
        self.dit = AceMusicFlashDiT(
            root / "dit",
            device=device,
            use_compile=True,
            use_cudagraph=True,
        )
        self.decoder = AceMusicFlashAudioDecoder(
            root / "decoder",
            device=device,
            use_compile=True,
            max_chunk_batch=2,
        )
        self._loaded = True
        loaded = {f"dit.{name}" for name, _ in self.dit.named_parameters()}
        loaded |= {f"decoder.{name}" for name, _ in self.decoder.named_parameters()}
        logger.info(
            "ACE-Music-V1-Flash acoustic loaded from %s device=%s sampler=%s steps=%d redo=%d",
            root,
            device,
            self.dit_sampler,
            self.dit_steps,
            self.redo_frames,
        )
        return loaded

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        for req_id in finished_req_ids:
            state = self._states.pop(str(req_id), None)
            if state is not None:
                logger.info(
                    "ACE-Music-V1-Flash acoustic done request=%s windows=%d frames=%d",
                    req_id,
                    state.decoded_windows,
                    len(state.music_tokens),
                )
                state.release()

    def make_omni_output(self, model_outputs: Tensor | OmniOutput | tuple, **kwargs: Any) -> OmniOutput:
        del kwargs
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        if isinstance(model_outputs, tuple) and len(model_outputs) == len(OmniOutput._fields):
            return OmniOutput(*model_outputs)
        raise TypeError(f"AceMusicFlashAcousticForConditionalGeneration expected OmniOutput, got {type(model_outputs)}")

    @staticmethod
    def _silence() -> Tensor:
        """Rank-2 empty stereo placeholder so audio concatenation preserves stereo layout."""
        return torch.zeros((OUTPUT_CHANNELS, 0), dtype=torch.float32)

    @staticmethod
    def _extract_codes(info: dict[str, Any]) -> list[int]:
        codes_section = info.get("codes")
        tensor = codes_section.get("audio") if isinstance(codes_section, dict) else info.get("codes.audio")
        if not isinstance(tensor, Tensor) or tensor.numel() == 0:
            return []
        return [int(v) for v in tensor.reshape(-1).tolist()]

    @staticmethod
    def _extract_condition(info: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any] | None:
        raw = _meta_str(meta.get("ace_condition_json")) or _meta_str(info.get("meta.ace_condition_json"))
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Ignoring malformed ace_condition_json payload: %s", exc)
            return None
        return parsed if isinstance(parsed, dict) else None

    def _render_available(
        self,
        state: _RequestAcousticState,
        *,
        closed: bool,
        seed: int,
    ) -> Tensor:
        assert self.dit is not None and self.decoder is not None
        condition = state.condition or {
            "caption": "Instrumental music",
            "lyrics": "[Instrumental]",
            "duration_seconds": max(30.0, len(state.music_tokens) / 25.0),
        }

        if self.full_context and closed and len(state.timeline.latent) == 0 and state.music_tokens:
            ref = torch.empty((0, 128), dtype=torch.float32, device=self.dit.device)
            latent, _ = self.dit.generate(
                state.music_tokens,
                condition,
                ref,
                seed=seed,
                redo=0,
                steps=self.dit_steps,
                sampler=self.dit_sampler,
                full_context=True,
            )
            pcm = self.decoder.decode(latent, start_sample=0)
            state.decoded_windows += 1
            return pcm.transpose(0, 1).contiguous().float().cpu()

        emitted_pieces: list[Tensor] = []
        while True:
            window = state.timeline.next_window(len(state.music_tokens), closed)
            if window is None:
                if closed:
                    _, tail = state.timeline.finish()
                    if tail.numel() > 0:
                        emitted_pieces.append(tail)
                break

            ref = state.timeline.reference(window)
            latent, _ = self.dit.generate(
                state.music_tokens[window.start : window.end],
                condition,
                ref,
                seed=seed,
                redo=window.redo,
                steps=self.dit_steps,
                sampler=self.dit_sampler,
                full_context=False,
            )
            pcm_start = state.timeline.pcm_start_for(window)
            # Match upstream: drop trailing CODEC_TAIL=480 samples from each window decode
            raw_pcm = self.decoder.decode(latent, start_sample=pcm_start)
            valid_len = max(0, int(raw_pcm.shape[0]) - CODEC_TAIL)
            pcm_trimmed = raw_pcm[:valid_len]
            _, delta = state.timeline.accept(
                window,
                latent,
                pcm_trimmed,
                pcm_start=pcm_start,
                codec_tail=CODEC_TAIL,
            )
            state.decoded_windows += 1
            if delta.numel() > 0:
                emitted_pieces.append(delta)

        if not emitted_pieces:
            return self._silence()
        merged = torch.cat(emitted_pieces, dim=0) if len(emitted_pieces) > 1 else emitted_pieces[0]
        # Transpose [N, 2] -> [2, N] for vLLM-Omni stereo audio consolidation.
        return merged.clamp(-1.0, 1.0).transpose(0, 1).contiguous().float().cpu()

    def forward(
        self,
        input_ids: Tensor | None = None,
        positions: Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        """Render ready streaming windows into delta ``[2, N]`` 48 kHz stereo PCM per request."""
        del input_ids, positions, intermediate_tensors, inputs_embeds
        self._ensure_loaded()
        assert self.dit is not None

        infos = runtime_additional_information
        if infos is None:
            infos = kwargs.get("model_intermediate_buffer")
        infos = infos or []
        seq_token_counts = kwargs.get("seq_token_counts")
        num_reqs = len(seq_token_counts) if seq_token_counts is not None else len(infos)

        audios: list[Tensor] = []
        sr_tensor = torch.tensor(SAMPLE_RATE, dtype=torch.int32)
        for index in range(num_reqs):
            info = infos[index] if index < len(infos) else {}
            info = info if isinstance(info, dict) else {}
            meta = info.get("meta")
            meta = meta if isinstance(meta, dict) else {}

            req_id = (
                _meta_str(meta.get("req_id")) or _meta_str(info.get("req_id")) or _meta_str(info.get("_omni_req_id"))
            )
            new_codes = self._extract_codes(info)
            is_terminal = _meta_bool(meta.get("last_chunk")) or _meta_bool(meta.get("stream_finished"))
            if not new_codes and not is_terminal:
                audios.append(self._silence())
                continue
            if req_id is None:
                raise ValueError("ACE-Music-V1-Flash acoustic payload missing req_id")

            state = self._states.get(req_id)
            if state is None:
                state = _RequestAcousticState(
                    timeline=Timeline(
                        redo=self.redo_frames,
                        fixed_window=self.fixed_window,
                        device=self.dit.device,
                    )
                )
                self._states[req_id] = state

            cond = self._extract_condition(info, meta)
            if cond is not None:
                state.condition = cond
            if new_codes:
                # Only append frames beyond what we already accumulated (handles overlapping or delta spans).
                span_start = _meta_int(meta.get("num_processed_tokens"), len(state.music_tokens))
                skip = max(0, len(state.music_tokens) - span_start)
                if skip < len(new_codes):
                    state.music_tokens.extend(new_codes[skip:])

            seed = _meta_int(meta.get("audio_seed"), 42)
            with torch.inference_mode():
                audio = self._render_available(state, closed=is_terminal, seed=seed)
            audios.append(audio)

        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": audios, "sr": [sr_tensor] * num_reqs},
        )


__all__ = ["AceMusicFlashAcousticForConditionalGeneration"]
