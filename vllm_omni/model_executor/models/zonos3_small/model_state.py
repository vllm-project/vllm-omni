# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small Model Runner V2 request state over ``MambaHybridModelState``."""

from __future__ import annotations

import secrets
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_omni.model_executor.models.zonos3_small.constants import (
    ASR_TOKEN_ID,
    ASSISTANT_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_TOKEN_ID,
    CONTEXT_AUDIO_TOKEN_ID,
    END_TOKEN_ID,
    EOS_TOKEN_ID,
    FRAME_WIDTH,
    NUM_CODEBOOKS,
    SAMPLE_RATE_HZ,
    SYSTEM_TOKEN_ID,
    TEXT_PAD_TOKEN_ID,
)
from vllm_omni.model_executor.models.zonos3_small.prompt import (
    ChatTurn,
    CtxSeg,
    Mode,
    Reference,
    Rows,
    Zonos3TextTokenizer,
    build_asr_prompt,
    build_chat_prompt,
    build_generate_prompt,
    build_raw_audio_prompt,
    build_rows,
    build_translate_prompt,
    build_tts_prompt,
    parse_history_turns,
)
from vllm_omni.model_executor.models.zonos3_small.sampling import build_prefix_force_table
from vllm_omni.model_executor.output_snapshot import PackedOutputSnapshot, RequestOutputSnapshot
from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState
from vllm_omni.worker_v2.warmup import is_warmup_request

logger = init_logger(__name__)

_TEXT_MASK_TO_ID: dict[str, int] = {"PLAIN": 0, "TRANSCRIPT": 1, "RAW": 2}


class Zonos3OutputSnapshot(PackedOutputSnapshot):
    """Per-step GPU frame snapshot (zero-sync D2H via ``OmniAsyncOutput``)."""

    def __init__(self, frames: torch.Tensor, valid: list[bool], *, partitioned: bool = False) -> None:
        dict.__init__(self, {"codes": {"audio": self._rows(frames, valid)}})
        self._frames = frames
        self._valid = valid
        self._partitioned = partitioned
        self.producer_event = None

    @staticmethod
    def _rows(frames: torch.Tensor, valid: list[bool]) -> list[torch.Tensor]:
        empty = frames.new_empty((0, frames.shape[-1]))
        return [row if ok else empty for row, ok in zip(frames.split(1), valid, strict=True)]

    def copy_to_cpu(self, copy_tensor):
        rows = self._rows(copy_tensor(self._frames), self._valid)
        if self._partitioned:
            return RequestOutputSnapshot([{"codes.audio": row} for row in rows])
        return {"codes": {"audio": rows}}


@dataclass
class _RequestTrack:
    req_id: str
    slot: int
    mode: Mode
    prompt_len: int
    text_mask_id: int = 0
    stop_token_id: int = END_TOKEN_ID
    max_text_tokens: int = 1024
    prompt_rows: Rows | None = None
    override_embeds: torch.Tensor | None = None
    unfiltered_sampling: bool = True


class Zonos3ModelState(OmniModelState, MambaHybridModelState):
    """MRv2 request lifecycle state for Zonos3-Small over ``MambaHybridModelState``."""

    def __init__(self, vllm_config, model, encoder_cache, device: torch.device) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.model = model
        self.step_buffers = model.ensure_buffers(device)
        self.device = device
        self.max_num_seqs = int(self.scheduler_config.max_num_seqs)
        self._partitioned = bool(getattr(vllm_config.model_config, "async_chunk", False))
        self._tracks_by_slot: dict[int, _RequestTrack] = {}
        self._valid_rows: list[bool] = []
        self._has_audio: bool = False
        self._has_text: bool = False
        self._use_gumbel: bool = True
        self._tokenizer: Zonos3TextTokenizer | None = None

        pin = device.type == "cuda"
        max_tok = self.step_buffers.max_num_tokens
        max_seq = self.step_buffers.max_num_seqs
        self._cpu_token_slots = torch.empty(max_tok, dtype=torch.int64, pin_memory=pin)
        self._cpu_token_from_slot = torch.empty(max_tok, dtype=torch.bool, pin_memory=pin)
        self._cpu_sample_rows = torch.empty(max_seq, dtype=torch.int64, pin_memory=pin)
        self._cpu_sample_slots = torch.empty(max_seq, dtype=torch.int64, pin_memory=pin)
        self._cpu_sample_valid = torch.empty(max_seq, dtype=torch.bool, pin_memory=pin)
        self._cpu_sample_is_audio = torch.empty(max_seq, dtype=torch.bool, pin_memory=pin)
        self._cpu_sample_text_mask_id = torch.empty(max_seq, dtype=torch.int64, pin_memory=pin)

    def _get_tokenizer(self) -> Zonos3TextTokenizer:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(self.vllm_config.model_config.model)
            self._tokenizer = Zonos3TextTokenizer(hf_tok)
        return self._tokenizer

    def _request_info(self, req_index: int) -> dict[str, object]:
        info = dict(self.intermediate_buffer.buffers[req_index])
        extra = info.pop("additional_information", None)
        if isinstance(extra, dict):
            info = {**extra, **info}
        return info

    def _resolve_audio_codes(
        self, info: dict[str, object], codes_key: str, wav_key: str, sr_key: str, *, for_context: bool = True
    ) -> torch.Tensor | None:
        codes = info.get(codes_key)
        if isinstance(codes, torch.Tensor):
            return codes
        wav = info.get(wav_key)
        if isinstance(wav, torch.Tensor):
            sr = int(info.get(sr_key, SAMPLE_RATE_HZ)) if isinstance(info.get(sr_key), (int, float)) else SAMPLE_RATE_HZ
            if for_context:
                return self.model.encode_context_waveform(wav, sr)
            return self.model.encode_audio_waveform(wav, sr)
        return None

    def _build_mm_chat_rows(
        self, prompt_ids: list[int], mm_features: object, max_tokens: int
    ) -> tuple[Rows, Mode, int, str, int, torch.Tensor | None, torch.Tensor | None]:
        tokens = torch.full((len(prompt_ids), FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.long)
        tokens[:, NUM_CODEBOOKS] = torch.tensor(prompt_ids, dtype=torch.long)

        ctx_segs: list[CtxSeg] = []
        override_parts: list[torch.Tensor] = []
        features_list = list(mm_features) if isinstance(mm_features, (list, tuple)) else []
        if features_list:
            spans: list[tuple[int, int]] = []
            idx = 0
            while idx < len(prompt_ids):
                if prompt_ids[idx] == CONTEXT_AUDIO_TOKEN_ID:
                    start = idx
                    while idx < len(prompt_ids) and prompt_ids[idx] == CONTEXT_AUDIO_TOKEN_ID:
                        idx += 1
                    spans.append((start, idx - start))
                else:
                    idx += 1
            x_user = self.model.config.refcomp_x_user
            for (row_start, n_rows), feat in zip(spans, features_list, strict=False):
                tokens[row_start : row_start + n_rows, NUM_CODEBOOKS] = TEXT_PAD_TOKEN_ID
                data = getattr(feat, "data", None)
                if not isinstance(data, Mapping) or "audio_wavs" not in data:
                    continue
                wav_entry = data["audio_wavs"]
                wav = getattr(wav_entry, "data", wav_entry)
                if not isinstance(wav, torch.Tensor):
                    continue
                ctx = self.model.encode_context_waveform(wav.reshape(-1), SAMPLE_RATE_HZ)
                emb = self.model.encode_reference_segments([(ctx, x_user)])
                ctx_segs.append(CtxSeg(codes=ctx, row=row_start, rows=n_rows, x=x_user))
                if emb.shape[0] >= n_rows:
                    emb = emb[:n_rows]
                else:
                    pad = emb.new_zeros((n_rows - emb.shape[0], emb.shape[1]))
                    emb = torch.cat((emb, pad), dim=0)
                override_parts.append(emb)

        override_embeds = torch.cat(override_parts, dim=0) if override_parts else None
        is_audio_reply = (
            len(prompt_ids) >= 2 and prompt_ids[-2] == ASSISTANT_TOKEN_ID and prompt_ids[-1] == AUDIO_TOKEN_ID
        )
        mode = Mode.AUDIO if is_audio_reply else Mode.TEXT
        if len(prompt_ids) >= 2 and prompt_ids[0] == SYSTEM_TOKEN_ID:
            mask_name = "TRANSCRIPT" if prompt_ids[1] == ASR_TOKEN_ID else "PLAIN"
            stop_id = END_TOKEN_ID
        else:
            mask_name = "RAW"
            stop_id = EOS_TOKEN_ID
        return Rows(tokens, ctx_segs), mode, max(1, max_tokens), mask_name, stop_id, override_embeds, None

    def _build_request_rows(
        self, req_id: str, prompt_ids: list[int], info: dict[str, object], max_tokens: int, mm_features: object = None
    ) -> tuple[Rows, Mode, int, str, int, torch.Tensor | None, torch.Tensor | None]:
        task = info.get("task") if isinstance(info.get("task"), str) else None
        if is_warmup_request(req_id):
            tokens = torch.full((len(prompt_ids), FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.long)
            tokens[:, NUM_CODEBOOKS] = torch.tensor(prompt_ids, dtype=torch.long)
            return Rows(tokens, []), Mode.TEXT, 1, "PLAIN", END_TOKEN_ID, None, None
        if not task:
            return self._build_mm_chat_rows(prompt_ids, mm_features, max_tokens)

        tok = self._get_tokenizer()
        text = str(info.get("text", ""))
        is_continue = task == "continue"
        ref_codes = self._resolve_audio_codes(
            info, "ref_codes", "ref_audio_wav", "ref_audio_sr", for_context=not is_continue
        )
        audio_codes = (
            self._resolve_audio_codes(info, "audio_codes", "audio_wav", "audio_sr", for_context=not is_continue)
            or ref_codes
        )
        max_frames_val = info.get("max_frames")
        max_frames = int(max_frames_val) if isinstance(max_frames_val, (int, float)) else None
        x_user = self.model.config.refcomp_x_user
        x_tts = self.model.config.refcomp_x_tts

        if task == "generate":
            task_prompt = build_generate_prompt(tok, text, max_frames=max_frames or 300)
        elif task == "continue":
            if audio_codes is None:
                raise ValueError("task='continue' requires ref_audio_wav or ref_codes")
            task_prompt = build_raw_audio_prompt(audio_codes, max_frames=max_frames or 300)
        elif task == "asr":
            if audio_codes is None:
                raise ValueError("task='asr' requires audio_wav or audio_codes")
            instr = info.get("instructions")
            task_prompt = build_asr_prompt(
                tok,
                audio_codes,
                instructions=instr if isinstance(instr, (str, list)) else None,
                pauses=bool(info.get("pauses", False)),
                max_tokens=max_tokens,
                x_user=x_user,
            )
        elif task == "translate":
            if audio_codes is None:
                raise ValueError("task='translate' requires audio_wav or audio_codes")
            task_prompt = build_translate_prompt(
                tok,
                audio_codes,
                language=str(info.get("language", "English")),
                max_tokens=max_tokens,
                x_user=x_user,
            )
        elif task in ("chat", "caption"):
            parts: list[torch.Tensor | str] = []
            if audio_codes is not None:
                parts.append(audio_codes)
            prompt_text = text or ("Describe this audio." if task == "caption" else "")
            if prompt_text:
                parts.append(prompt_text)
            turns = [ChatTurn(role="user", parts=tuple(parts))]
            task_prompt = build_chat_prompt(
                tok,
                turns,
                task=task,
                max_tokens=max_tokens,
                x_user=x_user,
            )
        else:
            voices: list[Reference] = []
            if ref_codes is not None:
                ref_text = info.get("ref_text")
                voices.append(Reference(codes=ref_codes, transcript=str(ref_text) if ref_text else None))
            instructions = info.get("instructions")
            pauses = bool(info.get("pauses", False))
            history = parse_history_turns(info.get("history"))
            task_prompt = build_tts_prompt(
                tok,
                text,
                voices=voices,
                instructions=instructions if isinstance(instructions, (str, list)) else None,
                pauses=pauses,
                history=history,
                max_frames=max_frames,
                x_tts=x_tts,
            )

        rows = build_rows(task_prompt.ops)
        override_embeds: torch.Tensor | None = None
        if rows.ctx:
            segments = [(seg.codes, seg.x) for seg in rows.ctx]
            override_embeds = self.model.encode_reference_segments(segments)
        return (
            rows,
            task_prompt.mode,
            task_prompt.max_steps,
            task_prompt.text_mask_name,
            task_prompt.stop_token_id,
            override_embeds,
            task_prompt.prefix_codes,
        )

    def add_request(self, req_index: int, new_req_data) -> None:
        super().add_request(req_index, new_req_data)
        req_id = str(new_req_data.req_id)
        prompt_ids = list(new_req_data.prompt_token_ids or [])
        params = new_req_data.sampling_params
        max_tokens = int(getattr(params, "max_tokens", 1024) or 1024) if params else 1024
        info = self._request_info(req_index) if not is_warmup_request(req_id) else {}
        rows, mode, max_steps, mask_name, stop_id, override_embeds, prefix_codes = self._build_request_rows(
            req_id, prompt_ids, info, max_tokens, mm_features=getattr(new_req_data, "mm_features", None)
        )
        self._tracks_by_slot[req_index] = _RequestTrack(
            req_id=req_id,
            slot=req_index,
            mode=mode,
            prompt_len=int(rows.tokens.shape[0]),
            text_mask_id=_TEXT_MASK_TO_ID.get(mask_name, 0),
            stop_token_id=stop_id,
            max_text_tokens=max_steps,
            prompt_rows=rows,
            override_embeds=override_embeds,
        )

        params = new_req_data.sampling_params
        temperature = float(info.get("temperature", getattr(params, "temperature", 1.0) if params else 1.0))
        top_k = int(info.get("top_k", getattr(params, "top_k", -1) if params else -1))
        top_p = float(info.get("top_p", getattr(params, "top_p", 1.0) if params else 1.0))
        raw_seed = info.get("seed", getattr(params, "seed", None) if params else None)
        seed = int(raw_seed) if raw_seed is not None else secrets.randbits(31)
        self._tracks_by_slot[req_index].unfiltered_sampling = (top_k <= 0) and (top_p >= 1.0)

        buf = self.step_buffers
        buf.slot_temperature[req_index] = temperature
        buf.slot_top_k[req_index] = top_k
        buf.slot_top_p[req_index] = top_p
        buf.slot_seed[req_index] = seed
        buf.slot_step[req_index] = 0
        buf.slot_span_end[req_index] = -1
        buf.slot_max_steps[req_index] = max_steps
        buf.slot_stop_token[req_index] = stop_id
        buf.slot_finished[req_index] = False
        buf.slot_rows[req_index, :NUM_CODEBOOKS] = AUDIO_PAD_TOKEN_ID
        buf.slot_rows[req_index, NUM_CODEBOOKS] = TEXT_PAD_TOKEN_ID
        if prefix_codes is not None and prefix_codes.shape[0] > 0:
            buf.slot_prefix_force[req_index].copy_(build_prefix_force_table(prefix_codes).to(self.device))
            buf.slot_has_prefix[req_index] = True
        else:
            buf.slot_prefix_force[req_index].fill_(-1)
            buf.slot_has_prefix[req_index] = False

    def remove_request(self, req_index_or_id) -> None:
        index = self._resolve_req_index(req_index_or_id)
        if index is not None:
            self._tracks_by_slot.pop(index, None)
        super().remove_request(req_index_or_id)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, object]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        buf = self.step_buffers
        num_samples = min(num_tokens, self.max_num_seqs)
        rows = torch.arange(num_tokens, device=self.device, dtype=torch.int64)
        buf.token_slots[:num_tokens].fill_(buf.dummy_slot)
        buf.token_from_slot[:num_tokens].fill_(True)
        buf.override_mask[:num_tokens].zero_()
        buf.sample_rows[:num_samples].copy_(rows[:num_samples])
        buf.sample_valid[:num_samples].copy_(rows[:num_samples] < num_reqs)
        buf.sample_slots[:num_samples].fill_(buf.dummy_slot)
        buf.sample_is_audio[:num_samples].fill_(True)
        return model_inputs

    def run_preprocess(self, input_batch, model_inputs, req_states=None, mtp_batch_descriptor_dispatcher=None):
        del model_inputs, req_states, mtp_batch_descriptor_dispatcher
        buf = self.step_buffers
        num_reqs = int(input_batch.num_reqs)
        padded_tokens = int(input_batch.num_tokens_after_padding)
        slots = input_batch.idx_mapping_np[:num_reqs].astype(np.int64)
        scheduled = input_batch.num_scheduled_tokens[:num_reqs]
        computed = input_batch.num_computed_tokens_np[:num_reqs]
        starts = input_batch.query_start_loc_np[:num_reqs]
        num_samples = min(padded_tokens, self.max_num_seqs)

        buf.override_mask[:padded_tokens].zero_()
        cpu_tok_slots = self._cpu_token_slots[:padded_tokens]
        cpu_tok_from = self._cpu_token_from_slot[:padded_tokens]
        cpu_tok_slots.fill_(buf.dummy_slot)
        cpu_tok_from.fill_(True)

        cpu_s_rows = self._cpu_sample_rows[:num_samples]
        cpu_s_slots = self._cpu_sample_slots[:num_samples]
        cpu_s_valid = self._cpu_sample_valid[:num_samples]
        cpu_s_audio = self._cpu_sample_is_audio[:num_samples]
        cpu_s_mask = self._cpu_sample_text_mask_id[:num_samples]
        cpu_s_rows.zero_()
        cpu_s_slots.fill_(buf.dummy_slot)
        cpu_s_valid.zero_()
        cpu_s_audio.fill_(True)
        cpu_s_mask.zero_()

        valid_flags: list[bool] = []
        has_audio = False
        has_text = False
        use_gumbel = True
        for idx in range(num_reqs):
            slot = int(slots[idx])
            start = int(starts[idx])
            count = int(scheduled[idx])
            done = int(computed[idx])
            track = self._tracks_by_slot.get(slot)
            if track is None:
                valid_flags.append(False)
                continue

            cpu_tok_slots[start : start + count].fill_(slot)
            is_prefill_chunk = done < track.prompt_len
            if is_prefill_chunk and track.prompt_rows is not None:
                end = min(done + count, track.prompt_len)
                n_copy = end - done
                cpu_tok_from[start : start + n_copy].fill_(False)
                buf.token_rows[start : start + n_copy].copy_(
                    track.prompt_rows.tokens[done:end].to(device=self.device, dtype=torch.long),
                    non_blocking=True,
                )
                if track.override_embeds is not None and track.prompt_rows.ctx:
                    emb_offset = 0
                    for seg in track.prompt_rows.ctx:
                        seg_lo = max(seg.row, done)
                        seg_hi = min(seg.row + seg.rows, end)
                        if seg_hi > seg_lo:
                            dst_lo = start + (seg_lo - done)
                            dst_hi = start + (seg_hi - done)
                            src_lo = emb_offset + (seg_lo - seg.row)
                            src_hi = emb_offset + (seg_hi - seg.row)
                            buf.override_embeds[dst_lo:dst_hi].copy_(track.override_embeds[src_lo:src_hi])
                            buf.override_mask[dst_lo:dst_hi].fill_(True)
                        emb_offset += seg.rows

            will_sample = done + count >= track.prompt_len
            valid_flags.append(will_sample)
            if will_sample:
                if track.mode is Mode.AUDIO:
                    has_audio = True
                else:
                    has_text = True
                if not track.unfiltered_sampling:
                    use_gumbel = False
            cpu_s_rows[idx] = start + count - 1
            cpu_s_slots[idx] = slot
            cpu_s_valid[idx] = will_sample
            cpu_s_audio[idx] = track.mode is Mode.AUDIO
            cpu_s_mask[idx] = track.text_mask_id

        buf.token_slots[:padded_tokens].copy_(cpu_tok_slots, non_blocking=True)
        buf.token_from_slot[:padded_tokens].copy_(cpu_tok_from, non_blocking=True)
        buf.sample_rows[:num_samples].copy_(cpu_s_rows, non_blocking=True)
        buf.sample_slots[:num_samples].copy_(cpu_s_slots, non_blocking=True)
        buf.sample_valid[:num_samples].copy_(cpu_s_valid, non_blocking=True)
        buf.sample_is_audio[:num_samples].copy_(cpu_s_audio, non_blocking=True)
        buf.sample_text_mask_id[:num_samples].copy_(cpu_s_mask, non_blocking=True)
        self._valid_rows = valid_flags
        self._has_audio = has_audio
        self._has_text = has_text
        self._use_gumbel = use_gumbel

    def sample_determined_tokens(self, batch, sampler):
        num_reqs = int(batch.num_reqs)
        buf = self.step_buffers
        is_audio = buf.sample_is_audio[:num_reqs]
        text_t = buf.sampled_text[:num_reqs]
        fin = buf.sampled_finished[:num_reqs]
        tokens_1d = torch.where(is_audio, torch.zeros_like(text_t), text_t)
        tokens_1d = torch.where(fin, torch.full_like(tokens_1d, END_TOKEN_ID), tokens_1d)
        tokens = tokens_1d.unsqueeze(-1).clone()
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            batch.seq_lens.new_ones(num_reqs),
            batch.seq_lens,
            batch.cu_num_logits,
            batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(tokens, None, None, num_sampled, num_rejected)

    def postprocess_model_output(self, model_output, input_batch, req_states):
        del req_states
        hidden = model_output.text_hidden_states if hasattr(model_output, "text_hidden_states") else model_output
        num_reqs = int(input_batch.num_reqs)
        self.model.sample_step_on_gpu(
            hidden,
            num_reqs,
            has_audio=self._has_audio,
            has_text=self._has_text,
            use_gumbel=self._use_gumbel,
        )
        frames = self.step_buffers.emitted_audio_frame[:num_reqs].clone()
        valid = self._valid_rows[:num_reqs] if len(self._valid_rows) >= num_reqs else [False] * num_reqs
        return hidden, Zonos3OutputSnapshot(frames, valid, partitioned=self._partitioned)
