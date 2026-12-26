# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small Stage-0 AR model on vLLM Model Runner V2 (audio + text multimodal generation)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsMultiModal
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.models.haru.gdn_pdl import enable_haru_pdl_chains
from vllm_omni.model_executor.models.zonos3_small.backbone import Zonos3Backbone
from vllm_omni.model_executor.models.zonos3_small.codec_decoder import (
    Zonos3CodecDecoder,
    resolve_codec_directory,
)
from vllm_omni.model_executor.models.zonos3_small.codec_encoder import Zonos3CodecEncoder, resample_to_44k
from vllm_omni.model_executor.models.zonos3_small.constants import (
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_VOCAB_SIZE,
    CONTEXT_CODEBOOKS,
    END_TOKEN_ID,
    FRAME_WIDTH,
    NUM_CODEBOOKS,
    SAMPLE_RATE_HZ,
    TEXT_PAD_TOKEN_ID,
    TEXT_VOCAB_SIZE,
)
from vllm_omni.model_executor.models.zonos3_small.processing import (
    Zonos3SmallDummyInputsBuilder,
    Zonos3SmallMultiModalProcessor,
    Zonos3SmallProcessingInfo,
)
from vllm_omni.model_executor.models.zonos3_small.prompt import text_mask
from vllm_omni.model_executor.models.zonos3_small.refcomp import RefcompDequantizer, RefcompModule
from vllm_omni.model_executor.models.zonos3_small.sampling import (
    compute_audio_step_controls,
    sample_audio_rows,
    sample_text_tokens,
)
from vllm_omni.model_executor.models.zonos3_small.skinny_plans import register_zonos3_sm90_skinny_gemm_plans
from vllm_omni.model_executor.models.zonos3_small.wave_encoder import (
    WaveEncoder,
    load_wave_encoder,
    resolve_wave_encoder_path,
)
from vllm_omni.transformers_utils.configs.zonos3_small import Zonos3SmallConfig
from vllm_omni.utils.speaker_cache import get_speaker_cache

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    from vllm_omni.model_executor.models.zonos3_small.model_state import Zonos3ModelState

logger = init_logger(__name__)


class Zonos3Buffers:
    """Fixed-address device buffers for CUDA-graph-safe MRv2 execution."""

    def __init__(
        self,
        *,
        max_num_tokens: int,
        max_num_seqs: int,
        num_attnres_blocks: int,
        num_attnres_queries: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.max_num_tokens = max_num_tokens
        self.max_num_seqs = max_num_seqs
        self.dummy_slot = max_num_seqs

        self.attnres_bank = torch.zeros((max_num_tokens, num_attnres_blocks, hidden_size), dtype=dtype, device=device)
        self.attnres_bank_logits = torch.zeros(
            (max_num_tokens, num_attnres_blocks, num_attnres_queries), dtype=torch.float32, device=device
        )
        self.attnres_rstd = torch.ones((max_num_tokens,), dtype=torch.float32, device=device)

        self.token_rows = torch.full(
            (max_num_tokens, FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.int64, device=device
        )
        self.token_rows[:, NUM_CODEBOOKS] = TEXT_PAD_TOKEN_ID
        self.token_slots = torch.full((max_num_tokens,), self.dummy_slot, dtype=torch.int64, device=device)
        self.token_from_slot = torch.ones(max_num_tokens, dtype=torch.bool, device=device)
        self.override_embeds = torch.zeros((max_num_tokens, hidden_size), dtype=dtype, device=device)
        self.override_mask = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)

        self.sample_rows = torch.zeros(max_num_seqs, dtype=torch.int64, device=device)
        self.sample_valid = torch.zeros(max_num_seqs, dtype=torch.bool, device=device)
        self.sample_is_audio = torch.ones(max_num_seqs, dtype=torch.bool, device=device)
        self.sample_slots = torch.full((max_num_seqs,), self.dummy_slot, dtype=torch.int64, device=device)
        self.sample_text_mask_id = torch.zeros(max_num_seqs, dtype=torch.int64, device=device)
        self.sampled_audio = torch.full(
            (max_num_seqs, NUM_CODEBOOKS), AUDIO_PAD_TOKEN_ID, dtype=torch.int64, device=device
        )
        self.sampled_text = torch.full((max_num_seqs,), TEXT_PAD_TOKEN_ID, dtype=torch.int64, device=device)
        self.sampled_finished = torch.zeros(max_num_seqs, dtype=torch.bool, device=device)
        self.emitted_audio_frame = torch.full((max_num_seqs, NUM_CODEBOOKS), -1, dtype=torch.int16, device=device)

        self.slot_rows = torch.full(
            (max_num_seqs + 1, FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.int64, device=device
        )
        self.slot_rows[:, NUM_CODEBOOKS] = TEXT_PAD_TOKEN_ID
        self.slot_temperature = torch.ones(max_num_seqs + 1, dtype=torch.float32, device=device)
        self.slot_top_k = torch.full((max_num_seqs + 1,), -1, dtype=torch.int64, device=device)
        self.slot_top_p = torch.ones(max_num_seqs + 1, dtype=torch.float32, device=device)
        self.slot_seed = torch.zeros(max_num_seqs + 1, dtype=torch.int64, device=device)
        self.slot_step = torch.zeros(max_num_seqs + 1, dtype=torch.int64, device=device)
        self.slot_span_end = torch.full((max_num_seqs + 1,), -1, dtype=torch.int64, device=device)
        self.slot_max_steps = torch.full((max_num_seqs + 1,), 9000, dtype=torch.int64, device=device)
        self.slot_stop_token = torch.full((max_num_seqs + 1,), END_TOKEN_ID, dtype=torch.int64, device=device)
        self.slot_finished = torch.zeros(max_num_seqs + 1, dtype=torch.bool, device=device)
        self.slot_shear_ring = torch.zeros(
            (max_num_seqs + 1, NUM_CODEBOOKS, NUM_CODEBOOKS), dtype=torch.int16, device=device
        )
        self.slot_prefix_force = torch.full(
            (max_num_seqs + 1, NUM_CODEBOOKS - 1, NUM_CODEBOOKS), -1, dtype=torch.int64, device=device
        )
        self.slot_has_prefix = torch.zeros((max_num_seqs + 1,), dtype=torch.bool, device=device)
        self.cb_range = torch.arange(NUM_CODEBOOKS, dtype=torch.int64, device=device)

        self.text_masks = torch.stack((text_mask("PLAIN"), text_mask("TRANSCRIPT"), text_mask("RAW")), dim=0).to(
            device=device
        )


@MULTIMODAL_REGISTRY.register_processor(
    Zonos3SmallMultiModalProcessor,
    info=Zonos3SmallProcessingInfo,
    dummy_inputs=Zonos3SmallDummyInputsBuilder,
)
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Zonos3SmallForConditionalGeneration(nn.Module, HasInnerState, IsHybrid, SupportsMultiModal):
    """Zonos3-Small Stage-0 AR model supporting TTS, voice cloning, ASR, translation, chat, and sound generation."""

    have_multimodal_outputs = True
    mrv2_forward_returns_tensor = True
    omni_pooler_payload_include_hidden = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        config = vllm_config.model_config.hf_config
        if not isinstance(config, Zonos3SmallConfig):
            config = Zonos3SmallConfig(**config.to_dict())
        self.config: Zonos3SmallConfig = config

        register_zonos3_sm90_skinny_gemm_plans()

        self.embed_audio_tokens = nn.Embedding(CONTEXT_CODEBOOKS * config.audio_vocab_size, config.hidden_size)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model = Zonos3Backbone(config, vllm_config=vllm_config, prefix=f"{prefix}.model" if prefix else "model")
        enable_haru_pdl_chains(self.model)
        self.refcomp = RefcompModule(config)

        self.lm_head = nn.Linear(config.hidden_size, NUM_CODEBOOKS * AUDIO_VOCAB_SIZE, bias=False)
        self.text_lm_head = nn.Linear(config.hidden_size, TEXT_VOCAB_SIZE, bias=False)

        self._codec_encoder: Zonos3CodecEncoder | None = None
        self._wave_encoder: WaveEncoder | None = None
        self.step_buffers: Zonos3Buffers | None = None
        self._sample_audio_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._sample_graph_pool: tuple[int, int] | None = None

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> tuple[tuple[int, int], tuple[int, int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def ensure_buffers(self, device: torch.device) -> Zonos3Buffers:
        if self.step_buffers is None or self.step_buffers.attnres_bank.device != device:
            sched = self.vllm_config.scheduler_config
            max_tokens = int(getattr(sched, "max_num_batched_tokens", 4096) or 4096)
            max_seqs = int(getattr(sched, "max_num_seqs", 64) or 64)
            model_dtype = self.vllm_config.model_config.dtype
            if not isinstance(model_dtype, torch.dtype):
                model_dtype = torch.bfloat16
            self.step_buffers = Zonos3Buffers(
                max_num_tokens=max_tokens,
                max_num_seqs=max_seqs,
                num_attnres_blocks=self.config.num_attnres_blocks,
                num_attnres_queries=self.config.num_attnres_queries,
                hidden_size=self.config.hidden_size,
                dtype=model_dtype,
                device=device,
            )
        return self.step_buffers

    def create_mrv2_model_state(
        self,
        vllm_config: VllmConfig,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> Zonos3ModelState:
        from vllm_omni.model_executor.models.zonos3_small.model_state import Zonos3ModelState

        self.ensure_buffers(device)
        return Zonos3ModelState(vllm_config, self, encoder_cache, device)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: object = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del multimodal_embeddings, is_multimodal
        return self.embed_tokens(input_ids)

    def embed_multimodal(self, **kwargs: object) -> list[torch.Tensor]:
        """Encode multimodal audio waveforms into compressed ``refcomp`` embeddings."""
        raw_wavs = kwargs.get("audio_wavs")
        raw_lens = kwargs.get("audio_num_samples")
        if raw_wavs is None:
            return []
        if isinstance(raw_wavs, torch.Tensor) and raw_wavs.ndim == 2:
            wav_list: list[object] = list(raw_wavs.unbind(0))
        elif isinstance(raw_wavs, (list, tuple)):
            wav_list = list(raw_wavs)
        else:
            wav_list = [raw_wavs]
        len_list = (
            raw_lens.tolist()
            if isinstance(raw_lens, torch.Tensor)
            else (list(raw_lens) if isinstance(raw_lens, (list, tuple)) else [None] * len(wav_list))
        )
        embeds_out: list[torch.Tensor] = []
        x_user = self.config.refcomp_x_user
        for wav_obj, n_samp in zip(wav_list, len_list, strict=True):
            if not isinstance(wav_obj, torch.Tensor):
                continue
            wav = wav_obj.reshape(-1)
            if isinstance(n_samp, int) and n_samp > 0:
                wav = wav[:n_samp]
            ctx = self.encode_context_waveform(wav, SAMPLE_RATE_HZ)
            embeds_out.append(self.encode_reference_segments([(ctx, x_user)]))
        return embeds_out

    def embed_rows(
        self,
        rows: torch.Tensor,
        override_embeds: torch.Tensor | None = None,
        override_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed ``rows [N, 11]`` (audio0 + audio1 + text), apply refcomp overrides, and RMSNorm."""
        a0_ids = rows[:, 0]
        a1_ids = rows[:, 1] + AUDIO_VOCAB_SIZE
        text_ids = rows[:, NUM_CODEBOOKS]
        h = self.embed_audio_tokens(a0_ids) + self.embed_audio_tokens(a1_ids) + self.embed_tokens(text_ids)
        if override_embeds is not None and override_mask is not None:
            h = torch.where(override_mask[:, None], override_embeds.to(h.dtype), h)
        if self.config.embedding_norm:
            h = F.rms_norm(h, (self.config.hidden_size,), eps=self.config.rms_norm_eps)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del input_ids, intermediate_tensors, inputs_embeds
        n_tokens = positions.shape[0]
        buf = self.ensure_buffers(positions.device)

        slots = buf.token_slots[:n_tokens]
        from_slot = buf.token_from_slot[:n_tokens]
        rows = torch.where(from_slot[:, None], buf.slot_rows[slots], buf.token_rows[:n_tokens])
        x = self.embed_rows(rows, buf.override_embeds[:n_tokens], buf.override_mask[:n_tokens])

        hidden = self.model(
            positions,
            x,
            bank=buf.attnres_bank,
            bank_logits=buf.attnres_bank_logits,
            rstd_buf=buf.attnres_rstd,
        )
        return hidden

    @staticmethod
    def _compute_audio_step_controls(
        buf: Zonos3Buffers,
        s_slots: torch.Tensor,
        steps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(cb, cur_end, force_codes, allow_eoa)`` honoring continuation prefix tails."""
        cur_end = buf.slot_span_end[s_slots]
        cb, force_codes, allow_eoa = compute_audio_step_controls(
            buf.cb_range,
            steps,
            cur_end,
            buf.slot_max_steps[s_slots],
            buf.slot_has_prefix[s_slots],
            buf.slot_prefix_force[s_slots],
        )
        return cb, cur_end, force_codes, allow_eoa

    def _run_audio_only_gumbel_step(self, buf: Zonos3Buffers, sample_h: torch.Tensor, n_sample: int) -> None:
        """Static-shape audio-only Gumbel-max sampling + GPU AudioSpan update (CUDA-graph safe)."""
        s_slots = buf.sample_slots[:n_sample]
        temp = buf.slot_temperature[s_slots]
        top_k = buf.slot_top_k[s_slots]
        top_p = buf.slot_top_p[s_slots]
        seeds = buf.slot_seed[s_slots]
        steps = buf.slot_step[s_slots]

        valid = buf.sample_valid[:n_sample]
        already_fin = buf.slot_finished[s_slots]
        active = valid & (~already_fin)
        next_step = steps + active.to(torch.long)

        cb, cur_end, force_codes, allow_eoa = self._compute_audio_step_controls(buf, s_slots, steps)

        audio_codes = sample_audio_rows(
            sample_h,
            self.lm_head.weight,
            force_codes=force_codes,
            allow_eoa=allow_eoa,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            seeds=seeds,
            step_counters=steps,
            softcap=self.config.final_logit_softcapping,
            use_gumbel=True,
        )
        buf.sampled_audio[:n_sample].copy_(audio_codes)

        is_eoa = audio_codes == AUDIO_EOS_TOKEN_ID
        any_eoa = is_eoa.any(dim=-1)
        c_max = torch.where(is_eoa, cb, -1).max(dim=-1).values
        new_end = (steps - c_max).clamp(min=0)
        upd_end = torch.where(active & (cur_end < 0) & any_eoa, new_end, cur_end)
        buf.slot_span_end[s_slots] = upd_end

        write_row = steps % NUM_CODEBOOKS
        cur_ring = buf.slot_shear_ring[s_slots, write_row]
        buf.slot_shear_ring[s_slots, write_row] = torch.where(active[:, None], audio_codes.to(torch.int16), cur_ring)
        frame_idx = steps - (NUM_CODEBOOKS - 1)
        emit_frame = active & (frame_idx >= 0) & ((upd_end < 0) | (frame_idx < upd_end))
        ring_rows = (frame_idx[:, None] + cb) % NUM_CODEBOOKS
        unsheared = buf.slot_shear_ring[s_slots[:, None], ring_rows, cb]
        sentinel = torch.full_like(unsheared, -1)
        buf.emitted_audio_frame[:n_sample].copy_(torch.where(emit_frame[:, None], unsheared, sentinel))

        audio_done = (upd_end >= 0) & (next_step > upd_end + (NUM_CODEBOOKS - 1))
        new_fin = already_fin | (active & audio_done)
        buf.slot_finished[s_slots] = new_fin
        buf.sampled_finished[:n_sample].copy_(new_fin)

        next_audio_row = torch.full(
            (n_sample, FRAME_WIDTH), TEXT_PAD_TOKEN_ID, dtype=torch.long, device=sample_h.device
        )
        next_audio_row[:, :NUM_CODEBOOKS] = audio_codes
        existing = buf.slot_rows[s_slots]
        buf.slot_rows[s_slots] = torch.where(active[:, None], next_audio_row, existing)
        buf.slot_step[s_slots] = next_step

    @torch.no_grad()
    def sample_step_on_gpu(
        self,
        hidden: torch.Tensor,
        num_reqs: int,
        *,
        has_audio: bool,
        has_text: bool,
        use_gumbel: bool,
    ) -> None:
        """Run active output head(s), GPU AudioSpan un-shearing, and feedback row update without host sync."""
        n_tokens = hidden.shape[0]
        n_sample = min(num_reqs, n_tokens)
        if n_sample <= 0:
            return
        buf = self.ensure_buffers(hidden.device)
        sample_rows = buf.sample_rows[:n_sample].clamp(max=max(0, n_tokens - 1))
        sample_h = hidden[sample_rows]

        if has_audio and not has_text and use_gumbel and hidden.is_cuda and 1 <= n_sample <= 32:
            entry = self._sample_audio_graphs.get(n_sample)
            if entry is None:
                if self._sample_graph_pool is None:
                    self._sample_graph_pool = torch.cuda.graph_pool_handle()
                static_h = torch.zeros_like(sample_h)
                saved_slots = buf.sample_slots[:n_sample].clone()
                saved_valid = buf.sample_valid[:n_sample].clone()
                buf.sample_slots[:n_sample].fill_(buf.dummy_slot)
                buf.sample_valid[:n_sample].zero_()
                self._run_audio_only_gumbel_step(buf, static_h, n_sample)
                torch.accelerator.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._sample_graph_pool):
                    self._run_audio_only_gumbel_step(buf, static_h, n_sample)
                buf.sample_slots[:n_sample].copy_(saved_slots)
                buf.sample_valid[:n_sample].copy_(saved_valid)
                entry = (g, static_h)
                self._sample_audio_graphs[n_sample] = entry
            g, static_h = entry
            static_h.copy_(sample_h)
            g.replay()
            return

        s_slots = buf.sample_slots[:n_sample]

        temp = buf.slot_temperature[s_slots]
        top_k = buf.slot_top_k[s_slots]
        top_p = buf.slot_top_p[s_slots]
        seeds = buf.slot_seed[s_slots]
        steps = buf.slot_step[s_slots]

        is_audio = buf.sample_is_audio[:n_sample]
        valid = buf.sample_valid[:n_sample]
        already_fin = buf.slot_finished[s_slots]
        active = valid & (~already_fin)
        next_step = steps + active.to(torch.long)

        if has_audio:
            cb, cur_end, force_codes, allow_eoa = self._compute_audio_step_controls(buf, s_slots, steps)

            audio_codes = sample_audio_rows(
                sample_h,
                self.lm_head.weight,
                force_codes=force_codes,
                allow_eoa=allow_eoa,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                step_counters=steps,
                softcap=self.config.final_logit_softcapping,
                use_gumbel=use_gumbel,
            )
            buf.sampled_audio[:n_sample].copy_(audio_codes)

            is_eoa = audio_codes == AUDIO_EOS_TOKEN_ID
            any_eoa = is_eoa.any(dim=-1)
            c_max = torch.where(is_eoa, cb, -1).max(dim=-1).values
            new_end = (steps - c_max).clamp(min=0)
            upd_end = torch.where(active & is_audio & (cur_end < 0) & any_eoa, new_end, cur_end)
            buf.slot_span_end[s_slots] = upd_end

            write_row = steps % NUM_CODEBOOKS
            cur_ring = buf.slot_shear_ring[s_slots, write_row]
            buf.slot_shear_ring[s_slots, write_row] = torch.where(
                active[:, None], audio_codes.to(torch.int16), cur_ring
            )
            frame_idx = steps - (NUM_CODEBOOKS - 1)
            emit_frame = active & is_audio & (frame_idx >= 0) & ((upd_end < 0) | (frame_idx < upd_end))
            ring_rows = (frame_idx[:, None] + cb) % NUM_CODEBOOKS
            unsheared = buf.slot_shear_ring[s_slots[:, None], ring_rows, cb]
            sentinel = torch.full_like(unsheared, -1)
            buf.emitted_audio_frame[:n_sample].copy_(torch.where(emit_frame[:, None], unsheared, sentinel))
            audio_done = (upd_end >= 0) & (next_step > upd_end + (NUM_CODEBOOKS - 1))
        else:
            audio_codes = buf.sampled_audio[:n_sample]
            buf.emitted_audio_frame[:n_sample].fill_(-1)
            audio_done = torch.zeros((n_sample,), dtype=torch.bool, device=hidden.device)

        if has_text:
            allowed_text = buf.text_masks[buf.sample_text_mask_id[:n_sample]]
            text_toks = sample_text_tokens(
                sample_h,
                self.text_lm_head.weight,
                allowed_mask=allowed_text,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                step_counters=steps,
                softcap=self.config.final_logit_softcapping,
                use_gumbel=use_gumbel,
            )
            buf.sampled_text[:n_sample].copy_(text_toks)
            text_done = (text_toks == buf.slot_stop_token[s_slots]) | (next_step >= buf.slot_max_steps[s_slots])
        else:
            text_toks = buf.sampled_text[:n_sample]
            text_done = torch.zeros((n_sample,), dtype=torch.bool, device=hidden.device)

        step_done = torch.where(is_audio, audio_done, text_done)
        new_fin = already_fin | (active & step_done)
        buf.slot_finished[s_slots] = new_fin
        buf.sampled_finished[:n_sample].copy_(new_fin)

        next_audio_row = torch.full((n_sample, FRAME_WIDTH), TEXT_PAD_TOKEN_ID, dtype=torch.long, device=hidden.device)
        if has_audio:
            next_audio_row[:, :NUM_CODEBOOKS] = audio_codes
        next_text_row = torch.full((n_sample, FRAME_WIDTH), AUDIO_PAD_TOKEN_ID, dtype=torch.long, device=hidden.device)
        if has_text:
            next_text_row[:, NUM_CODEBOOKS] = text_toks
        next_row = torch.where(is_audio[:, None], next_audio_row, next_text_row)
        existing = buf.slot_rows[s_slots]
        buf.slot_rows[s_slots] = torch.where(active[:, None], next_row, existing)
        buf.slot_step[s_slots] = next_step

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute softcapped text logits for standard vLLM text-only / compatibility paths."""
        logits = self.text_lm_head(hidden_states).float()
        cap = self.config.final_logit_softcapping
        return cap * torch.tanh(logits / cap)

    def encode_reference_segments(
        self,
        segments: Sequence[tuple[torch.Tensor, int]],
        *,
        cache_key: str | None = None,
    ) -> torch.Tensor:
        """Compute (and optionally cache) ``refcomp`` override embeddings for ``[(codes, x), ...]``."""
        if cache_key is not None:
            cache = get_speaker_cache()
            cached = cache.get(("zonos3_small", cache_key, 0))
            cached_embeds = cached.get("refcomp_embeds") if isinstance(cached, dict) else None
            if isinstance(cached_embeds, torch.Tensor):
                return cached_embeds.to(device=self.embed_tokens.weight.device, dtype=self.embed_tokens.weight.dtype)
        embeds = self.refcomp.encode_segments(segments)
        if cache_key is not None:
            get_speaker_cache().put(("zonos3_small", cache_key, 0), {"refcomp_embeds": embeds.detach().cpu()})
        return embeds

    @property
    def has_wave_encoder(self) -> bool:
        return self._wave_encoder is not None

    def encode_context_waveform(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        teacher_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode context audio (voice refs, ASR/chat input): wave-encoder latents ``[F, D]`` when the
        checkpoint carries a wave encoder, else ZAC-1 codec codes ``[F, 10]``."""
        if self._wave_encoder is not None:
            wav_44k = resample_to_44k(waveform, sample_rate)
            return self._wave_encoder.encode(wav_44k)
        return self.encode_audio_waveform(waveform, sample_rate, teacher_features=teacher_features)

    def encode_audio_waveform(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        teacher_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a mono audio waveform into ``[F, 10]`` codec codes using the loaded ZAC-1 encoder."""
        if self._codec_encoder is None:
            raise RuntimeError("ZAC-1 codec encoder is not loaded; set ZONOS3_CODEC_PATH or pass ref_audio_codes.")
        wav_44k = resample_to_44k(waveform, sample_rate)
        if teacher_features is not None:
            return self._codec_encoder.encode_with_teacher_features(wav_44k, teacher_features)
        return self._codec_encoder.encode_waveform(wav_44k)

    def attach_wave_encoder(self) -> None:
        """Load the checkpoint's trained wave encoder when named by ``config.wave_encoder``."""
        wave_file = self.config.wave_encoder
        if not wave_file:
            return
        revision = getattr(self.vllm_config.model_config, "revision", None)
        path = resolve_wave_encoder_path(self.vllm_config.model_config.model, wave_file, revision=revision)
        if path is None:
            raise FileNotFoundError(
                f"Checkpoint config specifies wave_encoder={wave_file!r}, which was not found in "
                f"{self.vllm_config.model_config.model!r}"
            )
        device = self.embed_tokens.weight.device
        self._wave_encoder = load_wave_encoder(path, device)

    def attach_codec_components(self, codec_dir: str | None = None) -> None:
        """Attach ``RefcompDequantizer`` (and optional ``Zonos3CodecEncoder``) from ZAC-1 codec weights."""
        resolved = resolve_codec_directory(
            self.vllm_config.model_config.model,
            explicit_codec_path=codec_dir or self.config.codec_path,
            audio_tokenizer_name_or_path=self.config.audio_tokenizer_name_or_path,
        )
        if resolved is None:
            logger.warning("ZAC-1 codec directory not found; reference audio dequantizer unavailable until attached.")
            return
        device = self.embed_tokens.weight.device
        try:
            decoder = Zonos3CodecDecoder.from_artifact(resolved, device="cpu")
            deq = RefcompDequantizer()
            deq.load_from_codec_quantizer(decoder.quantizer)
            self.refcomp.dequantizer = deq.to(device=device, dtype=torch.float32).eval()
            logger.info("Attached Zonos3 RefcompDequantizer from %s", resolved)
        except FileNotFoundError:
            logger.debug("No codec_decoder.safetensors in %s; skipping dequantizer attach", resolved)
        try:
            self._codec_encoder = Zonos3CodecEncoder.from_artifact(resolved, device=device)
            logger.info("Attached Zonos3CodecEncoder from %s", resolved)
        except FileNotFoundError:
            logger.debug("No codec_encoder.safetensors in %s; raw waveform encoding disabled", resolved)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        backbone_weights: list[tuple[str, torch.Tensor]] = []
        refcomp_params = dict(self.refcomp.named_parameters())

        for name, tensor in weights:
            if name == "model.embeddings.embed_audio_tokens.weight":
                default_weight_loader(self.embed_audio_tokens.weight, tensor)
                loaded.add("embed_audio_tokens.weight")
            elif name == "model.embeddings.embed_tokens.weight":
                default_weight_loader(self.embed_tokens.weight, tensor)
                loaded.add("embed_tokens.weight")
            elif name == "lm_head.weight":
                default_weight_loader(self.lm_head.weight, tensor)
                loaded.add("lm_head.weight")
            elif name == "text_lm_head.weight":
                default_weight_loader(self.text_lm_head.weight, tensor)
                loaded.add("text_lm_head.weight")
            elif name.startswith("model.refcomp_"):
                sub_name = name.removeprefix("model.")
                if sub_name in refcomp_params:
                    default_weight_loader(refcomp_params[sub_name], tensor)
                    loaded.add(f"refcomp.{sub_name}")
            else:
                backbone_weights.append((name, tensor))

        for k in self.model.load_backbone_weights(backbone_weights):
            loaded.add(f"model.{k}")

        self.attach_wave_encoder()
        self.attach_codec_components()
        if self._wave_encoder is not None:
            for k in self._wave_encoder.state_dict():
                loaded.add(f"_wave_encoder.{k}")
        if self.refcomp.dequantizer is not None:
            for k in self.refcomp.dequantizer.state_dict():
                loaded.add(f"refcomp.dequantizer.{k}")
        if self._codec_encoder is not None:
            for k in self._codec_encoder.state_dict():
                loaded.add(f"_codec_encoder.{k}")
        return loaded
