# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 5.5 duplex Thinker with streaming Whisper and hybrid Qwen3.5."""

from collections.abc import Iterable
from dataclasses import astuple

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5
from vllm.v1.outputs import SamplerOutput

from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMForConditionalGeneration as StreamingAudio,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMWhisperEncoder,
    MultiModalProjector,
)

from .duplex.canvas import Canvas, apply_canvas_positions
from .duplex.sampling import UnitSampler
from .duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
from .duplex.tool_sampling import SlotDecoder
from .duplex.vision import DuplexVisionEmbeddings


class DuplexThinker(MiniCPMO5_5):
    """Keep the native vLLM weight mapping, vision tower and language model."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.vpm.embeddings = DuplexVisionEmbeddings(self.config.vision_config)

    def init_audio_module(self, *, vllm_config: VllmConfig, prefix: str = ""):
        audio = self.config.audio_config
        audio._attn_implementation = "sdpa"
        self.audio_avg_pooler = nn.AvgPool1d(self.config.audio_pool_step)
        self.audio_projection_layer = MultiModalProjector(in_dim=audio.d_model, out_dim=self.embed_dim)
        self.audio_past_key_values = None
        return MiniCPMWhisperEncoder(audio)

    get_audio_hidden_states = StreamingAudio.get_audio_hidden_states
    get_audio_embedding_streaming = StreamingAudio.get_audio_embedding_streaming
    subsequent_chunk_mask = StreamingAudio.subsequent_chunk_mask
    _get_feat_extract_output_lengths = StreamingAudio._get_feat_extract_output_lengths
    _project_pooled_audio = StreamingAudio._project_pooled_audio
    _encode_audio_features = StreamingAudio._encode_audio_features

    def get_audio_embedding(self, data, chunk_length=None):
        return StreamingAudio.get_audio_hidden_states(self, data)

    def get_vision_hidden_states(self, data, downsample_mode=None):
        return super().get_vision_hidden_states(data, downsample_mode or "16x")


class MiniCPMO55OmniForConditionalGeneration(MiniCPMO45OmniForConditionalGeneration, HasInnerState, IsHybrid):
    """Stage 0 shares the MiniCPM-o session lifecycle and uses 5.5 unit decisions."""

    model_stage = "llm"
    has_preprocess = True
    requires_raw_input_tokens = True
    preprocess_keeps_mm_inputs = True
    use_async_omni_output = True
    supports_mrv2_prefix_cache_outputs = False
    supports_encoder_tp_data = True
    _colocated_npu_duplex = False
    talker = None
    prefer_model_sampler = True
    have_multimodal_outputs = True
    packed_modules_mapping = MiniCPMO5_5.packed_modules_mapping
    get_mamba_state_dtype_from_config = MiniCPMO5_5.get_mamba_state_dtype_from_config
    get_mamba_state_shape_from_config = MiniCPMO5_5.get_mamba_state_shape_from_config
    get_mamba_state_copy_func = MiniCPMO5_5.get_mamba_state_copy_func
    _mrope_stage_full_context = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        mc = vllm_config.model_config
        # Full graph replay skips forward(), including the per-step Canvas update.
        graph_mode = vllm_config.compilation_config.cudagraph_mode
        if graph_mode is not None and graph_mode.has_full_cudagraphs():
            raise ValueError(
                "MiniCPM-o 5.5 duplex updates Canvas positions in forward(). Set enforce_eager=True on stage 0."
            )
        self.config = mc.hf_config
        self.multimodal_config = mc.multimodal_config
        self.quant_config = vllm_config.quant_config
        self._language_model_names = ["thinker.language_model"]
        self._emits_downstream_latent = bool(getattr(mc, "has_downstream_stages", False))
        self.omni_pooler_payload_include_hidden = self._emits_downstream_latent
        self.thinker = DuplexThinker(vllm_config=vllm_config, prefix=prefix)
        self.make_empty_intermediate_tensors = self.thinker.make_empty_intermediate_tensors
        with torch.device("cpu"):
            helper = MiniCPMO55Stage0DuplexRuntime(
                self, model_path=mc.model, device=str(next(self.thinker.parameters()).device)
            )
        self._minicpmo45_duplex_data_plane_helper = helper
        self._minicpmo45_tokenizer_cache = helper.tokenizer
        self.unit_sampler = UnitSampler.from_tokenizer(helper.tokenizer)
        self.slot_decoder = SlotDecoder.from_tokenizer(helper.tokenizer)

    @property
    def model(self):
        return self.thinker

    @property
    def lm_head(self):
        return self.thinker.language_model.lm_head

    def get_multimodal_embeddings(self, **kwargs):
        return self.thinker.embed_multimodal(**kwargs)

    def get_input_embeddings(self, input_ids, multimodal_embeddings=None):
        return self.thinker.embed_input_ids(input_ids, multimodal_embeddings)

    def get_mrope_input_positions(self, input_tokens, mm_features):
        return torch.arange(len(input_tokens)).expand(3, -1), 0

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        model_intermediate_buffer=None,
        seq_token_counts=None,
        **kwargs,
    ):
        if model_intermediate_buffer is not None:
            apply_canvas_positions(positions, model_intermediate_buffer, seq_token_counts)
        return self.thinker(
            input_ids=None if inputs_embeds is not None else input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = self.thinker.load_weights(weights)
        return {f"thinker.{name}" for name in loaded}

    def preprocess(self, input_ids, input_embeds=None, **kwargs):
        duplex = kwargs.get("duplex")
        if not isinstance(duplex, dict) or not duplex.get("data_plane"):
            return super().preprocess(input_ids, input_embeds, **kwargs)
        offset = int(kwargs.get("_omni_num_computed_tokens", kwargs.get("duplex_token_offset", 0)))
        prompt_len = int(kwargs.get("_omni_prompt_len", kwargs.get("duplex_prompt_len", len(input_ids))))
        if offset >= prompt_len:
            input_embeds = None
        ids, embeds, updates = super().preprocess(input_ids, input_embeds, **kwargs)
        helper = self._duplex_data_plane_helper()
        state = helper.sessions.get(duplex["session_id"])
        info = updates.get("duplex", {})
        if state is None or (offset < prompt_len and not info.get("success")):
            updates["request_error"] = info.get("reason") or "Duplex prefill failed"
            return ids, embeds, updates
        if offset < prompt_len:
            identity = state.prepared_append_identity
            if getattr(state, "canvas_identity", None) != identity:
                tokens = state.prepared_input_token_ids
                start = prompt_len - len(tokens)
                previous = getattr(state, "canvas", None)
                if start != offset:
                    updates["request_error"] = f"Duplex append starts at {start}, scheduled at {offset}"
                    return ids, embeds, updates
                state.canvas = Canvas.build(
                    start,
                    previous.delta if previous else 0,
                    tokens,
                    duplex["payload"].get("frame_grids", ()),
                    helper.image_start_token_id,
                    helper.image_end_token_id,
                )
                state.canvas_identity = identity
        updates["canvas_positions"] = state.canvas.slice(offset, len(ids))
        return ids, embeds, updates

    def _sample_minicpmo45_native_duplex_stage0(self, logits, sampling_metadata, *, duplex_rows=None):
        # LISTEN and CHUNK_EOS end speech, but an agent must still decode
        # its non-spoken slot. Only the final sampled boundary is replayed.
        if (
            not duplex_rows
            or len(duplex_rows) != len(logits)
            or not any(
                getattr(self._minicpmo45_duplex_state_for_row(row), "tools_enabled", False) for row in duplex_rows
            )
        ):
            return super()._sample_minicpmo45_native_duplex_stage0(logits, sampling_metadata, duplex_rows=duplex_rows)
        ids = self._minicpmo45_native_duplex_token_ids()
        tokens = []
        for row, scores in enumerate(logits):
            token = self._sample_unit(scores, sampling_metadata, row)
            state = self._minicpmo45_duplex_state_for_row(row)
            if not state.tools_enabled:
                self._record_minicpmo45_duplex_terminator(row, token, ids)
            elif token == self.slot_decoder.non_spoken_end:
                state.pending_terminator_token = token
            elif token == self.unit_sampler.turn_eos:
                state.current_turn_ended = True
            elif token == self.unit_sampler.speak:
                state.current_turn_ended = False
            tokens.append(token)
        sampled = torch.tensor(tokens, dtype=torch.int32, device=logits.device)
        return SamplerOutput(sampled_token_ids=sampled.unsqueeze(-1), logprobs_tensors=None)

    def _sample_minicpmo45_native_duplex_rows_deferred(self, logits, sampling_metadata, **kwargs):
        return None

    def _sample_minicpmo45_native_duplex_rows(self, logits, sampling_metadata, *, row_idxs, token_ids, row_params):
        return [self._sample_unit(logits[i], sampling_metadata, i) for i in row_idxs]

    def _sample_unit(self, logits, metadata, row: int) -> int:
        state = self._minicpmo45_duplex_state_for_row(row)
        options = state.options
        sampler = self.unit_sampler
        generated = metadata.output_token_ids[row]
        generator = metadata.generators.get(row)
        if not generated:
            payload = self._minicpmo45_duplex_payload_for_row(row) or {}
            if payload.get("force_listen"):
                return sampler.listen
            if not state.current_turn_ended:
                return sampler.speak
            if not hasattr(state, "decision_history"):
                state.decision_history = []
            return sampler.decision(logits, options, state.decision_history, generator)
        if state.tools_enabled:
            return self.slot_decoder.sample(logits, generated, sampler, options, generator)
        if len(generated) >= options.max_new_speak_tokens_per_chunk - 1:
            return sampler.chunk_eos
        slots = astuple(self._duplex_data_plane_helper().slot_ids) if options.slot_protocol else ()
        history = state.generated_tokens
        token = sampler.text(logits, options, history, slots, generator)
        if token not in sampler.controls and options.repetition_window_size:
            history.append(token)
            del history[: -options.repetition_window_size]
        return token
