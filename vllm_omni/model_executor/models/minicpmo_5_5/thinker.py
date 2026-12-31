# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 5.5 duplex Thinker with streaming Whisper and hybrid Qwen3.5."""

from collections.abc import Iterable, Mapping
from dataclasses import astuple, replace
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.minicpmo import MiniCPMODummyInputsBuilder
from vllm.model_executor.models.minicpmo5_5 import (
    MiniCPMO5_5,
    MiniCPMO5_5MultiModalProcessor,
    MiniCPMO5_5ProcessingInfo,
)
from vllm.model_executor.models.minicpmv import MiniCPMVMultiModalDataParser
from vllm.model_executor.models.minicpmv4_7 import MiniCPMV4_7MultiModalProcessor
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalKwargsItems, NestedTensors
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing.processor import MultiModalPromptUpdates
from vllm.v1.outputs import SamplerOutput

from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMForConditionalGeneration as StreamingAudio,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMOAudioPromptMixin,
    MiniCPMOMultiModalDataParser,
    MiniCPMWhisperEncoder,
    MultiModalProjector,
)

from .duplex.canvas import Canvas, apply_canvas_positions
from .duplex.sampling import SpokenHistory, UnitSampler, must_end_spoken
from .duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
from .duplex.tool_sampling import SlotDecoder
from .duplex.vision import DuplexVisionEmbeddings, encode_uniform_frames
from .graphs import UnitGraphs

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

logger = init_logger(__name__)


class DuplexThinker(MiniCPMO5_5):
    """Keep the native vLLM weight mapping, vision tower and language model."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.vpm.embeddings = DuplexVisionEmbeddings(self.config.vision_config)
        self._duplex_max_sessions = int(getattr(vllm_config.model_config, "duplex_max_sessions", 1) or 1)
        self._enforce_eager = bool(vllm_config.model_config.enforce_eager)
        self._vision_graphs = None
        if not self._enforce_eager and vllm_config.additional_config.get("minicpmo_duplex_vision_graphs", False):
            self._vision_graphs = UnitGraphs("duplex vision", 24)

    def init_audio_module(self, *, vllm_config: VllmConfig, prefix: str = ""):
        audio = self.config.audio_config
        audio._attn_implementation = "sdpa"
        self.audio_avg_pooler = nn.AvgPool1d(self.config.audio_pool_step)
        self.audio_projection_layer = MultiModalProjector(in_dim=audio.d_model, out_dim=self.embed_dim)
        self.audio_past_key_values = None
        return MiniCPMWhisperEncoder(audio)

    get_audio_hidden_states = StreamingAudio.get_audio_hidden_states
    get_audio_embedding_streaming = StreamingAudio.get_audio_embedding_streaming
    supports_streaming_audio_batch = StreamingAudio.supports_streaming_audio_batch
    get_audio_embedding_streaming_batch = StreamingAudio.get_audio_embedding_streaming_batch
    build_streaming_audio_graph_encoder = StreamingAudio.build_streaming_audio_graph_encoder
    _duplex_audio_kv_page_positions = StreamingAudio._duplex_audio_kv_page_positions
    subsequent_chunk_mask = StreamingAudio.subsequent_chunk_mask
    _get_feat_extract_output_lengths = StreamingAudio._get_feat_extract_output_lengths
    _project_pooled_audio = StreamingAudio._project_pooled_audio
    _encode_audio_features = StreamingAudio._encode_audio_features

    def get_audio_embedding(self, data, chunk_length=None):
        return StreamingAudio.get_audio_hidden_states(self, data)

    def get_vision_hidden_states(self, data, downsample_mode=None):
        pixels = data["pixel_values"]
        if (
            getattr(self, "_vision_graphs", None) is not None
            and pixels
            and (pixels[0].is_cuda or pixels[0].device.type == "npu")
            and data["tgt_sizes"].device.type == "cpu"
            and downsample_mode in (None, "16x")
        ):
            result = encode_uniform_frames(self, pixels, data["tgt_sizes"], self._vision_graphs)
            if result is not None:
                return result
        if len(pixels) > 1 and any(p.shape[-1] != pixels[0].shape[-1] for p in pixels[1:]):
            data = {**data, "tgt_sizes": data["tgt_sizes"].to(pixels[0].device, non_blocking=True)}
        return super().get_vision_hidden_states(data, downsample_mode or "16x")


class MiniCPMO55DataParser(MiniCPMVMultiModalDataParser, MiniCPMOMultiModalDataParser):
    """Use vLLM's visual embedding items and Omni's audio embedding items."""


class MiniCPMO55ProcessingInfo(MiniCPMOAudioPromptMixin, MiniCPMO5_5ProcessingInfo):
    def get_data_parser(self):
        return MiniCPMO55DataParser(
            target_sr=self.get_default_audio_sampling_rate(), expected_hidden_size=self._get_expected_hidden_size()
        )


class MiniCPMO55Processor(MiniCPMO5_5MultiModalProcessor):
    def apply(self, inputs, timing_ctx):
        return super().apply(self.info.with_tts_prompt(inputs), timing_ctx)

    def process_mm_inputs(
        self, mm_data: Mapping[str, object], mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, NestedTensors]:
        vision_kwargs = {k: v for k, v in mm_kwargs.items() if k not in ("chunk_input", "live_duplex_unit", "use_tts")}
        audio_kwargs = {"chunk_input": self.info.get_audio_chunk_input(mm_kwargs)}
        return {
            **MiniCPMV4_7MultiModalProcessor.process_mm_inputs(self, mm_data, vision_kwargs),
            **self.process_audios(mm_data, audio_kwargs),
        }

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        vision = MiniCPMV4_7MultiModalProcessor._get_prompt_updates(
            self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs
        )
        audio = self.info.get_audio_prompt_update(
            mm_items, hf_processor_mm_kwargs, chunk_input=self.info.get_audio_chunk_input(hf_processor_mm_kwargs)
        )
        return [*vision, audio]

    def _get_mm_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> MultiModalPromptUpdates:
        """Accept checkpoint markers as aliases of the resolved native replacements."""
        updates = dict(super()._get_mm_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs))
        aliases = {"image": "(<image>./</image>)", "video": "(<video>./</video>)", "audio": "<audio>./</audio>"}
        for modality, marker in aliases.items():
            if items := updates.get(modality):
                target = self.info.get_tokenizer().encode(marker, add_special_tokens=False)
                updates[modality] = [[*choices, replace(choices[0], target=target)] for choices in items]
        return updates


@MULTIMODAL_REGISTRY.register_processor(
    MiniCPMO55Processor, info=MiniCPMO55ProcessingInfo, dummy_inputs=MiniCPMODummyInputsBuilder
)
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
    get_placeholder_str = MiniCPMO5_5.get_placeholder_str
    packed_modules_mapping = MiniCPMO5_5.packed_modules_mapping
    get_mamba_state_dtype_from_config = MiniCPMO5_5.get_mamba_state_dtype_from_config
    get_mamba_state_shape_from_config = MiniCPMO5_5.get_mamba_state_shape_from_config
    get_mamba_state_copy_func = MiniCPMO5_5.get_mamba_state_copy_func
    _mrope_stage_full_context = True

    def create_omni_model_state(
        self, vllm_config: VllmConfig, encoder_cache: "EncoderCache | None", device: torch.device
    ) -> "OmniMambaHybridModelState":
        if device.type == "npu":
            from vllm_omni.platforms.npu.models.minicpmo_5_5_model_state import NPUMiniCPMO55ModelState

            return NPUMiniCPMO55ModelState(vllm_config, self, encoder_cache, device)

        from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

        return OmniMambaHybridModelState(vllm_config, self, encoder_cache, device)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        mc = vllm_config.model_config
        graph_mode = vllm_config.compilation_config.cudagraph_mode
        if graph_mode is not None and graph_mode.has_full_cudagraphs() and graph_mode.name != "FULL_DECODE_ONLY":
            if not (
                mc.session_mode == "turn"
                and graph_mode.name == "FULL_AND_PIECEWISE"
                and getattr(vllm_config.compilation_config, "use_breakable_cudagraph", False)
            ):
                raise ValueError("MiniCPM-o 5.5 requires decode-only graphs or breakable turn prefill graphs.")
        self.config = mc.hf_config
        self.multimodal_config = mc.multimodal_config
        self.quant_config = vllm_config.quant_config
        self._language_model_names = ["thinker.language_model"]
        self._emits_downstream_latent = bool(getattr(mc, "has_downstream_stages", False))
        self.omni_pooler_payload_include_hidden = self._emits_downstream_latent
        self.thinker = DuplexThinker(vllm_config=vllm_config, prefix=prefix)
        self.make_empty_intermediate_tensors = self.thinker.make_empty_intermediate_tensors
        self._prefill_graphs = None
        self._sampling_graphs = None
        if mc.session_mode == "turn":
            self.has_preprocess = False
            self.prefer_model_sampler = False
            self.preprocess_keeps_mm_inputs = False
            return
        if (
            not mc.enforce_eager
            and vllm_config.parallel_config.world_size == 1
            and vllm_config.additional_config.get("minicpmo_duplex_prefill_graphs", False)
        ):
            from .duplex.prefill import PrefillGraphs

            self._prefill_graphs = PrefillGraphs(mc.max_model_len)
        early = vllm_config.parallel_config.world_size == 1 and vllm_config.additional_config.get(
            "minicpmo_duplex_early_cpu_preprocessing", False
        )
        with torch.device("cpu"):
            helper = MiniCPMO55Stage0DuplexRuntime(
                self,
                model_path=mc.model,
                device=str(next(self.thinker.parameters()).device),
                early_cpu_preprocessing=early,
            )
        if early:
            self.early_input_prefetch = helper.prefetch_vision_cpu
        self.preprocess_batch_mrv2 = self._preprocess_batch_mrv2
        self.prepare_positions_mrv2 = apply_canvas_positions
        self._minicpmo45_duplex_data_plane_helper = helper
        self._minicpmo45_tokenizer_cache = helper.tokenizer
        if not mc.enforce_eager and vllm_config.additional_config.get("minicpmo_duplex_sampling_graphs", False):
            self._sampling_graphs = UnitGraphs("text sampling", 4)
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
        if self.vllm_config.model_config.session_mode == "turn":
            return self.thinker.get_mrope_input_positions(input_tokens, mm_features)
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
        if self.has_preprocess and model_intermediate_buffer is not None and seq_token_counts is not None:
            apply_canvas_positions(positions, model_intermediate_buffer, seq_token_counts)
        if self._prefill_graphs is not None and intermediate_tensors is None:
            hidden = self._prefill_graphs.run(self.thinker, inputs_embeds, positions, seq_token_counts)
            if hidden is not None:
                return hidden
        return self.thinker(
            input_ids=None if inputs_embeds is not None else input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = self.thinker.load_weights(weights)
        self._capture_duplex_audio_graphs()
        return {f"thinker.{name}" for name in loaded}

    def process_weights_after_loading(self) -> None:
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        if helper is not None:
            helper.clear_weight_caches()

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
        if "special_token_ids" in info:
            info["special_token_ids"].update(
                duplex_tools_enabled=int(state.tools_enabled),
                spoken_end_token_id=self.slot_decoder.spoken_end,
                non_spoken_end_token_id=self.slot_decoder.non_spoken_end,
            )
        try:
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
                        previous.delta if start and previous else 0,
                        tokens,
                        duplex["payload"].get("frame_grids", ()),
                        helper.image_start_token_id,
                        helper.image_end_token_id,
                    )
                    state.canvas_identity = identity
            updates["canvas_positions"] = state.canvas.slice(offset, len(ids))
        except ValueError as exc:
            updates["request_error"] = str(exc)
        return ids, embeds, updates

    def prepare_duplex_sampling(self, logits, sampling_metadata, rows):
        """Bind sessions for the unit-boundary Listen/Speak decision in _sample_unit_token."""
        self._minicpmo45_active_duplex_rows = [row.row_idx for row in rows]
        self._minicpmo45_duplex_row_sessions = {
            row.row_idx: row.session_id for row in rows if row.session_id is not None
        }
        self._minicpmo45_duplex_request_session_map().update(
            {row.request_id: row.session_id for row in rows if row.session_id is not None}
        )
        self._minicpmo45_duplex_row_payloads = {row.row_idx: row.payload for row in rows if row.payload is not None}
        self._minicpmo45_capture_step = self._action_capture().begin_step(rows, logits.device)
        self._minicpmo45_duplex_pinned_rows = {}

    def _sample_minicpmo45_native_duplex_stage0(self, logits, sampling_metadata, *, duplex_rows=None):
        if self.vllm_config.model_config.session_mode == "turn":
            return None
        if (
            not duplex_rows
            or len(duplex_rows) != len(logits)
            or not any(
                getattr(self._minicpmo45_duplex_state_for_row(row), "tools_enabled", False) for row in duplex_rows
            )
        ):
            return super()._sample_minicpmo45_native_duplex_stage0(logits, sampling_metadata, duplex_rows=duplex_rows)
        ids = self._minicpmo45_native_duplex_token_ids()
        terminators = self._minicpmo45_chunk_terminator_token_ids(ids)
        tokens = []
        for row, scores in enumerate(logits):
            state = self._minicpmo45_duplex_state_for_row(row)
            generated = sampling_metadata.output_token_ids[row]
            last = next((t for t in reversed(generated) if isinstance(t, int) and t >= 0), None)
            closed = last == self.slot_decoder.non_spoken_end if state.tools_enabled else last in terminators
            if closed:
                tokens.append(last)
                continue
            token = self._sample_unit(scores, sampling_metadata, row)
            if not state.tools_enabled:
                self._record_minicpmo45_duplex_terminator(row, token, ids)
            else:
                state.pending_terminator_token = token if token == self.slot_decoder.non_spoken_end else None
                if self.slot_decoder.spoken_end not in generated:
                    if token == self.unit_sampler.turn_eos:
                        state.current_turn_ended = True
                    elif token == self.unit_sampler.speak:
                        state.current_turn_ended = False
            tokens.append(token)
        sampled = torch.tensor(tokens, dtype=torch.int32, device=logits.device)
        return SamplerOutput(sampled_token_ids=sampled.unsqueeze(-1), logprobs_tensors=None)

    def _minicpmo45_duplex_row_params(self, sampling_metadata, num_rows):
        states = [self._minicpmo45_duplex_state_for_row(i) for i in range(num_rows)]
        if any(state is None or not hasattr(state, "options") for state in states):
            return super()._minicpmo45_duplex_row_params(sampling_metadata, num_rows)
        return [(state.options.temperature, state.options.top_k, state.options.top_p) for state in states]

    def _sample_minicpmo45_native_duplex_rows_deferred(self, logits, sampling_metadata, **kwargs):
        return None

    def _sample_minicpmo45_native_duplex_rows(self, logits, sampling_metadata, *, row_idxs, token_ids, row_params):
        if logits.device.type != "npu" or not row_idxs:
            return [self._sample_unit(logits[i], sampling_metadata, i) for i in row_idxs]
        return self._sample_duplex_rows_npu_batch(logits, sampling_metadata, row_idxs)

    def _fixed_unit_boundary_token(self, row: int, state, options) -> int | None:
        sampler = self.unit_sampler
        payload = self._minicpmo45_duplex_payload_for_row(row) or {}
        if payload.get("force_listen"):
            return sampler.listen
        if not state.current_turn_ended:
            return sampler.speak
        if (
            payload.get("is_speech") is False
            and not state.tools_enabled
            and not options.allow_proactive_speech
            and not state.pending_speech_context
            and not payload.get("open_assistant_turn")
        ):
            return sampler.listen
        return None

    def _record_spoken_token(self, history: SpokenHistory | list[int], options, token: int) -> None:
        if token not in self.unit_sampler.controls and options.repetition_window_size:
            history.append(token)
            if isinstance(history, list):
                del history[: -options.repetition_window_size]

    def _sample_duplex_rows_npu_batch(self, logits, metadata, row_idxs: list[int]) -> list[int]:
        sampler = self.unit_sampler
        vocab = int(logits.shape[-1])
        results: list[int | None] = [None] * len(row_idxs)
        decision_entries: list[tuple[int, int, object]] = []
        text_groups: dict[tuple, list[tuple[int, int, object, object]]] = {}
        fallback_entries: list[tuple[int, int]] = []
        slot_ids_cache: tuple[int, ...] | None = None

        for pos, row in enumerate(row_idxs):
            state = self._minicpmo45_duplex_state_for_row(row)
            options = state.options
            generated = metadata.output_token_ids[row]
            if not generated:
                fixed = self._fixed_unit_boundary_token(row, state, options)
                if fixed is not None:
                    results[pos] = fixed
                elif options.ls_decision_mode == "binary":
                    decision_entries.append((pos, row, options))
                else:
                    fallback_entries.append((pos, row))
                continue

            if state.tools_enabled:
                fallback_entries.append((pos, row))
                continue
            if must_end_spoken(generated, sampler.turn_eos, options):
                results[pos] = sampler.chunk_eos
                continue
            k = int(options.top_k)
            if options.temperature > 0.0 and 0 < k < vocab and not (options.sampling_dtype == "float32" and k == 1):
                gkey = (
                    options.temperature,
                    k,
                    options.top_p,
                    options.repetition_penalty,
                    options.repetition_window_size,
                    options.length_penalty,
                    options.sampling_dtype,
                    bool(options.slot_protocol),
                )
                text_groups.setdefault(gkey, []).append((pos, row, state, options))
            else:
                fallback_entries.append((pos, row))

        if decision_entries:
            dec_rows = [row for _, row, _ in decision_entries]
            dec_opts = [opt for _, _, opt in decision_entries]
            dec_tokens = sampler.sample_decision_batch(logits, dec_rows, dec_opts)
            for (pos, row, _), tok in zip(decision_entries, dec_tokens, strict=True):
                if tok is None:
                    fallback_entries.append((pos, row))
                else:
                    results[pos] = tok

        for entries in text_groups.values():
            first_opt = entries[0][3]
            if first_opt.slot_protocol:
                if slot_ids_cache is None:
                    slot_ids_cache = astuple(self._duplex_data_plane_helper().slot_ids)
                slots = slot_ids_cache
            else:
                slots = ()
            grp_rows = [row for _, row, _, _ in entries]
            grp_hists = [st.generated_tokens for _, _, st, _ in entries]
            grp_gens = [metadata.generators.get(row) for _, row, _, _ in entries]
            grp_tokens = sampler.sample_text_batch(logits, grp_rows, first_opt, grp_hists, slots, grp_gens)
            for (pos, row, st, opt), tok in zip(entries, grp_tokens, strict=True):
                if tok is None:
                    fallback_entries.append((pos, row))
                else:
                    # A previous single-row fallback may already own the device cache.
                    history = st.generated_tokens
                    if getattr(st, "spoken_history", None) is not None:
                        history = SpokenHistory.for_session(st, logits)
                    self._record_spoken_token(history, opt, tok)
                    results[pos] = tok

        for pos, row in fallback_entries:
            results[pos] = self._sample_unit(logits[row], metadata, row)

        return [int(tok) for tok in results]

    def _sample_unit(self, logits, metadata, row: int) -> int:
        try:
            return self._sample_unit_token(logits, metadata, row)
        except FloatingPointError as exc:
            logger.warning("MiniCPM-o duplex row %d: %s", row, exc)
            generated = metadata.output_token_ids[row]
            if not generated:
                return self.unit_sampler.listen
            if (
                self._minicpmo45_duplex_state_for_row(row).tools_enabled
                and self.slot_decoder.non_spoken_start in generated
            ):
                return self.slot_decoder.abort
            return self.unit_sampler.chunk_eos

    def _sample_unit_token(self, logits, metadata, row: int) -> int:
        state = self._minicpmo45_duplex_state_for_row(row)
        options = state.options
        sampler = self.unit_sampler
        generated = metadata.output_token_ids[row]
        generator = metadata.generators.get(row)
        if not generated:
            fixed = self._fixed_unit_boundary_token(row, state, options)
            if fixed is not None:
                return fixed
            if not hasattr(state, "decision_history"):
                state.decision_history = []
            return sampler.decision(logits, options, state.decision_history, generator)
        if state.tools_enabled:
            decoder = self.slot_decoder
            history = None
            if (
                decoder.spoken_end not in generated
                and generated[-1] not in (sampler.listen, sampler.chunk_eos)
                and not must_end_spoken(generated, sampler.turn_eos, options)
            ):
                history = SpokenHistory.for_session(state, logits)
            token = decoder.sample(logits, generated, sampler, options, generator, history)
            if history is None or token == decoder.spoken_end:
                return token
        else:
            if must_end_spoken(generated, sampler.turn_eos, options):
                return sampler.chunk_eos
            history = SpokenHistory.for_session(state, logits)
            slots = astuple(self._duplex_data_plane_helper().slot_ids) if options.slot_protocol else ()
            token = sampler.text(logits, options, history, slots, generator, self._sampling_graphs)
        self._record_spoken_token(history, options, token)
        return token
