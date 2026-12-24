# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright 2025 The Qwen team.
"""Inference-only Qwen3-Omni-Moe unified model (thinker + talker + code2wav)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeCode2WavConfig,
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeTalkerConfig,
    Qwen3OmniMoeThinkerConfig,
)
from vllm.config import ModelConfig, VllmConfig
from vllm.inputs import PromptType, TokensPrompt
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import (
    SupportsEagle3,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
    SupportsQuant,
    SupportsRealtime,
    supports_encoder_cudagraph,
)
from vllm.model_executor.models.qwen3_asr_realtime import Qwen3ASRRealtimeBuffer
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeConditionalGenerationMixin,
)
from vllm.model_executor.models.utils import (
    WeightsMapper,
    init_vllm_registered_model,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sampling_params import SamplingParams
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.v1.outputs import SamplerOutput

from vllm_omni.config.model import load_outer_hf_config
from vllm_omni.cudagraph.capture_errors import is_recoverable_capture_error
from vllm_omni.data_entry_keys import Embeddings, HiddenStates, Ids, OmniPayload, OmniPayloadMeta
from vllm_omni.metrics import definitions as defs
from vllm_omni.model_executor.custom_process_mixin import CustomProcessMixin
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.qwen3_omni.codec_config import talker_first_audio_enabled
from vllm_omni.model_executor.models.qwen3_omni.quantization import (
    apply_outer_quant_config_mapping,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    PP_CAPTURE_PREFIX,
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeThinkerDummyInputsBuilder,
    Qwen3OmniMoeThinkerForConditionalGeneration,
    Qwen3OmniMoeThinkerMultiModalProcessor,
    Qwen3OmniMoeThinkerProcessingInfo,
)
from vllm_omni.model_executor.models.qwen3_omni.speculative_payload import (
    apply_speculative_payload,
    finalize_speculative_payload,
    prepare_speculative_payload,
)
from vllm_omni.model_executor.models.qwen3_omni.talker_rows import talker_placeholder_token_ids
from vllm_omni.model_executor.models.qwen3_omni.talker_sampler import mrv2_talker_sampler
from vllm_omni.model_executor.models.qwen3_omni.tool_speech import spoken_span_end
from vllm_omni.model_executor.models.utils import add_prefix_to_loaded_weights, safe_tensor_reshape
from vllm_omni.model_executor.stage_input_processors.chunk_size_utils import parse_chunk_ramp, ramp_decode_windows
from vllm_omni.platforms import current_omni_platform
from vllm_omni.utils.device_copy import to_device_nonblocking
from vllm_omni.worker.sampling_utils import get_tts_local_seed

if TYPE_CHECKING:
    from vllm.v1.sample.metadata import SamplingMetadata
    from vllm.v1.worker.gpu.input_batch import InputBatch

# Voice used when a request names no speaker. Matches the reference
# ``Qwen3OmniMoeForConditionalGeneration.generate(speaker="Ethan")``; the
# checkpoint's ``talker_config.speaker_id`` lists "chelsie" first, so taking the
# first key would silently switch the default to a different (female) voice.
DEFAULT_SPEAKER = "ethan"

# Keep the residual-codebook RNG independent from codebook 0 when both are
# derived from the Talker stage seed. The value is the ASCII tag ``QWEN3MTP``.
_QWEN3_OMNI_MTP_SEED_DOMAIN = 0x5157_454E_334D_5450
_TORCH_SEED_MASK = 0x7FFF_FFFF_FFFF_FFFF


def resolve_default_speaker(speaker_token_ids: dict[str, int]) -> str:
    """Return the speaker key used for requests that do not name one."""
    if DEFAULT_SPEAKER in speaker_token_ids:
        return DEFAULT_SPEAKER
    return next(iter(speaker_token_ids))


def get_qwen3_omni_mtp_seed(sampling_params: SamplingParams | None) -> int | None:
    """Resolve the request-local RNG seed for residual codec codebooks.

    ``tts_local_seed`` is already an explicit model-local stream selector and
    therefore takes precedence. Otherwise the Talker stage seed, which owns
    codebook 0 sampling, is domain-separated before it seeds codebooks 1..N.
    """
    local_seed = get_tts_local_seed(sampling_params)
    if local_seed is not None:
        return local_seed
    stage_seed = getattr(sampling_params, "seed", None) if sampling_params is not None else None
    if stage_seed is None:
        return None
    return (int(stage_seed) ^ _QWEN3_OMNI_MTP_SEED_DOMAIN) & _TORCH_SEED_MASK


# Special token IDs for Qwen3 Omni MoE
# Reference: https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/main/tokenizer_config.json

# Audio tokens (thinker vocabulary, for marking audio boundaries)
AUDIO_START_TOKEN_ID = 151669  # <|audio_start|> (audio_bos_token)
AUDIO_END_TOKEN_ID = 151670  # <|audio_end|> (audio_eos_token)
AUDIO_PAD_TOKEN_ID = 151675  # <|audio_pad|>

# TTS text tokens (thinker vocabulary, for text-to-speech control)
TTS_PAD_TOKEN_ID = 151671  # <tts_pad>
TTS_BOS_TOKEN_ID = 151672  # <tts_text_bos>
TTS_EOS_TOKEN_ID = 151673  # <tts_text_eod> (end of dialogue)
TTS_BOS_SINGLE_TOKEN_ID = 151674  # <tts_text_bos_single>

# Talker codec tokens (talker vocabulary, used for RVQ code generation)
TALKER_CODEC_PAD_TOKEN_ID = 4196  # Padding token
TALKER_CODEC_BOS_TOKEN_ID = 4197  # Beginning of speech
TALKER_CODEC_EOS_TOKEN_ID = 4198  # End of speech
TALKER_CODEC_NOTHINK_ID = 4203  # No-think mode
TALKER_CODEC_THINK_BOS_ID = 4204  # Think mode start
TALKER_CODEC_THINK_EOS_ID = 4205  # Think mode end

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState


logger = init_logger(__name__)

# The encoder CUDA graph protocol, forwarded from the thinker to the stage
# wrapper that the runner inspects.
_THINKER_ENCODER_CUDAGRAPH_MEMBERS = (
    "supports_encoder_cudagraph",
    "get_encoder_cudagraph_config",
    "get_input_modality",
    "get_max_frames_per_video",
    "get_encoder_cudagraph_budget_range",
    "get_encoder_cudagraph_item_specs",
    "select_encoder_cudagraph_items",
    "prepare_encoder_cudagraph_capture_inputs",
    "prepare_encoder_cudagraph_replay_buffers",
    "encoder_cudagraph_forward",
    "encoder_eager_forward",
    "postprocess_encoder_output",
)


def _cpu_long(values: Any) -> torch.Tensor:
    """Token ids as a host tensor (payload ids arrive as lists or CPU tensors)."""
    if isinstance(values, torch.Tensor):
        return values.detach().to("cpu", torch.long)
    return torch.as_tensor(values, dtype=torch.long)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3OmniMoeThinkerMultiModalProcessor,
    info=Qwen3OmniMoeThinkerProcessingInfo,
    dummy_inputs=Qwen3OmniMoeThinkerDummyInputsBuilder,
)
class Qwen3OmniMoeForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsEagle3,
    Qwen3OmniMoeConditionalGenerationMixin,
    CustomProcessMixin,
    SupportsMRoPE,
    SupportsRealtime,
    SupportsQuant,
):
    """
    Unified Qwen3 Omni MoE model combining thinker, talker, and code2wav.

    Architecture:
    - Thinker: Multimodal understanding (text + audio + video) → text generation
    - Talker: Text embeddings → RVQ codec codes
    - Code2Wav: RVQ codes → audio waveform

    Usage:
        Set `model_stage` in vllm_config to one of: "thinker", "talker", "code2wav"
    """

    # vLLM applies quantization-config name mapping before constructing this
    # outer stage wrapper.  Expose the final module paths here so checkpoint
    # ignore lists (for example, the BF16 MoE routers in compressed-tensors
    # checkpoints) match the nested thinker/talker modules at construction
    # time.  The keys intentionally omit a trailing dot so exact module names
    # such as ``thinker.lm_head`` are mapped along with their parameters.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "thinker.lm_head": "thinker.language_model.lm_head",
            "thinker.model": "thinker.language_model.model",
            "talker.model": "talker.language_model.model",
        }
    )
    packed_modules_mapping = Qwen3OmniMoeThinkerForConditionalGeneration.packed_modules_mapping

    def merged_lora_spec(self):
        """Expose merged-LoRA capability derived from upstream SupportsLoRA declarations."""
        from vllm_omni.lora.capability import merged_lora_spec_from_ar_model

        return merged_lora_spec_from_ar_model(self)

    def _maybe_apply_model_mapping(self) -> None:
        apply_outer_quant_config_mapping(self)

    realtime_max_tokens = 64

    # Set by the MRv2 model state once eager Talker-MTP frames are enabled.
    eager_frames_active = False
    # Postprocess only stores the last hidden for the deferred decode MTP.
    eager_frames_need_postprocess = False
    # Residual codebooks must not consume the process-global RNG: otherwise
    # identical seeded Talker requests diverge with batch order or scheduling.
    get_mtp_seed = staticmethod(get_qwen3_omni_mtp_seed)

    def create_omni_model_state(
        self, vllm_config: VllmConfig, encoder_cache: EncoderCache | None, device: torch.device
    ) -> OmniModelState:
        from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

        if current_omni_platform.is_npu() and self.model_stage in ("thinker", "talker"):
            from vllm_omni.platforms.npu.models.qwen3_omni_model_state import NPUQwen3OmniModelState

            return NPUQwen3OmniModelState(vllm_config, self, encoder_cache, device)
        if self.model_stage == "thinker" and getattr(self.thinker, "uses_encoder_engine", False):
            from vllm_omni.worker_v2.model_states.external_encoder import ExternalEncoderModelState

            return ExternalEncoderModelState(vllm_config, self, encoder_cache, device)
        return OmniModelState(vllm_config, self, encoder_cache, device)

    def validate_weight_reload(self) -> None:
        if self.model_stage == "thinker" and getattr(self.thinker, "uses_encoder_engine", False):
            raise RuntimeError("Qwen3-Omni with a separate encoder requires a restart to reload weights")

    def close(self) -> None:
        if getattr(self, "thinker", None) is not None and hasattr(self.thinker, "close_encoder_adapter"):
            self.thinker.close_encoder_adapter()

    @property
    def external_encoder_prefetcher(self):
        if self.model_stage != "thinker" or not getattr(self.thinker, "uses_encoder_engine", False):
            return None
        adapter = self.thinker.get_encoder_adapter()
        return None if adapter is None else adapter.prefetcher

    def _encode_external_mm_inputs(self, modality: str, mm_kwargs: dict[str, Any]):
        adapter = self.thinker.get_encoder_adapter()
        assert adapter is not None
        return adapter.encode_mm_inputs(modality, mm_kwargs)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.have_multimodal_outputs = True
        self.has_preprocess = False
        self.has_postprocess = False
        self.use_async_omni_output = False
        model_config = vllm_config.model_config
        config: Qwen3OmniMoeConfig = getattr(model_config, "_qwen3_omni_handoff_config", None)
        if config is None:
            config = model_config.hf_config
            if not hasattr(config, "thinker_config"):
                # Upstream can unwrap the checkpoint to the bare Thinker config.
                config = load_outer_hf_config(model_config)
        multimodal_config = vllm_config.model_config.multimodal_config

        # Keep vllm_config for later submodule init
        self.vllm_config = vllm_config
        self.config = config

        # Initialize thinker components
        thinker_config: Qwen3OmniMoeThinkerConfig = config.thinker_config
        self.thinker_config = thinker_config
        # vLLM's LLMBaseProposer.load_model copies image_token_index from the
        # outer target config into the multimodal draft config. Omni stores
        # the original token ID in thinker_config.
        self.config.image_token_index = thinker_config.image_token_id
        self.multimodal_config = multimodal_config

        # Initialize talker components
        talker_config: Qwen3OmniMoeTalkerConfig = config.talker_config
        self.talker_config = talker_config

        # Initialize code2wav components
        code2wav_config: Qwen3OmniMoeCode2WavConfig = config.code2wav_config
        self.code2wav_config = code2wav_config

        # Determine model stage. model_stage is injected by omni's staged
        # startup (engine/stage_init_utils.py); a plain, non-staged vLLM run
        # never sets it, and reading it directly raised
        #   AttributeError: 'ModelConfig' object has no attribute 'model_stage'
        # killing the engine core before it became ready. That path became
        # reachable once omni archs began overriding upstream's in the global
        # registry, so this class is now also constructed for non-staged runs
        # such as the vLLM-text perf benchmark.
        #
        # Default to the thinker: it is the text-generation stage, which is what
        # a non-staged run of this model is asking for. Same shape as glm_tts
        # ("glm_tts"). An explicitly wrong value still reaches the ValueError
        # below rather than being silently accepted.
        self.model_stage = getattr(vllm_config.model_config, "model_stage", None) or "thinker"
        # Staged startup always injects model_stage; its absence means a plain
        # vLLM run with no talker stage downstream, so no one consumes captured
        # thinker layers and the forward must return what stock vLLM expects.
        self.is_staged_run = getattr(vllm_config.model_config, "model_stage", None) is not None
        self._returns_tuple = self.model_stage == "thinker" and self.is_staged_run
        # The captured layers are a fixed-structure tensor dict on the token
        # axis, so MRv2 may replay decode in FULL graphs and return them too.
        self.supports_mrv2_full_graph_aux_outputs = self._returns_tuple

        if self.model_stage == "thinker":
            spec_config = vllm_config.speculative_config
            if spec_config is not None:
                if spec_config.method in ("eagle3", "extract_hidden_states"):
                    raise ValueError("Qwen3-Omni auxiliary hidden-state speculation only supports DFlash")
                if self.is_staged_run and getattr(vllm_config.model_config, "async_chunk", False):
                    # Other methods would reach the Talker as multi-row decode
                    # chunks, which the async-chunk processor drops.
                    if spec_config.method not in ("dflash", "ngram_gpu"):
                        raise ValueError(
                            "Qwen3-Omni async_chunk speech supports only DFlash and ngram_gpu speculation, "
                            f"got method={spec_config.method!r}; disable async_chunk or use a supported method"
                        )
                    if (
                        spec_config.method == "ngram_gpu"
                        and getattr(vllm_config.model_config, "session_mode", "turn") == "duplex"
                    ):
                        raise ValueError(
                            "Qwen3-Omni ngram_gpu with async_chunk does not support session_mode=duplex; "
                            "use session_mode=turn or disable speculation"
                        )
                if spec_config.method == "dflash":
                    if getattr(vllm_config.model_config, "session_mode", "turn") == "duplex":
                        raise ValueError(
                            "Qwen3-Omni DFlash does not support session_mode=duplex; "
                            "use session_mode=turn or disable DFlash"
                        )
                    if vllm_config.parallel_config.pipeline_parallel_size > 1:
                        raise ValueError(
                            "Qwen3-Omni DFlash requires pipeline_parallel_size=1; "
                            "pipeline-parallel auxiliary captures are not supported"
                        )
                    draft_config = spec_config.draft_model_config
                    dflash_config = getattr(draft_config.hf_config, "dflash_config", None) if draft_config else None
                    if not isinstance(dflash_config, dict) or not dflash_config.get("target_layer_ids"):
                        raise ValueError("Qwen3-Omni DFlash requires non-empty dflash_config.target_layer_ids")
            self.use_async_omni_output = True
            self.supports_speculative_payload = True
            # MRv2: the Talker's prompt ends with the first generated token's
            # embedding; publishing it with the prefill output lets the first
            # Thinker->Talker chunk leave one decode step earlier.
            # Speculative sampling can change the token width between steps.
            # Keep the existing capture-stream handoff for the entire request.
            self.publishes_sampled_embeddings = self.is_staged_run and vllm_config.speculative_config is None
            # MRv2: every Thinker output row is on the token axis before
            # sampling, so prefix-cache hits can be merged from cached rows.
            self.supports_mrv2_prefix_cache_outputs = True
            # Initialize thinker model (multimodal processing + text generation)
            # Create a new vllm_config with thinker_config as the hf_config
            thinker_vllm_config = vllm_config.with_hf_config(
                thinker_config, architectures=["Qwen3OmniMoeThinkerForConditionalGeneration"]
            )
            self.thinker = init_vllm_registered_model(
                vllm_config=thinker_vllm_config,
                prefix=maybe_prefix(prefix, "thinker"),
                hf_config=thinker_config,
                architectures=["Qwen3OmniMoeThinkerForConditionalGeneration"],
            )
            self.model = self.thinker
            self.talker = None
            self.code2wav = None
            if supports_encoder_cudagraph(self.thinker):
                # Expose the protocol on this stage instance only. Defining
                # these methods on the shared class also advertises an encoder
                # for talker/code2wav under runtime structural protocol checks.
                for name in _THINKER_ENCODER_CUDAGRAPH_MEMBERS:
                    setattr(self, name, getattr(self.thinker, name))
            if getattr(self.thinker, "uses_encoder_engine", False):
                from .encoder_client import _parse_defer_seconds

                self.input_defer_seconds = _parse_defer_seconds(getattr(vllm_config, "additional_config", None))
                self.encode_external_mm_inputs = self._encode_external_mm_inputs
                self.early_request_prefetch = self._early_request_prefetch
                self.request_input_ready = self._request_input_ready
            self.tts_tokens = torch.tensor(
                [[self.config.tts_bos_token_id, self.config.tts_eos_token_id, self.config.tts_pad_token_id]],
                device=self._module_device(self.thinker),
                dtype=torch.long,
            )
        elif self.model_stage == "talker":
            # forward returns a tensor; multimodal outputs are attached after replay.
            self.mrv2_forward_returns_tensor = True
            # The outer wrapper exposes talker_mtp for every stage, but only
            # the talker stage owns the module that the method invokes.
            self.talker_mtp_graph_safe = current_omni_platform.supports_talker_mtp_graph_capture()
            multimodal_config.skip_mm_profiling = True
            self.has_preprocess = True
            self.has_postprocess = True
            # Talker only ships codec codes to code2wav; skip latent hidden D2H.
            # Build Omni output asynchronously like thinker, but run lightweight
            # postprocess eagerly so hidden_states.last stays on GPU before the
            # next decode step.
            self.use_async_omni_output = True
            self.eager_omni_postprocess_before_async_output = True
            self.omni_pooler_payload_include_hidden = False
            self.set_custom_preprocess(self.talker_preprocess)
            self.set_custom_postprocess(self.talker_postprocess)
            self.thinker = None
            # Initialize talker model (text embeddings → codec codes)
            # Create a new vllm_config with talker_config as the hf_config
            # This ensures the talker uses its own text_config (smaller vocab_size)
            talker_vllm_config = vllm_config.with_hf_config(
                talker_config, architectures=["Qwen3OmniMoeTalkerForConditionalGeneration"]
            )
            self.talker = init_vllm_registered_model(
                vllm_config=talker_vllm_config,
                prefix=maybe_prefix(prefix, "talker"),
                hf_config=talker_config,
                architectures=["Qwen3OmniMoeTalkerForConditionalGeneration"],
            )
            self.model = self.talker
            self.code2wav = None
            # Residual codebooks (MTP) output key, shared by the V1 runner
            # (talker_mtp_*) and the MRv2 model state (mtp_*).
            self.talker_mtp_output_key = ("codes", "audio")
            # MRv2: the step that samples CB0 may complete the frame itself,
            # since the residual codebooks depend only on CB0 and that step's
            # last hidden, and the next input is their embedding sum plus the
            # next text step (see ``talker_mtp``).
            self.has_talker_mtp = True
            self._codec_codebook_size = int(talker_config.code_predictor_config.vocab_size)
            # Codebook 0 uses V1's per-request CUDA generator (see
            # Qwen3OmniTalkerSampler). Residual codebooks receive their own
            # request-local generator through get_mtp_seed. Feed their noise
            # through a static tensor so seeded requests can still replay the
            # whole-MTP graph. Preserve the eager predictor's per-step draw
            # shapes so enabling that graph does not change any RNG stream.
            self.mtp_sample_uniforms = True
            self.mtp_sample_uniforms_preserve_eager_stream = True
            self.mtp_fused_seeded_uniforms = (
                self._get_codec_connector_extra().get("code_predictor_fused_seeded_uniforms") is True
            )
            self.mrv2_custom_sampler = mrv2_talker_sampler
            self.mtp_sample_steps = max(0, int(talker_config.code_predictor_config.num_code_groups) - 1)
            self.mtp_sample_vocab_size = self._codec_codebook_size
            self.talker_mtp_accepts_per_row_generators = True
            self._apply_subtalker_sampling_params(getattr(vllm_config.model_config, "subtalker_sampling_params", None))

            # Decode each stream's first frame here (see talker_first_audio_enabled).
            self.first_frame_decoder = self._build_first_frame_decoder(vllm_config, code2wav_config, prefix)

            # for CI: Initialize special tokens embeddings early to avoid AttributeError when loading dummy weights
            self._init_special_tokens_embeddings()
            # suppress tokens by setting their probability to ~1e-9 (finite very small)
            self.suppressed_tokens = self._get_talker_suppressed_tokens()
            self._projected_text = None
            extra = self._get_codec_connector_extra()
            if (
                extra.get("talker_compact_frames")
                and vllm_config.model_config.async_chunk
                and not extra.get("talker_first_audio")
            ):
                self.eager_decode_settled = self._text_exhausted
                self.eager_settled_text_step = self._pad_step
                self.make_frame_finalizer = self._frame_finalizer
                logger.info("Compact Talker frame snapshots enabled")
            if (
                extra.get("talker_text_projection_cache") is True
                and getattr(vllm_config.model_config, "use_v2_model_runner", False)
                and vllm_config.lora_config is None
            ):
                max_mib = extra.get("talker_text_projection_cache_max_mib", 300)
                if type(max_mib) is not int or max_mib < 0:
                    raise ValueError("talker_text_projection_cache_max_mib must be a nonnegative integer")
                self._projected_text = {}
                self._text_cache_max_bytes = max_mib * 1024**2
                self._text_cache_bytes = 0
                self._text_cache_hits = self._text_cache_misses = 0
                self._text_cache_verify_remaining = int(extra.get("talker_text_projection_verify_hits", 0))
            self.requires_raw_input_tokens = True
            # Keys that should stay on GPU in model_intermediate_buffer to avoid CPU↔GPU round-trips
            self.gpu_resident_buffer_keys: set[tuple[str, str]] = {
                ("hidden_states", "last"),
                ("hidden_states", "trailing_text"),
                ("embed", "tts_pad_projected"),
                # talker MTP codec codes must stay on GPU to avoid a per-step D2H
                # sync stall; build_mm_cpu handles the eventual D2H at payload time.
                ("codes", "audio"),
                # The growing thinker-embed cache is read and extended every
                # decode step; on CPU it cost a blocking D2H per request per step.
                ("embed", "cached_decode"),
            }

        elif self.model_stage == "code2wav":
            multimodal_config.skip_mm_profiling = True
            self.enable_update_additional_information = True
            self.thinker = None
            self.talker = None
            # Initialize code2wav (codec codes → audio waveform)
            # Create a new vllm_config with code2wav_config as the hf_config
            code2wav_vllm_config = vllm_config.with_hf_config(code2wav_config, architectures=["Qwen3OmniMoeCode2Wav"])
            self.code2wav = init_vllm_registered_model(
                vllm_config=code2wav_vllm_config,
                prefix=maybe_prefix(prefix, "code2wav"),
                hf_config=code2wav_config,
                architectures=["Qwen3OmniMoeCode2Wav"],
            )
            self.model = self.code2wav
            extra = self._get_codec_connector_extra()
            slots = extra.get("codec_state_slots", 0)
            if type(slots) is not int or slots < 0:
                raise ValueError("codec_state_slots must be a nonnegative integer")
            # Incremental graphs carry state across fixed-width chunks. A
            # ramp stays on the windowed decoder for the entire request.
            if (
                slots
                and current_omni_platform.is_cuda()
                and vllm_config.model_config.async_chunk
                and not vllm_config.model_config.enforce_eager
                and parse_chunk_ramp(dict(extra)) is None
            ):
                from vllm_omni.model_executor.models.qwen3_omni.codec_stream import CodecStream

                self.codec_stream = CodecStream(
                    slots, int(extra.get("initial_codec_chunk_frames") or 0), int(extra.get("codec_chunk_frames", 25))
                )
                self.requires_request_ids = True
                self.on_requests_finished = self.codec_stream.release_requests
            self.requires_raw_input_tokens = True
            # torch.split below requires sum(counts) == input_ids.numel() (#6712)
            self.requires_exact_input_shape = True
        else:
            raise ValueError(
                f"Invalid model_stage: {self.model_stage}. Must be one of: 'thinker', 'talker', 'code2wav'"
            )

        # Set up intermediate tensors
        self.make_empty_intermediate_tensors = (
            self.thinker.make_empty_intermediate_tensors if self.model_stage == "thinker" else lambda: None
        )
        if self.model_stage == "thinker":
            capture_indices = self._thinker_capture_layer_indices()
            start_layer = self.thinker.language_model.model.start_layer
            incoming_captures = [f"{PP_CAPTURE_PREFIX}{index}" for index in capture_indices if index < start_layer]
            if incoming_captures:
                self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
                    ["hidden_states", "residual", *incoming_captures], thinker_config.text_config.hidden_size
                )

    @staticmethod
    def _build_first_frame_decoder(
        vllm_config: VllmConfig,
        code2wav_config: Qwen3OmniMoeCode2WavConfig,
        prefix: str,
    ) -> nn.Module | None:
        """A Code2Wav copy for the Talker's first-frame audio, or None when disabled.

        Only a streaming (async-chunk) Talker hands frames to Code2Wav chunk by
        chunk, so only there is a stream's first chunk a context-free decode.
        The copy is built like the Code2Wav stage's module (same class, config,
        dtype and device context). Optional cuDNN autotuning is also shared,
        although per-process algorithm selection can change PCM rounding.
        """
        if not talker_first_audio_enabled(vllm_config):
            return None
        from vllm_omni.model_executor.models.qwen3_omni.first_frame_decoder import Qwen3OmniFirstFrameDecoder

        code2wav = init_vllm_registered_model(
            vllm_config=vllm_config.with_hf_config(code2wav_config, architectures=["Qwen3OmniMoeCode2Wav"]),
            prefix=maybe_prefix(prefix, "first_frame_decoder.code2wav"),
            hf_config=code2wav_config,
            architectures=["Qwen3OmniMoeCode2Wav"],
        )
        logger.info("Qwen3-Omni Talker decodes first-frame audio in-stage")
        return Qwen3OmniFirstFrameDecoder(code2wav, defs.resolve_audio_sample_rate(code2wav_config))

    def _apply_subtalker_sampling_params(self, params: Any) -> None:
        """Apply the deploy's ``subtalker_sampling_params`` to the residual-codebook predictor.

        The predictor samples in its "stored" mode (top-k 50, top-p 0.8 by
        default) and ignores per-call sampling arguments; ``do_sample: false``
        makes it greedy.
        """
        if not isinstance(params, Mapping) or not params:
            return
        predictor = self.talker.code_predictor
        predictor.set_sampling_params(
            top_k=int(params.get("top_k", predictor._top_k)),
            top_p=float(params.get("top_p", predictor._top_p)),
            do_sample=bool(params.get("do_sample", True)),
        )

    # MRv2 capability names read the V1 canonical values, so a platform patch
    # of ``talker_mtp_graph_safe`` applies to both runners.
    @property
    def mtp(self):
        """MRv2 name for ``talker_mtp``; only the Talker stage has an MTP."""
        return self.talker_mtp if self.model_stage == "talker" else None

    @property
    def mtp_output_key(self) -> tuple[str, str]:
        return getattr(self, "talker_mtp_output_key", ("codes", "audio"))

    @property
    def mtp_accepts_per_row_generators(self) -> bool:
        return bool(getattr(self, "talker_mtp_accepts_per_row_generators", False))

    @property
    def mtp_graph_safe(self) -> bool:
        return bool(getattr(self, "talker_mtp_graph_safe", False))

    def mtp_frame_valid(self, layer0: torch.Tensor) -> torch.Tensor:
        """Rows whose CB0 is a codec id rather than codec EOS (or another special id)."""
        return (layer0 >= 0) & (layer0 < self._codec_codebook_size)

    def _thinker_capture_layer_indices(self) -> list[int]:
        accept_layer = getattr(self.talker_config, "accept_hidden_layer", None)
        if not self.is_staged_run:
            return []

        indices: list[int] = []
        if accept_layer is not None:
            indices.extend([0, int(accept_layer)])

        # Upstream supplies capture IDs with its +1 convention through the
        # SupportsEagle3 interface; preserve that order separately for drafting.
        aux_layers = getattr(self, "_aux_hidden_state_layers", ())
        if aux_layers:
            indices.extend((0, *aux_layers))

        return sorted(set(indices))

    @classmethod
    async def buffer_realtime_audio(
        cls,
        audio_stream: AsyncGenerator[np.ndarray, None],
        input_stream: asyncio.Queue[list[int]],
        model_config: ModelConfig,
    ) -> AsyncGenerator[PromptType, None]:
        processor = cached_processor_from_config(model_config)
        feature_extractor = processor.feature_extractor
        sampling_rate = feature_extractor.sampling_rate
        tokenizer = cached_tokenizer_from_config(model_config)

        # Use a small segment size for low-latency streaming.
        segment_duration_s = 5.0
        buffer = Qwen3ASRRealtimeBuffer(
            sampling_rate=sampling_rate,
            segment_duration_s=segment_duration_s,
        )

        audio_placeholder = Qwen3OmniMoeThinkerForConditionalGeneration.get_placeholder_str("audio", 0)
        prompt_template = f"<|im_start|>user\n{audio_placeholder}<|im_end|>\n<|im_start|>assistant\n"

        prompt_token_ids = tokenizer.encode(prompt_template)

        # In non-async-chunk (full-payload) mode the engine treats each
        # streaming TokensPrompt as a fresh decode, so mid-stream segment
        # yields cause the thinker to emit duplicate responses and the
        # talker to emit duplicate audio. Defer all audio to the final
        # flush so the thinker sees one complete prompt.
        async_chunk = getattr(model_config, "async_chunk", False)

        async for audio_chunk in audio_stream:
            buffer.write_audio(audio_chunk)

            if async_chunk:
                while (segment := buffer.read_audio()) is not None:
                    yield TokensPrompt(
                        prompt_token_ids=prompt_token_ids,
                        multi_modal_data={"audio": segment},
                    )

        remaining = buffer.flush()
        if remaining is not None and len(remaining) > 0:
            yield TokensPrompt(
                prompt_token_ids=prompt_token_ids,
                multi_modal_data={"audio": remaining},
            )

    # ==================== Device utilities ====================

    @staticmethod
    def _module_device(module: nn.Module) -> torch.device:
        """Get the device of a module."""
        try:
            return next(module.parameters()).device
        except StopIteration:
            # No parameters; fall back to buffers or cpu
            for _, buf in module.named_buffers(recurse=True):
                return buf.device
            return torch.device("cpu")

    @cached_property
    def sampler(self):
        """Get sampler from active model."""
        from vllm.v1.sample.sampler import Sampler

        if hasattr(self.model, "sampler"):
            return self.model.sampler
        return Sampler()

    def get_language_model(self) -> torch.nn.Module:
        """Delegate to the active stage's language model for upstream MoE resolution."""
        if hasattr(self.model, "get_language_model"):
            return self.model.get_language_model()
        return self.model

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        is_multimodal=None,
    ) -> torch.Tensor:
        if self.model_stage == "code2wav":
            return torch.zeros_like(input_ids).reshape(-1, 1).repeat(1, self.vllm_config.model_config.get_hidden_size())
        if self.model_stage == "talker":
            return self.model.embed_input_ids(input_ids)
        return self.model.embed_input_ids(
            input_ids=input_ids, multimodal_embeddings=multimodal_embeddings, is_multimodal=is_multimodal
        )

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # Qwen3's capture forward uses explicit layer IDs instead of the
        # decoder's EagleModelMixin state. Upstream already converted IDs.
        self._aux_hidden_state_layers = tuple(layers)

    def extract_aux_hidden_states(self, model_output: OmniOutput) -> tuple[torch.Tensor, list[torch.Tensor]]:
        layers = (model_output.multimodal_outputs or {})["hidden_states"]["layers"]
        return model_output.text_hidden_states, [layers[layer_id] for layer_id in self._aux_hidden_state_layers]

    def prepare_speculative_multimodal_outputs(
        self,
        *,
        multimodal_outputs: dict,
        req_ids: Sequence[str],
        speculative_request_ids: set[str],
        invalid_req_indices: Sequence[int],
        sampled_token_ids: torch.Tensor,
        input_token_ids: torch.Tensor,
        input_positions: torch.Tensor,
        query_start_loc: Sequence[int],
        prompt_lens: Sequence[int],
        vocab_size: int,
        consumed_input_span: bool,
    ) -> dict:
        aux_layers = getattr(self, "_aux_hidden_state_layers", ())
        if aux_layers:
            # Drafting already holds the captured tensors. Exclude drafter-only
            # layers from speech snapshots without changing those references.
            aux_only_layers = set(aux_layers) - {0, getattr(self.talker_config, "accept_hidden_layer", None)}
            hidden_states = multimodal_outputs["hidden_states"]
            multimodal_outputs = {
                **multimodal_outputs,
                "hidden_states": {
                    **hidden_states,
                    "layers": {
                        key: value for key, value in hidden_states["layers"].items() if key not in aux_only_layers
                    },
                },
            }
        return prepare_speculative_payload(
            multimodal_outputs=multimodal_outputs,
            req_ids=req_ids,
            speculative_request_ids=speculative_request_ids,
            invalid_req_indices=invalid_req_indices,
            sampled_token_ids=sampled_token_ids,
            input_token_ids=input_token_ids,
            input_positions=input_positions,
            query_start_loc=query_start_loc,
            prompt_lens=prompt_lens,
            vocab_size=vocab_size,
            consumed_input_span=consumed_input_span,
            embed_input_ids=lambda input_ids: self.thinker.embed_input_ids(input_ids=input_ids),
        )

    def finalize_multimodal_outputs_from_cpu_snapshot(self, multimodal_outputs: dict | None) -> dict | None:
        return finalize_speculative_payload(multimodal_outputs)

    def finalize_pooler_payload(self, payload: dict, *, multimodal_outputs: dict | None, idx: int) -> dict:
        return apply_speculative_payload(payload, multimodal_outputs, idx)

    def _early_request_prefetch(self, request: Any) -> None:
        prefetcher = self.external_encoder_prefetcher
        if prefetcher is not None:
            prefetcher.prefetch_request(request)

    def _request_input_ready(self, request: Any) -> bool:
        prefetcher = self.external_encoder_prefetcher
        return True if prefetcher is None else prefetcher.is_request_ready(request)

    def embed_multimodal(self, **kwargs):
        """Delegate to active model for multimodal processing."""
        return self.model.embed_multimodal(**kwargs)

    # ==================== Forward Pass ====================
    def _get_talker_suppressed_tokens(self):
        """Return a boolean mask on GPU for suppressed token positions."""
        vocab_size = self.config.talker_config.text_config.vocab_size
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        start = vocab_size - 1024
        eos_id = self.config.talker_config.codec_eos_token_id
        for i in range(start, vocab_size):
            if i != eos_id:
                mask[i] = True
        # Will be moved to the correct device on first use
        return mask

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec] | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, int]:
        if self.model_stage == "thinker":
            if mm_features is None:
                msg = "Qwen3 Omni thinker get_mrope_input_positions requires mm_features"
                raise ValueError(msg)
            return self.thinker.get_mrope_input_positions(input_tokens, mm_features)
        # Talker/code2wav stages are text/codec-only and do not need
        # multimodal M-RoPE position computation. Return a cheap linear
        # position tensor to avoid unnecessary per-request M-RoPE work.
        seq_len = len(input_tokens)
        linear = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(3, seq_len)
        return linear, 0

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        generate_audio: bool = True,
        voice_type: str = DEFAULT_SPEAKER,
        codec: torch.Tensor | None = None,
        sampling_metadata: SamplingMetadata | None = None,
        logits_index: int | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | OmniOutput:
        """
        Unified forward pass for all model stages.

        Workflow:
        1) Thinker: multimodal understanding → text hidden states
        2) Talker -> Code Predictor: text embeddings → codec codes (layer 0 + code_predictor:residual layers)
        3) Code2wav: 8-layer RVQ codes → audio waveform

        Returns:
            OmniOutput with text_hidden_states and optional audio
        """

        # ========== Stage 1: Thinker ==========
        if self.model_stage == "thinker":
            thinker_dev = self._module_device(self.thinker)

            # Move to thinker device
            if input_ids is not None and input_ids.device != thinker_dev:
                input_ids = input_ids.to(thinker_dev)
            if positions is not None and positions.device != thinker_dev:
                positions = positions.to(thinker_dev)
            if inputs_embeds is not None and inputs_embeds.device != thinker_dev:
                inputs_embeds = inputs_embeds.to(thinker_dev)

            # Run thinker forward
            # If talker expects a specific intermediate layer, capture it here.
            # Only staged runs have a talker stage to consume the capture; in a
            # plain vLLM run capturing would waste a clone per layer per step
            # and make the thinker return a tuple stock vLLM cannot handle.
            capture_indices = self._thinker_capture_layer_indices()
            capture_kwargs = {}
            if capture_indices:
                capture_kwargs = {
                    "capture_layer_indices": capture_indices,
                    "return_hidden_states": True,
                }

            # Run thinker. Returns (text_hidden_states, captured_layer_dict)
            # when capturing, a bare tensor otherwise.
            return self.thinker(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **capture_kwargs,
                **kwargs,
            )

        # ========== Stage 2.1: Talker ==========
        elif self.model_stage == "talker":
            if input_ids is None:
                # special case for profile run
                input_ids = torch.zeros(inputs_embeds.shape[0], dtype=torch.long, device=inputs_embeds.device)

            # Ensure we have base embeddings when only ids are provided
            if inputs_embeds is None and input_ids is not None:
                inputs_embeds = self.talker.embed_input_ids(input_ids)

            # Run talker forward
            with torch.inference_mode():
                talker_hidden = self.talker.forward(
                    input_ids=input_ids,
                    positions=positions,
                    inputs_embeds=inputs_embeds,
                )
            return talker_hidden

        # ========== Stage 3: Code2Wav ==========
        elif self.model_stage == "code2wav":
            seq_token_counts: list[int] | None = kwargs.get("seq_token_counts")
            num_quantizers = int(self.code2wav.config.num_quantizers)

            # Extract codec codes from input
            if input_ids.shape[0] % num_quantizers == 0:
                if seq_token_counts is not None:
                    max_seq_len = max(seq_token_counts) // num_quantizers
                    batch_size = len(seq_token_counts)
                    split_codes = torch.split(input_ids, seq_token_counts, dim=0)
                    codes = torch.zeros(
                        (batch_size, num_quantizers, max_seq_len), device=input_ids.device, dtype=input_ids.dtype
                    )
                    for idx, code in enumerate(split_codes):
                        seq_len = code.shape[0] // num_quantizers
                        codes[idx, :, :seq_len] = code.reshape(num_quantizers, seq_len)
                else:
                    codes = input_ids.reshape(1, num_quantizers, -1)
            else:
                if seq_token_counts is None:
                    logger.debug(
                        "Code2Wav warmup input length %s is not divisible by %s; padding with zeros.",
                        input_ids.shape[0],
                        num_quantizers,
                    )
                else:
                    logger.warning_once(
                        "Code2Wav input length is not divisible by %s; padding with zeros. "
                        "This is expected only during cudagraph warmup.",
                        num_quantizers,
                    )
                input_ids_flatten = input_ids.reshape(-1)
                input_ids_flatten = torch.cat(
                    [
                        input_ids_flatten,
                        torch.zeros(
                            num_quantizers - input_ids.shape[0] % num_quantizers,
                            dtype=torch.long,
                            device=input_ids.device,
                        ),
                    ]
                )
                codes = input_ids_flatten.reshape(1, num_quantizers, -1)

            # Generate audio from codec codes
            # Get every request's left_context_size from runtime_additional_information (passed via kwargs)
            left_context_size = []
            if runtime_additional_information is not None:
                for info in runtime_additional_information:
                    meta = info.get("meta", {})
                    if "left_context_size" in meta:
                        left_context_size.append(meta["left_context_size"])
            else:
                logger.debug("No additional_information provided to code2wav stage.")
            stream = getattr(self, "codec_stream", None)
            request_ids = kwargs.get("request_ids")
            if (
                stream is not None
                and stream.graphs
                and request_ids
                and seq_token_counts
                and len(request_ids) == len(left_context_size) == len(seq_token_counts) == codes.shape[0]
            ):
                seqs = [info.get("meta", {}).get("chunk_seq") for info in runtime_additional_information]
                audio_tensors = stream.run(
                    self.code2wav,
                    codes.long(),
                    [n // num_quantizers for n in seq_token_counts],
                    left_context_size,
                    request_ids,
                    seqs,
                    [info.get("meta", {}).get("is_segment_start", False) for info in runtime_additional_information],
                )
            else:
                if stream is not None and request_ids:
                    stream.release_requests(request_ids)
                audio_tensors = self.generate_audio(codes, left_context_size, seq_token_counts)

            # Keep the skip decision attached to this forward's output, not
            # mutable model state: asynchronous materialization can overlap steps.
            from vllm_omni.data_entry_keys import FIRST_AUDIO_REQUIRED_KEY

            flags = [
                bool(info.get("meta", {}).get("first_audio", False)) for info in (runtime_additional_information or [])
            ]
            if flags and any(flags):
                if len(flags) != len(audio_tensors):
                    raise ValueError("First-audio flags must align with Code2Wav requests")
                sample_rate = defs.resolve_audio_sample_rate(self.code2wav_config)
                frame_counts = (
                    [count // num_quantizers for count in seq_token_counts] if seq_token_counts else [codes.shape[-1]]
                )
                # The causal decoder withholds a right-edge tail. The first
                # frame has fewer samples than total_upsample; trim its actual
                # prefix length, including when chunk 0 contains several frames.
                prefix_lengths = [
                    max(0, audio.numel() - (frames - 1) * int(self.code2wav.total_upsample)) if skip else 0
                    for audio, frames, skip in zip(audio_tensors, frame_counts, flags, strict=True)
                ]
                return OmniOutput(
                    text_hidden_states=None,
                    multimodal_outputs={
                        "model_outputs": [
                            audio.reshape(1, -1)[..., prefix:]
                            for audio, prefix in zip(audio_tensors, prefix_lengths, strict=True)
                        ],
                        "sr": [torch.tensor(sample_rate, dtype=torch.int32) for _ in audio_tensors],
                        FIRST_AUDIO_REQUIRED_KEY: [torch.tensor(skip) for skip in flags],
                    },
                )
            return audio_tensors

        # Fallback (shouldn't reach here)
        return OmniOutput(
            text_hidden_states=torch.zeros(
                [inputs_embeds.shape[0], self.talker.config.hidden_size],
                dtype=torch.bfloat16,
            ).to(self._module_device(self.model)),
            multimodal_outputs=None,
        )

    def make_omni_output(self, model_outputs: torch.Tensor | OmniOutput, **kwargs) -> OmniOutput:
        """
        Make an OmniOutput object from model outputs.
        Args:
            model_outputs: Model outputs
        """
        if isinstance(model_outputs, OmniOutput):
            return model_outputs

        if self.model_stage == "thinker":
            if isinstance(model_outputs, tuple):
                text_hidden_states, captured_layer_dict = model_outputs
            else:
                # Bare tensor: capture was not requested (no accept_hidden_layer).
                text_hidden_states, captured_layer_dict = model_outputs, None
            # Compute thinker-side TTS token embeddings for BOS/EOS/PAD and expose via multimodal outputs.
            # These will later be projected into talker text space by the talker stage.
            multimodal_outputs: OmniPayload = captured_layer_dict if captured_layer_dict is not None else {}
            try:
                thinker_tts_embeds = self.thinker.embed_input_ids(self.tts_tokens)  # [1,3,thinker_hidden]
                if (
                    isinstance(thinker_tts_embeds, torch.Tensor)
                    and thinker_tts_embeds.ndim == 3
                    and thinker_tts_embeds.shape[1] == 3
                ):
                    bos_eos_pad = thinker_tts_embeds.to(text_hidden_states.device).chunk(3, dim=1)  # 3 * [1,1,H]
                    embed = multimodal_outputs.setdefault("embed", {})
                    embed["tts_bos"] = [bos_eos_pad[0]]
                    embed["tts_eos"] = [bos_eos_pad[1]]
                    embed["tts_pad"] = [bos_eos_pad[2]]
            except Exception:
                # Best-effort; absence will be handled by talker with fallbacks
                pass

            # Return text-only output (with multimodal sidecar)
            return OmniOutput(
                text_hidden_states=(text_hidden_states.reshape(-1, text_hidden_states.shape[-1])),
                multimodal_outputs=multimodal_outputs,
            )
        elif self.model_stage == "talker":
            talker_hidden = model_outputs
            # merge the code_predictor_codes from the info_dict list into a single tensor
            multimodal_outputs: dict = None
            # Here is the only place to use model_intermediate_buffer. After MTP in the
            # preprocess function, the code_predictor_codes are stored in the info_dict list.
            # We need to merge the tensors from different requests into a single tensor.
            # In the future, we may allow user to custom an aggregated function.
            info_dicts = kwargs.get("model_intermediate_buffer")
            if info_dicts is None:
                info_dicts = kwargs.get("runtime_additional_information")

            if "runtime_additional_information" in kwargs and "model_intermediate_buffer" not in kwargs:
                logger.warning_once("runtime_additional_information is deprecated, use model_intermediate_buffer")
            # MRv2 passes each request's token span.
            spans = kwargs.get("request_token_spans")
            if spans is not None and self.eager_frames_active:
                return self._make_eager_talker_output(talker_hidden, spans)
            code_predictor_codes = [info.get("codes", {}).get("audio") for info in info_dicts]
            if spans is not None:
                code_predictor_codes = self._align_codes_to_spans(code_predictor_codes, spans, talker_hidden.device)
            audio_codes = torch.cat(code_predictor_codes, dim=0)
            multimodal_outputs: OmniPayload = {"codes": {"audio": audio_codes}}
            span_len = audio_codes.shape[0]
            talker_hidden = talker_hidden[:span_len]
            return OmniOutput(text_hidden_states=talker_hidden, multimodal_outputs=multimodal_outputs)
        elif self.model_stage == "code2wav":
            audio_tensors = model_outputs
            sample_rate = defs.resolve_audio_sample_rate(self.code2wav_config)
            # `sr` is the audio sample rate metadata consumed by downstream
            # audio serving and stage-local audio metrics.
            sr_tensors = [torch.tensor(sample_rate, dtype=torch.int32) for _ in audio_tensors]
            return OmniOutput(
                text_hidden_states=None,
                multimodal_outputs={
                    "model_outputs": [audio_tensor.reshape(1, -1) for audio_tensor in audio_tensors],
                    "sr": sr_tensors,
                },
            )

        return model_outputs

    def _align_codes_to_spans(
        self,
        codes: list[Any],
        spans: list[tuple[int, int]],
        device: torch.device,
    ) -> list[torch.Tensor]:
        """One ``codes.audio`` block per request with exactly its span's rows.

        MRv2 also runs requests that never went through preprocess (vLLM's
        ``_warmup_`` requests), whose buffers carry no codes; they get zero
        rows, which the downstream processor skips like prefill rows.
        """
        q = int(self.talker.num_code_groups)
        aligned: list[torch.Tensor] = []
        for block, (start, end) in zip(codes, spans, strict=True):
            if isinstance(block, torch.Tensor) and block.ndim == 2 and block.shape[0] == end - start:
                aligned.append(block)
            else:
                aligned.append(torch.zeros((end - start, q), dtype=torch.long, device=device))
        return aligned

    def _make_eager_talker_output(self, hidden: torch.Tensor, spans: list[tuple[int, int]]) -> OmniOutput:
        """Current-step output when the MRv2 runner completes frames after sampling.

        ``post_sample`` writes each sampled row's frame and validity into the
        last token row of its request span; every other row carries no frame.
        """
        num_tokens = spans[-1][1] if spans else 0
        q = int(self.talker.num_code_groups)
        mm: OmniPayload = {
            "codes": {"audio": torch.zeros((num_tokens, q), dtype=torch.long, device=hidden.device)},
            "meta": {
                "codec_frame_valid": torch.zeros((num_tokens,), dtype=torch.int8, device=hidden.device),
                "first_audio": torch.zeros((num_tokens,), dtype=torch.int8, device=hidden.device),
            },
        }
        return OmniOutput(text_hidden_states=hidden, multimodal_outputs=mm)

    # ==================== Audio Generation ====================

    def generate_audio(
        self,
        code: torch.Tensor,
        left_context_size: list[int] | None = None,
        seq_token_counts: list[int] | None = None,
    ) -> list[torch.Tensor]:
        """
        Generate audio waveform from codec codes.

        Args:
            code: [batch, num_quantizers, T] - RVQ codec codes
            left_context_size: Left context size for streaming decode
            seq_token_counts: Token count for each request in batch

        Returns:
            list of audio waveforms
        """
        code2wav_dev = self._module_device(self.code2wav)

        # Convert to tensor if needed
        if isinstance(code, torch.Tensor):
            talker_codes = code.to(dtype=torch.long, device=code2wav_dev)
        else:
            talker_codes = torch.as_tensor(code, dtype=torch.long, device=code2wav_dev)

        # Ensure shape is [batch=1, 8, T]
        if talker_codes.ndim == 2:
            # [8, T] → [1, 8, T]
            talker_codes = talker_codes.unsqueeze(0)
        elif talker_codes.ndim == 1:
            # [T] → assume single layer, expand to 16 layers
            talker_codes = talker_codes.unsqueeze(0).unsqueeze(0)
            talker_codes = talker_codes.expand(1, 16, -1)

        if self.vllm_config.model_config.async_chunk:
            # Only use left_context_size from additional information
            audio_tensors = self.code2wav.chunked_decode_streaming(
                talker_codes,
                left_context_size=left_context_size,
                seq_token_counts=seq_token_counts,
            )
        else:
            # Use chunked decode for memory efficiency
            audio_tensors = self.code2wav.chunked_decode(
                talker_codes,
                chunk_size=300,
                left_context_size=25,
                seq_token_counts=seq_token_counts,
            )

        return audio_tensors

    # ==================== Thinker-Talker Projection ====================

    def _load_talker_embedding(self) -> torch.nn.Embedding:
        """Load talker embedding layer."""
        return self.talker.language_model.model.codec_embedding

    def _init_special_tokens_embeddings(self) -> set[str]:
        """
        Initialize special token embeddings for thinker-talker projection.

        Following Transformers implementation:
        - TTS tokens (BOS/EOS/PAD) come from thinker's embedding, projected to talker space
        - Codec tokens (BOS/EOS/PAD/NOTHINK/THINK_*) come from talker's embedding
        - Speaker tokens are also from talker's embedding

        Note on projections:
        - text_projection: Used here for text token embeddings (thinker → talker dimension)
        - hidden_projection: Used at runtime for multimodal hidden states (audio/image/video)
          from thinker's last layer, not needed for special token initialization
        """
        self.talker_embedding = self._load_talker_embedding()

        # Get configuration
        talker_hf_config = self.talker_config
        if hasattr(talker_hf_config, "talker_config"):
            talker_hf_config = talker_hf_config.talker_config

        codec_special_tokens = torch.tensor(
            [
                [
                    talker_hf_config.codec_nothink_id,
                    talker_hf_config.codec_think_bos_id,
                    talker_hf_config.codec_think_eos_id,
                    talker_hf_config.codec_pad_id,
                    talker_hf_config.codec_bos_id,
                    talker_hf_config.codec_eos_token_id,
                ]
            ],
            device=self._module_device(self.talker),
            dtype=torch.long,
        )
        codec_embeds = self.talker_embedding(codec_special_tokens)  # [1, 6, talker_hidden]
        (
            self.embed_codec_nothink_token,
            self.embed_codec_think_bos_token,
            self.embed_codec_think_eos_token,
            self.embed_codec_pad_token,
            self.embed_codec_bos_token,
            self.embed_codec_eos_token,
        ) = codec_embeds.chunk(6, dim=1)

        # Speaker token IDs (for voice selection)
        # In Qwen3, speaker_id mapping is in talker_config.speaker_id
        # Keys are lowercased for case-insensitive matching with serving layer.
        if hasattr(talker_hf_config, "speaker_id") and talker_hf_config.speaker_id:
            self.tts_text_spk_token_ids = {k.lower(): v for k, v in talker_hf_config.speaker_id.items()}
        else:
            # Default to audio_start_token_id if no speaker mapping
            self.tts_text_spk_token_ids = {
                "default": talker_hf_config.audio_start_token_id,
                "ethan": talker_hf_config.audio_start_token_id,
                "prefix_caching": talker_hf_config.audio_start_token_id,
            }

        self.default_tts_text_spk_type = resolve_default_speaker(self.tts_text_spk_token_ids)

        return set(["thinker_embedding.weight", "talker_embedding.weight"])

    def _get_text_spk_token_id(self, voice_type: str) -> int:
        """Get speaker token ID for voice type."""
        if voice_type not in self.tts_text_spk_token_ids:
            return self.tts_text_spk_token_ids[self.default_tts_text_spk_type]
        return self.tts_text_spk_token_ids[voice_type]

    def talker_postprocess(self, hidden_states: torch.Tensor, **info_dict: object):
        """
        Postprocess the talker hidden states.
        """
        return {"hidden_states": {"last": hidden_states[-1, :].detach()}}

    @staticmethod
    def _text_exhausted(info: OmniPayload) -> bool:
        meta = info.get("meta", {})
        embed = info.get("embed", {})
        return bool(
            not meta.get("resumable")
            and meta.get("eos_emitted")
            and meta.get("finished", False)
            and embed.get("cached_decode") is None
            and embed.get("decode") is None
        )

    def _pad_step(self) -> torch.Tensor:
        return self.tts_pad_embed.reshape(1, -1)

    @staticmethod
    def _frame_finalizer(batch: InputBatch) -> Callable | None:
        from vllm_omni.model_executor.output_snapshot import RequestOutputSnapshot

        ends = batch.query_start_loc_np[1 : batch.num_reqs + 1]
        if any(n <= 0 for n in batch.num_scheduled_tokens[: batch.num_reqs]):
            return None
        last = torch.as_tensor(ends - 1, dtype=torch.long, device="cpu")

        def finalize(snapshot: dict, _: object) -> RequestOutputSnapshot | dict:
            logger.info_once("Indexing completed Talker frame batches on CPU")
            if set(snapshot) != {"codes", "meta"} or set(snapshot["codes"]) != {"audio"}:
                return snapshot
            meta = snapshot["meta"]
            if set(meta) != {"codec_frame_valid", "first_audio"}:
                return snapshot
            valid = meta["codec_frame_valid"].index_select(0, last).tolist()
            first = meta["first_audio"].index_select(0, last).tolist()
            audio = snapshot["codes"]["audio"].index_select(0, last).split(1)
            return RequestOutputSnapshot(
                [
                    {"codes.audio": frame, "meta.owned_frame": True, "meta.first_audio": bool(fa)} if keep else None
                    for frame, keep, fa in zip(audio, valid, first, strict=True)
                ]
            )

        return finalize

    def talker_preprocess(self, input_ids: torch.Tensor, input_embeds: torch.Tensor, **info_dict: dict):
        """
        Preprocess talker embeds. Noted that we set the MTP here.
        """
        payload: OmniPayload = info_dict
        meta = payload.setdefault("meta", {})

        # Ensure we have base embeddings when only ids are provided
        if input_embeds is None and input_ids is not None:
            input_embeds = self.talker.embed_input_ids(input_ids)

        span_len = input_ids.shape[0]
        update_dict: OmniPayload = {}
        # Prefix caching can reduce a new request's remaining prefill span to a
        # single token. Use the runner-provided phase flag instead of span_len.
        is_prefill = bool(payload.get("_omni_is_prefill", span_len > 1))
        if is_prefill:
            num_computed_tokens = payload.get("_omni_num_computed_tokens")
            request_resumable = meta.get("resumable", False)
            if num_computed_tokens is not None and not request_resumable:
                meta["num_processed_tokens"] = int(num_computed_tokens)
            input_ids, input_embeds, update_dict = self.talker_preprocess_prefill(input_ids, input_embeds, payload)
            code_predictor_codes = torch.zeros(
                (input_embeds.shape[0], self.talker.num_code_groups),
                device=self._module_device(self.talker),
                dtype=torch.long,
            )
            update_dict.setdefault("codes", {})["audio"] = code_predictor_codes
        else:
            # decode
            if not meta.get("decode_flag", False):
                # Prefill already consumed the first text token via the
                # assistant bootstrap path, so decode starts from the
                # remaining-text boundary rather than cumulative index 0.
                prefill_consumed_text_tokens = meta.get("prefill_consumed_text_tokens")
                if prefill_consumed_text_tokens is None:
                    raise RuntimeError("Missing prefill_consumed_text_tokens for talker decode handoff.")
                meta["num_processed_tokens"] = prefill_consumed_text_tokens
                update_dict.setdefault("meta", {})["decode_flag"] = True

            last_talker_hidden, text_step, update_dict = self.talker_preprocess_decode(
                input_ids, input_embeds, update_dict, payload
            )
            update_dict["mtp_inputs"] = last_talker_hidden, text_step

        update_dict.setdefault("meta", {})["num_processed_tokens"] = meta.get("num_processed_tokens", 0) + span_len
        return input_ids, input_embeds, update_dict

    def talker_mtp(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        last_talker_hidden: torch.Tensor,
        text_step: torch.Tensor,
        sample_uniforms: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        generators: Any = None,
        **kwargs: Any,
    ):
        # TODO(Peiqi): not support intermediate_tensors now
        input_ids = safe_tensor_reshape(input_ids, (input_ids.shape[0], -1))
        inputs_embeds = safe_tensor_reshape(input_embeds, (-1, self.talker_config.text_config.hidden_size))
        text_step = safe_tensor_reshape(text_step, (-1, self.talker_config.text_config.hidden_size))
        last_talker_hidden = safe_tensor_reshape(
            last_talker_hidden, (-1, 1, self.talker_config.text_config.hidden_size)
        )
        # for profiling
        if inputs_embeds.shape[-1] == 2048:
            inputs_embeds = self.text_projection(inputs_embeds)
        # One decode row per request. A longer span still samples inside the
        # predictor; the static uniform buffer is shaped for a single step.
        sampling_noise = sample_uniforms if input_ids.shape[-1] == 1 else None
        code_predictor_codes, summed_embeddings = self.talker.code_predictor_forward(
            input_ids,
            inputs_embeds,
            last_talker_hidden=last_talker_hidden,
            sample_uniforms=sampling_noise,
            generator=None if sampling_noise is not None else generator,
            generators=None if sampling_noise is not None else generators,
        )
        # summed_embeddings is [B, seq_len, H] (3D) while text_step is [B, H] (2D).
        # Flatten to 2D first to avoid wrong broadcasting: [B,1,H]+[B,H] → [B,B,H]
        inputs_embeds = summed_embeddings.reshape(-1, self.talker_config.text_config.hidden_size)
        inputs_embeds = (inputs_embeds + text_step).reshape(-1, self.talker_config.text_config.hidden_size)
        return inputs_embeds, code_predictor_codes.squeeze(-1)

    def _get_tts_embed(self, thinker_embed, tts_bos_thinker, tts_eos_thinker, tts_pad_thinker):
        """Project thinker-side TTS embeddings into talker text space."""
        module_device = self._module_device(self.talker)

        def _ensure_1x1(x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 3:
                return x[0, -1:, :]
            if x.ndim == 2:
                return x[-1]
            return x.view(1, 1, -1)

        def _proj_from_thinker(x_opt: torch.Tensor | None) -> torch.Tensor:
            if isinstance(x_opt, torch.Tensor) and x_opt.numel() > 0:
                xin = to_device_nonblocking(_ensure_1x1(x_opt), module_device)
            else:
                xin = torch.zeros(
                    (1, thinker_embed.shape[-1]),
                    device=module_device,
                    dtype=thinker_embed.dtype,
                )
            return self.talker.text_projection(xin).to(module_device)

        self.tts_bos_embed = _proj_from_thinker(tts_bos_thinker)
        self.tts_eos_embed = _proj_from_thinker(tts_eos_thinker)
        self.tts_pad_embed = _proj_from_thinker(tts_pad_thinker)
        return self.tts_bos_embed, self.tts_eos_embed, self.tts_pad_embed

    def talker_preprocess_prefill(self, input_ids: torch.Tensor, input_embeds: torch.Tensor, payload: OmniPayload):
        hs: HiddenStates = payload.get("hidden_states", {})
        embed: Embeddings = payload.get("embed", {})
        ids: Ids = payload.get("ids", {})
        meta: OmniPayloadMeta = payload.get("meta", {})

        # Containers to return per-request updates (e.g., code_predictor_hidden_per_request)
        update_dict: OmniPayload = {}

        voice_type = payload.get("speaker")
        if voice_type is not None and isinstance(voice_type, (list, tuple)) and len(voice_type) > 0:
            voice_type = voice_type[0]
        if not isinstance(voice_type, str) or not voice_type.strip():
            # Fall back to model default; speaker is per-request.
            voice_type = self.default_tts_text_spk_type
        else:
            voice_type = str(voice_type).lower().strip()
        start_index = meta.get("num_processed_tokens", 0)
        end_index = start_index + input_embeds.shape[0]
        # Read thinker outputs for prefill. Every copy here is H2D from the
        # connector payload; pageable copies would stall the whole Talker batch.
        talker_device = self._module_device(self.talker)
        thinker_sequence_embeds = to_device_nonblocking(embed["prefill"], talker_device).to(
            torch.bfloat16
        )  # Tensor [P,H]
        # Token ids stay on CPU too: prefill parsing reads them on the host.
        thinker_sequences_cpu = None if ids.get("all") is None else _cpu_long(ids["all"])
        thinker_chatml_ids_cpu = None if ids.get("prompt") is None else _cpu_long(ids["prompt"])
        if meta.get("prefill_holds_accept_hidden") and thinker_chatml_ids_cpu is not None:
            # Async chunk 0 sent one merged prefill tensor whose placeholder
            # rows already hold the accept-layer hidden state.
            thinker_hidden_states = thinker_sequence_embeds[: thinker_chatml_ids_cpu.shape[-1]]
        else:
            hidden_output = hs.get("output")
            thinker_hidden_states = None
            if hidden_output is not None:
                thinker_hidden_states = to_device_nonblocking(hidden_output, talker_device).to(torch.bfloat16)  # [K,H]
        thinker_sequences = (
            None if thinker_sequences_cpu is None else to_device_nonblocking(thinker_sequences_cpu, talker_device)
        )
        thinker_chatml_ids = (
            None if thinker_chatml_ids_cpu is None else to_device_nonblocking(thinker_chatml_ids_cpu, talker_device)
        )

        tts_bos_thinker = to_device_nonblocking(embed["tts_bos"], talker_device).to(torch.bfloat16)
        tts_eos_thinker = to_device_nonblocking(embed["tts_eos"], talker_device).to(torch.bfloat16)
        tts_pad_thinker = to_device_nonblocking(embed["tts_pad"], talker_device).to(torch.bfloat16)

        if thinker_sequence_embeds is None or thinker_hidden_states is None:
            raise ValueError(
                "additional_information_by_req_id must include "
                "'embed.prefill' and 'hidden_states.output' for talker prefill."
            )

        # Normalize to tensors
        if not isinstance(thinker_sequence_embeds, torch.Tensor):
            thinker_sequence_embeds = torch.as_tensor(thinker_sequence_embeds, device=self._module_device(self.talker))
        if not isinstance(thinker_hidden_states, torch.Tensor):
            thinker_hidden_states = torch.as_tensor(thinker_hidden_states, device=self._module_device(self.talker))

        if isinstance(thinker_chatml_ids, torch.Tensor) or isinstance(thinker_chatml_ids, list):
            ids_chatml = (
                thinker_chatml_ids
                if isinstance(thinker_chatml_ids, torch.Tensor)
                else torch.as_tensor(thinker_chatml_ids, device=self._module_device(self.talker))
            )
            if ids_chatml.ndim == 1:
                ids_chatml = ids_chatml.unsqueeze(0)
            if thinker_chatml_ids_cpu is not None and thinker_chatml_ids_cpu.ndim == 1:
                thinker_chatml_ids_cpu = thinker_chatml_ids_cpu.unsqueeze(0)
        else:
            # Fallback: create dummy ids if not provided
            ids_chatml = torch.zeros(
                (1, thinker_sequence_embeds.shape[1]),
                dtype=torch.long,
                device=self._module_device(self.talker),
            )
            thinker_sequences = ids_chatml
            thinker_chatml_ids_cpu = thinker_sequences_cpu = None

        speaker_id = self._get_text_spk_token_id(voice_type)
        req_input_ids, req_embeds, trailing_text_hidden = self._thinker_to_talker_prefill(
            thinker_embed=thinker_sequence_embeds.to(self._module_device(self.talker)),
            thinker_hidden=thinker_hidden_states.to(self._module_device(self.talker)),
            multimodal_mask=None,
            input_ids=ids_chatml.to(self._module_device(self.talker)),
            thinker_result_ids=thinker_sequences.to(self._module_device(self.talker)),
            speaker_id=speaker_id,
            tts_bos_thinker=tts_bos_thinker,
            tts_eos_thinker=tts_eos_thinker,
            tts_pad_thinker=tts_pad_thinker,
            input_ids_cpu=thinker_chatml_ids_cpu,
            thinker_result_ids_cpu=thinker_sequences_cpu,
        )

        # Queue trailing_text_hidden for decode (drop first for next steps),
        try:
            if isinstance(trailing_text_hidden, torch.Tensor) and trailing_text_hidden.numel() > 0:
                if trailing_text_hidden.ndim == 2:
                    rem_tail = trailing_text_hidden
                elif trailing_text_hidden.ndim == 1:
                    rem_tail = torch.zeros(
                        0,
                        trailing_text_hidden.shape[0],
                        dtype=trailing_text_hidden.dtype,
                        device=trailing_text_hidden.device,
                    )
                else:
                    # compatible with old shape [1,S,D]
                    rem_tail = trailing_text_hidden.squeeze(0)
                if rem_tail.shape[0] > 0:
                    update_dict.setdefault("hidden_states", {})["trailing_text"] = rem_tail.detach()
            # Also persist projected tts_pad for decode fallback if needed
            if isinstance(tts_pad_thinker, torch.Tensor):
                pad_in = tts_pad_thinker
                if pad_in.ndim == 2:
                    pad_in = pad_in.unsqueeze(0)
                if pad_in.ndim == 1:
                    pad_in = pad_in.view(1, 1, -1)
                pad_proj = self.talker.text_projection(pad_in.to(self._module_device(self.talker)))
                update_dict.setdefault("embed", {})["tts_pad_projected"] = pad_proj.detach()
        except Exception:
            pass
        update_dict.setdefault("meta", {})["prefill_consumed_text_tokens"] = 1
        if meta.get("resumable") and meta.get("decode_span") and start_index == 0:
            # The first prefill step starts a fresh text queue for this segment.
            embed = {**embed, "cached_decode": None}
            update_dict.setdefault("embed", {})["cached_decode"] = None
            update_dict.setdefault("meta", {})["eos_emitted"] = False
        self._talker_cache_thinker_decode_embeds(embed, update_dict)
        if getattr(self, "_projected_text", None) is not None and not meta.get("resumable"):
            update_dict["embed"]["pending_projection_keys"] = self._queued_projection_keys(embed)
            update_dict["embed"]["decode_projection_keys"] = None

        return req_input_ids[start_index:end_index], req_embeds[start_index:end_index], update_dict

    def _talker_cache_thinker_decode_embeds(
        self,
        embed: Embeddings,
        update_dict: OmniPayload,
    ) -> None:
        """
        Cache thinker embeds for decode stage.
        """
        thinker_decode_embeds = embed.get("decode", None)
        if thinker_decode_embeds is not None:
            cached_thinker_decode_embeds = embed.get("cached_decode", None)
            if cached_thinker_decode_embeds is None:
                update_dict.setdefault("embed", {})["cached_decode"] = thinker_decode_embeds
            else:
                talker_device = self._module_device(self.talker)
                cached_thinker_decode_embeds = to_device_nonblocking(cached_thinker_decode_embeds, talker_device).to(
                    torch.bfloat16
                )
                thinker_decode_embeds = to_device_nonblocking(thinker_decode_embeds, talker_device).to(torch.bfloat16)
                update_dict.setdefault("embed", {})["cached_decode"] = torch.cat(
                    [cached_thinker_decode_embeds, thinker_decode_embeds], dim=0
                )
        update_dict.setdefault("embed", {})["decode"] = None

    def _thinker_to_talker_prefill(
        self,
        thinker_embed: torch.Tensor,
        thinker_hidden: torch.Tensor,
        multimodal_mask: torch.Tensor | None,
        input_ids: torch.Tensor,
        thinker_result_ids: torch.Tensor,
        speaker_id,
        tts_bos_thinker: torch.Tensor | None = None,
        tts_eos_thinker: torch.Tensor | None = None,
        tts_pad_thinker: torch.Tensor | None = None,
        input_ids_cpu: torch.Tensor | None = None,
        thinker_result_ids_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Project thinker outputs to talker inputs during prefill stage.

        ``input_ids_cpu`` / ``thinker_result_ids_cpu`` (host copies of the same
        ids) move segment parsing off the GPU: each ``.item()`` / ``nonzero`` /
        mask test on device ids is a host sync that stalls the Talker batch.

        Returns:
            (input_ids, input_embeds) for talker
        """
        target_len = thinker_result_ids.shape[-1]
        # Take batch 0 since batched inference is not supported here.
        parse_ids = input_ids_cpu if input_ids_cpu is not None else input_ids
        result_ids = thinker_result_ids_cpu if thinker_result_ids_cpu is not None else thinker_result_ids
        im_start_indexes = torch.nonzero(parse_ids[0] == self.config.im_start_token_id).flatten().tolist()
        im_start_indexes.append(target_len)
        # Same placeholder set as the merged chunk-0 prefill (talker_rows.py).
        audio_token_id, image_token_id, video_token_id = talker_placeholder_token_ids(self.thinker_config)
        multimodal_mask = (
            (result_ids == audio_token_id) |
            (result_ids == image_token_id) |
            (result_ids == video_token_id)
        )  # [t] # fmt: skip
        role_tokens = parse_ids[0].tolist()

        tts_bos_embed, tts_eos_embed, tts_pad_embed = self._get_tts_embed(
            thinker_embed, tts_bos_thinker, tts_eos_thinker, tts_pad_thinker
        )

        talker_input_embeds = []  # [1 t d]
        talker_input_ids = []
        trailing_text_hidden_all: torch.Tensor | None = None
        # For every chatml parts
        for i in range(len(im_start_indexes) - 1):
            im_start_index = im_start_indexes[i]
            segment_end_index = im_start_indexes[i + 1]
            role_token = role_tokens[im_start_index + 1]
            # Talker should ignore thinker system prompt
            if role_token == self.config.system_token_id:
                continue
            # Talker takes word embeddings for tokens and hidden state from `accept_hidden_layer` for multimodal inputs
            elif role_token == self.config.user_token_id:
                talker_user_part = self._get_talker_user_parts(
                    im_start_index, segment_end_index, multimodal_mask, thinker_hidden, thinker_embed
                )
                talker_input_embeds.append(talker_user_part)
                talker_input_ids.append(thinker_result_ids[im_start_index:segment_end_index])
            # Take assistant output (for now). A tool call is not speech:
            # keep the preface and stop at the <tool_call> token so its
            # hidden state never becomes a Talker text step.
            elif role_token == self.config.assistant_token_id and i == len(im_start_indexes) - 2:
                segment_end_index = spoken_span_end(result_ids.reshape(-1).tolist(), im_start_index, segment_end_index)
                talker_assistant_embeds, talker_assistant_ids, trailing_text_hidden = self._get_talker_assistant_parts(
                    im_start_index,
                    segment_end_index,
                    speaker_id,
                    thinker_embed,
                    tts_pad_embed,
                    tts_bos_embed,
                    tts_eos_embed,
                )
                talker_input_embeds.append(talker_assistant_embeds)
                talker_input_ids.append(talker_assistant_ids)
                # capture trailing text hidden for decode steps
                try:
                    if isinstance(trailing_text_hidden, torch.Tensor):
                        trailing_text_hidden_all = trailing_text_hidden
                except Exception:
                    pass
            # History assistant output (ignore for now)
            elif role_token == self.config.assistant_token_id and i != len(im_start_indexes) - 2:
                continue
            else:
                raise AssertionError("Expect role id after <|im_start|> (assistant, user, system)")
        if talker_input_embeds:
            talker_input_embed = torch.cat([embed.to(input_ids.device) for embed in talker_input_embeds], dim=0)
            talker_input_id = torch.cat([embed.to(input_ids.device) for embed in talker_input_ids], dim=0)
        else:
            # A projected chatml with no user/assistant segments (e.g. system-only
            # prompt) leaves both lists empty, and torch.cat([]) raises. Return empty
            # talker inputs shaped consistently with _get_talker_user_parts.
            talker_input_embed = torch.empty(
                (0, self.config.talker_config.text_config.hidden_size),
                device=input_ids.device,
                dtype=torch.bfloat16,
            )
            talker_input_id = torch.empty((0,), dtype=torch.long, device=input_ids.device)

        return talker_input_id, talker_input_embed, trailing_text_hidden_all

    @staticmethod
    def _queued_projection_keys(embed: Embeddings) -> list[str | None]:
        """Match cache keys to pending and incoming rows, falling back for untagged tensors."""
        keys = []
        for data_field, id_field in (
            ("cached_decode", "pending_projection_keys"),
            ("decode", "decode_projection_keys"),
        ):
            rows = embed.get(data_field)
            if rows is None or not rows.numel():
                continue
            n = rows.numel() // rows.shape[-1]
            ids = embed.get(id_field)
            keys.extend(ids if isinstance(ids, list) and len(ids) == n else [None] * n)
        return keys

    def _thinker_decode_to_talker_decode(
        self,
        payload: OmniPayload,
        device: torch.device,
        update_dict,
    ):
        """
        Project thinker outputs to talker inputs during decode stage.
        Returns:
            text_step embedding for talker
        """
        embed = payload.get("embed", {})
        meta = payload.get("meta", {})

        cached_thinker_decode_embeds = embed.get("cached_decode", None)
        thinker_decode_embed = embed.get("decode", None)
        if not meta.get("resumable", False) or meta.get("decode_span", False):
            projection_key = None
            if getattr(self, "_projected_text", None) is not None and not meta.get("resumable", False):
                keys = self._queued_projection_keys(embed)
                projection_key = keys[0] if keys else None
                update_dict.setdefault("embed", {}).update(
                    pending_projection_keys=keys[1:], decode_projection_keys=None
                )
            return self._next_thinker_decode_text_step(
                cached_thinker_decode_embeds, thinker_decode_embed, meta, device, update_dict, projection_key
            )
        start_index = meta.get("num_processed_tokens", 0)
        if cached_thinker_decode_embeds is not None and start_index < cached_thinker_decode_embeds.shape[0]:
            cached_thinker_decode_embeds = to_device_nonblocking(cached_thinker_decode_embeds, device)
            thinker_embed = cached_thinker_decode_embeds[start_index]
            if thinker_decode_embed is not None:
                thinker_decode_embed = to_device_nonblocking(thinker_decode_embed, device)
                cached_thinker_decode_embeds = torch.cat([cached_thinker_decode_embeds, thinker_decode_embed], dim=0)
                update_dict.setdefault("embed", {})["cached_decode"] = cached_thinker_decode_embeds

        elif thinker_decode_embed is not None:
            thinker_embed = to_device_nonblocking(thinker_decode_embed, device)

        else:
            # When the tokens output by the thinker are exhausted, an EOS token needs to be appended.
            # Use the finished_flag to mark that all tokens output by thinker have been consumed.
            if meta.get("eos_emitted", False):
                return self.tts_pad_embed.to(device)
            update_dict.setdefault("meta", {})["eos_emitted"] = True
            return self.tts_eos_embed.to(device)

        update_dict.setdefault("embed", {})["decode"] = None
        return self.talker.text_projection(thinker_embed).to(device)

    def _next_thinker_decode_text_step(
        self,
        pending: torch.Tensor | None,
        incoming: torch.Tensor | None,
        meta: OmniPayloadMeta,
        device: torch.device,
        update_dict: OmniPayload,
        projection_key: str | None = None,
    ) -> torch.Tensor:
        """Take the oldest unconsumed Thinker decode row as this step's text.

        Rows arrive in order but not one per Talker step: the MRv2 receiver
        hands over every row that arrived since the previous step (the V1
        adapter delivers one chunk per step). New rows are appended to the
        pending queue ``embed.cached_decode`` and each step consumes one. Once
        the queue is empty the Thinker's text is exhausted: EOS once, then pad.
        """
        embed_update = update_dict.setdefault("embed", {})
        embed_update["decode"] = None
        if isinstance(incoming, torch.Tensor) and incoming.numel() > 0:
            incoming = to_device_nonblocking(incoming, device).reshape(-1, incoming.shape[-1])
            if isinstance(pending, torch.Tensor) and pending.shape[0] > 0:
                pending = to_device_nonblocking(pending, device)
                pending = torch.cat([pending, incoming.to(pending.dtype)], dim=0)
            else:
                pending = incoming
        if not isinstance(pending, torch.Tensor) or pending.shape[0] == 0:
            embed_update["cached_decode"] = None
            if meta.get("eos_emitted", False):
                return self.tts_pad_embed.to(device)
            update_dict.setdefault("meta", {})["eos_emitted"] = True
            return self.tts_eos_embed.to(device)
        pending = to_device_nonblocking(pending, device)
        embed_update["cached_decode"] = pending[1:] if pending.shape[0] > 1 else None
        if projection_key is None:
            return self.talker.text_projection(pending[:1]).to(device)
        value = self._projected_text.get(projection_key)
        if value is None:
            value = self.talker.text_projection(pending[:1]).to(device)
            cache_bytes = self._text_cache_bytes + value.untyped_storage().nbytes()
            if cache_bytes <= self._text_cache_max_bytes:
                self._projected_text[projection_key] = value.detach()
                self._text_cache_bytes = cache_bytes
            self._text_cache_misses += 1
        else:
            if getattr(self, "_text_cache_verify_remaining", 0) > 0:
                direct = self.talker.text_projection(pending[:1]).to(device)
                if not torch.equal(direct, value):
                    raise RuntimeError(f"Cached Talker text projection disagrees for embedding {projection_key}")
                self._text_cache_verify_remaining -= 1
                if not self._text_cache_verify_remaining:
                    logger.info("Talker text projection warmup verification complete")
            self._text_cache_hits += 1
        if (self._text_cache_hits + self._text_cache_misses) % 1024 == 1:
            logger.info(
                "Talker text projection cache hits=%d misses=%d bytes=%d",
                self._text_cache_hits,
                self._text_cache_misses,
                self._text_cache_bytes,
            )
        return value

    def talker_preprocess_decode(
        self, input_ids: torch.Tensor, input_embeds: torch.Tensor, update_dict: OmniPayload, payload: OmniPayload
    ):
        hs = payload.get("hidden_states", {})

        last_talker_hidden = None
        text_step = None
        if self.vllm_config.model_config.async_chunk:
            text_step = self._thinker_decode_to_talker_decode(payload, input_ids.device, update_dict)
        try:
            if not self.vllm_config.model_config.async_chunk:
                q_tail = hs.get("trailing_text", None)
                if isinstance(q_tail, torch.Tensor) and q_tail.numel() > 0:
                    use_vec = q_tail[0:1, :]
                    new_q_tail = (
                        q_tail[1:, :].detach()
                        if q_tail.shape[0] > 1
                        else self.tts_pad_embed.to(input_embeds.device, dtype=input_embeds.dtype)
                    )
                    text_step = use_vec.to(input_embeds.device, dtype=input_embeds.dtype)
                    update_dict.setdefault("hidden_states", {})["trailing_text"] = new_q_tail
                else:
                    text_step = self.tts_pad_embed.to(input_embeds.device, dtype=input_embeds.dtype)

            last_talker_hidden_tensor = hs.get("last")
            if last_talker_hidden_tensor is not None:
                last_talker_hidden = last_talker_hidden_tensor.to(input_embeds.device, dtype=input_embeds.dtype)
                last_talker_hidden = last_talker_hidden.reshape(*last_talker_hidden.shape[-2:])  # [1, hidden_size]
            else:
                last_talker_hidden = torch.zeros(
                    (1, self.talker_config.text_config.hidden_size),
                    device=input_embeds.device,
                    dtype=input_embeds.dtype,
                )
        except Exception as e:
            logger.error(f"Error in decode: {e}")

        return last_talker_hidden, text_step, update_dict

    def _get_talker_user_parts(self, im_start_index, segment_end_index, multimodal_mask, thinker_hidden, thinker_embed):
        clamped = min(
            segment_end_index,
            multimodal_mask.shape[0],
            thinker_hidden.shape[0],
            thinker_embed.shape[0],
        )
        if clamped < segment_end_index:
            logger.warning(
                "_get_talker_user_parts: segment_end_index %d clamped to %d "
                "(embed=%d, hidden=%d, mask=%d). "
                "This usually means _merge_pd_embeddings failed to merge "
                "prefill embeddings – check PD prefill_mm keys.",
                segment_end_index,
                clamped,
                thinker_embed.shape[0],
                thinker_hidden.shape[0],
                multimodal_mask.shape[0],
            )
        segment_end_index = clamped
        seg_len = segment_end_index - im_start_index
        if seg_len <= 0:
            return torch.empty(
                (0, self.config.talker_config.text_config.hidden_size),
                device=thinker_hidden.device,
                dtype=torch.bfloat16,
            )

        user_talker_part = torch.empty(
            (seg_len, self.config.talker_config.text_config.hidden_size),
            device=thinker_hidden.device,
            dtype=torch.bfloat16,
        )

        user_mm_mask = multimodal_mask[im_start_index:segment_end_index]
        if user_mm_mask.device.type == "cpu":
            # Host mask: no device sync for the test, and a text-only segment
            # (the common TTS case) needs no masked gather at all.
            if not bool(user_mm_mask.any()):
                user_thinker_embed = thinker_embed[im_start_index:segment_end_index]
                return self.talker.text_projection(user_thinker_embed).to(thinker_hidden.device, torch.bfloat16)
            mm_index = to_device_nonblocking(torch.nonzero(user_mm_mask).flatten(), thinker_hidden.device)
            text_index = to_device_nonblocking(torch.nonzero(~user_mm_mask).flatten(), thinker_hidden.device)
            segment_hidden = thinker_hidden[im_start_index:segment_end_index]
            segment_embed = thinker_embed[im_start_index:segment_end_index]
            mm_hidden = self.talker.hidden_projection(segment_hidden.index_select(0, mm_index))
            user_talker_part.index_copy_(0, mm_index, mm_hidden.to(user_talker_part.dtype))
            text_hidden = self.talker.text_projection(segment_embed.index_select(0, text_index))
            user_talker_part.index_copy_(0, text_index, text_hidden.to(user_talker_part.dtype))
            return user_talker_part
        # Multimodal data exists
        if user_mm_mask.any():
            user_thinker_hidden_mm = thinker_hidden[im_start_index:segment_end_index][user_mm_mask]
            mm_hidden = self.talker.hidden_projection(user_thinker_hidden_mm).to(thinker_hidden.device)
            user_talker_part[user_mm_mask] = mm_hidden
        user_thinker_embed = thinker_embed[im_start_index:segment_end_index][~user_mm_mask]
        user_text_hidden = self.talker.text_projection(user_thinker_embed).to(thinker_hidden.device)
        user_talker_part[~user_mm_mask] = user_text_hidden
        return user_talker_part

    def _get_talker_assistant_parts(
        self, im_start_index, segment_end_index, speaker_id, thinker_embed, tts_pad_embed, tts_bos_embed, tts_eos_embed
    ):
        assistant_hidden = self.talker.text_projection(thinker_embed[im_start_index:segment_end_index]).to(
            tts_pad_embed.device
        )  # [t, d]

        # [3 tokens] + [4 pad] + [1 BOS] + [1 first text] = 9 tokens
        assistant_text_hidden = torch.cat(
            (
                assistant_hidden[:3],
                tts_pad_embed.expand(4, -1),
                tts_bos_embed,
                assistant_hidden[3:4]
                if assistant_hidden.shape[0] > 3
                else torch.zeros(
                    (1, assistant_hidden.shape[1]),
                    device=assistant_hidden.device,
                    dtype=assistant_hidden.dtype,
                ),  # First text
            ),
            dim=0,
        )
        codec_special_tokens = to_device_nonblocking(
            torch.tensor(
                [
                    self.config.talker_config.codec_nothink_id,
                    self.config.talker_config.codec_think_bos_id,
                    self.config.talker_config.codec_think_eos_id,
                    speaker_id,
                    self.config.talker_config.codec_pad_id,
                    self.config.talker_config.codec_bos_id,
                ],
                dtype=torch.long,
            ),
            tts_pad_embed.device,
        )
        embed_input_ids = self.talker.embed_input_ids(codec_special_tokens).to(
            device=tts_pad_embed.device, dtype=torch.bfloat16
        )
        assistant_codec_hidden = torch.cat(
            (
                torch.zeros(
                    (3, self.config.talker_config.text_config.hidden_size),
                    device=tts_pad_embed.device,
                    dtype=torch.bfloat16,
                ),
                embed_input_ids,
            ),
            dim=0,
        )

        if assistant_hidden.shape[0] > 4:
            trailing_text_hidden = torch.cat(
                (assistant_hidden[4:], tts_eos_embed),
                dim=0,
            )
        else:
            trailing_text_hidden = tts_eos_embed

        input_embeds = assistant_text_hidden + assistant_codec_hidden
        input_ids = torch.full(
            (assistant_text_hidden.shape[0],),
            fill_value=self.config.tts_pad_token_id,
            dtype=torch.long,
            device=assistant_text_hidden.device,
        )
        return input_embeds, input_ids, trailing_text_hidden

    def _talker_to_code_predictor(
        self,
        talker_hidden_states: torch.Tensor | None,
        layer0_token_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Project talker outputs to code predictor inputs.

        Returns:
            (input_ids, input_embeds) for code predictor.
        """
        predictor = getattr(self, "code_predictor", None)
        device = (
            self._module_device(predictor)
            if predictor is not None
            else (
                talker_hidden_states.device
                if isinstance(talker_hidden_states, torch.Tensor)
                else current_omni_platform.get_torch_device()
            )
        )

        if not isinstance(talker_hidden_states, torch.Tensor):
            raise ValueError("Talker hidden states must be provided for the code predictor stage.")

        inputs_embeds = talker_hidden_states.to(device=device, dtype=torch.bfloat16)
        if inputs_embeds.ndim == 2:
            inputs_embeds = inputs_embeds.unsqueeze(0)

        if not isinstance(layer0_token_ids, torch.Tensor):
            raise ValueError("Layer-0 codec token ids must accompany talker hidden states.")
        input_ids = layer0_token_ids.to(device=device, dtype=torch.long)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        return input_ids, inputs_embeds

    # ==================== Logits and Sampling ====================

    def _warn_talker_sampling_temperature(self, sampling_metadata: SamplingMetadata):
        warning_parts = []
        if sampling_metadata.temperature is None:
            warning_parts.append(
                "Temperature is set to None, as all requests are greedy. "
                "This is equivalent to setting temperature to 0.0."
                "Please consider setting a higher temperature i.e. 0.4."
            )
        else:
            warning_parts.append(
                "Temperature is set to: "
                f"{sampling_metadata.temperature}, where temperature as 0.0 may "
                "cause repetitive output. Please consider setting a higher "
                "temperature i.e. 0.4."
            )
        warning_parts.append(
            "This warning will be shown only once, for the first request where "
            "temperature is 0.0. Later requests will not show this warning but "
            "still be affected by the temperature."
        )
        warning_info = "\n".join(warning_parts)
        logger.warning_once(warning_info)

    def compute_logits(
        self,
        hidden_states: torch.Tensor | OmniOutput,
        sampling_metadata: SamplingMetadata = None,
    ) -> torch.Tensor | None:
        """Compute logits from hidden states."""
        # Handle OmniOutput type
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states

        if (
            getattr(self, "model_stage", None) == "talker"
            and sampling_metadata is not None
            and (sampling_metadata.temperature is None)
        ):
            self._warn_talker_sampling_temperature(sampling_metadata)

        # Use active model for logits computation
        logits = self.model.compute_logits(hidden_states)  # V, d
        # Talker: suppress tokens by setting their probability to ~1e-9 (finite very small),
        # implemented by assigning their logits to log(1e-9).

        if getattr(self, "model_stage", None) == "talker" and isinstance(logits, torch.Tensor):
            # Move mask to device once (lazy), then reuse every step
            if self.suppressed_tokens.device != logits.device:
                self.suppressed_tokens = self.suppressed_tokens.to(logits.device)
            logits.masked_fill_(self.suppressed_tokens.unsqueeze(0), -1e9)
        return logits

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput | None:
        """Sample from logits."""
        return self.model.sample(logits, sampling_metadata)

    # ==================== Weight Loading ====================

    def _get_codec_connector_extra(self) -> dict[str, Any]:
        model_cfg = getattr(self.vllm_config, "model_config", None)
        connector_cfg = getattr(model_cfg, "stage_connector_config", None)
        if isinstance(connector_cfg, dict):
            extra = connector_cfg.get("extra", {})
        else:
            extra = getattr(connector_cfg, "extra", None) or {}
        return extra if isinstance(extra, Mapping) else {}

    def _get_codec_frame_config(self) -> tuple[int, int]:
        """Extract codec_chunk_frames and codec_left_context_frames from stage connector config."""
        extra = self._get_codec_connector_extra()
        chunk_frames = int(extra.get("codec_chunk_frames", 0) or 0)
        left_frames = int(extra.get("codec_left_context_frames", 0) or 0)
        return chunk_frames, left_frames

    def _get_codec_ramp_windows(self) -> list[int]:
        """Decode windows of the connector's ``codec_chunk_ramp`` (empty without a ramp)."""
        extra = self._get_codec_connector_extra()
        chunk_frames = int(extra.get("codec_chunk_frames", 25) or 25)
        ramp = parse_chunk_ramp(dict(extra), steady=chunk_frames)
        if not ramp:
            return []
        return ramp_decode_windows(ramp, int(extra.get("codec_left_context_frames", 25) or 0))

    # The post-load hook defers the first Code2Wav capture to capture_auxiliary_graphs.
    # A weight reload after that recaptures at once: it rebinds the SnakeBeta
    # caches the graphs read.
    _code2wav_capture_pending: bool = False
    _code2wav_warmup_done: bool = False

    @property
    def release_auxiliary_graphs(self) -> Callable[[], None] | None:
        """Expose the worker's profiling hook only for releasable Talker graphs."""
        decoder = getattr(self, "first_frame_decoder", None)
        if decoder is not None and not self.vllm_config.model_config.enforce_eager:
            return decoder.release
        return None

    def capture_auxiliary_graphs(self) -> None:
        """Warm the Thinker's audio encoder or capture Talker and Code2Wav graphs.

        The worker calls this once ``load_model`` has returned, before the stage
        serves. vLLM's ``load_model`` limits the caching allocator to
        ``max_split_size_mb:20``; graphs captured under it cannot reuse the
        blocks an earlier capture freed in their shared pool, so each capture
        grows the pool.
        """
        decoder = getattr(self, "first_frame_decoder", None)
        if decoder is not None:
            if not self.vllm_config.model_config.enforce_eager:
                decoder.capture(self.vllm_config.scheduler_config.max_num_seqs)
            return
        if self.model_stage == "thinker":
            if current_omni_platform.is_npu():
                self._warm_up_audio_encoder()
            return
        self._code2wav_warmup_done = True
        if self._code2wav_capture_pending:
            self._code2wav_capture_pending = False
            self._capture_code2wav_graphs()

    def _warm_up_audio_encoder(self) -> None:
        config = self.vllm_config.additional_config
        if not isinstance(config, Mapping) or config.get("npu_audio_warmup") is not True:
            return
        tower = getattr(self.thinker, "audio_tower", None)
        if isinstance(tower, Qwen3OmniMoeAudioEncoder):
            started = time.monotonic()
            tower.warm_up()
            current_omni_platform.synchronize()
            logger.info("Qwen3-Omni NPU audio warmup took %.2f s", time.monotonic() - started)

    def _capture_code2wav_graphs(self) -> None:
        """Capture the Code2Wav graphs, or fall back to eager outside NPU."""
        try:
            self._maybe_enable_code2wav_cudagraph()
        except Exception as error:
            if current_omni_platform.is_npu() or (
                getattr(self, "codec_stream", None) is not None and not is_recoverable_capture_error(error)
            ):
                raise
            self.codec_stream = None
            self.on_requests_finished = None
            self.code2wav._cudagraph_enabled = False
            self.code2wav._cudagraph_wrapper = None
            logger.warning(
                "Failed to enable CUDA Graph for Code2Wav; falling back to eager.",
                exc_info=True,
            )

    def _maybe_enable_code2wav_cudagraph(self) -> None:
        """Enable the inner Code2Wav CUDA graph unless this stage runs in eager mode."""
        if not self.code2wav or not hasattr(self.code2wav, "enable_cudagraph"):
            return

        model_cfg = getattr(self.vllm_config, "model_config", None)
        if getattr(model_cfg, "enforce_eager", False):
            logger.info("Code2Wav CUDA Graph disabled because enforce_eager is set")
            return

        chunk_frames, left_frames = self._get_codec_frame_config()
        streaming = bool(self.vllm_config.model_config.async_chunk)
        # Opt-in multi-row graphs for streaming windows (connector extra
        # ``codec_graph_batch_sizes``, e.g. [2, 3, 4, 6, 8, 12, 16]).
        batch_sizes = self._get_codec_connector_extra().get("codec_graph_batch_sizes") or ()
        max_batch_size = self.vllm_config.scheduler_config.max_num_seqs
        streaming_batch_sizes = sorted({min(int(b), max_batch_size) for b in batch_sizes}) if streaming else []
        self.code2wav.enable_cudagraph(
            codec_chunk_frames=chunk_frames,
            codec_left_context_frames=left_frames,
            extra_capture_sizes=self._get_codec_ramp_windows() if streaming else (),
            streaming_batch_sizes=streaming_batch_sizes,
            npu_graph_shapes=self._plan_npu_code2wav_graph_shapes(streaming) if current_omni_platform.is_npu() else (),
        )

        stream = getattr(self, "codec_stream", None)
        if stream is not None:
            try:
                stream.warmup(self.code2wav, streaming_batch_sizes)
            except RuntimeError as error:
                if not is_recoverable_capture_error(error):
                    raise
                self.codec_stream = None
                self.on_requests_finished = None
                logger.warning("Incremental Code2Wav capture failed; using windowed decoding.", exc_info=True)

    def _plan_npu_code2wav_graph_shapes(self, streaming: bool) -> list[tuple[int, int]]:
        """Exact decode windows the Code2Wav stage sees, matching the talker chunker."""
        from vllm_omni.platforms.npu.models.code2wav_graph import (
            MAX_CODE2WAV_GRAPHS,
            plan_code2wav_graph_shapes,
        )

        max_batch_size = int(self.vllm_config.scheduler_config.max_num_seqs)
        if not streaming:
            # Non-streaming chunked_decode: first chunk, then chunk + left context.
            # Capture both windows at the same bounded batch sizes used at runtime.
            max_rows = self.code2wav._max_decode_rows
            if max_rows is not None:
                max_batch_size = min(max_batch_size, max_rows)
            # Reserve a pair of windows per row count within the graph budget.
            return [
                (rows, frames)
                for rows in range(1, min(max_batch_size, MAX_CODE2WAV_GRAPHS // 2) + 1)
                for frames in (300, 325)
            ]
        extra = self._get_codec_connector_extra()
        chunk = int(extra.get("codec_chunk_frames", 25) or 25)
        left = int(extra.get("codec_left_context_frames", 25) or 0)
        initial = int(extra.get("initial_codec_chunk_frames") or 0)
        schedule = parse_chunk_ramp(dict(extra), steady=chunk) or ([initial, chunk] if initial > 0 else [chunk])
        return plan_code2wav_graph_shapes(
            steady_window=chunk + left,
            start_windows=ramp_decode_windows(schedule, left),
            batch_sizes=[int(b) for b in extra.get("codec_graph_batch_sizes") or ()],
            max_batch_size=max_batch_size,
        )

    def invalidate_weight_caches(self) -> None:
        if getattr(self, "_projected_text", None) is not None:
            self._projected_text.clear()
            self._text_cache_bytes = 0
            self._text_cache_hits = self._text_cache_misses = 0

    def process_weights_after_loading(self) -> None:
        self.invalidate_weight_caches()
        if getattr(self, "code2wav", None) is None:
            return
        # Release graphs that read the old Snake buffers before allocating replacements.
        self.code2wav.release_cudagraph()
        self.code2wav.disable_time_major_conv()
        if (stream := getattr(self, "codec_stream", None)) is not None:
            stream.reset()
        self._code2wav_capture_pending = False
        try:
            self.code2wav.precompute_snake_caches()
        except Exception:
            if self._code2wav_warmup_done or current_omni_platform.is_npu():
                raise
            logger.warning(
                "Failed to precompute Code2Wav SnakeBeta caches; not capturing Code2Wav CUDA graphs.",
                exc_info=True,
            )
        else:
            self.code2wav.enable_time_major_conv()
            # NPU keeps capturing while the stage loads; vLLM's allocator
            # split limit does not apply there.
            if current_omni_platform.is_npu() or self._code2wav_warmup_done:
                self._capture_code2wav_graphs()
            else:
                self._code2wav_capture_pending = True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Stream weights into the active component of the omni model."""
        loaded_weights = set()
        known_prefixes = ("thinker.", "talker.", "code2wav.")
        first_frame_decoder = getattr(self, "first_frame_decoder", None)
        code2wav_weights = []

        def stage_weights(prefix: str) -> Iterable[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if name.startswith(prefix):
                    yield name, weight
                elif first_frame_decoder is not None and name.startswith("code2wav."):
                    # The Talker also needs Code2Wav weights for its first frame.
                    # Keep CPU copies so deferred loading cannot retain GPU shards.
                    code2wav_weights.append((name, weight.to(device="cpu", copy=True)))
                elif not name.startswith(known_prefixes):
                    logger.warning(f"Unknown weight prefix: {name}")

        if self.thinker:
            thinker_loaded = self.thinker.load_weights(stage_weights("thinker."))
            thinker_loaded = add_prefix_to_loaded_weights(thinker_loaded, "thinker")
            loaded_weights.update(thinker_loaded)
        elif self.talker:
            talker_loaded = self.talker.load_weights(stage_weights("talker."))
            talker_loaded = add_prefix_to_loaded_weights(talker_loaded, "talker")
            loaded_weights.update(talker_loaded)
            loaded_weights.update(self._init_special_tokens_embeddings())
        elif self.code2wav:
            code2wav_loaded = self.code2wav.load_weights(stage_weights("code2wav."))
            code2wav_loaded = add_prefix_to_loaded_weights(code2wav_loaded, "code2wav")
            loaded_weights.update(code2wav_loaded)

        if first_frame_decoder is not None and code2wav_weights:
            decoder_loaded = first_frame_decoder.load_weights(code2wav_weights)
            loaded_weights.update(add_prefix_to_loaded_weights(decoder_loaded, "first_frame_decoder.code2wav"))

        # Log summary
        logger.info(
            "Loaded %d weights for Qwen3OmniMoe (stage=%s)",
            len(loaded_weights),
            self.model_stage,
        )

        return loaded_weights
