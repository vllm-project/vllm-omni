# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import base64
import copy
import json
import math
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import cached_property
from io import BytesIO
from typing import Any, Final, cast

import jinja2
import torch
from fastapi import Request
from openai.types.chat.chat_completion_audio import ChatCompletionAudio as OpenAIChatCompletionAudio
from PIL import Image
from pydantic import TypeAdapter, ValidationError
from vllm.exceptions import GenerationError, RetryableRequestError
from vllm.parser.utils import (
    count_chat_history_tool_calls as get_history_tool_calls_cnt,
)
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ChatTemplateContentFormatOption,
    ConversationMessage,
    make_tool_call_id,
)

from vllm_omni.config.pipeline_registry import legacy_pipeline_capabilities
from vllm_omni.config.stage_config import PipelineCapabilities, PipelineConfig
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.diffusion.utils.param_utils import apply_declared_extra_args, ar_grid_max_tokens
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai.diffusion_request_utils import (
    apply_normalized_diffusion_request_extra_args,
    bound_diffusion_stage_args,
    normalize_diffusion_request_args,
)
from vllm_omni.entrypoints.openai.images.jobs import ImageJobContext
from vllm_omni.entrypoints.openai.protocol.chat_completion import (
    OmniChatCompletionRequest,
    OmniChatCompletionResponse,
    OmniChatCompletionResponseChoice,
    OmniChatCompletionResponseStreamChoice,
)
from vllm_omni.entrypoints.openai.reference_audio import reference_audio_uri
from vllm_omni.entrypoints.utils import coerce_param_message_types
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt
from vllm_omni.metrics import definitions as _metric_defs
from vllm_omni.metrics.modality import (
    observe_audio_first_packet,
    observe_audio_streaming_finalize,
)
from vllm_omni.model_extras import (
    build_text_to_image_prompt,
    get_ar_max_tokens_builder,
    get_extra_body_params,
    get_extra_output_params,
    should_init_extra_args_for_non_diffusion_stages,
)

try:
    import soundfile
except ImportError:
    soundfile = None


from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    FunctionCall,
    FunctionDefinition,
    RequestResponseMetadata,
    ToolCall,
)
from vllm.entrypoints.generate.base.serving import clamp_prompt_logprobs
from vllm.entrypoints.launchers.launcher import terminate_if_errored
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatMessage,
)
from vllm.entrypoints.openai.chat_completion.serving import (
    OpenAIServingChat,
    _get_mm_token_counts,
    _make_prompt_tokens_details,
)
from vllm.entrypoints.openai.parser.harmony_utils import (
    get_streamable_parser_for_assistant,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.serve.engine.protocol import (
    ErrorInfo,
    ErrorResponse,
    UsageInfo,
)
from vllm.entrypoints.serve.engine.types import ChatLikeRequest
from vllm.entrypoints.serve.utils.api_utils import should_include_usage
from vllm.entrypoints.serve.utils.tool_calls_utils import (
    maybe_filter_parallel_tool_calls,
    resolve_finish_reason,
)
from vllm.inputs import PromptType
from vllm.logger import init_logger
from vllm.multimodal.image import open_image
from vllm.multimodal.media.connector import MediaConnector
from vllm.outputs import RequestOutput
from vllm.parser.mistral import MistralToolCall
from vllm.reasoning import ReasoningParser
from vllm.renderers import BaseRenderer, merge_kwargs
from vllm.renderers.inputs import TokPrompt
from vllm.renderers.params import ChatParams, TokenizeParams
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers import TokenizerLike as AnyTokenizer
from vllm.tokenizers.mistral import (
    MistralTokenizer,
    maybe_serialize_tool_calls,
    truncate_tool_call_ids,
    validate_request_params,
)
from vllm.tool_parsers import ToolParser
from vllm.tool_parsers.streaming import RequiredToolCallScanner, extract_required_tool_call_streaming
from vllm.utils.collection_utils import as_list
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.entrypoints.openai.audio_utils_mixin import AudioMixin, create_wav_header
from vllm_omni.entrypoints.openai.image_api_utils import (
    encode_image_base64,
    encode_image_base64_with_compression,
    validate_layered_layers,
)
from vllm_omni.entrypoints.openai.protocol import OmniChatCompletionStreamResponse
from vllm_omni.entrypoints.openai.protocol.audio import (
    DEFAULT_AUDIO_FORMAT,
    SUPPORTED_CHAT_AUDIO_FORMATS,
    AudioResponse,
    CreateAudio,
)
from vllm_omni.entrypoints.openai.protocol.images import (
    ImageData,
    ImageEditARDeltaChunk,
    ImageEditImageChunk,
    ImageEditStreamError,
)
from vllm_omni.entrypoints.openai.speech_usage import SpeechOutputTokenCounter
from vllm_omni.entrypoints.openai.stage_params import (
    build_stage_sampling_params_list,
    get_default_sampling_params_list,
    merge_llm_sampling_params,
    resolve_diffusion_sampling_params,
    to_sampling_params_list,
)
from vllm_omni.entrypoints.openai.utils import (
    get_stage_type,
    is_image_generation_stage,
    is_single_stage_diffusion,
    parse_lora_requests,
    resolve_diffusion_od_config,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.lora.request import LoRARequest
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.output_metadata import DiffusionMetadataMapping, DiffusionMetadataValue
from vllm_omni.platforms import current_omni_platform
from vllm_omni.utils.audio import audio_chunk_pcm_bytes, audio_chunk_sample_rate
from vllm_omni.utils.speakers import (
    get_supported_speakers,
    set_prompt_speaker,
    validate_requested_speaker,
)

logger = init_logger(__name__)


async def _identity_async(value: Any) -> Any:
    return value


def _is_short_text_chat(messages: list[ChatCompletionMessageParam]) -> bool:
    """Bound synchronous rendering on the event loop to small text-only turns."""
    if not 0 < len(messages) <= 3:
        return False
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("user", "system"):
            return False
        content = message.get("content")
        if isinstance(content, list):
            if len(content) != 1 or not isinstance(content[0], dict) or content[0].get("type") != "text":
                return False
            content = content[0].get("text")
        if not isinstance(content, str) or len(content) > 2048:
            return False
    return True


def _audio_only_finish_reason(audio_reason: str | None, entry_reason: str | None) -> str | None:
    """Report entry-stage truncation only when audio has no stronger terminal reason."""
    if entry_reason == "length" and audio_reason in (None, "stop"):
        return "length"
    return audio_reason


class OmniOpenAIServingChat(OpenAIServingChat, AudioMixin):
    """OpenAI-compatible chat serving for both LLM and Diffusion models.

    This class extends OpenAIServingChat to support:
    - Standard LLM chat completions
    - Diffusion model image generation via chat interface

    For diffusion mode, use the `for_diffusion` class method to create an instance.
    """

    # Diffusion mode attributes
    _diffusion_mode: bool = False
    _diffusion_engine: AsyncOmni | None = None
    _diffusion_model_name: str = ""
    _supported_speakers: set[str] | None = None
    _diffusion_extra_body_params: frozenset[str] | None = None
    _diffusion_extra_output_params: frozenset[str] | None = None
    # Common fields stay at the request root, but still participate in
    # conflicts with model-specific compatibility forms.
    _diffusion_common_root_fields = frozenset(
        {
            "height",
            "width",
            "num_outputs_per_prompt",
            "seed",
            "quality",
            "num_inference_steps",
            "guidance_scale",
            "true_cfg_scale",
            "num_frames",
            "guidance_scale_2",
            "layers",
            "resolution",
        }
    )
    _diffusion_existing_control_fields = frozenset(
        {
            "size",
            "negative_prompt",
            "lora",
            "modalities",
        }
    )
    _diffusion_root_field_aliases = {"cfg_scale": "true_cfg_scale"}
    _diffusion_serving_root_fields = _diffusion_common_root_fields | _diffusion_existing_control_fields

    # Harmony flag (always False for vllm-omni models)
    use_harmony: bool = False

    @property
    def tool_call_id_type(self) -> str:
        """Return the tool call ID type, delegating to model config.

        Upstream vLLM removed the stored ``tool_call_id_type`` attribute
        from ``OpenAIServingChat`` after the ParserManager refactor; the
        field is now resolved on demand via ``get_tool_call_id_type``.
        """
        try:
            from vllm.renderers.chat_utils import get_tool_call_id_type

            return get_tool_call_id_type(self.model_config)
        except Exception:
            return "random"

    @property
    def chat_template(self) -> str | None:
        """Server-side default chat template.

        Upstream moved the startup chat-template settings off
        ``OpenAIServingChat`` and onto the renderer's ``ChatTemplateConfig``
        (``set_chat_template_config``), so read them back from the renderer to
        keep omni's own call sites working.
        """
        config = getattr(self.renderer, "chat_template_config", None)
        return getattr(config, "chat_template", None)

    @property
    def chat_template_content_format(self) -> ChatTemplateContentFormatOption:
        """Server-side default chat template content format (see :attr:`chat_template`)."""
        config = getattr(self.renderer, "chat_template_config", None)
        return getattr(config, "chat_template_content_format", "auto")

    @property
    def trust_request_chat_template(self) -> bool:
        """Whether request-supplied chat templates are trusted (see :attr:`chat_template`)."""
        config = getattr(self.renderer, "chat_template_config", None)
        return bool(getattr(config, "trust_request_chat_template", False))

    def _tool_parser_supports_required_and_named(self) -> bool:
        tp_cls = self.parser_cls.tool_parser_cls if self.parser_cls is not None else None
        return bool(getattr(tp_cls, "supports_required_and_named", True))

    def _should_use_tool_parser(self, request: ChatCompletionRequest) -> bool:
        """Check if the output should go through the tool-call parser.

        Returns True when user-provided tools and a tool parser are configured,
        either for ``"auto"`` tool choice (when ``enable_auto_tools`` is set) or
        as the upstream fallback for ``"required"`` or a named tool when the
        configured parser has ``supports_required_and_named = False``.
        """
        # parser_cls may be None (no tool parser configured); guard accordingly
        tp_cls = self.parser_cls.tool_parser_cls if self.parser_cls is not None else None
        if not request.tools or tp_cls is None:
            return False
        if request.tool_choice in ["auto", None]:
            return bool(self.enable_auto_tools)
        if (
            request.tool_choice == "required" or isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam)
        ) and not self._tool_parser_supports_required_and_named():
            return True
        return False

    @staticmethod
    def _is_audio_only_tool_request(request: ChatCompletionRequest) -> bool:
        modalities = getattr(request, "modalities", None) or []
        return (
            "audio" in modalities and "text" not in modalities and bool(request.tools) and request.tool_choice != "none"
        )

    @staticmethod
    def _stage_get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if hasattr(obj, "get"):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @classmethod
    def _stage_model_metadata(cls, stage: Any) -> tuple[str | None, str | None]:
        """Return ``(model_arch, model_stage)`` for typed or legacy stages."""
        model_config = cls._stage_get(stage, "model_config")
        model_arch = cls._stage_get(model_config, "model_arch")
        model_stage = cls._stage_get(stage, "model_stage")

        topology = cls._stage_get(stage, "stage_pipeline_config")
        if model_stage is None:
            model_stage = cls._stage_get(topology, "model_stage")

        engine_args = cls._stage_get(stage, "engine_args")
        if model_arch is None:
            model_arch = cls._stage_get(engine_args, "model_arch")
        if model_stage is None:
            model_stage = cls._stage_get(engine_args, "model_stage")
        return model_arch, model_stage

    def _pipeline_capabilities(self, model_arch: str | None) -> PipelineCapabilities:
        engine = getattr(self.engine_client, "engine", None)
        pipeline = getattr(engine, "pipeline_config", None)
        if isinstance(pipeline, PipelineConfig):
            return pipeline.capabilities
        return legacy_pipeline_capabilities(model_arch)

    @cached_property
    def _turn_render_slots(self) -> asyncio.Semaphore:
        return asyncio.Semaphore(2)

    def _cuda_turn(self) -> bool:
        return getattr(self.model_config, "session_mode", None) == "turn" and current_omni_platform.is_cuda()

    @cached_property
    def _inline_tts_template(self) -> bool:
        # The frontend uses the Thinker config. The audio connector only links stages 1 and 2.
        config = self.engine_client.vllm_config.additional_config
        return isinstance(config, Mapping) and config.get("inline_tts_template") is True

    def _chat_reference_audio_key(self) -> str | None:
        for stage in getattr(self.engine_client, "stage_configs", []) or []:
            model_arch, _ = self._stage_model_metadata(stage)
            if key := self._pipeline_capabilities(model_arch).chat_reference_audio_key:
                return key
        return None

    def _has_ming3_talker_stage(self) -> bool:
        stages = getattr(self.engine_client, "stage_configs", []) or []
        metadata = [self._stage_model_metadata(stage) for stage in stages]
        return any(arch == "BailingMoeV3AudioForConditionalGeneration" for arch, _ in metadata) and any(
            model_stage == "ming3_tts" for _, model_stage in metadata
        )

    async def _attach_ming3_reference_audio(self, engine_prompt: TokPrompt, request=None) -> None:
        """Resolve named voices or inline references before the Talker handoff."""
        if not self._has_ming3_talker_stage():
            return
        info = self._ensure_prompt_additional_information(engine_prompt)
        from vllm_omni.model_executor.models.ming_flash_omni.omni_voice import (
            ip_voice_name,
            validate_voice_controls,
        )
        from vllm_omni.model_executor.models.ming_flash_omni.reference_audio import (
            pack_reference_audio,
            validate_reference_audio,
            validate_reference_audio_count,
        )

        validate_voice_controls(info)
        audio = getattr(request, "audio", None)
        selected = audio.get("voice") if isinstance(audio, dict) else getattr(audio, "voice", None)
        selected = selected or info.get("voice_name") or info.get("voice")
        if selected is not None:
            if any(info.get(k) is not None for k in ("ref_audio", "reference_audio", "prompt_wav", "spk_emb")):
                raise ValueError("Choose either a stored voice or reference audio/speaker embedding")
            from vllm_omni.entrypoints.openai.ming3_voices import resolve_stored_voice, voice_id

            name = ip_voice_name(voice_id(selected))
            if name is not None:
                info["voice_name"] = name
                return
            store = getattr(self, "_ming3_speech_service", None)
            if store is None:
                raise ValueError("Ming3 voice storage is not initialized")
            info.update(await resolve_stored_voice(store, selected))
            return
        if "ref_audio" not in info:
            return
        sources = info["ref_audio"]
        if isinstance(sources, str):
            sources = [sources]
        if not isinstance(sources, list) or not sources or not all(isinstance(source, str) for source in sources):
            raise ValueError("ref_audio must be a base64 audio string or a nonempty list of them")
        validate_reference_audio_count(len(sources))
        config = self.model_config
        connector = MediaConnector(
            allowed_local_media_path=getattr(config, "allowed_local_media_path", "") or "",
            allowed_media_domains=getattr(config, "allowed_media_domains", None),
        )
        references = []
        for source in sources:
            waveform, sample_rate = await connector.fetch_audio_async(reference_audio_uri(source))
            references.append((validate_reference_audio(waveform, sample_rate), sample_rate))
        info.pop("ref_audio")
        info.update(pack_reference_audio(references))
        info["voice_mode"] = "reference"

    async def _attach_minicpmo45_reference_audio(
        self,
        engine_prompt: TokPrompt,
        request: ChatLikeRequest | ResponsesRequest,
    ) -> None:
        reference_key = self._chat_reference_audio_key()
        if reference_key is None:
            return

        reference_audio_source = getattr(request, "ref_audio", None)
        extra_body = getattr(request, "extra_body", None)
        model_extra = getattr(request, "model_extra", None)
        if reference_audio_source is None and isinstance(extra_body, dict):
            reference_audio_source = extra_body.get("ref_audio")
        if reference_audio_source is None and isinstance(model_extra, dict):
            nested_extra_body = model_extra.get("extra_body")
            if isinstance(nested_extra_body, dict):
                reference_audio_source = nested_extra_body.get("ref_audio")
            if reference_audio_source is None:
                reference_audio_source = model_extra.get("ref_audio")
        if reference_audio_source is None:
            return
        if not isinstance(reference_audio_source, str):
            raise ValueError("MiniCPM-o chat ref_audio must be a URI string")

        model_config = self.model_config
        media_connector = MediaConnector(
            media_io_kwargs=getattr(request, "media_io_kwargs", None),
            allowed_local_media_path=getattr(model_config, "allowed_local_media_path", "") or "",
            allowed_media_domains=getattr(model_config, "allowed_media_domains", None),
        )
        decoded = None
        if self._cuda_turn():
            from .turn_pcm import decode_pcm_reference

            decoded = decode_pcm_reference(media_connector, reference_audio_source)
        reference_waveform, reference_sample_rate = decoded or await media_connector.fetch_audio_async(
            reference_audio_source
        )
        # The renderer keeps processed Stage-0 features, not the source waveform.
        # Keep the decoded audio only on the original prompt for the downstream bridge.
        cast(dict[str, object], engine_prompt)[reference_key] = (
            reference_waveform,
            reference_sample_rate,
        )

    def _fix_audio_stream_output_kinds(
        self,
        sampling_params_list: list[Any],
        output_modalities: list[str] | tuple[str, ...] | None,
    ) -> list[Any]:
        """Keep completion-only text handoffs coherent under ``stream=true``.

        MiniCPM-o and synchronous Ming3 hand off to the Talker on completion.
        CUDA and Ascend Turn can stream text deltas while retaining that full handoff.
        """
        if not output_modalities or "audio" not in output_modalities:
            return sampling_params_list
        stage_configs = getattr(self.engine_client, "stage_configs", []) or []
        for idx, stage in enumerate(stage_configs):
            if idx >= len(sampling_params_list):
                break
            sp = sampling_params_list[idx]
            if not hasattr(sp, "output_kind"):
                continue

            model_arch, model_stage = self._stage_model_metadata(stage)
            if self._pipeline_capabilities(model_arch).completion_audio_handoff:
                if model_stage == "llm":
                    model_config = getattr(self.engine_client, "model_config", None)
                    if (
                        "text" in output_modalities
                        and getattr(model_config, "session_mode", None) == "turn"
                        and (current_omni_platform.is_npu() or current_omni_platform.is_cuda())
                    ):
                        sp.output_kind = RequestOutputKind.DELTA
                    else:
                        sp.output_kind = RequestOutputKind.FINAL_ONLY
                elif model_stage == "tts":
                    sp.output_kind = RequestOutputKind.DELTA
            elif model_arch == "BailingMoeV3AudioForConditionalGeneration" and model_stage == "thinker":
                connector = self._stage_get(stage, "connector_config")
                if not self._stage_get(connector, "async_chunk", False):
                    sp.output_kind = RequestOutputKind.FINAL_ONLY
        return sampling_params_list

    @classmethod
    def for_diffusion(
        cls,
        diffusion_engine: AsyncOmni,
        model_name: str,
        enable_force_include_usage: bool = False,
    ) -> "OmniOpenAIServingChat":
        """Create a chat serving instance for diffusion models.

        Args:
            diffusion_engine: The async diffusion engine
            model_name: Name of the model being served
            enable_force_include_usage: Always send a usage chunk on streams

        Returns:
            OmniOpenAIServingChat instance configured for diffusion mode

        Note:
            Request-level parameters (num_inference_steps, guidance_scale, seed,
            height, width, num_frames, fps, etc.) are passed per-request via the API.
        """
        instance = cls.__new__(cls)
        instance._diffusion_mode = True
        instance._diffusion_engine = diffusion_engine
        instance._diffusion_model_name = model_name
        instance._diffusion_extra_body_params = None
        instance._diffusion_extra_output_params = None
        instance.enable_force_include_usage = enable_force_include_usage
        instance.engine_client = None
        instance.has_kv_connector = False
        # Extra body/output params are resolved lazily on first use; see
        # _get_diffusion_extra_body_params / _get_diffusion_extra_output_params.
        return instance

    def _get_diffusion_extra_body_params(self) -> frozenset[str]:
        """Return model-specific extra_body params from the extra registry."""
        if self._diffusion_extra_body_params is not None:
            return self._diffusion_extra_body_params

        params: frozenset[str] = frozenset()
        try:
            try:
                od_config = resolve_diffusion_od_config(self.engine_client, self._diffusion_engine)
            except Exception:
                od_config = None
            model_class_name = getattr(od_config, "model_class_name", None) if od_config is not None else None
            if model_class_name is None:
                model_class_name = self._resolve_multistage_model_class_name(self.engine_client)
            if model_class_name:
                params = get_extra_body_params(model_class_name)
        except Exception as e:
            logger.warning("Failed to read model extra_body params: %s", e)

        self._diffusion_extra_body_params = params
        return params

    def _resolve_multistage_model_class_name(self, engine: Any) -> str | None:
        """Resolve the multistage pipeline's diffusion model class name.

        Prefers the diffusion od_config (single source of truth for the
        registry spec); falls back to the wrapper model arch declared on the
        final image-output stage so multistage wrappers without a diffusion
        od_config (e.g. the legacy generation-LLM DiT topology MammothModa2
        used before #7134) still resolve.
        """
        cached = getattr(self, "_multistage_model_class_name", None)
        if cached is not None:
            return cached

        model_class_name: str | None = None
        try:
            od_config = resolve_diffusion_od_config(self.engine_client, self._diffusion_engine)
            if od_config is not None:
                model_class_name = getattr(od_config, "model_class_name", None)
        except Exception as e:
            logger.warning("Failed to read diffusion od_config model class: %s", e)

        if model_class_name is None:
            for stage_cfg in getattr(engine, "stage_configs", None) or []:
                if not is_image_generation_stage(stage_cfg):
                    continue
                stage_engine_args = getattr(stage_cfg, "engine_args", None)
                if stage_engine_args is None and hasattr(stage_cfg, "get"):
                    try:
                        stage_engine_args = stage_cfg.get("engine_args")
                    except Exception:
                        stage_engine_args = None
                for attr in ("model_class_name", "model_arch"):
                    model_class_name = None
                    if isinstance(stage_engine_args, dict):
                        model_class_name = stage_engine_args.get(attr)
                    elif stage_engine_args is not None and hasattr(stage_engine_args, "get"):
                        try:
                            model_class_name = stage_engine_args.get(attr)
                        except Exception:
                            model_class_name = None
                    elif stage_engine_args is not None:
                        model_class_name = getattr(stage_engine_args, attr, None)
                    if model_class_name is None:
                        model_class_name = getattr(stage_cfg, attr, None)
                    if model_class_name is not None:
                        break
                if model_class_name is not None:
                    break

        if model_class_name is not None:
            self._multistage_model_class_name = model_class_name
        return model_class_name

    def _cap_ar_stage_max_tokens(
        self,
        engine: AsyncOmni,
        sampling_params_list: list[Any],
        ar_idx: int | None,
        height: int | None,
        width: int | None,
        is_i2i: bool = False,
    ) -> None:
        """Cap a multistage request's AR-stage ``max_tokens`` at the model's grid budget.

        Models whose AR stage emits a size-dependent token count (GLM-Image:
        preview + target + 1, the count the reference implementation truncates
        at) declare an ``ar_max_tokens_builder``. Calling it here matches the
        reference's truncation budget, so generation stops at the grid's token
        count instead of running to the deploy-YAML ceiling. A size-less
        request is capped at the model's default grid budget — the builder
        resolves the absent size itself. Models without a builder keep their
        configured ceiling.
        """
        if ar_idx is None or ar_idx >= len(sampling_params_list):
            return
        builder = get_ar_max_tokens_builder(self._resolve_multistage_model_class_name(engine))
        if builder is None:
            return
        sp = sampling_params_list[ar_idx]
        if hasattr(sp, "max_tokens"):
            sp.max_tokens = builder(height, width, is_i2i=is_i2i)

    def _normalize_diffusion_request_args(
        self,
        request: ChatCompletionRequest,
    ) -> tuple[dict[str, object], dict[str, Any]]:
        """Normalize extras and preserve validated common root fields."""
        root = dict(request.model_extra or {})
        nested = root.pop("extra_body", None)
        if nested is None:
            nested = getattr(request, "extra_body", None)
        explicit = request.model_fields_set
        explicit_root_args = {
            key: getattr(request, key) for key in explicit if key != "extra_body" and hasattr(request, key)
        }
        return normalize_diffusion_request_args(
            root=root,
            nested=nested,
            explicit_root_args=explicit_root_args,
            serving_root_fields=self._diffusion_serving_root_fields,
            registered_extra_fields=self._get_diffusion_extra_body_params(),
            root_field_aliases=self._diffusion_root_field_aliases,
        )

    def _get_diffusion_extra_output_params(
        self,
        output: object,
    ) -> dict[str, DiffusionMetadataValue] | None:
        """Pick model-specific extra output keys from diffusion metadata."""
        metadata: DiffusionMetadataMapping = {}
        mm_output = getattr(output, "multimodal_output", None)
        if isinstance(mm_output, dict):
            raw_metadata = mm_output.get("metadata")
            if isinstance(raw_metadata, dict):
                metadata = raw_metadata

        if self._diffusion_extra_output_params is None:
            params: frozenset[str] = frozenset()
            try:
                od_config = resolve_diffusion_od_config(self.engine_client, self._diffusion_engine)
                if od_config is not None and getattr(od_config, "model_class_name", None):
                    params = get_extra_output_params(od_config.model_class_name)
            except Exception as e:
                logger.warning("Failed to read model extra output params: %s", e)
            self._diffusion_extra_output_params = params

        if not self._diffusion_extra_output_params:
            return None
        flat_metadata: dict[str, DiffusionMetadataValue] = {}
        for section in metadata.values():
            if isinstance(section, dict):
                flat_metadata.update(section)
        out = {k: flat_metadata[k] for k in self._diffusion_extra_output_params if k in flat_metadata}
        return out or None

    @staticmethod
    def _get_diffusion_text_output(output: object) -> str:
        mm_output = getattr(output, "multimodal_output", None)
        if isinstance(mm_output, dict) and mm_output.get("text") is not None:
            return str(mm_output["text"])
        return ""

    def _get_supported_speakers(self) -> set[str]:
        """Load supported speakers from model config (cached)."""
        if self._supported_speakers is not None:
            return self._supported_speakers
        try:
            self._supported_speakers = get_supported_speakers(self.model_config)
            return self._supported_speakers
        except Exception as e:
            logger.warning("Could not load speakers from model config: %s", e)
        self._supported_speakers = set()
        return self._supported_speakers

    @staticmethod
    def _truthy_extra_body_flag(request: Any, key: str) -> bool:
        if isinstance(request, dict):
            extra_body = request
            model_extra: dict[str, Any] = {}
        else:
            extra_body = getattr(request, "extra_body", None) or {}
            model_extra = getattr(request, "model_extra", None) or {}
        value = extra_body.get(key, model_extra.get(key))
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @classmethod
    def _filter_stage_metrics_detail(cls, metrics: dict[str, Any] | None, request: Any) -> dict[str, Any] | None:
        if not metrics:
            return metrics
        if cls._truthy_extra_body_flag(request, "return_stage_metrics"):
            return metrics
        return None

    async def create_chat_completion(
        self,
        request: ChatCompletionRequest,
        raw_request: Request | None = None,
    ) -> AsyncGenerator[str, None] | ChatCompletionResponse | ErrorResponse:
        """
        Chat Completion API similar to OpenAI's API.

        See https://platform.openai.com/docs/api-reference/chat/create
        for the API specification. This API mimics the OpenAI
        Chat Completion API.

        For diffusion models, this generates images and returns them
        in a chat completion response format.
        """
        return await self._with_kv_transfer_rejection_cleanup(
            self._create_chat_completion(request, raw_request), request, raw_request
        )

    async def _create_chat_completion(
        self,
        request: ChatCompletionRequest,
        raw_request: Request | None = None,
    ) -> AsyncGenerator[str, None] | ChatCompletionResponse | ErrorResponse:
        stage_configs = getattr(self.engine_client, "stage_configs", ()) or ()
        serves_diffusion = self._diffusion_mode or any(
            get_stage_type(stage_config) == "diffusion" for stage_config in stage_configs
        )
        normalized_extra_args: dict[str, object] = {}
        diffusion_request_args: dict[str, Any] = {}
        if serves_diffusion:
            try:
                normalized_extra_args, diffusion_request_args = self._normalize_diffusion_request_args(request)
                bound_diffusion_stage_args(stage_configs, getattr(request, "sampling_params_list", None))
            except ValueError as exc:
                return self._create_error_response(str(exc), status_code=400)

        # Handle diffusion mode
        if self._diffusion_mode:
            response = await self._create_diffusion_chat_completion(
                request,
                normalized_extra_args,
                diffusion_request_args,
                raw_request,
            )
            if request.stream and isinstance(response, ChatCompletionResponse):
                return self._diffusion_chat_completion_stream_generator(request, response)
            return response

        request_timestamp = time.time()
        if raw_request is not None:
            request_timestamp = float(getattr(raw_request.state, "request_timestamp", request_timestamp))

        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            logger.error("Error with model %s", error_check_ret)
            return error_check_ret

        # If the engine is dead, raise the engine's DEAD_ERROR.
        # This is required for the streaming case, where we return a
        # success status before we actually start generating text :).
        if self.engine_client.errored:
            raise self.engine_client.dead_error

        try:
            lora_request = self._maybe_get_adapters(request, supports_default_mm_loras=True)

            model_name = self.models.model_name(lora_request)

            # A request that bypasses stage 0 is rendered with the tokenizer and
            # chat template of the stage it enters at.
            entry_stage_id = self.engine_client.resolve_entry_stage_id(self._input_modalities(request.messages))
            renderer = self.engine_client.get_stage_renderer(entry_stage_id) if entry_stage_id else self.renderer
            tokenizer = renderer.get_tokenizer()
            if tokenizer is None:
                tokenizer = await self.engine_client.get_tokenizer()

            reasoning_parser: ReasoningParser | None = None
            if self.parser_cls is not None and self.parser_cls.reasoning_parser_cls is not None:
                chat_template_kwargs = self._effective_chat_template_kwargs(request)
                reasoning_parser = self.parser_cls.reasoning_parser_cls(
                    tokenizer,
                    chat_template_kwargs=chat_template_kwargs,  # type: ignore[call-arg]
                )

            tool_parser = self.parser_cls.tool_parser_cls if self.parser_cls is not None else None

            if isinstance(tokenizer, MistralTokenizer):
                # because of issues with pydantic we need to potentially
                # re-serialize the tool_calls field of the request
                # for more info: see comment in `maybe_serialize_tool_calls`
                maybe_serialize_tool_calls(request)
                truncate_tool_call_ids(request)
                validate_request_params(request)

            # Check if tool parsing is unavailable (common condition)
            tool_parsing_unavailable = (
                tool_parser is None and not isinstance(tokenizer, MistralTokenizer) and not self.use_harmony
            )

            # Validate tool_choice when tool parsing is required but unavailable
            if tool_parsing_unavailable and request.tool_choice not in (
                None,
                "none",
            ):
                if request.tool_choice == "auto" and not self.enable_auto_tools:
                    # for hf tokenizers, "auto" tools requires
                    # --enable-auto-tool-choice and --tool-call-parser
                    return self.create_error_response(
                        '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set'
                    )
                elif request.tool_choice != "auto":
                    # "required" or named tool requires tool parser
                    return self.create_error_response(
                        f'tool_choice="{request.tool_choice}" requires --tool-call-parser to be set'
                    )

            if request.tools is None or (request.tool_choice == "none" and self.exclude_tools_when_tool_choice_none):
                tool_dicts = None
            else:
                tool_dicts = [tool.model_dump() for tool in request.tools]

            if not self.use_harmony:
                error_check_ret = self.online_renderer.validate_chat_template(
                    request_chat_template=request.chat_template,
                    chat_template_kwargs=request.chat_template_kwargs,
                )
                if error_check_ret is not None:
                    return error_check_ret

                # Effective kwargs fold request.chat_template_kwargs, reasoning_effort,
                # and server defaults — mirrors OpenAIServingChat._effective_chat_template_kwargs.
                merged_template_kwargs = self._effective_chat_template_kwargs(request)
                conversation, engine_prompts = await self._preprocess_chat(
                    request,
                    request.messages,
                    default_template=request.chat_template or self.chat_template,
                    default_template_content_format=self.chat_template_content_format,
                    default_template_kwargs=merged_template_kwargs,
                    tool_dicts=tool_dicts,
                    tool_parser=tool_parser,
                    # OMNI: Additional parameters
                    renderer=renderer,
                    add_generation_prompt=request.add_generation_prompt,
                    continue_final_message=request.continue_final_message,
                    documents=getattr(request, "documents", None),
                    add_special_tokens=request.add_special_tokens,
                    entry_stage_id=entry_stage_id,
                )
            else:
                should_include_tools = tool_dicts is not None
                conversation, engine_prompts = self.online_renderer._make_request_with_harmony(
                    request, should_include_tools
                )

        except (ValueError, TypeError, RuntimeError, jinja2.TemplateError) as e:
            logger.exception("Error in preprocessing prompt inputs")
            message = str(e)
            if e.__cause__ is not None:
                message = f"{message} {e.__cause__}"
            return self.create_error_response(message)

        request_id = f"chatcmpl-{self._base_request_id(raw_request, request.request_id)}"

        request_metadata = RequestResponseMetadata(request_id=request_id)
        if raw_request:
            raw_request.state.request_metadata = request_metadata

        # Some models will return a list like ["text", None, "audio"], better
        # to strip None in the list
        engine_output_modalities = [x for x in self.engine_client.output_modalities if x is not None]
        output_modalities = getattr(request, "modalities", engine_output_modalities)
        request.modalities = output_modalities if output_modalities is not None else engine_output_modalities

        if not isinstance(request.modalities, list) or not all(isinstance(m, str) for m in request.modalities):
            return self.create_error_response("'modalities' must be a list of strings.")
        allowed_modalities = set(engine_output_modalities)
        if is_single_stage_diffusion(self.engine_client):
            allowed_modalities.add("text")
        unsupported = set(request.modalities) - allowed_modalities
        if unsupported:
            return self.create_error_response(
                f"Unsupported output modalities {', '.join(sorted(unsupported))} for this model. "
                f"Supported modalities: {', '.join(sorted(allowed_modalities))}",
            )

        if request.modalities and "audio" in request.modalities:
            audio_format_check = self._resolve_audio_format(request)
            if isinstance(audio_format_check, ErrorResponse):
                return audio_format_check

        num_inference_steps = None
        extra_body = diffusion_request_args
        # Omni multistage image generation: Stage-0 (AR) should receive a clean
        # text prompt (and optional conditioning image/size) so the model's own
        # processor can construct the correct inputs.
        # If we pass pre-tokenized chat-template ids, GLM-Image can become
        # effectively unconditioned and produce nonsense images.
        if request.modalities and ("image" in request.modalities):
            try:
                extracted_prompt, reference_images = self._extract_diffusion_prompt_and_images_from_messages(
                    request.messages
                )
                if not extracted_prompt:
                    return self.create_error_response("No text prompt found in messages")

                height, width = self._resolve_height_width_from_extra_body(extra_body)

                num_inference_steps = extra_body.get("num_inference_steps")

                negative_prompt = extra_body.get("negative_prompt")
                engine_prompt_image: dict[str, Any] | None = None
                if reference_images:
                    # Best-effort decode first reference image for i2i.
                    try:
                        img_bytes = base64.b64decode(reference_images[0])
                        img = open_image(BytesIO(img_bytes))
                        engine_prompt_image = {"img2img": img}
                    except Exception:
                        engine_prompt_image = None

                # Override the prompts produced by chat-template preprocessing.
                is_img2img = engine_prompt_image is not None
                tprompt: OmniTextPrompt = OmniTextPrompt(prompt=extracted_prompt)
                if is_img2img:
                    tprompt["modalities"] = ["img2img"]
                else:
                    tprompt["modalities"] = ["image"]
                if negative_prompt is not None:
                    tprompt["negative_prompt"] = negative_prompt
                # Always attach mm_processor_kwargs (possibly empty) so
                # OmniRenderer routes through the
                # multimodal processor path. Without it, the preprocessor
                # falls back to plain _tokenize_prompt and AR-based image-gen
                # models like GLM-Image never see their image-generation
                # scaffold.
                mm_processor_kwargs: dict[str, Any] = {}
                if height is not None:
                    mm_processor_kwargs["target_h"] = height
                if width is not None:
                    mm_processor_kwargs["target_w"] = width
                # Pass output modalities so model-specific MM processors can
                # detect image-generation requests and apply their own prompt
                # rewrites (e.g. query-token expansion, placeholder injection).
                mm_processor_kwargs["modalities"] = ["img2img"] if is_img2img else ["image"]
                image_seed = extra_body.get("seed")
                if image_seed is None:
                    image_seed = getattr(request, "seed", None)
                if is_img2img and image_seed is not None:
                    mm_processor_kwargs["vae_generator_seed"] = image_seed
                tprompt["mm_processor_kwargs"] = mm_processor_kwargs
                if engine_prompt_image is not None:
                    tprompt["multi_modal_data"] = engine_prompt_image
                    # Provide multi_modal_uuids so that newer vLLM versions
                    # can validate multi_modal_data / multi_modal_uuids
                    # consistency.  After the multimodal processor consumes
                    # the image data, the uuids remain as a stable reference.
                    tprompt["multi_modal_uuids"] = {
                        k: [f"{request_id}-{k}-{i}" for i in range(len(v))]
                        if isinstance(v, list)
                        else [f"{request_id}-{k}-0"]
                        for k, v in engine_prompt_image.items()
                    }

                engine_prompts = [tprompt]
                # Store height/width for applying to diffusion stage sampling params later
                _image_gen_height = height
                _image_gen_width = width
                _image_gen_is_i2i = is_img2img
            except Exception as e:
                logger.warning("Failed to build image-generation prompt for omni multistage: %s", e)
                _image_gen_height = None
                _image_gen_width = None
                _image_gen_is_i2i = False
        elif request.modalities and ("text" in request.modalities) and is_single_stage_diffusion(self.engine_client):
            # Single-stage diffusion text output (img2text / text2text).
            # Build a diffusion-style prompt with modalities=["text"] so the
            # pipeline routes to its text generation path.
            try:
                extracted_prompt, reference_images = self._extract_diffusion_prompt_and_images_from_messages(
                    request.messages
                )
                if not extracted_prompt:
                    return self.create_error_response("No text prompt found in messages")

                text_prompt: OmniTextPrompt = OmniTextPrompt(prompt=extracted_prompt, modalities=["text"])

                if reference_images:
                    try:
                        img_bytes = base64.b64decode(reference_images[0])
                        img = open_image(BytesIO(img_bytes))
                        text_prompt["multi_modal_data"] = {"image": img}
                        text_prompt["multi_modal_uuids"] = {"image": [f"{request_id}-image-0"]}
                    except Exception:
                        pass

                engine_prompts = [text_prompt]
            except Exception as e:
                logger.warning("Failed to build text-output prompt for single-stage diffusion: %s", e)
            _image_gen_height = None
            _image_gen_width = None
            _image_gen_is_i2i = False
        else:
            _image_gen_height = None
            _image_gen_width = None
            _image_gen_is_i2i = False

        # Schedule the request and get the result generator.
        generators: list[AsyncGenerator[RequestOutput, None]] = []
        mm_token_counts: dict[str, int] | None = None
        try:
            for i, engine_prompt in enumerate(engine_prompts):
                if self.enable_prompt_tokens_details:
                    mm_token_counts = _get_mm_token_counts(engine_prompt)
                if hasattr(request, "sampling_params_list"):
                    sampling_params_list = to_sampling_params_list(
                        self.engine_client,
                        request.sampling_params_list,
                        request_overrides=self._request_sampling_overrides(request),
                    )
                else:
                    # Use standard OpenAI API parameters for comprehension stage
                    sampling_params_list = self._build_sampling_params_list_from_request(request)

                # If this is a streaming (output) request, coerce cumulative outputs
                # to delta to ensure emitted outputs are correctly drained. Otherwise
                # convert cumulative to Final Only to ensure the output is correct.
                sampling_params_list = coerce_param_message_types(sampling_params_list, request.stream)
                if request.stream:
                    sampling_params_list = self._fix_audio_stream_output_kinds(
                        sampling_params_list,
                        request.modalities,
                    )

                # The AR stage index does not depend on the request size;
                # only the extra_args write below does. Size-less multistage
                # requests still cap their AR budget — the registered
                # builder resolves the absent size to the model's default
                # grid. Single-stage engines have no AR stage to cap.
                # Multi-stage pipelines that mark no comprehension stage get
                # None, which the AR cap treats as a no-op.
                comprehension_idx = (
                    None
                    if is_single_stage_diffusion(self.engine_client)
                    else self._find_comprehension_stage_index(self.engine_client.stage_configs)
                )
                self._apply_text_chat_ar_task_mode(sampling_params_list, request)
                # Apply user-specified overrides to diffusion stage(s) for image generation
                for idx, sp in enumerate(sampling_params_list):
                    has_image_size = _image_gen_height is not None and _image_gen_width is not None
                    if idx == comprehension_idx and has_image_size:
                        extra_args = dict(getattr(sp, "extra_args", {}) or {})
                        extra_args["target_h"] = int(_image_gen_height)
                        extra_args["target_w"] = int(_image_gen_width)
                        sp.extra_args = extra_args
                    if hasattr(sp, "height") and _image_gen_height is not None:
                        sp.height = _image_gen_height
                    if hasattr(sp, "width") and _image_gen_width is not None:
                        sp.width = _image_gen_width
                    if hasattr(sp, "num_inference_steps") and num_inference_steps is not None:
                        sp.num_inference_steps = num_inference_steps
                    if isinstance(sp, OmniDiffusionSamplingParams):
                        has_stage_seed = idx < len(getattr(request, "sampling_params_list", ())) and sp.seed is not None
                        self._set_if_supported(
                            sp,
                            quality=extra_body.get("quality"),
                            seed=None if has_stage_seed else extra_body.get("seed"),
                        )
                        apply_normalized_diffusion_request_extra_args(sp, normalized_extra_args)
                    else:
                        apply_declared_extra_args(
                            sp,
                            self._get_diffusion_extra_body_params(),
                            extra_body,
                        )

                # GLM-Image-style AR stages stop at the grid's exact token
                # budget instead of running every request to the deploy-YAML
                # max_tokens ceiling (see _cap_ar_stage_max_tokens).
                self._cap_ar_stage_max_tokens(
                    self.engine_client,
                    sampling_params_list,
                    comprehension_idx,
                    _image_gen_height,
                    _image_gen_width,
                    is_i2i=_image_gen_is_i2i,
                )

                self._log_inputs(
                    request_id,
                    engine_prompt,
                    params_list=sampling_params_list,
                    lora_request=lora_request,
                )

                generator = self.engine_client.generate(
                    prompt=engine_prompt,
                    request_id=request_id,
                    sampling_params_list=sampling_params_list,
                    output_modalities=output_modalities,
                    arrival_time=request_timestamp,
                    lora_request=lora_request,
                    entry_stage_id=entry_stage_id,
                    watermarking=request.watermarking,
                )

                generators.append(generator)
        except ValueError as e:
            return self.create_error_response(e)

        assert len(generators) == 1
        (result_generator,) = generators

        # Streaming response
        if request.stream:
            return self.chat_completion_stream_generator(
                request,
                result_generator,
                request_id,
                model_name,
                conversation,
                tokenizer,
                request_metadata,
                reasoning_parser,
                mm_token_counts=mm_token_counts,
                raw_request=raw_request,
            )

        try:
            return await self.chat_completion_full_generator(
                request,
                result_generator,
                request_id,
                model_name,
                conversation,
                tokenizer,
                request_metadata,
                reasoning_parser,
                mm_token_counts=mm_token_counts,
            )
        except ValueError as e:
            return self.create_error_response(e)
        except GenerationError as e:
            logger.exception("Chat completion failed: %s", e)
            return self.create_error_response(e)

    async def _preprocess_chat(
        self,
        request: ChatLikeRequest | ResponsesRequest,
        messages: list[ChatCompletionMessageParam],
        default_template: str | None,
        default_template_content_format: ChatTemplateContentFormatOption,
        default_template_kwargs: dict[str, Any] | None = None,
        tool_dicts: list[dict[str, Any]] | None = None,
        tool_parser: Callable[[TokenizerLike], ToolParser] | None = None,
        # OMNI: Additional parameters for backward compatibility
        renderer: BaseRenderer | None = None,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        documents: list[dict[str, str]] | None = None,
        add_special_tokens: bool = False,
        skip_mm_cache: bool = False,
        entry_stage_id: int = 0,
    ) -> tuple[list[ConversationMessage], list[TokPrompt]]:
        if renderer is None:
            renderer = self.renderer

        # Keep OMNI compatibility args wired while delegating rendering
        # to the upstream async renderer pipeline.
        resolved_template_kwargs = merge_kwargs(
            default_template_kwargs,
            dict(
                tools=tool_dicts,
                documents=documents,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
                add_special_tokens=add_special_tokens,
                tokenize=isinstance(renderer.tokenizer, MistralTokenizer),
            ),
        )
        tok_params = request.build_tok_params(self.model_config)
        mm_config = self.model_config.multimodal_config
        # Upstream moved the startup defaults (chat template, content format,
        # default template kwargs, reasoning effort) into
        # ``BaseRenderer.resolve_chat_params``; ``build_chat_params()`` no
        # longer takes them. ``default_template`` /
        # ``default_template_content_format`` stay authoritative for omni's
        # own callers, which already resolved them from the renderer config.
        chat_params = renderer.resolve_chat_params(
            request.build_chat_params(),
            template_kwargs=resolved_template_kwargs,
            mm_processor_kwargs=getattr(request, "mm_processor_kwargs", None),
        )
        if chat_params.chat_template is None:
            chat_params = replace(chat_params, chat_template=default_template)
        if chat_params.chat_template_content_format == "auto":
            chat_params = replace(chat_params, chat_template_content_format=default_template_content_format)
        chat_params = chat_params.with_defaults(
            None,
            default_media_io_kwargs=(mm_config.media_io_kwargs if mm_config else None),
        )
        # HF templates such as MiMo-Audio's use output modalities to select
        # model task tokens. Apply this server-owned value after request-level
        # chat_template_kwargs so clients cannot select a task that disagrees
        # with the public request. Mistral's renderer does not accept arbitrary
        # template variables.
        if not isinstance(renderer.tokenizer, MistralTokenizer):
            chat_params = replace(
                chat_params,
                chat_template_kwargs={
                    **chat_params.chat_template_kwargs,
                    "vllm_omni_output_modalities": getattr(request, "modalities", None),
                },
            )

        deferred_multi_modal_data: dict[str, Any] | None = None
        if entry_stage_id == 0 and self._needs_multistage_multimodal_split():
            messages, deferred_multi_modal_data = await self._prepare_multistage_multimodal_inputs(
                messages,
                request,
            )

        render_kwargs: dict[str, Any] = dict(
            prompt_extras={
                k: v for k in ("mm_processor_kwargs", "cache_salt") if (v := getattr(request, k, None)) is not None
            },
            skip_mm_cache=skip_mm_cache,
        )

        connector = getattr(self.model_config, "stage_connector_config", None) or {}
        inline = (connector.get("extra") or {}).get("inline_short_text")
        options = getattr(request, "chat_template_kwargs", None)
        if entry_stage_id:
            (conversation,), (engine_prompt,) = await self._render_chat_deferred(
                renderer, [messages], chat_params, tok_params, **render_kwargs
            )
        elif (
            not tool_dicts
            and not documents
            and not deferred_multi_modal_data
            and not getattr(request, "chat_template", None)
            and _is_short_text_chat(messages)
            and (
                (not options and inline is True)
                or (
                    options
                    and inline is not False
                    and options.get("use_tts_template") is True
                    and options.keys() <= {"use_tts_template", "enable_thinking"}
                    and isinstance(options.get("enable_thinking", False), bool)
                    and self._cuda_turn()
                    and self._inline_tts_template
                )
            )
        ):
            logger.info_once("Using inline short text rendering")
            guard: AbstractAsyncContextManager[object]
            if options:
                guard = self._turn_render_slots
            else:
                guard = nullcontext()
            async with guard:
                if options:
                    await asyncio.sleep(0)
                (conversation,), (engine_prompt,) = renderer.render_chat(
                    [messages], chat_params, tok_params, **render_kwargs
                )
        else:
            (conversation,), (engine_prompt,) = await renderer.render_chat_async(
                [messages], chat_params, tok_params, **render_kwargs
            )

        tokenizer = renderer.get_tokenizer()

        # tool parsing is done only if a tool_parser has been set and if
        # tool_choice is not "none" (if tool_choice is "none" but a tool_parser
        # is set, we want to prevent parsing a tool_call hallucinated by the LLM
        should_parse_tools = tool_parser is not None and (
            hasattr(request, "tool_choice") and request.tool_choice != "none"
        )

        if should_parse_tools:
            if not isinstance(request, ChatCompletionRequest):
                msg = "Tool usage is only supported for Chat Completions API"
                raise NotImplementedError(msg)

            request = tool_parser(tokenizer).adjust_request(  # type: ignore
                request=request
            )

        # Preserve a clean text prompt for downstream stages (e.g., GLM-Image diffusion).
        # For image generation, we want the raw user caption instead of a rendered template.
        # But for multimodal comprehension (img2text), we MUST keep the rendered prompt
        # containing image tokens.
        req_modalities = getattr(request, "modalities", [])
        if req_modalities and ("image" in req_modalities):
            extracted_prompt, _ = self._extract_diffusion_prompt_and_images_from_messages(messages)
            if extracted_prompt:
                engine_prompt["prompt"] = extracted_prompt

        mm_processor_kwargs = getattr(request, "mm_processor_kwargs", None)
        if mm_processor_kwargs is not None:
            engine_prompt["mm_processor_kwargs"] = mm_processor_kwargs

        if hasattr(request, "cache_salt") and request.cache_salt is not None:
            engine_prompt["cache_salt"] = request.cache_salt

        additional_information = getattr(request, "additional_information", None)
        if isinstance(additional_information, dict):
            prompt_additional_information = self._ensure_prompt_additional_information(engine_prompt)
            prompt_additional_information.update(additional_information)

        if deferred_multi_modal_data:
            prompt_additional_information = self._ensure_prompt_additional_information(engine_prompt)
            prompt_additional_information["deferred_multi_modal_data"] = deferred_multi_modal_data

        await self._attach_minicpmo45_reference_audio(engine_prompt, request)
        await self._attach_ming3_reference_audio(engine_prompt, request)

        speaker = getattr(request, "voice", None) or getattr(request, "speaker", None)
        normalized = validate_requested_speaker(speaker, self._get_supported_speakers())
        if normalized is not None:
            set_prompt_speaker(engine_prompt, normalized)

        language = getattr(request, "language", None)
        if language is not None and isinstance(language, str) and language.strip():
            prompt_additional_information = self._ensure_prompt_additional_information(engine_prompt)
            prompt_additional_information["language"] = [language.strip()]

        # Style instruction — used by Ming-flash-omni instruct TTS path
        # (ming_task="instruct").  For the omni speech path the thinker2talker
        # bridge drops this field to match upstream omni_audio_generation
        # which hardcodes instruction=None.
        instructions = getattr(request, "instructions", None)
        if instructions is not None and isinstance(instructions, str) and instructions.strip():
            prompt_additional_information = self._ensure_prompt_additional_information(engine_prompt)
            prompt_additional_information["instruction"] = instructions.strip()

        return conversation, [engine_prompt]

    @staticmethod
    def _ensure_prompt_additional_information(engine_prompt: dict[str, Any]) -> dict[str, Any]:
        additional_information = engine_prompt.get("additional_information")
        if not isinstance(additional_information, dict):
            additional_information = {}
            engine_prompt["additional_information"] = additional_information
        return additional_information

    def _input_modalities(self, messages: list[ChatCompletionMessageParam]) -> set[str]:
        """Return the modalities of the media parts in ``messages``."""
        return {
            modality
            for message in messages
            if isinstance(message, dict) and isinstance(message.get("content"), list)
            for part in message["content"]
            if (modality := self._deferred_multimodal_part(part, {"audio", "image", "video"})[0])
        }

    @staticmethod
    async def _render_chat_deferred(
        renderer: BaseRenderer,
        conversations: Sequence[list[ChatCompletionMessageParam]],
        chat_params: ChatParams,
        tok_params: TokenizeParams,
        *,
        prompt_extras: dict[str, Any],
        skip_mm_cache: bool = False,
    ) -> tuple[list[list[ConversationMessage]], list[TokPrompt]]:
        """Upstream ``render_chat_async`` minus ``process_for_engine_async`` (the only step
        ``skip_mm_cache`` affects): a bypassing request keeps its media raw for the orchestrator
        (``_build_entry_stage_request``), which processes it with the same prompt extras."""
        rendered = await asyncio.gather(*(renderer.render_messages_async(c, chat_params) for c in conversations))
        tok_prompts = await renderer.tokenize_prompts_async([prompt for _, prompt in rendered], tok_params)
        prompt_extras = {**prompt_extras, "media_io_kwargs": chat_params.media_io_kwargs or {}}
        for tok_prompt in tok_prompts:
            tok_prompt.update(prompt_extras)
        return [conversation for conversation, _ in rendered], tok_prompts

    def _needs_multistage_multimodal_split(self) -> bool:
        return bool(self._deferred_multimodal_modalities())

    def _deferred_multimodal_modalities(self) -> set[str]:
        stage_configs = list(getattr(self.engine_client, "stage_configs", []) or [])
        if len(stage_configs) < 2:
            return set()

        first_stage_modalities = self._stage_input_modalities(stage_configs[0])
        if not first_stage_modalities:
            return set()

        downstream_modalities: set[str] = set()
        for stage in stage_configs[1:]:
            downstream_modalities.update(self._stage_input_modalities(stage))
        return downstream_modalities - first_stage_modalities

    @staticmethod
    def _stage_input_modalities(stage: Any) -> set[str]:
        engine_args = getattr(stage, "engine_args", None)
        explicit = (
            getattr(stage, "input_modalities", None)
            or getattr(stage, "modalities", None)
            or getattr(engine_args, "input_modalities", None)
            or getattr(engine_args, "modalities", None)
        )
        if explicit:
            return {str(modality) for modality in as_list(explicit)}

        model_stage = str(getattr(engine_args, "model_stage", None) or getattr(stage, "model_stage", "")).lower()
        if model_stage in {"asr", "stt"} or model_stage.endswith("_asr"):
            return {"audio"}
        if any(name in model_stage for name in ("vision", "vl", "aura")):
            return {"image", "video"}
        if any(name in model_stage for name in ("tts", "talker", "code2wav")):
            return set()

        if getattr(stage, "requires_multimodal_data", False):
            return {"audio", "image", "video"}
        return set()

    async def _prepare_multistage_multimodal_inputs(
        self,
        messages: list[ChatCompletionMessageParam],
        request: ChatLikeRequest | ResponsesRequest,
    ) -> tuple[list[ChatCompletionMessageParam], dict[str, Any] | None]:
        """Hide modalities unsupported by stage 0 and stash them for downstream stages."""
        deferred_modalities = self._deferred_multimodal_modalities()
        deferred_parts: dict[str, list[Any]] = {modality: [] for modality in deferred_modalities}
        stripped_messages: list[ChatCompletionMessageParam] = []

        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                stripped_messages.append(message)
                continue

            stripped_content: list[Any] = []
            changed = False
            for part in content:
                modality, payload = self._deferred_multimodal_part(part, deferred_modalities)
                if modality is not None:
                    if payload is not None:
                        deferred_parts.setdefault(modality, []).append(payload)
                    changed = True
                    continue
                stripped_content.append(part)

            if changed:
                stripped_message = dict(message)
                stripped_message["content"] = stripped_content
                stripped_messages.append(cast(ChatCompletionMessageParam, stripped_message))
            else:
                stripped_messages.append(message)

        deferred_parts = {modality: parts for modality, parts in deferred_parts.items() if parts}
        if not deferred_parts:
            return messages, None

        media_connector = MediaConnector(
            media_io_kwargs=getattr(request, "media_io_kwargs", None),
            allowed_local_media_path=getattr(self.model_config, "allowed_local_media_path", "") or "",
            allowed_media_domains=getattr(self.model_config, "allowed_media_domains", None),
        )
        multi_modal_data: dict[str, Any] = {}
        for modality, parts in deferred_parts.items():
            multi_modal_data[modality] = await self._materialize_deferred_multimodal_parts(
                media_connector,
                modality,
                parts,
            )
        return stripped_messages, multi_modal_data

    @staticmethod
    def _deferred_multimodal_part(part: Any, deferred_modalities: set[str]) -> tuple[str | None, Any | None]:
        if not isinstance(part, dict):
            return None, None
        part_type = part.get("type")
        if part_type in {"video_url", "video"} and "video" in deferred_modalities:
            video = part.get("video_url", part.get("video"))
            if isinstance(video, dict):
                video = video.get("url")
            return "video", video
        if part_type in {"image_url", "image_pil", "image"} and "image" in deferred_modalities:
            image = part.get("image_pil", part.get("image_url", part.get("image")))
            if isinstance(image, dict):
                image = image.get("url")
            return "image", image
        if part_type in {"audio_url", "input_audio", "audio"} and "audio" in deferred_modalities:
            audio = part.get("audio_url", part.get("input_audio", part.get("audio")))
            if isinstance(audio, dict):
                audio = audio.get("url") or audio.get("data")
            return "audio", audio
        return None, None

    @staticmethod
    async def _materialize_deferred_multimodal_parts(
        media_connector: MediaConnector,
        modality: str,
        parts: list[Any],
    ) -> list[Any]:
        if modality == "video":
            return list(await asyncio.gather(*(media_connector.fetch_video_async(part) for part in parts)))
        if modality == "image":
            fetch_image = getattr(media_connector, "fetch_image_async", None)
            if fetch_image is None:
                return parts
            return list(
                await asyncio.gather(
                    *(fetch_image(part) if isinstance(part, str) else _identity_async(part) for part in parts)
                )
            )
        if modality == "audio":
            fetch_audio = getattr(media_connector, "fetch_audio_async", None)
            if fetch_audio is None:
                return parts
            return list(
                await asyncio.gather(
                    *(fetch_audio(part) if isinstance(part, str) else _identity_async(part) for part in parts)
                )
            )
        return parts

    async def _inject_audio_from_video_urls(
        self,
        messages: list[ChatCompletionMessageParam],
    ) -> list[ChatCompletionMessageParam]:
        """Pre-extract audio from video URLs and inject as audio_url content items.

        When use_audio_in_video=True, the qwen2_5_omni_thinker multimodal
        processor requires that the number of audio items equals the number of
        video items (it subtracts mm_counts["video"] from mm_counts["audio"]).
        The client only sends video_url items; this method adds the matching
        audio_url items on the server side before the renderer processes them.
        """
        import io

        from vllm_omni.entrypoints.chat_utils import extract_audio_from_video_async

        new_messages: list[ChatCompletionMessageParam] = []
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            if not isinstance(content, list):
                new_messages.append(msg)
                continue

            video_urls = [
                part.get("video_url", {}).get("url")
                for part in content
                if isinstance(part, dict) and part.get("type") == "video_url" and part.get("video_url", {}).get("url")
            ]

            if not video_urls:
                new_messages.append(msg)
                continue

            audios = await asyncio.gather(*(extract_audio_from_video_async(u) for u in video_urls))

            audio_items: list[dict] = []
            for audio_array, sample_rate in audios:
                buf = io.BytesIO()
                if soundfile is not None:
                    soundfile.write(buf, audio_array, samplerate=int(sample_rate), format="WAV")
                else:
                    import struct

                    import numpy as np

                    audio_np = np.asarray(audio_array, dtype=np.float32)
                    sr = int(sample_rate)
                    num_channels = 1
                    bits_per_sample = 32
                    num_frames = len(audio_np)
                    data_size = num_frames * num_channels * (bits_per_sample // 8)
                    # Write minimal RIFF/WAV header
                    buf.write(b"RIFF")
                    buf.write(struct.pack("<I", 36 + data_size))
                    buf.write(b"WAVE")
                    buf.write(b"fmt ")
                    buf.write(
                        struct.pack(
                            "<IHHIIHH",
                            16,
                            3,
                            num_channels,
                            sr,
                            sr * num_channels * (bits_per_sample // 8),
                            num_channels * (bits_per_sample // 8),
                            bits_per_sample,
                        )
                    )
                    buf.write(b"data")
                    buf.write(struct.pack("<I", data_size))
                    buf.write(audio_np.tobytes())

                audio_b64 = base64.b64encode(buf.getvalue()).decode()
                audio_items.append(
                    {
                        "type": "audio_url",
                        "audio_url": {"url": f"data:audio/wav;base64,{audio_b64}"},
                    }
                )

            new_content = list(content) + audio_items
            if isinstance(msg, dict):
                new_msg = {**msg, "content": new_content}
            else:
                new_msg = msg.model_copy(update={"content": new_content})
            new_messages.append(new_msg)

        return new_messages

    @staticmethod
    def _find_comprehension_stage_index(stage_configs: Sequence[Any]) -> int | None:
        """Return the first ``is_comprehension`` stage index, or None if no stage is marked."""
        for idx, stage in enumerate(stage_configs):
            is_comprehension = (
                stage.get("is_comprehension", False)
                if isinstance(stage, Mapping)
                else getattr(stage, "is_comprehension", False)
            )
            if is_comprehension:
                return idx
        return None

    def _get_comprehension_stage_index(self) -> int:
        idx = self._find_comprehension_stage_index(self.engine_client.stage_configs)
        if idx is None:
            raise ValueError("No comprehension stage (is_comprehension=True) found in stage configs")
        return idx

    # OpenAI API standard sampling parameters that can be safely overridden.
    # These are the most commonly used parameters with compatible types
    # between ChatCompletionRequest and SamplingParams.
    # Users who need more control can use sampling_params_list in extra_body.
    _OPENAI_SAMPLING_FIELDS: set[str] = {
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "min_tokens",
        "seed",
        "ignore_eos",
        "stop",
        "stop_token_ids",
        "frequency_penalty",
        "presence_penalty",
        "n",
    }

    def _request_sampling_overrides(self, request: ChatCompletionRequest) -> dict[str, Any]:
        """Select explicit request values without introducing protocol defaults."""
        overrides: dict[str, Any] = {}

        # Only apply fields explicitly provided by user, not protocol defaults.
        explicit_fields = request.model_fields_set

        for field_name in self._OPENAI_SAMPLING_FIELDS:
            if field_name not in explicit_fields:
                continue

            value = getattr(request, field_name, None)
            if (value is not None and not isinstance(value, list)) or (isinstance(value, list) and len(value) > 0):
                overrides[field_name] = value

        if "max_completion_tokens" in explicit_fields and request.max_completion_tokens is not None:
            overrides["max_tokens"] = request.max_completion_tokens

        if "skip_special_tokens" in explicit_fields and request.skip_special_tokens is not None:
            overrides["skip_special_tokens"] = request.skip_special_tokens

        # The chat API uses a boolean; SamplingParams uses None (off) or an
        # integer (0 still requests the sampled token's log probability).
        if "logprobs" in explicit_fields:
            selected_ids = request.logprob_token_ids if request.logprobs else None
            overrides["logprob_token_ids"] = selected_ids or None
            overrides["logprobs"] = (request.top_logprobs or 0) if request.logprobs and not selected_ids else None
        if "prompt_logprobs" in explicit_fields:
            overrides["prompt_logprobs"] = request.prompt_logprobs

        if {"structured_outputs", "response_format"} & explicit_fields:
            extract_so = getattr(request, "extract_structured_outputs", None)
            structured_outputs = extract_so() if callable(extract_so) else getattr(request, "structured_outputs", None)
            if structured_outputs is not None:
                overrides["structured_outputs"] = structured_outputs

        return overrides

    @staticmethod
    def _set_if_supported(obj: Any, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if value is not None and hasattr(obj, key):
                setattr(obj, key, value)

    def _should_check_for_unstreamed_tool_arg_tokens(
        self,
        delta_message: Any,
        output: Any,
    ) -> bool:
        """Check whether the streaming generator should flush unstreamed
        tool-arg tokens at finish-time.

        This method was moved from OpenAIServingChat to the tool-parser layer
        by upstream commit 9affc17a05.  Omni's independently-maintained
        ``chat_completion_stream_generator`` still calls it, so we keep a
        local copy with the pre-9affc17a05 semantics.
        """
        return (
            output.finish_reason is not None
            and (self.enable_auto_tools or not self._tool_parser_supports_required_and_named())
            and self.parser_cls is not None
            and self.parser_cls.tool_parser_cls is not None
            and delta_message is not None
            and delta_message.tool_calls
        )

    @staticmethod
    def _apply_text_chat_ar_task_mode(
        sampling_params_list: list[Any],
        request: ChatCompletionRequest,
    ) -> None:
        """Mark AR stages of a text-only chat request as per-request comprehension.

        A generation deployment (e.g. HunyuanImage3 AR+DiT with
        ``engine_output_type="latent"``) also serves plain chat completions
        whose answer is text (I2T/T2T). Without a per-request marker the AR
        model sampler applies its image-generation stage transitions to those
        requests and leaks DiT scaffold tokens (``<recaption>``/``<answer>``/
        ``<boi>``/``<img_size_*>``/``<cfg>``) into the text answer (#6088).

        Sets ``extra_args["ar_task_mode"] = "comprehension"`` on every plain
        ``SamplingParams`` stage when the request output is text-only. Does
        nothing for image/audio/video-output requests, never overrides an
        explicit caller-provided ``ar_task_mode``, and models that don't opt
        into reading extra_args are unaffected.
        """
        if set(getattr(request, "modalities", None) or []) - {"text"}:
            return
        for sp in sampling_params_list:
            if isinstance(sp, SamplingParams) and not isinstance(sp, OmniDiffusionSamplingParams):
                extra_args = dict(getattr(sp, "extra_args", None) or {})
                extra_args.setdefault("ar_task_mode", "comprehension")
                sp.extra_args = extra_args

    def _build_sampling_params_list_from_request(
        self,
        request: ChatCompletionRequest,
    ) -> list[SamplingParams]:
        """Build sampling_params_list using standard OpenAI API parameters.

        For the comprehension stage, starts with YAML defaults and overrides with
        user-provided request values. For other stages, uses cloned YAML defaults.

        This approach ensures all YAML defaults (including seed, detokenize, etc.)
        are preserved while allowing users to override specific parameters.

        Args:
            request: The chat completion request containing OpenAI API parameters.

        Returns:
            List of SamplingParams, one for each stage.
        """
        default_params_list = self.engine_client.default_sampling_params_list
        # Without a comprehension stage every stage keeps its YAML defaults.
        comprehension_idx = self._find_comprehension_stage_index(self.engine_client.stage_configs)

        sampling_params_list = []
        for idx, default_params in enumerate(default_params_list):
            if idx == comprehension_idx:
                params = merge_llm_sampling_params(
                    default_params, self.engine_client.stage_configs[idx], {}, self._request_sampling_overrides(request)
                )
                sampling_params_list.append(params)
            else:
                # For other stages, clone default params
                sampling_params_list.append(
                    SamplingParams(**default_params) if isinstance(default_params, dict) else default_params.clone()
                )

        return sampling_params_list

    def _log_inputs(
        self,
        request_id: str,
        inputs: PromptType | TokPrompt,
        params_list: list[SamplingParams] | None,
        lora_request: LoRARequest | None,
    ) -> None:
        if self.request_logger is None:
            return
        components = self._extract_prompt_components(inputs)
        self.request_logger.log_inputs(
            request_id,
            components.text,
            components.token_ids,
            components.embeds,
            params=params_list,
            lora_request=lora_request,
        )

    def _make_choice_reasoning_parsers(
        self,
        reasoning_parser: ReasoningParser | None,
        num_choices: int,
        tokenizer: AnyTokenizer,
        request: ChatCompletionRequest,
    ) -> list[ReasoningParser | None]:
        if reasoning_parser is None or num_choices == 1:
            return [reasoning_parser] * num_choices

        parser_cls = self.parser_cls.reasoning_parser_cls if self.parser_cls is not None else None
        if parser_cls is not None and isinstance(reasoning_parser, parser_cls):
            kwargs = self._effective_chat_template_kwargs(request)
            return [
                reasoning_parser,
                *(parser_cls(tokenizer, chat_template_kwargs=kwargs) for _ in range(1, num_choices)),
            ]
        return [reasoning_parser, *(copy.deepcopy(reasoning_parser) for _ in range(1, num_choices))]

    async def chat_completion_stream_generator(
        self,
        request: ChatCompletionRequest,
        result_generator: AsyncIterator[RequestOutput],
        request_id: str,
        model_name: str,
        conversation: list[ConversationMessage],
        tokenizer: AnyTokenizer,
        request_metadata: RequestResponseMetadata,
        reasoning_parser: ReasoningParser | None = None,
        mm_token_counts: dict[str, int] | None = None,
        raw_request: Request | None = None,
    ):
        created_time = int(time.time())
        chunk_object_type: Final = "chat.completion.chunk"
        first_iteration_dict = {}
        assert hasattr(request, "modalities") and request.modalities is not None, (
            "Streaming request must specify output modalities"
        )
        for modality in request.modalities:
            first_iteration_dict[modality] = True
        audio_only_tools = self._is_audio_only_tool_request(request)
        if audio_only_tools:
            first_iteration_dict["text"] = True
        expected_modalities = set(first_iteration_dict)

        # Send response for each token for each request.n (index)
        num_choices = 1 if request.n is None else request.n
        previous_num_tokens = [0] * num_choices
        finish_reason_sent = [False] * num_choices
        role_sent_with_tool_calls = [False] * num_choices
        audio_truncated = [False] * num_choices
        modality_finished: list[set[str]] = [set() for _ in range(num_choices)]
        modality_seen: list[set[str]] = [set() for _ in range(num_choices)]
        stop_reason_emitted: list[bool] = [False] * num_choices
        wav_header_sent: set[int] = set()
        text_finish_reason: list[str | None] = [None] * num_choices
        audio_only = set(request.modalities) == {"audio"} and num_choices == 1
        audio_usage = SpeechOutputTokenCounter()
        num_prompt_tokens = 0
        num_cached_tokens = None
        num_cache_creation_tokens = None
        if self.use_harmony:
            harmony_parsers = [get_streamable_parser_for_assistant() for _ in range(num_choices)]
            harmony_tools_streamed = [False] * num_choices
        tools_streamed = [False] * num_choices

        named_tool = (
            request.tool_choice.function.name
            if isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam)
            else None
        )
        tool_choice_function_name = named_tool if self._tool_parser_supports_required_and_named() else None

        tool_choice_auto = not tool_choice_function_name and self._should_use_tool_parser(request)
        streamed_contents = [""] * num_choices

        all_previous_token_ids: list[list[int]] | None
        function_name_returned = [False] * num_choices
        required_tool_call_scanners = (
            [RequiredToolCallScanner() for _ in range(num_choices)]
            if request.tool_choice == "required" and self._tool_parser_supports_required_and_named()
            else None
        )
        base_tool_call_cnt = get_history_tool_calls_cnt(conversation) if self.tool_call_id_type == "kimi_k2" else 0
        history_tool_call_cnts = [base_tool_call_cnt] * num_choices
        prompt_reasoning_checked = [False] * num_choices

        # Always track previous_texts for comprehensive output logging
        previous_texts = [""] * num_choices

        # Only one of these will be used, thus previous_texts and
        # all_previous_token_ids will not be used twice in the same iteration.
        if tool_choice_auto or reasoning_parser is not None:
            all_previous_token_ids = [[] for _ in range(num_choices)]
            # For reasoning parser and tool call all enabled
            added_content_delta_arr = [False] * num_choices
            reasoning_end_arr = [False] * num_choices
        else:
            all_previous_token_ids = None
        try:
            reasoning_parsers = self._make_choice_reasoning_parsers(reasoning_parser, num_choices, tokenizer, request)
            tool_parser_cls = self.parser_cls.tool_parser_cls if self.parser_cls is not None else None
            if tool_choice_auto and tool_parser_cls is not None:
                tool_parsers: list[ToolParser | None] = [
                    tool_parser_cls(tokenizer, request.tools) for _ in range(num_choices)
                ]
            else:
                tool_parsers = [None] * num_choices
        except Exception as e:
            logger.exception("Error creating streaming parsers.")
            data = self.create_streaming_error_response(e)
            yield f"data: {data}\n\n"
            yield "data: [DONE]\n\n"
            return

        stream_options = request.stream_options
        include_usage, include_continuous_usage = should_include_usage(stream_options, self.enable_force_include_usage)

        last_metrics: dict[str, Any] | None = None
        # Hold a strong reference to the audio request state so the
        # streaming-finalize hook below survives the inner generator's
        # _log_summary_and_cleanup, which pops request_states[request_id]
        # before this outer block runs.
        req_state_audio_ref: Any = None
        try:
            async for omni_res in result_generator:
                final_output_type = omni_res.final_output_type
                res = omni_res
                if final_output_type not in first_iteration_dict:
                    logger.warning(f"final output type: {final_output_type} is not needed by the request")
                    continue
                if audio_only and final_output_type == "audio":
                    audio_usage.observe(omni_res)
                    num_prompt_tokens = max(num_prompt_tokens, audio_usage.prompt_total())

                # Track which modalities have actually appeared in the stream.
                # This is used to determine when all *produced* modalities have
                # finished, which may be a subset of request.modalities when the
                # engine does not produce every requested modality.
                for output in res.outputs:
                    modality_seen[output.index].add(final_output_type)

                if omni_res.metrics:
                    last_metrics = omni_res.metrics

                # Initialize role before conditional blocks to avoid UnboundLocalError
                # when handling audio/image responses
                role = self.get_chat_request_role(request)

                # Compute prompt_text once at first iteration (upstream #42052)
                prompt_text = getattr(res, "prompt", None) if getattr(request, "return_prompt_text", None) else None

                # We need to do it here, because if there are exceptions in
                # the result_generator, it needs to be sent as the FIRST
                # response (by the try...catch).
                if first_iteration_dict[final_output_type] and final_output_type == "text":
                    # NOTE: prompt token IDs / cached tokens are based on the first iteration
                    # of the stage that producing text output for consistency for current
                    # non-stream behaviors.
                    if res.prompt_token_ids is not None:
                        num_prompt_tokens = len(res.prompt_token_ids)
                        if res.encoder_prompt_token_ids is not None:
                            num_prompt_tokens += len(res.encoder_prompt_token_ids)

                    if audio_only:
                        num_prompt_tokens = max(num_prompt_tokens, audio_usage.prompt_total())
                    num_cached_tokens = res.num_cached_tokens
                    num_cache_creation_tokens = res.num_cache_creation_tokens
                    # Send first response for each choice with role
                    # NOTE: num_choices defaults to 1 so this usually executes once per request
                    for i in range(0 if audio_only_tools else num_choices):
                        choice_data = ChatCompletionResponseStreamChoice(
                            index=i,
                            delta=DeltaMessage(
                                role=role,
                                content="",
                            ),
                            logprobs=None,
                            finish_reason=None,
                        )

                        # return prompt_token_ids at the first chunk ever
                        chunk = OmniChatCompletionStreamResponse(
                            id=request_id,
                            object=chunk_object_type,
                            created=created_time,
                            choices=[choice_data],
                            model=model_name,
                            prompt_token_ids=(res.prompt_token_ids if request.return_token_ids else None),
                            prompt_text=prompt_text,
                            modality=final_output_type,
                        )

                        # if continuous usage stats are requested, add it
                        if include_continuous_usage:
                            chunk.usage = UsageInfo(
                                prompt_tokens=num_prompt_tokens,
                                completion_tokens=0,
                                total_tokens=num_prompt_tokens,
                            )

                        data = chunk.model_dump_json(exclude_unset=True)
                        yield f"data: {data}\n\n"

                    # Send response to echo the input portion of the
                    # last message
                    if request.echo and not audio_only_tools:
                        last_msg_content: str | list[dict[str, str]] = ""
                        if conversation and "content" in conversation[-1] and conversation[-1].get("role") == role:
                            last_msg_content = conversation[-1]["content"] or ""

                        if last_msg_content:
                            for i in range(num_choices):
                                choice_data = ChatCompletionResponseStreamChoice(
                                    index=i,
                                    delta=DeltaMessage(content=last_msg_content),
                                    logprobs=None,
                                    finish_reason=None,
                                )
                                chunk = OmniChatCompletionStreamResponse(
                                    id=request_id,
                                    object=chunk_object_type,
                                    created=created_time,
                                    choices=[choice_data],
                                    model=model_name,
                                    modality=final_output_type,
                                )
                                if include_continuous_usage:
                                    chunk.usage = UsageInfo(
                                        prompt_tokens=num_prompt_tokens,
                                        completion_tokens=0,
                                        total_tokens=num_prompt_tokens,
                                    )

                                data = chunk.model_dump_json(exclude_unset=True)
                                yield f"data: {data}\n\n"
                    first_iteration_dict[final_output_type] = False

                if final_output_type == "text":
                    for output in res.outputs:
                        i = output.index
                        tool_parser = tool_parsers[i]

                        if finish_reason_sent[i]:
                            continue

                        if request.logprobs:
                            assert output.logprobs is not None, "Did not output logprobs"
                            logprobs = self._create_chat_logprobs(
                                token_ids=output.token_ids,
                                top_logprobs=output.logprobs,
                                tokenizer=tokenizer,
                                num_output_top_logprobs=request.top_logprobs,
                                logprob_token_ids=request.logprob_token_ids,
                                return_as_token_id=request.return_tokens_as_token_ids,
                            )
                        else:
                            logprobs = None

                        if self.use_harmony:
                            harmony_parser = harmony_parsers[i]
                            prev_recipient = harmony_parser.current_recipient
                            delta_text = ""
                            for token_id in output.token_ids:
                                harmony_parser.process(token_id)
                                delta_text += harmony_parser.last_content_delta or ""
                            cur_channel = harmony_parser.current_channel
                            cur_recipient = harmony_parser.current_recipient
                        else:
                            delta_text = output.text or ""

                        if not delta_text and not output.token_ids and not previous_num_tokens[i]:
                            # Chunked prefill case, don't return empty chunks
                            continue

                        delta_message: DeltaMessage | None
                        choice_reasoning_parser = reasoning_parsers[i]

                        # just update previous_texts and previous_token_ids
                        if tool_choice_auto or choice_reasoning_parser is not None:
                            assert previous_texts is not None
                            assert all_previous_token_ids is not None
                            previous_text = previous_texts[i]
                            previous_token_ids = all_previous_token_ids[i]
                            current_text = previous_text + delta_text
                            # avoid the None + list error.
                            if previous_token_ids:
                                current_token_ids = previous_token_ids + as_list(output.token_ids)
                            else:
                                current_token_ids = as_list(output.token_ids)

                        if choice_reasoning_parser is not None and not prompt_reasoning_checked[i]:
                            if res.prompt_token_ids is not None:
                                prompt_reasoning_checked[i] = True
                                if hasattr(choice_reasoning_parser, "set_prompt_token_ids"):
                                    choice_reasoning_parser.set_prompt_token_ids(res.prompt_token_ids)
                                if res.prompt_token_ids and choice_reasoning_parser.is_reasoning_end(
                                    res.prompt_token_ids
                                ):
                                    reasoning_end_arr[i] = True
                                elif hasattr(choice_reasoning_parser, "adjust_initial_state_from_prompt"):
                                    choice_reasoning_parser.adjust_initial_state_from_prompt(res.prompt_token_ids)

                        if self.use_harmony:
                            if cur_channel == "final":
                                delta_message = DeltaMessage(content=delta_text)
                            elif cur_channel == "analysis":
                                if request.include_reasoning:
                                    delta_message = DeltaMessage(reasoning=delta_text)
                                else:
                                    delta_message = None
                            elif (
                                cur_channel == "commentary" and cur_recipient and cur_recipient.startswith("functions.")
                            ):
                                # Count completed tool calls to determine index
                                base_index = 0
                                for msg in harmony_parser.messages:
                                    if (
                                        msg.channel == "commentary"
                                        and msg.recipient
                                        and msg.recipient.startswith("functions.")
                                    ):
                                        base_index += 1

                                if prev_recipient != cur_recipient:
                                    tool_name = cur_recipient.split("functions.", 1)[1]
                                    delta_message = DeltaMessage(
                                        tool_calls=[
                                            DeltaToolCall(
                                                id=make_tool_call_id(),
                                                type="function",
                                                function=DeltaFunctionCall(
                                                    name=tool_name,
                                                    arguments="",
                                                ),
                                                index=base_index,
                                            )
                                        ]
                                    )
                                elif delta_text:
                                    delta_message = DeltaMessage(
                                        tool_calls=[
                                            DeltaToolCall(
                                                index=base_index,
                                                function=DeltaFunctionCall(arguments=delta_text),
                                            )
                                        ]
                                    )
                                else:
                                    delta_message = None

                                if delta_message is not None:
                                    harmony_tools_streamed[i] = True
                            else:
                                delta_message = None
                        # handle streaming deltas for tools with named tool_choice
                        elif tool_choice_function_name:
                            if (
                                choice_reasoning_parser is not None
                                and not reasoning_end_arr[i]
                                and not choice_reasoning_parser.is_reasoning_end(previous_token_ids)
                            ):
                                delta_message = choice_reasoning_parser.extract_reasoning_streaming(
                                    previous_text,
                                    current_text,
                                    delta_text,
                                    previous_token_ids,
                                    current_token_ids,
                                    output.token_ids,
                                )
                                # When encountering think end id in delta_token_ids
                                # or think end id in prompt_token_ids
                                # i.e {"enable_thinking": False},
                                # set reasoning status to end.
                                # Only keep 'content', remove 'reasoning'.
                                is_engine_rp = getattr(choice_reasoning_parser, "engine_based_streaming", False) is True
                                ended_now = (
                                    choice_reasoning_parser.has_engine_confirmed_reasoning_end()
                                    if is_engine_rp
                                    and hasattr(choice_reasoning_parser, "has_engine_confirmed_reasoning_end")
                                    else choice_reasoning_parser.is_reasoning_end(as_list(output.token_ids))
                                )
                                if ended_now or (
                                    res.prompt_token_ids
                                    and choice_reasoning_parser.is_reasoning_end(res.prompt_token_ids)
                                ):
                                    reasoning_end_arr[i] = True
                                    flush_delta = (
                                        choice_reasoning_parser.finish_streaming()
                                        if ended_now
                                        and is_engine_rp
                                        and hasattr(choice_reasoning_parser, "finish_streaming")
                                        else None
                                    )
                                    carried = ((delta_message.content if delta_message else None) or "") + (
                                        (flush_delta.content if flush_delta else None) or ""
                                    )
                                    current_text = carried
                                    if delta_message:
                                        delta_message.content = None
                            else:
                                # Just to add remaining `content`
                                if choice_reasoning_parser is not None:
                                    delta_text = previous_text + delta_text
                                    current_text = ""

                                if function_name_returned[i]:
                                    delta_tool_call = DeltaToolCall(
                                        function=DeltaFunctionCall(arguments=delta_text),
                                        index=0,
                                    )
                                else:
                                    delta_tool_call = DeltaToolCall(
                                        id=make_tool_call_id(),
                                        type="function",
                                        function=DeltaFunctionCall(
                                            name=tool_choice_function_name,
                                            arguments=delta_text,
                                        ),
                                        index=0,
                                    )
                                    function_name_returned[i] = True

                                delta_message = DeltaMessage(
                                    tool_calls=[
                                        delta_tool_call,
                                    ]
                                )
                                tools_streamed[i] = True

                        elif required_tool_call_scanners is not None:
                            reasoning_from_this_batch: str | None = None
                            scanner_delta_text = delta_text
                            if choice_reasoning_parser is not None and not reasoning_end_arr[i]:
                                output_token_ids = as_list(output.token_ids)
                                delta_message = choice_reasoning_parser.extract_reasoning_streaming(
                                    previous_text,
                                    current_text,
                                    delta_text,
                                    previous_token_ids,
                                    current_token_ids,
                                    output_token_ids,
                                )
                                is_engine_rp = getattr(choice_reasoning_parser, "engine_based_streaming", False) is True
                                ended_now = (
                                    choice_reasoning_parser.has_engine_confirmed_reasoning_end()
                                    if is_engine_rp
                                    and hasattr(choice_reasoning_parser, "has_engine_confirmed_reasoning_end")
                                    else choice_reasoning_parser.is_reasoning_end(output_token_ids)
                                )
                                if ended_now:
                                    reasoning_end_arr[i] = True
                                    flush_delta = (
                                        choice_reasoning_parser.finish_streaming()
                                        if is_engine_rp and hasattr(choice_reasoning_parser, "finish_streaming")
                                        else None
                                    )
                                    combined_reasoning = (
                                        (delta_message.reasoning if delta_message else None) or ""
                                    ) + ((flush_delta.reasoning if flush_delta else None) or "")
                                    if combined_reasoning:
                                        reasoning_from_this_batch = combined_reasoning
                                    current_text = ((delta_message.content if delta_message else None) or "") + (
                                        (flush_delta.content if flush_delta else None) or ""
                                    )
                                    if delta_message:
                                        delta_message.content = None
                                    scanner_delta_text = current_text

                            if choice_reasoning_parser is None or reasoning_end_arr[i]:
                                tool_delta, _ = extract_required_tool_call_streaming(
                                    delta_text=scanner_delta_text,
                                    scanner=required_tool_call_scanners[i],
                                    tool_call_idx=history_tool_call_cnts[i],
                                    tool_call_id_type=self.tool_call_id_type,
                                )
                                if tool_delta and tool_delta.tool_calls:
                                    started = sum(tc.id is not None for tc in tool_delta.tool_calls)
                                    if started:
                                        history_tool_call_cnts[i] += started
                                        tools_streamed[i] = True

                                if reasoning_from_this_batch is not None:
                                    if tool_delta is None:
                                        delta_message = DeltaMessage(reasoning=reasoning_from_this_batch)
                                    else:
                                        if not tool_delta.reasoning:
                                            tool_delta.reasoning = reasoning_from_this_batch
                                        delta_message = tool_delta
                                else:
                                    delta_message = tool_delta

                        elif tool_choice_auto and choice_reasoning_parser is not None:
                            assert tool_parser is not None
                            assert added_content_delta_arr is not None
                            assert reasoning_end_arr is not None
                            output_token_ids = as_list(output.token_ids)
                            reasoning_from_this_batch = None
                            if not reasoning_end_arr[i]:
                                delta_message = choice_reasoning_parser.extract_reasoning_streaming(
                                    previous_text,
                                    current_text,
                                    delta_text,
                                    previous_token_ids,
                                    current_token_ids,
                                    output_token_ids,
                                )
                                is_engine_rp = getattr(choice_reasoning_parser, "engine_based_streaming", False) is True
                                ended_now = (
                                    choice_reasoning_parser.has_engine_confirmed_reasoning_end()
                                    if is_engine_rp
                                    and hasattr(choice_reasoning_parser, "has_engine_confirmed_reasoning_end")
                                    else choice_reasoning_parser.is_reasoning_end(output_token_ids)
                                )
                                if ended_now:
                                    reasoning_end_arr[i] = True
                                    current_token_ids = (
                                        choice_reasoning_parser.extract_content_ids(output_token_ids)
                                        if hasattr(choice_reasoning_parser, "extract_content_ids")
                                        else output_token_ids
                                    )
                                    flush_delta = (
                                        choice_reasoning_parser.finish_streaming()
                                        if is_engine_rp and hasattr(choice_reasoning_parser, "finish_streaming")
                                        else None
                                    )
                                    combined_reasoning = (
                                        (delta_message.reasoning if delta_message else None) or ""
                                    ) + ((flush_delta.reasoning if flush_delta else None) or "")
                                    if combined_reasoning:
                                        reasoning_from_this_batch = combined_reasoning
                                    current_text = ((delta_message.content if delta_message else None) or "") + (
                                        (flush_delta.content if flush_delta else None) or ""
                                    )
                                    if delta_message:
                                        delta_message.content = None

                            if reasoning_end_arr[i]:
                                delta_token_ids = output_token_ids
                                # First time to tool call,
                                # add the remaining text and token ids
                                # to delta from previous
                                if not added_content_delta_arr[i]:
                                    added_content_delta_arr[i] = True
                                    previous_text = ""
                                    previous_token_ids = []
                                    delta_text = current_text
                                    delta_token_ids = current_token_ids

                                tool_delta = tool_parser.extract_tool_calls_streaming(
                                    previous_text=previous_text,
                                    current_text=current_text,
                                    delta_text=delta_text,
                                    previous_token_ids=previous_token_ids,
                                    current_token_ids=current_token_ids,
                                    delta_token_ids=delta_token_ids,
                                    request=request,
                                )
                                if tool_delta and tool_delta.tool_calls:
                                    tools_streamed[i] = True

                                if reasoning_from_this_batch is not None:
                                    if tool_delta is None:
                                        delta_message = DeltaMessage(reasoning=reasoning_from_this_batch)
                                    else:
                                        if not tool_delta.reasoning:
                                            tool_delta.reasoning = reasoning_from_this_batch
                                        delta_message = tool_delta
                                else:
                                    delta_message = tool_delta
                        # when only tool calls
                        elif tool_choice_auto:
                            assert tool_parser is not None
                            delta_message = tool_parser.extract_tool_calls_streaming(
                                previous_text=previous_text,
                                current_text=current_text,
                                delta_text=delta_text,
                                previous_token_ids=previous_token_ids,
                                current_token_ids=current_token_ids,
                                delta_token_ids=output.token_ids,
                                request=request,
                            )
                            if delta_message and delta_message.tool_calls:
                                tools_streamed[i] = True

                        # when only reasoning
                        elif choice_reasoning_parser is not None:
                            delta_message = choice_reasoning_parser.extract_reasoning_streaming(
                                previous_text,
                                current_text,
                                delta_text,
                                previous_token_ids,
                                current_token_ids,
                                output.token_ids,
                            )
                            if (
                                output.finish_reason is not None
                                and getattr(choice_reasoning_parser, "engine_based_streaming", False) is True
                                and hasattr(choice_reasoning_parser, "finish_streaming")
                            ):
                                flush_delta = choice_reasoning_parser.finish_streaming()
                                if flush_delta is not None:
                                    if delta_message is None:
                                        delta_message = flush_delta
                                    else:
                                        if flush_delta.reasoning:
                                            delta_message.reasoning = (
                                                delta_message.reasoning or ""
                                            ) + flush_delta.reasoning
                                        if flush_delta.content:
                                            delta_message.content = (delta_message.content or "") + flush_delta.content
                        # handle streaming just a content delta
                        else:
                            delta_message = DeltaMessage(content=delta_text)

                        # update the previous values for the next iteration
                        if (tool_choice_auto or choice_reasoning_parser is not None) and not self.use_harmony:
                            assert previous_texts is not None
                            assert all_previous_token_ids is not None
                            previous_texts[i] = current_text
                            all_previous_token_ids[i] = current_token_ids
                        else:
                            # Update for comprehensive logging even in simple case
                            assert previous_texts is not None
                            previous_texts[i] += delta_text

                        # set the previous values for the next iteration
                        previous_num_tokens[i] += len(output.token_ids)

                        if delta_message is not None and not request.include_reasoning:
                            delta_message.reasoning = None
                            delta_message.model_fields_set.discard("reasoning")
                            if delta_message.content is None and not delta_message.tool_calls:
                                delta_message = None

                        # if the message delta is None (e.g. because it was a
                        # "control token" for tool calls or the parser otherwise
                        # wasn't ready to send a token, then
                        #   get the next token without streaming a chunk
                        if delta_message is None:
                            if output.finish_reason is None and not request.return_token_ids:
                                continue
                            delta_message = DeltaMessage()

                        # Log streaming delta if output logging is enabled
                        if self.enable_log_outputs and self.request_logger:
                            delta_content = ""
                            if delta_message.content:
                                delta_content = delta_message.content
                            elif delta_message.tool_calls:
                                delta_content = "".join(
                                    tc.function.arguments
                                    for tc in delta_message.tool_calls
                                    if tc.function and tc.function.arguments
                                )

                            if delta_content:
                                self.request_logger.log_outputs(
                                    request_id=request_id,
                                    outputs=delta_content,
                                    output_token_ids=as_list(output.token_ids),
                                    finish_reason=output.finish_reason,
                                    is_streaming=True,
                                    delta=True,
                                )

                        if output.finish_reason is None:
                            # Send token-by-token response for each request.n
                            choice_data = ChatCompletionResponseStreamChoice(
                                index=i,
                                delta=delta_message,
                                logprobs=logprobs,
                                finish_reason=None,
                                token_ids=(as_list(output.token_ids) if request.return_token_ids else None),
                            )

                        # if the model is finished generating
                        else:
                            # check to make sure we haven't "forgotten" to stream
                            #   any tokens that were generated but previously
                            #   matched by partial json parsing
                            # only happens if we are NOT using structured outputs
                            auto_tools_called = False
                            if tool_parser:
                                auto_tools_called = len(tool_parser.prev_tool_call_arr) > 0
                                index = len(tool_parser.prev_tool_call_arr) - 1 if auto_tools_called else 0
                            else:
                                index = 0

                            if self._should_check_for_unstreamed_tool_arg_tokens(delta_message, output) and tool_parser:
                                get_remaining = getattr(tool_parser, "get_remaining_unstreamed_args", None)
                                if callable(get_remaining):
                                    remaining_call = get_remaining()
                                else:
                                    args = tool_parser.prev_tool_call_arr[index].get("arguments", {})
                                    expected_call = (
                                        args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                                    )
                                    actual_call = (
                                        tool_parser.streamed_args_for_tool[index]
                                        if index < len(tool_parser.streamed_args_for_tool)
                                        else ""
                                    )
                                    remaining_call = (
                                        expected_call[len(actual_call) :]
                                        if expected_call.startswith(actual_call)
                                        else ""
                                    )
                                if remaining_call and delta_message.tool_calls:
                                    last_tc = delta_message.tool_calls[-1]
                                    if isinstance(last_tc.function, DeltaFunctionCall):
                                        last_tc.function.arguments = (last_tc.function.arguments or "") + remaining_call
                                    elif isinstance(last_tc.function, dict):
                                        last_tc.function["arguments"] = (
                                            last_tc.function.get("arguments") or ""
                                        ) + remaining_call

                            tool_calls_made = bool(
                                (auto_tools_called and not audio_only_tools)
                                or tools_streamed[i]
                                or (self.use_harmony and harmony_tools_streamed[i])
                            )
                            finish_reason_: str | None = resolve_finish_reason(
                                output.finish_reason,
                                request,
                                tool_calls_made,
                            )
                            text_finish_reason[i] = finish_reason_
                            # Only emit finish_reason on the last modality to
                            # comply with OpenAI streaming spec: exactly one
                            # chunk per choice carries a terminal finish_reason.
                            modality_finished[i].add("text")
                            if modality_seen[i] < expected_modalities or not all(
                                m in modality_finished[i] for m in modality_seen[i]
                            ):
                                finish_reason_ = None
                            else:
                                stop_reason_emitted[i] = True
                                if audio_truncated[i] and finish_reason_ != "tool_calls":
                                    finish_reason_ = "length"
                            choice_data = ChatCompletionResponseStreamChoice(
                                index=i,
                                delta=delta_message,
                                logprobs=logprobs,
                                finish_reason=finish_reason_,
                                stop_reason=output.stop_reason,
                                token_ids=(as_list(output.token_ids) if request.return_token_ids else None),
                            )

                            finish_reason_sent[i] = True

                        if named_tool and tool_parser:
                            delta_message.tool_calls = []
                            streamed_contents[i] += delta_message.content or ""
                            if output.finish_reason is not None and (
                                choice_reasoning_parser is None or reasoning_end_arr[i]
                            ):
                                info = self.parser_cls.tool_parser_cls(tokenizer, request.tools).extract_tool_calls(
                                    previous_texts[i], request=request
                                )
                                calls = info.tool_calls if info.tools_called else []
                                call = self._select_named_tool_call(calls, named_tool, output.finish_reason)
                                if call:
                                    delta_message.tool_calls = [
                                        DeltaToolCall(
                                            index=0,
                                            id=call.id,
                                            type="function",
                                            function=DeltaFunctionCall(
                                                name=call.function.name, arguments=call.function.arguments
                                            ),
                                        )
                                    ]
                                elif not info.tools_called:
                                    content = info.content or previous_texts[i]
                                    if content.startswith(streamed_contents[i]):
                                        unsent = content[len(streamed_contents[i]) :]
                                        if unsent:
                                            delta_message.content = (delta_message.content or "") + unsent
                        choice_data = maybe_filter_parallel_tool_calls(choice_data, request)
                        if audio_only_tools:
                            tool_calls = choice_data.delta.tool_calls
                            if not tool_calls and choice_data.finish_reason is None:
                                continue
                            delta_message = DeltaMessage(tool_calls=tool_calls) if tool_calls else DeltaMessage()
                            if tool_calls and not role_sent_with_tool_calls[i]:
                                delta_message.role = role
                                role_sent_with_tool_calls[i] = True
                            choice_data = ChatCompletionResponseStreamChoice(
                                index=i,
                                delta=delta_message,
                                finish_reason=choice_data.finish_reason,
                                stop_reason=choice_data.stop_reason,
                            )
                        chunk = OmniChatCompletionStreamResponse(
                            id=request_id,
                            object=chunk_object_type,
                            created=created_time,
                            choices=[choice_data],
                            model=model_name,
                            modality=final_output_type,
                            metrics=self._filter_stage_metrics_detail(omni_res.metrics, request),
                        )

                        # handle usage stats if requested & if continuous
                        if include_continuous_usage:
                            completion_tokens = previous_num_tokens[i]
                            if audio_only:
                                completion_tokens = max(completion_tokens, audio_usage.entry_total())
                            chunk.usage = UsageInfo(
                                prompt_tokens=num_prompt_tokens,
                                completion_tokens=completion_tokens,
                                total_tokens=num_prompt_tokens + completion_tokens,
                            )

                        data = chunk.model_dump_json(exclude_unset=True)
                        yield f"data: {data}\n\n"

                elif final_output_type == "audio":
                    # Observe audio_ttfp_s on first audio packet for this request_id
                    # (once-per-request guard via first_audio_ts). The same hook
                    # also captures (stage, replica) for the streaming-continuity
                    # emit at request finalize. self.engine_client.request_states
                    # is keyed by the internal UUID-suffixed id (set by
                    # AsyncOmni.generate via _get_unique_request_id), but the
                    # `request_id` we have here is the external (user-visible) id,
                    # so resolve via the external_request_id field.
                    req_state = next(
                        (s for s in self.engine_client.request_states.values() if s.external_request_id == request_id),
                        None,
                    )
                    if req_state is not None and req_state_audio_ref is None:
                        req_state_audio_ref = req_state
                    now_ts = time.time()
                    chunk_bytes = audio_chunk_pcm_bytes(omni_res) if req_state is not None else 0
                    if req_state is not None and req_state.first_audio_ts is None and chunk_bytes > 0:
                        req_state.first_audio_ts = now_ts
                        replica_id = getattr(omni_res, "replica_id", None)
                        if replica_id is None:
                            stage_pools = getattr(self.engine_client.engine, "stage_pools", None)
                            # Fallback for older outputs. The orchestrator binds
                            # requests by internal id, but can release that
                            # binding before the API sees the final audio chunk,
                            # so prefer the OutputMessage replica copied onto
                            # OmniRequestOutput above.
                            replica_id = (
                                stage_pools[omni_res.stage_id].get_bound_replica_id(req_state.request_id)
                                if stage_pools is not None and 0 <= omni_res.stage_id < len(stage_pools)
                                else None
                            )
                        req_state.audio_emit_stage_id = omni_res.stage_id
                        req_state.audio_emit_replica_id = replica_id
                        observe_audio_first_packet(
                            self.engine_client.mod_metrics,
                            stage_id=omni_res.stage_id,
                            replica_id=replica_id,
                            arrival_ts=req_state.request_arrival_ts,
                            now_ts=now_ts,
                        )

                    role = self.get_chat_request_role(request)
                    choices_data, header_emitted_indices = self._create_audio_choice(
                        omni_res,
                        role,
                        request,
                        stream=True,
                        wav_header_sent=wav_header_sent,
                    )
                    if isinstance(choices_data, ErrorResponse):
                        logger.error(
                            "Skipping audio chunk for request %s: %s",
                            request_id,
                            choices_data.error.message,
                        )
                        continue
                    wav_header_sent.update(header_emitted_indices)
                    # Only emit finish_reason on the last modality to
                    # comply with OpenAI streaming spec.
                    for choice in choices_data:
                        if choice.finish_reason is not None:
                            if audio_only:
                                choice.finish_reason = _audio_only_finish_reason(
                                    choice.finish_reason, audio_usage.entry_finish_reason
                                )
                            modality_finished[choice.index].add("audio")
                        if audio_only_tools and choice.finish_reason == "abort":
                            modality_seen[choice.index].add("text")
                            modality_finished[choice.index].add("text")
                            finish_reason_sent[choice.index] = True
                        if audio_only_tools and choice.finish_reason == "length":
                            audio_truncated[choice.index] = True
                        if modality_seen[choice.index] < expected_modalities or not all(
                            m in modality_finished[choice.index] for m in modality_seen[choice.index]
                        ):
                            choice.finish_reason = None
                        else:
                            stop_reason_emitted[choice.index] = True
                            if text_finish_reason[choice.index] == "length" and (
                                not audio_only_tools or choice.finish_reason in (None, "stop", "length")
                            ):
                                choice.finish_reason = "length"
                            elif text_finish_reason[choice.index] == "tool_calls" and (
                                audio_truncated[choice.index] or choice.finish_reason in (None, "stop")
                            ):
                                choice.finish_reason = "tool_calls"
                    # Record per-chunk PCM byte count + arrival timestamp for
                    # audio_underrun_s / audio_continuity_ok_total at finalize.
                    if req_state is not None and req_state.request_arrival_ts > 0 and chunk_bytes > 0:
                        req_state.audio_chunk_arrivals_s.append(max(now_ts - req_state.request_arrival_ts, 0.0))
                        req_state.audio_chunk_bytes.append(chunk_bytes)
                        if req_state.audio_sample_rate is None:
                            req_state.audio_sample_rate = audio_chunk_sample_rate(omni_res)
                    chunk = OmniChatCompletionStreamResponse(
                        id=request_id,
                        object=chunk_object_type,
                        created=created_time,
                        choices=choices_data,
                        model=model_name,
                        modality=final_output_type,
                        metrics=self._filter_stage_metrics_detail(omni_res.metrics, request),
                    )
                    if not audio_only or (include_continuous_usage and audio_usage.entry_stage_id is not None):
                        completion_tokens = (
                            max(sum(previous_num_tokens), audio_usage.entry_total()) if audio_only else 0
                        )
                        chunk.usage = UsageInfo(
                            prompt_tokens=num_prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=num_prompt_tokens + completion_tokens,
                        )
                    data = chunk.model_dump_json(exclude_unset=True)
                    yield f"data: {data}\n\n"

                elif final_output_type == "image":
                    role = self.get_chat_request_role(request)
                    choices_data = []
                    for choice in self._create_image_choice(omni_res, role, request, stream=True):
                        delta = DeltaMessage.model_construct(role=role)
                        object.__setattr__(delta, "content", choice.message.content)
                        if hasattr(delta, "__pydantic_fields_set__"):
                            delta.__pydantic_fields_set__.add("content")
                        stream_choice = ChatCompletionResponseStreamChoice(
                            index=choice.index,
                            delta=delta,
                            logprobs=None,
                            finish_reason=choice.finish_reason,
                            stop_reason=choice.stop_reason,
                        )
                        if stream_choice.finish_reason is not None:
                            modality_finished[stream_choice.index].add("image")
                        if modality_seen[stream_choice.index] < expected_modalities or not all(
                            m in modality_finished[stream_choice.index] for m in modality_seen[stream_choice.index]
                        ):
                            stream_choice.finish_reason = None
                        else:
                            stop_reason_emitted[stream_choice.index] = True
                            if text_finish_reason[stream_choice.index] == "length":
                                stream_choice.finish_reason = "length"
                            elif text_finish_reason[
                                stream_choice.index
                            ] == "tool_calls" and stream_choice.finish_reason in (None, "stop"):
                                stream_choice.finish_reason = "tool_calls"
                        choices_data.append(stream_choice)
                    chunk = OmniChatCompletionStreamResponse(
                        id=request_id,
                        object=chunk_object_type,
                        created=created_time,
                        choices=choices_data,
                        model=model_name,
                        modality=final_output_type,
                        metrics=self._filter_stage_metrics_detail(omni_res.metrics, request),
                    )
                    # NOTE: Currently usage is only set the text stages to align with the behavior
                    # of the full generator. TODO (Alex): Add support for usage on all stages for
                    # both streaming and non-streaming.
                    data = chunk.model_dump_json(exclude_unset=True)
                    yield f"data: {data}\n\n"

                else:
                    logger.warning(f"Unsupported streaming final output type: {final_output_type}")
                    continue

            # Fallback: if a choice had modalities finish but no terminal finish_reason
            # was emitted (e.g. request.modalities included a modality the engine
            # never produced), emit a final stop chunk for that choice.
            for i in range(num_choices):
                if modality_finished[i] and not stop_reason_emitted[i]:
                    stop_choice = ChatCompletionResponseStreamChoice(
                        index=i,
                        delta=DeltaMessage(),
                        finish_reason=(
                            "length"
                            if audio_truncated[i]
                            else text_finish_reason[i]
                            if text_finish_reason[i] in ("length", "tool_calls")
                            else "stop"
                        ),
                    )
                    stop_chunk = OmniChatCompletionStreamResponse(
                        id=request_id,
                        object=chunk_object_type,
                        created=created_time,
                        choices=[stop_choice],
                        model=model_name,
                    )
                    data = stop_chunk.model_dump_json(exclude_unset=True)
                    yield f"data: {data}\n\n"
            # Emit audio_underrun_s + audio_continuity_ok_total once per
            # request after the audio chunk stream is exhausted. The
            # captured reference (req_state_audio_ref) outlives the inner
            # _log_summary_and_cleanup that pops request_states[request_id].
            if (
                req_state_audio_ref is not None
                and req_state_audio_ref.audio_chunk_arrivals_s
                and req_state_audio_ref.audio_emit_replica_id is not None
            ):
                observe_audio_streaming_finalize(
                    self.engine_client.mod_metrics,
                    stage_id=req_state_audio_ref.audio_emit_stage_id or 0,
                    replica_id=req_state_audio_ref.audio_emit_replica_id,
                    chunk_arrival_times_s=req_state_audio_ref.audio_chunk_arrivals_s,
                    chunk_bytes=req_state_audio_ref.audio_chunk_bytes,
                    sample_rate=(req_state_audio_ref.audio_sample_rate or _metric_defs.DEFAULT_AUDIO_SAMPLE_RATE),
                )

            num_completion_tokens = sum(previous_num_tokens)
            if audio_only:
                num_completion_tokens = max(num_completion_tokens, audio_usage.entry_total())
            if include_usage:
                final_usage = UsageInfo(
                    prompt_tokens=num_prompt_tokens,
                    completion_tokens=num_completion_tokens,
                    total_tokens=num_prompt_tokens + num_completion_tokens,
                )
                final_usage.prompt_tokens_details = _make_prompt_tokens_details(
                    self.enable_prompt_tokens_details,
                    num_cached_tokens,
                    num_cache_creation_tokens,
                    mm_token_counts,
                )

                final_usage_chunk = OmniChatCompletionStreamResponse(
                    id=request_id,
                    object=chunk_object_type,
                    created=created_time,
                    choices=[],
                    model=model_name,
                    usage=final_usage,
                    metrics=self._filter_stage_metrics_detail(last_metrics, request),
                )
                final_usage_data = final_usage_chunk.model_dump_json(exclude_unset=True, exclude_none=True)
                yield f"data: {final_usage_data}\n\n"

            # report to FastAPI middleware aggregate usage across all choices
            request_metadata.final_usage_info = UsageInfo(
                prompt_tokens=num_prompt_tokens,
                completion_tokens=num_completion_tokens,
                total_tokens=num_prompt_tokens + num_completion_tokens,
            )

            # Log complete streaming response if output logging is enabled
            if self.enable_log_outputs and self.request_logger:
                # Log the complete response for each choice
                for i in range(num_choices):
                    full_text = (
                        previous_texts[i]
                        if previous_texts and i < len(previous_texts)
                        else f"<streaming_complete: {previous_num_tokens[i]} tokens>"
                    )
                    self.request_logger.log_outputs(
                        request_id=request_id,
                        outputs=full_text,
                        output_token_ids=None,  # Consider also logging all token IDs
                        finish_reason="streaming_complete",
                        is_streaming=True,
                        delta=False,
                    )

        except EngineDeadError as e:
            logger.error(
                "EngineDeadError during streaming for request %s: %s",
                request_id,
                e,
            )
            data = self.create_streaming_error_response(e)
            yield f"data: {data}\n\n"
            # Actively signal shutdown instead of waiting for the watchdog
            # (5s polling interval).
            if raw_request is not None:
                terminate_if_errored(
                    server=raw_request.app.state.server,
                    engine=self.engine_client,
                )
        except Exception as e:
            logger.exception("Error in chat completion stream generator.")
            data = self.create_streaming_error_response(e)
            yield f"data: {data}\n\n"
        # Send the final done message after all response.n are finished
        yield "data: [DONE]\n\n"

    async def chat_completion_full_generator(
        self,
        request: ChatCompletionRequest,
        result_generator: AsyncIterator[RequestOutput],
        request_id: str,
        model_name: str,
        conversation: list[ConversationMessage],
        tokenizer: TokenizerLike,
        request_metadata: RequestResponseMetadata,
        reasoning_parser: ReasoningParser | None = None,
        mm_token_counts: dict[str, int] | None = None,
    ) -> ErrorResponse | OmniChatCompletionResponse:
        created_time = int(time.time())
        final_res: RequestOutput | None = None

        final_outputs: list[OmniRequestOutput] = []
        try:
            async for res in result_generator:
                final_outputs.append(res)
        except asyncio.CancelledError:
            return self.create_error_response("Client disconnected")
        except (ValueError, RetryableRequestError) as e:
            return self.create_error_response(e)

        assert final_outputs is not None

        choices: list[ChatCompletionResponseChoice] = []

        usage = UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        role = self.get_chat_request_role(request)
        prompt_logprobs = None
        prompt_token_ids = None
        kv_transfer_params = None
        response_metrics: dict[str, Any] | None = None

        # For text+audio requests the audio final output shares output
        # indexes with the text final output. Collect audio choices and
        # merge them into the matching text choice after the loop instead
        # of appending duplicate-index choices (#7376).
        pending_audio_choices: list[OmniChatCompletionResponseChoice] = []
        skipped_audio_indexes: set[int] = set()
        missing_audio_indexes: set[int] = set()

        # Build requested modalities set for filtering
        requested_modalities = (
            set(request.modalities) if hasattr(request, "modalities") and request.modalities else None
        )
        audio_only = requested_modalities == {"audio"} and (request.n or 1) == 1
        audio_usage = SpeechOutputTokenCounter()
        audio_only_tools = self._is_audio_only_tool_request(request)
        if audio_only_tools:
            requested_modalities = {*request.modalities, "text"}

        for omni_outputs in final_outputs:
            choices_data = []
            if not omni_outputs.finished:
                continue

            # Filter outputs based on requested modalites
            if requested_modalities is not None and omni_outputs.final_output_type not in requested_modalities:
                logger.warning(f"final output type: {omni_outputs.final_output_type} is not needed by the request")
                continue

            if omni_outputs.final_output_type == "text":
                if omni_outputs.stage_id is not None or omni_outputs.outputs:
                    (
                        choices_data,
                        usage,
                        prompt_logprobs,
                        prompt_token_ids,
                        kv_transfer_params,
                    ) = self._create_text_choice(
                        request,
                        omni_outputs,
                        tokenizer,
                        conversation,
                        role,
                        reasoning_parser,
                        mm_token_counts=mm_token_counts,
                    )
                    final_res = omni_outputs
                else:
                    # Diffusion pipeline text output (e.g. single-stage
                    # img2text / text2text) — no AR request_output, so build
                    # a simple text choice from diffusion multimodal output.
                    text_body = self._get_diffusion_text_output(omni_outputs)
                    message = ChatMessage(role=role, content=text_body)
                    choices_data = [
                        ChatCompletionResponseChoice(
                            index=0,
                            message=message,
                            logprobs=None,
                            finish_reason="stop",
                            stop_reason=None,
                        )
                    ]
                if audio_only_tools:
                    choices_data = [
                        ChatCompletionResponseChoice(
                            index=choice.index,
                            message=ChatMessage(role=role, tool_calls=choice.message.tool_calls),
                            finish_reason=choice.finish_reason,
                            stop_reason=choice.stop_reason,
                        )
                        for choice in choices_data
                    ]
            elif omni_outputs.final_output_type == "audio":
                if audio_only:
                    audio_usage.observe(omni_outputs)
                # Audio may arrive before the corresponding text/tool result.
                active_audio = []
                for output in omni_outputs.outputs:
                    if (getattr(output, "multimodal_output", None) or {}).get("skip_generation") is True:
                        skipped_audio_indexes.add(output.index)
                    else:
                        active_audio.append(output)
                if len(active_audio) != len(omni_outputs.outputs):
                    if not active_audio:
                        continue
                    omni_outputs = replace(omni_outputs, outputs=active_audio)
                audio_data, _ = self._create_audio_choice(omni_outputs, role, request, stream=False)
                if isinstance(audio_data, ErrorResponse):
                    return audio_data
                if len(audio_data) != len(active_audio):
                    encoded = {choice.index for choice in audio_data}
                    missing_audio_indexes.update(output.index for output in active_audio if output.index not in encoded)
                    active_audio = [output for output in active_audio if output.index in encoded]
                if audio_only:
                    for audio_choice, output in zip(audio_data, active_audio, strict=True):
                        audio_choice.finish_reason = _audio_only_finish_reason(
                            output.finish_reason or "stop", audio_usage.entry_finish_reason
                        )
                pending_audio_choices.extend(audio_data)
                choices_data = []
            elif omni_outputs.final_output_type == "image":
                choices_data = self._create_image_choice(omni_outputs, role, request, stream=False)
            else:
                logger.warning(f"Unsupported final output type: {omni_outputs.final_output_type}")
                continue
            if omni_outputs.metrics:
                response_metrics = dict(omni_outputs.metrics)
            if omni_outputs.final_output_type == "image":
                # Expose diffusion profiler metrics on the top-level response for benchmarks / clients.
                if response_metrics is None:
                    response_metrics = {}
                response_metrics.setdefault("stage_durations", omni_outputs.stage_durations or {})
                response_metrics.setdefault("peak_memory_mb", float(omni_outputs.peak_memory_mb or 0.0))
                extra = self._get_diffusion_extra_output_params(omni_outputs)
                if extra:
                    response_metrics.update(extra)
            choices.extend(choices_data)

        if missing_audio_indexes and missing_audio_indexes.difference(
            choice.index for choice in choices if choice.message.tool_calls
        ):
            return self._create_error_response("Audio generation completed but no audio was produced.")
        if skipped_audio_indexes and skipped_audio_indexes.difference(
            choice.index
            for choice in choices
            if choice.message.content
            or choice.message.tool_calls
            or (audio_only_tools and choice.finish_reason == "length")
        ):
            return self._create_error_response("Audio generation completed but no audio was produced.")
        if pending_audio_choices:
            choices = self._merge_audio_choices(choices, pending_audio_choices, audio_only=audio_only)
        if audio_only and audio_usage.entry_stage_id is not None:
            usage.prompt_tokens = max(audio_usage.prompt_total(), usage.prompt_tokens)
            usage.completion_tokens = max(audio_usage.entry_total(), usage.completion_tokens)
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
            if usage.prompt_tokens_details is None:
                usage.prompt_tokens_details = _make_prompt_tokens_details(
                    self.enable_prompt_tokens_details, None, None, mm_token_counts
                )

        response_metrics = self._filter_stage_metrics_detail(response_metrics, request)

        # Compute prompt_text for non-streaming response (upstream #42052)
        prompt_text = (
            getattr(final_res, "prompt", None)
            if final_res is not None and getattr(request, "return_prompt_text", None)
            else None
        )

        response = OmniChatCompletionResponse(
            id=request_id,
            created=created_time,
            model=model_name,
            choices=choices,
            usage=usage,
            prompt_logprobs=prompt_logprobs,
            prompt_token_ids=prompt_token_ids,
            prompt_text=prompt_text,
            kv_transfer_params=kv_transfer_params,
            metrics=response_metrics,
        )

        # Log complete response if output logging is enabled
        if self.enable_log_outputs and self.request_logger:
            for choice in choices:
                output_text = ""
                if choice.message.content:
                    output_text = choice.message.content
                elif choice.message.tool_calls:
                    # For tool calls, log the function name and arguments
                    tool_call_descriptions = []
                    for tc in choice.message.tool_calls:
                        if hasattr(tc.function, "name") and hasattr(tc.function, "arguments"):
                            tool_call_descriptions.append(f"{tc.function.name}({tc.function.arguments})")
                    tool_calls_str = ", ".join(tool_call_descriptions)
                    output_text = f"[tool_calls: {tool_calls_str}]"

                if output_text:
                    # Get the corresponding output token IDs
                    output_token_ids = None
                    if final_res is not None and choice.index < len(final_res.outputs):
                        output_token_ids = final_res.outputs[choice.index].token_ids

                    self.request_logger.log_outputs(
                        request_id=request_id,
                        outputs=output_text,
                        output_token_ids=output_token_ids,
                        finish_reason=choice.finish_reason,
                        is_streaming=False,
                        delta=False,
                    )

        return response

    @staticmethod
    def _select_named_tool_call(calls, named_tool: str, finish_reason: str | None):
        call = next((c for c in calls if c.function.name.strip() == named_tool), None)
        if call:
            call.function.name = named_tool
        elif calls and finish_reason == "stop":
            raise GenerationError(f"The model did not call the function {named_tool!r} named in tool_choice.")
        return call

    def _create_text_choice(
        self,
        request: ChatCompletionRequest,
        omni_outputs: OmniRequestOutput,
        tokenizer: TokenizerLike,
        conversation: list[ConversationMessage],
        role: str,
        reasoning_parser: ReasoningParser | None = None,
        mm_token_counts: dict[str, int] | None = None,
    ):
        final_res = omni_outputs
        if self.tool_call_id_type == "kimi_k2":
            history_tool_call_cnt = get_history_tool_calls_cnt(conversation)
        else:
            history_tool_call_cnt = 0

        choices: list[ChatCompletionResponseChoice] = []

        for output in final_res.outputs:
            token_ids = output.token_ids
            out_logprobs = output.logprobs
            tool_call_info = None

            if request.logprobs:
                assert out_logprobs is not None, "Did not output logprobs"
                logprobs = self._create_chat_logprobs(
                    token_ids=token_ids,
                    top_logprobs=out_logprobs,
                    num_output_top_logprobs=request.top_logprobs,
                    logprob_token_ids=request.logprob_token_ids,
                    tokenizer=tokenizer,
                    return_as_token_id=request.return_tokens_as_token_ids,
                )
            else:
                logprobs = None

            if self.use_harmony:
                # Use upstream's HarmonyParser (inherited as self.parser_cls for
                # gpt_oss/harmony models) instead of vendoring a copy of the
                # pre-refactor parse_chat_output. We take only reasoning+content;
                # tool calls are extracted by omni's own path below.
                if self.parser_cls is not None:
                    parser = self.parser_cls(tokenizer, request.tools)
                    reasoning, content, _ = parser.parse(
                        "",
                        request,
                        model_output_token_ids=token_ids,
                    )
                else:
                    reasoning, content = None, None
                if not request.include_reasoning:
                    reasoning = None

                if self.parser_cls is not None and self.parser_cls.tool_parser_cls is not None:
                    tool_parser = self.parser_cls.tool_parser_cls(tokenizer, request.tools)
                    # NOTE: We use token_ids for openai tool parser
                    tool_call_info = tool_parser.extract_tool_calls(
                        "",
                        request=request,
                        token_ids=token_ids,  # type: ignore
                    )
                    content = tool_call_info.content
                    message = ChatMessage(
                        role=role,
                        reasoning=reasoning,
                        content=content,
                        tool_calls=tool_call_info.tool_calls,
                    )
                else:
                    message = ChatMessage(
                        role=role,
                        reasoning=reasoning,
                        content=content,
                    )

                choice_data = ChatCompletionResponseChoice(
                    index=output.index,
                    message=message,
                    logprobs=logprobs,
                    finish_reason=(
                        "tool_calls"
                        if (tool_call_info is not None and tool_call_info.tools_called)
                        else (output.finish_reason if output.finish_reason else "stop")
                    ),
                    stop_reason=output.stop_reason,
                    weight_versions=(
                        getattr(output, "weight_versions", None) if request.return_weight_versions else None
                    ),
                )
                choices.append(choice_data)
                continue

            if reasoning_parser:
                # If the reasoning parser is enabled,
                # tool calls are extracted exclusively from the content.
                reasoning, content = reasoning_parser.extract_reasoning(output.text, request=request)
                if not request.include_reasoning:
                    reasoning = None
            else:
                reasoning = None
                content = output.text

            # if auto tools are not enabled, and a named tool choice using
            #   outlines is not being used
            if (not self.enable_auto_tools or self.parser_cls is None or self.parser_cls.tool_parser_cls is None) and (
                not isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam)
                and request.tool_choice != "required"
            ):
                message = ChatMessage(role=role, reasoning=reasoning, content=content)

            # if the request uses tools and specified a tool choice
            elif (
                type(request.tool_choice) is ChatCompletionNamedToolChoiceParam
                and self._tool_parser_supports_required_and_named()
            ):
                tool_call_class = MistralToolCall if isinstance(tokenizer, MistralTokenizer) else ToolCall
                message = ChatMessage(
                    role=role,
                    reasoning=reasoning,
                    content="",
                    tool_calls=[
                        tool_call_class(
                            function=FunctionCall(
                                name=request.tool_choice.function.name,
                                arguments=content,
                            )
                        )
                    ]
                    if content is not None or not self._is_audio_only_tool_request(request)
                    else [],
                )

            elif request.tool_choice == "required" and self._tool_parser_supports_required_and_named():
                tool_call_class = MistralToolCall if isinstance(tokenizer, MistralTokenizer) else ToolCall

                # the fields of FunctionDefinition are a superset of the
                # tool call outputs and can be used for parsing
                tool_calls: list[FunctionDefinition] = []
                try:
                    tool_calls = TypeAdapter(list[FunctionDefinition]).validate_json(content or "")
                except ValidationError:
                    if not self._is_audio_only_tool_request(request):
                        raise
                tool_call_ids = []
                for tool_call in tool_calls:
                    tool_call_ids.append(
                        make_tool_call_id(
                            id_type=self.tool_call_id_type,
                            func_name=tool_call.name,
                            idx=history_tool_call_cnt,
                        )
                    )
                    history_tool_call_cnt += 1
                message = ChatMessage(
                    role=role,
                    content="",
                    tool_calls=[
                        tool_call_class(
                            id=tool_call_ids[i],
                            function=FunctionCall(
                                name=tool_call.name,
                                arguments=json.dumps(tool_call.parameters, ensure_ascii=False),
                            ),
                        )
                        for i, tool_call in enumerate(tool_calls)
                    ],
                    reasoning=reasoning,
                )

            # if the request doesn't use tool choice
            # OR specifies to not use a tool
            elif not request.tool_choice or request.tool_choice == "none":
                message = ChatMessage(role=role, reasoning=reasoning, content=content)

            elif self._should_use_tool_parser(request):
                try:
                    tool_parser = self.parser_cls.tool_parser_cls(tokenizer, request.tools)
                except RuntimeError as e:
                    logger.exception("Error in tool parser creation.")
                    return self.create_error_response(e)

                tool_call_info = tool_parser.extract_tool_calls(content if content is not None else "", request=request)
                if tool_call_info.tools_called:
                    tool_calls = tool_call_info.tool_calls
                    if tool_calls and isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam):
                        named_tool = request.tool_choice.function.name
                        call = self._select_named_tool_call(tool_calls, named_tool, output.finish_reason)
                        tool_calls = [call] if call else []
                    message = ChatMessage(
                        role=role,
                        reasoning=reasoning,
                        content=tool_call_info.content,
                        tool_calls=tool_calls,
                    )

                else:
                    # FOR NOW make it a chat message; we will have to detect
                    # the type to make it later.
                    ret_content = content

                    # try to use content return from tool parser first,
                    # tool parser may do some modify for the content.
                    if tool_call_info.content and len(tool_call_info.content) > 0:
                        ret_content = tool_call_info.content
                    message = ChatMessage(
                        role=role,
                        reasoning=reasoning,
                        content=ret_content,
                    )

            # undetermined case that is still important to handle
            else:
                logger.error(
                    "Error in chat_completion_full_generator - cannot determine if tools should be extracted. "
                    "Returning a standard chat completion."
                )
                message = ChatMessage(role=role, reasoning=reasoning, content=content)

            message.tool_calls = maybe_filter_parallel_tool_calls(message.tool_calls, request)
            choice_data = ChatCompletionResponseChoice(
                index=output.index,
                message=message,
                logprobs=logprobs,
                finish_reason=resolve_finish_reason(output.finish_reason, request, bool(message.tool_calls)),
                stop_reason=output.stop_reason,
                token_ids=(as_list(output.token_ids) if request.return_token_ids else None),
                weight_versions=(getattr(output, "weight_versions", None) if request.return_weight_versions else None),
            )
            choices.append(choice_data)

        if request.echo and not self._is_audio_only_tool_request(request):
            last_msg_content: str | list[dict[str, str]] = ""
            if conversation and "content" in conversation[-1] and conversation[-1].get("role") == role:
                last_msg_content = conversation[-1]["content"] or ""
            if isinstance(last_msg_content, list):
                last_msg_content = "\n".join(msg["text"] for msg in last_msg_content)

            for choice in choices:
                full_message = last_msg_content + (choice.message.content or "")
                choice.message.content = full_message

        assert final_res.prompt_token_ids is not None
        num_prompt_tokens = len(final_res.prompt_token_ids)
        if final_res.encoder_prompt_token_ids is not None:
            num_prompt_tokens += len(final_res.encoder_prompt_token_ids)
        num_generated_tokens = sum(len(output.token_ids) for output in final_res.outputs)
        usage = UsageInfo(
            prompt_tokens=num_prompt_tokens,
            completion_tokens=num_generated_tokens,
            total_tokens=num_prompt_tokens + num_generated_tokens,
        )
        usage.prompt_tokens_details = _make_prompt_tokens_details(
            self.enable_prompt_tokens_details,
            final_res.num_cached_tokens,
            final_res.num_cache_creation_tokens,
            mm_token_counts,
        )

        prompt_logprobs = clamp_prompt_logprobs(final_res.prompt_logprobs)
        prompt_token_ids = final_res.prompt_token_ids if request.return_token_ids else None
        kv_transfer_params = final_res.kv_transfer_params

        return choices, usage, prompt_logprobs, prompt_token_ids, kv_transfer_params

    def _merge_audio_choices(
        self,
        choices: list[ChatCompletionResponseChoice],
        audio_choices: list[OmniChatCompletionResponseChoice],
        *,
        audio_only: bool = False,
    ) -> list[ChatCompletionResponseChoice]:
        """Fold audio outputs into the matching text choice (#7376).

        A non-streaming chat request with ``modalities=["text", "audio"]``
        produces two final outputs (text and audio) whose entries share the
        same output index. Appending both as separate choices yields
        duplicate ``index`` values, and clients that read ``choices[0]``
        never see the audio. Merge the audio object and its metadata into
        the choice with the matching index; audio-only requests (no text
        choice) keep the standalone audio choice.
        """
        for audio_choice in audio_choices:
            for i, existing in enumerate(choices):
                if existing.index != audio_choice.index:
                    continue
                merged = OmniChatCompletionResponseChoice(
                    **existing.model_dump(exclude={"message"}),
                    message=existing.message,
                    audio_metadata=audio_choice.audio_metadata,
                )
                merged.message.audio = audio_choice.message.audio
                if audio_only:
                    if audio_choice.finish_reason == "abort":
                        merged.finish_reason = "abort"
                    elif audio_choice.finish_reason == "length" and merged.finish_reason in (None, "stop"):
                        merged.finish_reason = "length"
                choices[i] = merged
                break
            else:
                choices.append(audio_choice)
        return choices

    def _create_audio_choice(
        self,
        omni_outputs: OmniRequestOutput,
        role: str,
        request: ChatCompletionRequest,
        stream: bool = False,
        wav_header_sent: set[int] | None = None,
    ) -> tuple[
        list[ChatCompletionResponseChoice] | list[ChatCompletionResponseStreamChoice] | ErrorResponse,
        set[int],
    ]:
        """Encode audio and report WAV headers. Full responses validate empty choices after tool parsing."""
        choices: list[ChatCompletionResponseChoice] = []
        stream_choices: list[ChatCompletionResponseStreamChoice] = []
        header_emitted_indices: set[int] = set()
        if wav_header_sent is None:
            wav_header_sent = set()
        # OMNI: Access multimodal_output from each CompletionOutput, not from RequestOutput
        # Reference: examples/offline_inference/qwen3_omni/end2end.py line 421
        for output in omni_outputs.outputs:
            mm_output = getattr(output, "multimodal_output", None) or {}
            # Waveform producers use (..., channels, samples). A producer using
            # (..., samples, channels) must declare it, since e.g. (2, 1) can
            # represent either a stereo frame or two mono samples.
            audio_layout = mm_output.get("audio_layout", "channels_first")
            if audio_layout not in ("channels_first", "channels_last"):
                return self._create_error_response(f"Invalid audio layout '{audio_layout}'."), set()
            audio_data = mm_output.get("audio")
            if isinstance(audio_data, list):
                if not audio_data:
                    audio_tensor = None
                elif stream:
                    audio_tensor = audio_data[-1]
                else:
                    time_axis = -2 if audio_layout == "channels_last" and audio_data[0].ndim > 1 else -1
                    audio_tensor = torch.cat(audio_data, dim=time_axis)
            else:
                audio_tensor = audio_data
            if audio_tensor is None or audio_tensor.numel() == 0:
                if not stream:
                    if output.finish_reason == "abort":
                        return self._create_error_response(
                            "Audio generation completed but no audio was produced."
                        ), set()
                    continue
                # Metadata-only and zero-size waveforms must not consume this
                # choice's WAV header, but still participate in finish handling.
                stream_choices.append(
                    ChatCompletionResponseStreamChoice(
                        index=output.index,
                        delta=DeltaMessage(role=role, content=""),
                        logprobs=None,
                        finish_reason=output.finish_reason,
                        stop_reason=output.stop_reason,
                        token_ids=(as_list(output.token_ids) if request.return_token_ids else None),
                    )
                )
                continue
            audio_tensor = audio_tensor.detach().cpu().float().numpy()

            # Remove singleton batch axes, then the channels-first mono axis.
            # A channels-last first axis is time and may contain just one frame.
            while audio_tensor.ndim > 2 and audio_tensor.shape[0] == 1:
                audio_tensor = audio_tensor.squeeze(axis=0)
            if audio_layout == "channels_first" and audio_tensor.ndim == 2 and audio_tensor.shape[0] == 1:
                audio_tensor = audio_tensor.squeeze(axis=0)

            # Prefer the talker-reported sample rate when present. Qwen3-Omni
            # omits "sr" and runs at 24kHz; Ming-flash-omni surfaces a 44.1kHz
            # AudioVAE rate via multimodal_output["sr"].
            sr_raw = mm_output.get("sr")
            if isinstance(sr_raw, (list, tuple)):
                sr_raw = next((item for item in sr_raw if item is not None), None)
            if sr_raw is None:
                sample_rate = 24000
            elif hasattr(sr_raw, "item"):
                sample_rate = int(sr_raw.item())
            else:
                sample_rate = int(sr_raw)

            audio_format = self._resolve_audio_format(request)
            if isinstance(audio_format, ErrorResponse):
                return audio_format, set()

            stream_wav = stream and audio_format == "wav"
            audio_request = CreateAudio(
                audio_tensor=audio_tensor,
                audio_layout=audio_layout,
                sample_rate=sample_rate,
                response_format="pcm" if stream_wav else audio_format,
                speed=1.0,
                base64_encode=not stream_wav,
            )
            audio_response: AudioResponse = self.create_audio(audio_request)

            if stream_wav:
                # Stream a separate WAV file for each choice. Empty PCM must
                # leave that choice's header available for its first waveform.
                pcm_bytes = audio_response.audio_data
                assert isinstance(pcm_bytes, bytes)
                if pcm_bytes and output.index not in wav_header_sent:
                    audio_metadata = audio_response.audio_metadata
                    assert audio_metadata is not None
                    pcm_bytes = (
                        create_wav_header(
                            sample_rate=audio_metadata.sample_rate_hz,
                            num_channels=audio_metadata.channels,
                            bits_per_sample=16,
                        )
                        + pcm_bytes
                    )
                    header_emitted_indices.add(output.index)
                audio_base64 = base64.b64encode(pcm_bytes).decode("utf-8")
                if audio_response.audio_metadata is not None:
                    audio_response.audio_metadata = audio_response.audio_metadata.model_copy(update={"format": "wav"})
            else:
                encoded_audio = audio_response.audio_data
                assert isinstance(encoded_audio, str)
                audio_base64 = encoded_audio

            if stream:
                stream_choices.append(
                    OmniChatCompletionResponseStreamChoice(
                        index=output.index,
                        delta=DeltaMessage(role=role, content=audio_base64),
                        audio_metadata=audio_response.audio_metadata,
                        logprobs=None,
                        finish_reason=output.finish_reason,
                        stop_reason=output.stop_reason,
                        token_ids=(as_list(output.token_ids) if request.return_token_ids else None),
                    )
                )
            else:
                audio_obj = OpenAIChatCompletionAudio(
                    id=f"audio-{uuid.uuid4().hex[:16]}",
                    data=audio_base64,
                    expires_at=int((datetime.now(timezone.utc) + timedelta(hours=24)).timestamp()),
                    transcript="",
                )
                choices.append(
                    OmniChatCompletionResponseChoice(
                        index=output.index,
                        message=ChatMessage(role=role, audio=audio_obj),
                        audio_metadata=audio_response.audio_metadata,
                        logprobs=None,
                        finish_reason="stop",
                        stop_reason=output.stop_reason,
                    )
                )
        if stream:
            return stream_choices, header_emitted_indices
        return choices, header_emitted_indices

    def _create_image_choice(
        self, omni_outputs: OmniRequestOutput, role: str, request: ChatCompletionRequest, stream: bool = False
    ):
        """Create chat completion response choices for image output.

        Converts image tensor or PIL Image output from diffusion models
        into base64-encoded image data for API response.

        Args:
            omni_outputs: Output containing image data from diffusion stage
            role: The role for the response message (e.g., "assistant")

        Returns:
            List of ChatCompletionResponseChoice with image content
        """
        from PIL import Image

        choices: list[ChatCompletionResponseChoice] = []

        # Handle profiling data
        stage_durations = omni_outputs.stage_durations
        peak_memory_mb = omni_outputs.peak_memory_mb

        # Handle different image output formats
        images = []

        # First check omni_outputs.images directly (for diffusion mode via from_diffusion)
        if omni_outputs.images:
            images = omni_outputs.images
        # Fall back to completion outputs for pipeline mode (multimodal_output
        # is attached to CompletionOutput by AR stages).
        elif omni_outputs.outputs:
            completion_output = omni_outputs.outputs[0]
            final_res = omni_outputs
            if hasattr(completion_output, "multimodal_output") and completion_output.multimodal_output:
                image_data = completion_output.multimodal_output.get("image")
                if image_data is not None:
                    if isinstance(image_data, Image.Image):
                        images.append(image_data)
                    elif hasattr(image_data, "cpu"):  # Tensor
                        import numpy as np

                        # Convert tensor to PIL Image
                        img_array = image_data.float().detach().cpu().numpy()
                        # Handle different tensor formats (CHW -> HWC)
                        if img_array.ndim == 3 and img_array.shape[0] in [1, 3, 4]:
                            img_array = np.transpose(img_array, (1, 2, 0))
                        # Normalize to 0-255
                        if img_array.max() <= 1.0:
                            img_array = (img_array * 255).astype(np.uint8)
                        else:
                            img_array = img_array.astype(np.uint8)
                        # Handle grayscale
                        if img_array.ndim == 2:
                            images.append(Image.fromarray(img_array, mode="L"))
                        elif img_array.shape[-1] == 1:
                            images.append(Image.fromarray(img_array.squeeze(-1), mode="L"))
                        elif img_array.shape[-1] == 3:
                            images.append(Image.fromarray(img_array, mode="RGB"))
                        elif img_array.shape[-1] == 4:
                            images.append(Image.fromarray(img_array, mode="RGBA"))
            elif hasattr(final_res, "images") and final_res.images:
                images = final_res.images

        # Convert images to base64
        image_contents = []
        output_compression = request.output_compression if isinstance(request, OmniChatCompletionRequest) else None
        for img in images:
            img_base64 = encode_image_base64(img, output_compression=output_compression)
            image_contents.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_base64}",
                    },
                    "stage_durations": stage_durations,
                    "peak_memory_mb": peak_memory_mb,
                }
            )

        # Create message content
        if len(image_contents) == 1:
            content = image_contents
        elif len(image_contents) > 1:
            content = image_contents
        else:
            content = [{"type": "text", "text": "Image generation completed but no images were produced."}]

        # Create response choice
        # Use model_construct to bypass validation for multimodal content
        # (ChatMessage.content only accepts str, but we need list for images)
        # Then use object.__setattr__ to directly set the field, bypassing Pydantic's type checking
        import warnings as warnings_module

        with warnings_module.catch_warnings():
            warnings_module.filterwarnings("ignore", category=UserWarning, module="pydantic")
            message = ChatMessage.model_construct(role=role)
            object.__setattr__(message, "content", content)
            # Mark content as set in fields_set to ensure proper serialization
            if hasattr(message, "__pydantic_fields_set__"):
                message.__pydantic_fields_set__.add("content")
        choice_data = ChatCompletionResponseChoice(
            index=0,
            message=message,
            logprobs=None,
            finish_reason="stop",
            stop_reason=None,
        )
        choices.append(choice_data)

        return choices

    # ==================== Diffusion Mode Methods ====================
    def _build_multistage_generation_inputs(
        self,
        *,
        engine: AsyncOmni,
        prompt: str,
        extra_body: dict[str, Any],
        reference_images: list[Image.Image],
        gen_params: OmniDiffusionSamplingParams,
        tokenizer: Any = None,
    ) -> tuple[OmniTextPrompt, list[Any]]:
        """Build the shared multistage generation prompt and stage params."""
        stage_configs = getattr(engine, "stage_configs", None) or []
        default_params_list = get_default_sampling_params_list(engine)

        height = gen_params.height
        width = gen_params.width
        seed = gen_params.seed
        generator_device = gen_params.generator_device
        num_outputs_per_prompt = extra_body.get("num_outputs_per_prompt")
        num_inference_steps = extra_body.get("num_inference_steps")
        quality = extra_body.get("quality")
        guidance_scale = extra_body.get("guidance_scale")
        true_cfg_scale = extra_body.get("true_cfg_scale", extra_body.get("cfg_scale"))
        negative_prompt = extra_body.get("negative_prompt")
        num_frames = extra_body.get("num_frames")
        guidance_scale_2 = extra_body.get("guidance_scale_2")
        lora_body = extra_body.get("lora")
        layers = extra_body.get("layers")
        resolution = extra_body.get("resolution")
        bot_task = extra_body.get("bot_task")
        use_system_prompt = extra_body.get("use_system_prompt") or extra_body.get("sys_type")
        custom_system_prompt = extra_body.get("system_prompt")

        engine_prompt_data: dict[str, Any] | None = None
        modalities = ["image"]
        if reference_images:
            if len(reference_images) == 1:
                engine_prompt_data = {"img2img": reference_images[0]}
                modalities = ["img2img"]
            else:
                engine_prompt_data = {"image": reference_images}

        ar_prompt_info: dict[str, Any] | None = None
        model_class_name = self._resolve_multistage_model_class_name(engine)
        # Topology-independent: dispatch is by resolved model class, not by
        # stage_type. The registry returns the prompt untouched for models
        # without a text_to_image_prompt_builder, and #7134 migrates
        # MammothModa2's DiT to a classical "diffusion" stage while still
        # needing this AR envelope, so gating on "no diffusion stage present"
        # would silently skip the builder after that migration.
        if (
            model_class_name is not None
            and not reference_images
            and bot_task is None
            and use_system_prompt is None
            and custom_system_prompt is None
        ):
            model_t2i_prompt = build_text_to_image_prompt(
                model_class_name,
                {"prompt": prompt, "negative_prompt": negative_prompt},
                height=height,
                width=width,
            )
            if model_t2i_prompt is not None and model_t2i_prompt.get("prompt") != prompt:
                prompt = model_t2i_prompt["prompt"]
                ar_prompt_info = model_t2i_prompt.get("additional_information")

        prompt_token_ids: list[int] | None = None
        system_prompt_type: str | None = None
        build_kwargs: dict[str, Any] = {}
        ar_stop_token_ids: list[int] | None = None
        comprehension_idx = self._find_comprehension_stage_index(stage_configs)
        get_pd_pair = getattr(engine, "_get_pd_separation_pair", None)
        pd_pair = get_pd_pair() if callable(get_pd_pair) else getattr(engine, "_pd_separation_pair", None)
        ar_seed_indices: set[int] = set()
        if comprehension_idx is not None:
            ar_seed_indices.add(comprehension_idx)
        if pd_pair is not None and pd_pair[0] == comprehension_idx:
            ar_seed_indices.add(pd_pair[1])
        # Models that return prompt-grid information also budget stage 0,
        # even when that stage is not the comprehension stage.
        ar_budget_indices = set(ar_seed_indices)
        if ar_prompt_info is not None:
            ar_budget_indices.add(0)
        # HunyuanImage3's DiT always applies its chat template.  Building the
        # AR prompt from that same template only when extra_body carries a
        # prompt knob left the default (plain T2I) path tokenized as raw text,
        # so AR lacked the BOS/system/user prefix and could not match the DiT
        # layout or its transferred KV.  Build the default Hunyuan prompt for
        # PD requests too; non-PD keeps its existing default tokenization when
        # no prompt knob is provided.
        hunyuan_model_class = model_class_name in (
            "HunyuanImage3ForCausalMM",
            "HunyuanImage3Pipeline",
        )
        hunyuan_default_prompt = (
            hunyuan_model_class and tokenizer is not None and pd_pair is not None and pd_pair[0] == comprehension_idx
        )
        pd_request_overrides = pd_pair is not None or hunyuan_model_class
        # Explicit stop_token_ids replace Hunyuan's model-derived stops.  This
        # is the opt-out needed by fixed-length/throughput runs
        # (``stop_token_ids=[]``); normal requests keep the ratio/<answer>
        # stops selected by the prompt builder.
        if (
            hunyuan_model_class
            and isinstance(extra_body, dict)
            and isinstance(extra_body.get("stop_token_ids"), (list, tuple))
        ):
            ar_stop_token_ids = [int(token_id) for token_id in extra_body["stop_token_ids"]]

        if (
            bot_task is not None
            or use_system_prompt is not None
            or custom_system_prompt is not None
            or hunyuan_default_prompt
        ):
            from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import (
                build_prompt,
                build_prompt_tokens,
                resolve_stop_token_ids,
            )

            build_kwargs = {
                "task": "it2i" if reference_images else "t2i",
                "sys_type": use_system_prompt,
                "custom_system_prompt": custom_system_prompt,
                "num_images": len(reference_images) if reference_images else 1,
            }

            if bot_task is not None:
                build_kwargs["bot_task"] = bot_task
            elif "bot_task" in extra_body:
                # Explicit None from the caller is plain-mode; omitted lets
                # each task fall back to its default trigger.
                build_kwargs["bot_task"] = extra_body["bot_task"]
            if tokenizer is not None:
                # Feed segment-tokenized prompt_token_ids so AR matches HF
                # apply_chat_template byte-for-byte (engine BPE would merge
                # across template boundaries, e.g. "。\n\n" -> single id).
                result = build_prompt_tokens(prompt, tokenizer, **build_kwargs)
                prompt_token_ids = result.token_ids
                system_prompt_type = result.system_prompt_type
            else:
                prompt = build_prompt(prompt, **build_kwargs)
            if reference_images and len(reference_images) == 1:
                engine_prompt_data = {"image": reference_images[0]}
                modalities = ["image"]

            ar_task = "it2i" if reference_images else "t2i"
            # ar_image_size: None -> need_ratio=True (AR predicts ratio);
            # explicit size -> need_ratio=False (AR stops at terminator).
            ar_image_size: str | None = None
            if height is not None and width is not None:
                ar_image_size = f"{width}x{height}"
            # Keep stop-token resolution aligned with the prompt builder's
            # per-task bot_task default (plain T2I, ``think`` for image
            # editing), unless the caller already supplied an explicit list.
            if ar_stop_token_ids is None:
                ar_stop_kwargs: dict[str, Any] = {}
                if "bot_task" in build_kwargs:
                    ar_stop_kwargs["bot_task"] = build_kwargs["bot_task"]
                ar_stop_token_ids = resolve_stop_token_ids(
                    task=ar_task,
                    tokenizer=tokenizer,
                    image_size=ar_image_size,
                    **ar_stop_kwargs,
                )

        engine_prompt: OmniTextPrompt = OmniTextPrompt(prompt=prompt)
        if prompt_token_ids is not None:
            engine_prompt["prompt_token_ids"] = prompt_token_ids
        if system_prompt_type is not None:
            engine_prompt["use_system_prompt"] = system_prompt_type
        # Forward the bot_task that selected prompt_token_ids. `dynamic`
        # resolves its system prompt from this value; omitting it makes the
        # DiT rebuild a different prefix from the one AR tokenized. Match the
        # prompt builder's per-task default: image editing defaults to
        # "think", text-to-image defaults to plain (no bot_task).
        if hunyuan_model_class and build_kwargs:
            effective_bot_task = build_kwargs.get("bot_task", "think" if reference_images else None)
            if effective_bot_task is not None:
                engine_prompt["bot_task"] = effective_bot_task
        # DiT's get_system_prompt(use_system_prompt, "image", system_prompt) reads
        # this; omitting it makes sys_type=custom yield an empty DiT prefix.
        if custom_system_prompt is not None:
            engine_prompt["system_prompt"] = custom_system_prompt
        engine_prompt["modalities"] = modalities
        if negative_prompt is not None:
            engine_prompt["negative_prompt"] = negative_prompt
        if ar_prompt_info is not None:
            engine_prompt["additional_information"] = ar_prompt_info

        mm_processor_kwargs: dict[str, Any] = {}
        if height is not None:
            mm_processor_kwargs["target_h"] = height
        if width is not None:
            mm_processor_kwargs["target_w"] = width
        if seed is not None and engine_prompt_data is not None:
            mm_processor_kwargs["vae_generator_seed"] = int(seed)
        # Always pass the output modalities to the MM processor, as the chat
        # image-generation path does, so model-specific processors (e.g.
        # Ming-Image) can detect image-generation requests and apply their
        # image-generation template. This must not depend on size or seed:
        # /v1/images/generations without ``size`` and /v1/images/edits with
        # ``size=auto`` carry neither.
        mm_processor_kwargs["modalities"] = list(modalities)
        engine_prompt["mm_processor_kwargs"] = mm_processor_kwargs
        if engine_prompt_data is not None:
            engine_prompt["multi_modal_data"] = engine_prompt_data

        sampling_params_list = build_stage_sampling_params_list(
            stage_configs,
            default_params_list,
            diffusion_params=gen_params,
        )
        request_max_tokens = None
        if isinstance(extra_body, dict):
            request_max_tokens = extra_body.get("max_tokens")
            if request_max_tokens is None:
                extra_params = extra_body.get("extra_params")
                if isinstance(extra_params, dict):
                    request_max_tokens = extra_params.get("max_tokens")
        for idx, stage_cfg in enumerate(stage_configs):
            stage_type = get_stage_type(stage_cfg)
            default_stage_params = sampling_params_list[idx]

            # AR stop tokens: use stage_type=="llm" instead of comprehension_idx
            # (None for DictConfig where is_comprehension is nested in engine_args).
            if stage_type == "llm" and ar_stop_token_ids is not None:
                setattr(default_stage_params, "stop_token_ids", ar_stop_token_ids)

            # A prompt-grid budget (below) is request-specific; the builder
            # cap later in this iteration only applies when it did not fire.
            ar_budget_applied = False
            # An explicit request max_tokens applies to Hunyuan/PD AR stages,
            # independent of prompt-grid envelopes.
            if (
                pd_request_overrides
                and request_max_tokens is not None
                and str(request_max_tokens).strip() != ""
                and stage_type == "llm"
                and idx in ar_budget_indices
                and hasattr(default_stage_params, "max_tokens")
            ):
                try:
                    request_max_tokens = int(request_max_tokens)
                except (TypeError, ValueError):
                    raise ValueError("max_tokens must be a positive integer") from None
                if request_max_tokens < 1:
                    raise ValueError("max_tokens must be a positive integer")
                default_stage_params.max_tokens = request_max_tokens
                ar_budget_applied = True
            if stage_type == "llm" and idx == 0 and ar_prompt_info is not None:
                if should_init_extra_args_for_non_diffusion_stages(model_class_name):
                    extra_args = getattr(default_stage_params, "extra_args", None)
                    if extra_args is None:
                        extra_args = {}
                        default_stage_params.extra_args = extra_args
                    apply_declared_extra_args(
                        default_stage_params,
                        self._get_diffusion_extra_body_params(),
                        extra_body,
                    )
                    seed_for_ar = extra_body.get("seed")
                    if seed_for_ar is not None and hasattr(default_stage_params, "seed"):
                        default_stage_params.seed = seed_for_ar
                ar_width = int((ar_prompt_info.get("ar_width") or [0])[0])
                ar_height = int((ar_prompt_info.get("ar_height") or [0])[0])
                ar_grid_budget = ar_grid_max_tokens(ar_width, ar_height)
                if not ar_budget_applied and ar_grid_budget is not None and hasattr(default_stage_params, "max_tokens"):
                    default_stage_params.max_tokens = ar_grid_budget
                    ar_budget_applied = True

            # GLM-Image-style AR stages stop at the grid's exact token budget
            # instead of running every request to the deploy-YAML max_tokens
            # ceiling (see _cap_ar_stage_max_tokens). Skipped when the
            # prompt-grid budget above already set one.
            if not ar_budget_applied:
                self._cap_ar_stage_max_tokens(
                    engine,
                    sampling_params_list,
                    idx if stage_type == "llm" and idx == 0 else None,
                    height,
                    width,
                    is_i2i=bool(reference_images),
                )

            if idx in ar_seed_indices and seed is not None and hasattr(default_stage_params, "seed"):
                default_stage_params.seed = seed
            # Mirror the client sampling intent onto Hunyuan/PD AR stages.
            # Random AR streams stay reproducible across the P->D split: v0.34
            # MRv2 samples with a (seed, pos) Philox stream, and both sides
            # share the seed and a position-continuous sampling history.
            _ar_temp = extra_body.get("temperature")
            if _ar_temp is None:
                _ar_ep = extra_body.get("extra_params")
                if isinstance(_ar_ep, dict):
                    _ar_temp = _ar_ep.get("temperature")
            if (
                pd_request_overrides
                and _ar_temp is not None
                and idx in ar_seed_indices
                and hasattr(default_stage_params, "temperature")
            ):
                try:
                    _ar_temp = float(_ar_temp)
                except (TypeError, ValueError):
                    raise ValueError("temperature must be a finite non-negative number") from None
                if not math.isfinite(_ar_temp) or _ar_temp < 0:
                    raise ValueError("temperature must be a finite non-negative number")
                default_stage_params.temperature = _ar_temp
                if _ar_temp <= 1e-5:
                    # Match SamplingParams.__post_init__'s greedy invariant.
                    default_stage_params.top_p = 1.0
                    default_stage_params.top_k = 0
                    default_stage_params.min_p = 0.0

            # Inject target_h/w into AR stage for M-RoPE position pre-computation
            # (e.g. GLM-Image). max_tokens is the deploy default unless a request
            # budget was applied above.
            if comprehension_idx is not None and idx == comprehension_idx and height is not None and width is not None:
                extra_args = getattr(default_stage_params, "extra_args", None)
                if extra_args is None:
                    extra_args = {}
                    default_stage_params.extra_args = extra_args
                extra_args["target_h"] = int(height)
                extra_args["target_w"] = int(width)

            if stage_type == "diffusion":
                self._set_if_supported(
                    default_stage_params,
                    height=height,
                    width=width,
                    seed=seed,
                    generator_device=generator_device,
                    num_outputs_per_prompt=num_outputs_per_prompt,
                    quality=quality,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    true_cfg_scale=true_cfg_scale,
                    num_frames=num_frames,
                    guidance_scale_2=guidance_scale_2,
                    layers=layers,
                    resolution=resolution,
                )
                apply_declared_extra_args(
                    default_stage_params,
                    self._get_diffusion_extra_body_params(),
                    extra_body,
                )
                if lora_body and isinstance(lora_body, (dict, list)):
                    try:
                        lora_reqs, lora_scales = parse_lora_requests(lora_body)
                        if lora_reqs and lora_scales is not None:
                            default_stage_params.lora_request = lora_reqs
                            default_stage_params.lora_scale = lora_scales
                    except Exception as e:  # pragma: no cover - safeguard
                        logger.warning("Failed to parse LoRA request: %s", e)
            elif stage_type == "llm" and idx > 0 and is_image_generation_stage(stage_cfg):
                if num_outputs_per_prompt is not None and num_outputs_per_prompt > 1:
                    raise ValueError(
                        "n > 1 is not supported for image generation stages "
                        "served on the LLM path; each request produces "
                        "exactly one image"
                    )
                self._set_if_supported(
                    default_stage_params,
                    height=height,
                    width=width,
                    seed=seed,
                    generator_device=generator_device,
                )
                apply_declared_extra_args(
                    default_stage_params,
                    self._get_diffusion_extra_body_params(),
                    extra_body,
                )

        return engine_prompt, sampling_params_list

    @staticmethod
    def _snapshot_edit_reference(image: Image.Image) -> Image.Image:
        """Detach the current frame with the same pixels and metadata as the edit PNG."""
        image.load()
        # Saving a single PNG drops JPEG density and WebP animation metadata.
        # Pillow also populates the animation fields for single-frame WebP.
        if image.mode in ("L", "LA", "RGB", "RGBA") and image.info.keys() <= {
            "jfif",
            "jfif_version",
            "jfif_unit",
            "jfif_density",
            "dpi",
            "loop",
            "background",
            "timestamp",
            "duration",
        }:
            frame = image.copy()
            frame.info.clear()
            frame.format = "PNG"
            return frame

        # Let Pillow handle palette depths, transparency, profiles and uncommon modes.
        with BytesIO() as buffer:
            image.save(buffer, format="PNG", compress_level=0)
            buffer.seek(0)
            frame = open_image(buffer)
            frame.load()
            return frame

    def _prepare_diffusion_image_request(
        self,
        *,
        prompt: str,
        extra_body: dict[str, Any] | None = None,
        reference_images: Sequence[str | Image.Image] | None = None,
    ) -> tuple[Any, OmniTextPrompt, OmniDiffusionSamplingParams, list[Image.Image]] | ErrorResponse:
        if extra_body is None:
            extra_body = {}
        if reference_images is None:
            reference_images = []

        engine = self._diffusion_engine if self._diffusion_engine is not None else self.engine_client

        height, width = self._resolve_height_width_from_extra_body(extra_body)

        seed = extra_body.get("seed")
        generator_device = extra_body.get("generator_device")
        negative_prompt = extra_body.get("negative_prompt")
        lora_body = extra_body.get("lora")

        pil_images: list[Image.Image] = []
        for reference in reference_images:
            if isinstance(reference, Image.Image):
                pil_images.append(self._snapshot_edit_reference(reference))
                continue
            try:
                img_bytes = base64.b64decode(reference)
                pil_images.append(open_image(BytesIO(img_bytes)))
            except Exception as e:
                logger.warning("Failed to decode reference image: %s", e)

        stage_configs = getattr(engine, "stage_configs", None) or []
        if len(stage_configs) > 1:
            # Multi-stage requests merge explicit fields into each stage's own defaults.
            gen_params = OmniDiffusionSamplingParams()
        else:
            gen_params = resolve_diffusion_sampling_params(get_default_sampling_params_list(engine))
        self._set_if_supported(
            gen_params,
            height=height,
            width=width,
            seed=seed,
            num_outputs_per_prompt=extra_body.get("num_outputs_per_prompt"),
            generator_device=generator_device,
            quality=extra_body.get("quality"),
            num_inference_steps=extra_body.get("num_inference_steps"),
            guidance_scale=extra_body.get("guidance_scale"),
            true_cfg_scale=extra_body.get("true_cfg_scale", extra_body.get("cfg_scale")),
            num_frames=extra_body.get("num_frames"),
            guidance_scale_2=extra_body.get("guidance_scale_2"),
            layers=extra_body.get("layers"),
            resolution=extra_body.get("resolution"),
            strength=extra_body.get("strength"),
            sigmas=extra_body.get("sigmas"),
        )

        if lora_body and isinstance(lora_body, (dict, list)):
            try:
                lora_reqs, lora_scales = parse_lora_requests(lora_body)
                if lora_reqs and lora_scales is not None:
                    gen_params.lora_request = lora_reqs
                    gen_params.lora_scale = lora_scales
            except Exception as e:  # pragma: no cover - safeguard
                logger.warning("Failed to parse LoRA request: %s", e)

        gen_prompt: OmniTextPrompt = OmniTextPrompt(
            prompt=prompt,
            modalities=["image"],
        )
        if negative_prompt is not None:
            gen_prompt["negative_prompt"] = negative_prompt
        if pil_images:
            if len(pil_images) == 1:
                gen_prompt["multi_modal_data"] = {"image": pil_images[0]}
            else:
                od_config = getattr(engine, "od_config", None)
                supports_multimodal_inputs = getattr(od_config, "supports_multimodal_inputs", False)
                if od_config is None:
                    supports_multimodal_inputs = True
                if supports_multimodal_inputs:
                    gen_prompt["multi_modal_data"] = {"image": pil_images}
                else:
                    return self._create_error_response(
                        "Multiple input images are not supported by the current diffusion model. "
                        "For multi-image editing, start the server with Qwen-Image-Edit-2509 "
                        "and send multiple images in the user message content.",
                        status_code=400,
                    )

        return engine, gen_prompt, gen_params, pil_images

    async def generate_diffusion_images(
        self,
        *,
        prompt: str,
        extra_body: dict[str, Any] | None = None,
        reference_images: Sequence[str | Image.Image] | None = None,
        request_id: str | None = None,
        arrival_time: float | None = None,
        stream: bool = False,
        model: str | None = None,
        output_format: str = "png",
        output_compression: int = 100,
        size: str = "auto",
        raw_request: Request | None = None,
        job_context: ImageJobContext | None = None,
    ) -> (
        tuple[list[Image.Image], dict[str, Any], float, str | None, dict[str, Any] | None]
        | ErrorResponse
        | AsyncIterator[str]
    ):
        """Generate diffusion images and return raw images plus generation stats."""
        if request_id is None:
            request_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"

        prepared = self._prepare_diffusion_image_request(
            prompt=prompt,
            extra_body=extra_body,
            reference_images=reference_images,
        )
        if isinstance(prepared, ErrorResponse):
            return prepared
        engine, gen_prompt, gen_params, pil_images = prepared
        if extra_body is None:
            extra_body = {}
        return_stage_metrics = self._truthy_extra_body_flag(extra_body, "return_stage_metrics")

        if isinstance(engine, AsyncOmni):
            diffusion_engine = cast(AsyncOmni, engine)
            stage_configs = getattr(diffusion_engine, "stage_configs", None) or []
            if stream and len(stage_configs) <= 1:
                return self._create_error_response(
                    "stream=true is only supported for multi-stage image editing pipelines.",
                    status_code=400,
                )
            if len(stage_configs) > 1:
                # Pull tokenizer from the comprehension (AR) stage so we can
                # build HF byte-for-byte prompt_token_ids in the helper. If
                # the engine doesn"t expose one, fall back to the legacy
                # string-prompt path (engine re-tokenizes).
                tokenizer = None
                get_tok = getattr(diffusion_engine, "get_tokenizer", None)
                if get_tok is not None:
                    try:
                        tokenizer = await get_tok()
                    except Exception as exc:
                        logger.warning("get_tokenizer failed; falling back to string prompt path: %s", exc)
                engine_prompt, sampling_params_list = self._build_multistage_generation_inputs(
                    engine=diffusion_engine,
                    prompt=prompt,
                    extra_body=extra_body,
                    reference_images=pil_images,
                    gen_params=gen_params,
                    tokenizer=tokenizer,
                )
            else:
                engine_prompt = gen_prompt
                sampling_params_list = [gen_params]

            sampling_params_list = coerce_param_message_types(sampling_params_list, stream)
            if job_context is not None:
                for params in sampling_params_list:
                    if isinstance(params, OmniDiffusionSamplingParams):
                        params.emit_request_lifecycle = True
                if not any(isinstance(params, OmniDiffusionSamplingParams) for params in sampling_params_list):
                    await job_context.mark_started()
            result_generator = diffusion_engine.generate(
                prompt=engine_prompt,
                sampling_params_list=sampling_params_list,
                request_id=request_id,
                arrival_time=arrival_time,
            )
            if stream:
                return self._stream_diffusion_image_chunks(
                    result_generator,
                    model=model or self._diffusion_model_name,
                    output_format=output_format,
                    output_compression=output_compression,
                    size=size,
                    return_stage_metrics=return_stage_metrics,
                    raw_request=raw_request,
                )

            result = None
            async for output in result_generator:
                if job_context is not None and await job_context.consume_lifecycle(output):
                    continue
                result = output
            if result is None:
                return self._create_error_response("No output generated from AsyncOmni", status_code=500)
        elif stream:
            return self._create_error_response(
                "Streaming image edits require a multi-stage AsyncOmni engine.",
                status_code=400,
            )
        else:
            if job_context is not None:
                await job_context.mark_started()
            result = await engine.generate(
                prompt=gen_prompt,
                sampling_params=gen_params,
                request_id=request_id,
            )

        # Generation-LLM DiT stages (e.g. MammothModa2) attach the decoded
        # image to ``multimodal_output`` on the completion instead of the
        # ``images`` field, so fall back to the shared extractor used by the
        # offline example path before giving up.
        images = getattr(result, "images", None) or extract_images_from_outputs(result)
        stage_durations = getattr(result, "stage_durations", None)
        peak_memory_mb = getattr(result, "peak_memory_mb", None)
        response_metrics = getattr(result, "metrics", None) if return_stage_metrics else None
        cot_output = None
        prompt_obj = getattr(result, "prompt", None)
        if isinstance(prompt_obj, dict):
            extra = prompt_obj.get("extra", {})
            if isinstance(extra, dict):
                ar_text = extra.get("ar_generated_text")
                if isinstance(ar_text, str) and ar_text.strip():
                    cot_output = ar_text

        return self._flatten_diffusion_images(images), stage_durations, peak_memory_mb, cot_output, response_metrics

    async def _stream_diffusion_image_chunks(
        self,
        result_generator: AsyncIterator[OmniRequestOutput],
        *,
        model: str,
        output_format: str,
        output_compression: int,
        size: str,
        return_stage_metrics: bool,
        raw_request: Request | None = None,
    ) -> AsyncIterator[str]:
        """Yield image edit SSE chunks from multi-stage diffusion outputs."""
        created = int(time.time())
        emitted_image = False
        try:
            async for output in result_generator:
                final_output_type = getattr(output, "final_output_type", None)
                stage_id = getattr(output, "stage_id", None)
                metrics = getattr(output, "metrics", None) if return_stage_metrics else None
                if final_output_type == "text" and stage_id == 0:
                    for completion in output.outputs:
                        text = completion.text or ""
                        if not text:
                            continue
                        delta_chunk = ImageEditARDeltaChunk(
                            delta=text,
                            index=completion.index,
                            created=created,
                            model=model,
                            metrics=metrics,
                        )
                        yield f"data: {delta_chunk.model_dump_json()}\n\n"
                elif final_output_type == "image":
                    images = self._flatten_diffusion_images(getattr(output, "images", []))
                    if not images:
                        raise RuntimeError("Streaming image edit produced an empty final image output.")
                    image_data = [
                        ImageData(
                            b64_json=encode_image_base64_with_compression(
                                img,
                                format=output_format,
                                output_compression=output_compression,
                            ),
                            revised_prompt=None,
                        )
                        for img in images
                    ]
                    actual_size = f"{images[0].width}x{images[0].height}"
                    # Echo the request size only when it already matches the
                    # decoded pixels. Use actual WxH for size=auto/None or when
                    # the pipeline diverged (e.g. Qwen-Image-2.1 aspect-derived
                    # outputs). Edit models that honor an explicit WxH keep the
                    # same wire string because size == actual_size.
                    if size in (None, "auto") or size != actual_size:
                        chunk_size = actual_size
                    else:
                        chunk_size = size
                    img_chunk = ImageEditImageChunk(
                        data=image_data,
                        output_format=output_format,
                        size=chunk_size,
                        created=created,
                        model=model,
                        metrics=metrics,
                    )
                    yield f"data: {img_chunk.model_dump_json()}\n\n"
                    emitted_image = True
            if not emitted_image:
                raise RuntimeError("Streaming image edit completed without a final image output.")
        except EngineDeadError as exc:
            logger.error("EngineDeadError during streaming image edit: %s", exc)
            data = self.create_streaming_error_response(exc)
            yield f"data: {data}\n\n"
            if raw_request is not None:
                terminate_if_errored(
                    server=raw_request.app.state.server,
                    engine=self.engine_client,
                )
            else:
                logger.warning(
                    "[OmniOpenAIServingChat] Engine dead during streaming image edit, "
                    "but cannot terminate server (no raw_request context)."
                )
        except OmniClientError as exc:
            logger.info("Client error during streaming image edit: %s", exc)
            client_error_chunk = ImageEditStreamError(
                created=created,
                model=model,
                error={
                    "message": exc.message,
                    "type": exc.error_type,
                    "code": exc.status_code,
                },
            )
            yield f"data: {client_error_chunk.model_dump_json()}\n\n"
        except Exception as exc:
            logger.exception("Streaming image edit failed: %s", exc)
            server_error_chunk = ImageEditStreamError(
                created=created,
                model=model,
                error={
                    "message": str(exc),
                    "type": "server_error",
                    "code": 500,
                },
            )
            yield f"data: {server_error_chunk.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"

    @staticmethod
    def _flatten_diffusion_images(images: Any) -> list[Image.Image]:
        flat_images: list[Image.Image] = []
        for item in images or []:
            if isinstance(item, list):
                flat_images.extend(item)
            else:
                flat_images.append(item)
        return flat_images

    async def _create_diffusion_chat_completion(
        self,
        request: ChatCompletionRequest,
        normalized_extra_args: dict[str, object],
        diffusion_request_args: dict[str, Any],
        raw_request: Request | None = None,
    ) -> ChatCompletionResponse | ErrorResponse:
        """Generate images via chat completion interface for diffusion models.

        Args:
            request: Chat completion request
            normalized_extra_args: Validated model-specific request arguments
            diffusion_request_args: Compatibility arguments plus validated common root fields
            raw_request: Raw FastAPI request object

        Returns:
            ChatCompletionResponse with generated images or ErrorResponse
        """
        try:
            request_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created_time = int(time.time())

            # Convert messages to dict format
            messages = []
            for msg in request.messages:
                if hasattr(msg, "model_dump"):
                    messages.append(msg.model_dump())
                elif isinstance(msg, dict):
                    messages.append(msg)
                else:
                    messages.append({"role": getattr(msg, "role", "user"), "content": getattr(msg, "content", "")})

            # Extract prompt and multimodal inputs from messages
            prompt, reference_images, reference_videos, reference_audios = self._extract_diffusion_prompt_and_media(
                messages
            )

            # Reference: text_to_image.py and text_to_video.py for supported parameters
            extra_body = diffusion_request_args

            # Parse size if provided (supports "1024x1024" format)
            height, width = self._resolve_height_width_from_extra_body(extra_body)

            # Get request parameters from extra_body.
            # Avoid hardcoded defaults here — let each pipeline's forward()
            # method apply its own model-specific default when the user does
            # not provide a value.
            num_inference_steps = extra_body.get("num_inference_steps")
            quality = extra_body.get("quality")
            guidance_scale = extra_body.get("guidance_scale")
            true_cfg_scale = extra_body.get("true_cfg_scale")
            seed = extra_body.get("seed")
            if seed is None:
                seed = getattr(request, "seed", None)
            negative_prompt = extra_body.get("negative_prompt")

            # Text-to-video parameters (ref: text_to_video.py)
            num_frames = extra_body.get("num_frames")
            guidance_scale_2 = extra_body.get("guidance_scale_2")
            lora_body = extra_body.get("lora")

            # Qwen-Image-Layered parameters
            layers = extra_body.get("layers")
            resolution = extra_body.get("resolution")
            try:
                layers = validate_layered_layers(layers)
            except ValueError as exc:
                return self._create_error_response(str(exc), status_code=400)

            logger.info(
                "Diffusion chat request %s: ref_images=%d, params=%s",
                request_id,
                len(reference_images),
                {key: value for key, value in extra_body.items() if value is not None},
            )
            _rl = getattr(self, "request_logger", None)
            if _rl:
                base_len = len(f"Diffusion chat request {request_id}: prompt=")
                raw_max = getattr(_rl, "max_log_len", None)
                cap = raw_max if isinstance(raw_max, int) else 200
                text = prompt[: max(cap - base_len, 0)]
                logger.debug("Diffusion chat request %s: prompt=%r", request_id, text)

            # Decode reference images if provided
            pil_images: list[Image.Image] = []
            for img_b64 in reference_images:
                try:
                    img_bytes = base64.b64decode(img_b64)
                    pil_images.append(open_image(BytesIO(img_bytes)))
                except Exception as e:
                    logger.warning("Failed to decode reference image: %s", e)

            # Build generation kwargs
            gen_prompt: OmniTextPrompt = OmniTextPrompt(
                prompt=prompt,
                modalities=["image"],
            )
            if negative_prompt is not None:
                gen_prompt["negative_prompt"] = negative_prompt
            diffusion_engine = cast(AsyncOmni, self._diffusion_engine)
            stage_configs = list(getattr(diffusion_engine, "stage_configs", []) or [])
            default_sampling_params_list = get_default_sampling_params_list(diffusion_engine)
            sampling_params_list = build_stage_sampling_params_list(
                stage_configs,
                default_sampling_params_list,
                diffusion_params=OmniDiffusionSamplingParams(),
            )
            if not sampling_params_list:
                sampling_params_list = [resolve_diffusion_sampling_params(default_sampling_params_list)]
            for gen_params in sampling_params_list:
                if not isinstance(gen_params, OmniDiffusionSamplingParams):
                    continue
                self._set_if_supported(
                    gen_params,
                    height=height,
                    width=width,
                    num_outputs_per_prompt=extra_body.get("num_outputs_per_prompt"),
                    seed=seed,
                )

                # Only override defaults when the user explicitly provides values
                if num_inference_steps is not None:
                    gen_params.num_inference_steps = num_inference_steps
                if quality is not None:
                    gen_params.quality = quality
                if guidance_scale is not None:
                    gen_params.guidance_scale = guidance_scale
                if true_cfg_scale is not None:
                    gen_params.true_cfg_scale = true_cfg_scale
                apply_normalized_diffusion_request_extra_args(gen_params, normalized_extra_args)
                if num_frames is not None:
                    gen_params.num_frames = num_frames
                if guidance_scale_2 is not None:
                    gen_params.guidance_scale_2 = guidance_scale_2
                if layers is not None:
                    gen_params.layers = layers
                if resolution is not None:
                    gen_params.resolution = resolution

                # Parse per-request LoRA.
                if lora_body and isinstance(lora_body, (dict, list)):
                    try:
                        lora_reqs, lora_scales = parse_lora_requests(lora_body)
                        if lora_reqs and lora_scales is not None:
                            gen_params.lora_request = lora_reqs
                            gen_params.lora_scale = lora_scales
                    except Exception as exc:  # pragma: no cover - safeguard
                        logger.warning("Failed to parse LoRA request: %s", exc)

                if reference_videos:
                    gen_params.extra_args["video_path"] = reference_videos[0]
                if reference_audios:
                    gen_params.extra_args["audio_path"] = reference_audios[0]

            # Route text modality for single-stage diffusion (img2text / text2text)
            requested_modalities = extra_body.get("modalities") or []
            is_text_request = "text" in requested_modalities

            if is_text_request:
                gen_prompt["modalities"] = ["text"]

            # Add reference image if provided (from messages content)
            if pil_images:
                if len(pil_images) == 1:
                    gen_prompt["multi_modal_data"] = {}
                    gen_prompt["multi_modal_data"]["image"] = pil_images[0]
                else:
                    od_config = getattr(self._diffusion_engine, "od_config", None)
                    supports_multimodal_inputs = getattr(od_config, "supports_multimodal_inputs", False)
                    if od_config is None:
                        # TODO: entry is asyncOmni. We hack the od config here.
                        supports_multimodal_inputs = True
                    if supports_multimodal_inputs:
                        gen_prompt["multi_modal_data"] = {}
                        gen_prompt["multi_modal_data"]["image"] = pil_images
                    else:
                        return self._create_error_response(
                            "Multiple input images are not supported by the current diffusion model. "
                            "For multi-image editing, start the server with Qwen-Image-Edit-2509 "
                            "and send multiple images in the user message content.",
                            status_code=400,
                        )

            result = None
            async for output in diffusion_engine.generate(
                prompt=gen_prompt,
                sampling_params_list=sampling_params_list,
                request_id=request_id,
                watermarking=request.watermarking,
            ):
                result = output
            if result is None:
                return self._create_error_response("No output generated from AsyncOmni")

            # Text output path (img2text / text2text)
            if is_text_request and result.final_output_type == "text":
                text_body = self._get_diffusion_text_output(result)
                message = ChatMessage(role="assistant", content=text_body)
                choice = ChatCompletionResponseChoice(
                    index=0,
                    message=message,
                    finish_reason="stop",
                    logprobs=None,
                    stop_reason=None,
                )
                response = OmniChatCompletionResponse(
                    id=request_id,
                    created=created_time,
                    model=self._diffusion_model_name,
                    choices=[choice],
                    usage=UsageInfo(
                        prompt_tokens=len(prompt.split()),
                        completion_tokens=len(text_body.split()),
                        total_tokens=len(prompt.split()) + len(text_body.split()),
                    ),
                    metrics=self._get_diffusion_extra_output_params(result),
                )
                logger.info(
                    "Diffusion chat completed for request %s: text output (%d chars)",
                    request_id,
                    len(text_body),
                )
                return response

            # Image output path (text2img / img2img)
            final_output_type = getattr(result, "final_output_type", "image")
            images = getattr(result, "images", [])
            multimodal_output = getattr(result, "multimodal_output", {}) or {}
            stage_durations = result.stage_durations
            peak_memory_mb = result.peak_memory_mb

            if final_output_type == "audio":
                sample_rate = 48000
                for key in ("audio_sample_rate", "sample_rate", "sampling_rate", "sr"):
                    raw_rate = multimodal_output.get(key)
                    try:
                        if raw_rate is not None:
                            sample_rate = int(raw_rate)
                            break
                    except (TypeError, ValueError):
                        pass

                audio_payload = multimodal_output.get("audio")
                if isinstance(audio_payload, list):
                    if len(audio_payload) == 0:
                        audio_payload = None
                    elif len(audio_payload) == 1:
                        audio_payload = audio_payload[0]
                if audio_payload is None:
                    return self._create_error_response("Audio generation completed but no audio was produced.")

                if isinstance(audio_payload, torch.Tensor):
                    audio_tensor = audio_payload.detach().cpu().float()
                else:
                    audio_tensor = torch.as_tensor(audio_payload).detach().cpu().float()
                # Pipelines deliver audio as (C, T), (T,), or (B, C, T) in channels-first
                # convention (torch default). Drop a leading batch dim, then transpose to
                # (T, C) for soundfile / CreateAudio. Flattening here would corrupt stereo.
                if audio_tensor.ndim == 3:
                    audio_tensor = audio_tensor[0]
                if audio_tensor.ndim == 2:
                    audio_tensor = audio_tensor.transpose(0, 1).contiguous()
                elif audio_tensor.ndim > 3:
                    raise ValueError(f"Unexpected audio tensor rank {audio_tensor.ndim}; expected 1-3 dims.")
                audio_array = audio_tensor.numpy()

                audio_format = self._resolve_audio_format(request)
                if isinstance(audio_format, ErrorResponse):
                    return audio_format

                audio_obj = CreateAudio(
                    audio_tensor=audio_array,
                    sample_rate=sample_rate,
                    response_format=audio_format,
                    speed=1.0,
                    base64_encode=True,
                )
                audio_response: AudioResponse = self.create_audio(audio_obj)
                audio_base64 = audio_response.audio_data
                audio_id = f"audio-{uuid.uuid4().hex[:16]}"
                expires_at = int((datetime.now(timezone.utc) + timedelta(hours=24)).timestamp())
                message = ChatMessage(
                    role="assistant",
                    audio=OpenAIChatCompletionAudio(
                        id=audio_id,
                        data=audio_base64,
                        expires_at=expires_at,
                        transcript="",
                    ),
                )
            else:
                # Convert images to base64 content
                image_contents: list[dict[str, Any]] = []
                flat_images = []
                for item in images:
                    if isinstance(item, list):
                        flat_images.extend(item)
                    else:
                        flat_images.append(item)

                output_compression = (
                    request.output_compression if isinstance(request, OmniChatCompletionRequest) else None
                )
                for img in flat_images:
                    img_base64 = encode_image_base64(img, output_compression=output_compression)
                    image_contents.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{img_base64}",
                            },
                            "stage_durations": stage_durations,
                            "peak_memory_mb": peak_memory_mb,
                        }
                    )

                # Build response
                content: str | list[dict[str, Any]]
                if not image_contents:
                    content = "Image generation completed but no images were produced."
                else:
                    content = image_contents

                # Use model_construct to bypass validation for multimodal content
                # (ChatMessage.content only accepts str, but we need list for images)
                # Then use object.__setattr__ to directly set the field, bypassing Pydantic's type checking
                import warnings as warnings_module

                with warnings_module.catch_warnings():
                    warnings_module.filterwarnings("ignore", category=UserWarning, module="pydantic")
                    message = ChatMessage.model_construct(role="assistant")
                    object.__setattr__(message, "content", content)
                    # Mark content as set in fields_set to ensure proper serialization
                    if hasattr(message, "__pydantic_fields_set__"):
                        message.__pydantic_fields_set__.add("content")
            choice = ChatCompletionResponseChoice.model_construct(
                index=0,
                message=message,
                finish_reason="stop",
                logprobs=None,
                stop_reason=None,
            )

            response = OmniChatCompletionResponse(
                id=request_id,
                created=created_time,
                model=self._diffusion_model_name,
                choices=[choice],
                usage=UsageInfo(
                    prompt_tokens=len(prompt.split()),
                    completion_tokens=1,
                    total_tokens=len(prompt.split()) + 1,
                ),
                metrics=self._get_diffusion_extra_output_params(result),
            )

            logger.info(
                "Diffusion chat completed for request %s: output_type=%s, image_count=%d",
                request_id,
                final_output_type,
                len(images),
            )

            return response

        except OmniClientError as e:
            logger.info("Client error during diffusion chat completion: %s", e)
            return self._create_error_response(
                e.message,
                err_type=e.error_type,
                status_code=e.status_code,
            )
        except Exception as e:
            logger.exception("Diffusion chat completion failed: %s", e)
            return self._create_error_response(
                f"Image generation failed: {str(e)}",
                status_code=500,
            )

    async def _diffusion_chat_completion_stream_generator(
        self,
        request: ChatCompletionRequest,
        response: ChatCompletionResponse,
    ) -> AsyncGenerator[str, None]:
        """Replay a finished diffusion chat completion as OpenAI SSE chunks.

        Single-stage diffusion pipelines return their whole output (text,
        images or audio) from one forward pass, so each choice is sent as one
        content delta followed by a terminal ``finish_reason`` chunk.
        """
        chunk_object_type: Final = "chat.completion.chunk"
        modality = "text"
        content_choices: list[ChatCompletionResponseStreamChoice] = []
        finish_choices: list[ChatCompletionResponseStreamChoice] = []
        for choice in response.choices:
            message = choice.message
            content: Any = message.content
            if content is None and message.audio is not None:
                # Match the multistage stream: audio is sent as base64 content.
                content = message.audio.data
                modality = "audio"
            elif isinstance(content, list):
                modality = "image"
            # model_construct keeps list (image) content, which DeltaMessage
            # would otherwise reject as non-str.
            delta = DeltaMessage.model_construct(role=message.role)
            object.__setattr__(delta, "content", content)
            delta.__pydantic_fields_set__.add("content")
            content_choices.append(
                ChatCompletionResponseStreamChoice(index=choice.index, delta=delta, logprobs=None, finish_reason=None)
            )
            finish_choices.append(
                ChatCompletionResponseStreamChoice(
                    index=choice.index,
                    delta=DeltaMessage(),
                    logprobs=None,
                    finish_reason=choice.finish_reason,
                    stop_reason=choice.stop_reason,
                )
            )

        chunks = [
            OmniChatCompletionStreamResponse(
                id=response.id,
                object=chunk_object_type,
                created=response.created,
                choices=content_choices,
                model=response.model,
                modality=modality,
            ),
            OmniChatCompletionStreamResponse(
                id=response.id,
                object=chunk_object_type,
                created=response.created,
                choices=finish_choices,
                model=response.model,
                modality=modality,
                metrics=getattr(response, "metrics", None),
            ),
        ]
        include_usage, include_continuous_usage = should_include_usage(
            request.stream_options, self.enable_force_include_usage
        )
        if include_continuous_usage and response.usage is not None:
            # The output is already complete, so every replayed chunk carries
            # the final cumulative usage.
            for chunk in chunks:
                chunk.usage = response.usage
        if include_usage and response.usage is not None:
            chunks.append(
                OmniChatCompletionStreamResponse(
                    id=response.id,
                    object=chunk_object_type,
                    created=response.created,
                    choices=[],
                    model=response.model,
                    usage=response.usage,
                )
            )
        for chunk in chunks:
            yield f"data: {chunk.model_dump_json(exclude_unset=True, warnings=False)}\n\n"
        yield "data: [DONE]\n\n"

    def _extract_diffusion_prompt_and_media(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[str, list[str], list[str], list[str]]:
        """Extract text prompt and multimodal inputs from chat messages.

        Args:
            messages: List of chat messages

        Returns:
            Tuple of (prompt_text, list_of_base64_images, list_of_video_urls, list_of_audio_urls)
        """
        prompt_parts: list[str] = []
        images: list[str] = []
        videos: list[str] = []
        audios: list[str] = []

        for message in messages:
            role = message.get("role", "")
            if role != "user":
                continue

            content = message.get("content", "")

            # String content
            if isinstance(content, str):
                prompt_parts.append(content)
                continue

            # List of content items
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, str):
                        prompt_parts.append(item)
                    elif isinstance(item, dict):
                        # Handle {"type": "text", "text": "..."} format
                        if item.get("type") == "text":
                            prompt_parts.append(item.get("text", ""))
                        # Handle {"text": "..."} format
                        elif "text" in item and "type" not in item:
                            prompt_parts.append(item["text"])
                        # Handle {"type": "image_url", "image_url": {"url": "..."}}
                        elif item.get("type") == "image_url":
                            url = item.get("image_url", {}).get("url", "")
                            if url.startswith("data:image"):
                                try:
                                    _, b64_data = url.split(",", 1)
                                    images.append(b64_data)
                                except ValueError:
                                    logger.warning("Invalid data URL format")
                        elif item.get("type") == "video_url":
                            url = item.get("video_url", {}).get("url", "")
                            if isinstance(url, str) and url:
                                videos.append(url)
                        elif item.get("type") == "audio_url":
                            url = item.get("audio_url", {}).get("url", "")
                            if isinstance(url, str) and url:
                                audios.append(url)
                        # Handle {"image": "base64..."} format
                        elif "image" in item:
                            images.append(item["image"])
                        elif "video" in item and isinstance(item["video"], str):
                            videos.append(item["video"])
                        elif "audio" in item and isinstance(item["audio"], str):
                            audios.append(item["audio"])

        prompt = " ".join(prompt_parts).strip()
        return prompt, images, videos, audios

    def _extract_diffusion_prompt_and_images_from_messages(
        self,
        messages: list[Any],
    ) -> tuple[str, list[str]]:
        """Normalize mixed message types and extract prompt + reference images once."""
        prompt, images, _videos, _audios = self._extract_diffusion_prompt_and_media(self._messages_to_dicts(messages))
        return prompt, images

    @staticmethod
    def _messages_to_dicts(messages: list[Any]) -> list[dict[str, Any]]:
        """Normalize request messages to plain dicts."""
        out: list[dict[str, Any]] = []
        for msg in messages:
            if hasattr(msg, "model_dump"):
                out.append(msg.model_dump())
            elif isinstance(msg, dict):
                out.append(msg)
            else:
                out.append(
                    {
                        "role": getattr(msg, "role", "user"),
                        "content": getattr(msg, "content", ""),
                    }
                )
        return out

    @staticmethod
    def _resolve_height_width_from_extra_body(extra_body: dict[str, Any]) -> tuple[Any, Any]:
        """Extract generation height/width with optional size string fallback."""
        height = extra_body.get("height")
        width = extra_body.get("width")

        if "size" in extra_body and (height is None or width is None):
            try:
                size_str = extra_body["size"]
                if isinstance(size_str, str) and "x" in size_str.lower():
                    w, h = size_str.lower().split("x")
                    width, height = int(w), int(h)
            except ValueError:
                logger.warning("Invalid size format: %s", extra_body.get("size"))

        return height, width

    def _resolve_audio_format(self, request: ChatCompletionRequest) -> str | ErrorResponse:
        """Extract and validate the audio output format from a chat completion request."""
        audio_params = getattr(request, "audio", None)
        if isinstance(audio_params, dict):
            audio_format = audio_params.get("format", DEFAULT_AUDIO_FORMAT)
        else:
            audio_format = DEFAULT_AUDIO_FORMAT
        if audio_format not in SUPPORTED_CHAT_AUDIO_FORMATS:
            return self._create_error_response(
                f"Invalid audio format '{audio_format}'. Supported formats: {sorted(SUPPORTED_CHAT_AUDIO_FORMATS)}",
            )
        if audio_format == "pcm16":
            audio_format = "pcm"
        return audio_format

    def _create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
    ) -> ErrorResponse:
        """Create an error response following OpenAI error format."""
        return ErrorResponse(
            error=ErrorInfo(
                message=message,
                type=err_type,
                code=status_code,
            )
        )
