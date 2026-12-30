# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Multimodal preprocessing and chat template for Fish Audio Realtime1-Mini (Thinker & ATD)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any

import numpy as np
import torch
from transformers import BatchFeature
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser, ProcessorBatchItems
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdateDetails,
)

from vllm_omni.inputs.mm_processor import OmniMultiModalProcessor
from vllm_omni.model_executor.models.fish_omni.configuration_fish_omni import FishOmniConfig

from .audio_frontend import (
    CHUNK_FRAMES,
    HOP_LENGTH,
    SAMPLE_RATE,
    FishAudioFeatureExtractor,
    LogMelSpectrogram,
    MelCalibration,
    get_feat_extract_output_lengths,
    max_mel_frames_for_audio_tokens,
    samples_needed,
)
from .configuration_fish_atd import FishAtdConfig

AUDIO_START_TOKEN = "<|audio_start|>"
AUDIO_PAD_TOKEN = "<|audio_pad|>"
AUDIO_END_TOKEN = "<|audio_end|>"

# Extends the checkpoint's Qwen3.5 chat_template.jinja with audio content items
# (``audio`` / ``audio_url`` / ``input_audio`` -> ``<|audio_start|><|audio_pad|><|audio_end|>``)
# while preserving exact <tools>, <tool_call>, <think>, and historical-<think>-stripping rules.
FISH_REALTIME_THINKER_CHAT_TEMPLATE = (
    """\
{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
"""
    "            {%- if 'audio' in item or 'audio_url' in item or 'input_audio' in item"
    " or item.type in ('audio', 'audio_url', 'input_audio') %}\n"
    """\
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain audio.') }}
                {%- endif %}
                {{- '<|audio_start|><|audio_pad|><|audio_end|>' }}
            {%- elif 'image' in item or 'image_url' in item or item.type == 'image' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain images.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif 'video' in item or item.type == 'video' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain videos.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\\n' }}
    {{- "# Tools\\n\\nYou have access to the following functions:\\n\\n<tools>" }}
    {%- for tool in tools %}
        {{- "\\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\\n</tools>" }}
"""
    "    {{- '\\n\\nIf you choose to call a function ONLY reply in the following format"
    " with NO suffix:\\n\\n<tool_call>\\n<function=example_function_name>\\n"
    "<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n"
    "<parameter=example_parameter_2>\\nThis is the value for the second parameter\\n"
    "that can span\\nmultiple lines\\n</parameter>\\n</function>\\n</tool_call>\\n\\n"
    "<IMPORTANT>\\nReminder:\\n- Function calls MUST follow the specified format:"
    " an inner <function=...></function> block must be nested within"
    " <tool_call></tool_call> XML tags\\n- Required parameters MUST be specified\\n"
    "- You may provide optional reasoning for your function call in natural language"
    " BEFORE the function call, but NOT after\\n- If there is no function call"
    " available, answer the question like normal with your current knowledge and do"
    " not tell the user about function calls\\n</IMPORTANT>' }}\n"
    """\
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {%- if content %}
            {{- '\\n\\n' + content }}
        {%- endif %}
    {%- endif %}
    {{- '<|im_end|>\\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content, false)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if ns.multi_step_tool %}
    {{- raise_exception('No user query found in messages.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = render_content(message.content, true)|trim %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
"""
    "                {%- set reasoning_content = content.split('</think>')[0]"
    ".rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n"
    """\
                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
            {%- endif %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\\n\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                    {%- else %}
                        {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                {%- endif %}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\\n' }}
"""
    "                        {%- set args_value = args_value | tojson | safe"
    " if args_value is mapping or (args_value is sequence and args_value is not string)"
    " else args_value | string %}\n"
    """\
                        {{- args_value }}
                        {{- '\\n</parameter>\\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\\n<tool_response>\\n' }}
        {{- content }}
        {{- '\\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<think>\\n' }}
    {%- endif %}
{%- endif %}"""
)


def get_fish_realtime_audio_placeholder(modality: str, index: int) -> str:
    del index
    if modality.startswith("audio"):
        return f"{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN}"
    raise ValueError("Fish Audio Realtime1-Mini only supports audio multimodal inputs")


# Alias kept for ATD callers
get_fish_atd_audio_placeholder = get_fish_realtime_audio_placeholder
get_fish_omni_audio_placeholder = get_fish_realtime_audio_placeholder


# --------------------------------------------------------------------------- #
# Thinker Multimodal Processor                                                #
# --------------------------------------------------------------------------- #


class FishRealtimeThinkerProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> FishOmniConfig:
        return self.ctx.get_hf_config(FishOmniConfig)

    def get_hf_processor(self, **kwargs: object) -> None:
        del kwargs
        return None

    @cached_property
    def _feature_extractor(self) -> FishAudioFeatureExtractor:
        # Only the filterbank and Hann window persist. PCM, per-clip peaks
        # and encoder state must never be cached on the shared processor.
        config = self.get_hf_config()
        return FishAudioFeatureExtractor.from_frontend_dict(config.fish_audio_frontend)

    def get_feature_extractor(self, **kwargs: object) -> FishAudioFeatureExtractor:
        del kwargs
        return self._feature_extractor

    def get_data_parser(self) -> MultiModalDataParser:
        extractor = self.get_feature_extractor()
        # Use the same libswresample backend as the telephone audio training pipeline.
        return MultiModalDataParser(
            target_sr=extractor.sample_rate,
            target_channels=1,
            audio_resample_method="pyav",
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        num_audios = max(1, mm_counts.get("audio", 0))
        non_audio_prompt = f"{AUDIO_START_TOKEN}{AUDIO_END_TOKEN}" * num_audios
        prompt_tokens = len(self.get_tokenizer().encode(non_audio_prompt)) + 64
        token_budget = max(1, (seq_len - prompt_tokens) // num_audios)
        return {"audio": token_budget}


class FishRealtimeThinkerDummyInputsBuilder(BaseDummyInputsBuilder[FishRealtimeThinkerProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return get_fish_realtime_audio_placeholder("audio", 0) * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        num_audios = mm_counts.get("audio", 0)
        if not num_audios:
            return {}
        token_budget = self.info.get_mm_max_tokens_per_item(seq_len, mm_counts)["audio"]
        # Cap dummy profiling clip length at 30 s (~390 tokens) so warmup does not
        # allocate excessive audio encoder activations when max_model_len is 262k.
        capped_tokens = min(token_budget, 390)
        mel_frames = max_mel_frames_for_audio_tokens(capped_tokens)
        sample_count = max(SAMPLE_RATE // 4, mel_frames * HOP_LENGTH)
        return {
            "audio": self._get_dummy_audios(
                length=sample_count,
                num_audios=num_audios,
                overrides=(mm_options or {}).get("audio"),
            )
        }


def encode_audio_stream_id(session_id: str | int | None) -> int:
    """Convert a duplex session identifier into a deterministic non-zero int64 cache key."""
    if session_id is None:
        return 0
    if isinstance(session_id, int):
        return int(session_id)
    key = str(session_id).strip()
    if not key:
        return 0
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False) & ((1 << 62) - 1)
    return val or 1


class FishRealtimeThinkerMultiModalProcessor(OmniMultiModalProcessor[FishRealtimeThinkerProcessingInfo]):
    def _call_hf_processor(
        self,
        prompt: str | list[int],
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, Any],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        del tok_kwargs
        prompt_ids = self.info.get_tokenizer().encode(prompt) if isinstance(prompt, str) else prompt
        raw_audios = mm_data.get("audios") or mm_data.get("audio")
        if not raw_audios:
            return BatchFeature({"input_ids": torch.tensor([prompt_ids], dtype=torch.long)})
        audios: list[Any] = list(raw_audios) if isinstance(raw_audios, (list, tuple)) else [raw_audios]
        extractor = self.info.get_feature_extractor()
        stream_block_raw = mm_kwargs.get("audio_is_streaming_block", False)
        if isinstance(stream_block_raw, (list, tuple)):
            stream_block_flags = [bool(v) for v in stream_block_raw]
            if len(stream_block_flags) != len(audios):
                raise ValueError("audio_is_streaming_block must have one entry per audio item")
        else:
            stream_block_flags = [bool(stream_block_raw)] * len(audios)
        audio_feats: list[torch.Tensor] = []
        audio_lengths: list[torch.Tensor] = []
        for idx, audio in enumerate(audios):
            waveform = audio[0] if isinstance(audio, tuple) else audio
            mel = extractor.extract(np.asarray(waveform), is_streaming_block=stream_block_flags[idx])
            audio_feats.append(mel.transpose(0, 1).contiguous())  # [frames, n_mels]
            audio_lengths.append(torch.tensor([int(mel.shape[1])], dtype=torch.long))
        batch: dict[str, Any] = {
            "input_ids": torch.tensor([prompt_ids], dtype=torch.long),
            "audio_feats": audio_feats[0].unsqueeze(0) if len(audio_feats) == 1 else audio_feats,
            "audio_feats_lengths": torch.stack(audio_lengths),
        }
        stream_id_raw = mm_kwargs.get("audio_stream_id")
        if stream_id_raw is not None:
            sid = encode_audio_stream_id(stream_id_raw)
            adv_raw = mm_kwargs.get("audio_advance_cache", mm_kwargs.get("advance_encoder_cache", True))
            rst_raw = mm_kwargs.get("audio_reset_cache", mm_kwargs.get("reset_encoder_cache", False))
            num_audios = len(audio_feats)
            if isinstance(adv_raw, (list, tuple)):
                adv_list = [int(bool(v)) for v in adv_raw]
                if len(adv_list) < num_audios:
                    adv_list.extend([adv_list[-1] if adv_list else 1] * (num_audios - len(adv_list)))
                adv_tensor = torch.tensor(adv_list[:num_audios], dtype=torch.long).unsqueeze(1)
            else:
                adv_tensor = torch.full((num_audios, 1), int(bool(adv_raw)), dtype=torch.long)
            if isinstance(rst_raw, (list, tuple)):
                rst_list = [int(bool(v)) for v in rst_raw]
                if len(rst_list) < num_audios:
                    rst_list.extend([0] * (num_audios - len(rst_list)))
                rst_tensor = torch.tensor(rst_list[:num_audios], dtype=torch.long).unsqueeze(1)
            else:
                rst_tensor = torch.full((num_audios, 1), int(bool(rst_raw)), dtype=torch.long)
            batch["audio_stream_id"] = torch.full((num_audios, 1), sid, dtype=torch.long)
            batch["audio_advance_cache"] = adv_tensor
            batch["audio_reset_cache"] = rst_tensor
        return BatchFeature(batch)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        del hf_processor_mm_kwargs
        fields: dict[str, MultiModalFieldConfig] = {
            "audio_feats": MultiModalFieldConfig.batched("audio"),
            "audio_feats_lengths": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        }
        if "audio_stream_id" in hf_inputs:
            fields["audio_stream_id"] = MultiModalFieldConfig.batched("audio", keep_on_cpu=True)
            fields["audio_advance_cache"] = MultiModalFieldConfig.batched("audio", keep_on_cpu=True)
            fields["audio_reset_cache"] = MultiModalFieldConfig.batched("audio", keep_on_cpu=True)
        return fields

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptReplacement]:
        del mm_items, hf_processor_mm_kwargs
        config = self.info.get_hf_config()
        audio_token_id = int(config.audio_pad_token_id)
        lengths = out_mm_kwargs.get_data().get("audio_feats_lengths")
        if lengths is None:
            token_counts: list[int] = []
        else:
            token_counts = [int(get_feat_extract_output_lengths(int(n))) for n in torch.as_tensor(lengths).flatten()]

        def replacement(item_idx: int) -> PromptUpdateDetails:
            count = token_counts[item_idx]
            if count <= 0:
                raise ValueError("Audio clip is too short to produce an encoder token")
            return PromptUpdateDetails.select_token_id([audio_token_id] * count, embed_token_id=audio_token_id)

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=replacement,
            )
        ]


# --------------------------------------------------------------------------- #
# ATD Multimodal Processor                                                    #
# --------------------------------------------------------------------------- #


def _atd_chunk_params(config: FishAtdConfig) -> tuple[int, int, int]:
    td = config.turn_detection or {}
    enc_frames = int(td.get("chunk_frames", config.audio_encoder_config.chunk_frames))
    lo, hi = td.get("chunk_encoder_frames", config.audio_encoder_config.chunk_encoder_frames)
    return enc_frames, int(lo), int(hi)


def _atd_mel_calibration(config: FishAtdConfig) -> MelCalibration:
    td = config.turn_detection or {}
    cal = td.get("mel_calibration")
    return MelCalibration.from_dict(cal) if isinstance(cal, dict) else MelCalibration()


class FishAtdDataParser(MultiModalDataParser):
    """Preserve precomputed 2D ``(n_mels, frames)`` log-mel windows alongside 1D raw PCM."""

    @staticmethod
    def _is_mel_window(item: Any) -> bool:
        raw = item[0] if isinstance(item, tuple) and len(item) >= 1 else item
        if isinstance(raw, (np.ndarray, torch.Tensor)) and raw.ndim == 2:
            # Mel windows have 128 frequency bins (distinguishable from mono/stereo raw PCM).
            return raw.shape[0] == 128 or raw.shape[1] == 128
        return False

    def _parse_audio_data(self, data: Any):
        items = data if isinstance(data, list) else [data]
        if items and all(self._is_mel_window(it) for it in items):
            parsed = [np.asarray(it[0] if isinstance(it, tuple) else it, dtype=np.float32) for it in items]
            return ProcessorBatchItems(parsed, "audio")
        return super()._parse_audio_data(data)


class FishAtdProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> FishAtdConfig:
        return self.ctx.get_hf_config(FishAtdConfig)

    def get_hf_processor(self, **kwargs: object) -> None:
        del kwargs
        return None

    def get_data_parser(self) -> MultiModalDataParser:
        return FishAtdDataParser(target_sr=SAMPLE_RATE, target_channels=1)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        del seq_len, mm_counts
        _, lo, hi = _atd_chunk_params(self.get_hf_config())
        return {"audio": max(1, hi - lo)}


class FishAtdDummyInputsBuilder(BaseDummyInputsBuilder[FishAtdProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return get_fish_atd_audio_placeholder("audio", 0) * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        del seq_len
        num_audios = mm_counts.get("audio", 0)
        if not num_audios:
            return {}
        enc_frames, _, _ = _atd_chunk_params(self.info.get_hf_config())
        sample_count = samples_needed(enc_frames)
        return {
            "audio": self._get_dummy_audios(
                length=sample_count,
                num_audios=num_audios,
                overrides=(mm_options or {}).get("audio"),
            )
        }


class FishAtdMultiModalProcessor(OmniMultiModalProcessor[FishAtdProcessingInfo]):
    """Prepare fixed 300-frame log-mel windows for each 320 ms ATD chunk."""

    def _get_mel_transform(self, config: FishAtdConfig) -> LogMelSpectrogram:
        cached = getattr(self, "_cached_mel_transform", None)
        if cached is None:
            cached = LogMelSpectrogram(_atd_mel_calibration(config))
            self._cached_mel_transform = cached
        return cached

    def _call_hf_processor(
        self,
        prompt: str | list[int],
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, Any],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        del mm_kwargs, tok_kwargs
        prompt_ids = self.info.get_tokenizer().encode(prompt) if isinstance(prompt, str) else prompt
        raw_audios = mm_data.get("audios") or mm_data.get("audio")
        if not raw_audios:
            return BatchFeature({"input_ids": torch.tensor([prompt_ids], dtype=torch.long)})
        audios: list[Any] = list(raw_audios) if isinstance(raw_audios, (list, tuple)) else [raw_audios]
        config = self.info.get_hf_config()
        enc_frames, _, _ = _atd_chunk_params(config)
        mel_transform = self._get_mel_transform(config)
        cal = mel_transform.calibration

        audio_feats: list[torch.Tensor] = []
        audio_lengths: list[torch.Tensor] = []
        for audio in audios:
            raw = audio[0] if isinstance(audio, tuple) else audio
            arr = torch.as_tensor(np.asarray(raw), dtype=torch.float32)
            if arr.ndim == 2:
                mel = arr if arr.shape[0] == cal.n_mels else arr.transpose(0, 1)
            else:
                wav = arr.reshape(-1)
                min_samples = samples_needed(CHUNK_FRAMES)
                if wav.numel() < min_samples:
                    wav = torch.nn.functional.pad(wav, (min_samples - int(wav.numel()), 0))
                mel = mel_transform(wav)
            if mel.shape[1] < enc_frames:
                mel = torch.cat([mel.new_zeros(cal.n_mels, enc_frames - mel.shape[1]), mel], dim=1)
            elif mel.shape[1] > enc_frames:
                mel = mel[:, -enc_frames:]
            audio_feats.append(mel.transpose(0, 1).contiguous())  # [enc_frames, n_mels]
            audio_lengths.append(torch.tensor([enc_frames], dtype=torch.long))

        return BatchFeature(
            {
                "input_ids": torch.tensor([prompt_ids], dtype=torch.long),
                "audio_feats": audio_feats[0].unsqueeze(0) if len(audio_feats) == 1 else audio_feats,
                "audio_feats_lengths": torch.stack(audio_lengths),
            }
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        del hf_inputs, hf_processor_mm_kwargs
        return {
            "audio_feats": MultiModalFieldConfig.batched("audio"),
            "audio_feats_lengths": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptReplacement]:
        del mm_items, hf_processor_mm_kwargs, out_mm_kwargs
        config = self.info.get_hf_config()
        audio_token_id = int(config.audio_pad_token_id)
        _, lo, hi = _atd_chunk_params(config)
        audio_slots = hi - lo

        def replacement(item_idx: int) -> PromptUpdateDetails:
            del item_idx
            return PromptUpdateDetails.select_token_id([audio_token_id] * audio_slots, embed_token_id=audio_token_id)

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=replacement,
            )
        ]


__all__ = [
    "AUDIO_END_TOKEN",
    "AUDIO_PAD_TOKEN",
    "AUDIO_START_TOKEN",
    "FISH_REALTIME_THINKER_CHAT_TEMPLATE",
    "FishAtdDummyInputsBuilder",
    "FishAtdMultiModalProcessor",
    "FishAtdProcessingInfo",
    "FishRealtimeThinkerDummyInputsBuilder",
    "FishRealtimeThinkerMultiModalProcessor",
    "FishRealtimeThinkerProcessingInfo",
    "get_fish_atd_audio_placeholder",
    "get_fish_omni_audio_placeholder",
    "get_fish_realtime_audio_placeholder",
]
