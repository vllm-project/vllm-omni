# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Higgs STT 3 (``bosonai/higgs-audio-v3-stt``) ASR model for vLLM-Omni.

Architecture (2.68B / 8.91B):
- ``audio_tower``: Whisper-Large-v3 encoder (128 mel bins, 32 layers, 1280 dim)
  followed by ``AvgPool1d(kernel_size=2, stride=2)`` (25 Hz).
- ``audio_encoder_proj``: depthwise temporal downsample Conv1d (stride 2 → 12.5 Hz)
  + 2-layer ReLU MLP (``1280 → 2048 → llm_hidden_size``).
- ``language_model``: upstream vLLM ``Qwen3ForCausalLM`` (reused per MODEL-INV-003).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.models.interfaces import MultiModalEmbeddings, SupportsMultiModal, SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.sequence import IntermediateTensors

from vllm_omni.inputs.mm_processor import OmniDummyInputsBuilder, OmniMultiModalProcessor
from vllm_omni.transformers_utils.configs.higgs_stt_3 import (
    HiggsAudio3Config,
    HiggsAudioEncoderConfig,
)

DEFAULT_ASR_PROMPT = "Transcribe the speech. Output only the spoken words in lowercase with no punctuation."

_UNUSED_STT_WEIGHT_NAMES = frozenset(
    {
        "audio_codebook_embeddings.weight",
        "audio_decoder_proj.audio_lm_head.weight",
    }
)


# Minimum mel frames required by Whisper conv2 (stride 2) + avg_pooler (kernel 2, stride 2)
# to yield at least 1 projected audio token (post_conv=2 -> post_pool=1 -> 1 token).
MIN_AUDIO_MEL_FRAMES = 3
MIN_AUDIO_SAMPLES = MIN_AUDIO_MEL_FRAMES * 160  # 480 samples (30 ms at 16 kHz)


def split_audio_chunks(
    audio: np.ndarray,
    *,
    sampling_rate: int = 16000,
    chunk_size_seconds: float = 4.0,
    min_chunk_samples: int = MIN_AUDIO_SAMPLES,
) -> list[np.ndarray]:
    """Split a 1D waveform into contiguous ``chunk_size_seconds`` segments.

    ``bosonai/higgs-audio-v3-stt`` resets Whisper positional embeddings every
    ``chunk_size_seconds`` (4.0 s = 64,000 samples at 16 kHz) and concatenates
    the resulting projected chunk embeddings in order.

    Short-tail & sub-token contract:
    - Empty waveforms (0 samples) raise ``ValueError``.
    - A standalone clip shorter than ``min_chunk_samples`` (480 samples = 30 ms
      at 16 kHz, the minimum needed to survive Whisper's 200-sample STFT
      reflection pad and yield 1 projected token) is right-zero-padded to
      ``min_chunk_samples`` so it produces 1 valid chunk and 1 ``<|AUDIO|>`` token.
    - For multi-chunk clips, a trailing tail shorter than ``min_chunk_samples``
      cannot yield a projected token and is dropped before extraction so chunk
      counts, masks, and placeholders stay consistent.
    """
    audio_1d = np.asarray(audio, dtype=np.float32)
    if audio_1d.ndim != 1:
        raise ValueError(
            f"split_audio_chunks expects a 1-D mono waveform, got shape {audio_1d.shape} (ndim={audio_1d.ndim})."
        )
    if len(audio_1d) == 0:
        raise ValueError("Audio clip must contain at least 1 sample.")
    if min_chunk_samples > 0 and len(audio_1d) < min_chunk_samples:
        return [np.pad(audio_1d, (0, min_chunk_samples - len(audio_1d)), mode="constant")]
    chunk_samples = int(round(chunk_size_seconds * sampling_rate))
    if chunk_samples <= 0 or len(audio_1d) <= chunk_samples:
        return [audio_1d]
    chunks = [audio_1d[start : start + chunk_samples] for start in range(0, len(audio_1d), chunk_samples)]
    if len(chunks) > 1 and min_chunk_samples > 0 and len(chunks[-1]) < min_chunk_samples:
        chunks.pop()
    return chunks


def _pad_and_concat_last_dim(tensors: Sequence[torch.Tensor], *, pad_value: float | int = 0) -> torch.Tensor:
    """Right-pad 2D/3D tensors along their last (time) dimension and concatenate on dim 0."""
    if len(tensors) == 1:
        return tensors[0]
    max_len = max(t.shape[-1] for t in tensors)
    padded = [F.pad(t, (0, max_len - t.shape[-1]), value=pad_value) if t.shape[-1] < max_len else t for t in tensors]
    return torch.cat(padded, dim=0)


def max_audio_samples_for_tokens(
    token_budget: int,
    *,
    sampling_rate: int = 16000,
    hop_length: int = 160,
    chunk_size_seconds: float = 4.0,
    projector_type: str = "mlp",
    projector_temporal_downsample: int = 2,
) -> int:
    """Return the largest 16 kHz sample count whose chunked encoding fits in ``token_budget`` tokens."""
    min_samples = MIN_AUDIO_MEL_FRAMES * hop_length
    if token_budget <= 0:
        return min_samples
    chunk_samples = int(round(chunk_size_seconds * sampling_rate))
    chunk_mel_frames = max(1, chunk_samples // hop_length)
    tokens_per_chunk = max(
        1,
        get_audio_output_length(
            chunk_mel_frames,
            projector_type=projector_type,
            projector_temporal_downsample=projector_temporal_downsample,
        ),
    )
    full_chunks, rem_tokens = divmod(token_budget, tokens_per_chunk)
    rem_mel_frames = 0
    if rem_tokens > 0:
        # Find the largest mel frame count (< chunk_mel_frames) yielding <= rem_tokens.
        lo, hi = 1, chunk_mel_frames - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            n_toks = get_audio_output_length(
                mid,
                projector_type=projector_type,
                projector_temporal_downsample=projector_temporal_downsample,
            )
            if n_toks <= rem_tokens:
                rem_mel_frames = mid
                lo = mid + 1
            else:
                hi = mid - 1
    total_samples = full_chunks * chunk_samples + rem_mel_frames * hop_length
    return max(min_samples, total_samples)


def get_audio_output_length(
    mel_length: int,
    *,
    projector_type: str = "mlp",
    projector_temporal_downsample: int = 2,
) -> int:
    """Compute the exact number of ``<|AUDIO|>`` tokens produced for ``mel_length`` mel frames.

    Mirrors ``HiggsAudioEncoder._get_feat_extract_output_lengths`` followed by
    ``HiggsAudioFeatureProjector.downsample_lengths`` from upstream
    ``bosonai/higgs-audio-v3-stt``.
    """
    post_conv = (mel_length - 1) // 2 + 1
    post_pool = (post_conv - 2) // 2 + 1
    if projector_type == "linear" or projector_temporal_downsample == 1:
        return post_pool
    if projector_temporal_downsample in (2, 4):
        return (post_pool - 1) // projector_temporal_downsample + 1
    raise ValueError(f"Unsupported projector_temporal_downsample: {projector_temporal_downsample}")


def build_asr_prompt(
    user_prompt: str | None = None,
    *,
    language: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Build a Qwen ChatML ASR prompt matching Boson's ``transcribe.py``."""
    if user_prompt is None:
        if language:
            user_prompt = (
                f"Transcribe the {language} speech. Output only the spoken words in lowercase with no punctuation."
            )
        else:
            user_prompt = DEFAULT_ASR_PROMPT
    prompt = f"<|im_start|>user\n{user_prompt}<|audio_bos|><|AUDIO|><|audio_eos|><|im_end|>\n<|im_start|>assistant\n"
    if not enable_thinking:
        prompt += "<think>\n\n</think>\n\n"
    return prompt


def remap_higgs_stt_3_weight_name(name: str) -> str | None:
    """Map an upstream ``bosonai/higgs-audio-v3-stt`` tensor name to ``HiggsAudio3Model``.

    Returns ``None`` for the two unused 1-codebook TTS stub tensors present in
    the upstream checkpoint.
    """
    if name in _UNUSED_STT_WEIGHT_NAMES:
        return None
    if name.startswith("audio_decoder_proj.text_lm_head."):
        suffix = name[len("audio_decoder_proj.text_lm_head.") :]
        return f"language_model.lm_head.{suffix}"
    if name.startswith(("embed_tokens.", "layers.", "norm.")):
        return f"language_model.model.{name}"
    if name.startswith(("audio_tower.", "audio_encoder_proj.")):
        return name
    return name


# ---------------------------------------------------------------------------
# Whisper-Large-v3 Audio Encoder (audio_tower)
# ---------------------------------------------------------------------------


class HiggsAudioAttention(nn.Module):
    """Multi-head self-attention matching Whisper's ``q_proj/k_proj/v_proj/out_proj`` layout."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim * num_heads != embed_dim:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)
        return self.out_proj(attn_out)


class HiggsAudioEncoderLayer(nn.Module):
    """Pre-norm Whisper encoder transformer block."""

    def __init__(self, config: HiggsAudioEncoderConfig) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = HiggsAudioAttention(self.embed_dim, config.encoder_attention_heads)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask=attention_mask)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = F.gelu(self.fc1(hidden_states))
        hidden_states = self.fc2(hidden_states)
        return residual + hidden_states


class HiggsAudioEncoder(nn.Module):
    """Whisper-Large-v3 encoder with trailing 2× average pooling (25 Hz)."""

    def __init__(self, config: HiggsAudioEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.conv1 = nn.Conv1d(config.num_mel_bins, config.d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(config.d_model, config.d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(config.max_source_positions, config.d_model)
        self.layers = nn.ModuleList([HiggsAudioEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.avg_pooler = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        mel_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # input_features: (B, n_mels, T_mel)
        if mel_mask is not None:
            mel_mask_3d = mel_mask[:, None, :].to(dtype=input_features.dtype, device=input_features.device)
            input_features = input_features * mel_mask_3d
        else:
            mel_mask_3d = None

        x = F.gelu(self.conv1(input_features))
        # Zero padded conv1 positions so stride-2 conv2 sees 0.0 (matching
        # unpadded conv2 padding=1) when valid mel lengths are odd.
        if mel_mask_3d is not None:
            x = x * mel_mask_3d
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)  # (B, T_enc, d_model)

        seq_len = x.shape[1]
        embed_pos = self.embed_positions.weight[:seq_len]
        x = x * self.embed_scale + embed_pos.to(dtype=x.dtype, device=x.device)

        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)

        x = x.permute(0, 2, 1)  # (B, d_model, T_enc)
        x = self.avg_pooler(x)  # (B, d_model, T_pool)
        x = x.permute(0, 2, 1)
        return self.layer_norm(x).contiguous()


# ---------------------------------------------------------------------------
# Audio Feature Projector (audio_encoder_proj)
# ---------------------------------------------------------------------------


class HiggsAudioFeatureProjector(nn.Module):
    """Maps 25 Hz Whisper encoder features to LLM hidden states (12.5 Hz when stride=2)."""

    def __init__(self, config: HiggsAudio3Config) -> None:
        super().__init__()
        audio_dim = config.audio_encoder_config.d_model
        llm_hidden_dim = config.text_config.hidden_size
        self.stride = int(getattr(config, "projector_temporal_downsample", 1))
        self.projector_type = getattr(config, "projector_type", "linear")
        if self.projector_type == "linear":
            if self.stride != 1:
                raise ValueError("Temporal downsample is not supported for linear projector.")
            self.linear = nn.Linear(audio_dim, llm_hidden_dim, bias=True)
        else:
            if self.stride == 1:
                self.temporal: nn.Module = nn.Identity()
            elif self.stride == 2:
                self.temporal = nn.Conv1d(audio_dim, audio_dim, 3, 2, padding=1, groups=audio_dim, bias=True)
            elif self.stride == 4:
                self.temporal = nn.Sequential(
                    nn.Conv1d(audio_dim, audio_dim, 3, 2, padding=1, groups=audio_dim, bias=True),
                    nn.Conv1d(audio_dim, audio_dim, 3, 2, padding=1, groups=audio_dim, bias=True),
                )
            else:
                raise ValueError(f"Unsupported projector_temporal_downsample stride: {self.stride}")
            self.linear1 = nn.Linear(audio_dim, 2048, bias=True)
            self.relu = nn.ReLU()
            self.linear2 = nn.Linear(2048, llm_hidden_dim, bias=True)

    def forward(
        self,
        audio_features: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.projector_type == "linear":
            return self.linear(audio_features)
        x = audio_features
        if self.stride > 1:
            x = x.permute(0, 2, 1)  # (B, C, T_pool)
            layers = list(self.temporal) if isinstance(self.temporal, nn.Sequential) else [self.temporal]
            lengths = valid_lengths
            for conv in layers:
                if lengths is not None:
                    t_idx = torch.arange(x.shape[-1], device=x.device).unsqueeze(0)
                    mask = (t_idx < lengths.unsqueeze(1)).to(dtype=x.dtype)
                    x = x * mask[:, None, :]
                    lengths = (lengths - 1) // 2 + 1
                x = conv(x)
            x = x.permute(0, 2, 1)
        return self.linear2(self.relu(self.linear1(x)))


# ---------------------------------------------------------------------------
# Multimodal Processor
# ---------------------------------------------------------------------------


class HiggsSTT3AudioInputs(TypedDict):
    input_features: torch.Tensor
    feature_attention_mask: torch.Tensor


class HiggsSTT3ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> HiggsAudio3Config:
        return self.ctx.get_hf_config(HiggsAudio3Config)

    def get_hf_processor(self, **kwargs: object) -> None:
        return None

    def get_feature_extractor(self):
        from transformers import WhisperFeatureExtractor

        cfg = self.get_hf_config()
        return WhisperFeatureExtractor(
            feature_size=cfg.audio_encoder_config.num_mel_bins,
            sampling_rate=16000,
            hop_length=160,
            chunk_length=30,
            n_fft=400,
        )

    def get_data_parser(self) -> MultiModalDataParser:
        # Resample to 16 kHz and downmix multi-channel inputs to mono for Whisper.
        return MultiModalDataParser(target_sr=16000, target_channels=1)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int] | None = None,
    ) -> Mapping[str, int]:
        num_audios = max(1, (mm_counts or {}).get("audio", 0))
        non_audio_prompt = "<|audio_bos|><|audio_eos|>" * num_audios + DEFAULT_ASR_PROMPT
        prompt_tokens = len(self.get_tokenizer().encode(non_audio_prompt)) + 64
        # Share the context window across configured audio items so long clips
        # (e.g. 360 s = 4,500 tokens) pass encoder admission whenever they fit
        # in the model context, without over-reserving memory for multi-audio.
        token_budget = max(1, (seq_len - prompt_tokens) // num_audios)
        return {"audio": token_budget}


class HiggsSTT3DummyInputsBuilder(OmniDummyInputsBuilder[HiggsSTT3ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)
        return "".join(["<|audio_bos|><|AUDIO|><|audio_eos|>"] * num_audios)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        num_audios = mm_counts.get("audio", 0)
        if num_audios == 0:
            return {}
        cfg = self.info.get_hf_config()
        fe = self.info.get_feature_extractor()
        token_budget = self.info.get_mm_max_tokens_per_item(seq_len, mm_counts)["audio"]
        sample_count = max_audio_samples_for_tokens(
            token_budget,
            sampling_rate=fe.sampling_rate,
            hop_length=fe.hop_length,
            chunk_size_seconds=float(getattr(cfg, "chunk_size_seconds", 4.0)),
            projector_type=cfg.projector_type,
            projector_temporal_downsample=cfg.projector_temporal_downsample,
        )
        return {
            "audio": self._get_dummy_audios(
                length=sample_count,
                num_audios=num_audios,
                overrides=(mm_options or {}).get("audio"),
            )
        }


class HiggsSTT3MultiModalProcessor(OmniMultiModalProcessor[HiggsSTT3ProcessingInfo]):
    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        tokenizer = self.info.get_tokenizer()
        text_outputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        audios = mm_data.get("audios") or mm_data.get("audio")
        if not audios:
            return BatchFeature(data=dict(text_outputs))

        cfg = self.info.get_hf_config()
        fe = self.info.get_feature_extractor()
        chunk_sec = float(getattr(cfg, "chunk_size_seconds", 4.0))
        chunks: list[np.ndarray] = []
        audio_num_chunks: list[int] = []
        for a in audios:  # type: ignore[union-attr]
            a = a[0] if isinstance(a, tuple) else a
            c = split_audio_chunks(np.asarray(a, dtype=np.float32), sampling_rate=16000, chunk_size_seconds=chunk_sec)
            chunks.extend(c)
            audio_num_chunks.append(len(c))

        # Extract each chunk independently (padding=False) so valid mel frame
        # counts and token expansions never depend on other cache-miss items in
        # the same batch, then right-pad in mel space for batched encoding.
        chunk_features: list[torch.Tensor] = []
        chunk_masks: list[torch.Tensor] = []
        mel_lengths: list[int] = []
        for chunk in chunks:
            c_out = fe(
                [chunk],
                sampling_rate=16000,
                padding=False,
                return_attention_mask=True,
                return_tensors="pt",
            )
            chunk_features.append(c_out["input_features"])
            chunk_masks.append(c_out["attention_mask"])
            mel_lengths.append(int(c_out["attention_mask"].sum().item()))

        data = dict(text_outputs)
        data["input_features"] = _pad_and_concat_last_dim(chunk_features, pad_value=0.0)
        data["feature_attention_mask"] = _pad_and_concat_last_dim(chunk_masks, pad_value=0)
        data["audio_num_chunks"] = torch.tensor(audio_num_chunks, dtype=torch.int32)

        # Precompute exact per-audio token counts from the feature attention mask
        # so ``_get_prompt_updates`` works on multimodal processor cache hits when
        # ``mm_items`` only contains cache-miss items.
        audio_num_tokens: list[int] = []
        offset = 0
        for n_chunks in audio_num_chunks:
            n_toks = sum(
                get_audio_output_length(
                    int(m_len),
                    projector_type=cfg.projector_type,
                    projector_temporal_downsample=cfg.projector_temporal_downsample,
                )
                for m_len in mel_lengths[offset : offset + n_chunks]
            )
            audio_num_tokens.append(n_toks)
            offset += n_chunks
        data["audio_num_tokens"] = torch.tensor(audio_num_tokens, dtype=torch.int64)
        return BatchFeature(data=data)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        audio_num_chunks = hf_inputs.get("audio_num_chunks")
        if audio_num_chunks is not None:
            chunk_counts = torch.as_tensor(audio_num_chunks, dtype=torch.long).reshape(-1)
            return {
                "input_features": MultiModalFieldConfig.flat_from_sizes("audio", chunk_counts),
                "feature_attention_mask": MultiModalFieldConfig.flat_from_sizes("audio", chunk_counts),
                "audio_num_chunks": MultiModalFieldConfig.batched("audio"),
                "audio_num_tokens": MultiModalFieldConfig.batched("audio"),
            }
        return {
            "input_features": MultiModalFieldConfig.batched("audio"),
            "feature_attention_mask": MultiModalFieldConfig.batched("audio"),
            "audio_num_tokens": MultiModalFieldConfig.batched("audio"),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        cfg = self.info.get_hf_config()
        audio_token_id = cfg.audio_in_token_idx
        out_mm_data = out_mm_kwargs.get_data()
        num_tokens_tensor = out_mm_data.get("audio_num_tokens")

        def get_replacement(item_idx: int) -> PromptUpdateDetails[list[int]]:
            if num_tokens_tensor is not None:
                n_tokens = int(num_tokens_tensor[item_idx])
            else:
                audio_items = mm_items.get_items("audio", AudioProcessorItems)
                fe = self.info.get_feature_extractor()
                chunk_sec = float(getattr(cfg, "chunk_size_seconds", 4.0))
                audio = audio_items.get(item_idx)
                audio_np = np.asarray(audio[0] if isinstance(audio, tuple) else audio, dtype=np.float32)
                chunks = split_audio_chunks(audio_np, sampling_rate=16000, chunk_size_seconds=chunk_sec)
                n_tokens = sum(
                    get_audio_output_length(
                        max(1, len(c) // fe.hop_length),
                        projector_type=cfg.projector_type,
                        projector_temporal_downsample=cfg.projector_temporal_downsample,
                    )
                    for c in chunks
                )
            return PromptUpdateDetails.select_token_id([audio_token_id] * n_tokens, embed_token_id=audio_token_id)

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement,
            )
        ]


# ---------------------------------------------------------------------------
# Main Model (HiggsAudio3Model)
# ---------------------------------------------------------------------------


@MULTIMODAL_REGISTRY.register_processor(
    HiggsSTT3MultiModalProcessor,
    info=HiggsSTT3ProcessingInfo,
    dummy_inputs=HiggsSTT3DummyInputsBuilder,
)
class HiggsAudio3Model(nn.Module, SupportsMultiModal, SupportsPP):
    """vLLM-Omni native implementation of ``bosonai/higgs-audio-v3-stt``."""

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return "<|audio_bos|><|AUDIO|><|audio_eos|>"
        return None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: HiggsAudio3Config = vllm_config.model_config.hf_config
        self.config = config
        self.audio_in_token_idx = config.audio_in_token_idx

        self.audio_tower = HiggsAudioEncoder(config.audio_encoder_config)
        self.audio_encoder_proj = HiggsAudioFeatureProjector(config)
        self.language_model = init_vllm_registered_model(
            vllm_config=vllm_config,
            hf_config=config.text_config,
            prefix=maybe_prefix(prefix, "language_model"),
            architectures=["Qwen3ForCausalLM"],
        )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def _encode_audio(
        self,
        input_features: torch.Tensor,
        feature_attention_mask: torch.Tensor,
        audio_num_chunks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        batch_size, _, max_mel_len = input_features.shape
        mel_lengths = feature_attention_mask.sum(dim=-1).to(dtype=torch.long)
        post_conv_lengths = (mel_lengths - 1) // 2 + 1
        post_pool_lengths = (post_conv_lengths - 2) // 2 + 1
        max_enc_len = (max_mel_len - 1) // 2 + 1

        seq_range = torch.arange(max_enc_len, device=input_features.device).unsqueeze(0).expand(batch_size, max_enc_len)
        padding_mask = seq_range < post_conv_lengths.unsqueeze(1)
        attn_mask = padding_mask[:, None, None, :].expand(batch_size, 1, max_enc_len, max_enc_len)

        enc_out = self.audio_tower(
            input_features,
            attention_mask=attn_mask,
            mel_mask=feature_attention_mask,
        )
        projected = self.audio_encoder_proj(enc_out, valid_lengths=post_pool_lengths)

        out_lengths = [
            min(
                get_audio_output_length(
                    int(m_len),
                    projector_type=self.config.projector_type,
                    projector_temporal_downsample=self.config.projector_temporal_downsample,
                ),
                projected.shape[1],
            )
            for m_len in mel_lengths.tolist()
        ]
        chunk_embeds = [projected[i, : out_lengths[i]] for i in range(batch_size)]
        if audio_num_chunks is None:
            return tuple(chunk_embeds)

        grouped: list[torch.Tensor] = []
        offset = 0
        for n_chunks in audio_num_chunks.reshape(-1).tolist():
            item_chunks = chunk_embeds[offset : offset + n_chunks]
            grouped.append(item_chunks[0] if n_chunks == 1 else torch.cat(item_chunks, dim=0))
            offset += n_chunks
        return tuple(grouped)

    def _parse_audio_kwargs(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        input_features = kwargs.get("input_features")
        feature_attention_mask = kwargs.get("feature_attention_mask")
        audio_num_chunks = kwargs.get("audio_num_chunks")
        if input_features is None or feature_attention_mask is None:
            return None
        if isinstance(input_features, (list, tuple)):
            input_features = _pad_and_concat_last_dim(list(input_features), pad_value=0.0)
        if isinstance(feature_attention_mask, (list, tuple)):
            feature_attention_mask = _pad_and_concat_last_dim(list(feature_attention_mask), pad_value=0)
        if isinstance(audio_num_chunks, (list, tuple)):
            audio_num_chunks = torch.cat([c.reshape(-1) for c in audio_num_chunks], dim=0)
        return input_features, feature_attention_mask, audio_num_chunks

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        parsed = self._parse_audio_kwargs(**kwargs)
        if parsed is None:
            return []
        input_features, feature_attention_mask, audio_num_chunks = parsed
        target_dtype = next(self.audio_tower.parameters()).dtype
        return self._encode_audio(
            input_features.to(dtype=target_dtype),
            feature_attention_mask,
            audio_num_chunks=audio_num_chunks,
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Defer to the SupportsMultiModal default, which scatters the audio
        # embeddings into the <|AUDIO|> positions marked by ``is_multimodal``.
        return super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def get_language_model(self) -> nn.Module:
        return self.language_model

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        # The V1 model runner merges audio embeddings into ``inputs_embeds``
        # via ``embed_multimodal`` + ``embed_input_ids`` before calling forward.
        del kwargs
        if intermediate_tensors is not None:
            inputs_embeds = None

        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def _remapped() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                mapped = remap_higgs_stt_3_weight_name(name)
                if mapped is not None:
                    yield mapped, tensor

        loader = AutoWeightsLoader(self)
        return loader.load_weights(_remapped())
