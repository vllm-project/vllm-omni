# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-0 thinker for NemotronVoiceChat: 16 kHz speech -> frame-locked text.

``LLM_AR`` stage combining:

* the vendored NeMo FastConformer perception (mel + 24-layer encoder + linear
  projection to the LLM width, 12.5 Hz frames);
* the additive channel fusion from the NeMo duplex STT model
  (``fused[t] = E(text_prev) * w_text + timeline[t] * w_audio +
  E(func_prev) * w_func`` with the checkpoint's AddFusion weights);
* the NemotronH (hybrid Mamba) backbone on vLLM paged execution via
  ``init_vllm_registered_model`` — this is where vLLM earns its keep;
* the separate ``lm_head`` (text channel, sampled by the vLLM engine) and
  ``function_head`` (greedy, maintained internally per request, with client
  tool results injected into the function channel).

Timeline contract (verified against NeMo ``_init_inference``/``_step_zero``/
``_step_inference``; the golden shape test guards it):

* The vLLM prompt covers ``logical_prompt_token_len + 1`` positions: the system
  prompt tokens (``[bos] + tokens + [eos]``) fused with a PAD text channel
  (NeMo's ``_get_bos_embedding`` returns the PAD embedding, so position 0 is
  uniform with the rest of the prompt region), plus acoustic frame 0 as the
  final prefill position. The first engine-sampled token is therefore NeMo's
  ``gen_text[prompt_len]`` — the first acoustic-frame prediction.
* Each decode step t consumes conformer frame t (held in per-request state)
  fused with the previously sampled text token and the previous greedy
  function token. Text EOS never terminates generation (``ignore_eos``); the
  example sets ``max_tokens = acoustic_frame_count``. Never set ``min_tokens``:
  the tokenizer's eos_token is <SPECIAL_12> — the frame-locked PAD/silence
  token — and min_tokens masks "EOS" to -inf, forbidding silence entirely.
* The function channel is load-bearing for numerical correctness (fusion
  weight 2.0), emits tool calls, and accepts client tool results while keeping
  the text channel padded during forced response injection.
* Inside a tool call, and while a tool response is injected, the thinker can be
  driven back to back: a fast-path append carries a silence frame where client
  audio would go, and one token per append still holds, so neither the call nor
  the response injection waits on the 80 ms client frame.
"""

from __future__ import annotations

import copy
import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.utils import init_vllm_registered_model, maybe_prefix
from vllm.v1.outputs import SamplerOutput
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput as MRv2SamplerOutput

from vllm_omni.model_executor.duplex_sampling import DuplexSamplingRow
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.input import decode_pcm_f32le
from vllm_omni.model_executor.models.nemotron_voicechat.runtime_info import (
    FAST_PATH_CALL,
    FAST_PATH_RESPONSE,
    merge_runtime_info,
    require_request_id,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker.omni_sampler import OmniSampler

if TYPE_CHECKING:
    from vllm.v1.sample.metadata import SamplingMetadata

logger = init_logger(__name__)

# At 80 ms/frame, retain up to 1.28 s of PAD to finish pending words,
# then allow up to 1.92 s of acoustic drain during result injection.
_ACK_FINISH_PAD_FRAMES = 16
_ACK_RESULT_PACING_FRAMES = 24
# Allow up to 1.6 s of LISTEN after the result, matching the silence
# window that can close the ACK before the tool returns.
_ACK_REPLY_SILENCE_FRAMES = 20

# Mel columns kept ahead of the earliest column a perception chunk consumes,
# so reflect-pad / preemphasis boundary effects at the trimmed rolling-window
# head (which only reach the first ~2 columns) never touch a consumed column.
_DUPLEX_MEL_MARGIN_COLS = 8

_LM_ARCHITECTURE = "NemotronHForCausalLM"


@dataclass(frozen=True, slots=True)
class _PerceptionFrame:
    """A request's next audio window and caches, prepared without a commit."""

    session: dict[str, Any]
    source_input_seq: int
    seq_base: int
    frame_idx: int
    audio: torch.Tensor
    window_col0: int
    caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _streaming_cfg_at(value: Any, index: int) -> int:
    return int(value[index] if isinstance(value, list | tuple) else value)


def perception_chunk_geometry(
    frame_idx: int,
    stream_total_cols: int,
    streaming_cfg: Any,
) -> tuple[int, int, int]:
    """Stream-global (cache_start, chunk_start, chunk_end) mel columns for ``frame_idx > 0``."""
    chunk_size = _streaming_cfg_at(streaming_cfg.chunk_size, 1)
    shift_size_first = _streaming_cfg_at(streaming_cfg.shift_size, 0)
    shift_size = _streaming_cfg_at(streaming_cfg.shift_size, 1)
    pre_encode_size = _streaming_cfg_at(streaming_cfg.pre_encode_cache_size, 1)

    chunk_start = shift_size_first + (frame_idx - 1) * shift_size
    chunk_end = chunk_start + chunk_size
    # Match NeMo's tail-boundary rule.  With one 80 ms frame per call this
    # normally leaves the expected trailing STFT columns unused.
    offset = chunk_size - shift_size_first
    if chunk_end > stream_total_cols - offset:
        chunk_end = stream_total_cols - offset
        chunk_start = chunk_end - chunk_size
    cache_start = max(0, chunk_start - pre_encode_size)
    return cache_start, chunk_start, chunk_end


def slice_perception_streaming_mel(
    processed_signal: torch.Tensor,
    frame_idx: int,
    streaming_cfg: Any,
    *,
    window_col0: int = 0,
) -> tuple[torch.Tensor, int]:
    """Slice one 80 ms mel chunk using NeMo's cache-manager geometry.

    ``processed_signal`` may be the mel of a trailing window of the stream
    instead of the full history; ``window_col0`` is the stream-global column
    index of its first column (the window must end at the stream tail).
    """
    chunk_size_first = _streaming_cfg_at(streaming_cfg.chunk_size, 0)
    pre_encode_first = _streaming_cfg_at(streaming_cfg.pre_encode_cache_size, 0)
    pre_encode_size = _streaming_cfg_at(streaming_cfg.pre_encode_cache_size, 1)

    if frame_idx == 0:
        if window_col0 != 0:
            raise ValueError("perception stream start requires an untrimmed mel window")
        mel_chunk = processed_signal[:, :, :chunk_size_first]
        if pre_encode_first > 0:
            mel_chunk = torch.nn.functional.pad(mel_chunk, (pre_encode_first, 0))
        return mel_chunk, 0

    stream_total_cols = window_col0 + int(processed_signal.shape[-1])
    cache_start, chunk_start, chunk_end = perception_chunk_geometry(frame_idx, stream_total_cols, streaming_cfg)
    if cache_start < window_col0:
        raise ValueError(
            f"perception mel window starts at column {window_col0} but frame {frame_idx} needs column {cache_start}"
        )
    main_chunk = processed_signal[:, :, chunk_start - window_col0 : chunk_end - window_col0]
    cache_mel = processed_signal[:, :, cache_start - window_col0 : chunk_start - window_col0]
    if cache_mel.shape[-1] < pre_encode_size:
        cache_mel = torch.nn.functional.pad(
            cache_mel,
            (pre_encode_size - cache_mel.shape[-1], 0),
        )
    mel_chunk = torch.cat([cache_mel, main_chunk], dim=-1)
    return mel_chunk, int(streaming_cfg.drop_extra_pre_encoded)


def validate_timeline_fits_max_model_len(
    logical_prompt_token_len: int,
    acoustic_frame_count: int,
    max_model_len: int,
) -> None:
    """Reject audio whose frame-locked timeline exceeds the stage limit.

    The vLLM request occupies ``logical_prompt_token_len + 1`` prefill
    positions (the +1 is the acoustic-frame-0 placeholder) plus
    ``acoustic_frame_count`` sampled tokens, so the binding sequence size is
    one MORE than NeMo's logical timeline (``prompt + frames``).
    """
    logical_total_len = logical_prompt_token_len + acoustic_frame_count
    vllm_prefill_len = logical_prompt_token_len + 1
    vllm_total_len = vllm_prefill_len + acoustic_frame_count
    if vllm_total_len > max_model_len:
        raise ValueError(
            "NemotronVoiceChat input exceeds the thinker stage's max_model_len: "
            f"vllm_prefill_len={vllm_prefill_len} + "
            f"acoustic_frame_count={acoustic_frame_count} = "
            f"vllm_total_len={vllm_total_len} > max_model_len={max_model_len} "
            f"(logical_prompt_token_len={logical_prompt_token_len}, "
            f"logical_total_len={logical_total_len}). Use shorter audio or raise the "
            "stage's max_model_len in the deploy yaml."
        )


def compute_acoustic_frame_count(nemo_stt_cfg: dict[str, Any], num_samples: int) -> int:
    """Exact 12.5 Hz frame count for ``num_samples`` of 16 kHz audio.

    Replicates the vendored mel featurizer length arithmetic followed by the
    dw-striding conv subsampling length recurrence (NOT ``duration / 0.08``).
    The thinker validates this against the real perception output at prefill,
    and the golden shape test pins it against the NeMo reference.
    """
    from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.asr.subsampling import (
        calc_length,
    )

    perception = nemo_stt_cfg.get("perception") or {}
    pre = perception.get("preprocessor") or {}
    encoder = perception.get("encoder") or {}
    sample_rate = int(pre.get("sample_rate", 16000))
    window_stride = float(pre.get("window_stride", 0.01))
    window_size = float(pre.get("window_size", 0.025))
    n_fft = int(pre.get("n_fft") or 2 ** int(np.ceil(np.log2(window_size * sample_rate))))
    hop = int(window_stride * sample_rate)
    pad_amount = n_fft // 2 * 2  # torch.stft center padding on both sides
    mel_len = (num_samples + pad_amount - n_fft) // hop + 1
    subsampling_factor = int(encoder.get("subsampling", "dw_striding") and encoder.get("subsampling_factor", 8))
    conv_kernel = int(encoder.get("subsampling_conv_kernel_size", 3) or 3)
    stride = 2
    repeat = int(np.log2(subsampling_factor))
    # Mirror the vendored ConvSubsampling padding exactly: causal downsampling
    # (this checkpoint sets encoder.causal_downsampling=true) pads
    # left=kernel-1 plus right=stride-1, i.e. one more column than the
    # non-causal symmetric 2*(kernel//2) — which shifts the output length by
    # one for roughly half of all input durations.
    if bool(encoder.get("causal_downsampling", False)):
        all_paddings = (conv_kernel - 1) + (stride - 1)
    else:
        all_paddings = 2 * (conv_kernel // 2)
    out = calc_length(
        torch.tensor([mel_len]),
        all_paddings=all_paddings,
        kernel_size=conv_kernel,
        stride=stride,
        ceil_mode=False,
        repeat_num=repeat,
    )
    return int(out[0])


class _NemotronDuplexSampler(OmniSampler):
    """Commit the existing frame policy through native MRv2 sampling."""

    def __init__(self, sampler: Any, model: NemotronVoiceChatThinkerForConditionalGeneration):
        super().__init__(sampler)
        self.model = model

    def __call__(self, logits: torch.Tensor, input_batch: Any) -> MRv2SamplerOutput:
        rows = tuple(
            DuplexSamplingRow(i, request_id, None, None, None, None)
            for i, request_id in enumerate(input_batch.req_ids)
            if "sampling_frame_eligible" in self.model._sessions.get(request_id, {})
        )
        if rows and input_batch.num_draft_tokens:
            raise NotImplementedError("Nemotron VoiceChat duplex sampling does not support speculative decoding")
        self.model.prepare_duplex_sampling(logits, None, rows)
        output = self.model.sample(logits, None)
        if output is None:
            return self.base_sampler(logits, input_batch)
        counts, rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.req_states.prefill_len.gpu,
        )
        return MRv2SamplerOutput(
            sampled_token_ids=output.sampled_token_ids.long(),
            logprobs_tensors=output.logprobs_tensors,
            num_nans=None,
            num_sampled=counts,
            num_rejected=rejected,
        )


class NemotronVoiceChatThinkerForConditionalGeneration(nn.Module, HasInnerState, IsHybrid):
    """vLLM-native thinker (perception + fusion + NemotronH + dual heads).

    Declares the hybrid-Mamba interfaces (``IsHybrid``/``HasInnerState``) so
    vLLM configures the mamba state cache for the wrapped NemotronH backbone;
    the state shape/dtype classmethods mirror ``NemotronHForCausalLM`` but read
    the NemotronH sub-config (``get_text_config()``) instead of the top-level
    checkpoint config.
    """

    omni_client_multimodal_output_keys = (
        "nvc_function_token",
        "nvc_function_response_consumed_generation",
        "nvc_function_fast_path",
        "nvc_ack_continuation",
        "nvc_ack_progress",
    )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple[torch.dtype, torch.dtype]:
        from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM

        return NemotronHForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> tuple[tuple[int, int], tuple[int, int, int]]:
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config.get_text_config()
        intermediate_size = hf_config.mamba_num_heads * hf_config.mamba_head_dim
        return MambaStateShapeCalculator.mamba2_state_shape(
            intermediate_size=intermediate_size,
            tp_world_size=parallel_config.tensor_parallel_size,
            n_groups=hf_config.n_groups,
            num_heads=hf_config.mamba_num_heads,
            head_dim=hf_config.mamba_head_dim,
            state_size=hf_config.ssm_state_size,
            conv_kernel=hf_config.conv_kernel,
            num_spec=vllm_config.num_speculative_tokens,
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM

        return NemotronHForCausalLM.get_mamba_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        config = vllm_config.model_config.hf_config
        self.config = config
        stt_cfg: dict[str, Any] = dict(getattr(config, "stt_cfg", {}) or {})
        if not stt_cfg:
            raise ValueError("NemotronVoiceChat checkpoint config lacks 'model.stt.model'; cannot build the thinker.")
        self.stt_cfg = stt_cfg
        text_cfg = config.get_text_config()
        self._hidden = int(getattr(text_cfg, "hidden_size", 4480))
        self._vocab = int(getattr(text_cfg, "vocab_size", 131072))
        self._dtype = getattr(vllm_config.model_config, "dtype", torch.bfloat16)

        # NemotronH backbone (+ lm_head) on vLLM native layers.
        self.language_model = init_vllm_registered_model(
            vllm_config=vllm_config,
            hf_config=text_cfg,
            prefix=maybe_prefix(prefix, "language_model"),
            architectures=[_LM_ARCHITECTURE],
        )

        # Shared channel embedding + separate function head (both distinct
        # checkpoints subtrees from the backbone).
        self.embed_tokens = nn.Embedding(self._vocab, self._hidden)
        self.function_head = nn.Linear(self._hidden, self._vocab, bias=False)

        # Vendored perception (mel + FastConformer + projection).
        from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.perception import (
            AudioPerceptionModule,
        )

        perception_cfg = stt_cfg.get("perception")
        if not perception_cfg:
            raise ValueError("'model.stt.model.perception' missing from the checkpoint config.")
        from omegaconf import DictConfig

        self.perception = AudioPerceptionModule(DictConfig(perception_cfg))
        # NeMo's streaming wrapper deliberately uses a second, deterministic
        # preprocessor.  The training/offline frontend has dither enabled and
        # pads the mel time axis; both are incompatible with exact incremental
        # chunk boundaries.
        streaming_preprocessor_cfg = copy.deepcopy(self.perception.cfg.preprocessor)
        streaming_preprocessor_cfg.dither = 0.0
        streaming_preprocessor_cfg.pad_to = 0
        self._streaming_preprocessor = self.perception.from_config_dict(streaming_preprocessor_cfg)

        # AddFusion weights (the checkpoint uses fuse_method="add" defaults;
        # the same duplex_*_weight keys double as the fusion weights).
        use_function_head = bool(stt_cfg.get("use_function_head", True))
        self._w_text = float(stt_cfg.get("duplex_text_channel_weight", 1.0))
        self._w_audio = float(stt_cfg.get("duplex_user_channel_weight", 1.0))
        self._w_func = float(stt_cfg.get("duplex_function_channel_weight", 1.0)) if use_function_head else 0.0
        self._use_function_head = use_function_head
        fuse_method = stt_cfg.get("fuse_method", "add") or "add"
        if fuse_method != "add":
            raise NotImplementedError(
                f"NemotronVoiceChat thinker only implements fuse_method='add' "
                f"(this checkpoint uses it); got {fuse_method!r}."
            )
        if bool(stt_cfg.get("predict_user_text", False)):
            raise NotImplementedError(
                "NemotronVoiceChat thinker does not implement the user-ASR channel "
                "(predict_user_text=True); this checkpoint has it disabled."
            )

        self._special_ids: dict[str, int] | None = None

        # Omni AR runner contract.
        self.have_multimodal_outputs = True
        self.has_preprocess = True
        self.has_postprocess = True  # per-step greedy function-channel token
        self.requires_full_prefix_cached_hidden_states = False
        # The per-step function token is a scalar; no GPU-resident buffers needed.
        self.gpu_resident_buffer_keys: set[tuple[str, str]] = set()

        # Multi-session batching: all per-request state (audio frames, fused
        # prefill embeds, function-token feedback) lives in _sessions keyed by
        # request id; the runner drives preprocess per request and hands
        # postprocess each request's own hidden-state slice, and the NemotronH
        # backbone batches natively on paged KV. Validated at max_num_seqs<=4.
        max_num_seqs = int(getattr(vllm_config.scheduler_config, "max_num_seqs", 1))
        if max_num_seqs > 1:
            logger.info("NemotronVoiceChat thinker: multi-session batching enabled (max_num_seqs=%d)", max_num_seqs)

        # request_id -> per-request state (audio frames, prefill embeds, counters).
        self._sessions: dict[str, dict[str, Any]] = {}
        # postprocess() owns feedback until the MRv2 duplex sampler is registered.
        self._mrv2_duplex_sampling = False
        self._duplex_sampling_rows: dict[int, str] = {}
        self._duplex_previous_text_tokens: dict[str, int] = {}
        self._nvc_function_sampling_tokens: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Special token ids (from the checkpoint's token strings).
    # ------------------------------------------------------------------
    def _resolve_special_ids(self) -> dict[str, int]:
        if self._special_ids is not None:
            return self._special_ids
        from transformers import AutoTokenizer

        ref = os.environ.get("NEMOTRON_VOICECHAT_LLM_PATH") or self.stt_cfg.get(
            "pretrained_llm", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
        )
        tok = AutoTokenizer.from_pretrained(ref, trust_remote_code=False)
        ids = {
            "bos": tok.convert_tokens_to_ids(self.stt_cfg.get("bos_token", "<s>")),
            "eos": tok.convert_tokens_to_ids(self.stt_cfg.get("eos_token", "</s>")),
            "pad": tok.convert_tokens_to_ids(self.stt_cfg.get("pad_token", "<SPECIAL_12>")),
        }
        for name, value in ids.items():
            if value is None or value < 0:
                raise ValueError(f"NemotronVoiceChat could not resolve the {name} token id from {ref!r}.")
        self._special_ids = ids
        return ids

    # ------------------------------------------------------------------
    # vLLM model protocol.
    # ------------------------------------------------------------------
    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        # Placeholder; preprocess replaces every position with fused embeds.
        return torch.zeros((input_ids.shape[0], self._hidden), device=input_ids.device, dtype=self._dtype)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **_: Any,
    ) -> torch.Tensor:
        return self.language_model(
            input_ids=None,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor | OmniOutput, sampling_metadata: Any = None) -> torch.Tensor:
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states
        # These are the selected sampling rows, not the padded forward output.
        self._nvc_function_sampling_tokens = None
        logits = self.language_model.compute_logits(hidden_states)
        if self._use_function_head and hidden_states.numel():
            with torch.inference_mode():
                self._nvc_function_sampling_tokens = self.function_head(hidden_states.to(self._dtype)).argmax(dim=-1)
        return logits

    def _client_function_tokens(
        self,
        model_outputs: torch.Tensor,
        info_dicts: list[Any],
        spans: object,
    ) -> list[torch.Tensor | None]:
        """Function token for each request, or None when this step must not publish one."""
        row_count = int(model_outputs.shape[0])
        aligned = isinstance(spans, (list, tuple)) and len(spans) == len(info_dicts)
        tokens: list[torch.Tensor | None] = []
        for index, info in enumerate(info_dicts):
            span = self._validated_function_span(spans[index], row_count) if aligned else None
            if span is None and spans is None and len(info_dicts) == 1 and row_count == 1:
                start, end = 0, 1
            elif span is None:
                tokens.append(None)
                continue
            else:
                start, end = span
            if isinstance(info, dict) and info.get("_omni_is_prefill"):
                computed = int(info.get("_omni_num_computed_tokens", 0) or 0)
                prompt_len = int(info.get("_omni_prompt_len", 0) or 0)
                if prompt_len and computed + (end - start) < prompt_len:
                    tokens.append(None)
                    continue
            request_id = info.get("request_id") if isinstance(info, dict) else None
            session = self._sessions.get(request_id) if isinstance(request_id, str) else None
            if isinstance(session, dict) and not session.get("sampling_frame_eligible", True):
                tokens.append(None)
                continue
            with torch.inference_mode():
                function_token = self.function_head(model_outputs[end - 1 : end].to(self._dtype)).argmax(dim=-1)
            forced_token = session.get("forced_function_token") if isinstance(session, dict) else None
            if isinstance(forced_token, int):
                function_token = torch.full_like(function_token, forced_token)
            tokens.append(function_token)
        return tokens

    @staticmethod
    def _validated_function_span(span: object, row_count: int) -> tuple[int, int] | None:
        if (
            isinstance(span, (list, tuple))
            and len(span) == 2
            and type(span[0]) is int
            and type(span[1]) is int
            and 0 <= span[0] < span[1] <= row_count
        ):
            return span[0], span[1]
        return None

    def make_omni_output(self, model_outputs: torch.Tensor | OmniOutput, **kwargs: Any) -> OmniOutput:
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        multimodal_outputs: dict[str, torch.Tensor | list[torch.Tensor]] = {}
        info_dicts = kwargs.get("model_intermediate_buffer") or kwargs.get("runtime_additional_information")
        if model_outputs.numel() and isinstance(info_dicts, list):
            # Preprocess has copied these batches into the model-owned queue.
            # Acknowledge that ownership through the wire payload, not the
            # worker-local postprocess buffer. Lists preserve request alignment
            # even when a mixed prefill/decode batch has unequal token spans.
            generations = [
                int(self._sessions.get(info.get("request_id"), {}).get("function_response_generation", 0))
                if isinstance(info, dict)
                else 0
                for info in info_dicts
            ]
            if any(generations):
                multimodal_outputs["nvc_function_response_consumed_generation"] = [
                    torch.tensor([generation], dtype=torch.int64) for generation in generations
                ]
        # One client token per request, taken from that request's scheduled
        # tail. A shared padded tail would publish another request's decision,
        # and omitting the key drops concurrent tool calls: the data plane
        # reads only this output. An intermediate prefill chunk has not reached
        # frame 0, so it publishes nothing and leaves a forced token queued.
        if self._use_function_head and model_outputs.numel() and isinstance(info_dicts, list) and info_dicts:
            function_tokens = self._client_function_tokens(model_outputs, info_dicts, kwargs.get("request_token_spans"))
            # MRv2 publishes before sample commits function_call_active. Apply
            # this frame's boundary without mutating the sampling-owned state.
            fast_path = []
            for info, token in zip(info_dicts, function_tokens):
                session = self._sessions.get(info.get("request_id"), {}) if isinstance(info, dict) else {}
                active = bool(session.get("function_call_active", False))
                if token is None:
                    flag = 0
                elif isinstance(session.get("forced_function_token"), int):
                    flag = 0 if session.get("nvc_paced_result") else FAST_PATH_RESPONSE
                else:
                    decision = int(token.item())
                    if decision == session.get("nvc_function_sotc_id"):
                        active = True
                    elif decision == session.get("nvc_function_eotc_id"):
                        active = False
                    flag = FAST_PATH_CALL if active else 0
                fast_path.append(torch.tensor([flag], dtype=torch.int64))
            if any(bool(flag.item()) for flag in fast_path):
                multimodal_outputs["nvc_function_fast_path"] = fast_path
            ack_continuations = []
            ack_progress = []
            ack_ends: list[int] = []
            for info, fast_flag in zip(info_dicts, fast_path):
                session = self._sessions.get(info.get("request_id"), {}) if isinstance(info, dict) else {}
                queues = session.get("nvc_tool_ack_queues")
                order = session.get("nvc_tool_ack_order")
                remaining = 0
                if isinstance(queues, dict) and isinstance(order, list):
                    remaining = sum(
                        len(queue)
                        for call_id in order
                        if isinstance(call_id, str) and isinstance(queue := queues.get(call_id), list)
                    )
                if session.get("nvc_paced_result") or session.get("nvc_finishing_ack"):
                    remaining += len(session.get("forced_function_tokens", ()))
                remaining += len(session.get("nvc_finishing_ack", ()))
                owns_frame = bool(fast_flag.item())
                waiting = bool(session.get("nvc_awaiting_publication"))
                # Feed the last paced result token back even if the ACK
                # response has closed and the microphone is idle.
                needs_feedback = waiting or session.get("nvc_paced_result")
                needs_more = remaining > (0 if needs_feedback else 1) or bool(session.get("nvc_reply_silence_budget"))
                ack_continuations.append(torch.tensor([int(needs_more and not owns_frame)], dtype=torch.int64))
                pad = session.get("nvc_text_pad_id")
                finishing = session.get("nvc_finishing_ack")
                speaking = (
                    finishing[0] != pad
                    if finishing
                    else isinstance(queues, dict)
                    and isinstance(order, list)
                    and any(
                        isinstance(q := queues.get(call_id), list) and any(t != pad for t in q)
                        for call_id in order
                        if isinstance(call_id, str)
                    )
                )
                # End the ACK on the acoustic timeline only. The result
                # still belongs to this response on the client timeline.
                eos = session.get("nvc_text_eos_id")
                # Give the spoken tail time to finish before resetting
                # codec feedback during the paced result's PAD frames.
                ends_ack = (
                    session.get("nvc_ack_tail_handoff")
                    and session.get("nvc_paced_result")
                    and session.get("nvc_result_pacing_budget") == _ACK_FINISH_PAD_FRAMES
                    and isinstance(eos, int)
                    and not owns_frame
                )
                ack_ends.append(eos if ends_ack else -1)
                progress = speaking and not waiting and not owns_frame and session.get("forced_function_token") is None
                ack_progress.append(torch.tensor([int(progress)], dtype=torch.int64))
            if any(end >= 0 for end in ack_ends):
                multimodal_outputs["nvc_ack_talker_eos"] = [torch.tensor([end], dtype=torch.int64) for end in ack_ends]
            if any(bool(flag.item()) for flag in ack_continuations):
                multimodal_outputs["nvc_ack_continuation"] = ack_continuations
                multimodal_outputs["nvc_ack_progress"] = ack_progress
            if len(info_dicts) == 1:
                if function_tokens[0] is not None:
                    multimodal_outputs["nvc_function_token"] = function_tokens[0]
            elif any(token is not None for token in function_tokens):
                multimodal_outputs["nvc_function_token"] = [
                    token if token is not None else torch.empty(0, dtype=torch.int64) for token in function_tokens
                ]
        return OmniOutput(
            text_hidden_states=model_outputs,
            multimodal_outputs=multimodal_outputs,
        )

    def mrv2_custom_sampler(self, sampler: Any) -> tuple[Any, None] | None:
        if getattr(self.vllm_config.model_config, "session_mode", "turn") != "duplex":
            return None
        self._mrv2_duplex_sampling = True
        return _NemotronDuplexSampler(sampler, self), None

    def prepare_duplex_sampling(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        rows: tuple[DuplexSamplingRow, ...],
    ) -> None:
        del logits, sampling_metadata
        self._duplex_sampling_rows = {row.row_idx: row.request_id for row in rows}

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput | None:
        del sampling_metadata
        rows = self._duplex_sampling_rows
        functions = self._nvc_function_sampling_tokens
        # Do not let a fallback or a failed batch leak decisions into another.
        self._duplex_sampling_rows = {}
        self._nvc_function_sampling_tokens = None
        if not rows:
            return None
        expected_rows = set(range(int(logits.shape[0])))
        if set(rows) != expected_rows:
            raise RuntimeError(
                "NemotronVoiceChat native-duplex sampling requires every active batch row "
                "to be a duplex request; mixed duplex/non-duplex batches are unsupported."
            )
        if len(set(rows.values())) != len(rows):
            raise RuntimeError("NemotronVoiceChat native sampling requires one row per request")
        function_tokens: list[int] | None = None
        if self._use_function_head:
            if not isinstance(functions, torch.Tensor) or functions.shape != (len(rows),):
                raise RuntimeError("NemotronVoiceChat function decisions do not match the current sampling rows")
            # Transfer the small batch together instead of synchronizing per row.
            function_tokens = functions.tolist()
        decisions = []
        for row_idx, request_id in rows.items():
            session = self._sessions.get(request_id)
            if not isinstance(session, dict):
                raise RuntimeError("NemotronVoiceChat native sampling has no request state")
            if not session.get("sampling_frame_eligible", True):
                # vLLM samples partial prefill rows before discarding them.
                # They have no acoustic-frame decision to commit here.
                continue
            pad_id = int(session["nvc_text_pad_id"])
            active = self._use_function_head and bool(session.get("function_call_active", False))
            span_was_active = active
            forced = self._use_function_head and isinstance(session.get("forced_function_token"), int)
            if function_tokens is not None and not forced:
                function_token = function_tokens[row_idx]
                if function_token == int(session["nvc_function_sotc_id"]):
                    active = True
                elif function_token == int(session["nvc_function_eotc_id"]):
                    active = False
            if forced and getattr(self, "_mrv2_duplex_sampling", False):
                queue = session["forced_function_tokens"]
                if not queue or queue[0] != session["forced_function_token"]:
                    raise RuntimeError("Nemotron VoiceChat forced function-token queue lost alignment")
            awaiting_publication = bool(session.get("nvc_awaiting_publication", False))
            ends_function_call = (
                function_tokens is not None
                and not forced
                and span_was_active
                and function_tokens[row_idx] == int(session["nvc_function_eotc_id"])
            )
            decisions.append(
                (row_idx, request_id, session, active, forced, awaiting_publication, ends_function_call, pad_id)
            )
        # All rows are validated before committing any request's policy state.
        sampled = logits.argmax(dim=-1).to(dtype=torch.int32)
        for (
            row_idx,
            request_id,
            session,
            active,
            forced,
            awaiting_publication,
            ends_function_call,
            pad_id,
        ) in decisions:
            queues = session.get("nvc_tool_ack_queues")
            order = session.get("nvc_tool_ack_order")
            outstanding = session.get("nvc_outstanding_tool_calls")
            queue_valid = isinstance(queues, dict) and isinstance(order, list)
            outstanding_valid = isinstance(outstanding, list)
            spoken_ack = False
            finishing = session.get("nvc_finishing_ack")
            if finishing and not active:
                sampled[row_idx] = finishing.pop(0)
                if not finishing:
                    session.pop("nvc_finishing_ack")
            elif forced:
                sampled[row_idx] = pad_id
            elif awaiting_publication:
                sampled[row_idx] = pad_id
            elif active:
                sampled[row_idx] = pad_id
            else:
                if queue_valid:
                    for call_id in order:
                        queue = queues.get(call_id)
                        if isinstance(queue, list) and any(token != pad_id for token in queue):
                            session["nvc_speaking_call"] = call_id
                            session["nvc_speaking_pad"] = pad_id
                            session["nvc_ack_finish_pads"] = _ACK_FINISH_PAD_FRAMES
                            sampled[row_idx] = queue.pop(0)
                            spoken_ack = True
                            break
                    if not spoken_ack:
                        for call_id in order:
                            queue = queues.get(call_id)
                            if isinstance(queue, list) and queue:
                                if call_id == session.get("nvc_speaking_call") and session.get("nvc_ack_finish_pads"):
                                    session["nvc_ack_finish_pads"] -= 1
                                sampled[row_idx] = queue.pop(0)
                                spoken_ack = True
                                break
                if not spoken_ack and outstanding_valid and outstanding:
                    sampled[row_idx] = pad_id
                if ends_function_call and not spoken_ack and "nvc_function_publication_generation" in session:
                    sampled[row_idx] = pad_id
            text_token = int(sampled[row_idx].item())
            if not forced and session.get("nvc_reply_silence_budget"):
                if active or outstanding or text_token == session.get("nvc_text_eos_id"):
                    session.pop("nvc_reply_silence_budget")
                elif text_token != pad_id:
                    # Starting speech does not drive the next frame with a
                    # paused mic. Keep pacing through the reply, bounded by
                    # the plugin step cap and the trailing silence window.
                    session["nvc_reply_silence_budget"] = _ACK_REPLY_SILENCE_FRAMES
                else:
                    session["nvc_reply_silence_budget"] -= 1
            if ends_function_call:
                session["nvc_publication_fence"] = int(session.get("nvc_function_publication_generation", 0))
                session["nvc_awaiting_publication"] = True
            session["function_call_active"] = active
            # PAD must also reach the next frame's text fusion, not just the wire.
            self._duplex_previous_text_tokens[request_id] = text_token
            if getattr(self, "_mrv2_duplex_sampling", False) and function_tokens is not None:
                # V2 postprocess precedes sampling. Commit both feedback
                # channels here, after this frame's function/text decision.
                function_token = function_tokens[row_idx]
                if forced:
                    function_token = session.pop("forced_function_token")
                    session["forced_function_tokens"].pop(0)
                session["func_token"] = function_token
        return SamplerOutput(
            sampled_token_ids=sampled.unsqueeze(-1),
            logprobs_tensors=None,
        )

    # ------------------------------------------------------------------
    # Fusion helpers.
    # ------------------------------------------------------------------
    def _fuse(
        self,
        text_ids: torch.Tensor,
        timeline_embeds: torch.Tensor,
        func_ids: torch.Tensor,
    ) -> torch.Tensor:
        """AddFusion over the three channels; shapes [T] ids, [T, H] timeline."""
        text_e = self.embed_tokens(text_ids)
        fused = text_e * self._w_text + timeline_embeds.to(text_e.dtype) * self._w_audio
        if self._use_function_head:
            fused = fused + self.embed_tokens(func_ids) * self._w_func
        return fused

    @staticmethod
    def _duplex_info(info: dict[str, Any]) -> dict[str, Any] | None:
        duplex = info.get("duplex")
        if isinstance(duplex, dict) and duplex.get("data_plane") is True:
            return duplex
        return None

    def _get_duplex_session(
        self, request_id: str, runtime_config: dict[str, Any], device: torch.device
    ) -> dict[str, Any]:
        """Return existing state or new state for the caller to publish on success."""
        session = self._sessions.get(request_id)
        if session is not None:
            return session
        sotc_id: int | None = None
        eotc_id: int | None = None
        if self._use_function_head:
            try:
                sotc_id = int(runtime_config["nvc_function_sotc_id"])
                eotc_id = int(runtime_config["nvc_function_eotc_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Nemotron VoiceChat function boundary metadata is incomplete") from exc
        prompt_ids_raw = runtime_config.get("nvc_prompt_token_ids")
        if not isinstance(prompt_ids_raw, list | tuple) or not prompt_ids_raw:
            raise ValueError("Nemotron VoiceChat duplex runtime requires nvc_prompt_token_ids")
        pad_id = int(runtime_config["nvc_text_pad_id"])
        prompt_ids = torch.as_tensor([int(token_id) for token_id in prompt_ids_raw], dtype=torch.long, device=device)
        session = {
            "prompt_ids": prompt_ids,
            "prompt_len": int(prompt_ids.numel()),
            "func_token": pad_id,
            "last_input_seq": 0,
            "nvc_text_eos_id": runtime_config.get("nvc_text_eos_id"),
            "nvc_text_pad_id": pad_id,
            "nvc_function_sotc_id": sotc_id,
            "nvc_function_eotc_id": eotc_id,
            "function_call_active": False,
            "nvc_function_publication_generation": 0,
            "nvc_publication_fence": 0,
            "nvc_awaiting_publication": False,
            "function_response_generation": 0,
            "forced_function_tokens": [],
        }
        return session

    def preprocess_batch(
        self,
        *,
        req_ids: list[str],
        model_intermediate_buffer: dict[str, dict[str, Any]],
        device: torch.device,
    ) -> None:
        """Prepare new duplex acoustic frames before the runner's scalar fusion."""
        rows = ((req_id, model_intermediate_buffer.get(req_id)) for req_id in req_ids)
        self._prepare_duplex_frames(rows, device)

    def preprocess_batch_mrv2(self, *, req_infos: list[dict[str, Any]], device: torch.device) -> None:
        rows = ((require_request_id(merge_runtime_info(info), "thinker"), info) for info in req_infos)
        self._prepare_duplex_frames(rows, device)

    def _prepare_duplex_frames(self, rows: Iterable[tuple[str, dict[str, Any] | None]], device: torch.device) -> None:
        entries = []
        sessions = {}
        for request_id, info in rows:
            if not isinstance(info, dict):
                continue
            duplex = self._duplex_info(merge_runtime_info(info))
            if duplex is None:
                continue
            runtime_config = duplex.get("runtime_config")
            if not isinstance(runtime_config, dict):
                raise ValueError("Nemotron VoiceChat duplex input lacks runtime_config")
            # Prompt and function-boundary IDs are session-owned after creation;
            # the scalar path only rereads the PAD token ID each step.
            try:
                int(runtime_config["nvc_text_pad_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Nemotron VoiceChat duplex runtime token metadata is incomplete") from exc
            if request_id in sessions:
                raise ValueError("Nemotron VoiceChat perception batch contains a duplicate session")
            session = self._get_duplex_session(request_id, runtime_config, device)
            sessions[request_id] = session
            entries.append((session, duplex))
        self._duplex_stable_frames(entries, device)
        self._sessions.update(sessions)

    def preprocess_decode_batch_mrv2(
        self,
        *,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        req_infos: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        if not req_infos:
            return input_ids, input_embeds, []

        self.preprocess_batch_mrv2(req_infos=req_infos, device=input_ids.device)
        fused_rows: list[torch.Tensor] = []
        updates: list[dict[str, Any]] = []
        for row, info in enumerate(req_infos):
            _, fused, update = self.preprocess(input_ids[row : row + 1], None, **info)
            fused_rows.append(fused)
            updates.append(update)
        return input_ids, torch.cat(fused_rows, dim=0), updates

    def _duplex_stable_frame(
        self,
        session: dict[str, Any],
        duplex: dict[str, Any],
        device: torch.device,
    ) -> torch.Tensor:
        """Compute once per source_input_seq; retries reuse the committed frame."""
        self._duplex_stable_frames([(session, duplex)], device)
        return session["duplex_frame"]

    @torch.inference_mode()
    def _duplex_stable_frames(
        self,
        entries: list[tuple[dict[str, Any], dict[str, Any]]],
        device: torch.device,
    ) -> None:
        """Batch new frames while keeping each request's streaming state independent.

        Equal-length waveform windows share a mel call without padding their
        STFT boundaries. Conformer groups also require equal chunk widths and
        drop counts: stream-start and steady frames use different subsampling
        rules. Replayed appends do no work.
        """
        audio_groups: dict[int, list[_PerceptionFrame]] = defaultdict(list)
        seen: set[int] = set()
        for session, duplex in entries:
            if id(session) in seen:
                raise ValueError("Nemotron VoiceChat perception batch contains a duplicate session")
            seen.add(id(session))
            try:
                seq = int(duplex["source_input_seq"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Nemotron VoiceChat duplex input lacks source_input_seq") from exc
            if seq == session.get("last_input_seq"):
                continue
            frame = self._prepare_perception_frame(session, duplex, device, seq)
            audio_groups[frame.audio.numel()].append(frame)

        if not audio_groups:
            return
        encoder = self.perception.encoder
        encoder_groups: dict[tuple[int, int], list[tuple[_PerceptionFrame, torch.Tensor]]] = defaultdict(list)
        for frames in audio_groups.values():
            audio = torch.stack([frame.audio for frame in frames])
            processed, _ = self._streaming_preprocessor(
                input_signal=audio,
                length=torch.full((len(frames),), audio.shape[1], device=device, dtype=torch.long),
            )
            for row, frame in enumerate(frames):
                mel, drop = slice_perception_streaming_mel(
                    processed[row : row + 1],
                    frame.frame_idx,
                    encoder.streaming_cfg,
                    window_col0=frame.window_col0,
                )
                encoder_groups[(mel.shape[-1], drop)].append((frame, mel))

        pending_updates = []
        for (_, drop), group in encoder_groups.items():
            frames, chunks = zip(*group)
            # NeMo caches are [layers, batch, ...]; their valid lengths are [batch].
            cache_channel = torch.cat([frame.caches[0] for frame in frames], dim=1)
            cache_time = torch.cat([frame.caches[1] for frame in frames], dim=1)
            cache_channel_len = torch.cat([frame.caches[2] for frame in frames], dim=0)
            mel = torch.cat(chunks, dim=0).to(next(encoder.parameters()).dtype)
            encoded, encoded_len, channel, time, channel_len = encoder.cache_aware_stream_step(
                processed_signal=mel,
                processed_signal_length=torch.full((len(frames),), mel.shape[-1], device=device, dtype=torch.long),
                cache_last_channel=cache_channel,
                cache_last_time=cache_time,
                cache_last_channel_len=cache_channel_len,
                keep_all_outputs=True,
                drop_extra_pre_encoded=drop,
            )
            encoded, encoded_len = self.perception.modality_adapter(audio_signal=encoded, length=encoded_len)
            stable = self.perception.proj(encoded.transpose(1, 2)).to(self._dtype)
            if (
                stable.shape[:2] != (len(frames), 1)
                or encoded_len.numel() != len(frames)
                or not bool((encoded_len == 1).all())
            ):
                raise RuntimeError(
                    "Nemotron VoiceChat cache-aware perception must produce exactly "
                    f"one frame per 80 ms input; got encoded_len={encoded_len.tolist()}, shape={tuple(stable.shape)}"
                )
            for row, frame in enumerate(frames):
                # Own each row's storage so a paused session neither retains
                # other sessions' caches nor aliases a subsequent batch.
                pending_updates.append(
                    (
                        frame.session,
                        dict(
                            duplex_audio=frame.audio,
                            duplex_seq_base=frame.seq_base,
                            duplex_window_col0=frame.window_col0,
                            perception_cache_last_channel=channel[:, row : row + 1].clone(),
                            perception_cache_last_time=time[:, row : row + 1].clone(),
                            perception_cache_last_channel_len=channel_len[row : row + 1].clone(),
                            duplex_frame=stable[row].clone(),
                            last_input_seq=frame.source_input_seq,
                        ),
                    )
                )
        # A failed group must leave every session ready to retry the same input.
        for session, updates in pending_updates:
            session.update(updates)

    def _prepare_perception_frame(
        self,
        session: dict[str, Any],
        duplex: dict[str, Any],
        device: torch.device,
        source_input_seq: int,
    ) -> _PerceptionFrame:
        """Prepare the rolling window and caches without advancing request state."""
        last_input_seq = int(session.get("last_input_seq", 0))
        if source_input_seq < last_input_seq:
            raise ValueError(
                f"Nemotron VoiceChat duplex input sequence moved backwards: {source_input_seq} < {last_input_seq}"
            )

        raw = decode_pcm_f32le(duplex.get("payload"), exact_frame=True)
        frame_audio = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).to(device=device, dtype=torch.float32)
        audio = session.get("duplex_audio")
        seq_base = int(session.get("duplex_seq_base", 0))
        window_col0 = int(session.get("duplex_window_col0", 0))
        if isinstance(audio, torch.Tensor):
            if source_input_seq != last_input_seq + 1:
                raise ValueError(
                    "Nemotron VoiceChat cache-aware perception requires contiguous "
                    f"input frames; got sequence {source_input_seq} after {last_input_seq}"
                )
            audio = torch.cat([audio, frame_audio])
        else:
            # Stream start.  A session normally starts at input sequence 1;
            # seeing a later sequence means model-side session state was
            # dropped mid-stream (request abort racing an already-queued step,
            # or a stage-request re-open).  Restart perception from this frame
            # instead of failing the engine step.
            if source_input_seq != 1:
                logger.warning(
                    "Nemotron VoiceChat perception session reset mid-stream; restarting at input sequence %d.",
                    source_input_seq,
                )
            seq_base = source_input_seq - 1
            window_col0 = 0
            audio = frame_audio

        frame_idx = source_input_seq - 1 - seq_base

        encoder = self.perception.encoder
        streaming_cfg = encoder.streaming_cfg
        if frame_idx > 0:
            # Bound the rolling audio window: each mel column is local (STFT
            # centered on hop-aligned samples, no cross-stream normalization),
            # so only the columns the chunk slice consumes need to exist.
            # Keep a margin ahead of cache_start so reflect-pad/preemphasis
            # boundary effects at the trimmed window head never reach a
            # consumed column.
            hop = int(getattr(self._streaming_preprocessor.featurizer, "hop_length", 160))
            total_samples = window_col0 * hop + int(audio.numel())
            stream_total_cols = total_samples // hop + 1
            cache_start, _, _ = perception_chunk_geometry(frame_idx, stream_total_cols, streaming_cfg)
            desired_col0 = max(0, cache_start - _DUPLEX_MEL_MARGIN_COLS)
            if desired_col0 > window_col0:
                audio = audio[(desired_col0 - window_col0) * hop :]
                window_col0 = desired_col0
        if frame_idx == 0:
            caches = encoder.get_initial_cache_state(
                batch_size=1, dtype=next(encoder.parameters()).dtype, device=device
            )
        else:
            caches = tuple(
                session.get(key)
                for key in (
                    "perception_cache_last_channel",
                    "perception_cache_last_time",
                    "perception_cache_last_channel_len",
                )
            )
            if any(cache is None for cache in caches):
                raise RuntimeError("Nemotron VoiceChat perception cache is missing")
        return _PerceptionFrame(session, source_input_seq, seq_base, frame_idx, audio, window_col0, caches)

    def _preprocess_duplex(
        self,
        *,
        request_id: str,
        input_ids: torch.Tensor,
        info: dict[str, Any],
        duplex: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        device = input_ids.device
        runtime_config = duplex.get("runtime_config")
        if not isinstance(runtime_config, dict):
            raise ValueError("Nemotron VoiceChat duplex input lacks runtime_config")
        try:
            source_input_seq = int(duplex["source_input_seq"])
            pad_id = int(runtime_config["nvc_text_pad_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Nemotron VoiceChat duplex runtime token metadata is incomplete") from exc

        session = self._get_duplex_session(request_id, runtime_config, device)
        frame = self._duplex_stable_frame(session, duplex, device)
        if "prefill_embeds" not in session:
            prompt_ids = session["prompt_ids"]
            timeline = torch.cat(
                [self.embed_tokens(prompt_ids).to(self._dtype), frame],
                dim=0,
            )
            pad_ids = torch.full(
                (timeline.shape[0],),
                pad_id,
                dtype=torch.long,
                device=device,
            )
            session["prefill_embeds"] = self._fuse(pad_ids, timeline, pad_ids)
            del session["prompt_ids"]
        self._sessions[request_id] = session
        self._sync_tool_ack(session, runtime_config)
        if self._use_function_head:
            self._sync_forced_function_response(session, runtime_config)

        offset = max(0, int(info.get("_omni_num_computed_tokens", 0) or 0))
        span = int(input_ids.shape[0])
        prefill = session["prefill_embeds"]
        if offset + span <= int(prefill.shape[0]):
            session["sampling_frame_eligible"] = offset + span == int(prefill.shape[0])
            # Engine positions inside the fused prompt prefill (possibly
            # chunked).  The position decides, not the duplex input sequence:
            # after a mid-stream session reset the re-opened request prefills
            # its prompt again at a sequence far beyond 1.
            return (
                input_ids,
                prefill[offset : offset + span].to(self._dtype),
                {
                    "nvc_text_pad_id": pad_id,
                },
            )

        if int(input_ids.shape[0]) != 1:
            raise ValueError("Nemotron VoiceChat duplex continuation must schedule exactly one frame token")
        session["sampling_frame_eligible"] = True
        previous_function = info.get("nvc_prev_function_token")
        if previous_function is not None:
            if isinstance(previous_function, torch.Tensor):
                previous_function = previous_function.reshape(-1)[-1].item()
            session["func_token"] = int(previous_function)
        previous_text = self._duplex_previous_text_tokens.get(request_id)
        if previous_text is None:
            raise RuntimeError("Nemotron VoiceChat duplex continuation has no previous sampled text token")
        text_id = torch.tensor([previous_text], dtype=torch.long, device=device)
        function_id = torch.tensor(
            [int(session["func_token"])],
            dtype=torch.long,
            device=device,
        )
        fused = self._fuse(text_id, frame, function_id)
        return (
            input_ids,
            fused,
            {
                "meta": {"nvc_frame": source_input_seq - 1},
                "nvc_text_pad_id": pad_id,
            },
        )

    @staticmethod
    def _sync_tool_ack(session: dict[str, Any], runtime_config: dict[str, Any]) -> None:
        """Reconcile per-call on-hold speech with the outstanding-call ledger.

        The session publishes client-declared phrases as ordered runtime batches
        keyed by ``call_id``. The thinker adopts every generation above its
        watermark into a per-call queue, preserving publish order. Calls removed
        from ``nvc_outstanding_tool_calls`` by a result, cancellation, or timeout
        also lose their queued ack here; another still-pending call keeps its
        speech.
        """
        try:
            publication_generation = int(runtime_config.get("nvc_function_publication_generation", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("Nemotron VoiceChat function publication generation must be an integer") from exc
        session["nvc_function_publication_generation"] = publication_generation
        if session.get("nvc_awaiting_publication", False):
            try:
                publication_fence = int(session.get("nvc_publication_fence", publication_generation))
            except (TypeError, ValueError) as exc:
                raise ValueError("Nemotron VoiceChat function publication fence must be an integer") from exc
            if publication_generation > publication_fence:
                session["nvc_awaiting_publication"] = False
                session["nvc_publication_fence"] = publication_generation

        raw_outstanding = runtime_config.get("nvc_outstanding_tool_calls")
        outstanding = (
            [call for call in raw_outstanding if isinstance(call, str)] if isinstance(raw_outstanding, list) else []
        )
        session["nvc_outstanding_tool_calls"] = outstanding

        raw_queues = session.get("nvc_tool_ack_queues")
        queues = dict(raw_queues) if isinstance(raw_queues, dict) else {}
        raw_order = session.get("nvc_tool_ack_order")
        order = [call for call in raw_order if isinstance(call, str)] if isinstance(raw_order, list) else []
        for call_id in list(queues):
            if call_id not in outstanding:
                remainder = queues.pop(call_id, None)
                if session.get("nvc_speaking_call") == call_id:
                    session.pop("nvc_speaking_call")
                    finish_pads = session.pop("nvc_ack_finish_pads", 0)
                    session.pop("nvc_ack_tail_handoff", None)
                    if runtime_config.get("nvc_function_response_generation", 0) > session.get(
                        "function_response_generation", 0
                    ):
                        if not remainder:
                            session["nvc_result_pacing_budget"] = 0
                            continue
                        words = len(remainder)
                        while words and remainder[words - 1] == session.get("nvc_speaking_pad"):
                            words -= 1
                        # The talker can still be voicing the ACK after its
                        # last text token. Preserve the same tail on either
                        # side of that boundary, crediting PADs already sent.
                        # Only a result interrupting the acoustic tail needs
                        # a Talker boundary. Keep the original timeline if
                        # words are still pending or the tail already elapsed.
                        if not words and finish_pads:
                            session["nvc_ack_tail_handoff"] = True
                        if words or finish_pads:
                            finishing = remainder[: words + finish_pads]
                            session["nvc_finishing_ack"] = finishing
                            del remainder[: len(finishing)]
                        session["nvc_result_pacing_budget"] = min(len(remainder), _ACK_RESULT_PACING_FRAMES)
        order = [call_id for call_id in order if call_id in outstanding and call_id in queues]

        raw_batches = runtime_config.get("nvc_tool_ack_batches")
        batches = raw_batches if isinstance(raw_batches, list) else []
        try:
            watermark = int(session.get("nvc_tool_ack_generation", 0))
        except (TypeError, ValueError):
            return
        new_watermark = watermark
        for batch in batches:
            if not isinstance(batch, dict):
                continue
            try:
                generation = int(batch.get("generation", 0))
            except (TypeError, ValueError):
                continue
            if generation <= watermark:
                continue
            call_id = batch.get("call_id")
            if not isinstance(call_id, str) or call_id not in outstanding:
                continue
            tokens = batch.get("tokens")
            if not isinstance(tokens, list) or not tokens:
                continue
            queue = queues.setdefault(call_id, [])
            if not isinstance(queue, list):
                queue = []
                queues[call_id] = queue
            queue.extend(int(token) for token in tokens)
            if call_id not in order:
                order.append(call_id)
            new_watermark = max(new_watermark, generation)

        session["nvc_tool_ack_generation"] = new_watermark
        session["nvc_tool_ack_queues"] = queues
        session["nvc_tool_ack_order"] = order

    @staticmethod
    def _sync_forced_function_response(
        session: dict[str, Any],
        runtime_config: dict[str, Any],
    ) -> None:
        try:
            generation = int(runtime_config.get("nvc_function_response_generation", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("Nemotron VoiceChat function-response generation must be an integer") from exc
        seen = int(session.get("function_response_generation", 0))
        if generation < seen:
            raise ValueError("Nemotron VoiceChat function-response generation moved backwards")
        try:
            floor = int(runtime_config.get("nvc_function_response_floor_generation", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("Nemotron VoiceChat function-response floor must be an integer") from exc
        if floor < 0 or floor > generation:
            raise ValueError("Nemotron VoiceChat function-response floor is out of range")
        # Generations at or below the floor have already left the runtime's
        # queue -- an earlier request's thinker took them, or a cancelled epoch
        # dropped them -- so this request starts above them. The floor is the
        # only thing that can move the cursor without a batch.
        effective_seen = max(seen, floor)
        if generation > seen:
            raw_batches = runtime_config.get("nvc_function_response_batches")
            batches = raw_batches if isinstance(raw_batches, list) else []
            remaining: list[tuple[int, list[int]]] = []
            for raw_batch in batches:
                if not isinstance(raw_batch, dict):
                    raise ValueError("Nemotron VoiceChat function response batch must be an object")
                try:
                    batch_generation = int(raw_batch["generation"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("Nemotron VoiceChat function response batch requires a generation") from exc
                if batch_generation <= effective_seen:
                    continue
                raw_tokens = raw_batch.get("token_ids")
                if not isinstance(raw_tokens, list | tuple) or not raw_tokens:
                    raise ValueError("Nemotron VoiceChat function response requires token ids")
                remaining.append((batch_generation, [int(token_id) for token_id in raw_tokens]))
            # Everything above the cursor must be accounted for exactly once,
            # in order: a gap is a lost batch and a repeat would be spoken
            # twice. Validation finishes *before* the queue is touched, so a
            # rejected snapshot cannot leave half a result in model state.
            expected = effective_seen + 1
            for batch_generation, _ in remaining:
                if batch_generation != expected:
                    raise ValueError("Nemotron VoiceChat function-response generations are not contiguous")
                expected += 1
            if expected - 1 != generation:
                raise ValueError("Nemotron VoiceChat function-response batches are incomplete")
            queue = session.setdefault("forced_function_tokens", [])
            if not isinstance(queue, list):
                raise ValueError("Nemotron VoiceChat forced function-token queue is invalid")
            for _, token_ids in remaining:
                queue.extend(token_ids)
            session["function_response_generation"] = generation
        queue = session.get("forced_function_tokens")
        if session.get("nvc_finishing_ack"):
            return
        if not queue:
            session.pop("nvc_paced_result", None)
            session.pop("nvc_result_pacing_budget", None)
            session.pop("nvc_ack_tail_handoff", None)
        if session.get("forced_function_token") is None and isinstance(queue, list) and queue:
            # The closing tag can span multiple tokenizer IDs. Use the
            # actual queue boundary to start paced feedback after an ACK.
            if len(queue) == 1 and "nvc_result_pacing_budget" in session:
                session["nvc_reply_silence_budget"] = _ACK_REPLY_SILENCE_FRAMES
            budget = session.get("nvc_result_pacing_budget", 0)
            if budget:
                session["nvc_paced_result"] = True
                session["nvc_result_pacing_budget"] = budget - 1
            else:
                session.pop("nvc_paced_result", None)
            session["forced_function_token"] = int(queue[0])

    # ------------------------------------------------------------------
    # Per-request session.
    # ------------------------------------------------------------------
    def _load_audio(self, info: dict[str, Any], device: torch.device) -> torch.Tensor:
        audio = info.get("nvc_audio")
        if audio is None:
            raise ValueError(
                "NemotronVoiceChat thinker request is missing its audio: pass "
                "additional_information={'nvc_audio': <16 kHz mono float waveform>, "
                "'nvc_sr': 16000, 'nvc_prompt_token_ids': [...]}."
            )
        wav = torch.as_tensor(np.asarray(audio), dtype=torch.float32, device=device).reshape(-1)
        if wav.numel() == 0:
            raise ValueError("NemotronVoiceChat thinker received empty audio input.")
        sr = int(info.get("nvc_sr", 16000))
        expected_sr = int(getattr(self.config, "source_sample_rate", 16000))
        if sr != expected_sr:
            raise ValueError(
                f"NemotronVoiceChat thinker expects {expected_sr} Hz audio, got {sr} Hz — "
                "resample client-side (the offline example does this)."
            )
        return wav

    def _init_session(self, request_id: str, info: dict[str, Any], device: torch.device) -> dict[str, Any]:
        pad_id = self._resolve_special_ids()["pad"]
        wav = self._load_audio(info, device)

        prompt_ids = info.get("nvc_prompt_token_ids")
        if prompt_ids is None:
            raise ValueError(
                "NemotronVoiceChat thinker request is missing 'nvc_prompt_token_ids' "
                "(the system prompt token ids, [bos] + tokens + [eos])."
            )
        prompt_ids = torch.as_tensor(list(prompt_ids), dtype=torch.long, device=device)
        if prompt_ids.numel() == 0:
            raise ValueError("NemotronVoiceChat thinker requires a non-empty system prompt.")

        # Perception: mel + FastConformer + projection -> [N, hidden] frames.
        with torch.inference_mode():
            encoded, encoded_len = self.perception(
                input_signal=wav.unsqueeze(0).to(next(self.perception.parameters()).dtype),
                input_signal_length=torch.tensor([wav.numel()], device=device),
            )
        n_frames = int(encoded_len.reshape(-1)[0])
        audio_embeds = encoded[0, :n_frames].to(self._dtype)  # [N, H]
        expected = info.get("nvc_expected_frames")
        if expected is not None and int(expected) != n_frames:
            raise ValueError(
                f"NemotronVoiceChat frame-count mismatch: the request was sized for "
                f"{int(expected)} acoustic frames but perception produced {n_frames}. "
                "The example must size max_tokens with compute_acoustic_frame_count() (never min_tokens)."
            )

        p = int(prompt_ids.numel())
        validate_timeline_fits_max_model_len(
            logical_prompt_token_len=p,
            acoustic_frame_count=n_frames,
            max_model_len=int(self.vllm_config.model_config.max_model_len),
        )

        # Fused prefill embeds for positions 0..P (P prompt slots + frame 0).
        # All prompt positions use the PAD text channel (NeMo's
        # _get_bos_embedding returns the PAD embedding) and PAD function channel.
        timeline = torch.cat([self.embed_tokens(prompt_ids).to(self._dtype), audio_embeds[0:1]], dim=0)  # [P+1, H]
        pad_ids = torch.full((p + 1,), pad_id, dtype=torch.long, device=device)
        prefill = self._fuse(pad_ids, timeline, pad_ids)  # [P+1, H]

        session = {
            "audio_embeds": audio_embeds,
            "prefill_embeds": prefill,
            "prompt_len": p,
            "n_frames": n_frames,
            "func_token": int(pad_id),
            "decode_step": 0,
        }
        self._sessions[request_id] = session
        return session

    # ------------------------------------------------------------------
    # Omni AR hooks.
    # ------------------------------------------------------------------
    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None,
        **info_dict: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        info = merge_runtime_info(info_dict)
        device = input_ids.device
        span = int(input_ids.shape[0])
        is_prefill_raw = info.get("_omni_is_prefill")
        is_prefill = bool(is_prefill_raw) if isinstance(is_prefill_raw, bool) else span > 1
        request_id = require_request_id(info, "thinker")

        duplex = self._duplex_info(info)
        if duplex is not None:
            return self._preprocess_duplex(
                request_id=request_id,
                input_ids=input_ids,
                info=info,
                duplex=duplex,
            )
        if is_prefill or request_id not in self._sessions:
            session = self._sessions.get(request_id) or self._init_session(request_id, info, device)
            offset = max(0, int(info.get("_omni_num_computed_tokens", 0) or 0))
            prefill: torch.Tensor = session["prefill_embeds"]
            if offset + span > prefill.shape[0]:
                raise ValueError(
                    f"NemotronVoiceChat thinker prefill span [{offset}, {offset + span}) exceeds "
                    f"the fused prompt length {prefill.shape[0]}; the request prompt must be "
                    "the system prompt tokens plus exactly one placeholder position."
                )
            return input_ids, prefill[offset : offset + span].to(self._dtype), {}

        session = self._sessions[request_id]
        pad_id = self._resolve_special_ids()["pad"]

        # Function channel: greedy argmax over the PREVIOUS position's hidden,
        # computed by postprocess right after each forward. At the first decode
        # step this is the prefill's last position (acoustic frame 0), matching
        # NeMo's gen_function[prompt_len]. The cumulative debug timeline
        # (nvc_function_tokens) is owned by postprocess, which also covers the
        # final acoustic frame (no later preprocess exists for it).
        if self._use_function_head:
            prev_func = info.get("nvc_prev_function_token")
            if prev_func is not None:
                token = int(prev_func.reshape(-1)[0]) if isinstance(prev_func, torch.Tensor) else int(prev_func)
                session["func_token"] = token

        # Position-addressed frame index: decode of vLLM position P+k consumes
        # acoustic frame k (frame 0 was the last prefill position). Deriving it
        # from _omni_num_computed_tokens keeps preprocess idempotent — if the
        # runner ever re-enters the same decode position (preemption or
        # recompute), the audio pointer stays aligned with the text channel
        # instead of silently advancing. Falls back to a call counter only if
        # the runner did not inject the key.
        computed = info.get("_omni_num_computed_tokens")
        if computed is not None:
            frame_idx = int(computed) - int(session["prompt_len"])
        else:
            frame_idx = int(session["decode_step"]) + 1
        session["decode_step"] = frame_idx
        n_frames = int(session["n_frames"])
        if frame_idx < 1:
            raise ValueError(
                f"NemotronVoiceChat thinker derived decode frame index {frame_idx} "
                f"(computed_tokens={computed}, prompt_len={session['prompt_len']}); "
                "decode must start at acoustic frame 1."
            )
        if frame_idx >= n_frames:
            raise ValueError(
                f"NemotronVoiceChat thinker was asked for decode step {frame_idx} but only "
                f"{n_frames} acoustic frames exist; max_tokens must equal the frame count."
            )
        text_prev = input_ids.reshape(-1)[:1].to(torch.long)
        func_prev = torch.full_like(text_prev, session["func_token"] if self._use_function_head else pad_id)
        frame = session["audio_embeds"][frame_idx : frame_idx + 1]
        fused = self._fuse(text_prev, frame, func_prev)  # [1, H]

        info_update: dict[str, Any] = {
            "meta": {"nvc_frame": frame_idx},
            "nvc_text_pad_id": pad_id,
        }
        return input_ids, fused, info_update

    def postprocess(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Greedy function-channel token from this step's last hidden.

        Runs after EVERY forward (prefill and each decode step), so the final
        acoustic frame's token is covered too — NeMo produces gen_function for
        every non-prompt position. ``nvc_prev_function_token`` is load-bearing
        (it feeds the next step's fusion at weight 2.0). The cumulative debug
        timeline (``nvc_function_tokens``, one entry per acoustic frame) costs
        a host sync plus a growing concat per step, so it is only accumulated
        when ``NEMOTRON_VOICECHAT_DEBUG_FUNCTION_TIMELINE=1``.
        On multi-chunk prefill, only the final chunk (whose forward covers the
        last prefill position, acoustic frame 0) contributes a token.
        """
        request_id = kwargs.get("request_id")
        if request_id is None:
            request_id = kwargs.get("req_id")
        session = self._sessions.get(request_id) if isinstance(request_id, str) else None
        if (
            getattr(self, "_mrv2_duplex_sampling", False)
            and session is not None
            and "sampling_frame_eligible" in session
        ):
            # The registered sampler owns duplex feedback, including discarded
            # prefill rows. Offline requests retain the ordinary hook below.
            return {}
        if hidden_states is None or hidden_states.numel() == 0 or not self._use_function_head:
            return {}
        if kwargs.get("_omni_is_prefill"):
            computed = int(kwargs.get("_omni_num_computed_tokens", 0) or 0)
            prompt_len = int(kwargs.get("_omni_prompt_len", 0) or 0)
            if prompt_len and computed + int(hidden_states.shape[0]) < prompt_len:
                return {}  # intermediate prefill chunk: frame 0 not reached yet
        multimodal_outputs = kwargs.get("multimodal_outputs")
        token = multimodal_outputs.get("nvc_function_token") if isinstance(multimodal_outputs, dict) else None
        if not isinstance(token, torch.Tensor) or token.numel() == 0:
            with torch.inference_mode():
                func_logits = self.function_head(hidden_states[-1, :].reshape(1, -1).to(self._dtype))
            token = func_logits.argmax(dim=-1)
        token = token.reshape(-1)[-1].reshape(()).detach()
        if session is not None:
            forced = session.pop("forced_function_token", None)
            if isinstance(forced, int):
                queue = session.get("forced_function_tokens")
                if not isinstance(queue, list) or not queue or queue.pop(0) != forced:
                    raise RuntimeError("Nemotron VoiceChat forced function-token queue lost alignment")
                # The client list is per request, but this hook receives the
                # whole batch output. Recompute from this request's hidden
                # slice, then apply the same override the client token used.
                token = torch.full_like(token, forced)
            # StreamingUpdate replaces the runner payload at each append;
            # retain the function channel in model-owned session state.
            session["func_token"] = int(token.item())
        update: dict[str, Any] = {"nvc_prev_function_token": token}
        if os.environ.get("NEMOTRON_VOICECHAT_DEBUG_FUNCTION_TIMELINE", "0") == "1":
            existing = kwargs.get("nvc_function_tokens")
            if isinstance(existing, torch.Tensor) and existing.numel() > 0:
                update["nvc_function_tokens"] = torch.cat([existing.reshape(-1).cpu(), token.reshape(1).cpu()])
            else:
                update["nvc_function_tokens"] = token.reshape(1).cpu()
        return update

    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        for request_id in finished_req_ids:
            self._sessions.pop(str(request_id), None)
            self._duplex_previous_text_tokens.pop(str(request_id), None)

    # ------------------------------------------------------------------
    # Weights.
    # ------------------------------------------------------------------
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Route the unified checkpoint into the thinker's components.

        * ``stt_model.llm.*`` -> vLLM NemotronH (renamed to ``backbone.*``; the
          separate ``stt_model.embed_tokens`` doubles as ``backbone.embeddings``
          since the checkpoint keeps a single shared text embedding).
        * ``stt_model.lm_head.weight`` -> the backbone's ``lm_head``.
        * ``stt_model.embed_tokens/function_head`` -> the fusion embedding /
          function head.
        * ``stt_model.perception.*`` -> the vendored Conformer.
        * everything else (``rnnt_*``, ``tts_model.*``) is skipped lazily.
        """
        loaded: set[str] = set()
        lm_weights: list[tuple[str, torch.Tensor]] = []
        perception_state: dict[str, torch.Tensor] = {}
        embed_weight: torch.Tensor | None = None

        for name, tensor in weights:
            if name.startswith("stt_model.llm."):
                lm_weights.append(("backbone." + name.removeprefix("stt_model.llm."), tensor))
            elif name == "stt_model.lm_head.weight":
                lm_weights.append(("lm_head.weight", tensor))
            elif name == "stt_model.embed_tokens.weight":
                embed_weight = tensor
            elif name == "stt_model.function_head.weight":
                with torch.no_grad():
                    self.function_head.weight.copy_(tensor)
                loaded.add("function_head.weight")
            elif name.startswith("stt_model.perception."):
                perception_state[name.removeprefix("stt_model.perception.")] = tensor

        if embed_weight is None:
            raise ValueError("Checkpoint is missing 'stt_model.embed_tokens.weight'.")
        if not lm_weights:
            raise ValueError("Checkpoint is missing the 'stt_model.llm.*' backbone subtree.")
        if not perception_state:
            raise ValueError("Checkpoint is missing the 'stt_model.perception.*' subtree.")
        if "function_head.weight" not in loaded and self._use_function_head:
            raise ValueError("Checkpoint is missing 'stt_model.function_head.weight'.")

        with torch.no_grad():
            self.embed_tokens.weight.copy_(embed_weight)
        loaded.add("embed_tokens.weight")

        # The vLLM NemotronH model expects an input embedding; the checkpoint's
        # shared embed_tokens fills that slot (inputs_embeds bypass it at runtime).
        lm_weights.append(("backbone.embeddings.weight", embed_weight))
        lm_loaded = self.language_model.load_weights(iter(lm_weights))
        loaded |= {f"language_model.{n}" for n in lm_loaded}

        missing, unexpected = self.perception.load_state_dict(perception_state, strict=False)
        if missing:
            raise ValueError(f"NemotronVoiceChat perception is missing weights: {sorted(missing)[:10]} ...")
        if unexpected:
            logger.warning(
                "NemotronVoiceChat perception ignoring %d unexpected tensors (e.g. %s)",
                len(unexpected),
                sorted(unexpected)[:5],
            )
        device = self.vllm_config.device_config.device
        self.perception.to(device=device, dtype=self._dtype).eval()
        # Keep the deterministic mel frontend in fp32, matching NeMo's
        # PerceptionCacheManager.  Its output is cast only at the encoder edge.
        self._streaming_preprocessor.to(device=device, dtype=torch.float32).eval()
        self.embed_tokens.to(device=device, dtype=self._dtype)
        self.function_head.to(device=device, dtype=self._dtype)
        loaded |= {f"perception.{n}" for n in perception_state}
        logger.info(
            "NemotronVoiceChat thinker loaded: %d backbone tensors, %d perception tensors, "
            "fusion weights (text=%.1f, audio=%.1f, function=%.1f)",
            len(lm_weights),
            len(perception_state),
            self._w_text,
            self._w_audio,
            self._w_func,
        )
        return loaded
