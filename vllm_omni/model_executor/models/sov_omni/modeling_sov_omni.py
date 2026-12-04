# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optimized SOV-Omni-1-Mini model implementation for vLLM-Omni.

Builds on vLLM's native ``UltravoxModel`` with three zero-accuracy-loss
runtime optimizations tailored to SOV-Omni-1-Mini's Whisper large-v3-turbo
encoder + 8x SwiGLU projector + Gemma 4 31B architecture:

1. **Zero-sync CPU audio slicing**: keeps ``audio_token_len`` on the host CPU
   so per-audio embedding slicing never triggers GPU-to-CPU synchronization
   (eliminating ``embeddings[mask]`` ``torch.nonzero`` and ``.item()`` stalls).
2. **Cached static encoder attention metadata**: SOV-Omni pads every 30 s
   audio chunk to full 3000 mel frames (1500 encoder frames); full-context
   ``cu_seqlens`` / ``max_seqlen`` metadata is cached per ``(batch_size,
   seq_len)`` instead of being rebuilt via NumPy + H2D transfer on every turn.
3. **CUDA-graphed audio tower + projector**: captures and replays the entire
   32-layer Whisper encoder + 8x frame stacker + SwiGLU projector as a single
   CUDA graph per chunk batch-size bucket (sharing one CUDA graph memory pool),
   collapsing ~350 eager kernel launches per turn into one graph replay.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size, graph_capture
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import MulAndSilu
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.ultravox import (
    UltravoxAudioInputs,
    UltravoxDummyInputsBuilder,
    UltravoxFeedForwardProjector,
    UltravoxModel,
    UltravoxMultiModalProcessor,
    UltravoxProcessingInfo,
    _build_chunk_attn_metadata,
    pad_and_concat_to_dim3,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.audio import AudioResampler
from vllm.multimodal.inputs import MultiModalFieldConfig, NestedTensors
from vllm.multimodal.parse import MultiModalDataParser
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture

from vllm_omni.model_executor.models.sov_omni.fast_mel import FastWhisperMelExtractor
from vllm_omni.model_executor.models.sov_omni.fused_ops import (
    fused_gelu_transpose_add_pos,
    fused_logit_softcap_,
    fused_mul_and_silu_rms_norm,
    fused_pad_stack_rms_norm,
    fused_residual_layer_norm_,
)

logger = init_logger(__name__)

# Power-of-two chunk batch buckets captured into CUDA graphs (descending for
# greedy decomposition of arbitrary batch sizes without wasted FLOPs).
_AUDIO_CG_BUCKETS: tuple[int, ...] = (16, 8, 4, 2, 1)


def _audio_cudagraph_enabled(vllm_config: VllmConfig) -> bool:
    if vllm_config.model_config.enforce_eager:
        return False
    return torch.cuda.is_available()


@dataclass
class _CapturedAudioGraph:
    graph: torch.cuda.CUDAGraph
    static_input: torch.Tensor
    static_output: torch.Tensor


try:
    import soxr as _soxr  # noqa: F401

    _HAS_SOXR = True
except ImportError:
    _HAS_SOXR = False


class SovOmniProcessingInfo(UltravoxProcessingInfo):
    """Processing info for SOV-Omni-1-Mini (Whisper large-v3-turbo + Gemma 4)."""

    def get_data_parser(self) -> MultiModalDataParser:
        parser = super().get_data_parser()
        if _HAS_SOXR:
            # soxr is ~2.3x faster than vLLM's default torchaudio sinc resampler
            # (0.63ms vs 1.46ms on 24kHz->16kHz Seed-TTS-Eval clips) with HQ quality.
            parser.audio_resampler = AudioResampler(
                target_sr=parser.audio_resampler.target_sr,
                method="soxr",
            )
        return parser


class SovOmniDummyInputsBuilder(UltravoxDummyInputsBuilder):
    """Dummy multimodal input builder for SOV-Omni-1-Mini."""


class SovOmniMultiModalProcessor(UltravoxMultiModalProcessor):
    """Multimodal processor with fast zero-tail-skip mel extraction and CPU token lengths."""

    def _get_fast_mel_extractor(self) -> FastWhisperMelExtractor:
        extractor = getattr(self, "_fast_mel_extractor", None)
        if extractor is None:
            extractor = FastWhisperMelExtractor(self.info.get_feature_extractor())
            self._fast_mel_extractor = extractor
        return extractor

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        audios = hf_data.get("audios")
        if audios is None:
            audios = hf_data.get("audio")
        has_audios = audios is not None and (not isinstance(audios, (list, tuple)) or len(audios) > 0)
        if has_audios:
            audio_list = list(audios) if isinstance(audios, (list, tuple)) else [audios]
            hf_cfg = self.info.ctx.model_config.hf_config
            stack_factor = int(getattr(hf_cfg, "stack_factor", 8))
            feats = self._get_fast_mel_extractor().extract_batch(
                audio_list,
                encoder_ds_factor=2,
                stack_factor=stack_factor,
                out_dtype=torch.bfloat16,
                compact=True,
            )
            data: dict[str, object] = dict(feats)
            text = hf_data.get("text")
            if text is not None:
                tokenizer = self.info.get_tokenizer()
                tok_kwargs = {k: v for k, v in hf_kwargs.items() if k in ("truncation", "max_length", "padding")}
                add_special_tokens = bool(hf_kwargs.get("add_special_tokens", False))
                tok_out = tokenizer(text, return_tensors="pt", add_special_tokens=add_special_tokens, **tok_kwargs)
                data.update(tok_out)
            return BatchFeature(data=data)
        return super()._call_hf_processor(hf_data, hf_kwargs)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        num_chunks = hf_inputs.get("audio_num_chunks", torch.zeros(0))
        return dict(
            audio_features=MultiModalFieldConfig.flat_from_sizes("audio", num_chunks),
            # Used purely to slice/split per-audio embeddings; keeping it on CPU
            # eliminates GPU->CPU syncs in _process_audio_input.
            audio_token_len=MultiModalFieldConfig.flat_from_sizes("audio", num_chunks, keep_on_cpu=True),
            audio_lens=MultiModalFieldConfig.flat_from_sizes("audio", num_chunks, keep_on_cpu=True),
            audio_pad_fill=MultiModalFieldConfig.flat_from_sizes("audio", num_chunks, keep_on_cpu=True),
            audio_num_chunks=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
            audio_embeds=MultiModalFieldConfig.batched("audio"),
            audio_num_tokens=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        )


@MULTIMODAL_REGISTRY.register_processor(
    SovOmniMultiModalProcessor,
    info=SovOmniProcessingInfo,
    dummy_inputs=SovOmniDummyInputsBuilder,
)
class SovOmniForConditionalGeneration(UltravoxModel):
    """Optimized UltravoxModel subclass for Salesforce SOV-Omni-1-Mini."""

    # Hybrid Gemma 4 KV cache (50 SWA + 10 Global) uses native vLLM KV cache only;
    # declaring this enables native hybrid prefix caching and speculative decoding.
    uses_native_kv_cache_only = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._use_audio_cudagraph = (
            _audio_cudagraph_enabled(vllm_config)
            and not self.pad_audio_to_max_context
            and isinstance(self.multi_modal_projector, UltravoxFeedForwardProjector)
        )
        self._audio_cudagraph_failed = False
        self._audio_cg_pool: tuple[int, int] | None = None
        self._audio_cg_stream: torch.cuda.Stream | None = None
        self._audio_cg_failed_buckets: set[int] = set()
        self._audio_graphs: dict[tuple[int, int, int, torch.dtype, torch.device], _CapturedAudioGraph] = {}
        self._static_attn_meta_cache: dict[tuple[int, int, torch.device], dict[str, torch.Tensor | None]] = {}
        self._current_pad_fill: object = None

    def _get_full_context_attn_metadata(
        self,
        batch_size: int,
        seq_len: int,
        d_model: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor | None]:
        key = (batch_size, seq_len, device)
        cached = self._static_attn_meta_cache.get(key)
        if cached is not None:
            return cached
        full_lens = torch.full((batch_size,), seq_len, dtype=torch.long)
        meta = _build_chunk_attn_metadata(
            self.audio_tower.layers[0].self_attn.attn,
            full_lens,
            seq_len,
            d_model,
            device,
        )
        self._static_attn_meta_cache[key] = meta
        return meta

    def _run_full_context_encoder_and_projector(
        self,
        input_features: torch.Tensor,
        attn_metadata: dict[str, torch.Tensor | None],
    ) -> torch.Tensor:
        """Run Whisper encoder + feed-forward projector on full-context chunks."""
        tower = self.audio_tower
        # Fused stem: conv1 -> gelu -> conv2 -> coalesced 2D fused(gelu + transpose + pos_embed)
        inputs_embeds = F.gelu(tower.conv1(input_features))
        inputs_embeds = tower.conv2(inputs_embeds)
        batch_size, d_model, seq_len = inputs_embeds.shape
        embed_pos = tower.embed_positions.weight[:seq_len].contiguous()
        hidden_states = fused_gelu_transpose_add_pos(inputs_embeds, embed_pos)

        if batch_size >= 16:
            # In-place residual + exact-D vectorized LayerNorm across 32 Whisper layers
            # (empirically faster at B>=16; smaller batches use PyTorch ATen LayerNorm).
            residual = hidden_states
            ln0 = tower.layers[0].self_attn_layer_norm
            hidden_states = F.layer_norm(residual, (d_model,), ln0.weight, ln0.bias, ln0.eps)
            num_layers = len(tower.layers)
            for layer_idx, encoder_layer in enumerate(tower.layers):
                attn_out = encoder_layer.self_attn(hidden_states=hidden_states, **attn_metadata)
                fln = encoder_layer.final_layer_norm
                hidden_states, residual = fused_residual_layer_norm_(
                    attn_out,
                    residual,
                    fln.weight,
                    fln.bias,
                    fln.eps,
                )
                mlp_out = encoder_layer.mlp(hidden_states)
                next_ln = (
                    tower.layers[layer_idx + 1].self_attn_layer_norm if layer_idx + 1 < num_layers else tower.layer_norm
                )
                hidden_states, residual = fused_residual_layer_norm_(
                    mlp_out,
                    residual,
                    next_ln.weight,
                    next_ln.bias,
                    next_ln.eps,
                )
            hidden_states = hidden_states.view(batch_size, seq_len, d_model)
        else:
            for encoder_layer in tower.layers:
                hidden_states = encoder_layer(hidden_states, **attn_metadata)
            hidden_states = hidden_states.reshape(batch_size, seq_len, d_model)
            hidden_states = tower.layer_norm(hidden_states).to(tower.dtype)

        proj = self.multi_modal_projector
        if (
            isinstance(proj, UltravoxFeedForwardProjector)
            and isinstance(proj.ln_pre, RMSNorm)
            and proj.ln_pre.weight is not None
        ):
            x = fused_pad_stack_rms_norm(
                hidden_states,
                proj.ln_pre.weight,
                proj._pad_and_stack.stack_factor,
                eps=proj.ln_pre.variance_epsilon,
            )
            x, _ = proj.linear_1(x)
            if isinstance(proj.act, MulAndSilu) and isinstance(proj.ln_mid, RMSNorm) and proj.ln_mid.weight is not None:
                x = fused_mul_and_silu_rms_norm(
                    x,
                    proj.ln_mid.weight,
                    eps=proj.ln_mid.variance_epsilon,
                )
            else:
                x = proj.act(x)
                x = proj.ln_mid(x)
            x, _ = proj.linear_2(x)
            x = proj.ln_post(x)
            return x

        x = proj._pad_and_stack(hidden_states)
        x = proj.ln_pre(x)
        x, _ = proj.linear_1(x)
        x = proj.act(x)
        x = proj.ln_mid(x)
        x, _ = proj.linear_2(x)
        x = proj.ln_post(x)
        return x

    def capture_first_frame_graphs(self) -> None:
        """Pre-capture audio encoder+projector CUDA graphs largest-first at startup.

        Invoked automatically by ``OmniGPUModelRunner.capture_model`` after LLM
        graphs are captured so serving never triggers mid-flight capture or races
        with async scheduling / output copy streams.
        """
        if not self._use_audio_cudagraph or self._audio_cudagraph_failed:
            return
        param = next(self.audio_tower.parameters(), None)
        if param is None or param.device.type != "cuda":
            return
        device = param.device
        dtype = self.audio_tower.dtype
        num_mel_bins = int(self.audio_tower.conv1.in_channels)
        mel_frames = int(self.audio_tower.max_context_length)
        for bucket in _AUDIO_CG_BUCKETS:
            self._get_or_capture_audio_graph(bucket, num_mel_bins, mel_frames, dtype, device)

    def _get_or_capture_audio_graph(
        self,
        batch_size: int,
        num_mel_bins: int,
        mel_frames: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> _CapturedAudioGraph | None:
        key = (batch_size, num_mel_bins, mel_frames, dtype, device)
        entry = self._audio_graphs.get(key)
        if entry is not None:
            return entry
        if (
            self._audio_cudagraph_failed
            or batch_size in self._audio_cg_failed_buckets
            or torch.cuda.is_current_stream_capturing()
        ):
            return None

        try:
            seq_len = (mel_frames - 1) // 2 + 1
            d_model = self.audio_tower.embed_positions.weight.shape[-1]
            attn_metadata = self._get_full_context_attn_metadata(batch_size, seq_len, d_model, device)

            static_input = torch.zeros(
                (batch_size, num_mel_bins, mel_frames),
                dtype=dtype,
                device=device,
            )

            tp_size = 1
            try:
                tp_size = get_tensor_model_parallel_world_size()
            except Exception:
                tp_size = 1
            tp_ctx = graph_capture(device) if tp_size > 1 else nullcontext(None)

            replay_stream = torch.cuda.current_stream(device=device)
            with torch.inference_mode(), freeze_gc_for_cudagraph_capture(), tp_ctx as cg_ctx:
                # Honor vLLM's TP graph_capture stream contract when tp_size > 1;
                # for tp_size == 1 reuse a single persistent capture stream across buckets.
                if cg_ctx is not None and getattr(cg_ctx, "stream", None) is not None:
                    capture_stream = cg_ctx.stream
                else:
                    if self._audio_cg_stream is None:
                        self._audio_cg_stream = torch.cuda.Stream(device=device)
                    capture_stream = self._audio_cg_stream

                capture_stream.wait_stream(replay_stream)
                with torch.cuda.stream(capture_stream):
                    warmup_out = self._run_full_context_encoder_and_projector(static_input, attn_metadata)
                    warmup_out = self._run_full_context_encoder_and_projector(static_input, attn_metadata)
                # Allocate static_output OUTSIDE the graph pool so later captures
                # reusing the pool can never overlap with live output buffers.
                static_output = torch.empty_like(warmup_out)
                del warmup_out

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph,
                    pool=self._audio_cg_pool,
                    stream=capture_stream,
                    capture_error_mode="thread_local",
                ):
                    out = self._run_full_context_encoder_and_projector(static_input, attn_metadata)
                    static_output.copy_(out)
                replay_stream.wait_stream(capture_stream)
                if self._audio_cg_pool is None:
                    self._audio_cg_pool = graph.pool()

            entry = _CapturedAudioGraph(
                graph=graph,
                static_input=static_input,
                static_output=static_output,
            )
            self._audio_graphs[key] = entry
            logger.info(
                "Captured SOV-Omni audio encoder+projector CUDA graph for batch_size=%d, mel=(%d, %d).",
                batch_size,
                num_mel_bins,
                mel_frames,
            )
            return entry
        except Exception as exc:
            logger.warning(
                "SOV-Omni audio CUDA graph capture failed for batch_size=%d (%s); skipping this bucket.",
                batch_size,
                exc,
            )
            self._audio_cg_failed_buckets.add(batch_size)
            if batch_size == 1:
                self._audio_cudagraph_failed = True
            return None

    def _run_full_context_fast_path(self, audio_features: torch.Tensor) -> torch.Tensor:
        """Encode full-context (3000-frame) mel batches via CUDA graphs or cached metadata."""
        batch_size, num_mel_bins, mel_frames = audio_features.shape
        device = audio_features.device
        dtype = audio_features.dtype

        if self._use_audio_cudagraph and not self._audio_cudagraph_failed and device.type == "cuda":
            # Greedy decomposition into captured power-of-two buckets (16, 8, 4, 2, 1)
            # avoids wasted Whisper FLOPs while keeping every sub-batch graphed.
            outputs: list[torch.Tensor] = []
            offset = 0
            remaining = batch_size
            all_graphed = True
            while remaining > 0:
                bucket = next(
                    (b for b in _AUDIO_CG_BUCKETS if b <= remaining and b not in self._audio_cg_failed_buckets),
                    None,
                )
                if bucket is None:
                    all_graphed = False
                    break
                captured = self._get_or_capture_audio_graph(bucket, num_mel_bins, mel_frames, dtype, device)
                if captured is None:
                    all_graphed = False
                    break
                captured.static_input.copy_(audio_features[offset : offset + bucket])
                captured.graph.replay()
                # Clone so subsequent replays in the same batch or future turns
                # cannot clobber the returned view.
                outputs.append(captured.static_output.clone())
                offset += bucket
                remaining -= bucket
            if all_graphed:
                return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

        # Cached-metadata eager fallback (still avoids per-call NumPy/H2D rebuilds).
        seq_len = (mel_frames - 1) // 2 + 1
        d_model = self.audio_tower.embed_positions.weight.shape[-1]
        out_chunks: list[torch.Tensor] = []
        max_bs = _AUDIO_CG_BUCKETS[0]
        for start in range(0, batch_size, max_bs):
            sub = audio_features[start : start + max_bs]
            meta = self._get_full_context_attn_metadata(sub.shape[0], seq_len, d_model, device)
            out_chunks.append(self._run_full_context_encoder_and_projector(sub, meta))
        return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)

    def _is_full_context_batch(self, audio_features: torch.Tensor, audio_lens: torch.Tensor) -> bool:
        if not isinstance(self.multi_modal_projector, UltravoxFeedForwardProjector):
            return False
        if self.pad_audio_to_max_context:
            return False
        mel_frames = audio_features.shape[-1]
        if mel_frames != self.audio_tower.max_context_length:
            return False
        if isinstance(audio_lens, torch.Tensor):
            if audio_lens.is_cuda:
                return False
            lens_list = audio_lens.tolist()
        else:
            lens_list = list(audio_lens)
        return all(int(length) == mel_frames for length in lens_list)

    def _audio_features_to_embeddings(
        self,
        input_features: torch.Tensor,
        audio_lens: torch.Tensor,
        audio_token_len: torch.Tensor,
    ) -> torch.Tensor:
        audio_features = input_features.to(self.audio_tower.dtype)
        if self._is_full_context_batch(audio_features, audio_lens):
            return self._run_full_context_fast_path(audio_features)
        return super()._audio_features_to_embeddings(audio_features, audio_lens, audio_token_len)

    def _run_full_context_sliced_fast_path(
        self,
        audio_features: torch.Tensor,
        token_lens: Sequence[int],
    ) -> list[torch.Tensor] | None:
        """Graph-replay full-context chunks and clone ONLY the valid token slice per chunk."""
        batch_size, num_mel_bins, mel_frames = audio_features.shape
        device = audio_features.device
        dtype = audio_features.dtype

        if not (self._use_audio_cudagraph and not self._audio_cudagraph_failed and device.type == "cuda"):
            return None

        sliced_chunks: list[torch.Tensor] = []
        offset = 0
        remaining = batch_size
        while remaining > 0:
            bucket = next(
                (b for b in _AUDIO_CG_BUCKETS if b <= remaining and b not in self._audio_cg_failed_buckets),
                None,
            )
            if bucket is None:
                return None
            captured = self._get_or_capture_audio_graph(bucket, num_mel_bins, mel_frames, dtype, device)
            if captured is None:
                return None
            captured.static_input.copy_(audio_features[offset : offset + bucket])
            captured.graph.replay()
            # Slice BEFORE clone: copies only valid tokens (e.g. 25 instead of 188 for a 4s turn).
            for local_i in range(bucket):
                tok_len = int(token_lens[offset + local_i])
                sliced_chunks.append(captured.static_output[local_i, :tok_len].clone())
            offset += bucket
            remaining -= bucket
        return sliced_chunks

    def _parse_and_validate_audio_input(self, **kwargs: object) -> UltravoxAudioInputs | None:
        # Stash compact-mel tail fill constants (kept on CPU) without mutating the
        # TensorSchema returned by super()._parse_and_validate_audio_input.
        self._current_pad_fill = kwargs.get("audio_pad_fill")
        return super()._parse_and_validate_audio_input(**kwargs)

    @staticmethod
    def _flatten_compact_audio_chunks(data: NestedTensors, target_dtype: torch.dtype) -> list[torch.Tensor]:
        """Flatten nested/batched ``audio_features`` into per-chunk ``(n_mels, active_t)`` tensors."""
        chunks: list[torch.Tensor] = []

        def _visit(item: object) -> None:
            if isinstance(item, torch.Tensor):
                t = item if item.dtype == target_dtype else item.to(target_dtype)
                if t.ndim == 2:
                    chunks.append(t)
                elif t.ndim == 3:
                    for i in range(t.shape[0]):
                        chunks.append(t[i])
                else:
                    for i in range(t.shape[0]):
                        _visit(t[i])
            elif isinstance(item, (list, tuple)):
                for sub in item:
                    _visit(sub)

        _visit(data)
        return chunks

    def _run_compact_full_context_sliced_fast_path(
        self,
        chunks: list[torch.Tensor],
        pad_fills: Sequence[float],
        token_lens: Sequence[int],
    ) -> list[torch.Tensor] | None:
        """Expand compact active-only mel chunks directly into static CUDA graph buffers."""
        if not chunks:
            return []
        mel_frames = int(self.audio_tower.max_context_length)
        num_mel_bins = int(chunks[0].shape[0])
        device = chunks[0].device
        dtype = chunks[0].dtype

        if not (self._use_audio_cudagraph and not self._audio_cudagraph_failed and device.type == "cuda"):
            return None

        batch_size = len(chunks)
        sliced_chunks: list[torch.Tensor] = []
        offset = 0
        remaining = batch_size
        while remaining > 0:
            bucket = next(
                (b for b in _AUDIO_CG_BUCKETS if b <= remaining and b not in self._audio_cg_failed_buckets),
                None,
            )
            if bucket is None:
                return None
            captured = self._get_or_capture_audio_graph(bucket, num_mel_bins, mel_frames, dtype, device)
            if captured is None:
                return None
            # Expand each chunk's active frames + exact constant silent tail directly
            # into static_input on GPU at GDDR7 bandwidth (zero intermediate 3000-frame alloc).
            for local_i in range(bucket):
                idx = offset + local_i
                chunk = chunks[idx]
                t_active = int(chunk.shape[-1])
                if t_active >= mel_frames:
                    captured.static_input[local_i].copy_(chunk[:, :mel_frames])
                else:
                    captured.static_input[local_i, :, :t_active].copy_(chunk)
                    captured.static_input[local_i, :, t_active:].fill_(float(pad_fills[idx]))
            captured.graph.replay()
            for local_i in range(bucket):
                tok_len = int(token_lens[offset + local_i])
                sliced_chunks.append(captured.static_output[local_i, :tok_len].clone())
            offset += bucket
            remaining -= bucket
        return sliced_chunks

    @staticmethod
    def _flatten_cpu_scalars(val: object) -> list[float]:
        """Flatten nested tensors/sequences of host-resident scalars without GPU sync."""
        out: list[float] = []

        def _visit(item: object) -> None:
            if isinstance(item, torch.Tensor):
                flat = item.reshape(-1).tolist()
                out.extend(flat)
            elif isinstance(item, (list, tuple)):
                for sub in item:
                    _visit(sub)
            elif item is not None:
                out.append(float(item))

        _visit(val)
        return out

    def _process_audio_input(
        self,
        audio_input: UltravoxAudioInputs,
    ) -> NestedTensors | tuple[torch.Tensor, ...]:
        pad_fill = getattr(self, "_current_pad_fill", None)
        self._current_pad_fill = None
        if audio_input["type"] == "audio_embeds":
            return audio_input["data"]

        audio_lens = audio_input["lens"]
        audio_token_len = audio_input["token_len"]
        audio_num_chunks = audio_input["num_chunks"]

        # Zero-sync host-side slicing metadata (kept on CPU via keep_on_cpu=True).
        token_lens: list[int] = [int(x) for x in self._flatten_cpu_scalars(audio_token_len)]
        num_chunks_list: list[int] = [int(x) for x in self._flatten_cpu_scalars(audio_num_chunks)]

        # Compact active-frame mel path: expand directly into static graph input on GPU.
        if pad_fill is not None and not self.pad_audio_to_max_context:
            pad_fills: list[float] = self._flatten_cpu_scalars(pad_fill)
            chunks = self._flatten_compact_audio_chunks(audio_input["data"], self.audio_tower.dtype)
            if len(chunks) == len(pad_fills) == len(token_lens):
                sliced_chunks = self._run_compact_full_context_sliced_fast_path(chunks, pad_fills, token_lens)
                if sliced_chunks is not None:
                    per_audio_embeds: list[torch.Tensor] = []
                    chunk_idx = 0
                    for n_chunks in num_chunks_list:
                        n_chunks_int = int(n_chunks)
                        if n_chunks_int == 1:
                            per_audio_embeds.append(sliced_chunks[chunk_idx])
                        else:
                            per_audio_embeds.append(
                                torch.cat(sliced_chunks[chunk_idx : chunk_idx + n_chunks_int], dim=0)
                            )
                        chunk_idx += n_chunks_int
                    return tuple(per_audio_embeds)
                # Eager fallback for compact mel: expand on GPU into full 3000-frame batch.
                mel_frames = int(self.audio_tower.max_context_length)
                full_batch = torch.empty(
                    (len(chunks), chunks[0].shape[0], mel_frames),
                    dtype=chunks[0].dtype,
                    device=chunks[0].device,
                )
                for idx, (chunk, fill_val) in enumerate(zip(chunks, pad_fills)):
                    t_active = int(chunk.shape[-1])
                    if t_active >= mel_frames:
                        full_batch[idx].copy_(chunk[:, :mel_frames])
                    else:
                        full_batch[idx, :, :t_active].copy_(chunk)
                        full_batch[idx, :, t_active:].fill_(float(fill_val))
                embeddings = self._audio_features_to_embeddings(full_batch, audio_lens, audio_token_len)
                per_audio_embeds = []
                chunk_idx = 0
                for n_chunks in num_chunks_list:
                    n_chunks_int = int(n_chunks)
                    if n_chunks_int == 1:
                        per_audio_embeds.append(embeddings[chunk_idx, : int(token_lens[chunk_idx])])
                    else:
                        parts = [
                            embeddings[chunk_idx + i, : int(token_lens[chunk_idx + i])] for i in range(n_chunks_int)
                        ]
                        per_audio_embeds.append(torch.cat(parts, dim=0))
                    chunk_idx += n_chunks_int
                return tuple(per_audio_embeds)

        audio_features = pad_and_concat_to_dim3(audio_input["data"])
        if self.pad_audio_to_max_context:
            pad_len = self.audio_tower.max_context_length - audio_features.shape[-1]
            if pad_len > 0:
                audio_features = F.pad(audio_features, (0, pad_len))

        # Direct slice-before-clone CUDA graph path avoids cloning padded tail tokens.
        features_cast = audio_features.to(self.audio_tower.dtype)
        sliced_chunks = None
        if self._is_full_context_batch(features_cast, audio_lens):
            sliced_chunks = self._run_full_context_sliced_fast_path(features_cast, token_lens)

        if sliced_chunks is not None:
            per_audio_embeds = []
            chunk_idx = 0
            for n_chunks in num_chunks_list:
                n_chunks_int = int(n_chunks)
                if n_chunks_int == 1:
                    per_audio_embeds.append(sliced_chunks[chunk_idx])
                else:
                    per_audio_embeds.append(torch.cat(sliced_chunks[chunk_idx : chunk_idx + n_chunks_int], dim=0))
                chunk_idx += n_chunks_int
            return tuple(per_audio_embeds)

        embeddings = self._audio_features_to_embeddings(features_cast, audio_lens, audio_token_len)

        per_audio_embeds = []
        chunk_idx = 0
        for n_chunks in num_chunks_list:
            n_chunks_int = int(n_chunks)
            if n_chunks_int == 1:
                per_audio_embeds.append(embeddings[chunk_idx, : int(token_lens[chunk_idx])])
            else:
                parts = [embeddings[chunk_idx + i, : int(token_lens[chunk_idx + i])] for i in range(n_chunks_int)]
                per_audio_embeds.append(torch.cat(parts, dim=0))
            chunk_idx += n_chunks_int

        return tuple(per_audio_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Compute vocabulary logits with in-place fused Triton softcapping.

        Gemma 4 uses a 262,144-token vocabulary with ``final_logit_softcapping=30.0``.
        Upstream ``LogitsProcessor`` runs 3 out-of-place eager ops (``/``, ``tanh``,
        ``*``) on ``[B, 262144]`` on every decode step; ``fused_logit_softcap_``
        collapses them into 1 in-place pass with 3x lower HBM traffic.
        """
        lm = self.language_model
        lp = getattr(lm, "logits_processor", None)
        lm_head = getattr(lm, "lm_head", None)
        if (
            lp is not None
            and lm_head is not None
            and getattr(lp, "soft_cap", None) is not None
            and not getattr(lp, "logits_as_input", False)
            and hasattr(lp, "_get_logits")
        ):
            embedding_bias = getattr(lm, "embedding_bias", None)
            logits = lp._get_logits(hidden_states, lm_head, embedding_bias)
            if logits is not None:
                fused_logit_softcap_(logits, lp.soft_cap, scale=lp.scale)
            return logits
        return super().compute_logits(hidden_states)
