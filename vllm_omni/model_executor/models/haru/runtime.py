# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru_vllm/haru_vllm/runtime.py @ d3612b0.
# ruff: noqa: N803
"""Per-conversation state and batched, zero-sync per-step audio work of the engine worker.

Each conversation is one resumable engine request. Its first append schedules
the whole prompt (system prompt + voice reference); every later append
schedules one position, the frame ``text[t] + model_audio[t] + user_audio[t]``.
After a position is sampled, the MeanFlow head and the codec produce the audio
of the next frame, which is both sent to the client and fed back as input.

On CUDA, all live conversations in a step are processed in batched GPU passes
with zero forced GPU->CPU synchronizations:
  - One pinned non-blocking H2D copy + one ``TritonCodecPool.encode_batch`` CUDA graph replay
  - One batched Triton Philox RNG + batched ``embed_streams``
  - One GPU-resident ``GpuDryPool.apply`` Triton kernel + one batched FP32 stream-logit matmul
  - Zero ``sampled_token_ids.tolist()`` sync: tokens stay GPU-resident in ``_last_tokens``
  - One ``MeanFlowHead.sample`` CUDA graph replay + one ``TritonCodecPool.decode_batch`` graph replay
  - One contiguous ``[K, 3200]`` int16 tensor handed to ``OmniAsyncOutput`` for non-blocking D2H
"""

from __future__ import annotations

import hashlib
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pybase64 as base64
import torch

from vllm_omni.model_executor.models.haru import codec_triton
from vllm_omni.model_executor.models.haru.configuration_haru import DEFAULT_GRAPH_BUCKETS
from vllm_omni.model_executor.models.haru.dry_triton import GpuDryPool
from vllm_omni.model_executor.models.haru.loaders import load_tokenizer
from vllm_omni.model_executor.models.haru.pdl import is_pdl_supported
from vllm_omni.model_executor.models.haru.prompt import build_prompt, silence_latent
from vllm_omni.model_executor.models.haru.sampling import DryConfig, DryState
from vllm_omni.model_executor.models.haru.vibevoice_codec import open_stream
from vllm_omni.utils.device_copy import index_to_device

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.haru.codec_triton.stream import TritonCodecPool, TritonCodecStream
    from vllm_omni.model_executor.models.haru.haru import HaruForConditionalGeneration
    from vllm_omni.model_executor.models.haru.vibevoice_codec import CodecStream

try:
    from vllm.triton_utils import HAS_TRITON as _HAS_TRITON
    from vllm.triton_utils import tl, triton
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:
    # The backend-neutral module resolves to CUDA libdevice or ROCm ocml.
    from triton.language.extra import libdevice

    @triton.jit
    def _batched_philox_randn_kernel(
        seeds_ptr,
        steps_ptr,
        out_ptr,
        stride_om,
        K,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        STREAM_SALT: tl.constexpr,
    ):
        """Deterministic per-session Gaussian noise ``[K, D]`` in one kernel via Triton Philox."""
        row = tl.program_id(0)
        if row >= K:
            return
        seed = tl.load(seeds_ptr + row).to(tl.uint64)
        step = tl.load(steps_ptr + row).to(tl.uint32)
        s32 = (seed ^ (seed >> 32)).to(tl.uint32)
        mixed = (s32 ^ ((step + 1) * 2654435761) ^ STREAM_SALT).to(tl.int32)
        d = tl.arange(0, BLOCK_D)
        mask = d < D
        val = tl.randn(mixed, d.to(tl.int32))
        tl.store(out_ptr + row * stride_om + d, val.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _batched_codec_sample_kernel(
        mean_ptr,
        seeds_ptr,
        steps_ptr,
        out_ptr,
        stride_mm,
        stride_om,
        scale_factor,
        K,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Fused ``mean + randn(K, 1) * (latent_std / 0.8) * randn(K, D)`` in one kernel."""
        row = tl.program_id(0)
        if row >= K:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return
        # Generate Philox RNG before waiting on TritonCodecPool.encode_batch output.
        seed = tl.load(seeds_ptr + row).to(tl.uint64)
        step = tl.load(steps_ptr + row).to(tl.uint32)
        s32 = (seed ^ (seed >> 32)).to(tl.uint32)
        mixed = (s32 ^ ((step + 1) * 2654435761) ^ 0x517CC1B7).to(tl.int32)
        d = tl.arange(0, BLOCK_D)
        mask = d < D
        noise = tl.randn(mixed, d.to(tl.int32))
        row_scale = tl.randn(mixed + 17, tl.zeros((), tl.int32))
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        mean = tl.load(mean_ptr + row * stride_mm + d, mask=mask, other=0.0).to(tl.float32)
        out = mean + row_scale * scale_factor * noise
        tl.store(out_ptr + row * stride_om + d, out.to(out_ptr.dtype.element_ty), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _bf16_to_pcm16_kernel(
        src_ptr,
        dst_ptr,
        n_elements,
        BLOCK: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Fused clamp(-1, 1) -> scale 32767 -> round-to-nearest-even -> int16 in one pass."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(x == x, x, 0.0)
        x = tl.minimum(tl.maximum(x, -1.0), 1.0) * 32767.0
        # Round half to nearest integer (matches torch.round on symmetric range).
        rounded = libdevice.rint(x)
        tl.store(dst_ptr + offs, rounded.to(tl.int16), mask=mask)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _bf16_to_pcm16(audio_bf16: torch.Tensor) -> torch.Tensor:
    """Fused 1-pass bf16 -> int16 PCM quantization on GPU (NaN -> 0, clamp [-1, 1], rint)."""
    if _HAS_TRITON and audio_bf16.is_cuda and audio_bf16.is_contiguous() and audio_bf16.numel() > 0:
        audio_pcm16 = torch.empty(audio_bf16.shape, device=audio_bf16.device, dtype=torch.int16)
        n_el = audio_bf16.numel()
        block = 1024
        use_pdl = is_pdl_supported()
        launch_kw = {"launch_pdl": True} if use_pdl else {}
        _bf16_to_pcm16_kernel[(triton.cdiv(n_el, block),)](
            audio_bf16, audio_pcm16, n_el, BLOCK=block, USE_PDL=use_pdl, num_warps=4, **launch_kw
        )
        return audio_pcm16
    return (torch.nan_to_num(audio_bf16.float(), nan=0.0).clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)


@dataclass
class SessionOptions:
    """What a client may set for one conversation (validated by the duplex plugin)."""

    system_prompt: str = ""
    reference_pcm16: str = ""  # base64 PCM16 mono at the model sample rate
    guidance_scale: float = 1.5
    eop_bias: float = 0.0
    speak_first: bool = False
    dry: bool = True
    seed: int | None = None

    @classmethod
    def from_runtime_config(cls, runtime_config: dict[str, Any]) -> SessionOptions:
        options = runtime_config.get("haru")
        return cls(**options) if isinstance(options, dict) else cls()

    def reference(self) -> torch.Tensor | None:
        if not self.reference_pcm16:
            return None
        pcm = np.frombuffer(base64.b64decode(self.reference_pcm16), dtype="<i2")
        return torch.from_numpy(pcm.astype(np.float32) / 32768.0)


@dataclass
class _Conversation:
    options: SessionOptions
    slot_id: int
    codec: CodecStream | TritonCodecStream | None  # frame-by-frame codec stream (CPU fallback only; None on GPU pool)
    generator: torch.Generator
    prompt_embeds: torch.Tensor | None  # dropped once the prompt has run
    prompt_length: int
    seed_i64: int
    rng_step: int = 0
    progress: int = 0
    token: torch.Tensor | None = None  # last sampled text token, [1] (CPU fallback / test inspection)
    latent: torch.Tensor | None = None  # last generated raw latent, [1, D] (CPU fallback)
    force_text: int = 0
    dry: DryState | None = None


@dataclass
class _Row:
    request_id: str
    conversation: _Conversation | None
    samples: bool  # this step reaches the end of the request's prompt


def _decode_frame_f32_np(audio_field: bytes | bytearray | memoryview | str, frame_samples: int) -> np.ndarray:
    """Accept either raw ``bytes``/``memoryview`` (zero base64 overhead) or legacy base64 ``str``."""
    if isinstance(audio_field, (bytes, bytearray, memoryview)):
        raw = audio_field
    elif isinstance(audio_field, str):
        raw = base64.b64decode(audio_field)
    else:
        raise ValueError(f"unsupported frame audio payload type: {type(audio_field).__name__}")
    arr = np.frombuffer(raw, dtype="<f4")
    if arr.shape[0] != frame_samples:
        raise ValueError(f"a frame is {frame_samples} samples, got {arr.shape[0]}")
    return arr


class HaruRuntime:
    def __init__(
        self,
        model: HaruForConditionalGeneration,
        model_path: str,
        max_slots: int = 64,
        max_batch_size: int | None = None,
    ):
        self._model = model
        self._model_path = model_path
        self._max_slots = max(1, int(max_slots))
        self._max_batch_size = (
            min(self._max_slots, max(1, int(max_batch_size)))
            if max_batch_size is not None
            else min(self._max_slots, DEFAULT_GRAPH_BUCKETS[-1])
        )
        self._tokenizer = None
        self._conversations: dict[str, _Conversation] = {}
        self._free_slots: list[int] = list(range(self._max_slots - 1, -1, -1))
        config = model.haru_config
        self._frame_samples = config.frame_samples
        self._latent_dim = config.latent_dim
        self._sample_rate = config.sample_rate
        self._stream_ids = [config.pad_token_id, config.eop_token_id]
        self._banned = sorted(set(self._stream_ids) | ({config.eos_token_id} - {None}))
        # Always allocate on CPU even when HaruForConditionalGeneration.__init__ runs inside CUDA device context.
        self._sr_cpu = torch.tensor(self._sample_rate, dtype=torch.int32, device="cpu")

        # GPU batched pools & pre-allocated buffers (initialized in warm_up once weights are on CUDA).
        self._use_gpu_fast_path = False
        self._codec_pool: TritonCodecPool | None = None
        self._dry_pool: GpuDryPool | None = None
        self._last_tokens: torch.Tensor | None = None
        self._last_latents: torch.Tensor | None = None
        self._guidance_gpu: torch.Tensor | None = None
        self._eop_bias_gpu: torch.Tensor | None = None
        self._stream_ids_gpu: torch.Tensor | None = None
        self._banned_ids_gpu: torch.Tensor | None = None
        # Event-guarded pinned ring buffers: each step issues up to 3 metadata H2D copies
        # (preprocess, adjust_logits, finish_step) and 1 audio H2D copy. 32 metadata slots
        # + 8 audio slots + per-slot CUDA events guarantee zero CPU/GPU staging races even
        # when async_scheduling overlaps multiple queued steps behind the 48L backbone.
        self._audio_ring_depth: int = 8
        self._meta_ring_depth: int = 32
        self._pinned_audio_in: torch.Tensor | None = None  # [8, max_slots, frame_samples]
        self._gpu_audio_in: torch.Tensor | None = None
        self._pinned_meta: torch.Tensor | None = None  # [32, 4, max_slots] int64 staging
        self._gpu_meta: torch.Tensor | None = None
        self._audio_ring_idx: int = 0
        self._meta_ring_idx: int = 0
        self._audio_events: list[torch.cuda.Event] = []
        self._meta_events: list[torch.cuda.Event] = []
        self._seeds_gpu: torch.Tensor | None = None
        self._rng_steps_gpu: torch.Tensor | None = None
        # Bounded GPU LRU cache for encoded reference-audio latent means (reused speaker prompts).
        self._ref_mean_cache: OrderedDict[tuple[int, bytes], tuple[torch.Tensor, int]] = OrderedDict()
        self._ref_mean_cache_max: int = 256
        self.begin_step()

    @property
    def _model(self) -> HaruForConditionalGeneration:
        if self._model_ref is None:
            if self._model_fallback is None:
                raise ReferenceError("HaruRuntime has no owning HaruForConditionalGeneration")
            return self._model_fallback
        model = self._model_ref()
        if model is None:
            raise ReferenceError("Owning HaruForConditionalGeneration has already been garbage-collected")
        return model

    @_model.setter
    def _model(self, model: HaruForConditionalGeneration) -> None:
        try:
            self._model_ref: weakref.ReferenceType[HaruForConditionalGeneration] | None = weakref.ref(model)
            self._model_fallback: HaruForConditionalGeneration | None = None
        except TypeError:
            self._model_ref = None
            self._model_fallback = model

    @property
    def use_gpu_fast_path(self) -> bool:
        return self._use_gpu_fast_path

    def _init_gpu_pools(self, *, reload: bool = False) -> None:
        model = self._model
        device = model.codec.device
        if (
            not _HAS_TRITON
            or device.type != "cuda"
            or not codec_triton.is_available()
            or model.codec.dtype != torch.bfloat16
        ):
            return
        from vllm_omni.model_executor.models.haru.codec_triton import stream as codec_stream_mod

        if self._use_gpu_fast_path:
            if not reload:
                return
            # Refresh weight-derived caches and CUDA graphs after load_weights() reload.
            codec_stream_mod._LAYERS.pop(model.codec, None)
            self._codec_pool = codec_stream_mod.TritonCodecPool(
                model.codec, max_slots=self._max_slots, max_batch_size=self._max_batch_size
            )
            self._codec_pool.warmup()
            model.head.optimize_for_inference(max_batch_size=self._max_batch_size)
            return

        self._codec_pool = codec_stream_mod.TritonCodecPool(
            model.codec, max_slots=self._max_slots, max_batch_size=self._max_batch_size
        )
        self._codec_pool.warmup()
        self._dry_pool = GpuDryPool(self._max_slots, DryConfig(), self._banned, device)
        self._last_tokens = torch.zeros(self._max_slots, dtype=torch.long, device=device)
        self._last_latents = torch.zeros(self._max_slots, self._latent_dim, dtype=torch.float32, device=device)
        self._guidance_gpu = torch.full(
            (self._max_slots,), model.haru_config.head.guidance_scale, dtype=torch.float32, device=device
        )
        self._eop_bias_gpu = torch.zeros(self._max_slots, dtype=torch.float32, device=device)
        self._stream_ids_gpu = torch.tensor(self._stream_ids, dtype=torch.long, device=device)
        self._banned_ids_gpu = torch.tensor(self._banned, dtype=torch.long, device=device)
        self._pinned_audio_in = torch.empty(
            (self._audio_ring_depth, self._max_batch_size, self._frame_samples), dtype=torch.float32, pin_memory=True
        )
        self._gpu_audio_in = torch.empty(
            (self._max_batch_size, self._frame_samples), dtype=torch.float32, device=device
        )
        self._pinned_meta = torch.empty((self._meta_ring_depth, 4, self._max_slots), dtype=torch.int64, pin_memory=True)
        self._gpu_meta = torch.empty((4, self._max_slots), dtype=torch.int64, device=device)
        self._audio_events = [torch.cuda.Event() for _ in range(self._audio_ring_depth)]
        self._meta_events = [torch.cuda.Event() for _ in range(self._meta_ring_depth)]
        self._seeds_gpu = torch.zeros(self._max_slots, dtype=torch.int64, device=device)
        self._rng_steps_gpu = torch.zeros(self._max_slots, dtype=torch.int64, device=device)
        model.head.optimize_for_inference(max_batch_size=self._max_batch_size)
        self._use_gpu_fast_path = True

    @torch.no_grad()
    def warm_up(self, *, reload: bool = False) -> None:
        """Run every audio code path once, so the first conversation starts without a delay."""
        model = self._model
        if reload:
            self._ref_mean_cache.clear()
        self._tokenizer = load_tokenizer(self._model_path)
        self._init_gpu_pools(reload=reload)
        if not self._use_gpu_fast_path:
            if reload:
                model.head.optimize_for_inference(max_batch_size=self._max_batch_size)
            stream = open_stream(model.codec, backend="auto")
            frame = torch.zeros(1, self._frame_samples)
            for _ in range(2):
                stream.decode(model.codec.sample(stream.encode(frame)).float())
        else:
            # Pre-compile Triton kernels and cuBLASLt heuristics across all batch buckets so
            # the first live multi-session step never hits a cold JIT stall (~220 ms).
            device = model.codec.device
            head_dtype = model.head.cond_proj.weight.dtype
            buckets = sorted({b for b in DEFAULT_GRAPH_BUCKETS if b <= self._max_batch_size} | {self._max_batch_size})
            assert self._dry_pool is not None and self._codec_pool is not None
            # Only run dummy slot warmup when no live conversations occupy slots.
            if not self._conversations:
                for b in buckets:
                    slots = torch.arange(b, device=device, dtype=torch.int64)
                    steps = torch.ones(b, device=device, dtype=torch.int64)
                    means = torch.zeros((b, self._latent_dim), device=device, dtype=model.codec.dtype)
                    user_lat = self._batched_codec_sample(means, slots, steps)
                    toks = torch.zeros(b, device=device, dtype=torch.long)
                    model_lat = torch.zeros((b, self._latent_dim), device=device, dtype=torch.float32)
                    _ = model.embed_streams(toks, model_lat, user_lat)
                    _ = self._batched_head_noise(slots, steps, head_dtype)
                    dummy_logits = torch.zeros((b, 256), device=device, dtype=torch.float32)
                    self._dry_pool.apply(dummy_logits, slots, slots)
                    self._dry_pool.update(slots, toks)
                    if _HAS_TRITON:
                        dummy_audio = torch.zeros((b, self._frame_samples), device=device, dtype=torch.bfloat16)
                        dummy_pcm = torch.empty((b, self._frame_samples), device=device, dtype=torch.int16)
                        n_el = dummy_audio.numel()
                        use_pdl = is_pdl_supported()
                        launch_kw = {"launch_pdl": True} if use_pdl else {}
                        _bf16_to_pcm16_kernel[(triton.cdiv(n_el, 1024),)](
                            dummy_audio, dummy_pcm, n_el, BLOCK=1024, USE_PDL=use_pdl, num_warps=4, **launch_kw
                        )
                for s in self._free_slots:
                    self._dry_pool.reset_slot(s, enabled=False)
                    self._codec_pool.reset_slot(s)
        silence_latent(model.codec)
        model.codec.encode(torch.zeros(30 * model.haru_config.sample_rate))

    # --------------------------------------------------------------- slots

    def _alloc_slot(self) -> int:
        if not self._free_slots:
            raise RuntimeError(f"HaruRuntime exhausted max_slots={self._max_slots}")
        return self._free_slots.pop()

    def _free_slot(self, slot_id: int) -> None:
        if self._codec_pool is not None:
            self._codec_pool.reset_slot(slot_id)
        if self._dry_pool is not None:
            self._dry_pool.reset_slot(slot_id, enabled=False)
        if self._last_tokens is not None:
            self._last_tokens[slot_id] = 0
        if self._last_latents is not None:
            self._last_latents[slot_id].zero_()
        self._free_slots.append(slot_id)

    # --------------------------------------------------------------- step

    @property
    def has_rows(self) -> bool:
        return bool(self._rows)

    def begin_step(self) -> None:
        self._rows: list[_Row] = []
        self._hidden: torch.Tensor | None = None
        self._sampled: list[list[int]] | None = None

    @torch.no_grad()
    def preprocess_batch_rows(
        self,
        *,
        req_ids: list[str],
        starts: list[int],
        spans: list[int],
        computed_list: list[int],
        prompt_lens: list[int],
        infos: list[dict[str, Any]],
        input_ids: torch.Tensor,
        embeds: torch.Tensor,
    ) -> None:
        """Batched MRv2 preprocess for all scheduled requests in one step.

        Live 1-token duplex frames run through one pinned H2D transfer, one batched
        ``TritonCodecPool.encode_batch`` graph replay, one fused Philox codec sample,
        and one batched ``embed_streams`` call. Prompt/warmup rows run cleanly inline.
        Validation and new-conversation allocation are staged before mutating live
        runtime state so a malformed row never leaves earlier rows partially advanced.
        """
        staged_rows: list[_Row] = []
        opened: list[tuple[str, _Conversation]] = []
        opened_by_id: dict[str, _Conversation] = {}
        progress_updates: list[tuple[_Conversation, int, bool]] = []
        plain_slices: list[tuple[int, int]] = []
        prompt_copies: list[tuple[int, int, torch.Tensor]] = []
        live_rows: list[tuple[int, _Conversation, np.ndarray]] = []  # (token_offset, conv, audio_np)

        try:
            for req_id, start, span, computed, prompt_len, info in zip(
                req_ids, starts, spans, computed_list, prompt_lens, infos, strict=True
            ):
                samples = computed + span >= prompt_len
                duplex = info.get("duplex")
                if not isinstance(duplex, dict):
                    staged_rows.append(_Row(req_id, None, samples))
                    plain_slices.append((start, span))
                    continue

                conversation = self._conversations.get(req_id) or opened_by_id.get(req_id)
                if conversation is None:
                    if computed != 0:
                        raise RuntimeError(f"conversation {req_id!r} lost its state; it cannot be recomputed")
                    conversation = self._open(duplex, req_id)
                    opened.append((req_id, conversation))
                    opened_by_id[req_id] = conversation
                if computed != conversation.progress:
                    raise RuntimeError(f"conversation {req_id!r} was rescheduled out of order")
                new_progress = computed + span

                if computed < conversation.prompt_length:
                    assert conversation.prompt_embeds is not None
                    prompt_slice = conversation.prompt_embeds[computed : computed + span]
                    if prompt_slice.shape[0] != span:
                        raise RuntimeError("the scheduled prompt span does not match the prepared prompt")
                    prompt_copies.append((start, span, prompt_slice))
                    progress_updates.append((conversation, new_progress, new_progress >= conversation.prompt_length))
                else:
                    if span != 1:
                        raise RuntimeError("a live frame is exactly one position")
                    audio_np = _decode_frame_f32_np(duplex["payload"]["audio"], self._frame_samples)
                    live_rows.append((start, conversation, audio_np))
                    progress_updates.append((conversation, new_progress, False))
                staged_rows.append(_Row(req_id, conversation, samples))
        except BaseException:
            for _, conv in opened:
                self._free_slot(conv.slot_id)
            raise

        self.begin_step()
        for req_id, conv in opened:
            self._conversations[req_id] = conv
        for conv, new_progress, drop_prompt in progress_updates:
            conv.progress = new_progress
            if drop_prompt:
                conv.prompt_embeds = None
        self._rows = staged_rows

        for start, span in plain_slices:
            tok_embeds = self._model.model.embed_input_ids(input_ids[start : start + span])
            embeds[start : start + span].copy_(tok_embeds)
        for start, span, prompt_slice in prompt_copies:
            embeds[start : start + span].copy_(prompt_slice)
        if live_rows:
            if self._use_gpu_fast_path:
                self._fill_live_embeds_batched(live_rows, embeds)
            else:
                for start, conv, audio_np in live_rows:
                    embeds[start : start + 1].copy_(self._frame_embeds_single(conv, audio_np))

    def _acquire_audio_slot(self) -> tuple[int, torch.cuda.Event]:
        idx = self._audio_ring_idx
        self._audio_ring_idx = (idx + 1) % self._audio_ring_depth
        ev = self._audio_events[idx]
        if not ev.query():
            ev.synchronize()
        return idx, ev

    def _acquire_meta_slot(self) -> tuple[int, torch.cuda.Event]:
        idx = self._meta_ring_idx
        self._meta_ring_idx = (idx + 1) % self._meta_ring_depth
        ev = self._meta_events[idx]
        if not ev.query():
            ev.synchronize()
        return idx, ev

    def _fill_live_embeds_batched(
        self, live_rows: list[tuple[int, _Conversation, np.ndarray]], embeds: torch.Tensor
    ) -> None:
        assert self._codec_pool is not None
        assert self._pinned_audio_in is not None and self._gpu_audio_in is not None
        assert self._pinned_meta is not None and self._gpu_meta is not None
        assert self._last_tokens is not None and self._last_latents is not None
        assert self._seeds_gpu is not None and self._rng_steps_gpu is not None

        if len(live_rows) > self._max_batch_size:
            for off in range(0, len(live_rows), self._max_batch_size):
                self._fill_live_embeds_batched(live_rows[off : off + self._max_batch_size], embeds)
            return

        k = len(live_rows)
        audio_slot, audio_ev = self._acquire_audio_slot()
        meta_slot, meta_ev = self._acquire_meta_slot()
        pinned_buf = self._pinned_audio_in[audio_slot, :k]
        pinned_np = pinned_buf.numpy()
        meta_pin = self._pinned_meta[meta_slot]
        meta_np = meta_pin.numpy()
        contiguous_offsets = True
        for idx, (tok_offset, conv, audio_np) in enumerate(live_rows):
            pinned_np[idx] = audio_np
            meta_np[0, idx] = conv.slot_id
            conv.rng_step += 1
            meta_np[1, idx] = conv.rng_step
            meta_np[2, idx] = tok_offset
            if tok_offset != idx:
                contiguous_offsets = False

        gpu_audio = self._gpu_audio_in[:k]
        gpu_audio.copy_(pinned_buf, non_blocking=True)
        audio_ev.record()
        # Single batched H2D for slots, rng_steps, and token offsets.
        n_meta = 2 if contiguous_offsets else 3
        self._gpu_meta[:n_meta, :k].copy_(meta_pin[:n_meta, :k], non_blocking=True)
        meta_ev.record()
        slot_ids_gpu = self._gpu_meta[0, :k]
        steps_gpu = self._gpu_meta[1, :k]

        means = self._codec_pool.encode_batch(gpu_audio, slot_ids_gpu)  # [K, 1, D] bf16
        user_latents = self._batched_codec_sample(means[:, 0, :], slot_ids_gpu, steps_gpu)  # [K, D] f32

        tokens = self._last_tokens.index_select(0, slot_ids_gpu)
        model_latents = self._last_latents.index_select(0, slot_ids_gpu)
        live_embeds = self._model.embed_streams(tokens, model_latents, user_latents)

        if contiguous_offsets:
            embeds[:k].copy_(live_embeds)
        else:
            offsets_gpu = self._gpu_meta[2, :k]
            embeds.index_copy_(0, offsets_gpu, live_embeds)

    def _batched_codec_sample(
        self, means_2d: torch.Tensor, slot_ids_gpu: torch.Tensor, steps_gpu: torch.Tensor
    ) -> torch.Tensor:
        assert self._seeds_gpu is not None
        k, d = int(means_2d.shape[0]), int(means_2d.shape[1])
        device = means_2d.device
        seeds_active = self._seeds_gpu.index_select(0, slot_ids_gpu)
        scale_factor = float(self._model.codec.config.latent_std) / 0.8
        assert _HAS_TRITON and device.type == "cuda", "GPU fast path requires Triton on CUDA for deterministic RNG"
        out = torch.empty((k, d), device=device, dtype=torch.float32)
        use_pdl = is_pdl_supported()
        launch_kw = {"launch_pdl": True} if use_pdl else {}
        _batched_codec_sample_kernel[(k,)](
            means_2d,
            seeds_active,
            steps_gpu,
            out,
            means_2d.stride(0),
            out.stride(0),
            scale_factor,
            k,
            D=d,
            BLOCK_D=triton.next_power_of_2(d),
            USE_PDL=use_pdl,
            num_warps=2,
            **launch_kw,
        )
        return out

    def _batched_head_noise(
        self, slot_ids_gpu: torch.Tensor, steps_gpu: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        assert self._seeds_gpu is not None
        k = int(slot_ids_gpu.shape[0])
        d = self._latent_dim
        device = slot_ids_gpu.device
        seeds_active = self._seeds_gpu.index_select(0, slot_ids_gpu)
        assert _HAS_TRITON and device.type == "cuda", "GPU fast path requires Triton on CUDA for deterministic RNG"
        out = torch.empty((k, d), device=device, dtype=dtype)
        _batched_philox_randn_kernel[(k,)](
            seeds_active,
            steps_gpu,
            out,
            out.stride(0),
            k,
            D=d,
            BLOCK_D=triton.next_power_of_2(d),
            STREAM_SALT=0x6A09E667,
            num_warps=2,
        )
        return out

    @torch.no_grad()
    def add_row(self, input_ids: torch.Tensor, input_embeds: torch.Tensor | None, info: dict[str, Any]) -> torch.Tensor:
        """Register one scheduled request (legacy/CPU single-row entry point)."""
        request_id = str(info["request_id"])
        span = int(input_ids.shape[0])
        computed = int(info["_omni_num_computed_tokens"])
        samples = computed + span >= int(info["_omni_prompt_len"])
        duplex = info.get("duplex")
        if not isinstance(duplex, dict):
            self._rows.append(_Row(request_id, None, samples))
            return input_embeds if input_embeds is not None else self._model.model.embed_input_ids(input_ids)

        conversation = self._conversations.get(request_id)
        if conversation is None:
            if computed != 0:
                raise RuntimeError(f"conversation {request_id!r} lost its state; it cannot be recomputed")
            conversation = self._open(duplex, request_id)
            self._conversations[request_id] = conversation
        if computed != conversation.progress:
            raise RuntimeError(f"conversation {request_id!r} was rescheduled out of order")
        conversation.progress = computed + span
        self._rows.append(_Row(request_id, conversation, samples))

        if computed < conversation.prompt_length:
            embeds = conversation.prompt_embeds[computed : computed + span]
            if embeds.shape[0] != span:
                raise RuntimeError("the scheduled prompt span does not match the prepared prompt")
            if conversation.progress >= conversation.prompt_length:
                conversation.prompt_embeds = None
            return embeds
        if span != 1:
            raise RuntimeError("a live frame is exactly one position")
        audio_np = _decode_frame_f32_np(duplex["payload"]["audio"], self._frame_samples)
        return self._frame_embeds_single(conversation, audio_np)

    def _encode_reference_cached(self, reference: torch.Tensor | None) -> tuple[torch.Tensor, int] | None:
        if reference is None or len(reference) == 0:
            return None
        ref_cpu = reference.detach().cpu().contiguous()
        key = (int(ref_cpu.numel()), hashlib.blake2b(memoryview(ref_cpu.numpy()).cast("B"), digest_size=16).digest())
        cached = self._ref_mean_cache.get(key)
        if cached is not None:
            self._ref_mean_cache.move_to_end(key)
            return cached
        mean = self._model.codec.encode(ref_cpu).detach()
        frame = self._frame_samples
        whole = len(ref_cpu) // frame
        if whole > 0:
            energy = ref_cpu[: whole * frame].reshape(whole, -1).square().mean(dim=1)
            quietest_idx = int(energy.argmin())
        else:
            quietest_idx = -1
        entry = (mean, quietest_idx)
        self._ref_mean_cache[key] = entry
        if len(self._ref_mean_cache) > self._ref_mean_cache_max:
            self._ref_mean_cache.popitem(last=False)
        return entry

    def _open(self, duplex: dict[str, Any], request_id: str = "") -> _Conversation:
        model = self._model
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self._model_path)
        options = SessionOptions.from_runtime_config(duplex.get("runtime_config") or {})
        generator = torch.Generator(device=model.codec.device)
        if options.seed is None:
            if request_id:
                # Derive a per-session seed deterministically from request_id so TP > 1
                # workers produce bit-identical ref/user/head noise and inputs_embeds.
                digest = hashlib.blake2b(request_id.encode("utf-8"), digest_size=8).digest()
                seed_i64 = int.from_bytes(digest, "little") & ((1 << 63) - 1)
                generator.manual_seed(seed_i64)
            else:
                seed_i64 = int(generator.seed()) & ((1 << 63) - 1)
        else:
            seed_i64 = int(options.seed) & ((1 << 63) - 1)
            generator.manual_seed(seed_i64)
        reference = options.reference()
        encoded_ref = self._encode_reference_cached(reference)
        prompt = build_prompt(
            model.haru_config,
            model.codec,
            self._tokenizer,
            options.system_prompt,
            reference,
            options.speak_first,
            generator,
            encoded_reference=encoded_ref,
        )
        embeds = model.embed_streams(
            prompt.tokens, prompt.model_latents, prompt.user_latents, prompt.model_mask, prompt.user_mask
        )
        # Allocate the conversation slot only after prompt encoding succeeds, and release on any setup error.
        slot_id = self._alloc_slot()
        try:
            if self._use_gpu_fast_path:
                assert self._codec_pool is not None and self._dry_pool is not None
                assert self._last_tokens is not None and self._last_latents is not None
                assert self._guidance_gpu is not None and self._eop_bias_gpu is not None and self._seeds_gpu is not None
                self._codec_pool.reset_slot(slot_id)
                self._dry_pool.reset_slot(slot_id, enabled=bool(options.dry))
                self._last_tokens[slot_id] = 0
                self._last_latents[slot_id].zero_()
                self._guidance_gpu[slot_id] = float(options.guidance_scale)
                self._eop_bias_gpu[slot_id] = float(options.eop_bias)
                self._seeds_gpu[slot_id] = seed_i64
                codec_stream = None
                dry_state = None
            else:
                codec_stream = open_stream(model.codec, backend="auto")
                dry_state = DryState(DryConfig(), set(self._banned)) if options.dry else None
        except BaseException:
            self._free_slot(slot_id)
            raise
        return _Conversation(
            options=options,
            slot_id=slot_id,
            codec=codec_stream,
            generator=generator,
            prompt_embeds=embeds,
            prompt_length=prompt.length,
            seed_i64=seed_i64,
            force_text=1 if options.speak_first else 0,
            dry=dry_state,
        )

    def _frame_embeds_single(self, conversation: _Conversation, audio_np: np.ndarray) -> torch.Tensor:
        model = self._model
        audio = torch.from_numpy(audio_np.copy())
        mean = conversation.codec.encode(audio[None])
        user_latent = model.codec.sample(mean, conversation.generator)[0].float()
        return model.embed_streams(conversation.token, conversation.latent, user_latent)

    @torch.no_grad()
    def adjust_logits(self, hidden: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Keep the step's hidden states and apply each conversation's text-stream rules."""
        if hidden.shape[0] != len(self._rows):
            raise RuntimeError("logit rows do not match the scheduled requests")
        self._hidden = hidden
        # float32 from here on: bfloat16 cannot hold the recomputed PAD / EOP logits.
        logits = logits.float()
        stream_weight = (
            getattr(self._model, "stream_weight", None) if getattr(self._model, "_stream_weight_loaded", True) else None
        )

        if self._use_gpu_fast_path:
            assert self._dry_pool is not None and self._eop_bias_gpu is not None
            assert self._stream_ids_gpu is not None and self._banned_ids_gpu is not None
            active_rows: list[int] = []
            active_slots: list[int] = []
            force_text_rows: list[int] = []
            for index, row in enumerate(self._rows):
                conv = row.conversation
                if conv is None or not row.samples:
                    continue
                active_rows.append(index)
                active_slots.append(conv.slot_id)
                if conv.force_text > 0:
                    force_text_rows.append(index)
                    conv.force_text -= 1
            if not active_rows:
                return logits

            assert self._pinned_meta is not None and self._gpu_meta is not None
            k_act = len(active_rows)
            meta_slot, meta_ev = self._acquire_meta_slot()
            meta_pin = self._pinned_meta[meta_slot]
            meta_np = meta_pin.numpy()
            meta_np[0, :k_act] = active_rows
            meta_np[1, :k_act] = active_slots
            self._gpu_meta[:2, :k_act].copy_(meta_pin[:2, :k_act], non_blocking=True)
            meta_ev.record()
            rows_gpu = self._gpu_meta[0, :k_act]
            slots_gpu = self._gpu_meta[1, :k_act]
            device = logits.device

            # 1. GPU-resident batched DRY penalty (1 Triton kernel, zero H2D / CPU scan).
            self._dry_pool.apply(logits, rows_gpu, slots_gpu)

            # 2. Single batched FP32 matmul for PAD/EOP stream logits + eop_bias.
            lm_head_w = getattr(getattr(self._model, "lm_head", None), "weight", None)
            if stream_weight is not None:
                stream_weight_f32 = stream_weight if stream_weight.dtype == torch.float32 else stream_weight.float()
            elif lm_head_w is not None and lm_head_w.ndim == 2 and lm_head_w.shape[0] > max(self._stream_ids):
                stream_weight_f32 = lm_head_w.index_select(0, self._stream_ids_gpu).float()
            else:
                stream_weight_f32 = None
            if stream_weight_f32 is not None:
                active_hidden = hidden if len(active_rows) == hidden.shape[0] else hidden.index_select(0, rows_gpu)
                stream_vals = active_hidden.float() @ stream_weight_f32.T  # [K, 2]
                stream_vals[:, 1] += self._eop_bias_gpu.index_select(0, slots_gpu)
                logits[rows_gpu, self._stream_ids[0]] = stream_vals[:, 0]
                logits[rows_gpu, self._stream_ids[1]] = stream_vals[:, 1]
            else:
                logits[rows_gpu, self._stream_ids[1]] += self._eop_bias_gpu.index_select(0, slots_gpu)

            # 3. Rare frame-0 speak_first masking.
            if force_text_rows:
                ft_gpu = index_to_device(force_text_rows, device)
                logits[ft_gpu[:, None], self._banned_ids_gpu[None, :]] = float("-inf")
            return logits

        # CPU / fallback path
        stream = torch.tensor(self._stream_ids, device=logits.device)
        lm_head_w = getattr(getattr(self._model, "lm_head", None), "weight", None)
        if stream_weight is not None:
            stream_weight_f32 = stream_weight.float()
        elif lm_head_w is not None and lm_head_w.ndim == 2 and lm_head_w.shape[0] > max(self._stream_ids):
            stream_weight_f32 = lm_head_w[stream].float()
        else:
            stream_weight_f32 = None
        for index, row in enumerate(self._rows):
            conversation = row.conversation
            if conversation is None or not row.samples:
                continue
            if conversation.dry is not None:
                conversation.dry.apply(logits[index])
            if stream_weight_f32 is not None:
                logits[index, stream] = hidden[index].float() @ stream_weight_f32.T
            if conversation.options.eop_bias:
                logits[index, self._stream_ids[1]] += conversation.options.eop_bias
            if conversation.force_text > 0:
                logits[index, self._banned] = float("-inf")
                conversation.force_text -= 1
        return logits

    def record_sampled(self, sampled: list[list[int]]) -> None:
        if len(sampled) != len(self._rows):
            raise RuntimeError("sampled rows do not match the scheduled requests")
        self._sampled = [list(tokens) for tokens in sampled]

    @torch.no_grad()
    def finish_step_gpu(
        self,
        request_ids: list[str],
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, list[int], torch.Tensor | None]:
        """Zero-sync GPU post-sample audio generation.

        Keeps sampled tokens and latents GPU-resident, updates GPU DRY ring buffers,
        replays MeanFlowHead and TritonCodecPool CUDA graphs, and returns
        ``(audio_pcm16 [K, 3200] int16 | None, active_rows, has_discarded_gpu)``.
        ``has_discarded_gpu`` is copied asynchronously with ``audio_pcm16`` and checked
        on CPU in ``HaruStreamingAudioSnapshot.get_output()`` so a discarded sampled
        frame fails loudly without adding a per-step sync.
        """
        rows, hidden = self._rows, self._hidden
        self.begin_step()
        if request_ids != [row.request_id for row in rows] or hidden is None:
            raise RuntimeError("post-sample rows do not match the scheduled requests")

        active_rows: list[int] = []
        active_slots: list[int] = []
        steps: list[int] = []
        for index, row in enumerate(rows):
            conv = row.conversation
            if conv is not None and row.samples:
                active_rows.append(index)
                active_slots.append(conv.slot_id)
                conv.rng_step += 1
                steps.append(conv.rng_step)

        if not active_rows:
            return None, [], None

        assert self._codec_pool is not None and self._dry_pool is not None
        assert self._last_tokens is not None and self._last_latents is not None
        assert self._guidance_gpu is not None
        assert self._pinned_meta is not None and self._gpu_meta is not None

        model = self._model
        k_act = len(active_rows)
        meta_slot, meta_ev = self._acquire_meta_slot()
        meta_pin = self._pinned_meta[meta_slot]
        meta_np = meta_pin.numpy()
        meta_np[0, :k_act] = active_rows
        meta_np[1, :k_act] = active_slots
        meta_np[2, :k_act] = steps
        self._gpu_meta[:3, :k_act].copy_(meta_pin[:3, :k_act], non_blocking=True)
        meta_ev.record()
        rows_gpu = self._gpu_meta[0, :k_act]
        slots_gpu = self._gpu_meta[1, :k_act]
        steps_gpu = self._gpu_meta[2, :k_act]

        # Keep sampled text tokens strictly on GPU (zero .tolist() sync!).
        tok_col = sampled_token_ids[:, 0]
        if num_sampled is not None:
            tok_col = torch.where(num_sampled > 0, tok_col, -1)
        active_tokens = tok_col if k_act == tok_col.shape[0] else tok_col.index_select(0, rows_gpu)
        has_discarded = (active_tokens < 0).any()
        # Keep _last_tokens valid during this GPU pass; HaruStreamingAudioSnapshot.get_output()
        # raises RuntimeError on CPU once async D2H completes if has_discarded is True.
        safe_tokens = torch.where(
            active_tokens >= 0,
            active_tokens.to(torch.long),
            self._last_tokens.index_select(0, slots_gpu),
        )
        self._last_tokens.index_copy_(0, slots_gpu, safe_tokens)
        self._dry_pool.update(slots_gpu, active_tokens)

        active_hidden = hidden if k_act == hidden.shape[0] else hidden.index_select(0, rows_gpu)
        head_dtype = model.head.cond_proj.weight.dtype
        noise = self._batched_head_noise(slots_gpu, steps_gpu, head_dtype)
        guidance = self._guidance_gpu.index_select(0, slots_gpu)
        latents = model.unscale_latents(model.head.sample(active_hidden, noise, guidance))
        self._last_latents.index_copy_(0, slots_gpu, latents)

        audio_bf16 = self._codec_pool.decode_batch(latents[:, None, :], slots_gpu)  # [K, 3200] bf16
        # Fused 1-pass bf16 -> pcm16 quantization on GPU (halves D2H bandwidth, zero extra f32 allocs).
        audio_pcm16 = _bf16_to_pcm16(audio_bf16)
        return audio_pcm16, active_rows, has_discarded

    @torch.no_grad()
    def finish_step(self, request_ids: list[str], invalid_req_indices: list[int]) -> dict[str, Any]:
        """Generate and decode the audio of every frame sampled in this step (CPU/legacy path)."""
        rows, sampled, hidden = self._rows, self._sampled, self._hidden
        self.begin_step()
        if request_ids != [row.request_id for row in rows] or sampled is None or hidden is None:
            raise RuntimeError("post-sample rows do not match the scheduled requests")
        invalid = set(invalid_req_indices)
        for index, row in enumerate(rows):
            if row.conversation is not None and row.samples and index in invalid:
                raise RuntimeError(f"the engine discarded the sampled frame of conversation {row.request_id!r}")
        active = [
            index for index, row in enumerate(rows) if row.conversation is not None and row.samples and sampled[index]
        ]
        audio_ids: list[str] = []
        chunks: list[torch.Tensor] = []
        if active:
            model = self._model
            conversations = [rows[index].conversation for index in active]
            dim = model.haru_config.latent_dim
            dtype = model.head.cond_proj.weight.dtype
            noise = torch.cat(
                [torch.randn(1, dim, device=hidden.device, dtype=dtype, generator=c.generator) for c in conversations]
            )
            guidance = torch.tensor([c.options.guidance_scale for c in conversations], device=hidden.device)
            latents = model.unscale_latents(model.head.sample(hidden[active], noise, guidance))
            for position, (index, conversation) in enumerate(zip(active, conversations, strict=True)):
                token = sampled[index][0]
                latent = latents[position : position + 1]
                audio = conversation.codec.decode(latent[None])[0]
                conversation.token = torch.tensor([token], device=hidden.device)
                conversation.latent = latent
                if conversation.dry is not None:
                    conversation.dry.update(token)
                audio_ids.append(rows[index].request_id)
                chunks.append(audio.float().clamp(-1.0, 1.0).cpu())
        return {
            "model_outputs": chunks,
            "sr": [self._sr_cpu for _ in chunks],
            "meta": {"req_id": audio_ids, "sparse_audio": ["1"]},
        }

    def release(self, request_ids: set[str] | list[str]) -> None:
        # Sort for deterministic _free_slots ordering across TP > 1 workers.
        for request_id in sorted(request_ids):
            conv = self._conversations.pop(request_id, None)
            if conv is not None:
                self._free_slot(conv.slot_id)
