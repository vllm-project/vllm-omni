# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 5.5 duplex Thinker with streaming Whisper and hybrid Qwen3.5."""

import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import astuple, replace
from typing import Any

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

from vllm_omni.model_executor.common.streaming_slice import VirtualPaddedPrompt, resolve_preprocess_phase
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import DuplexSampleRing
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import record_stage0_replay_snapshot
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
    LIVE_AUDIO_KEY,
    MiniCPMO45OmniForConditionalGeneration,
    _pack_virtual_padded_prompt_ids,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMForConditionalGeneration as StreamingAudio,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMOAudioPromptMixin,
    MiniCPMOMultiModalDataParser,
    MiniCPMWhisperEncoder,
    MultiModalProjector,
)
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import pause_gc_during_capture
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.utils.device_copy import PinnedHostBuffer, index_to_device, to_device_nonblocking

from .duplex.canvas import Canvas, apply_canvas_positions, prewarm_canvas_pinned_buffer
from .duplex.sampling import UnitSampler, must_end_spoken
from .duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
from .duplex.tool_sampling import SlotDecoder
from .duplex.vision import DuplexVisionEmbeddings, encode_uniform_frames
from .graphs import UnitGraphs

logger = init_logger(__name__)


class _MiniCPMO55PendingSamples:
    """A deferred Stage-0 MiniCPM-o 5.5 duplex step awaiting its host commit."""

    __slots__ = (
        "host",
        "event",
        "row_idxs",
        "record_text_gen",
        "repetition_window_sizes",
        "token_ids",
        "row_sessions",
        "row_payloads",
    )

    def __init__(
        self,
        *,
        host: torch.Tensor,
        event: Any,
        row_idxs: list[int],
        record_text_gen: list[bool],
        repetition_window_sizes: list[int],
        token_ids: dict[str, int],
        row_sessions: dict[int, str] | None,
        row_payloads: dict[int, dict[str, Any]] | None,
    ) -> None:
        self.host = host
        self.event = event
        self.row_idxs = row_idxs
        self.record_text_gen = record_text_gen
        self.repetition_window_sizes = repetition_window_sizes
        self.token_ids = token_ids
        self.row_sessions = row_sessions
        self.row_payloads = row_payloads


class _DuplexVisionStaticGraphCache:
    """Startup-only, sealed CUDA graph cache for uniform MiniCPM-o 5.5 vision batches.

    Captures only during quiescent model load on a dedicated non-default stream with
    a disjoint graph pool, replays once after capture, and seals before serving so
    runtime execution never enters live CUDA graph capture.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._graphs: dict[tuple, tuple] = {}
        self._streams: dict[int, torch.cuda.Stream] = {}
        self._pools: dict[int, object] = {}
        self._sealed = False

    def _stream_and_pool(self, device: torch.device) -> tuple[torch.cuda.Stream, object]:
        dev_idx = torch.accelerator.current_device_index() if device.index is None else int(device.index)
        stream = self._streams.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._streams[dev_idx] = stream
        pool = self._pools.get(dev_idx)
        if pool is None:
            with torch.accelerator.device_index(device.index):
                pool = torch.cuda.graph_pool_handle()
            self._pools[dev_idx] = pool
        return stream, pool

    @torch.no_grad()
    def precapture(
        self,
        encode_fn,
        *,
        device: torch.device,
        dtype: torch.dtype,
        patch_size: int,
        batch_sizes: Iterable[int],
        grids: Iterable[tuple[int, int]],
        mode: str = "16x",
    ) -> int:
        if self._sealed or device.type != "cuda":
            return 0
        dev_idx = torch.accelerator.current_device_index() if device.index is None else int(device.index)
        stream, pool = self._stream_and_pool(device)
        captured = 0
        caller_stream = torch.cuda.current_stream(device)
        stream.wait_stream(caller_stream)
        with torch.cuda.stream(stream):
            for h0, w0 in grids:
                h0, w0 = int(h0), int(w0)
                num_patches = h0 * w0
                patch_width = num_patches * patch_size
                for batch_size in batch_sizes:
                    batch_size = int(batch_size)
                    if batch_size <= 0:
                        continue
                    key = (dev_idx, dtype, mode, batch_size, h0, w0, patch_width)
                    if key in self._graphs:
                        continue
                    # Load can run under inference_mode, while exact and padded
                    # replays both write this buffer under no_grad.
                    with torch.inference_mode(False):
                        static_pixels = torch.zeros(
                            (batch_size, 3, patch_size, patch_width), dtype=dtype, device=device
                        )
                    static_patch_mask = torch.ones((batch_size, 1, num_patches), dtype=torch.bool, device=device)
                    static_tgt = torch.tensor([[h0, w0]] * batch_size, dtype=torch.long, device=device)
                    # Warmup eager twice on the dedicated vision stream.
                    for _ in range(2):
                        _ = encode_fn(static_pixels, static_patch_mask, static_tgt, h0, w0, mode)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with pause_gc_during_capture(), torch.cuda.graph(graph, pool=pool, stream=stream):
                        static_out = encode_fn(static_pixels, static_patch_mask, static_tgt, h0, w0, mode)
                    # Replay once after capture so static_out holds valid executed output.
                    graph.replay()
                    done_event = torch.cuda.Event()
                    done_event.record(stream)
                    stream.synchronize()
                    self._graphs[key] = (graph, static_pixels, static_patch_mask, static_tgt, static_out, done_event)
                    captured += 1
        caller_stream.wait_stream(stream)
        self._sealed = True
        return captured

    def clear(self) -> None:
        """Drop captured graphs and unseal so reloaded weights never replay stale graphs."""
        with self._lock:
            for stream in self._streams.values():
                stream.synchronize()
            self._graphs.clear()
            self._sealed = False

    def seal(self) -> None:
        self._sealed = True

    def _replay_single(
        self,
        all_pixels: torch.Tensor,
        *,
        dev_idx: int,
        h0: int,
        w0: int,
        mode: str,
    ) -> torch.Tensor | None:
        key = (
            dev_idx,
            all_pixels.dtype,
            mode,
            int(all_pixels.shape[0]),
            int(h0),
            int(w0),
            int(all_pixels.shape[-1]),
        )
        caller_stream = torch.cuda.current_stream(all_pixels.device)
        with self._lock:
            entry = self._graphs.get(key)
            if entry is None:
                return None
            graph, static_pixels, _static_mask, _static_tgt, static_out, done_event = entry
            stream = self._streams[dev_idx]
            stream.wait_stream(caller_stream)
            stream.wait_event(done_event)
            all_pixels.record_stream(stream)
            with torch.cuda.stream(stream):
                static_pixels.copy_(all_pixels)
                graph.replay()
                out = static_out.clone()
                done_event.record(stream)
            out.record_stream(caller_stream)
            caller_stream.wait_event(done_event)
        return out

    def _replay_padded(
        self,
        all_pixels: torch.Tensor,
        *,
        bucket: int,
        dev_idx: int,
        h0: int,
        w0: int,
        mode: str,
    ) -> torch.Tensor | None:
        batch_size = int(all_pixels.shape[0])
        if batch_size <= 0 or batch_size >= bucket:
            return None
        key = (
            dev_idx,
            all_pixels.dtype,
            mode,
            int(bucket),
            int(h0),
            int(w0),
            int(all_pixels.shape[-1]),
        )
        caller_stream = torch.cuda.current_stream(all_pixels.device)
        with self._lock:
            entry = self._graphs.get(key)
            stream = self._streams.get(dev_idx)
            if entry is None or stream is None:
                return None
            graph, static_pixels, _static_mask, _static_tgt, static_out, done_event = entry
            stream.wait_stream(caller_stream)
            stream.wait_event(done_event)
            all_pixels.record_stream(stream)
            with torch.cuda.stream(stream):
                static_pixels[:batch_size].copy_(all_pixels)
                static_pixels[batch_size:].zero_()
                graph.replay()
                out = static_out[:batch_size].clone()
                done_event.record(stream)
            out.record_stream(caller_stream)
            caller_stream.wait_event(done_event)
        return out

    @torch.no_grad()
    def try_replay(
        self,
        all_pixels: torch.Tensor,
        *,
        h0: int,
        w0: int,
        mode: str,
    ) -> torch.Tensor | None:
        if not self._graphs or not all_pixels.is_cuda or not all_pixels.shape[0]:
            return None
        with torch.accelerator.device_index(all_pixels.device.index):
            if torch.cuda.is_current_stream_capturing():
                return None
        dev_idx = (
            torch.accelerator.current_device_index()
            if all_pixels.device.index is None
            else int(all_pixels.device.index)
        )
        exact = self._replay_single(all_pixels, dev_idx=dev_idx, h0=h0, w0=w0, mode=mode)
        if exact is not None:
            return exact
        # Decompose uncaptured uniform batch sizes (e.g., B=25 -> 24+1, B=3 -> 2+1)
        # into pre-captured CUDA graph replays without live capture. When greedy
        # decomposition would require >=3 serial replays and a slightly larger
        # bucket is available (e.g., B=31 -> 32, B=7 -> 8, B=23 -> 24), one
        # zero-padded replay is strictly faster and keeps exact B=1 untouched.
        batch_size = int(all_pixels.shape[0])
        patch_width = int(all_pixels.shape[-1])
        with self._lock:
            keys = tuple(self._graphs)
        avail = sorted(
            (
                k[3]
                for k in keys
                if k[0] == dev_idx
                and k[1] == all_pixels.dtype
                and k[2] == mode
                and k[4] == int(h0)
                and k[5] == int(w0)
                and k[6] == patch_width
            ),
            reverse=True,
        )
        if not avail:
            return None
        plan: list[int] = []
        rem = batch_size
        for b in avail:
            while rem >= b:
                plan.append(b)
                rem -= b
        if rem == 0 and len(plan) >= 3:
            larger = [b for b in avail if b > batch_size]
            if larger:
                next_bucket = larger[-1]
                pad = next_bucket - batch_size
                if pad <= 4:
                    padded = self._replay_padded(
                        all_pixels,
                        bucket=next_bucket,
                        dev_idx=dev_idx,
                        h0=h0,
                        w0=w0,
                        mode=mode,
                    )
                    if padded is not None:
                        return padded
        if rem != 0:
            return None
        caller_stream = torch.cuda.current_stream(all_pixels.device)
        with self._lock:
            stream = self._streams.get(dev_idx)
            if stream is None:
                return None
            entries = []
            for b in plan:
                key = (dev_idx, all_pixels.dtype, mode, int(b), int(h0), int(w0), patch_width)
                entry = self._graphs.get(key)
                if entry is None:
                    return None
                entries.append((b, entry))
            first_out = entries[0][1][4]
            stream.wait_stream(caller_stream)
            all_pixels.record_stream(stream)
            with torch.cuda.stream(stream):
                alloc = torch.empty if isinstance(first_out, torch.Tensor) else torch.zeros
                out = alloc((batch_size, *first_out.shape[1:]), dtype=first_out.dtype, device=first_out.device)
                offset = 0
                last_done = None
                for b, (graph, static_pixels, _sm, _st, static_out, done_event) in entries:
                    stream.wait_event(done_event)
                    static_pixels.copy_(all_pixels[offset : offset + b])
                    graph.replay()
                    out[offset : offset + b].copy_(static_out)
                    done_event.record(stream)
                    last_done = done_event
                    offset += b
            out.record_stream(caller_stream)
            if last_done is not None:
                caller_stream.wait_event(last_done)
        return out


def _vit_merger_uniform(vit_merger: nn.Module, hidden_states: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Vectorized ``MiniCPMV4_6ViTWindowAttentionMerger`` for uniform ``(H, W)`` batches."""
    from vllm_omni.model_executor.models.minicpmo_5_5.vit_merger_fused import fused_vit_merger_uniform

    fused = fused_vit_merger_uniform(vit_merger, hidden_states, h, w)
    if fused is not None:
        return fused
    batch_size, _, dim = hidden_states.shape
    wh, ww = vit_merger.window_kernel_size
    nh, nw = h // wh, w // ww
    hs = hidden_states[:, : h * w, :]
    # LayerNorm operates purely on the last dim, so window-permuting once before
    # layer_norm1 is bitwise identical and avoids permuting twice.
    res_win = (
        hs.view(batch_size, nh, wh, nw, ww, dim).permute(0, 1, 3, 2, 4, 5).reshape(batch_size * nh * nw, wh * ww, dim)
    )
    x = vit_merger.self_attn(vit_merger.layer_norm1(res_win))
    y = res_win + x
    del res_win, x
    down_res = y.mean(dim=1)
    y = vit_merger.pre_norm(y.reshape(batch_size * nh * nw, wh * ww * dim))
    y = vit_merger.linear_2(vit_merger.act(vit_merger.linear_1(y)))
    return (y + down_res).view(batch_size, nh * nw, dim)


def _merger_uniform(merger: nn.Module, hidden_states: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Vectorized ``MiniCPMV4_6Merger`` for uniform ``(H, W)`` batches."""
    batch_size = hidden_states.shape[0]
    m1, m2 = merger.merge_kernel_size
    hs = hidden_states[:, : h * w, :]
    cur_h, cur_w = h, w
    for mlp in merger.mlp:
        cur_h, cur_w = cur_h // m1, cur_w // m2
        hs = hs.reshape(batch_size, cur_h, m1, cur_w, m2, -1)
        hs = hs.permute(0, 1, 3, 2, 4, 5).reshape(batch_size * cur_h * cur_w, m1 * m2 * hs.shape[-1])
        hs = mlp(hs)
        hs = hs.view(batch_size, cur_h * cur_w, -1)
    return hs


class DuplexThinker(MiniCPMO5_5):
    """Keep the native vLLM weight mapping, vision tower and language model."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.vpm.embeddings = DuplexVisionEmbeddings(self.config.vision_config)
        self._enforce_eager = bool(vllm_config.model_config.enforce_eager)
        self._duplex_max_sessions = int(
            getattr(vllm_config.model_config, "duplex_max_sessions", 0)
            or getattr(vllm_config.scheduler_config, "max_num_seqs", 0)
            or 1
        )
        self._vision_graphs = None
        if not self._enforce_eager and vllm_config.additional_config.get("minicpmo_duplex_vision_graphs", False):
            self._vision_graphs = UnitGraphs("duplex vision", 8)
        self._duplex_vision_graph_cache = _DuplexVisionStaticGraphCache()
        from .gdn_prefill_inplace import install_inplace_gdn_prefill

        install_inplace_gdn_prefill(self.language_model)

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
    build_streaming_audio_graph_encoder = StreamingAudio.build_streaming_audio_graph_encoder
    get_audio_embedding_streaming_batch = StreamingAudio.get_audio_embedding_streaming_batch
    _duplex_audio_kv_page_positions = StreamingAudio._duplex_audio_kv_page_positions
    subsequent_chunk_mask = StreamingAudio.subsequent_chunk_mask
    _get_feat_extract_output_lengths = StreamingAudio._get_feat_extract_output_lengths
    _project_pooled_audio = StreamingAudio._project_pooled_audio
    _encode_audio_features = StreamingAudio._encode_audio_features

    def get_audio_embedding(self, data, chunk_length=None):
        return StreamingAudio.get_audio_hidden_states(self, data)

    def _encode_uniform_vision_tensors(
        self,
        all_pixels: torch.Tensor,
        patch_mask_3d: torch.Tensor,
        tgt_sizes_gpu: torch.Tensor,
        h0: int,
        w0: int,
        mode: str,
    ) -> torch.Tensor:
        hidden = self.vpm.embeddings(
            all_pixels,
            patch_attention_mask=patch_mask_3d,
            tgt_sizes=tgt_sizes_gpu,
        )
        # All-ones uniform patch grids always yield varlen=None; skipping
        # get_varlen_metadata avoids two blocking patch_mask.cpu().all() syncs.
        varlen = None
        insert_layer_id = getattr(self.config, "insert_layer_id", -1)
        use_vit_merger = mode != "4x" and insert_layer_id >= 0
        from vllm_omni.model_executor.models.minicpmo_5_5.vit_merger_fused import fused_vpm_encoder_layers

        pre_layers = self.vpm.encoder.layers[: insert_layer_id + 1]
        fused_pre = fused_vpm_encoder_layers(pre_layers, hidden)
        if fused_pre is not None:
            hidden = fused_pre
            del fused_pre
        else:
            hidden = self._run_vpm_layers(pre_layers, hidden, None, varlen)
        nh, nw = h0, w0
        if use_vit_merger:
            wh, ww = self.vit_merger.window_kernel_size
            hidden = _vit_merger_uniform(self.vit_merger, hidden, h0, w0)
            nh, nw = h0 // wh, w0 // ww
        post_layers = self.vpm.encoder.layers[insert_layer_id + 1 :]
        fused_post = fused_vpm_encoder_layers(post_layers, hidden, post_layernorm=self.vpm.post_layernorm)
        if fused_post is not None:
            hidden = fused_post
        else:
            hidden = self._run_vpm_layers(post_layers, hidden, None, varlen)
            hidden = self.vpm.post_layernorm(hidden)
        return _merger_uniform(self.merger, hidden, nh, nw)

    def get_vision_hidden_states(self, data, downsample_mode=None):
        mode = downsample_mode or "16x"
        if isinstance(data, dict):
            all_pixels_in = data.get("all_pixels")
            pixel_values = data.get("pixel_values")
            tgt_sizes = data.get("tgt_sizes")
            if (
                getattr(self, "_vision_graphs", None) is not None
                and isinstance(pixel_values, list)
                and pixel_values
                and pixel_values[0].is_cuda
                and isinstance(tgt_sizes, torch.Tensor)
                and tgt_sizes.device.type == "cpu"
                and downsample_mode in (None, "16x")
            ):
                result = encode_uniform_frames(self, pixel_values, tgt_sizes, self._vision_graphs)
                if result is not None:
                    return result
            vpm = getattr(self, "vpm", None)
            patch_embed = getattr(getattr(vpm, "embeddings", None), "patch_embedding", None)
            if (
                patch_embed is not None
                and isinstance(tgt_sizes, torch.Tensor)
                and (
                    (
                        isinstance(all_pixels_in, torch.Tensor)
                        and all_pixels_in.ndim == 4
                        and all_pixels_in.shape[0] >= 1
                    )
                    or (isinstance(pixel_values, list) and len(pixel_values) >= 1)
                )
            ):
                tgt_cpu = tgt_sizes.detach().to(device="cpu", dtype=torch.int64)
                grids = tgt_cpu.tolist()
                target_dtype = patch_embed.weight.dtype
                if (
                    isinstance(all_pixels_in, torch.Tensor)
                    and all_pixels_in.ndim == 4
                    and all_pixels_in.shape[0] == len(grids)
                    and len({(int(r), int(c)) for r, c in grids}) == 1
                ):
                    h0, w0 = int(grids[0][0]), int(grids[0][1])
                    batch_size = int(all_pixels_in.shape[0])
                    device = all_pixels_in.device
                    all_pixels = (
                        all_pixels_in if all_pixels_in.dtype == target_dtype else all_pixels_in.to(dtype=target_dtype)
                    )
                elif (
                    isinstance(pixel_values, list)
                    and len(pixel_values) >= 1
                    and len({(int(r), int(c)) for r, c in grids}) == 1
                    and len({int(pv.shape[-1]) for pv in pixel_values}) == 1
                ):
                    h0, w0 = int(grids[0][0]), int(grids[0][1])
                    batch_size = len(pixel_values)
                    device = pixel_values[0].device
                    all_pixels = torch.stack([pv.to(dtype=target_dtype) for pv in pixel_values], dim=0)
                else:
                    all_pixels = None
                if all_pixels is not None:
                    cache = getattr(self, "_duplex_vision_graph_cache", None)
                    captured_modules = getattr(self, "_duplex_vision_graph_modules", ())
                    out = (
                        cache.try_replay(all_pixels, h0=h0, w0=w0, mode=mode)
                        if cache is not None and captured_modules and not any(m.training for m in captured_modules)
                        else None
                    )
                    if out is None:
                        patch_mask = torch.ones((batch_size, 1, h0 * w0), dtype=torch.bool, device=device)
                        out = self._encode_uniform_vision_tensors(
                            all_pixels, patch_mask, tgt_cpu.to(device=device), h0, w0, mode
                        )
                    return [out[i] for i in range(batch_size)]
            if (
                isinstance(pixel_values, list)
                and len(pixel_values) > 1
                and any(p.shape[-1] != pixel_values[0].shape[-1] for p in pixel_values[1:])
            ):
                data = {**data, "tgt_sizes": data["tgt_sizes"].to(pixel_values[0].device, non_blocking=True)}
        return super().get_vision_hidden_states(data, mode)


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
    mrv2_reuse_empty_mm_embeddings = True
    use_async_omni_output = True
    supports_mrv2_prefix_cache_outputs = False
    supports_encoder_tp_data = True
    _colocated_npu_duplex = False
    _pack_duplex_prompt_ids = True
    talker = None
    prefer_model_sampler = True
    have_multimodal_outputs = True
    get_placeholder_str = MiniCPMO5_5.get_placeholder_str
    packed_modules_mapping = MiniCPMO5_5.packed_modules_mapping
    get_mamba_state_dtype_from_config = MiniCPMO5_5.get_mamba_state_dtype_from_config
    get_mamba_state_shape_from_config = MiniCPMO5_5.get_mamba_state_shape_from_config
    get_mamba_state_copy_func = MiniCPMO5_5.get_mamba_state_copy_func
    _mrope_stage_full_context = True
    _skip_mid_unit_force_listen_pin = True
    uses_canvas_positions_for_duplex = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        mc = vllm_config.model_config
        graph_mode = vllm_config.compilation_config.cudagraph_mode
        if (
            graph_mode is not None
            and graph_mode.has_full_cudagraphs()
            and graph_mode.name not in ("FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
        ):
            raise ValueError("MiniCPM-o 5.5 requires decode-only or piecewise prefill CUDA graphs.")
        self.config = mc.hf_config
        self.multimodal_config = mc.multimodal_config
        self.quant_config = vllm_config.quant_config
        self._language_model_names = ["thinker.language_model"]
        self._emits_downstream_latent = bool(getattr(mc, "has_downstream_stages", False))
        self.omni_pooler_payload_include_hidden = self._emits_downstream_latent
        if getattr(mc, "session_mode", "turn") == "duplex":
            for attr, default in (
                ("duplex_overlap_encoders", True),
                ("duplex_cache_silent_start", True),
                ("duplex_audio_encoder_pinned_h2d", True),
                ("duplex_audio_encoder_cuda_graph_cache_buckets", [250, 500, 750, 900, 1200, 1450]),
            ):
                if getattr(self.config, attr, None) is None:
                    setattr(self.config, attr, default)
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
        if getattr(mc, "session_mode", "turn") == "duplex" and helper.vision_cpu_prefetch_enabled:
            self.early_input_prefetch = helper.prefetch_vision_cpu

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

    def _capture_duplex_vision_graphs(self) -> None:
        """Pre-capture uniform vision CUDA graphs once after weight processing."""
        cache = getattr(self.thinker, "_duplex_vision_graph_cache", None)
        if cache is None:
            return
        model_config = getattr(self.vllm_config, "model_config", None)
        if (
            self.thinker is None
            or getattr(self, "quant_config", None) is not None
            or getattr(model_config, "session_mode", "turn") != "duplex"
            or getattr(self.thinker, "_enforce_eager", False)
            or not getattr(self.config, "duplex_vision_encoder_cuda_graph", True)
        ):
            cache.seal()
            return
        weight = self.thinker.vpm.embeddings.patch_embedding.weight
        if weight.device.type != "cuda":
            cache.seal()
            return
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

        vision_roots = (
            self.thinker.vpm,
            getattr(self.thinker, "vit_merger", None),
            getattr(self.thinker, "merger", None),
        )
        for root in vision_roots:
            if not isinstance(root, nn.Module):
                continue
            for sub in root.modules():
                if isinstance(sub, LinearBase) and not isinstance(
                    getattr(sub, "quant_method", None), UnquantizedLinearMethod
                ):
                    cache.seal()
                    return
        max_seqs = int(getattr(self.thinker, "_duplex_max_sessions", None) or 16)
        cfg_batches = getattr(self.config, "duplex_vision_encoder_cuda_graph_batch_sizes", None)
        raw_batches = (1, 2, 4, 8, 16, 32) if not cfg_batches else tuple(int(b) for b in cfg_batches)
        batches = tuple(b for b in raw_batches if 0 < b <= max_seqs)
        cfg_grids = getattr(self.config, "duplex_vision_encoder_cuda_graph_grids", None)
        grids = ((32, 32), (24, 44), (44, 24)) if not cfg_grids else tuple((int(g[0]), int(g[1])) for g in cfg_grids)
        patch_size = int(getattr(self.config.vision_config, "patch_size", 14))
        try:
            vision_modules = []
            for mod in vision_roots:
                if isinstance(mod, nn.Module):
                    mod.eval()
                    vision_modules.extend(mod.modules())
            self.thinker._duplex_vision_graph_modules = tuple(vision_modules)
            count = cache.precapture(
                self.thinker._encode_uniform_vision_tensors,
                device=weight.device,
                dtype=weight.dtype,
                patch_size=patch_size,
                batch_sizes=batches,
                grids=grids,
                mode="16x",
            )
            logger.info(
                "MiniCPM-o 5.5 Stage 0 precaptured %d startup-only vision CUDA graphs (batches=%s, grids=%s)",
                count,
                batches,
                grids,
            )
            if weight.dtype == torch.bfloat16:
                self._warmup_duplex_vision_triton_resizer(weight.device, grids, patch_size)
        except (RuntimeError, ValueError, TypeError, NotImplementedError):
            cache.seal()
            logger.warning("MiniCPM-o 5.5 Stage 0 vision precapture skipped, using uniform eager", exc_info=True)

    @staticmethod
    def _warmup_duplex_vision_triton_resizer(
        device: torch.device,
        grids: tuple[tuple[int, int], ...],
        patch_size: int,
    ) -> None:
        """Pre-compile Triton Pillow-bicubic resize/pack kernels at startup to avoid first-request JIT stalls."""
        if device.type != "cuda" or patch_size != 14:
            return
        try:
            from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import (
                _BF16_RGB_LUT_U16,
                _HAS_TRITON,
                resize_and_pack_chw_u8_batch_to_bf16_patches,
            )

            probes_by_grid: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {
                (24, 44): ((480, 640), (540, 960), (720, 1280), (1080, 1920)),
                (44, 24): ((640, 480), (960, 540), (1280, 720), (1920, 1080)),
                (32, 32): ((512, 512), (640, 640), (720, 720), (1080, 1080)),
            }
            if not _HAS_TRITON or probes_by_grid.keys().isdisjoint(grids) or torch.cuda.is_current_stream_capturing():
                return
            with torch.accelerator.device_index(device.index), torch.inference_mode():
                if torch.cuda.is_current_stream_capturing():
                    return
                lut_u16 = torch.from_numpy(_BF16_RGB_LUT_U16).to(device=device)
                for rows, cols in grids:
                    for h_in, w_in in probes_by_grid.get((rows, cols), ()):
                        dummy = torch.zeros((1, 3, h_in, w_in), dtype=torch.uint8, device=device)
                        resize_and_pack_chw_u8_batch_to_bf16_patches(dummy, rows, cols, lut_u16, patch=patch_size)
                torch.accelerator.current_stream(device).synchronize()
        except (ImportError, RuntimeError, ValueError, TypeError):
            logger.debug("MiniCPM-o 5.5 Stage 0 Triton vision resizer warmup skipped", exc_info=True)

    def _prewarm_stage0_pinned_buffers(self, device: torch.device) -> None:
        """Pre-allocate Stage 0 pinned host rings during startup to avoid live cudaHostAlloc GPU sync stalls."""
        if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return
        try:
            pinned = getattr(self, "_prefill_ids_pinned", None)
            if pinned is None:
                pinned = PinnedHostBuffer(slots=16)
                self._prefill_ids_pinned = pinned
            n_ids = sum(pinned.prewarm(16384, dtype, device, count=4) for dtype in (torch.int32, torch.int64))
            n_canvas = prewarm_canvas_pinned_buffer(device, count=4)
            helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
            n_helper = (
                helper.prewarm_pinned_host_buffers(device)
                if helper is not None and callable(getattr(helper, "prewarm_pinned_host_buffers", None))
                else 0
            )
            logger.info(
                "MiniCPM-o 5.5 Stage 0 prewarmed pinned host slots (prefill_ids=%d, canvas=%d, vision_shadow=%d)",
                n_ids,
                n_canvas,
                n_helper,
            )
        except (RuntimeError, OSError, ValueError, TypeError):
            logger.debug("MiniCPM-o 5.5 Stage 0 pinned host prewarm skipped", exc_info=True)

    def process_weights_after_loading(self) -> None:
        """Invalidate cached reference state and vision graphs when weights change."""
        super().process_weights_after_loading()
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        if helper is not None and hasattr(helper, "clear_weight_caches"):
            helper.clear_weight_caches()
        cache = getattr(self.thinker, "_duplex_vision_graph_cache", None)
        if cache is not None and hasattr(cache, "clear"):
            cache.clear()

    def capture_duplex_graphs(self) -> None:
        """Capture Stage-0 duplex vision CUDA graphs after weight processing completes."""
        self._capture_duplex_vision_graphs()

    def post_compile_warmup(self) -> None:
        """Warm GPU fbank and Stage-0 pinned host rings after KV allocation and capture."""
        super().post_compile_warmup()
        weight = getattr(getattr(self.thinker, "vpm", None), "embeddings", None)
        patch_w = getattr(getattr(weight, "patch_embedding", None), "weight", None)
        if isinstance(patch_w, torch.Tensor) and patch_w.device.type == "cuda":
            self._prewarm_stage0_pinned_buffers(patch_w.device)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.process_weights_after_loading()
        loaded = self.thinker.load_weights(weights)
        self._capture_duplex_audio_graphs()
        return {f"thinker.{name}" for name in loaded}

    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        """Retire a duplex session only after the last request using it is finished."""
        infos = getattr(self, "_mrv2_sampling_infos", None)
        if infos:
            for req_id in finished_req_ids:
                infos.pop(str(req_id), None)
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        sessions = getattr(helper, "sessions", None)
        request_sessions = getattr(self, "_minicpmo45_duplex_request_sessions", None)
        release_fbank = getattr(helper, "release_session_fbank_caches", None)
        if not isinstance(request_sessions, dict) or not isinstance(sessions, dict):
            self._commit_minicpmo45_duplex_pending_samples()
            super().on_requests_finished(finished_req_ids)
            return

        finished = set(finished_req_ids)
        finishing_sids = {sid for rid in finished if (sid := request_sessions.get(rid)) is not None}
        if finishing_sids:
            self._commit_minicpmo45_duplex_pending_samples(session_ids=finishing_sids)
        live = {sid for rid, sid in request_sessions.items() if rid not in finished}
        candidates = {}
        for rid in finished:
            sid = request_sessions.get(rid)
            if sid is not None and sid in live:
                # The base cleanup treats every remaining mapping as a terminal session.
                del request_sessions[rid]
            elif sid is not None and sid in sessions:
                candidates[sid] = sessions[sid]
        super().on_requests_finished(finished_req_ids)
        if callable(release_fbank):
            for sid, state in candidates.items():
                if sid not in sessions:
                    release_fbank(state)

    def preprocess_prefill_rows_mrv2(
        self,
        *,
        entries: Sequence[tuple[int, int, dict[str, Any]]],
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
    ) -> list[dict[str, Any] | None]:
        """Batch steady-state MiniCPM-o 5.5 Stage-0 duplex prefill rows in one pass.

        Falls back per-row (returning ``None``) for non-duplex, live-audio,
        partial/preempted, window-replaced, first-header, or failed appends so
        :meth:`preprocess` keeps exact ownership of every edge case.
        """
        results: list[dict[str, Any] | None] = [None] * len(entries)
        if self.model_stage != "llm" or not entries:
            return results
        if getattr(getattr(self.vllm_config, "model_config", None), "session_mode", "turn") != "duplex":
            return results

        # This hook owns preparation, including clearing unconsumed vision on a singleton.
        batch_infos = [
            info
            for _, _, info in entries
            if isinstance(info, dict)
            and info.get("req_id") is not None
            and isinstance(info.get("duplex"), dict)
            and info["duplex"].get("data_plane") is True
            and not isinstance(info.get(LIVE_AUDIO_KEY), dict)
        ]
        if not batch_infos:
            return results
        self._preprocess_batch_mrv2(req_infos=batch_infos, device=input_embeds.device)

        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        if helper is None:
            return results
        sessions = helper.sessions
        sampling_infos = getattr(self, "_mrv2_sampling_infos", None)
        if sampling_infos is None:
            sampling_infos = {}
            self._mrv2_sampling_infos = sampling_infos
        request_sessions = self._minicpmo45_duplex_request_session_map()
        emits_downstream = bool(getattr(self, "_emits_downstream_latent", True))
        pack_prompt_ids = bool(
            getattr(self, "_colocated_npu_duplex", False) or getattr(self, "_pack_duplex_prompt_ids", False)
        )
        pad_token_id = helper.stage_padding_token_id()
        img_start_id = helper.image_start_token_id
        img_end_id = helper.image_end_token_id
        target_device = input_embeds.device
        target_dtype = input_embeds.dtype

        id_writes: list[tuple[int, int, list[int]]] = []
        embed_writes: list[tuple[int, int, torch.Tensor]] = []
        pending_commit_sids: set[str] = set()
        for idx, (start, n_tok, info) in enumerate(entries):
            if (
                n_tok <= 0
                or start < 0
                or start + n_tok > input_ids.shape[0]
                or start + n_tok > input_embeds.shape[0]
                or not isinstance(info, dict)
                or isinstance(info.get(LIVE_AUDIO_KEY), dict)
                or info.get("req_id") is None
            ):
                continue
            duplex = info.get("duplex")
            if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
                continue
            session_id = str(duplex.get("session_id") or "")
            payload = duplex.get("payload")
            if not session_id or not isinstance(payload, dict):
                continue
            prompt_len_meta, token_offset, is_decode = resolve_preprocess_phase(info)
            if is_decode or prompt_len_meta is None or "_omni_num_computed_tokens" not in info:
                continue
            state = sessions.get(session_id)
            if state is None:
                continue
            staged = state.staged_prefill
            if staged is None:
                continue
            prefill_kwargs = self._minicpmo45_duplex_prefill_kwargs(duplex, payload)
            seq = prefill_kwargs["seq"]
            if seq is None or staged[0] != (prefill_kwargs["epoch"], seq):
                continue
            result = staged[1]
            if result.get("success") is not True or result.get("stage0_window_replaced") is True:
                continue
            suffix_embeds = result.get("inputs_embeds")
            suffix_token_ids = result.get("input_token_ids")
            if (
                not isinstance(suffix_embeds, torch.Tensor)
                or suffix_embeds.ndim != 2
                or suffix_embeds.shape[1] != input_embeds.shape[1]
                or suffix_embeds.device != target_device
                or suffix_embeds.dtype != target_dtype
                or not isinstance(suffix_token_ids, list)
            ):
                continue
            suffix_len = int(suffix_embeds.shape[0])
            if suffix_len != n_tok or len(suffix_token_ids) != n_tok:
                continue
            prompt_len = prompt_len_meta
            if token_offset != prompt_len - suffix_len:
                # Includes preempted prompts requiring replay or in-place tail rollback.
                continue
            raw_start = duplex.get("open_input_start")
            open_start = raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) else None
            if (
                seq == 1
                and state.window_enabled
                and open_start is not None
                and not (prefill_kwargs["stage0_window"] or {}).get("replay_cut")
            ):
                continue
            identity = state.prepared_append_identity
            need_canvas_build = getattr(state, "canvas_identity", None) != identity
            if need_canvas_build:
                tokens = state.prepared_input_token_ids
                if prompt_len - len(tokens) != token_offset:
                    continue
                try:
                    previous = getattr(state, "canvas", None)
                    canvas = Canvas.build(
                        token_offset,
                        previous.delta if token_offset and previous else 0,
                        tokens,
                        payload.get("frame_grids", ()),
                        img_start_id,
                        img_end_id,
                    )
                except ValueError:
                    continue
            else:
                canvas = getattr(state, "canvas", None)
                if canvas is None:
                    continue

            canvas_positions = canvas.slice(token_offset, n_tok)
            pending_commit_sids.add(session_id)
            raw_rt = duplex.get("runtime_config")
            if isinstance(raw_rt, dict) and raw_rt and hasattr(helper, "_sync_session_runtime_config"):
                helper._sync_session_runtime_config(state, raw_rt)
            state.staged_prefill = None
            if need_canvas_build:
                state.canvas = canvas
                state.canvas_identity = identity
            req_id = str(info["req_id"])
            sampling_infos[req_id] = info
            request_sessions[req_id] = session_id
            embed_writes.append((start, n_tok, suffix_embeds))
            id_writes.append((start, n_tok, suffix_token_ids))

            update_result = {k: v for k, v in result.items() if k != "inputs_embeds"}
            if "special_token_ids" in update_result and isinstance(update_result["special_token_ids"], dict):
                update_result["special_token_ids"] = {
                    **update_result["special_token_ids"],
                    "duplex_tools_enabled": int(state.tools_enabled),
                    "spoken_end_token_id": self.slot_decoder.spoken_end,
                    "non_spoken_end_token_id": self.slot_decoder.non_spoken_end,
                }
            update_result["duplex_explicit_reply"] = (
                duplex.get("final") is True and payload.get("_native_explicit_reply") is True
            )
            prompt = VirtualPaddedPrompt(
                suffix_embeds=suffix_embeds,
                suffix_token_ids=suffix_token_ids,
                prompt_len=prompt_len,
                pad_token_id=pad_token_id,
            )
            if state.window_enabled:
                record_stage0_replay_snapshot(
                    state,
                    duplex,
                    prompt,
                    seq=seq,
                    start=open_start,
                    first_header=False,
                    header_padding=0,
                    pad_embed_fn=lambda: helper._embed_token(pad_token_id).to(device=target_device, dtype=target_dtype),
                )
            if emits_downstream:
                packed_prompt = _pack_virtual_padded_prompt_ids(prompt) if pack_prompt_ids else None
                update_result["duplex_prompt_token_ids"] = (
                    packed_prompt if packed_prompt is not None else prompt.materialize_token_ids()
                )
            results[idx] = {
                "duplex": update_result,
                "canvas_positions": canvas_positions,
            }

        if pending_commit_sids:
            self._commit_minicpmo45_duplex_pending_samples(session_ids=pending_commit_sids)

        if embed_writes:
            if len(embed_writes) == 1:
                s0, length0, src0 = embed_writes[0]
                input_embeds[s0 : s0 + length0].copy_(src0)
            else:
                srcs = [t for _, _, t in embed_writes]
                copied = False
                if all(
                    embed_writes[i][0] == embed_writes[i - 1][0] + embed_writes[i - 1][1]
                    for i in range(1, len(embed_writes))
                ):
                    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.incremental_fbank import (
                        _try_stack_contiguous_views,
                    )

                    stacked_src = _try_stack_contiguous_views(srcs)
                    if stacked_src is not None and stacked_src.is_contiguous():
                        if stacked_src.untyped_storage().data_ptr() == input_embeds.untyped_storage().data_ptr():
                            stacked_src = stacked_src.clone()
                        s0 = embed_writes[0][0]
                        total_len = sum(length for _, length, _ in embed_writes)
                        input_embeds[s0 : s0 + total_len].copy_(stacked_src.reshape(total_len, input_embeds.shape[1]))
                        copied = True
                if not copied:
                    dsts = [input_embeds[s : s + length] for s, length, _ in embed_writes]
                    torch._foreach_copy_(dsts, srcs)

        if id_writes:
            import array as _array

            flat_ids: list[int] = []
            spans: list[tuple[int, int]] = []
            for start, length, ids in id_writes:
                flat_ids.extend(ids)
                if spans and spans[-1][1] == start:
                    spans[-1] = (spans[-1][0], start + length)
                else:
                    spans.append((start, start + length))
            source: torch.Tensor | None = None
            if input_ids.dtype == torch.int64:
                try:
                    buf = _array.array("q", flat_ids)
                    source = torch.frombuffer(buf, dtype=torch.int64)
                except (OverflowError, TypeError, ValueError):
                    source = None
            elif input_ids.dtype == torch.int32:
                try:
                    buf = _array.array("i", flat_ids)
                    source = torch.frombuffer(buf, dtype=torch.int32)
                except (OverflowError, TypeError, ValueError):
                    source = None
            if source is None:
                source = torch.as_tensor(flat_ids, dtype=input_ids.dtype, device="cpu")
            if input_ids.device.type in {"cuda", "npu", "xpu"}:
                pinned = getattr(self, "_prefill_ids_pinned", None)
                if pinned is None:
                    pinned = PinnedHostBuffer(slots=16)
                    self._prefill_ids_pinned = pinned
                with pinned.stage(source.shape, input_ids.dtype, input_ids.device, min_elements=16384) as host:
                    host.copy_(source)
                    offset = 0
                    for start, end in spans:
                        width = end - start
                        input_ids[start:end].copy_(host[offset : offset + width], non_blocking=True)
                        offset += width
            else:
                offset = 0
                for start, end in spans:
                    width = end - start
                    input_ids[start:end].copy_(source[offset : offset + width])
                    offset += width
        return results

    def preprocess_decode_batch_mrv2(
        self,
        *,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        req_infos: Sequence[dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any] | None]]:
        """Batch steady-state Stage-0 duplex decode Canvas slices when embeddings are fresh."""
        updates_by_req: list[dict[str, Any] | None] = [None] * len(req_infos)
        if self.model_stage != "llm" or input_embeds is None:
            return input_ids, input_embeds, updates_by_req
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        if helper is None:
            return input_ids, input_embeds, updates_by_req
        sessions = helper.sessions
        sampling_infos = getattr(self, "_mrv2_sampling_infos", None)
        if sampling_infos is None:
            sampling_infos = {}
            self._mrv2_sampling_infos = sampling_infos

        for idx, info in enumerate(req_infos):
            if (
                not isinstance(info, dict)
                or info.get("_omni_embeds_refreshed") is not True
                or isinstance(info.get(LIVE_AUDIO_KEY), dict)
            ):
                continue
            duplex = info.get("duplex")
            if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
                continue
            _, offset, is_decode = resolve_preprocess_phase(info)
            if not is_decode:
                continue
            state = sessions.get(duplex.get("session_id"))
            canvas = getattr(state, "canvas", None)
            if state is None or canvas is None:
                continue
            req_id = info.get("req_id")
            if req_id is not None:
                sampling_infos[str(req_id)] = info
            updates_by_req[idx] = {"canvas_positions": canvas.slice(offset, 1)}
        return input_ids, input_embeds, updates_by_req

    def preprocess(self, input_ids, input_embeds=None, **kwargs):
        duplex = kwargs.get("duplex")
        if not isinstance(duplex, dict) or not duplex.get("data_plane"):
            return super().preprocess(input_ids, input_embeds, **kwargs)
        offset = int(kwargs.get("_omni_num_computed_tokens", kwargs.get("duplex_token_offset", 0)))
        prompt_len = int(kwargs.get("_omni_prompt_len", kwargs.get("duplex_prompt_len", len(input_ids))))
        if offset >= prompt_len and (
            kwargs.get("_omni_embeds_refreshed") is not True
            or self.model_stage != "llm"
            or isinstance(kwargs.get(LIVE_AUDIO_KEY), dict)
        ):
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
            if getattr(state, "canvas", None) is None:
                updates["request_error"] = "Duplex request has no prepared Canvas"
                return ids, embeds, updates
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
        self._commit_minicpmo45_duplex_pending_samples()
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
        sampled = index_to_device(tokens, logits.device, dtype=torch.int32)
        return SamplerOutput(sampled_token_ids=sampled.unsqueeze(-1), logprobs_tensors=None)

    def _minicpmo45_duplex_row_params(self, sampling_metadata, num_rows):
        states = [self._minicpmo45_duplex_state_for_row(i) for i in range(num_rows)]
        if any(state is None or not hasattr(state, "options") for state in states):
            return super()._minicpmo45_duplex_row_params(sampling_metadata, num_rows)
        return [(state.options.temperature, state.options.top_k, state.options.top_p) for state in states]

    def _cached_duplex_sampling_idx(
        self,
        key: tuple[str, object, torch.device],
        values_list: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Share an index tensor across streams once its initial async upload completes."""
        idx_cache = getattr(self, "_duplex_sampling_idx_cache", None)
        if idx_cache is None:
            idx_cache = {}
            self._duplex_sampling_idx_cache = idx_cache
        entry = idx_cache.get(key)
        if entry is None:
            t = index_to_device(values_list, device, dtype=torch.long)
            ready = None
            if t.device.type in {"cuda", "npu", "xpu"}:
                ready = torch.accelerator.current_stream(t.device).record_event()
            idx_cache[key] = (t, ready)
            return t
        t, ready = entry
        if ready is not None:
            if ready.query():
                idx_cache[key] = (t, None)
            else:
                torch.accelerator.current_stream(t.device).wait_event(ready)
        return t

    @staticmethod
    def _apply_batched_duplex_repetition_penalty(
        values: torch.Tensor,
        group: list[tuple[int, object, object]],
    ) -> None:
        # Tensor divisors round differently from PyTorch's scalar division,
        # even for FP32 on CUDA. Keep one scalar operation per distinct penalty.
        by_factor: dict[float, tuple[list[int], list[int]]] = {}
        for local_i, (_, state, options) in enumerate(group):
            history = state.generated_tokens
            if history and options.repetition_window_size and options.repetition_penalty != 1:
                ids = sorted(set(history[-options.repetition_window_size :]))
                if ids:
                    rep_rows, rep_cols = by_factor.setdefault(options.repetition_penalty, ([], []))
                    rep_rows.extend([local_i] * len(ids))
                    rep_cols.extend(ids)
        for factor, (rep_rows, rep_cols) in by_factor.items():
            packed = index_to_device(rep_rows + rep_cols, values.device)
            half = len(rep_rows)
            r_idx, c_idx = packed[:half], packed[half:]
            vals = values[r_idx, c_idx]
            values[r_idx, c_idx] = torch.where(vals > 0, vals / factor, vals * factor)

    @staticmethod
    def _binary_duplex_is_speak(pairs: torch.Tensor, binary_rows: list[tuple[Any, ...]]) -> torch.Tensor:
        """Compare uniform thresholds as scalars, matching UnitSampler's comparison precision."""
        options = [row[-1] for row in binary_rows]
        p_speak = pairs.softmax(-1)[:, 1]
        if not options:
            return p_speak.new_empty((0,), dtype=torch.bool)
        model_precision = options[0].sampling_dtype == "model"
        if all((option.sampling_dtype == "model") == model_precision for option in options):
            dtype = torch.float64 if model_precision else torch.float32
            vals = [float(option.ls_speak_threshold) for option in options]
            if all(value == vals[0] for value in vals) and pairs.dtype == torch.float32:
                return p_speak.to(dtype) > vals[0]
            thresholds = to_device_nonblocking(torch.tensor(vals, dtype=dtype), pairs.device)
            return (p_speak.to(torch.float64) if model_precision else p_speak) > thresholds
        thresholds = to_device_nonblocking(
            torch.tensor(
                [
                    float(option.ls_speak_threshold)
                    if option.sampling_dtype == "model"
                    else float(torch.tensor(option.ls_speak_threshold, dtype=torch.float32).item())
                    for option in options
                ],
                dtype=torch.float64,
            ),
            pairs.device,
        )
        return p_speak.to(torch.float64) > thresholds

    def _commit_minicpmo45_duplex_pending_samples(self, *, session_ids: set[str] | None = None) -> None:
        """Commit deferred MiniCPM-o 5.5 samples on the host once their event completes."""
        pending = getattr(self, "_minicpmo45_duplex_pending_samples", None)
        if pending is None:
            return
        if not isinstance(pending, _MiniCPMO55PendingSamples):
            super()._commit_minicpmo45_duplex_pending_samples(session_ids=session_ids)
            return
        if session_ids is not None:
            sessions = pending.row_sessions or {}
            if not any(sessions.get(row_idx) in session_ids for row_idx in pending.row_idxs):
                return
        self._minicpmo45_duplex_pending_samples = None
        if pending.event is not None:
            pending.event.synchronize()
        values = pending.host.tolist()
        saved = (
            getattr(self, "_minicpmo45_duplex_row_sessions", None),
            getattr(self, "_minicpmo45_duplex_row_payloads", None),
        )
        self._minicpmo45_duplex_row_sessions = pending.row_sessions
        self._minicpmo45_duplex_row_payloads = pending.row_payloads
        sampler = self.unit_sampler
        try:
            has_bad = False
            for pos, row_idx in enumerate(pending.row_idxs):
                raw_token, bad = values[pos]
                if bad:
                    has_bad = True
                    continue
                token = int(raw_token)
                if pending.record_text_gen[pos]:
                    state = self._minicpmo45_duplex_state_for_row(row_idx)
                    if state is not None:
                        window_size = pending.repetition_window_sizes[pos]
                        if token not in sampler.controls and window_size:
                            state.generated_tokens.append(token)
                            del state.generated_tokens[:-window_size]
                self._record_minicpmo45_duplex_terminator(row_idx, token, pending.token_ids)
            if has_bad:
                raise FloatingPointError("Invalid listen/speak logits")
        finally:
            self._minicpmo45_duplex_row_sessions, self._minicpmo45_duplex_row_payloads = saved

    def _sample_minicpmo45_native_duplex_rows_deferred(
        self,
        logits: torch.Tensor,
        sampling_metadata: Any,
        *,
        row_idxs: list[int],
        token_ids: dict[str, int],
        row_params: Any,
    ) -> torch.Tensor | None:
        """Decide MiniCPM-o 5.5 forced, binary-decision, and greedy rows without a host sync.

        Host state (``state.generated_tokens`` and terminators) is committed on the
        next step via ``_commit_minicpmo45_duplex_pending_samples``. Captures,
        tool-enabled rows, non-binary decisions, and stochastic text decode fall
        back to the synchronous path.
        """
        if not row_idxs or self._minicpmo45_duplex_capture_targets(row_idxs):
            return None
        sampler = self.unit_sampler
        device = logits.device
        num_rows = len(row_idxs)
        forced: dict[int, int] = {}
        binary_rows: list[tuple[int, int, Any]] = []
        greedy_groups: dict[tuple[str, bool], list[tuple[int, int, Any, Any]]] = {}
        record_text_gen = [False] * num_rows
        repetition_window_sizes = [0] * num_rows
        pinned = getattr(self, "_minicpmo45_duplex_pinned_rows", {})

        for pos, row in enumerate(row_idxs):
            state = self._minicpmo45_duplex_state_for_row(row)
            if state is None:
                return None
            options = state.options
            generated = sampling_metadata.output_token_ids[row]
            if not generated:
                payload = self._minicpmo45_duplex_payload_for_row(row) or {}
                if payload.get("force_listen") or pinned.get(row) == "force_listen":
                    forced[pos] = sampler.listen
                elif not state.current_turn_ended:
                    forced[pos] = sampler.speak
                elif (
                    payload.get("is_speech") is False
                    and not state.tools_enabled
                    and not options.allow_proactive_speech
                    and not getattr(state, "pending_speech_context", False)
                    and not payload.get("open_assistant_turn")
                ):
                    forced[pos] = sampler.listen
                elif options.ls_decision_mode == "binary":
                    binary_rows.append((pos, row, options))
                else:
                    return None
            elif state.tools_enabled:
                return None
            elif must_end_spoken(generated, sampler.turn_eos, options):
                forced[pos] = sampler.chunk_eos
            elif not options.temperature:
                greedy_groups.setdefault((options.sampling_dtype, bool(options.slot_protocol)), []).append(
                    (pos, row, state, options)
                )
                record_text_gen[pos] = True
                repetition_window_sizes[pos] = options.repetition_window_size
            else:
                return None

        if not binary_rows and not greedy_groups:
            # All rows are host-known policy constants; synchronous path has 0 GPU sync.
            return None

        final: torch.Tensor | None = None
        bad: torch.Tensor | None = None

        if binary_rows:
            action_idx = self._cached_duplex_sampling_idx(
                ("actions", None, device), [sampler.listen, sampler.speak], device
            )
            all_binary_in_order = (
                len(binary_rows) == num_rows
                and all(pos == row for pos, row, _ in binary_rows)
                and num_rows == logits.shape[0]
            )
            if all_binary_in_order:
                pairs = logits.index_select(1, action_idx).float()
            else:
                dec_idx = index_to_device([row for _, row, _ in binary_rows], device)
                pairs = logits.index_select(0, dec_idx).index_select(1, action_idx).float()
            # Match UnitSampler.decision: a finite maximum is accepted even
            # when the other action is -inf; NaN and +/-inf maxima are not.
            bad_dec = ~torch.isfinite(pairs.max(dim=-1).values)
            is_speak = self._binary_duplex_is_speak(pairs, binary_rows)
            dec_tokens = torch.where(is_speak, sampler.speak, sampler.listen)
            if len(binary_rows) == num_rows:
                final = dec_tokens
                bad = bad_dec.long()
            else:
                final_host = [0] * num_rows
                for pos, tok in forced.items():
                    final_host[pos] = tok
                final = index_to_device(final_host, device, torch.long)
                bad = torch.zeros(num_rows, dtype=torch.long, device=device)
                dec_pos = index_to_device([pos for pos, _, _ in binary_rows], device)
                final[dec_pos] = dec_tokens
                bad[dec_pos] = bad_dec.long()

        for (sampling_dtype, slot_protocol), group in greedy_groups.items():
            full_in_order = (
                len(group) == logits.shape[0] and len(group) == num_rows and all(pos == row for pos, row, _, _ in group)
            )
            if full_in_order:
                values = logits.to(torch.float32, copy=True) if sampling_dtype == "float32" else logits.clone()
            else:
                row_t = index_to_device([row for _, row, _, _ in group], device)
                selected = logits.index_select(0, row_t)
                values = selected.to(torch.float32) if sampling_dtype == "float32" else selected
            for local_i, (_, _, _, options) in enumerate(group):
                if options.length_penalty != 1:
                    eos = values[local_i, sampler.turn_eos]
                    values[local_i, sampler.turn_eos] = torch.where(
                        eos > 0, eos / options.length_penalty, eos * options.length_penalty
                    )
            slots = astuple(self._duplex_data_plane_helper().slot_ids) if slot_protocol else ()
            mask1 = self._cached_duplex_sampling_idx(
                ("mask1", slot_protocol, device), [sampler.listen, sampler.speak, *slots], device
            )
            values.index_fill_(1, mask1, -torch.inf)
            pre = values.argmax(dim=-1)
            mask2 = self._cached_duplex_sampling_idx(
                ("mask2", None, device), [sampler.chunk_eos, *sampler.forbidden], device
            )
            values.index_fill_(1, mask2, -torch.inf)
            self._apply_batched_duplex_repetition_penalty(
                values, [(row, state, options) for _, row, state, options in group]
            )
            second = values.argmax(dim=-1)
            chosen = torch.where(pre == sampler.chunk_eos, pre, second)
            if final is None and len(group) == num_rows and all(pos == idx for idx, (pos, _, _, _) in enumerate(group)):
                final = chosen
            else:
                if final is None:
                    final_host = [0] * num_rows
                    for pos, tok in forced.items():
                        final_host[pos] = tok
                    final = index_to_device(final_host, device, torch.long)
                grp_pos = index_to_device([pos for pos, _, _, _ in group], device)
                final[grp_pos] = chosen

        assert final is not None
        if bad is None:
            bad = torch.zeros(num_rows, dtype=torch.long, device=device)
        packed = torch.stack([final, bad], dim=1)
        ring = getattr(self, "_duplex_sample_host_ring", None)
        if ring is None:
            ring = self._duplex_sample_host_ring = DuplexSampleRing()
        host, event = ring.copy(packed)
        self._minicpmo45_duplex_pending_samples = _MiniCPMO55PendingSamples(
            host=host,
            event=event,
            row_idxs=list(row_idxs),
            record_text_gen=record_text_gen,
            repetition_window_sizes=repetition_window_sizes,
            token_ids=token_ids,
            row_sessions=getattr(self, "_minicpmo45_duplex_row_sessions", None),
            row_payloads=getattr(self, "_minicpmo45_duplex_row_payloads", None),
        )
        return final

    def _try_sample_duplex_binary_from_hidden(
        self,
        hidden_states: torch.Tensor | OmniOutput,
        input_batch: Any,
        rows: tuple[Any, ...],
        sampling_metadata: Any,
    ) -> SamplerOutput | None:
        """Skip the head only when policy determines every token.

        Projecting just the two action weights can select a different BF16 GEMM
        and move the probability across the listen/speak threshold. Even one
        unforced decision needs the original batch shape and full projection.
        """
        if self.model_stage != "llm" or not rows or len(rows) != int(input_batch.num_reqs):
            return None
        hidden = hidden_states.text_hidden_states if isinstance(hidden_states, OmniOutput) else hidden_states
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
            return None
        logits_indices = getattr(input_batch, "logits_indices", None)
        if (
            not isinstance(logits_indices, torch.Tensor)
            or logits_indices.shape != (len(rows),)
            or logits_indices.dtype not in (torch.int32, torch.int64)
            or logits_indices.device != hidden.device
        ):
            return None
        if any(getattr(row, "action_capture", None) is not None for row in rows):
            return None
        lm_head = getattr(self, "lm_head", None)
        weight = getattr(lm_head, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or weight.shape[1] != hidden.shape[1]
            or weight.device != hidden.device
            or weight.dtype != hidden.dtype
            or getattr(getattr(self, "vllm_config", None), "lora_config", None) is not None
            or getattr(lm_head, "tp_size", 1) != 1
            or getattr(lm_head, "bias", None) is not None
            or getattr(lm_head, "quant_config", None) is not None
        ):
            return None
        lang_model = getattr(self.thinker, "language_model", None)
        lp = getattr(lang_model, "logits_processor", None)
        if (
            lp is None
            or getattr(lp, "soft_cap", None) is not None
            or getattr(lp, "logits_as_input", False)
            or getattr(lp, "head_dtype", None) not in (None, hidden.dtype)
        ):
            return None

        sampler = self.unit_sampler
        vocab_size = min(weight.shape[0], getattr(lp, "org_vocab_size", weight.shape[0]))
        if min(sampler.listen, sampler.speak) < 0 or max(sampler.listen, sampler.speak) >= vocab_size:
            return None

        self._commit_minicpmo45_duplex_pending_samples()
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        sessions = getattr(helper, "sessions", None)
        if not isinstance(sessions, dict):
            return None
        output_token_ids = getattr(sampling_metadata, "output_token_ids", None) or []
        if len(output_token_ids) != len(rows):
            return None

        forced_segments = getattr(self, "_minicpmo45_force_listen_applied_segments", set())
        new_segments = set()
        sampled_ids: list[int] = []
        for local_i, row in enumerate(rows):
            if row.row_idx != local_i or output_token_ids[local_i]:
                return None
            state = sessions.get(row.session_id)
            if state is None or getattr(state, "tools_enabled", False):
                return None
            options = getattr(state, "options", None)
            if options is None or getattr(options, "ls_decision_mode", None) != "binary":
                return None
            payload = row.payload
            if (
                not isinstance(payload, dict)
                or payload.get("type") == "text"
                or payload.get("open_assistant_turn") is True
            ):
                return None
            if payload.get("force_listen") is True:
                seq = getattr(row, "seq", None)
                segment = (row.request_id, seq if seq is not None else -1)
                if segment in forced_segments:
                    return None
                new_segments.add(segment)
                sampled_ids.append(sampler.listen)
            elif not state.current_turn_ended:
                sampled_ids.append(sampler.speak)
            elif (
                payload.get("is_speech") is False
                and not options.allow_proactive_speech
                and not getattr(state, "pending_speech_context", False)
            ):
                sampled_ids.append(sampler.listen)
            else:
                return None

        self._begin_duplex_sampling_rows(rows, hidden.device)
        forced_segments.update(new_segments)
        self._minicpmo45_force_listen_applied_segments = forced_segments
        token_ids = self._minicpmo45_native_duplex_token_ids()
        for row, token in zip(rows, sampled_ids, strict=True):
            if row.payload.get("is_speech") is True:
                sessions[row.session_id].last_terminator_token = None
            if token == sampler.listen:
                self._minicpmo45_duplex_pinned_rows[row.row_idx] = "force_listen"
            self._record_minicpmo45_duplex_terminator(row.row_idx, token, token_ids)
        return SamplerOutput(
            sampled_token_ids=index_to_device(sampled_ids, hidden.device, torch.int32).unsqueeze(-1),
            logprobs_tensors=None,
        )

    def run_duplex_shadow_lookahead(self, buffers: list[dict[str, object]]) -> None:
        """Best-effort CPU work after a real forward, outside graph capture and sampling."""
        try:
            helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
            if helper is not None:
                helper.prefetch_shadow_cpu(buffers)
        except Exception:  # noqa: BLE001 - speculative work must never fail the current step
            logger.debug("MiniCPM-o GPU-shadow CPU lookahead skipped", exc_info=True)

    def _sample_minicpmo45_native_duplex_rows(self, logits, sampling_metadata, *, row_idxs, token_ids, row_params):
        if len(row_idxs) <= 1:
            return [self._sample_unit(logits[i], sampling_metadata, i) for i in row_idxs]

        sampler = self.unit_sampler
        results: dict[int, int] = {}
        binary_decision_rows: list[tuple[int, object]] = []
        greedy_groups: dict[tuple[str, bool], list[tuple[int, object, object]]] = {}
        stochastic_groups: dict[tuple[str, bool, float, int, float], list[tuple[int, object, object]]] = {}
        fallback_rows: list[int] = []
        vocab = int(logits.shape[-1])

        for row in row_idxs:
            state = self._minicpmo45_duplex_state_for_row(row)
            options = state.options
            generated = sampling_metadata.output_token_ids[row]
            if not generated:
                payload = self._minicpmo45_duplex_payload_for_row(row) or {}
                pinned = getattr(self, "_minicpmo45_duplex_pinned_rows", {})
                if payload.get("force_listen") or pinned.get(row) == "force_listen":
                    results[row] = sampler.listen
                elif not state.current_turn_ended:
                    results[row] = sampler.speak
                elif (
                    payload.get("is_speech") is False
                    and not state.tools_enabled
                    and not options.allow_proactive_speech
                    and not getattr(state, "pending_speech_context", False)
                    and not payload.get("open_assistant_turn")
                ):
                    results[row] = sampler.listen
                elif options.ls_decision_mode == "binary":
                    binary_decision_rows.append((row, options))
                else:
                    fallback_rows.append(row)
            elif state.tools_enabled:
                fallback_rows.append(row)
            elif must_end_spoken(generated, sampler.turn_eos, options):
                results[row] = sampler.chunk_eos
            elif not options.temperature:
                greedy_groups.setdefault((options.sampling_dtype, bool(options.slot_protocol)), []).append(
                    (row, state, options)
                )
            elif sampling_metadata.generators.get(row) is None and 0 < options.top_k < vocab and vocab > 1024:
                stochastic_groups.setdefault(
                    (
                        options.sampling_dtype,
                        bool(options.slot_protocol),
                        float(options.temperature),
                        int(options.top_k),
                        float(options.top_p),
                    ),
                    [],
                ).append((row, state, options))
            else:
                fallback_rows.append(row)

        def _cached_idx(key: tuple[str, object, torch.device], values_list: list[int]) -> torch.Tensor:
            return self._cached_duplex_sampling_idx(key, values_list, logits.device)

        _apply_batched_repetition_penalty = self._apply_batched_duplex_repetition_penalty

        # Batched binary listen/speak decisions: one host read after the device
        # computation, matching UnitSampler.decision on CUDA.
        if binary_decision_rows:
            dec_idx = index_to_device([r for r, _ in binary_decision_rows], logits.device)
            action_idx = _cached_idx(("actions", None, logits.device), [sampler.listen, sampler.speak])
            pairs = logits.index_select(0, dec_idx).index_select(1, action_idx).float()
            if not torch.isfinite(pairs.max(dim=-1).values).all().item():
                raise FloatingPointError("Invalid listen/speak logits")
            is_speak = self._binary_duplex_is_speak(pairs, binary_decision_rows).tolist()
            for (row, _), speak in zip(binary_decision_rows, is_speak, strict=True):
                results[row] = sampler.speak if speak else sampler.listen

        # Batched greedy text decode: 1 GPU->CPU transfer per (sampling_dtype, slot_protocol) group.
        for (sampling_dtype, slot_protocol), group in greedy_groups.items():
            if len(group) == 1:
                fallback_rows.append(group[0][0])
                continue
            row_t = index_to_device([r for r, _, _ in group], logits.device)
            values = logits.index_select(0, row_t)
            values = values.to(torch.float32, copy=True) if sampling_dtype == "float32" else values.clone()
            for local_i, (_, _, options) in enumerate(group):
                if options.length_penalty != 1:
                    eos = values[local_i, sampler.turn_eos]
                    values[local_i, sampler.turn_eos] = torch.where(
                        eos > 0, eos / options.length_penalty, eos * options.length_penalty
                    )
            slots = astuple(self._duplex_data_plane_helper().slot_ids) if slot_protocol else ()
            mask1 = _cached_idx(("mask1", slot_protocol, logits.device), [sampler.listen, sampler.speak, *slots])
            values.index_fill_(1, mask1, -torch.inf)
            pre = values.argmax(dim=-1)
            mask2 = _cached_idx(("mask2", None, logits.device), [sampler.chunk_eos, *sampler.forbidden])
            values.index_fill_(1, mask2, -torch.inf)
            _apply_batched_repetition_penalty(values, group)
            second = values.argmax(dim=-1)
            chosen = torch.where(pre == sampler.chunk_eos, pre, second).tolist()
            for (row, state, options), tok in zip(group, chosen, strict=True):
                token = int(tok)
                if token not in sampler.controls and options.repetition_window_size:
                    state.generated_tokens.append(token)
                    del state.generated_tokens[: -options.repetition_window_size]
                results[row] = token

        # Batched unseeded stochastic text decode: 1 GPU->CPU transfer per group.
        # Uses exact single-pass logsumexp Bernoulli draw for chunk_eos instead of a
        # full-vocab [B, 248K] FP32 softmax + multinomial pass.
        for (sampling_dtype, slot_protocol, temperature, top_k, top_p), group in stochastic_groups.items():
            if len(group) == 1:
                fallback_rows.append(group[0][0])
                continue
            row_t = index_to_device([r for r, _, _ in group], logits.device)
            values = logits.index_select(0, row_t)
            values = values.to(torch.float32, copy=True) if sampling_dtype == "float32" else values.clone()
            for local_i, (_, _, options) in enumerate(group):
                if options.length_penalty != 1:
                    eos = values[local_i, sampler.turn_eos]
                    values[local_i, sampler.turn_eos] = torch.where(
                        eos > 0, eos / options.length_penalty, eos * options.length_penalty
                    )
            slots = astuple(self._duplex_data_plane_helper().slot_ids) if slot_protocol else ()
            mask1 = _cached_idx(("mask1", slot_protocol, logits.device), [sampler.listen, sampler.speak, *slots])
            values.index_fill_(1, mask1, -torch.inf)
            eos_lse = torch.logsumexp(values.float(), dim=-1)
            p_chunk_eos = torch.exp(values[:, sampler.chunk_eos].float() - eos_lse)
            choose_chunk_eos = torch.rand(len(group), device=logits.device, dtype=torch.float32) < p_chunk_eos
            mask2 = _cached_idx(("mask2", None, logits.device), [sampler.chunk_eos, *sampler.forbidden])
            values.index_fill_(1, mask2, -torch.inf)
            _apply_batched_repetition_penalty(values, group)
            scaled = values / temperature
            soft_dtype = torch.float32 if sampling_dtype == "float32" else values.dtype
            if sampling_dtype == "float32" and top_k == 1:
                second = scaled.argmax(dim=-1)
                chosen = torch.where(choose_chunk_eos, sampler.chunk_eos, second).tolist()
                overflow_rows: list[int] = []
            else:
                probe_k = min(top_k + 32, vocab)
                top_vals, top_idx = scaled.topk(probe_k, dim=-1, sorted=True)
                cutoff = top_vals[:, top_k - 1 : top_k]
                tie_overflow = (probe_k < vocab) & (top_vals[:, -1:] == cutoff)
                cand_vals = top_vals.masked_fill(top_vals < cutoff, -torch.inf)
                if top_p < 1:
                    remove = cand_vals.softmax(-1, dtype=soft_dtype).cumsum(-1) > top_p
                    if remove.shape[-1] > 1:
                        mask = torch.zeros_like(remove)
                        mask[:, 1:] = remove[:, :-1]
                        cand_vals = cand_vals.masked_fill(mask, -torch.inf)
                cand_has_finite = torch.isfinite(cand_vals.max(dim=-1).values)
                tie_overflow_mask = tie_overflow.squeeze(-1)
                overflow_mask = tie_overflow_mask & (~choose_chunk_eos)
                bad_mask = (~choose_chunk_eos) & (~cand_has_finite)
                # Do not draw for rows whose result is already fixed (chunk_eos) or
                # which must use the full-vocabulary tie fallback. Besides avoiding
                # wasted work, this keeps those rows from perturbing global RNG state.
                active_mask = (~choose_chunk_eos) & (~tie_overflow_mask)
                overflow_flags, bad_flags, active_flags, eos_flags = torch.stack(
                    (overflow_mask, bad_mask, active_mask, choose_chunk_eos), dim=0
                ).tolist()
                if any(bad_flags):
                    raise FloatingPointError("No finite text sampling candidates")
                overflow_rows = [group[i][0] for i, ov in enumerate(overflow_flags) if ov]
                active_positions = [i for i, act in enumerate(active_flags) if act]
                if not active_positions:
                    chosen = [sampler.chunk_eos if is_eos else 0 for is_eos in eos_flags]
                elif len(active_positions) == len(group):
                    choice = torch.multinomial(cand_vals.softmax(-1, dtype=soft_dtype), 1)
                    chosen = top_idx.gather(1, choice).squeeze(-1).tolist()
                else:
                    active_idx = index_to_device(active_positions, logits.device, dtype=torch.long)
                    choice = torch.multinomial(cand_vals.index_select(0, active_idx).softmax(-1, dtype=soft_dtype), 1)
                    sampled_active = top_idx.index_select(0, active_idx).gather(1, choice).squeeze(-1).tolist()
                    chosen = [sampler.chunk_eos if is_eos else 0 for is_eos in eos_flags]
                    for pos, tok in zip(active_positions, sampled_active, strict=True):
                        chosen[pos] = tok
            overflow_set = set(overflow_rows)
            fallback_rows.extend(overflow_rows)
            for (row, state, options), tok in zip(group, chosen, strict=True):
                if row in overflow_set:
                    continue
                token = int(tok)
                if token not in sampler.controls and options.repetition_window_size:
                    state.generated_tokens.append(token)
                    del state.generated_tokens[: -options.repetition_window_size]
                results[row] = token

        for row in fallback_rows:
            results[row] = self._sample_unit(logits[row], sampling_metadata, row)
        return [results[row] for row in row_idxs]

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
            payload = self._minicpmo45_duplex_payload_for_row(row) or {}
            pinned = getattr(self, "_minicpmo45_duplex_pinned_rows", {})
            if payload.get("force_listen") or pinned.get(row) == "force_listen":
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
            if not hasattr(state, "decision_history"):
                state.decision_history = []
            return sampler.decision(logits, options, state.decision_history, generator)
        history = state.generated_tokens
        if state.tools_enabled:
            decoder = self.slot_decoder
            token = decoder.sample(logits, generated, sampler, options, generator, history)
            if token == decoder.spoken_end or decoder.spoken_end in generated:
                return token
        else:
            if must_end_spoken(generated, sampler.turn_eos, options):
                return sampler.chunk_eos
            slots = astuple(self._duplex_data_plane_helper().slot_ids) if options.slot_protocol else ()
            token = sampler.text(logits, options, history, slots, generator, self._sampling_graphs)
        if token not in sampler.controls and options.repetition_window_size:
            history.append(token)
            del history[: -options.repetition_window_size]
        return token
