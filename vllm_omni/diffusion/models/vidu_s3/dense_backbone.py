# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/dense_backbone.py).
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState
from vllm_omni.platforms import current_omni_platform

from .kernels.gemm import prepare_quantized_weights
from .kernels.rope import RotaryPhases, apply_rotary, temporal_rotary, video_rotary
from .kv_history import BODY_AUDIO, BODY_FRAMES, CACHE_FRAME_LIMITS, HEAD_AUDIO, ViduS3PagedHistory
from .layers import (
    AdaLN,
    CaptionEmbedding,
    FinalLayer,
    GatedMLP,
    Int8Linear,
    RMSNorm,
    TimestepEmbedding,
    ViduProjections,
    ViduS3BackboneBlock,
    build_vidu_attention,
    precompute_adaln,
    validate_online_mxfp8,
)
from .utils import (
    ViduS3AvatarBackboneRequest,
    ViduS3EditingBackboneRequest,
    gather_heads,
    gather_sequence,
    heads_to_sequence,
    resolve_gpu_device,
    sequence_counts,
    sequence_to_heads,
    split_sequence,
)
from .weights import load_weights, resolve_checkpoint


class ViduS3DenseBackbone(nn.Module):
    """S2 Mini Avatar and Editing. Checkpoint dimensions and stream options stay separate."""

    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"
    avatar_graph: GraphedForward | None = None
    avatar_cond_graph: GraphedForward | None = None
    editing_graph: GraphedForward | None = None
    _active_prepared_kv: tuple[PreparedAvatarKV, ...] | None = None
    _active_editing_prepared_kv: tuple[PreparedEditingKV, ...] | None = None

    def enable_avatar_graph(self) -> None:
        """Enable reusable static KV buffers and CUDA-graph capture for Avatar decode."""
        graph_cls = current_omni_platform.get_graphed_forward_cls()
        window_chunks = getattr(self, "window_chunks", 6)
        num_steps = max(1, len(getattr(self, "timesteps", (0.0, 0.75, 0.953125, 1.0))) - 1)
        step_entries = (window_chunks + 1) * num_steps
        self.avatar_graph = graph_cls(
            self._avatar_step_graphed,
            device=self.device,
            max_entries=max(24, step_entries),
            group=self.cp_group,
            name="vidu-s3-avatar",
        )
        self.avatar_cond_graph = graph_cls(
            self._prepare_audio_conditions_graphed,
            device=self.device,
            max_entries=max(8, window_chunks + 2),
            group=self.cp_group,
            name="vidu-s3-avatar-cond",
        )

    def enable_editing_graph(self) -> None:
        """Enable reusable static KV buffers and CUDA-graph capture for Editing decode."""
        graph_cls = current_omni_platform.get_graphed_forward_cls()
        window_chunks = getattr(self, "window_chunks", 6)
        num_steps = max(1, len(getattr(self, "timesteps", (0.0, 0.75, 1.0))) - 1)
        step_entries = (window_chunks + 1) * num_steps
        self.editing_graph = graph_cls(
            self._editing_step_graphed,
            device=self.device,
            max_entries=max(16, step_entries),
            group=self.cp_group,
            name="vidu-s3-editing",
        )

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        quant_config: QuantizationConfig | None = None,
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        gemm_backend = self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(f"Mini gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}")
        if quant_config is not None and gemm_backend != "bf16":
            raise ValueError("Vidu S3 online quantization requires BF16 backbone weights")
        self.task, self.gemm_backend = task, gemm_backend
        self.device = resolve_gpu_device(device)
        validate_online_mxfp8(quant_config, self.device, "transformer")
        projections = ViduProjections(quant_config, self.device, "transformer")
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Mini requires BF16 activations")
        self.dtype = torch.bfloat16
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        if (
            len(self.timesteps) < 2
            or self.timesteps[0] != 0
            or self.timesteps[-1] != 1
            or not all(s < t for s, t in zip(self.timesteps, self.timesteps[1:]))
        ):
            raise ValueError("Euler timesteps must strictly increase from 0 to 1")
        default_sink, default_limit = CACHE_FRAME_LIMITS[task]
        sink_frame_num = default_sink if sink_frame_num is None else sink_frame_num
        kv_cache_max_frames = default_limit if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = BODY_FRAMES if avatar else 1
        if (
            not 1 <= sink_frame_num < kv_cache_max_frames
            or (sink_frame_num - 1) % chunk_frames
            or (kv_cache_max_frames - sink_frame_num) % chunk_frames
        ):
            raise ValueError("KV cache must retain the head plus whole chunks, with a nonempty rolling window")
        self.sink_chunks = 1 + (sink_frame_num - 1) // chunk_frames
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // chunk_frames

        if path is None:
            raise ValueError("Mini requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        self.cp_group = cp_group = cp_group if cp_size > 1 else None
        reference_embeddings = 0
        if avatar:
            self.dac_channels = config["dac_channels"]
            self.speech_channels = config["speech_channels"]
            reference_embeddings = config.get("reference_embeddings", 0)
            if reference_embeddings and reference_embeddings < 4:
                raise ValueError("Avatar identity embeddings must cover the main video and three references")
            self.rope_interpolate_factor = config["rope_interpolate_factor"]
            if not math.isfinite(self.rope_interpolate_factor) or self.rope_interpolate_factor <= 0:
                raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(config["video_channels"], hidden, dtype=self.dtype),
                RMSNorm(hidden, dtype=self.dtype),
            )
            if avatar:
                self.a_embed = nn.Sequential(
                    nn.Linear(
                        self.dac_channels + self.speech_channels,
                        hidden,
                        dtype=self.dtype,
                    ),
                    RMSNorm(hidden, dtype=self.dtype),
                )
            self.c_embed = CaptionEmbedding(
                config["text_dim"],
                hidden,
                config["caption_length"],
                dtype=self.dtype,
                buffer_dtype=self.dtype,
            )
            self.timestep_embed = TimestepEmbedding(hidden, fp32_silu=avatar, dtype=self.dtype)
            self.vidu_blocks = nn.ModuleList(
                DenseBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    last=i == depth - 1,
                    projections=projections.child(f"vidu_blocks.{i}"),
                    quantized=gemm_backend == "int8",
                    dtype=self.dtype,
                    cp_group=cp_group,
                    tp_group=tp_group,
                    reference_embeddings=reference_embeddings,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(hidden, config["video_channels"], dtype=self.dtype)
        unused_checkpoint_keys = set()
        if not avatar:
            # Some Mini Editing exports retain the dormant audio branch.
            audio_parameters = (
                "a_adamod.modulate_proj.bias",
                "a_adamod.modulate_proj.weight",
                "a_mlp.linear_fc1.weight",
                "a_mlp.linear_fc1.weight_scale",
                "a_mlp.linear_fc2.weight",
                "a_mlp.linear_fc2.weight_scale",
                "self_attention.a_qkv.weight",
                "self_attention.a_qkv.weight_scale",
                "self_attention.a_proj.weight",
                "self_attention.a_proj.weight_scale",
                "self_attention.a_q_layernorm.weight",
                "self_attention.a_k_layernorm.weight",
            )
            unused_checkpoint_keys.update(("a_embed.0.bias", "a_embed.0.weight", "a_embed.1.weight"))
            unused_checkpoint_keys.update(
                f"vidu_blocks.{index}.{name}" for index in range(depth) for name in audio_parameters
            )
        projections.check_overrides()
        load_weights(self, self.path, unused_checkpoint_keys=unused_checkpoint_keys)
        prepare_quantized_weights(self, self.device)
        precompute_device = precompute_adaln(
            self.device, self.timestep_embed, (*self.vidu_blocks, self.final_layer), self.timesteps, dtype=self.dtype
        )
        self.timestep_embed = None
        self.to(self.device, non_blocking=precompute_device.type != "cpu").eval().requires_grad_(False)
        self.reset()

    @torch.inference_mode()
    def infer(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        *,
        ar_kv: ARDiffusionSegmentedKVState | None = None,
    ) -> Tensor:
        with torch.autocast(self.device.type, enabled=False):
            return self._infer_impl(request, ar_kv=ar_kv)

    def _infer_impl(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        *,
        ar_kv: ARDiffusionSegmentedKVState | None,
    ) -> Tensor:
        if self.task == "editing":
            return self.infer_editing(request, ar_kv=ar_kv)
        prefill = request.mode == "prefill"
        channels = self.patch_embed[0].in_features
        head_dim = self.patch_embed[0].out_features // self.num_heads
        if prefill:
            head = request.cond_video_latent
            grid = tuple(size // 16 for size in request.resolution)
            if head is None or head.shape != (1, channels, 1, *grid) or min(grid) < 1:
                raise ValueError(f"cond_video_latent must have shape [1,{channels},1,{grid[0]},{grid[1]}]")
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            chunk, frames, cache = 0, 1, ()
        else:
            grid, generator = self.grid, self.generator
            if generator is None:
                raise RuntimeError("Mini Avatar requires a prefill before decode")
            chunk, frames, cache = self.chunk_index, BODY_FRAMES, self.cache

        caption_kv = self.caption_kv if request.prompt is None else None
        caption = self.prepare_caption(request, prefill)
        dac, audio = self.prepare_audio(request, chunk)
        if len(request.references) > 3:
            raise ValueError("Mini accepts at most three references")
        refs, ref_grids = [], []
        for ref in request.references:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
            ref_grids.append(tuple(ref.shape[2:]))
            refs.append(ref[0, :, 0].flatten(1).T.to(self.device, self.dtype))
        ref_rope = video_rotary(ref_grids, 0, head_dim, self.device, mode="exp2", pinned=True) if refs else None
        reference_ids = torch.tensor(
            [index for index, shape in enumerate(ref_grids, 1) for _ in range(math.prod(shape))],
            device=self.device,
            dtype=torch.long,
        )

        height, width = grid
        paged = None
        if ar_kv is not None:
            paged = ViduS3PagedHistory(ar_kv, frames * height * width, len(dac))
            cache = tuple(
                ChunkKV([KV(k, v) for k, v, _, _ in layers], [KV(ak, av) for _, _, ak, av in layers])
                for layers in zip(*paged.layers, strict=True)
            )
        history_frames = sum(len(part.video[0].key) for part in cache) // (height * width)
        history_audio = sum(len(part.audio[0].key) for part in cache)
        history_rope = video_rotary([(history_frames, height, width)], 0, head_dim, self.device, mode="exp2")
        video_rope = video_rotary(
            [(frames, height, width)],
            history_frames,
            head_dim,
            self.device,
            mode="exp2",
        )
        audio_rope = temporal_rotary(
            history_audio,
            len(dac),
            head_dim // 4,
            self.device,
            mode="exp2",
            interpolation=self.rope_interpolate_factor,
        )
        audio_history_rope = temporal_rotary(
            0,
            history_audio,
            head_dim // 4,
            self.device,
            mode="exp2",
            interpolation=self.rope_interpolate_factor,
        )

        if (
            self.avatar_cond_graph is not None
            and self.avatar_cond_graph.enabled
            and not prefill
            and caption_kv
            and not refs
        ):
            hist_len, cap_len = self._prepare_avatar_cond_buffers(cache, caption_kv)
            audio_k, audio_v, raw_k = self.avatar_cond_graph(
                audio=audio,
                audio_rope=audio_rope,
                audio_history_rope=audio_history_rope,
                hist_len=hist_len,
                cap_len=cap_len,
                keep_alive=(self._avatar_cond_static_bufs,),
            )
            conditions = [
                Conditions(None, KV(audio_k[i], audio_v[i]), caption_kv[i]) for i in range(len(self.vidu_blocks))
            ]
            new_audio = [KV(raw_k[i], audio_v[i]) for i in range(len(self.vidu_blocks))]
        else:
            caption_counts = sequence_counts(len(caption), self.cp_group)
            caption_tokens = None if caption_kv else self.c_embed(split_sequence(caption, self.cp_group))
            audio_tokens = self.a_embed(audio)
            reference_tokens = self.patch_embed(split_sequence(torch.cat(refs), self.cp_group)) if refs else None
            conditions, new_audio = [], []
            for i, block in enumerate(self.vidu_blocks):
                caption_tokens, audio_tokens, reference_tokens, condition, raw_audio = block(
                    block.prepare_conditions,
                    caption_tokens,
                    audio_tokens,
                    reference_tokens,
                    [part.audio[i] for part in cache],
                    audio_rope,
                    audio_history_rope,
                    ref_rope,
                    reference_ids,
                    caption_counts,
                    caption_kv=caption_kv[i] if caption_kv else None,
                )
                conditions.append(condition)
                new_audio.append(raw_audio)

        prepared_kv: tuple[PreparedAvatarKV, ...] | None = None
        kv_sig: tuple[int, int, int, int, int] | None = None
        if self.avatar_graph is not None or (not prefill and self.device.type == "musa"):
            video_history = tuple([part.video[i] for part in cache] for i in range(len(self.vidu_blocks)))
            curr_tokens = frames * height * width
            max_hist_frames = 1 + (self.sink_chunks + self.window_chunks - 1) * BODY_FRAMES
            ref_tokens = sum(math.prod(g) for g in ref_grids)
            max_cap = max(len(caption), 256)
            max_total = (max_hist_frames + BODY_FRAMES) * (height * width) + ref_tokens + BODY_AUDIO + max_cap
            prepared_kv, kv_sig = self._prepare_reusable_avatar_kv(
                conditions, video_history, history_rope, curr_tokens, min_capacity=max_total
            )

        # Sink KV is clean (t=0). Rolling KV comes from the last noisy evaluation.
        if prefill:
            video = head[0, :, 0].flatten(1).T.to(self.device, self.dtype)
            video = split_sequence(video, self.cp_group)
            if prepared_kv is not None:
                _, new_video = self._avatar_step(video, 0, prepared_kv, video_rope, write=True)
            else:
                _, new_video = self(video, 0, conditions, cache, video_rope, history_rope, write=True)
        else:
            video = torch.randn(
                (frames * height * width, channels),
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            )
            video = video.to(self.device, self.dtype).float()
            video = split_sequence(video, self.cp_group)
            in_sink = chunk < self.sink_chunks
            use_graph = self.avatar_graph is not None and prepared_kv is not None and not in_sink
            self._active_prepared_kv = prepared_kv if use_graph else None
            try:
                for step in range(len(self.timesteps) - 1, 0, -1):
                    s, t = self.timesteps[step - 1], self.timesteps[step]
                    write = not in_sink and step == 1
                    if use_graph:
                        velocity, new_video = self.avatar_graph(
                            video=video.to(self.dtype),
                            step=step,
                            video_rope=video_rope,
                            write=write,
                            variant=kv_sig,
                            keep_alive=(prepared_kv,),
                        )
                    elif prepared_kv is not None:
                        velocity, new_video = self._avatar_step(
                            video.to(self.dtype), step, prepared_kv, video_rope, write=write
                        )
                    else:
                        velocity, new_video = self(
                            video.to(self.dtype),
                            step,
                            conditions,
                            cache,
                            video_rope,
                            history_rope,
                            write=write,
                        )
                    video = video + velocity * (s - t)
            finally:
                self._active_prepared_kv = None
            video = video.to(self.dtype)
            if in_sink:
                if prepared_kv is not None:
                    _, new_video = self._avatar_step(video, 0, prepared_kv, video_rope, write=True)
                else:
                    _, new_video = self(video, 0, conditions, cache, video_rope, history_rope, write=True)

        if paged is None:
            cache = (*cache, ChunkKV(new_video, new_audio))
            if len(cache) > self.sink_chunks + self.window_chunks:
                cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
            self.cache = cache
        else:
            paged.append(
                ((*video_kv, *audio_kv) for video_kv, audio_kv in zip(new_video, new_audio, strict=True)),
                sink_chunks=self.sink_chunks,
                window_chunks=self.window_chunks,
            )
        self.chunk_index = chunk + 1
        self.grid, self.prompt, self.generator = grid, caption, generator
        if not caption_kv:
            self.caption_kv = tuple(condition.caption for condition in conditions)
        video = gather_sequence(
            video,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        video = video.reshape(frames, height, width, channels).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return video

    def infer_editing(
        self, request: ViduS3EditingBackboneRequest, *, ar_kv: ARDiffusionSegmentedKVState | None = None
    ) -> Tensor:
        prefill = request.mode == "prefill"
        chunk = 0 if prefill else self.chunk_index
        if not prefill and self.generator is None:
            raise RuntimeError("Mini Editing requires a prefill before decode")

        channels = self.patch_embed[0].in_features
        source = request.source_latent
        if source.ndim != 5 or source.shape[:2] != (1, channels) or min(source.shape[2:]) < 1:
            raise ValueError(f"source_latent must have shape [1,{channels},T,h,w]")
        source_frames, height, width = source.shape[2:]
        grid = (height, width)
        if not prefill and grid != self.grid:
            raise ValueError("source_latent spatial size cannot change without reset")
        index = 0 if source_frames == 1 else chunk
        source = source[0, :, index].flatten(1).T.to(self.device, self.dtype)

        head_dim = self.patch_embed[0].out_features // self.num_heads
        if prefill:
            references = request.reference_latents
            if not 1 <= len(references) <= 2:
                raise ValueError("Mini Editing requires one or two reference latents on prefill")
            ref_grids = []
            for reference in references:
                if reference.ndim != 5 or reference.shape[:3] != (1, channels, 1) or min(reference.shape[-2:]) < 1:
                    raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
                ref_grids.append(tuple(reference.shape[2:]))
            caption = self.prepare_caption(request, prefill=True)
            # Each reference starts at T=0 with its own spatial grid. Both use segment 2.
            reference_rope = video_rotary(
                ref_grids,
                0,
                head_dim,
                self.device,
                mode="pow",
                pinned=len(references) > 1,
            )
            reference_segment = temporal_rotary(2, 1, head_dim, self.device, mode="pow", dtype=self.dtype)
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            self.reset()
            reference = references[0][0, :, 0].flatten(1).T.to(self.device, self.dtype)
            if len(references) == 2:
                reference = torch.cat(
                    (
                        reference,
                        references[1][0, :, 0].flatten(1).T.to(self.device, self.dtype),
                    )
                )
            reference = self.patch_embed(reference)
            caption = self.c_embed(caption)
            conditions = []
            for block in self.vidu_blocks:
                reference, caption, condition = block(
                    block.prefill_editing,
                    reference,
                    caption,
                    reference_rope,
                    reference_segment,
                )
                conditions.append(condition)
            self.static_conditions = tuple(conditions)
        else:
            # Publish the advanced RNG together with the successful chunk's KV.
            generator = self.generator.clone_state()

        cache = self.editing_cache
        paged = None
        if ar_kv is not None:
            paged = ViduS3PagedHistory(ar_kv, height * width)
            cache = tuple([KV(*kv) for kv in layers] for layers in zip(*paged.layers, strict=True))
        sink_count = min(self.sink_chunks, len(cache))
        source_segment = temporal_rotary(1, 1, head_dim, self.device, mode="pow", dtype=self.dtype)
        pos = EditingPositions(
            video_rotary([(1, height, width)], len(cache), head_dim, self.device, mode="pow"),
            video_rotary(
                [(len(cache) - sink_count, height, width)],
                sink_count,
                head_dim,
                self.device,
                mode="pow",
            ),
            source_segment,
            sink_count,
        )

        video = torch.randn(
            (height * width, channels),
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        ).to(self.device)
        in_sink = chunk < self.sink_chunks
        if self.editing_graph is not None:
            curr_tokens = height * width
            max_hist_frames = self.sink_chunks + self.window_chunks
            ref_tokens = int(self.static_conditions[0].reference.key.shape[0])
            cap_tokens = max(int(self.static_conditions[0].caption.key.shape[0]), 256)
            max_total = (max_hist_frames + 2) * curr_tokens + ref_tokens + cap_tokens
            prepared_kv, kv_sig = self._prepare_reusable_editing_kv(cache, pos, curr_tokens, min_capacity=max_total)
            video, current = self._editing_denoise_prepared(
                video,
                source,
                pos,
                prepared_kv,
                kv_sig,
                cache_sink=in_sink,
                use_graph=not in_sink,
            )
        else:
            video, current = self.editing_denoise(video, source, pos, cache, cache_sink=in_sink)
        if paged is None:
            cache = (*cache, current)
            if len(cache) > self.sink_chunks + self.window_chunks:
                cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
            self.editing_cache = cache
        else:
            paged.append(current, sink_chunks=self.sink_chunks, window_chunks=self.window_chunks)
        self.chunk_index = chunk + 1
        self.grid, self.generator = grid, generator
        return video.T.reshape(1, channels, 1, height, width).contiguous()

    def _prepare_avatar_cond_buffers(
        self,
        cache: Sequence[ChunkKV],
        cached_caption_kvs: Sequence[KV],
    ) -> tuple[int, int]:
        """Populate reusable static audio-history and caption KV buffers for graphed conditioning."""
        ref_t = cached_caption_kvs[0].key
        cap_len = int(ref_t.shape[0])
        hist_len = sum(int(part.audio[0].key.shape[0]) for part in cache)
        max_hist = max(hist_len, HEAD_AUDIO + (self.sink_chunks + self.window_chunks) * BODY_AUDIO)
        max_cap = max(cap_len, 256)
        head_shape = (ref_t.shape[1], ref_t.shape[2], ref_t.dtype)
        bufs = getattr(self, "_avatar_cond_static_bufs", None)
        buf_meta = getattr(self, "_avatar_cond_static_meta", None)
        if (
            bufs is None
            or buf_meta is None
            or buf_meta[0] < max_hist
            or buf_meta[1] < max_cap
            or buf_meta[2] != head_shape
        ):
            if self.avatar_cond_graph is not None and bufs is not None:
                self.avatar_cond_graph.clear()
            hist_k = tuple(ref_t.new_empty((max_hist, ref_t.shape[1], ref_t.shape[2])) for _ in self.vidu_blocks)
            hist_v = tuple(ref_t.new_empty((max_hist, ref_t.shape[1], ref_t.shape[2])) for _ in self.vidu_blocks)
            cap_k = tuple(ref_t.new_empty((max_cap, ref_t.shape[1], ref_t.shape[2])) for _ in self.vidu_blocks)
            cap_v = tuple(ref_t.new_empty((max_cap, ref_t.shape[1], ref_t.shape[2])) for _ in self.vidu_blocks)
            bufs = (hist_k, hist_v, cap_k, cap_v)
            self._avatar_cond_static_bufs = bufs
            self._avatar_cond_static_meta = (max_hist, max_cap, head_shape)
            self._avatar_cond_cap_ref = None
        hist_k, hist_v, cap_k, cap_v = bufs
        if getattr(self, "_avatar_cond_cap_ref", None) is not cached_caption_kvs:
            for i, ckv in enumerate(cached_caption_kvs):
                cap_k[i].narrow(0, 0, cap_len).copy_(ckv.key)
                cap_v[i].narrow(0, 0, cap_len).copy_(ckv.value)
            self._avatar_cond_cap_ref = cached_caption_kvs
        for i in range(len(self.vidu_blocks)):
            pos = 0
            hk_buf = hist_k[i]
            hv_buf = hist_v[i]
            for part in cache:
                akv = part.audio[i]
                n = akv.key.shape[0]
                hk_buf.narrow(0, pos, n).copy_(akv.key)
                hv_buf.narrow(0, pos, n).copy_(akv.value)
                pos += n
        return hist_len, cap_len

    def _prepare_audio_conditions_graphed(
        self,
        *,
        audio: Tensor,
        audio_rope: RotaryPhases,
        audio_history_rope: RotaryPhases,
        hist_len: int,
        cap_len: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run all blocks' audio conditioning against static history and caption buffers."""
        hist_k, hist_v, cap_k, cap_v = self._avatar_cond_static_bufs
        audio_tokens = self.a_embed(audio)
        audio_ks, audio_vs, raw_ks = [], [], []
        for i, block in enumerate(self.vidu_blocks):
            audio_tokens, ak, av, raw_k = block(
                block.prepare_audio_conditions,
                audio_tokens,
                cap_k[i].narrow(0, 0, cap_len),
                cap_v[i].narrow(0, 0, cap_len),
                hist_k[i].narrow(0, 0, hist_len),
                hist_v[i].narrow(0, 0, hist_len),
                audio_rope,
                audio_history_rope,
            )
            audio_ks.append(ak)
            audio_vs.append(av)
            raw_ks.append(raw_k)
        return torch.stack(audio_ks), torch.stack(audio_vs), torch.stack(raw_ks)

    def _prepare_reusable_avatar_kv(
        self,
        conditions: Sequence[Conditions],
        raw_histories: Sequence[Sequence[KV]],
        history_rope: RotaryPhases,
        curr_tokens: int,
        *,
        min_capacity: int,
    ) -> tuple[tuple[PreparedAvatarKV, ...], tuple[int, int, int, int, int]]:
        """Assemble per-block static KV buffers once per chunk with in-place history RoPE."""
        first_cond = conditions[0]
        first_hist = raw_histories[0]
        hist_len = sum(kv.key.shape[0] for kv in first_hist)
        ref_len = first_cond.reference.key.shape[0] if first_cond.reference is not None else 0
        prefix_len = ref_len + hist_len
        suffix_len = first_cond.audio.key.shape[0] + first_cond.caption.key.shape[0]
        total = prefix_len + curr_tokens + suffix_len
        ref_t = first_cond.audio.key
        sig = (total, ref_t.shape[1], ref_t.shape[2], prefix_len, curr_tokens)
        cap_needed = max(total, min_capacity)
        cached_bufs = getattr(self, "_avatar_static_kv_bufs", None)
        cached_cap = getattr(self, "_avatar_static_kv_cap", 0)
        cached_shape = getattr(self, "_avatar_static_kv_head_shape", None)
        head_shape = (ref_t.shape[1], ref_t.shape[2], ref_t.dtype)
        if cached_bufs is None or cached_cap < cap_needed or cached_shape != head_shape:
            if self.avatar_graph is not None and cached_bufs is not None:
                self.avatar_graph.clear()
            cached_bufs = tuple(
                (
                    ref_t.new_empty((cap_needed, ref_t.shape[1], ref_t.shape[2])),
                    ref_t.new_empty((cap_needed, ref_t.shape[1], ref_t.shape[2])),
                )
                for _ in self.vidu_blocks
            )
            self._avatar_static_kv_bufs = cached_bufs
            self._avatar_static_kv_cap = cap_needed
            self._avatar_static_kv_head_shape = head_shape
        prepared = tuple(
            block.self_attention.prepare_static_kv_from_raw(
                cond,
                hist,
                history_rope,
                curr_tokens,
                buffers=(buf[0].narrow(0, 0, total), buf[1].narrow(0, 0, total)),
            )
            for block, cond, hist, buf in zip(self.vidu_blocks, conditions, raw_histories, cached_bufs, strict=True)
        )
        return prepared, sig

    def _avatar_step_graphed(
        self,
        *,
        video: Tensor,
        step: int,
        video_rope: RotaryPhases,
        write: bool,
    ) -> tuple[Tensor, list[KV]]:
        prepared_kv = self._active_prepared_kv
        assert prepared_kv is not None
        return self._avatar_step(video, step, prepared_kv, video_rope, write=write)

    def _avatar_step(
        self,
        video: Tensor,
        step: int,
        prepared_kv: Sequence[PreparedAvatarKV],
        video_rope: RotaryPhases,
        *,
        write: bool,
    ) -> tuple[Tensor, list[KV]]:
        video = self.patch_embed(video)
        saved = []
        for block, static_kv in zip(self.vidu_blocks, prepared_kv, strict=True):
            video, kv = block(
                block.forward_avatar,
                video,
                step,
                None,
                None,
                video_rope,
                None,
                prepared_kv=static_kv,
                write=write,
            )
            if write:
                saved.append(kv)
        return self.final_layer(video, step), saved

    def forward(
        self,
        video,
        step: int,
        conditions,
        cache,
        video_rope,
        history_rope,
        *,
        write: bool,
    ):
        video = self.patch_embed(video)
        saved = []
        for i, (block, condition) in enumerate(zip(self.vidu_blocks, conditions)):
            video, kv = block(
                block.forward_avatar,
                video,
                step,
                condition,
                [part.video[i] for part in cache],
                video_rope,
                history_rope,
            )
            if write:
                saved.append(kv)
        return self.final_layer(video, step), saved

    def editing_step(self, video, source, step, pos, cache, *, cache_sink, write, source_kv=None):
        """Run one denoising step; *source_kv* holds each block's source keys and values once known."""
        video = self.patch_embed(split_sequence(video, self.cp_group))
        if source_kv is None:
            source = self.patch_embed(split_sequence(source, self.cp_group))
        saved, saved_source = [], []
        for i, block in enumerate(self.vidu_blocks):
            conditions, history = (
                self.static_conditions[i],
                [part[i] for part in cache],
            )
            video, source, video_kv, block_source_kv = block(
                block.forward_editing,
                video,
                source,
                step,
                conditions,
                history,
                pos,
                cache_sink=cache_sink,
                source_kv=None if source_kv is None else source_kv[i],
            )
            if write:
                saved.append(video_kv)
            saved_source.append(block_source_kv)
        video = gather_sequence(video, sequence_counts(pos.video.cos.shape[0], self.cp_group), self.cp_group)
        return self.final_layer(video, step).float(), saved, saved_source

    def editing_denoise(self, video, source, pos, cache, *, cache_sink):
        """Denoise one chunk.

        The clean source runs through the blocks without seeing the step, so
        the chunk's first step computes its keys and values and the later
        steps reuse them.
        """
        source_kv = None
        for step in range(len(self.timesteps) - 1, 0, -1):
            s, t = self.timesteps[step - 1], self.timesteps[step]
            velocity, current, source_kv = self.editing_step(
                video.to(self.dtype),
                source,
                step,
                pos,
                cache,
                cache_sink=cache_sink,
                write=step == 1,
                source_kv=source_kv,
            )
            video = video + velocity * (s - t)
        return video, current

    def _prepare_reusable_editing_kv(
        self,
        cache: Sequence[Sequence[KV]],
        pos: EditingPositions,
        curr_tokens: int,
        *,
        min_capacity: int,
    ) -> tuple[tuple[PreparedEditingKV, ...], tuple[int, int, int, int, int]]:
        """Assemble per-block static KV buffers once per chunk with in-place history RoPE."""
        first_cond = self.static_conditions[0]
        ref_len = int(first_cond.reference.key.shape[0])
        cap_len = int(first_cond.caption.key.shape[0])
        hist_len = sum(int(part[0].key.shape[0]) for part in cache)
        target_start = hist_len + ref_len + cap_len
        total = target_start + 2 * curr_tokens
        ref_t = first_cond.caption.key
        sig = (total, int(ref_t.shape[1]), int(ref_t.shape[2]), target_start, curr_tokens)
        cap_needed = max(total, min_capacity)
        cached_bufs = getattr(self, "_editing_static_kv_bufs", None)
        cached_cap = getattr(self, "_editing_static_kv_cap", 0)
        cached_shape = getattr(self, "_editing_static_kv_head_shape", None)
        head_shape = (ref_t.shape[1], ref_t.shape[2], ref_t.dtype)
        if cached_bufs is None or cached_cap < cap_needed or cached_shape != head_shape:
            if self.editing_graph is not None and cached_bufs is not None:
                self.editing_graph.clear()
                if type(self.editing_graph) is current_omni_platform.get_graphed_forward_cls():
                    self.enable_editing_graph()
            cached_bufs = tuple(
                (
                    ref_t.new_empty((cap_needed, ref_t.shape[1], ref_t.shape[2])),
                    ref_t.new_empty((cap_needed, ref_t.shape[1], ref_t.shape[2])),
                )
                for _ in self.vidu_blocks
            )
            self._editing_static_kv_bufs = cached_bufs
            self._editing_static_kv_cap = cap_needed
            self._editing_static_kv_head_shape = head_shape
        prepared = tuple(
            block.self_attention.prepare_editing_static_kv(
                self.static_conditions[i],
                [part[i] for part in cache],
                pos,
                curr_tokens,
                buffers=(buf[0].narrow(0, 0, total), buf[1].narrow(0, 0, total)),
            )
            for i, (block, buf) in enumerate(zip(self.vidu_blocks, cached_bufs, strict=True))
        )
        return prepared, sig

    def _editing_step_graphed(
        self,
        *,
        video: Tensor,
        source: Tensor | None,
        step: int,
        video_rope: RotaryPhases,
        source_segment: RotaryPhases | None,
        cache_sink: bool,
        write: bool,
    ) -> tuple[Tensor, list[KV]]:
        prepared_kv = self._active_editing_prepared_kv
        assert prepared_kv is not None
        return self._editing_step_prepared(
            video,
            source,
            step,
            prepared_kv,
            video_rope,
            source_segment,
            cache_sink=cache_sink,
            write=write,
        )

    def _editing_step_prepared(
        self,
        video: Tensor,
        source: Tensor | None,
        step: int,
        prepared_kv: Sequence[PreparedEditingKV],
        video_rope: RotaryPhases,
        source_segment: RotaryPhases | None,
        *,
        cache_sink: bool,
        write: bool,
    ) -> tuple[Tensor, list[KV]]:
        """Run one Editing denoising step against pre-allocated per-block static KV slots."""
        video = self.patch_embed(split_sequence(video, self.cp_group))
        if source is not None:
            source = self.patch_embed(split_sequence(source, self.cp_group))
        saved: list[KV] = []
        for block, static_kv in zip(self.vidu_blocks, prepared_kv, strict=True):
            video, source, video_kv, _ = block(
                block.forward_editing,
                video,
                source,
                step,
                None,
                None,
                None,
                cache_sink=cache_sink,
                prepared_kv=static_kv,
                video_rope=video_rope,
                source_segment=source_segment,
                write=write,
            )
            if write:
                saved.append(video_kv)
        video = gather_sequence(video, sequence_counts(video_rope.cos.shape[0], self.cp_group), self.cp_group)
        return self.final_layer(video, step).float(), saved

    def _editing_denoise_prepared(
        self,
        video: Tensor,
        source: Tensor,
        pos: EditingPositions,
        prepared_kv: tuple[PreparedEditingKV, ...],
        kv_sig: tuple[int, int, int, int, int],
        *,
        cache_sink: bool,
        use_graph: bool,
    ) -> tuple[Tensor, list[KV]]:
        """Denoise one Editing chunk using static KV slots and optional CUDA-graph replay.

        The first step populates each block's static source KV slot in place; later steps
        skip the source branch and read those exact source slots directly with zero copies.
        """
        first_step = len(self.timesteps) - 1
        current: list[KV] = []
        self._active_editing_prepared_kv = prepared_kv if use_graph else None
        try:
            for step in range(first_step, 0, -1):
                s, t = self.timesteps[step - 1], self.timesteps[step]
                compute_source = step == first_step
                write = step == 1
                step_source = source if compute_source else None
                step_source_seg = pos.source_segment if compute_source else None
                if use_graph and self.editing_graph is not None:
                    velocity, current = self.editing_graph(
                        video=video.to(self.dtype),
                        source=step_source,
                        step=step,
                        video_rope=pos.video,
                        source_segment=step_source_seg,
                        cache_sink=cache_sink,
                        write=write,
                        variant=kv_sig,
                        keep_alive=(prepared_kv,),
                    )
                else:
                    velocity, current = self._editing_step_prepared(
                        video.to(self.dtype),
                        step_source,
                        step,
                        prepared_kv,
                        pos.video,
                        step_source_seg,
                        cache_sink=cache_sink,
                        write=write,
                    )
                video = video + velocity * (s - t)
        finally:
            self._active_editing_prepared_kv = None
        return video, current

    def reset(self) -> None:
        self.cache: tuple[ChunkKV, ...] = ()
        self.editing_cache: tuple[list[KV], ...] = ()
        self.static_conditions: tuple[EditingConditions, ...] = ()
        self.chunk_index = 0
        self.grid = self.prompt = self.generator = None
        self.caption_kv: tuple[KV, ...] = ()
        self._avatar_cond_cap_ref = None
        self._active_prepared_kv = None
        self._active_editing_prepared_kv = None

    def prepare_caption(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        prefill: bool,
    ) -> Tensor:
        prompt, mask = request.prompt, request.prompt_mask
        if prompt is None:
            if not prefill and mask is None:
                return self.prompt
            raise ValueError("Mini requires a prompt on prefill and whenever a mask is supplied")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(f"Mini prompt must have shape [1,T,{text_dim}] or [T,{text_dim}]")
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not 0 < len(prompt) <= len(self.c_embed.y_embedding):
            raise ValueError("Prompt length is outside the checkpoint's caption capacity")
        return prompt.to(self.device, self.dtype, copy=True)

    def prepare_audio(self, request: ViduS3AvatarBackboneRequest, chunk: int) -> tuple[Tensor, Tensor]:
        features = []
        for value, channels in (
            (request.audio_ref, self.dac_channels),
            (request.speech_cond, self.speech_channels),
        ):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(f"Mini requires aligned DAC and Wav2Vec features shaped [1,{channels},T]")
            features.append(value[0].T)
        dac, speech = features
        if len(dac) != len(speech):
            raise ValueError("DAC and Wav2Vec must be aligned to the same token grid")
        count = HEAD_AUDIO if chunk == 0 else BODY_AUDIO
        if len(dac) != count:
            start = 0 if chunk == 0 else HEAD_AUDIO + (chunk - 1) * BODY_AUDIO
            if (len(dac) - HEAD_AUDIO) % BODY_AUDIO or len(dac) < start + count:
                raise ValueError(f"Chunk {chunk} needs {count} audio tokens or an aligned 8+25N timeline")
            dac, speech = dac[start : start + count], speech[start : start + count]
        dac = dac.to(self.device, self.dtype)
        return dac, torch.cat((dac, speech.to(self.device, self.dtype)), dim=-1)


class KV(NamedTuple):
    key: Tensor
    value: Tensor


class ChunkKV(NamedTuple):
    video: list[KV]
    audio: list[KV]


class Conditions(NamedTuple):
    reference: KV | None
    audio: KV
    caption: KV


class PreparedAvatarKV(NamedTuple):
    key: Tensor
    value: Tensor
    current_start: int
    current_len: int


class PreparedEditingKV(NamedTuple):
    key: Tensor
    value: Tensor
    target_start: int
    source_start: int
    current_len: int


class EditingConditions(NamedTuple):
    reference: KV
    caption: KV


class EditingPositions(NamedTuple):
    video: RotaryPhases
    window_video: RotaryPhases
    source_segment: RotaryPhases
    sink_chunks: int


def history_parts(history: list[KV], pos: EditingPositions) -> tuple[list[Tensor], list[Tensor]]:
    keys = [kv.key for kv in history[: pos.sink_chunks]]
    values = [kv.value for kv in history[: pos.sink_chunks]]
    window = history[pos.sink_chunks :]
    if window:
        keys.append(apply_rotary(torch.cat([kv.key for kv in window]), pos.window_video))
        values.append(torch.cat([kv.value for kv in window]))
    return keys, values


class DenseAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        avatar: bool,
        last: bool,
        quantized: bool,
        dtype: torch.dtype,
        cp_group=None,
        reference_embeddings: int = 0,
        projections: ViduProjections = ViduProjections(),
    ):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.cp_group = cp_group
        self.local_heads = heads // (dist.get_world_size(cp_group) if cp_group is not None else 1)
        self.head_start = self.local_heads * (dist.get_rank(cp_group) if cp_group is not None else 0)
        self._attention = build_vidu_attention(self.local_heads, self.head_dim, role="vidu_s3.backbone")
        linear = Int8Linear if quantized else nn.Linear
        self.x_qkv = projections.linear("x_qkv", linear, hidden, 3 * hidden, dtype=dtype)
        if avatar:
            self.a_qkv = projections.linear("a_qkv", linear, hidden, 3 * hidden, dtype=dtype)
        self.c_qkv = projections.linear("c_qkv", nn.Linear, hidden, 3 * hidden, dtype=dtype)
        self.q_layernorm, self.k_layernorm = (
            RMSNorm(self.head_dim, dtype=dtype),
            RMSNorm(self.head_dim, dtype=dtype),
        )
        if avatar:
            self.a_q_layernorm, self.a_k_layernorm = (
                RMSNorm(self.head_dim, dtype=dtype),
                RMSNorm(self.head_dim, dtype=dtype),
            )
        self.c_q_layernorm, self.c_k_layernorm = (
            RMSNorm(self.head_dim, dtype=dtype),
            RMSNorm(self.head_dim, dtype=dtype),
        )
        self.x_proj = projections.linear("x_proj", linear, hidden, hidden, dtype=dtype)
        if avatar:
            self.a_proj = projections.linear("a_proj", linear, hidden, hidden, dtype=dtype)
        self.c_proj = None if last else projections.linear("c_proj", nn.Linear, hidden, hidden, dtype=dtype)
        self.r_embed = nn.Embedding(reference_embeddings, self.head_dim, dtype=dtype) if reference_embeddings else None

    def prepare_conditions(
        self,
        caption,
        audio,
        reference,
        history,
        audio_rope,
        history_rope,
        ref_rope,
        reference_ids,
        caption_counts,
        caption_kv: KV | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        caption_out = None
        if caption_kv is not None:
            ck, cv = caption_kv
        else:
            cqkv = sequence_to_heads(self.c_qkv(caption).unflatten(-1, shape), caption_counts, self.cp_group)
            cq, ck, cv = cqkv.unbind(-2)
            cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
            if self.c_proj is not None:
                out = self._attention(cq[None], ck[None], cv[None])[0]
                caption_out = self.c_proj(heads_to_sequence(out, caption_counts, self.cp_group).flatten(1))

        band = slice(self.head_start, self.head_start + self.local_heads)
        aqkv = self.a_qkv(audio).unflatten(-1, shape)[:, band]
        aq, ak, av = aqkv.unbind(-2)
        ak, av = self.a_k_layernorm(ak), av.contiguous()
        raw_audio = KV(ak, av)
        aq = apply_rotary(aq, audio_rope, norm_weight=self.a_q_layernorm.weight, apply_norm=True)
        ak = apply_rotary(ak, audio_rope)
        audio_kv = KV(ak, av)
        keys, values = [ak, ck], [av, cv]
        if history:
            hk, hv = (torch.cat(parts) for parts in zip(*history))
            keys.insert(0, apply_rotary(hk, history_rope))
            values.insert(0, hv)
        out = self._attention(aq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        audio_out = self.a_proj(gather_heads(out, self.cp_group).flatten(1))

        reference_out, ref_kv = None, None
        if reference is not None:
            ref_counts = sequence_counts(ref_rope.cos.shape[0], self.cp_group)
            rqkv = sequence_to_heads(self.x_qkv(reference).unflatten(-1, shape), ref_counts, self.cp_group)
            rq, rk, rv = rqkv.unbind(-2)
            rq = apply_rotary(rq, ref_rope, norm_weight=self.q_layernorm.weight, apply_norm=True)
            rk = apply_rotary(rk, ref_rope, norm_weight=self.k_layernorm.weight, apply_norm=True)
            rv = rv.contiguous()
            if self.r_embed is not None:
                identity = self.r_embed(reference_ids).unsqueeze(1)
                rq, rk = rq + identity, rk + identity
            ref_kv = KV(rk, rv)
            out = self._attention(rq[None], rk[None], rv[None])[0]
            reference_out = self.x_proj(heads_to_sequence(out, ref_counts, self.cp_group).flatten(1))
        return (
            caption_out,
            audio_out,
            reference_out,
            Conditions(ref_kv, audio_kv, KV(ck, cv)),
            raw_audio,
        )

    def prepare_audio_conditions(
        self,
        audio: Tensor,
        ck: Tensor,
        cv: Tensor,
        hk: Tensor,
        hv: Tensor,
        audio_rope: RotaryPhases,
        history_rope: RotaryPhases,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute replicated audio attention and KV against static caption and history tensors."""
        shape = (self.heads, 3, self.head_dim)
        band = slice(self.head_start, self.head_start + self.local_heads)
        aqkv = self.a_qkv(audio).unflatten(-1, shape)[:, band]
        aq, ak, av = aqkv.unbind(-2)
        ak_raw, av = self.a_k_layernorm(ak), av.contiguous()
        aq = apply_rotary(aq, audio_rope, norm_weight=self.a_q_layernorm.weight, apply_norm=True)
        ak = apply_rotary(ak_raw, audio_rope)
        if hk.shape[0] > 0:
            keys = torch.cat((apply_rotary(hk, history_rope), ak, ck))
            values = torch.cat((hv, av, cv))
        else:
            keys = torch.cat((ak, ck))
            values = torch.cat((av, cv))
        out = self._attention(aq[None], keys[None], values[None])[0]
        audio_out = self.a_proj(gather_heads(out, self.cp_group).flatten(1))
        return audio_out, ak, av, ak_raw

    def prepare_static_kv_from_raw(
        self,
        conditions: Conditions,
        raw_history: Sequence[KV],
        history_rope: RotaryPhases,
        current_len: int,
        *,
        buffers: tuple[Tensor, Tensor],
    ) -> PreparedAvatarKV:
        """Assemble static KV into pre-allocated buffers with in-place history RoPE and bias."""
        key_buf, val_buf = buffers
        pos = 0
        if conditions.reference is not None:
            n = conditions.reference.key.shape[0]
            key_buf.narrow(0, pos, n).copy_(conditions.reference.key)
            val_buf.narrow(0, pos, n).copy_(conditions.reference.value)
            pos += n
        hist_start = pos
        for kv in raw_history:
            n = kv.key.shape[0]
            key_buf.narrow(0, pos, n).copy_(kv.key)
            val_buf.narrow(0, pos, n).copy_(kv.value)
            pos += n
        hist_len = pos - hist_start
        if hist_len:
            hist_k = key_buf.narrow(0, hist_start, hist_len)
            bias = None if self.r_embed is None else self.r_embed.weight[0]
            apply_rotary(hist_k, history_rope, out=hist_k, add_bias=bias)
        prefix_len = pos
        pos += current_len
        for sk, sv in (
            (conditions.audio.key, conditions.audio.value),
            (conditions.caption.key, conditions.caption.value),
        ):
            n = sk.shape[0]
            key_buf.narrow(0, pos, n).copy_(sk)
            val_buf.narrow(0, pos, n).copy_(sv)
            pos += n
        return PreparedAvatarKV(key_buf, val_buf, prefix_len, current_len)

    def forward(
        self,
        video,
        conditions: Conditions | None,
        history: list[KV] | None,
        video_rope,
        history_rope,
        *,
        prepared_kv: PreparedAvatarKV | None = None,
        write: bool = True,
    ):
        counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        qkv = self.x_qkv(video).unflatten(-1, (self.heads, 3, self.head_dim))
        q, k, v = sequence_to_heads(qkv, counts, self.cp_group).unbind(-2)
        identity = None if self.r_embed is None else self.r_embed.weight[0]
        if prepared_kv is not None:
            k_slot = prepared_kv.key.narrow(0, prepared_kv.current_start, prepared_kv.current_len)
            v_slot = prepared_kv.value.narrow(0, prepared_kv.current_start, prepared_kv.current_len)
            q = apply_rotary(
                q,
                video_rope,
                norm_weight=self.q_layernorm.weight,
                apply_norm=True,
                add_bias=identity,
            )
            k_norm = self.k_layernorm(k)
            apply_rotary(k_norm, video_rope, add_bias=identity, out=k_slot)
            if write:
                v_cont = v.contiguous()
                v_slot.copy_(v_cont)
                current: KV | None = KV(k_norm, v_cont)
            else:
                v_slot.copy_(v)
                current = None
            out = self._attention(q[None], prepared_kv.key[None], prepared_kv.value[None])[0]
            return self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1)), current
        k, v = self.k_layernorm(k), v.contiguous()
        current = KV(k, v)
        q = apply_rotary(
            q,
            video_rope,
            norm_weight=self.q_layernorm.weight,
            apply_norm=True,
            add_bias=identity,
        )
        k = apply_rotary(k, video_rope, add_bias=identity)
        keys, values = [], []
        assert conditions is not None
        if conditions.reference is not None:
            keys.append(conditions.reference.key)
            values.append(conditions.reference.value)
        if history:
            hk, hv = (torch.cat(parts) for parts in zip(*history))
            hk = apply_rotary(hk, history_rope, add_bias=identity)
            keys.append(hk)
            values.append(hv)
        keys.extend((k, conditions.audio.key, conditions.caption.key))
        values.extend((v, conditions.audio.value, conditions.caption.value))
        out = self._attention(q[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        return self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1)), current

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        shape = (self.heads, 3, self.head_dim)
        rq, rk, rv = self.x_qkv(reference).unflatten(-1, shape).unbind(-2)
        rq = apply_rotary(rq, reference_rope, norm_weight=self.q_layernorm.weight, apply_norm=True)
        rk = apply_rotary(rk, reference_rope, norm_weight=self.k_layernorm.weight, apply_norm=True)
        rq = apply_rotary(rq, reference_segment, low_precision=True)
        rk = apply_rotary(rk, reference_segment, low_precision=True)
        rv = rv.contiguous()
        cq, ck, cv = self.c_qkv(caption).unflatten(-1, shape).unbind(-2)
        cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
        out = self._attention(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None])[0].flatten(1)
        reference_out = self.x_proj(out)
        caption_out = None
        if self.c_proj is not None:
            out = self._attention(cq[None], ck[None], cv[None])[0].flatten(1)
            caption_out = self.c_proj(out)
        # Static prefill runs replicated full-head attention; only the cache is sharded.
        band = slice(self.head_start, self.head_start + self.local_heads)
        return (
            reference_out,
            caption_out,
            EditingConditions(
                KV(rk[:, band].contiguous(), rv[:, band].contiguous()),
                KV(ck[:, band].contiguous(), cv[:, band].contiguous()),
            ),
        )

    def prepare_editing_static_kv(
        self,
        conditions: EditingConditions,
        history: Sequence[KV],
        pos: EditingPositions,
        current_len: int,
        *,
        buffers: tuple[Tensor, Tensor],
    ) -> PreparedEditingKV:
        """Assemble static KV into pre-allocated buffers for Editing decode.

        Layout matches dynamic ``forward_editing`` exactly:
        ``[sink_history, rotated_window_history, reference, caption, target_slot, source_slot]``.
        """
        key_buf, val_buf = buffers
        cursor = 0
        for kv in history[: pos.sink_chunks]:
            n = kv.key.shape[0]
            key_buf.narrow(0, cursor, n).copy_(kv.key)
            val_buf.narrow(0, cursor, n).copy_(kv.value)
            cursor += n
        window_start = cursor
        for kv in history[pos.sink_chunks :]:
            n = kv.key.shape[0]
            key_buf.narrow(0, cursor, n).copy_(kv.key)
            val_buf.narrow(0, cursor, n).copy_(kv.value)
            cursor += n
        window_len = cursor - window_start
        if window_len:
            win_k = key_buf.narrow(0, window_start, window_len)
            apply_rotary(win_k, pos.window_video, out=win_k)
        for sk, sv in (
            (conditions.reference.key, conditions.reference.value),
            (conditions.caption.key, conditions.caption.value),
        ):
            n = sk.shape[0]
            key_buf.narrow(0, cursor, n).copy_(sk)
            val_buf.narrow(0, cursor, n).copy_(sv)
            cursor += n
        target_start = cursor
        source_start = target_start + current_len
        return PreparedEditingKV(key_buf, val_buf, target_start, source_start, current_len)

    def forward_editing(
        self,
        target,
        source,
        conditions: EditingConditions | None,
        history: list[KV] | None,
        pos: EditingPositions | None,
        *,
        cache_sink: bool,
        source_kv: KV | None = None,
        prepared_kv: PreparedEditingKV | None = None,
        video_rope: RotaryPhases | None = None,
        source_segment: RotaryPhases | None = None,
        write: bool = True,
    ):
        """Attend the noisy chunk to its context and, unless *source_kv* is given, the source to itself.

        The source stream never sees the denoising step, so the caller passes the
        keys and values of the chunk's first step to the later ones; *source* is
        then unused and no source output is returned. When *prepared_kv* is given,
        both target and source write directly into pre-allocated static slots and
        subsequent steps reuse the populated source slot in place.
        """
        shape = (self.heads, 3, self.head_dim)
        if prepared_kv is not None:
            v_rope = video_rope if video_rope is not None else (pos.video if pos is not None else None)
            assert v_rope is not None
            counts = sequence_counts(v_rope.cos.shape[0], self.cp_group)
            xqkv = sequence_to_heads(self.x_qkv(target).unflatten(-1, shape), counts, self.cp_group)
            xq, xk, xv = xqkv.unbind(-2)
            xk_raw = self.k_layernorm(xk)
            xq = apply_rotary(xq, v_rope, norm_weight=self.q_layernorm.weight, apply_norm=True)
            target_k_slot = prepared_kv.key.narrow(0, prepared_kv.target_start, prepared_kv.current_len)
            target_v_slot = prepared_kv.value.narrow(0, prepared_kv.target_start, prepared_kv.current_len)
            apply_rotary(xk_raw, v_rope, out=target_k_slot)
            if write:
                xv_cont = xv.contiguous()
                target_v_slot.copy_(xv_cont)
                current_video: KV | None = KV(target_k_slot.clone(), xv_cont) if cache_sink else KV(xk_raw, xv_cont)
            else:
                target_v_slot.copy_(xv)
                current_video = None

            source_out = None
            if source is not None:
                s_seg = source_segment
                if s_seg is None and pos is not None:
                    s_seg = pos.source_segment
                assert s_seg is not None
                source_k_slot = prepared_kv.key.narrow(0, prepared_kv.source_start, prepared_kv.current_len)
                source_v_slot = prepared_kv.value.narrow(0, prepared_kv.source_start, prepared_kv.current_len)
                nqkv = sequence_to_heads(self.x_qkv(source).unflatten(-1, shape), counts, self.cp_group)
                nq, nk, nv = nqkv.unbind(-2)
                nq = apply_rotary(nq, v_rope, norm_weight=self.q_layernorm.weight, apply_norm=True)
                nq = apply_rotary(nq, s_seg, low_precision=True)
                apply_rotary(nk, v_rope, norm_weight=self.k_layernorm.weight, apply_norm=True, out=source_k_slot)
                apply_rotary(source_k_slot, s_seg, low_precision=True, out=source_k_slot)
                source_v_slot.copy_(nv)
                out_src = self._attention(nq[None], source_k_slot[None], source_v_slot[None])[0]
                source_out = self.x_proj(heads_to_sequence(out_src, counts, self.cp_group).flatten(1))

            out = self._attention(xq[None], prepared_kv.key[None], prepared_kv.value[None])[0]
            target_out = self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1))
            return target_out, source_out, current_video, None

        assert pos is not None and conditions is not None and history is not None
        counts = sequence_counts(pos.video.cos.shape[0], self.cp_group)
        xqkv = sequence_to_heads(self.x_qkv(target).unflatten(-1, shape), counts, self.cp_group)
        xq, xk, xv = xqkv.unbind(-2)
        xk, xv = self.k_layernorm(xk), xv.contiguous()
        raw_video = KV(xk, xv)
        xq = apply_rotary(xq, pos.video, norm_weight=self.q_layernorm.weight, apply_norm=True)
        xk = apply_rotary(xk, pos.video)

        if source_kv is None:
            nqkv = sequence_to_heads(self.x_qkv(source).unflatten(-1, shape), counts, self.cp_group)
            nq, nk, nv = nqkv.unbind(-2)
            nq = apply_rotary(nq, pos.video, norm_weight=self.q_layernorm.weight, apply_norm=True)
            nk = apply_rotary(nk, pos.video, norm_weight=self.k_layernorm.weight, apply_norm=True)
            # R1 uses a full-head segment rotation in the activation dtype.
            nq = apply_rotary(nq, pos.source_segment, low_precision=True)
            nk = apply_rotary(nk, pos.source_segment, low_precision=True)
            nv = nv.contiguous()
        else:
            nk, nv = source_kv

        keys, values = history_parts(history, pos)
        keys.extend((conditions.reference.key, conditions.caption.key, xk, nk))
        values.extend((conditions.reference.value, conditions.caption.value, xv, nv))
        out = self._attention(xq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        target_out = self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1))
        source_out = None
        if source_kv is None:
            out = self._attention(nq[None], nk[None], nv[None])[0]
            source_out = self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1))
        # Sink positions stay fixed; rolling keys are re-rotated after eviction.
        current_video = KV(xk, xv) if cache_sink else raw_video
        return target_out, source_out, current_video, KV(nk, nv)


class DenseBlock(ViduS3BackboneBlock):
    def __init__(
        self,
        hidden: int,
        heads: int,
        ffn: int,
        *,
        avatar: bool,
        last: bool,
        quantized: bool,
        dtype: torch.dtype,
        cp_group=None,
        tp_group=None,
        reference_embeddings: int = 0,
        projections: ViduProjections = ViduProjections(),
    ):
        super().__init__()
        self.avatar = avatar
        self.self_attention = DenseAttention(
            hidden,
            heads,
            avatar=avatar,
            last=last,
            quantized=quantized,
            dtype=dtype,
            cp_group=cp_group,
            reference_embeddings=reference_embeddings,
            projections=projections.child("self_attention"),
        )
        self.x_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.a_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype) if avatar else None
        self.c_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.x_mlp = GatedMLP(
            hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group, projections=projections.child("x_mlp")
        )
        if avatar:
            self.a_mlp = GatedMLP(
                hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group, projections=projections.child("a_mlp")
            )
        self.c_mlp = (
            None
            if last
            else GatedMLP(
                hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group, projections=projections.child("c_mlp")
            )
        )
        self.norm = RMSNorm(hidden, affine=False)

    def prepare_conditions(
        self,
        caption,
        audio,
        reference,
        history,
        audio_rope,
        history_rope,
        ref_rope,
        reference_ids,
        caption_counts,
        caption_kv: KV | None = None,
    ):
        """Advance the caption, audio and reference streams by one block.

        With *caption_kv*, this block's caption keys and values from an earlier
        chunk with the same prompt, the caption stream is not recomputed and
        ``caption`` is returned as it came.
        """
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        reference_input = None
        if reference is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            reference_input = self.norm(reference) * rs
        cx, ax, rx, conditions, raw_audio = self.self_attention.prepare_conditions(
            None if caption_kv is not None else self.norm(caption) * cs,
            self.norm(audio) * audio_attn_scale,
            reference_input,
            history,
            audio_rope,
            history_rope,
            ref_rope,
            reference_ids,
            caption_counts,
            caption_kv=caption_kv,
        )
        if self.c_mlp is not None and caption_kv is None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        audio = audio + self.norm(ax) * ag
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams)) * amg
        if reference is not None:
            reference = reference + self.norm(rx) * rg
            reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        return caption, audio, reference, conditions, raw_audio

    def prepare_audio_conditions(
        self,
        audio: Tensor,
        ck: Tensor,
        cv: Tensor,
        hk: Tensor,
        hv: Tensor,
        audio_rope: RotaryPhases,
        history_rope: RotaryPhases,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Advance the replicated audio stream by one block against static caption and history KV."""
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        ax, ak, av, raw_k = self.self_attention.prepare_audio_conditions(
            self.norm(audio) * audio_attn_scale,
            ck,
            cv,
            hk,
            hv,
            audio_rope,
            history_rope,
        )
        audio = audio + self.norm(ax) * ag
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams)) * amg
        return audio, ak, av, raw_k

    def forward_avatar(
        self,
        video,
        step: int,
        conditions,
        history,
        video_rope,
        history_rope,
        *,
        prepared_kv: PreparedAvatarKV | None = None,
        write: bool = True,
    ):
        scale, gate, mlp_scale, mlp_gate = self.x_modulation[step].unbind(0)
        attended, kv = self.self_attention(
            self.norm(video) * scale,
            conditions,
            history,
            video_rope,
            history_rope,
            prepared_kv=prepared_kv,
            write=write,
        )
        video = video + self.norm(attended) * gate
        video = video + self.norm(self.x_mlp(self.norm(video) * mlp_scale)) * mlp_gate
        return video, kv

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm(reference) * rs,
            self.norm(caption) * cs,
            reference_rope,
            reference_segment,
        )
        reference = reference + self.norm(rx) * rg
        reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        if self.c_mlp is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return reference, caption, conditions

    def forward_editing(
        self,
        target,
        source,
        step: int,
        conditions,
        history,
        pos,
        *,
        cache_sink: bool,
        source_kv: KV | None = None,
        prepared_kv: PreparedEditingKV | None = None,
        video_rope: RotaryPhases | None = None,
        source_segment: RotaryPhases | None = None,
        write: bool = True,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        if source_kv is not None or (prepared_kv is not None and source is None):
            vx, _, video_kv, _ = self.self_attention.forward_editing(
                self.norm(target) * xs,
                None,
                conditions,
                history,
                pos,
                cache_sink=cache_sink,
                source_kv=source_kv,
                prepared_kv=prepared_kv,
                video_rope=video_rope,
                source_segment=source_segment,
                write=write,
            )
            target = target + self.norm(vx) * xg
            target = target + self.norm(self.x_mlp(self.norm(target) * xms)) * xmg
            return target, None, video_kv, source_kv
        ns, ng, nms, nmg = self.x_modulation[0].unbind(0)
        vx, nx, video_kv, source_kv = self.self_attention.forward_editing(
            self.norm(target) * xs,
            self.norm(source) * ns,
            conditions,
            history,
            pos,
            cache_sink=cache_sink,
            prepared_kv=prepared_kv,
            video_rope=video_rope,
            source_segment=source_segment,
            write=write,
        )
        target = target + self.norm(vx) * xg
        source = source + self.norm(nx) * ng
        target_in, source_in = self.norm(target) * xms, self.norm(source) * nms
        target_out, source_out = self.x_mlp(torch.cat((target_in, source_in))).split((len(target), len(source)))
        target = target + self.norm(target_out) * xmg
        source = source + self.norm(source_out) * nmg
        return target, source, video_kv, source_kv
