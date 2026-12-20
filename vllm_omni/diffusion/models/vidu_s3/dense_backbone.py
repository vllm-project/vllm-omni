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

from .kernels.rope import RotaryPhases, apply_rotary, temporal_rotary, video_rotary
from .layers import (
    AdaLN,
    CaptionEmbedding,
    GatedMLP,
    Int8Linear,
    RMSNorm,
    TimestepEmbedding,
    ViduS3BackboneBlock,
    move_adaln_to_device,
    vidu_attention,
)
from .utils import (
    ViduS3AvatarBackboneRequest,
    ViduS3EditingBackboneRequest,
    ascend_fast_mode,
    gather_sequence,
    heads_to_sequence,
    resolve_gpu_device,
    sequence_counts,
    sequence_to_heads,
    split_sequence,
)
from .weights import load_weights, resolve_checkpoint

HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3


class ViduS3DenseBackbone(nn.Module):
    """S2 Mini Avatar and Editing. Checkpoint dimensions and stream options stay separate."""

    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
        reuse_avatar_history: bool = False,
        reuse_avatar_caption: bool = False,
        pack_avatar_history: bool = False,
        reuse_avatar_sink_context: bool = False,
        tiled_avatar_rope: bool = False,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        gemm_backend = self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(f"Mini gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}")
        self.task, self.gemm_backend = task, gemm_backend
        self.reuse_avatar_history = reuse_avatar_history and avatar
        self.reuse_avatar_caption = reuse_avatar_caption and avatar
        self.pack_avatar_history = pack_avatar_history and avatar
        self.reuse_avatar_sink_context = reuse_avatar_sink_context and avatar and cp_group is None
        self.device = resolve_gpu_device(device)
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
        sink_frame_num = (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        kv_cache_max_frames = (19 if avatar else 7) if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = BODY_FRAMES if avatar else 1
        if (
            not 1 <= sink_frame_num <= kv_cache_max_frames
            or (not avatar and sink_frame_num == kv_cache_max_frames)
            or (sink_frame_num - 1) % chunk_frames
            or (kv_cache_max_frames - sink_frame_num) % chunk_frames
        ):
            raise ValueError("KV cache must retain the head plus whole chunks")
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
                    quantized=gemm_backend == "int8",
                    dtype=self.dtype,
                    cp_group=cp_group,
                    tp_group=tp_group,
                    reference_embeddings=reference_embeddings,
                    tiled_avatar_rope=tiled_avatar_rope and avatar,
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
        load_weights(self, self.path, unused_checkpoint_keys=unused_checkpoint_keys)
        precompute_device = self.device if ascend_fast_mode(self.device) else torch.device("cpu")
        if precompute_device.type == "npu":
            move_adaln_to_device(self.device, self.timestep_embed, (*self.vidu_blocks, self.final_layer))
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(torch.tensor([time], dtype=self.dtype, device=precompute_device))
                for time in self.timesteps
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.to(self.device, non_blocking=precompute_device.type == "npu").eval().requires_grad_(False)
        self.reset()

    @torch.inference_mode()
    def infer(
        self, request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest, *,
        prepared_caption: PreparedAvatarCaption | None = None,
    ) -> Tensor:
        with torch.autocast(self.device.type, enabled=False):
            return self._infer_impl(request, prepared_caption=prepared_caption)

    def _infer_impl(
        self, request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest, *,
        prepared_caption: PreparedAvatarCaption | None = None,
    ) -> Tensor:
        if self.task == "editing":
            return self.infer_editing(request)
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

        caption = self.prepare_caption(request, prefill) if prepared_caption is None else prepared_caption.tokens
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
        history_frames = sum(len(part.video[0].key) for part in cache) // (height * width)
        history_audio = sum(len(part.audio[0].key) for part in cache)
        history_rope, video_rope, audio_rope, audio_history_rope = self.avatar_positions(
            frames, height, width, head_dim, history_frames, len(dac), history_audio,
        )

        caption_counts = sequence_counts(len(caption), self.cp_group)
        reuse_caption = prepared_caption is not None or (
            self.reuse_avatar_caption and not prefill and request.prompt is None
        )
        caption_kv = self.caption_kv if prepared_caption is None else prepared_caption.layers
        caption_tokens = None if reuse_caption else self.c_embed(split_sequence(caption, self.cp_group))
        audio_tokens = self.a_embed(split_sequence(audio, self.cp_group))
        reference_tokens = self.patch_embed(split_sequence(torch.cat(refs), self.cp_group)) if refs else None
        stable_sink = self.reuse_avatar_sink_context and self.window_chunks == 0 and len(cache) == self.sink_chunks
        if stable_sink and self.stable_audio_history is None:
            self.stable_audio_history = [
                block.self_attention.prepare_audio_history([part.audio[i] for part in cache], audio_history_rope)
                for i, block in enumerate(self.vidu_blocks)
            ]
        conditions, new_audio = [], []
        for i, block in enumerate(self.vidu_blocks):
            caption_tokens, audio_tokens, reference_tokens, condition, raw_audio = block(
                block.prepare_conditions,
                caption_tokens,
                audio_tokens,
                reference_tokens,
                self.stable_audio_history[i] if stable_sink else [part.audio[i] for part in cache],
                audio_rope,
                audio_history_rope,
                ref_rope,
                reference_ids,
                caption_counts,
                caption_kv[i] if reuse_caption else None,
            )
            conditions.append(condition)
            new_audio.append(raw_audio)

        # The retained history and its positions are constant for all denoise
        # steps in this window, including the clean sink write.
        prepared_history = None
        if self.pack_avatar_history and cache:
            stable = (
                stable_sink and not request.references
            )
            cached = self.stable_video_contexts if stable else None
            if cached is not None and cached[0] is caption_kv and cached[1] == video_rope.cos.shape[0]:
                prepared_history = cached[2]
                for context, condition in zip(prepared_history, conditions):
                    context.update_audio(condition.audio)
            else:
                prepared_history = [
                    block.self_attention.prepare_video_context(
                        [part.video[i] for part in cache], history_rope, conditions[i], video_rope.cos.shape[0]
                    )
                    for i, block in enumerate(self.vidu_blocks)
                ]
                if stable and reuse_caption:
                    self.stable_video_contexts = (caption_kv, video_rope.cos.shape[0], prepared_history)
        elif self.reuse_avatar_history and cache:
            prepared_history = [
                block.self_attention.prepare_video_history([part.video[i] for part in cache], history_rope)
                for i, block in enumerate(self.vidu_blocks)
            ]

        # Sink KV is clean (t=0). Rolling KV comes from the last noisy evaluation.
        if prefill:
            video = head[0, :, 0].flatten(1).T.to(self.device, self.dtype)
            video = split_sequence(video, self.cp_group)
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
            for step in range(len(self.timesteps) - 1, 0, -1):
                s, t = self.timesteps[step - 1], self.timesteps[step]
                velocity, new_video = self(
                    video.to(self.dtype),
                    step,
                    conditions,
                    cache,
                    video_rope,
                    history_rope,
                    write=not in_sink and self.window_chunks > 0 and step == 1,
                    prepared_history=prepared_history,
                )
                video = video + velocity * (s - t)
            video = video.to(self.dtype)
            if in_sink:
                _, new_video = self(
                    video, 0, conditions, cache, video_rope, history_rope, write=True,
                    prepared_history=prepared_history,
                )

        if len(cache) < self.sink_chunks or self.window_chunks:
            cache = (*cache, ChunkKV(new_video, new_audio))
            if len(cache) > self.sink_chunks + self.window_chunks:
                cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.cache, self.chunk_index = cache, chunk + 1
        if prepared_caption is not None:
            self.caption_kv = prepared_caption.layers
        elif self.reuse_avatar_caption and not reuse_caption:
            self.caption_kv = tuple(condition.caption for condition in conditions)
        self.grid, self.prompt, self.generator = grid, caption, generator
        video = gather_sequence(
            video,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        video = video.reshape(frames, height, width, channels).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return video

    def avatar_positions(
        self, frames: int, height: int, width: int, head_dim: int,
        history_frames: int, audio_frames: int, history_audio: int,
    ) -> tuple[RotaryPhases, RotaryPhases, RotaryPhases, RotaryPhases]:
        key = (frames, height, width, head_dim, history_frames, audio_frames, history_audio)
        if self.reuse_avatar_sink_context and self.stable_avatar_positions is not None:
            old_key, positions = self.stable_avatar_positions
            if old_key == key:
                return positions
        history_rope = video_rotary([(history_frames, height, width)], 0, head_dim, self.device, mode="exp2")
        video_rope = video_rotary([(frames, height, width)], history_frames, head_dim, self.device, mode="exp2")
        audio_rope = temporal_rotary(
            history_audio, audio_frames, head_dim // 4, self.device,
            mode="exp2", interpolation=self.rope_interpolate_factor,
        )
        audio_history_rope = temporal_rotary(
            0, history_audio, head_dim // 4, self.device,
            mode="exp2", interpolation=self.rope_interpolate_factor,
        )
        positions = history_rope, video_rope, audio_rope, audio_history_rope
        if self.reuse_avatar_sink_context:
            self.stable_avatar_positions = key, positions
        return positions

    def infer_editing(self, request: ViduS3EditingBackboneRequest) -> Tensor:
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
        video, current = self.editing_denoise(video, source, pos, cache, cache_sink=chunk < self.sink_chunks)
        cache = (*cache, current)
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.editing_cache, self.chunk_index = cache, chunk + 1
        self.grid, self.generator = grid, generator
        return video.T.reshape(1, channels, 1, height, width).contiguous()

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
        prepared_history: list[KV] | None = None,
    ):
        video = self.patch_embed(video)
        saved = []
        for i, (block, condition) in enumerate(zip(self.vidu_blocks, conditions)):
            video, kv = block(
                block.forward_avatar,
                video,
                step,
                condition,
                prepared_history[i] if prepared_history is not None else [part.video[i] for part in cache],
                video_rope,
                history_rope,
            )
            if write:
                saved.append(kv)
        return self.final_layer(video, step), saved

    def editing_step(self, video, source, step, pos, cache, *, cache_sink, write):
        video = self.patch_embed(split_sequence(video, self.cp_group))
        source = self.patch_embed(split_sequence(source, self.cp_group))
        saved = []
        for i, block in enumerate(self.vidu_blocks):
            conditions, history = (
                self.static_conditions[i],
                [part[i] for part in cache],
            )
            video, source, video_kv = block(
                block.forward_editing,
                video,
                source,
                step,
                conditions,
                history,
                pos,
                cache_sink=cache_sink,
            )
            if write:
                saved.append(video_kv)
        video = gather_sequence(video, sequence_counts(pos.video.cos.shape[0], self.cp_group), self.cp_group)
        return self.final_layer(video, step).float(), saved

    def editing_denoise(self, video, source, pos, cache, *, cache_sink):
        for step in range(len(self.timesteps) - 1, 0, -1):
            s, t = self.timesteps[step - 1], self.timesteps[step]
            velocity, current = self.editing_step(
                video.to(self.dtype),
                source,
                step,
                pos,
                cache,
                cache_sink=cache_sink,
                write=step == 1,
            )
            video = video + velocity * (s - t)
        return video, current

    def reset(self) -> None:
        self.cache: tuple[ChunkKV, ...] = ()
        self.editing_cache: tuple[list[KV], ...] = ()
        self.static_conditions: tuple[EditingConditions, ...] = ()
        self.caption_kv: tuple[KV, ...] = ()
        self.stable_video_contexts: tuple[tuple[KV, ...], int, list[PackedVideoContext]] | None = None
        self.stable_avatar_positions = None
        self.stable_audio_history: list[KV] | None = None
        self.chunk_index = 0
        self.grid = self.prompt = self.generator = None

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
        return self.normalize_caption(prompt, mask)

    def normalize_caption(self, prompt: Tensor, mask: Tensor | None) -> Tensor:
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

    @torch.inference_mode()
    def prepare_avatar_caption(self, prompt: Tensor, mask: Tensor | None) -> PreparedAvatarCaption:
        with torch.autocast(self.device.type, enabled=False):
            tokens = self.normalize_caption(prompt, mask)
            counts = sequence_counts(len(tokens), self.cp_group)
            caption = self.c_embed(split_sequence(tokens, self.cp_group))
            layers = []
            for block in self.vidu_blocks:
                caption, kv = block.prepare_caption_only(caption, counts)
                layers.append(kv)
            return PreparedAvatarCaption(tokens, tuple(layers))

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


class PreparedAvatarCaption(NamedTuple):
    tokens: Tensor
    layers: tuple[KV, ...]


class ChunkKV(NamedTuple):
    video: list[KV]
    audio: list[KV]


class Conditions(NamedTuple):
    reference: KV | None
    audio: KV
    caption: KV


class PackedVideoContext(NamedTuple):
    key: Tensor
    value: Tensor
    current: slice

    def update_audio(self, audio: KV) -> None:
        start = self.current.stop
        end = start + audio.key.size(0)
        self.key[:, :, start:end].copy_(audio.key.transpose(0, 1).unsqueeze(0))
        self.value[:, :, start:end].copy_(audio.value.transpose(0, 1).unsqueeze(0))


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
        tiled_avatar_rope: bool = False,
    ):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.cp_group = cp_group
        self.tiled_avatar_rope = tiled_avatar_rope
        self.local_heads = heads // (dist.get_world_size(cp_group) if cp_group is not None else 1)
        self.head_start = self.local_heads * (dist.get_rank(cp_group) if cp_group is not None else 0)
        linear = Int8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False, dtype=dtype)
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
        self.x_proj = linear(hidden, hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_proj = linear(hidden, hidden, bias=False, dtype=dtype)
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.r_embed = nn.Embedding(reference_embeddings, self.head_dim, dtype=dtype) if reference_embeddings else None

    @staticmethod
    def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """SDPA over ``[batch, tokens, heads, head_dim]``.

        The call sites pass the checkpoint layout ``[tokens, heads, head_dim]``
        with an added batch axis.  ``F.scaled_dot_product_attention`` expects
        ``[batch, heads, tokens, head_dim]``, so the two middle axes are
        swapped here and swapped back on the result.
        """
        out = vidu_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2)

    def rotate_avatar_video(self, value: Tensor, phases: RotaryPhases) -> Tensor:
        if (
            self.tiled_avatar_rope and ascend_fast_mode(value.device) and value.dtype == torch.bfloat16
            and phases.widths == (32, 48, 48) and value.size(-1) == 128 and value.stride(-1) == 1
            and phases.cos.size(0) == value.size(0) and value.size(0) > 0
        ):
            from vllm_omni.platforms.npu.models.vidu_s3_rotary import video_rotary_bf16

            out = video_rotary_bf16(value.transpose(0, 1).unsqueeze(0), phases.cos, phases.sin)
            return out[0].transpose(0, 1)
        return apply_rotary(value, phases)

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
        caption_kv: KV | None,
    ):
        shape = (self.heads, 3, self.head_dim)
        if caption_kv is None:
            caption_out, caption_kv = self.project_caption(caption, caption_counts)
        else:
            caption_out = None
        ck, cv = caption_kv

        audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group)
        aqkv = sequence_to_heads(self.a_qkv(audio).unflatten(-1, shape), audio_counts, self.cp_group)
        aq, ak, av = aqkv.unbind(-2)
        aq, ak, av = self.a_q_layernorm(aq), self.a_k_layernorm(ak), av.contiguous()
        raw_audio = KV(ak, av)
        aq, ak = apply_rotary(aq, audio_rope), apply_rotary(ak, audio_rope)
        audio_kv = KV(ak, av)
        keys, values = [ak, ck], [av, cv]
        if history:
            past = history if isinstance(history, KV) else self.prepare_audio_history(history, history_rope)
            keys.insert(0, past.key)
            values.insert(0, past.value)
        out = self.attend(aq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        audio_out = self.a_proj(heads_to_sequence(out, audio_counts, self.cp_group).flatten(1))

        reference_out, ref_kv = None, None
        if reference is not None:
            ref_counts = sequence_counts(ref_rope.cos.shape[0], self.cp_group)
            rqkv = sequence_to_heads(self.x_qkv(reference).unflatten(-1, shape), ref_counts, self.cp_group)
            rq, rk, rv = rqkv.unbind(-2)
            rq = self.rotate_avatar_video(self.q_layernorm(rq), ref_rope)
            rk, rv = self.rotate_avatar_video(self.k_layernorm(rk), ref_rope), rv.contiguous()
            if self.r_embed is not None:
                identity = self.r_embed(reference_ids).unsqueeze(1)
                rq, rk = rq + identity, rk + identity
            ref_kv = KV(rk, rv)
            out = self.attend(rq[None], rk[None], rv[None])[0]
            reference_out = self.x_proj(heads_to_sequence(out, ref_counts, self.cp_group).flatten(1))
        return (
            caption_out,
            audio_out,
            reference_out,
            Conditions(ref_kv, audio_kv, caption_kv),
            raw_audio,
        )

    def project_caption(self, caption, counts):
        shape = (self.heads, 3, self.head_dim)
        qkv = sequence_to_heads(self.c_qkv(caption).unflatten(-1, shape), counts, self.cp_group)
        q, k, v = qkv.unbind(-2)
        k, v = self.c_k_layernorm(k), v.contiguous()
        projected = None
        if self.c_proj is not None:
            q = self.c_q_layernorm(q)
            result = self.attend(q[None], k[None], v[None])[0]
            projected = self.c_proj(heads_to_sequence(result, counts, self.cp_group).flatten(1))
        return projected, KV(k, v)

    def prepare_audio_history(self, history: list[KV], history_rope: RotaryPhases) -> KV:
        key, value = (torch.cat(parts) for parts in zip(*history))
        return KV(apply_rotary(key, history_rope), value)

    def prepare_video_history(self, history: list[KV], history_rope) -> KV:
        key, value = (torch.cat(parts) for parts in zip(*history))
        key = self.rotate_avatar_video(key, history_rope)
        if self.r_embed is not None:
            key = key + self.r_embed.weight[0]
        return KV(key, value)

    def prepare_video_context(self, history: list[KV], history_rope, conditions: Conditions, tokens: int):
        past = self.prepare_video_history(history, history_rope)
        # Reserve a slot for the current video. The other tokens are invariant
        # across the denoise steps and can stay in the kernel's BNSD layout.
        prefix = [past] if conditions.reference is None else [conditions.reference, past]
        start = sum(part.key.shape[0] for part in prefix)
        slot = past.key.new_empty((1, self.local_heads, tokens, self.head_dim))
        suffix = [conditions.audio, conditions.caption]

        def pack(field):
            before = [getattr(part, field).transpose(0, 1).unsqueeze(0) for part in prefix]
            after = [getattr(part, field).transpose(0, 1).unsqueeze(0) for part in suffix]
            return torch.cat((*before, slot, *after), dim=-2)

        return PackedVideoContext(pack("key"), pack("value"), slice(start, start + tokens))

    def forward(self, video, conditions: Conditions, history: list[KV] | KV | PackedVideoContext, video_rope, history_rope):
        counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        qkv = self.x_qkv(video).unflatten(-1, (self.heads, 3, self.head_dim))
        q, k, v = sequence_to_heads(qkv, counts, self.cp_group).unbind(-2)
        q, k, v = self.q_layernorm(q), self.k_layernorm(k), v.contiguous()
        current = KV(k, v)
        q, k = self.rotate_avatar_video(q, video_rope), self.rotate_avatar_video(k, video_rope)
        identity = None if self.r_embed is None else self.r_embed.weight[0]
        if identity is not None:
            q, k = q + identity, k + identity
        if isinstance(history, PackedVideoContext):
            history.key[:, :, history.current].copy_(k.transpose(0, 1))
            history.value[:, :, history.current].copy_(v.transpose(0, 1))
            out = vidu_attention(q.transpose(0, 1).unsqueeze(0), history.key, history.value)[0].transpose(0, 1)
            return self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1)), current
        keys, values = [], []
        if conditions.reference is not None:
            keys.append(conditions.reference.key)
            values.append(conditions.reference.value)
        if history:
            past = history if isinstance(history, KV) else self.prepare_video_history(history, history_rope)
            keys.append(past.key)
            values.append(past.value)
        keys.extend((k, conditions.audio.key, conditions.caption.key))
        values.extend((v, conditions.audio.value, conditions.caption.value))
        out = self.attend(q[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        return self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1)), current

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        shape = (self.heads, 3, self.head_dim)
        rq, rk, rv = self.x_qkv(reference).unflatten(-1, shape).unbind(-2)
        rq = apply_rotary(self.q_layernorm(rq), reference_rope)
        rk = apply_rotary(self.k_layernorm(rk), reference_rope)
        rq = apply_rotary(rq, reference_segment, low_precision=True)
        rk = apply_rotary(rk, reference_segment, low_precision=True)
        rv = rv.contiguous()
        cq, ck, cv = self.c_qkv(caption).unflatten(-1, shape).unbind(-2)
        cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
        out = self.attend(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None])[0].flatten(1)
        reference_out = self.x_proj(out)
        caption_out = None
        if self.c_proj is not None:
            out = self.attend(cq[None], ck[None], cv[None])[0].flatten(1)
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

    def forward_editing(
        self,
        target,
        source,
        conditions: EditingConditions | None,
        history: list[KV],
        pos: EditingPositions,
        *,
        cache_sink: bool,
    ):
        shape = (self.heads, 3, self.head_dim)
        counts = sequence_counts(pos.video.cos.shape[0], self.cp_group)
        xqkv = sequence_to_heads(self.x_qkv(target).unflatten(-1, shape), counts, self.cp_group)
        xq, xk, xv = xqkv.unbind(-2)
        xq, xk, xv = self.q_layernorm(xq), self.k_layernorm(xk), xv.contiguous()
        raw_video = KV(xk, xv)
        xq, xk = apply_rotary(xq, pos.video), apply_rotary(xk, pos.video)

        nqkv = sequence_to_heads(self.x_qkv(source).unflatten(-1, shape), counts, self.cp_group)
        nq, nk, nv = nqkv.unbind(-2)
        nq = apply_rotary(self.q_layernorm(nq), pos.video)
        nk = apply_rotary(self.k_layernorm(nk), pos.video)
        # R1 uses a full-head segment rotation in the activation dtype.
        nq = apply_rotary(nq, pos.source_segment, low_precision=True)
        nk = apply_rotary(nk, pos.source_segment, low_precision=True)
        nv = nv.contiguous()

        keys, values = history_parts(history, pos)
        keys.extend((conditions.reference.key, conditions.caption.key, xk, nk))
        values.extend((conditions.reference.value, conditions.caption.value, xv, nv))
        out = self.attend(xq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        target_out = self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1))
        out = self.attend(nq[None], nk[None], nv[None])[0]
        source_out = self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1))
        # Sink positions stay fixed; rolling keys are re-rotated after eviction.
        current_video = KV(xk, xv) if cache_sink else raw_video
        return target_out, source_out, current_video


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
        tiled_avatar_rope: bool = False,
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
            tiled_avatar_rope=tiled_avatar_rope,
        )
        self.x_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        if avatar:
            self.a_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.c_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.x_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group)
        if avatar:
            self.a_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group)
        self.c_mlp = None if last else GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "x_modulation",
            torch.stack([torch.cat(self.x_adamod(time), dim=0) for time in embeddings]),
            persistent=False,
        )
        if self.avatar:
            self.register_buffer(
                "a_modulation",
                torch.cat(self.a_adamod(embeddings[0]), dim=0),
                persistent=False,
            )
            self.a_adamod = None
        self.register_buffer(
            "c_modulation",
            torch.cat(self.c_adamod(embeddings[0]), dim=0),
            persistent=False,
        )
        self.x_adamod = self.c_adamod = None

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
        caption_kv: KV | None,
    ):
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        reference_input = None
        if reference is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            reference_input = self.norm(reference) * rs
        cx, ax, rx, conditions, raw_audio = self.self_attention.prepare_conditions(
            self.norm(caption) * cs if caption is not None else None,
            self.norm(audio) * audio_attn_scale,
            reference_input,
            history,
            audio_rope,
            history_rope,
            ref_rope,
            reference_ids,
            caption_counts,
            caption_kv,
        )
        if self.c_mlp is not None and caption is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        audio = audio + self.norm(ax) * ag
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams)) * amg
        if reference is not None:
            reference = reference + self.norm(rx) * rg
            reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        return caption, audio, reference, conditions, raw_audio

    def prepare_caption_only(self, caption, counts):
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        cx, kv = self.self_attention.project_caption(self.norm(caption) * cs, counts)
        if self.c_mlp is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return caption, kv

    def forward_avatar(self, video, step: int, conditions, history, video_rope, history_rope):
        scale, gate, mlp_scale, mlp_gate = self.x_modulation[step].unbind(0)
        attended, kv = self.self_attention(self.norm(video) * scale, conditions, history, video_rope, history_rope)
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
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        ns, ng, nms, nmg = self.x_modulation[0].unbind(0)
        vx, nx, video_kv = self.self_attention.forward_editing(
            self.norm(target) * xs,
            self.norm(source) * ns,
            conditions,
            history,
            pos,
            cache_sink=cache_sink,
        )
        target = target + self.norm(vx) * xg
        source = source + self.norm(nx) * ng
        target_in, source_in = self.norm(target) * xms, self.norm(source) * nms
        target_out, source_out = self.x_mlp(torch.cat((target_in, source_in))).split((len(target), len(source)))
        target = target + self.norm(target_out) * xmg
        source = source + self.norm(source_out) * nmg
        return target, source, video_kv


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int, *, dtype: torch.dtype):
        super().__init__()
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=dtype))
        self.linear = nn.Linear(hidden, video_channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time) for time in embeddings]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, video: Tensor, step: int) -> Tensor:
        return self.linear(self.norm(video) * self.scale[step])
