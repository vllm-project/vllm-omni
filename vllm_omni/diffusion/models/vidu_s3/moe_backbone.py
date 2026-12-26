# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/moe_backbone.py).
"""BF16 and W4A8 Pro inference with synchronous sequence and tensor parallelism."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple, TypedDict

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState
from vllm_omni.platforms import current_omni_platform

from .kernels import gemm
from .kernels.gemm import dense_bucket_splits, prepare_quantized_weights, supports_w4a8_int8_expansion
from .kernels.moe_gemm import ExpertRouting, dispatch, expert_tuning_rows, grouped_bf16_linear
from .kernels.rope import RotaryPhases, apply_rotary, temporal_rotary, video_rotary
from .kernels.shuffle_weighted_sum import shuffle_weighted_sum
from .kv_history import BODY_AUDIO, BODY_FRAMES, CACHE_FRAME_LIMITS, ViduS3PagedHistory
from .layers import (
    AdaLN,
    CaptionEmbedding,
    FinalLayer,
    GroupedW4A8Linear,
    TimestepEmbedding,
    ViduProjections,
    ViduS3BackboneBlock,
    W4A8Linear,
    build_vidu_attention,
    precompute_adaln,
    validate_online_mxfp8,
)
from .pro_offload import OfflineStageCache
from .pro_tp4 import gather_rows, split_experts
from .pro_transfer import before_collective, rank_local, tp4_step, upload
from .utils import (
    ViduS3AvatarBackboneRequest,
    ViduS3EditingBackboneRequest,
    gather_heads,
    gather_sequence,
    heads_to_sequence,
    reduce_scatter_sequence,
    resolve_gpu_device,
    sequence_counts,
    split_sequence,
)
from .weights import load_weights, resolve_checkpoint


class EditingWindow(NamedTuple):
    positions: EditingPositions
    history: tuple[EditingHistory, ...]
    layers: tuple[EditingAttentionWorkspace, ...]


class ViduS3MoEBackbone(nn.Module):
    """One causal Pro chunk per request; runtime cache sizes count latent frames."""

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        quant_config: QuantizationConfig | None = None,
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        tp_group: dist.ProcessGroup | None = None,
        stage_cache: OfflineStageCache | None = None,
        defer_upload: bool = False,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Pro requires BF16 activations")
        self.task, self.dtype = task, torch.bfloat16
        self.device = resolve_gpu_device(device)
        validate_online_mxfp8(quant_config, self.device, "transformer")
        projections = ViduProjections(quant_config, self.device, "transformer")
        avatar = task == "avatar"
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
        self.sink_frames = default_sink if sink_frame_num is None else sink_frame_num
        self.cache_frames = default_limit if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = BODY_FRAMES if avatar else 1
        if (
            not 1 <= self.sink_frames < self.cache_frames
            or (self.sink_frames - 1) % chunk_frames
            or (self.cache_frames - self.sink_frames) % chunk_frames
        ):
            raise ValueError("KV cache must retain the head and whole chunks, with a nonempty rolling window")

        if path is None:
            raise ValueError("MoE requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        backend = config.get("gemm_backend", config.get("precision", "w4a8"))
        if backend not in ("bf16", "w4a8"):
            raise ValueError(f"Unsupported Pro GEMM backend: {backend!r}")
        if quant_config is not None and backend != "bf16":
            raise ValueError("Vidu S3 online quantization requires BF16 backbone weights")
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth = config["num_layers"]
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        self.num_heads = heads
        tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
        if tp_size not in (1, 4) or heads % tp_size:
            raise ValueError("Pro supports a single device or TP4 with evenly divided attention heads")
        self.tp_group = tp_group = tp_group if tp_size > 1 else None
        self.dac_channels = config["dac_channels"] if avatar else 0
        self.speech_channels = config["speech_channels"] if avatar else 0
        self.rope_interpolate_factor = config["rope_interpolate_factor"] if avatar else 1.0
        if not math.isfinite(self.rope_interpolate_factor) or self.rope_interpolate_factor <= 0:
            raise ValueError("rope_interpolate_factor must be positive and finite")
        if not 0 < config["top_k"] <= config["num_experts"]:
            raise ValueError("top_k must be between 1 and num_experts")
        if avatar and config["reference_embeddings"] < 4:
            raise ValueError("Avatar requires an identity embedding and three reference embeddings")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(config["video_channels"], hidden, dtype=torch.bfloat16),
                RMSNorm(hidden),
            )
            self.a_embed = (
                nn.Sequential(
                    nn.Linear(
                        self.dac_channels + self.speech_channels,
                        hidden,
                        dtype=torch.bfloat16,
                    ),
                    RMSNorm(hidden),
                )
                if avatar
                else None
            )
            self.c_embed = CaptionEmbedding(
                config["text_dim"],
                hidden,
                config["caption_length"],
                dtype=torch.bfloat16,
                buffer_dtype=torch.float32,
            )
            self.timestep_embed = TimestepEmbedding(hidden, dtype=torch.bfloat16)
            self.vidu_blocks = nn.ModuleList(
                MoEBlock(
                    hidden,
                    heads,
                    ffn=config["ffn_hidden_size"],
                    condition_ffn=config["condition_ffn_hidden_size"],
                    num_experts=config["num_experts"],
                    expert_hidden_size=config["expert_hidden_size"],
                    top_k=config["top_k"],
                    reference_embeddings=config["reference_embeddings"] if avatar else 0,
                    avatar=avatar,
                    quantized=backend == "w4a8",
                    first=i == 0,
                    last=i == depth - 1,
                    projections=projections.child(f"vidu_blocks.{i}"),
                    tp_group=tp_group,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(hidden, config["video_channels"], norm=RMSNorm(hidden, affine=False))
        tp_rank = dist.get_rank(tp_group) if tp_group is not None else 0
        projections.check_overrides()
        if stage_cache is None:
            load_weights(self, self.path, tp_rank=tp_rank, tp_size=tp_size)
        else:
            for block in self.vidu_blocks:
                block.self_attention.tp4_exchange = True
                if avatar and isinstance(block.x_mlp, MoE):
                    block.x_mlp.split_video = True
            stage_cache.bind(self.path, tp_rank, self.device)
            load_weights(self, self.path, tp_rank=tp_rank, tp_size=tp_size, resident_buffers=stage_cache.experts)
        prepare_quantized_weights(self, self.device, path=self.path, tp_rank=tp_rank, tp_size=tp_size)

        times = torch.tensor(self.timesteps, dtype=torch.float32, device="cpu").tolist()
        self.timestep_indices = {time: index for index, time in enumerate(times)}
        precompute_device = precompute_adaln(
            self.device,
            self.timestep_embed,
            (*self.vidu_blocks, self.final_layer),
            times,
            dtype=self.dtype,
            stage_cache=stage_cache,
        )
        self.timestep_embed = None
        self._expand_projections = backend == "w4a8" and supports_w4a8_int8_expansion(self.device)
        if defer_upload:
            return
        if stage_cache is not None:
            upload(self, self.device)
        else:
            self.to(self.device, non_blocking=precompute_device.type != "cpu")
        self.finish_loading()

    def finish_loading(self) -> None:
        """Expand dense projections only after their packed buffers have reached the device."""
        self.eval().requires_grad_(False)
        if self._expand_projections:
            # The video-stream projections are the large dense products; a
            # cuBLAS INT8 product on the expanded weight gives the same bits.
            for block in self.vidu_blocks:
                block.self_attention.x_qkv.use_int8_weight()
                block.self_attention.x_proj.use_int8_weight()
        self.reset()

    def reset(self) -> None:
        self.history = tuple(() for _ in self.vidu_blocks)
        self.chunk_index = 0
        self.generator = self.grid = self.prompt = None
        self.caption_cache: list[AvatarCaptionKV] = []
        self.avatar_reference_inputs: tuple[Tensor, ...] | None = None
        self.avatar_reference_cache: list[AvatarReferenceKV] = []
        self.references = ()
        self.static_conditions = ()

    @torch.inference_mode()
    def use_int8_expert_weights(self) -> None:
        """Expand every expert matrix to INT8 so the grouped products skip the nibble decode; same bits."""
        for module in self.modules():
            if isinstance(module, MoE):
                module.experts.linear_fc1.use_int8_weight()
                module.experts.linear_fc2.use_int8_weight()

    @torch.inference_mode()
    def warm_up_gemm_tiles(self, *, dense_rows: int, expert_tokens: int) -> None:
        """Autotune the W4A8 tiles before the first request instead of during it.

        The tuned kernels key on a bucket of their rows, so one
        product per bucket tunes every layer of the same shape. ``dense_rows``
        bounds the dense products and ``expert_tokens`` the tokens routed to
        the experts; larger shapes still tune on first use.
        """
        if not supports_w4a8_int8_expansion(self.device):
            return
        dense: dict[tuple[int, int], W4A8Linear] = {}
        grouped: dict[tuple[int, int, int], GroupedW4A8Linear] = {}
        top_k = 1
        for module in self.modules():
            # x_qkv and x_proj hold an INT8 weight for cuBLAS and are not tuned.
            if isinstance(module, W4A8Linear) and module.weight.dtype == torch.uint8:
                dense.setdefault((module.weight.shape[0], module.in_features), module)
            elif isinstance(module, MoE):
                top_k = max(top_k, module.router.top_k)
                for linear in (module.experts.linear_fc1, module.experts.linear_fc2):
                    if linear.weight.dtype != torch.uint8:
                        continue
                    experts, out_features, _ = linear.weight.shape
                    grouped.setdefault((experts, out_features, linear.in_features), linear)
        for linear in dense.values():
            buckets = [1 << i for i in range((dense_rows - 1).bit_length() + 1)]
            splits = dense_bucket_splits(linear.inv_smooth.shape[0], self.device)
            for bucket in sorted(buckets + [s for s in splits if s < buckets[-1]]):
                # The dense kernel takes the row count as a plain argument, and
                # Triton compiles multiples of 16 apart from other counts. One
                # row fewer stays in the bucket, so it compiles the tuned tile
                # for the other counts without tuning again.
                if bucket >= 16:
                    row_counts = (bucket, bucket - 1)
                else:
                    row_counts = (bucket,)
                for rows in row_counts:
                    linear(torch.randn(rows, linear.in_features, device=self.device, dtype=self.dtype))
        for linear in grouped.values():
            experts = linear.weight.shape[0]
            for rows in expert_tuning_rows(expert_tokens * top_k, experts):
                indices = torch.randint(experts, (rows, 1), device=self.device, dtype=torch.int32)
                x = torch.randn(rows, linear.in_features, device=self.device, dtype=self.dtype)
                linear(x, dispatch(indices, experts))

    @torch.inference_mode()
    def infer(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        *,
        ar_kv: ARDiffusionSegmentedKVState | None = None,
    ) -> Tensor:
        avatar = self.task == "avatar"
        prefill = request.mode == "prefill"
        if not prefill and self.generator is None:
            raise RuntimeError("Call prefill before decode")
        new_prompt = prefill or (avatar and request.prompt is not None)
        prompt = self.prepare_caption(request.prompt, request.prompt_mask) if new_prompt else self.prompt
        # All denoising steps share the current prompt's clean caption KV.
        caption_cache = ([] if new_prompt else self.caption_cache) if avatar else None
        reference_cache = None
        head = audio = source = None
        channels = self.patch_embed[0].in_features
        grid = self.grid
        if avatar:
            if prefill:
                head = request.cond_video_latent
                grid = tuple(size // 16 for size in request.resolution)
                if head is None or head.shape != (1, channels, 1, *grid) or min(grid) < 1:
                    raise ValueError(f"cond_video_latent must have shape [1,{channels},1,{grid[0]},{grid[1]}]")
                head = head.detach().to(self.device, torch.float32)
            audio = self.prepare_audio(request, prefill)
            refs = self.prepare_references(request.references, 3)
            if request.cache_references and refs:
                reference_cache = (
                    self.avatar_reference_cache
                    if not prefill and request.references is self.avatar_reference_inputs
                    else []
                )
        else:
            source = request.source_latent
            if source.ndim != 5 or source.shape[:2] != (1, channels) or min(source.shape[2:]) < 1:
                raise ValueError(f"source_latent must have shape [1,{channels},T,h,w]")
            grid = tuple(source.shape[-2:])
            if prefill:
                refs = self.prepare_references(request.reference_latents, 2)
            else:
                if grid != self.grid:
                    raise ValueError("source_latent spatial size cannot change after prefill")
                refs = self.references
            index = 0 if prefill or source.shape[2] == 1 else self.chunk_index
            source = source[:, :, index].unsqueeze(2).to(self.device, torch.float32)

        if prefill:
            self.reset()
            self.generator = torch.Generator(device="cpu").manual_seed(request.seed)
            self.grid = grid
            if not avatar:
                self.references = refs
        frames = BODY_FRAMES if avatar and not prefill else 1
        height, width = grid
        paged = (
            ViduS3PagedHistory(ar_kv, frames * height * width, audio.size(-1) if audio is not None else 0)
            if ar_kv is not None
            else None
        )
        if head is not None:
            self.forward_with_context(
                head,
                prompt,
                0.0,
                audio=audio,
                source=None,
                references=refs,
                commit=True,
                caption_cache=caption_cache,
                paged=paged,
            )
            video = head
        else:
            clean_sink = avatar and self.chunk_index <= (self.sink_frames - 1) // frames
            noise = torch.randn(
                (frames * height * width, channels),
                generator=self.generator,
                device="cpu",
                dtype=torch.float32,
            )
            video = noise.to(self.device).reshape(1, frames, height, width, channels).permute(0, 4, 1, 2, 3)
            window = None
            if not avatar and len(self.timesteps) > 2:
                history = self.history if paged is None else tuple(paged.layers)
                window = EditingWindow(
                    self.editing_positions(frames, height, width, len(history[0])),
                    history,
                    tuple({} for _ in history),
                )
            for evaluation, (t, next_t) in enumerate(zip(self.timesteps[:0:-1], self.timesteps[-2::-1])):
                if window is None and caption_cache is None and paged is None:
                    velocity = self(
                        video,
                        prompt,
                        t,
                        audio=audio,
                        source=source,
                        references=refs,
                        commit=next_t == 0.0,
                    )
                else:
                    step_source = None if window is not None and evaluation > 0 else source
                    velocity = self.forward_with_context(
                        video,
                        prompt,
                        t,
                        audio=audio,
                        source=step_source,
                        references=refs,
                        commit=next_t == 0.0 and not clean_sink,
                        editing_window=window,
                        caption_cache=caption_cache,
                        reference_cache=reference_cache,
                        paged=paged,
                    )
                video = video + (next_t - t) * velocity
            if clean_sink:
                self.forward_with_context(
                    video,
                    prompt,
                    0.0,
                    audio=audio,
                    source=None,
                    references=refs,
                    commit=True,
                    caption_cache=caption_cache,
                    reference_cache=reference_cache,
                    paged=paged,
                )
        result = video.contiguous()
        self.prompt = prompt
        if caption_cache is not None:
            self.caption_cache = caption_cache
        if reference_cache is not None:
            self.avatar_reference_inputs = request.references
            self.avatar_reference_cache = reference_cache
        elif self.avatar_reference_inputs is not None:
            self.avatar_reference_inputs = None
            self.avatar_reference_cache = []
        return result

    @torch.no_grad()
    def forward(
        self,
        video: Tensor,
        prompt: Tensor,
        timestep: float | Tensor,
        *,
        audio: Tensor | None = None,
        source: Tensor | None = None,
        references: tuple[Tensor, ...] = (),
        commit: bool = False,
    ) -> Tensor:
        return self.forward_with_context(
            video,
            prompt,
            timestep,
            audio=audio,
            source=source,
            references=references,
            commit=commit,
        )

    def forward_with_context(
        self,
        video: Tensor,
        prompt: Tensor,
        timestep: float | Tensor,
        *,
        audio: Tensor | None,
        source: Tensor | None,
        references: tuple[Tensor, ...],
        commit: bool,
        editing_window: EditingWindow | None = None,
        caption_cache: list[AvatarCaptionKV] | None = None,
        reference_cache: list[AvatarReferenceKV] | None = None,
        paged: ViduS3PagedHistory | None = None,
    ) -> Tensor:
        time_key = torch.as_tensor(timestep, dtype=torch.float32, device="cpu").item()
        try:
            step = self.timestep_indices[time_key]
        except KeyError:
            raise ValueError(f"Timestep {time_key} is not in the precomputed schedule {self.timesteps}") from None
        velocity, pending = self.forward_step(
            video,
            prompt,
            step,
            audio=audio,
            source=source,
            references=references,
            save_kv=commit,
            editing_window=editing_window,
            caption_kv=caption_cache or None,
            caption_pending=caption_cache if not caption_cache else None,
            reference_kv=reference_cache or None,
            reference_pending=reference_cache if not reference_cache else None,
            paged=paged,
        )
        if commit:
            if paged is not None:
                frames = BODY_FRAMES if self.task == "avatar" else 1
                paged.append(
                    pending,
                    sink_chunks=1 + (self.sink_frames - 1) // frames,
                    window_chunks=(self.cache_frames - self.sink_frames) // frames,
                )
                self.chunk_index += 1
            elif self.task == "editing":
                self.commit_editing(pending)
            else:
                self.history = pending
                self.chunk_index += 1
        return velocity

    def forward_step(
        self,
        video: Tensor,
        prompt: Tensor | None,
        step: int,
        *,
        audio: Tensor | None,
        source: Tensor | None,
        references: tuple[Tensor, ...],
        save_kv: bool,
        editing_window: EditingWindow | None = None,
        caption_kv: list[AvatarCaptionKV] | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: list[AvatarReferenceKV] | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
        paged: ViduS3PagedHistory | None = None,
    ):
        frames, height, width = video.shape[2:]
        head_dim = self.patch_embed[0].out_features // self.num_heads
        reference_grids = tuple(tuple(ref.shape[2:]) for ref in references) if reference_kv is None else ()
        with torch.autocast(self.device.type, enabled=False):
            tokens = video[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype)
            x = self.patch_embed(split_sequence(tokens, self.tp_group))
            pending = []
            if self.task == "avatar":
                refs = x[:0]
                if reference_grids:
                    ref_tokens = torch.cat([ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references])
                    refs = self.patch_embed(split_sequence(ref_tokens.to(self.device, self.dtype), self.tp_group))
                caption = (
                    self.c_embed(split_sequence(prompt.to(self.device, self.dtype), self.tp_group))
                    if caption_kv is None
                    else None
                )
                histories = self.history if paged is None else paged.layers
                cached = histories[0]
                cached_frames = [len(key) // (height * width) for key, _, _, _ in cached]
                past_frames = sum(cached_frames)
                past_audio = sum(len(key) for _, _, key, _ in cached)
                audio_length = audio.shape[-1]
                audio = self.a_embed(split_sequence(audio[0].T.to(self.device, self.dtype), self.tp_group))
                pos = AvatarPositions(
                    video_rotary(
                        ((frames, height, width),),
                        past_frames,
                        head_dim,
                        self.device,
                        mode="exp",
                    ),
                    temporal_rotary(
                        past_audio,
                        audio_length,
                        head_dim // 4,
                        self.device,
                        mode="exp",
                        interpolation=self.rope_interpolate_factor,
                    ),
                    video_rotary(
                        ((past_frames, height, width),),
                        0,
                        head_dim,
                        self.device,
                        mode="exp",
                    ),
                    temporal_rotary(
                        0,
                        past_audio,
                        head_dim // 4,
                        self.device,
                        mode="exp",
                        interpolation=self.rope_interpolate_factor,
                    ),
                    video_rotary(
                        reference_grids,
                        0,
                        head_dim,
                        self.device,
                        mode="exp",
                        pinned=True,
                    )
                    if reference_grids
                    else None,
                    torch.tensor(
                        [i for i, shape in enumerate(reference_grids, 1) for _ in range(math.prod(shape))],
                        device=self.device,
                        dtype=torch.long,
                    ),
                    tuple(math.prod(shape) for shape in reference_grids),
                    len(prompt),
                )
                for i, (block, history) in enumerate(zip(self.vidu_blocks, histories)):
                    x, audio, refs, caption, current = block(
                        block.avatar,
                        x,
                        audio,
                        refs,
                        caption,
                        step,
                        pos,
                        history,
                        caption_kv=None if caption_kv is None else caption_kv[i],
                        caption_pending=caption_pending,
                        reference_kv=None if reference_kv is None else reference_kv[i],
                        reference_pending=reference_pending,
                    )
                    if save_kv:
                        pending.append((*history, current) if paged is None else current)
                if save_kv and paged is None:
                    total, start, keep = past_frames + frames, 0, []
                    for i, count in enumerate((*cached_frames, frames)):
                        if total > self.cache_frames and start >= self.sink_frames:
                            total -= count
                        else:
                            keep.append(i)
                        start += count
                    pending = [tuple(history[i] for i in keep) for history in pending]
            else:
                if not self.static_conditions:
                    refs = x[:0]
                    if references:
                        ref_tokens = torch.cat([ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references])
                        refs = self.patch_embed(ref_tokens.to(self.device, self.dtype))
                    caption = self.c_embed(prompt.to(self.device, self.dtype))
                    reference_ropes = tuple(
                        video_rotary((shape,), 0, head_dim, self.device, mode="pow") for shape in reference_grids
                    )
                    reference_segment = temporal_rotary(2, 1, head_dim, self.device, mode="pow", dtype=self.dtype)
                    conditions = []
                    for block in self.vidu_blocks:
                        refs, caption, condition = block(
                            block.prefill_editing,
                            refs,
                            caption,
                            reference_ropes,
                            reference_segment,
                        )
                        conditions.append(condition)
                    self.static_conditions = tuple(conditions)
                if source is not None:
                    tokens = source[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype)
                    source = self.patch_embed(split_sequence(tokens, self.tp_group))
                if editing_window is None:
                    histories = self.history if paged is None else paged.layers
                    pos = self.editing_positions(frames, height, width, len(histories[0]))
                else:
                    histories, pos = editing_window.history, editing_window.positions
                cache_sink = self.chunk_index < self.sink_frames
                for i, block in enumerate(self.vidu_blocks):
                    history, condition = histories[i], self.static_conditions[i]
                    workspace = None if editing_window is None else editing_window.layers[i]
                    x, source, current = block(
                        block.editing,
                        x,
                        source,
                        step,
                        condition,
                        pos,
                        history,
                        cache_sink,
                        workspace=workspace,
                    )
                    if save_kv:
                        if workspace is not None:
                            workspace.clear()
                        pending.append(current)
            counts = sequence_counts(frames * height * width, self.tp_group)
            if self.task == "editing":
                x = gather_sequence(x, counts, self.tp_group)
            result = self.final_layer(x, step)
            if self.task == "avatar":
                result = gather_sequence(result, counts, self.tp_group)
        velocity = result.float().reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return velocity, tuple(pending)

    def commit_editing(self, current: tuple[EditingKV, ...]) -> None:
        pending = []
        for history, kv in zip(self.history, current, strict=True):
            updated = (*history, kv)
            if len(updated) > self.cache_frames:
                updated = updated[: self.sink_frames] + updated[-(self.cache_frames - self.sink_frames) :]
            pending.append(updated)
        self.history = tuple(pending)
        self.chunk_index += 1

    def editing_positions(self, frames: int, height: int, width: int, past_frames: int) -> EditingPositions:
        head_dim = self.patch_embed[0].out_features // self.num_heads
        return EditingPositions(
            video_rotary(
                ((frames, height, width),),
                past_frames,
                head_dim,
                self.device,
                mode="pow",
            ),
            video_rotary(
                ((max(0, past_frames - self.sink_frames), height, width),),
                self.sink_frames,
                head_dim,
                self.device,
                mode="pow",
            ),
            temporal_rotary(1, 1, head_dim, self.device, mode="pow", dtype=self.dtype),
            self.sink_frames,
        )

    def prepare_caption(self, prompt: Tensor | None, mask: Tensor | None) -> Tensor:
        if prompt is None:
            raise ValueError("Prefill requires a prompt")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(f"prompt must have shape [L,{text_dim}] or [1,L,{text_dim}]")
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not len(prompt):
            raise ValueError("prompt must contain unmasked embeddings")
        return prompt.detach().to(self.device, self.dtype, copy=True)

    def prepare_references(self, refs: tuple[Tensor, ...], limit: int) -> tuple[Tensor, ...]:
        minimum = 1 if self.task == "editing" else 0
        if not minimum <= len(refs) <= limit:
            raise ValueError(f"MoE {self.task} accepts {minimum} to {limit} references")
        channels = self.patch_embed[0].in_features
        for ref in refs:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1) or min(ref.shape[-2:]) < 1:
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
        return tuple(ref.detach().to(self.device, torch.float32, copy=self.task == "editing") for ref in refs)

    def prepare_audio(self, request: ViduS3AvatarBackboneRequest, prefill: bool) -> Tensor:
        features = []
        for value, channels in (
            (request.audio_ref, self.dac_channels),
            (request.speech_cond, self.speech_channels),
        ):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(f"Avatar requires aligned DAC and Wav2Vec features shaped [1,{channels},T]")
            features.append(value)
        tokens = features[0].shape[-1]
        if tokens != features[1].shape[-1]:
            raise ValueError("DAC and Wav2Vec features must have the same token length")
        count = 8 if prefill else 25
        start = 0
        if tokens != count:
            start = 0 if prefill else 8 + 25 * (self.chunk_index - 1)
            if tokens < 8 or (tokens - 8) % 25 or tokens < start + count:
                raise ValueError(f"Avatar requires {count} audio tokens or a full 8+25N buffer covering this chunk")
        return torch.cat(
            [value[..., start : start + count].to(self.device, torch.float32) for value in features],
            dim=1,
        )


class AvatarPositions(NamedTuple):
    video: RotaryPhases
    audio: RotaryPhases
    history_video: RotaryPhases
    history_audio: RotaryPhases
    references: RotaryPhases | None
    reference_ids: Tensor
    reference_sizes: tuple[int, ...]
    caption_tokens: int


AvatarCaptionKV = tuple[Tensor, Tensor]
AvatarReferenceKV = tuple[Tensor, Tensor]


class EditingPositions(NamedTuple):
    video: RotaryPhases
    window: RotaryPhases
    source_segment: RotaryPhases
    sink_frames: int


class EditingConditions(NamedTuple):
    reference_key: Tensor
    reference_value: Tensor
    caption_key: Tensor
    caption_value: Tensor


EditingKV = tuple[Tensor, Tensor]
EditingHistory = tuple[EditingKV, ...]


class EditingAttentionWorkspace(TypedDict, total=False):
    kv: EditingKV


def history_parts(history: EditingHistory, pos: EditingPositions) -> tuple[list[Tensor], list[Tensor]]:
    keys = [key for key, _ in history[: pos.sink_frames]]
    values = [value for _, value in history[: pos.sink_frames]]
    if len(history) > pos.sink_frames:
        hk, hv = (torch.cat(parts) for parts in zip(*history[pos.sink_frames :]))
        keys.append(apply_rotary(hk, pos.window, fused=True))
        values.append(hv)
    return keys, values


class RMSNorm(nn.Module):
    """Pro RMSNorm: normalise in FP32, then apply the gain in BF16.

    The Pro checkpoint expects the gain in BF16. ``layers.RMSNorm``, which Mini
    uses, applies it in FP32 before the final cast and differs by up to ~1.6e-2,
    so Pro keeps this variant.
    """

    def __init__(self, dim: int, *, affine: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        fp32 = x.float()
        normalized = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        return normalized if self.weight is None else normalized * self.weight.to(x.dtype)


class Router(nn.Module):
    def __init__(self, hidden: int, experts: int, top_k: int, tp_group=None):
        super().__init__()
        self.tp_group = tp_group
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.proj = nn.Linear(hidden, hidden // size, bias=False, dtype=torch.bfloat16)
        self.gate = nn.Linear(hidden // size, experts, bias=False, dtype=torch.bfloat16)
        if tp_group is not None:
            self.proj.tp_partition, self.gate.tp_partition = "column", "row"
        self.register_buffer("expert_bias", torch.empty(experts, dtype=torch.float32))
        self.top_k = top_k

    def forward(self, x: Tensor, *, cpu_group: dist.ProcessGroup | None = None) -> tuple[Tensor, Tensor]:
        with rank_local(cpu_group, "MoE router projection"):
            features = F.gelu(self.proj(x))
            logits = F.linear(features.float(), self.gate.weight.float())
        if self.tp_group is not None:
            dist.all_reduce(logits, group=self.tp_group)
        with rank_local(cpu_group, "MoE expert selection"):
            scores = logits.sigmoid()
            indices = (scores + self.expert_bias).topk(self.top_k, dim=-1).indices
            weights = scores.gather(-1, indices)
            return weights / weights.sum(dim=-1, keepdim=True), indices


def _local_ffn_width(width: int, size: int, quantized: bool) -> int:
    if quantized:
        return (width + size * 128 - 1) // (size * 128) * 128
    if width % size:
        raise ValueError("BF16 FFN width must be divisible by the tensor parallel size")
    return width // size


class MoE(nn.Module):
    split_video = False

    def can_split(self, x: Tensor, counts: tuple[int, ...] | None) -> bool:
        """Limit the two-way split to the profiled Avatar body with 1,032 tokens per frame."""
        rows = BODY_FRAMES * 1032 // 4
        return (
            self.split_video
            and self.tp_group is not None
            and counts == (rows,) * 4
            and self.router.top_k == 8
            and x.is_cuda
            and x.dtype == torch.bfloat16
        )

    def __init__(
        self,
        hidden: int,
        experts: int,
        expert_hidden: int,
        top_k: int,
        tp_group=None,
        *,
        quantized: bool = True,
        projections: ViduProjections = ViduProjections(),
    ):
        super().__init__()
        self.tp_group = tp_group
        self.router = Router(hidden, experts, top_k, tp_group)
        if tp_group is not None:
            size = dist.get_world_size(tp_group)
            expert_hidden = _local_ffn_width(expert_hidden, size, quantized)
        self.experts = GroupedMLP(
            experts, hidden, expert_hidden, quantized=quantized, projections=projections.child("experts")
        )
        if tp_group is not None:
            self.experts.linear_fc1.tp_partition = "column"
            self.experts.linear_fc2.tp_partition = "row"

    def run_experts(self, x: Tensor, weights: Tensor, indices: Tensor) -> Tensor:
        routing = dispatch(indices, self.router.gate.out_features)
        values = self.experts(x, routing)
        output = values.new_empty((x.shape[0], values.shape[1]))
        shuffle_weighted_sum(values, output, routing.reverse_indices, weights)
        return output

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        cpu_group = get_world_group().cpu_group if self.can_split(x, counts) else None
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group, cpu_group=cpu_group)
        if len(x) == 0:
            return x
        weights, indices = self.router(x, cpu_group=cpu_group)
        if cpu_group is not None:
            return split_experts(self.run_experts, self.tp_group, x, weights, indices, cpu_group=cpu_group)[0]
        partial = self.run_experts(x, weights, indices)
        if counts is not None:
            return reduce_scatter_sequence(partial, counts, self.tp_group)
        # Replicated rows: every TP rank holds this token stream in full, so the
        # experts' partial sums are added instead of scattered back.
        if self.tp_group is not None:
            before_collective("MoE expert reduction")
            dist.all_reduce(partial, group=self.tp_group)
        return partial

    def editing_targets(self, x: Tensor, counts: tuple[int, ...]) -> Tensor:
        # Preserve the router layout: each rank's target rows precede its zero-filled source slots.
        ranks, local, hidden = len(counts), len(x), x.shape[1]
        x = gather_sequence(x, counts, self.tp_group)
        paired_counts = tuple(2 * count for count in counts)
        equal_counts = min(counts) == max(counts)
        if equal_counts:
            paired = x.new_zeros((ranks, 2 * local, hidden))
            targets = paired[:, :local]
            targets.copy_(x.view(ranks, local, hidden))
            paired = paired.flatten(0, 1)
        else:
            paired = x.new_zeros((sum(paired_counts), hidden))
            target_slices = []
            start = 0
            for count in counts:
                target_slices.append(slice(start, start + count))
                start += 2 * count
            for span, rows in zip(target_slices, x.split(counts), strict=True):
                paired[span].copy_(rows)
        weights, indices = self.router(paired)
        if equal_counts:
            weights = weights.view(ranks, 2 * local, -1)[:, :local].reshape(len(x), -1)
            indices = indices.view(ranks, 2 * local, -1)[:, :local].reshape(len(x), -1)
        else:
            weights = torch.cat([weights[span] for span in target_slices])
            indices = torch.cat([indices[span] for span in target_slices])
        partial = self.run_experts(x, weights, indices)
        if equal_counts:
            targets.copy_(partial.view(ranks, local, hidden))
        else:
            for span, rows in zip(target_slices, partial.split(counts), strict=True):
                paired[span].copy_(rows)
        return reduce_scatter_sequence(paired, paired_counts, self.tp_group)[:local]


class GroupedBF16Linear(nn.Module):
    """Released expert matrices are stored as [expert, input, output] on each TP rank."""

    def __init__(self, experts: int, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, in_features, out_features, dtype=torch.bfloat16))

    def forward(self, x: Tensor, routing: ExpertRouting, *, gather: bool = False) -> Tensor:
        return grouped_bf16_linear(x, self.weight, routing, gather=gather)


class GroupedMLP(nn.Module):
    def __init__(
        self,
        experts: int,
        hidden: int,
        ffn: int,
        *,
        quantized: bool = True,
        projections: ViduProjections = ViduProjections(),
    ):
        super().__init__()
        linear = GroupedW4A8Linear if quantized else GroupedBF16Linear
        self.linear_fc1 = projections.grouped("linear_fc1", linear, experts, hidden, ffn)
        self.linear_fc2 = projections.grouped("linear_fc2", linear, experts, ffn, hidden)

    def forward(self, x: Tensor, routing: ExpertRouting) -> Tensor:
        hidden = self.linear_fc1(x, routing, gather=True)
        return self.linear_fc2(F.gelu(hidden), routing)


class MLP(nn.Module):
    def __init__(
        self,
        hidden: int,
        ffn: int,
        tp_group=None,
        *,
        quantized: bool = True,
        projections: ViduProjections = ViduProjections(),
    ):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            size = dist.get_world_size(tp_group)
            ffn = _local_ffn_width(ffn, size, quantized)
        linear = W4A8Linear if quantized else nn.Linear
        self.linear_fc1 = projections.linear("linear_fc1", linear, hidden, ffn, dtype=torch.bfloat16)
        self.linear_fc2 = projections.linear("linear_fc2", linear, ffn, hidden, dtype=torch.bfloat16)
        if tp_group is not None:
            self.linear_fc1.tp_partition, self.linear_fc2.tp_partition = "column", "row"

    def project(self, x: Tensor) -> Tensor:
        hidden = self.linear_fc1(x)
        fc2 = self.linear_fc2
        return fc2.forward_gelu(hidden) if isinstance(fc2, W4A8Linear) else fc2(F.gelu(hidden))

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group)
        out = self.project(x)
        if self.tp_group is not None:
            if counts is not None:
                return reduce_scatter_sequence(out, counts, self.tp_group)
            if len(out):
                before_collective("MLP reduction")
                dist.all_reduce(out, group=self.tp_group)
        return out


class MoEAttention(nn.Module):
    tp4_exchange = False

    def _video_qkv(self, video: Tensor, counts: tuple[int, ...]) -> Tensor:
        if not self.tp4_exchange:
            return self.x_qkv(gather_sequence(video, counts, self.tp_group))
        cpu_group = get_world_group().cpu_group
        with rank_local(cpu_group, "backbone video QKV"):
            return self._tp4_video_qkv(video, counts, cpu_group)

    def _tp4_video_qkv(self, video: Tensor, counts: tuple[int, ...], cpu_group: dist.ProcessGroup) -> Tensor:
        proj = self.x_qkv
        if not (
            self.tp_group is not None
            and len(counts) == 4
            and min(counts) >= 128
            and video.is_cuda
            and video.dtype == torch.bfloat16
            and isinstance(proj, W4A8Linear)
            and proj.tp_partition == "column"
            and proj.bias is None
            and proj.weight.dtype == torch.int8
            and video.size(1) == proj.inv_smooth.numel() == proj.weight.size(1)
        ):
            return proj(gather_sequence(video, counts, self.tp_group, cpu_group=cpu_group))

        with current_omni_platform.device(video.device):
            q, scale, _ = gather_rows(
                lambda: gemm._w4a8_quantize_rows(video.contiguous(), proj.inv_smooth),
                counts,
                self.tp_group,
                cpu_group=cpu_group,
            )
            out = video.new_empty((sum(counts), proj.weight.size(0)))
            gemm.int8_weight_product(q, scale.flatten(), proj.weight, proj.channel_scale, out)
        return out

    def __init__(
        self,
        hidden: int,
        heads: int,
        reference_embeddings: int,
        *,
        avatar: bool,
        last: bool,
        tp_group=None,
        quantized: bool = True,
        projections: ViduProjections = ViduProjections(),
    ):
        super().__init__()
        self.tp_group = tp_group
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.heads, self.head_dim = heads // size, hidden // heads
        self.head_start = self.heads * (dist.get_rank(tp_group) if tp_group is not None else 0)
        self._attention = build_vidu_attention(self.heads, self.head_dim, role="vidu_s3.backbone")
        linear = W4A8Linear if quantized else nn.Linear
        self.x_qkv = projections.linear("x_qkv", linear, hidden, 3 * hidden // size, dtype=torch.bfloat16)
        self.x_proj = projections.linear("x_proj", linear, hidden, hidden, dtype=torch.bfloat16)
        self.c_qkv = projections.linear("c_qkv", linear, hidden, 3 * hidden // size, dtype=torch.bfloat16)
        self.c_proj = (
            None
            if last
            else projections.linear(
                "c_proj",
                linear,
                hidden // size if avatar else hidden,
                hidden,
                dtype=torch.bfloat16,
            )
        )
        self.q_layernorm, self.k_layernorm = (
            RMSNorm(self.head_dim),
            RMSNorm(self.head_dim),
        )
        self.c_q_layernorm, self.c_k_layernorm = (
            RMSNorm(self.head_dim),
            RMSNorm(self.head_dim),
        )
        if avatar:
            self.a_qkv = projections.linear("a_qkv", linear, hidden, 3 * hidden // size, dtype=torch.bfloat16)
            self.a_proj = projections.linear("a_proj", linear, hidden // size, hidden, dtype=torch.bfloat16)
            self.a_q_layernorm, self.a_k_layernorm = (
                RMSNorm(self.head_dim),
                RMSNorm(self.head_dim),
            )
            self.r_embed = nn.Embedding(reference_embeddings, self.head_dim, dtype=torch.bfloat16)
        if tp_group is not None:
            self.x_qkv.tp_partition = self.c_qkv.tp_partition = "column"
            if avatar:
                self.a_qkv.tp_partition, self.a_proj.tp_partition = "column", "row"
                if self.c_proj is not None:
                    self.c_proj.tp_partition = "row"

    def avatar(
        self,
        video,
        audio,
        refs,
        caption,
        pos: AvatarPositions,
        history,
        *,
        caption_kv: AvatarCaptionKV | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: AvatarReferenceKV | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
        start_video: Callable[[Tensor], Tensor] | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        video_counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        audio_counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        if self.tp4_exchange:
            qkv = self._video_qkv(video, video_counts)
        else:
            video = gather_sequence(video, video_counts, self.tp_group)
        cpu_group = get_world_group().cpu_group if self.tp4_exchange else None
        audio = gather_sequence(audio, audio_counts, self.tp_group, cpu_group=cpu_group)
        if caption_kv is None:
            caption_counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = gather_sequence(caption, caption_counts, self.tp_group)
        if not self.tp4_exchange:
            qkv = self.x_qkv(video)
        q, raw_k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        aq, raw_ak, av = (x.contiguous() for x in self.a_qkv(audio).unflatten(-1, shape).unbind(-2))
        if caption_kv is None:
            cq, ck, cv = (x.contiguous() for x in self.c_qkv(caption).unflatten(-1, shape).unbind(-2))
            cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
            if caption_pending is not None:
                caption_pending.append((ck, cv))
        else:
            ck, cv = caption_kv
        identity = self.r_embed.weight[0].to(q.dtype)
        q = (
            apply_rotary(q, pos.video, norm_weight=self.q_layernorm.weight, apply_norm=True, norm_bf16_gain=True)
            + identity
        )
        k = (
            apply_rotary(raw_k, pos.video, norm_weight=self.k_layernorm.weight, apply_norm=True, norm_bf16_gain=True)
            + identity
        )
        aq = apply_rotary(aq, pos.audio, norm_weight=self.a_q_layernorm.weight, apply_norm=True, norm_bf16_gain=True)
        ak = apply_rotary(
            raw_ak, pos.audio, norm_weight=self.a_k_layernorm.weight, apply_norm=True, norm_bf16_gain=True
        )
        video_keys, video_values, audio_keys, audio_values = [], [], [], []
        if history:
            hk, hv, hak, history_audio_value = (torch.cat(parts) for parts in zip(*history))
            video_keys.append(
                apply_rotary(
                    hk, pos.history_video, norm_weight=self.k_layernorm.weight, apply_norm=True, norm_bf16_gain=True
                )
                + identity
            )
            video_values.append(hv)
            hak = apply_rotary(
                hak, pos.history_audio, norm_weight=self.a_k_layernorm.weight, apply_norm=True, norm_bf16_gain=True
            )
            video_keys.append(hak)
            video_values.append(history_audio_value)
            audio_keys.append(hak)
            audio_values.append(history_audio_value)

        ref_out = None
        if reference_kv is not None:
            rk, rv = reference_kv
            video_keys.append(rk)
            video_values.append(rv)
        elif pos.references is not None:
            ref_counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = gather_sequence(refs, ref_counts, self.tp_group)
            rq, rk, rv = (x.contiguous() for x in self.x_qkv(refs).unflatten(-1, shape).unbind(-2))
            identity = self.r_embed(pos.reference_ids).to(rk.dtype).unsqueeze(1)
            rk = (
                apply_rotary(
                    rk, pos.references, norm_weight=self.k_layernorm.weight, apply_norm=True, norm_bf16_gain=True
                )
                + identity
            )
            if reference_pending is not None:
                reference_pending.append((rk, rv))
            video_keys.append(rk)
            video_values.append(rv)
            if self.c_proj is not None:
                rq = (
                    apply_rotary(
                        rq, pos.references, norm_weight=self.q_layernorm.weight, apply_norm=True, norm_bf16_gain=True
                    )
                    + identity
                )
                # Keep each image's Q quantization boundary, as in RIST2V.
                outputs = [
                    self._attention(query[None], rk[None], rv[None])[0] for query in rq.split(pos.reference_sizes)
                ]
                ref_out = self.x_proj(heads_to_sequence(torch.cat(outputs), ref_counts, self.tp_group).flatten(1))
        video_keys.extend((k, ak, ck))
        video_values.extend((v, av, cv))
        audio_keys.extend((ak, ck))
        audio_values.extend((av, cv))
        out = self._attention(q[None], torch.cat(video_keys)[None], torch.cat(video_values)[None])
        local_video = heads_to_sequence(out[0], video_counts, self.tp_group).flatten(1)
        video_out = self.x_proj(local_video) if start_video is None else start_video(local_video)
        with rank_local(cpu_group, "Avatar audio projection"):
            out = self._attention(aq[None], torch.cat(audio_keys)[None], torch.cat(audio_values)[None])
            projected = self.a_proj(out[0].flatten(1))
        audio_out = reduce_scatter_sequence(projected, audio_counts, self.tp_group, cpu_group=cpu_group)
        caption_out = None
        if self.c_proj is not None and caption_kv is None:
            out = self._attention(cq[None], ck[None], cv[None])
            caption_out = reduce_scatter_sequence(self.c_proj(out[0].flatten(1)), caption_counts, self.tp_group)
        return video_out, audio_out, ref_out, caption_out, (raw_k, v, raw_ak, av)

    def prefill_editing(self, refs, caption, reference_ropes, reference_segment):
        shape = (self.heads, 3, self.head_dim)
        cqkv = gather_heads(self.c_qkv(caption).unflatten(-1, shape), self.tp_group)
        cq, ck, cv = (x.contiguous() for x in cqkv.unbind(-2))
        cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
        ref_queries, ref_keys, ref_values = [], [], []
        offset = 0
        for rope in reference_ropes:
            size = rope.cos.shape[0]
            rqkv = gather_heads(
                self.x_qkv(refs[offset : offset + size]).unflatten(-1, shape),
                self.tp_group,
            )
            rq, rk, rv = (x.contiguous() for x in rqkv.unbind(-2))
            rq = apply_rotary(
                rq, rope, norm_weight=self.q_layernorm.weight, apply_norm=True, norm_bf16_gain=True, fused=True
            )
            rk = apply_rotary(
                rk, rope, norm_weight=self.k_layernorm.weight, apply_norm=True, norm_bf16_gain=True, fused=True
            )
            # Segment rotations intentionally happen in BF16 after spatial RoPE.
            ref_queries.append(apply_rotary(rq, reference_segment, low_precision=True))
            ref_keys.append(apply_rotary(rk, reference_segment, low_precision=True))
            ref_values.append(rv)
            offset += size
        ref_out = caption_out = None
        if ref_keys and self.c_proj is not None:
            rq, rk, rv = (
                torch.cat(ref_queries),
                torch.cat(ref_keys),
                torch.cat(ref_values),
            )
            out = self._attention(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None])
            ref_out = self.x_proj(out[0].flatten(1))
        if self.c_proj is not None:
            out = self._attention(cq[None], ck[None], cv[None])
            caption_out = self.c_proj(out[0].flatten(1))
        rk = torch.cat(ref_keys) if ref_keys else ck[:0]
        rv = torch.cat(ref_values) if ref_values else cv[:0]
        band = slice(self.head_start, self.head_start + self.heads)
        return (
            ref_out,
            caption_out,
            EditingConditions(
                rk[:, band].contiguous(),
                rv[:, band].contiguous(),
                ck[:, band].contiguous(),
                cv[:, band].contiguous(),
            ),
        )

    def editing(
        self,
        video,
        source,
        conditions: EditingConditions,
        pos: EditingPositions,
        history: EditingHistory,
        cache_sink: bool,
        *,
        workspace: EditingAttentionWorkspace | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        qkv = self._video_qkv(video, counts)
        q, k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        normalized_k = self.k_layernorm(k)
        q = apply_rotary(
            q, pos.video, norm_weight=self.q_layernorm.weight, apply_norm=True, norm_bf16_gain=True, fused=True
        )
        k = apply_rotary(normalized_k, pos.video, fused=True)
        if source is not None:
            qkv = self._video_qkv(source, counts)
            sq, sk, sv = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
            del qkv
            sq = apply_rotary(
                sq, pos.video, norm_weight=self.q_layernorm.weight, apply_norm=True, norm_bf16_gain=True, fused=True
            )
            sk = apply_rotary(
                sk, pos.video, norm_weight=self.k_layernorm.weight, apply_norm=True, norm_bf16_gain=True, fused=True
            )
            sq = apply_rotary(sq, pos.source_segment, low_precision=True)
            sk = apply_rotary(sk, pos.source_segment, low_precision=True)
        if source is None:
            # The first evaluation wrote the source slots; only replace target K/V.
            kv = workspace["kv"]
            start = sum(len(key) for key, _ in history)
            kv[0][start : start + len(k)].copy_(k)
            kv[1][start : start + len(v)].copy_(v)
        else:
            keys, values = history_parts(history, pos)
            keys.extend((k, sk, conditions.reference_key, conditions.caption_key))
            values.extend((v, sv, conditions.reference_value, conditions.caption_value))
            kv = torch.cat(keys), torch.cat(values)
            if workspace is not None:
                workspace["kv"] = kv
        out = self._attention(q[None], kv[0][None], kv[1][None])
        del kv
        video_out = self.x_proj(heads_to_sequence(out[0], counts, self.tp_group).flatten(1))
        source_out = None
        if source is not None and self.c_proj is not None:
            out = self._attention(sq[None], sk[None], sv[None])
            source_out = self.x_proj(heads_to_sequence(out[0], counts, self.tp_group).flatten(1))
        return video_out, source_out, (k if cache_sink else normalized_k, v)


class MoEBlock(ViduS3BackboneBlock):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        ffn: int,
        condition_ffn: int,
        num_experts: int,
        expert_hidden_size: int,
        top_k: int,
        reference_embeddings: int,
        avatar: bool,
        first: bool,
        last: bool,
        tp_group=None,
        quantized: bool = True,
        projections: ViduProjections = ViduProjections(),
    ):
        super().__init__()
        self.last = last
        self.tp_group = tp_group
        self.x_adamod, self.c_adamod = (
            AdaLN(hidden, dtype=torch.bfloat16),
            AdaLN(hidden, dtype=torch.bfloat16),
        )
        self.norm = RMSNorm(hidden, affine=False)
        self.self_attention = MoEAttention(
            hidden,
            heads,
            reference_embeddings,
            avatar=avatar,
            last=last,
            tp_group=tp_group,
            quantized=quantized,
            projections=projections.child("self_attention"),
        )
        if first:
            self.x_mlp = MLP(
                hidden, ffn, tp_group if avatar else None, quantized=quantized, projections=projections.child("x_mlp")
            )
        else:
            self.x_mlp = MoE(
                hidden,
                num_experts,
                expert_hidden_size,
                top_k,
                tp_group,
                quantized=quantized,
                projections=projections.child("x_mlp"),
            )
        self.c_mlp = (
            None
            if last
            else MLP(hidden, condition_ffn, tp_group, quantized=quantized, projections=projections.child("c_mlp"))
        )
        self.a_adamod = AdaLN(hidden, dtype=torch.bfloat16) if avatar else None
        if avatar:
            self.a_mlp = MLP(
                hidden, condition_ffn, tp_group, quantized=quantized, projections=projections.child("a_mlp")
            )

    def avatar(
        self,
        video,
        audio,
        refs,
        caption,
        step: int,
        pos,
        history,
        *,
        caption_kv: AvatarCaptionKV | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: AvatarReferenceKV | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        ref_input = refs
        if pos.references is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            ref_input = self.norm(refs) * rs
        video_counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        if (
            caption_kv is not None
            and pos.references is None
            and isinstance(self.x_mlp, MoE)
            and self.x_mlp.can_split(video, video_counts)
            and pos.audio.cos.shape[0] == BODY_AUDIO
        ):
            cpu_group = get_world_group().cpu_group
            work = None
            gathered = None

            def start_video(local_video: Tensor) -> Tensor:
                nonlocal work, gathered
                with rank_local(cpu_group, "Avatar video gather preparation"):
                    updated = video + self.norm(self.self_attention.x_proj(local_video)) * xg
                    local = (self.norm(updated) * xms).contiguous()
                    gathered = local.new_empty((sum(video_counts), local.size(1)))
                work = dist.all_gather_into_tensor(gathered, local, group=self.tp_group, async_op=True)
                return updated

            try:
                with tp4_step(cpu_group, "Avatar attention"):
                    updated, ax, _, _, current = self.self_attention.avatar(
                        self.norm(video) * xs,
                        self.norm(audio) * audio_attn_scale,
                        ref_input,
                        None,
                        pos,
                        history,
                        caption_kv=caption_kv,
                        caption_pending=caption_pending,
                        reference_kv=reference_kv,
                        reference_pending=reference_pending,
                        start_video=start_video,
                    )
                with rank_local(cpu_group, "Avatar audio preparation"):
                    audio = audio + self.norm(ax) * ag
                    audio_in = self.norm(audio) * ams
            finally:
                if work is not None:
                    work.wait()
            assert gathered is not None
            weights, indices = self.x_mlp.router(gathered, cpu_group=cpu_group)
            audio_counts = sequence_counts(BODY_AUDIO, self.tp_group)
            out, partial = split_experts(
                self.x_mlp.run_experts,
                self.tp_group,
                gathered,
                weights,
                indices,
                cpu_group=cpu_group,
                audio=(audio_in, audio_counts, self.a_mlp.project),
            )
            assert partial is not None
            audio_out = reduce_scatter_sequence(partial, audio_counts, self.tp_group, cpu_group=cpu_group)
            video = updated + self.norm(out) * xmg
            audio = audio + self.norm(audio_out) * amg
            return video, audio, refs, caption, current

        vx, ax, rx, cx, current = self.self_attention.avatar(
            self.norm(video) * xs,
            self.norm(audio) * audio_attn_scale,
            ref_input,
            self.norm(caption) * cs if caption_kv is None else None,
            pos,
            history,
            caption_kv=caption_kv,
            caption_pending=caption_pending,
            reference_kv=reference_kv,
            reference_pending=reference_pending,
        )
        if rx is not None:
            refs = refs + self.norm(rx) * rg
            counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * rms, counts)) * rmg
        video = video + self.norm(vx) * xg
        video = video + self.norm(self.x_mlp(self.norm(video) * xms, video_counts)) * xmg
        audio = audio + self.norm(ax) * ag
        counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams, counts)) * amg
        if not self.last and caption_kv is None:
            caption = caption + self.norm(cx) * cg
            counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms, counts)) * cmg
        return video, audio, refs, caption, current

    def prefill_editing(self, refs, caption, reference_ropes, reference_segment):
        ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm(refs) * ss,
            self.norm(caption) * cs,
            reference_ropes,
            reference_segment,
        )
        if rx is not None:
            refs = refs + self.norm(rx) * sg
            # Every TP rank keeps the full reference stream, so the experts add
            # their replicas instead of exchanging rows.
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * sms)) * smg
        if not self.last:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return refs, caption, conditions

    def editing(
        self,
        video,
        source,
        step: int,
        conditions,
        pos,
        history,
        cache_sink,
        *,
        workspace: EditingAttentionWorkspace | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        if source is not None:
            ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        vx, sx, current = self.self_attention.editing(
            self.norm(video) * xs,
            self.norm(source) * ss if source is not None else None,
            conditions,
            pos,
            history,
            cache_sink,
            workspace=workspace,
        )
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video = video + self.norm(vx) * xg
        if self.last:
            video = video + self.norm(self.x_mlp(self.norm(video) * xms, counts)) * xmg
        elif source is None:
            x_in = self.norm(video) * xms
            x_out = self.x_mlp.editing_targets(x_in, counts) if isinstance(self.x_mlp, MoE) else self.x_mlp(x_in)
            video = video + self.norm(x_out) * xmg
        else:
            source = source + self.norm(sx) * sg
            x_in, s_in = self.norm(video) * xms, self.norm(source) * sms
            paired_counts = tuple(2 * count for count in counts)
            x_out, s_out = self.x_mlp(torch.cat((x_in, s_in)), paired_counts).split((len(video), len(source)))
            video = video + self.norm(x_out) * xmg
            source = source + self.norm(s_out) * smg
        return video, source, current
