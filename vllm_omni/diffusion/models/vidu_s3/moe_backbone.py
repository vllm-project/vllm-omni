# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/moe_backbone.py).
"""BF16 and W4A8 Pro inference with synchronous sequence and tensor parallelism."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, TypedDict

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState
from vllm_omni.platforms import current_omni_platform

from .kernels.fused import pro_add_rms_norm_mul, pro_rms_norm, pro_rms_norm_mul
from .kernels.gemm import dense_bucket_splits
from .kernels.moe_gemm import ExpertRouting, dispatch, expert_tuning_rows
from .kernels.rope import RotaryPhases, apply_rotary, temporal_rotary, video_rotary
from .kernels.shuffle_weighted_sum import shuffle_weighted_sum
from .kv_history import BODY_AUDIO, BODY_FRAMES, CACHE_FRAME_LIMITS, HEAD_AUDIO, ViduS3PagedHistory
from .layers import (
    AdaLN,
    CaptionEmbedding,
    GroupedW4A8Linear,
    TimestepEmbedding,
    ViduS3BackboneBlock,
    W4A8Linear,
    move_adaln_to_device,
)
from .utils import (
    ViduS3AvatarBackboneRequest,
    ViduS3EditingBackboneRequest,
    ascend_fast_mode,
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


class AvatarConditions(NamedTuple):
    ref_key: Tensor | None
    ref_value: Tensor | None
    audio_key: Tensor
    audio_value: Tensor
    history_audio_key: Tensor | None
    history_audio_value: Tensor | None
    caption_key: Tensor
    caption_value: Tensor


class PreparedProKV(NamedTuple):
    key: Tensor
    value: Tensor
    current_start: int
    current_len: int
    source_start: int = 0
    source_len: int = 0


class ViduS3MoEBackbone(nn.Module):
    """One causal Pro chunk per request; runtime cache sizes count latent frames."""

    pro_graph: GraphedForward | None = None
    _active_prepared_kv: tuple[PreparedProKV, ...] | None = None
    _kv_buf_gen: int = 0
    _pro_static_kv_bufs: tuple[tuple[Tensor, Tensor], ...] | None = None
    _pro_static_kv_cap: int = 0
    _pro_static_kv_head_shape: tuple[int, int, torch.dtype, torch.device] | None = None
    _pro_edit_static_kv_bufs: tuple[tuple[Tensor, Tensor], ...] | None = None
    _pro_edit_static_kv_cap: int = 0
    _pro_edit_static_kv_head_shape: tuple[int, int, torch.dtype, torch.device] | None = None

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        tp_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Pro requires BF16 activations")
        self.task, self.dtype = task, torch.bfloat16
        self.device = resolve_gpu_device(device)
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
                    tp_group=tp_group,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(hidden, config["video_channels"])
        tp_rank = dist.get_rank(tp_group) if tp_group is not None else 0
        load_weights(self, self.path, tp_rank=tp_rank, tp_size=tp_size)
        if ascend_fast_mode(self.device):
            from vllm_omni.platforms.npu.models.vidu_s3 import load_native_w4_cache

            load_native_w4_cache(self, self.path, tp_rank=tp_rank, tp_size=tp_size)

        precompute_device = self.device if ascend_fast_mode(self.device) else torch.device("cpu")
        if precompute_device.type == "npu":
            move_adaln_to_device(self.device, self.timestep_embed, (*self.vidu_blocks, self.final_layer))
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            times = torch.tensor(self.timesteps, dtype=torch.float32, device="cpu")
            self.timestep_indices = {time: index for index, time in enumerate(times.tolist())}
            embeddings = tuple(
                self.timestep_embed(time.reshape(1).to(device=precompute_device, dtype=self.dtype)) for time in times
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.to(self.device, non_blocking=precompute_device.type == "npu").eval().requires_grad_(False)
        for block in self.vidu_blocks:
            if isinstance(getattr(block, "x_mlp", None), MoE):
                block.x_mlp.router.refresh_fp32_gate()
        if backend == "w4a8" and current_omni_platform.is_cuda():
            # The video-stream projections are the large dense products; a
            # cuBLAS INT8 product on the expanded weight gives the same bits.
            for block in self.vidu_blocks:
                block.self_attention.x_qkv.use_int8_weight()
                block.self_attention.x_proj.use_int8_weight()
        self.reset()

    def _uses_native_moe_blocks(self) -> bool:
        return bool(self.vidu_blocks) and all(isinstance(block, MoEBlock) for block in self.vidu_blocks)

    def _release_static_kv_bufs(self) -> None:
        self._pro_static_kv_bufs = None
        self._pro_static_kv_cap = 0
        self._pro_static_kv_head_shape = None
        self._pro_edit_static_kv_bufs = None
        self._pro_edit_static_kv_cap = 0
        self._pro_edit_static_kv_head_shape = None
        self._kv_buf_gen += 1

    def release_captured_graphs(self) -> None:
        """Drop captured CUDA graphs and reusable scratch KV pools."""
        if self.pro_graph is not None:
            self.pro_graph.clear()
        self._active_prepared_kv = None
        self._release_static_kv_bufs()

    def to(self, *args, **kwargs):
        result = super().to(*args, **kwargs)
        param = next(self.parameters(), None)
        if param is None:
            param = next(self.buffers(), None)
        if param is not None and param.device.type == "cpu":
            result.release_captured_graphs()
        return result

    def enable_cuda_graph(self) -> None:
        """Enable CUDA-graph capture for steady Pro chunk denoising steps."""
        graph_cls = current_omni_platform.get_graphed_forward_cls()
        num_steps = max(1, len(getattr(self, "timesteps", (0.0, 0.75, 0.953125, 1.0))) - 1)
        max_chunks = max(4, getattr(self, "cache_frames", 19) + 2)
        self.pro_graph = graph_cls(
            self._pro_step_graphed,
            device=self.device,
            max_entries=max(32, max_chunks * num_steps),
            group=self.tp_group,
            name=f"vidu-s3-pro-{self.task}",
        )

    def reset(self) -> None:
        self.history = tuple(() for _ in self.vidu_blocks)
        self.chunk_index = 0
        self.generator = self.grid = self.prompt = None
        self.caption_cache: list[AvatarCaptionKV] = []
        self.avatar_reference_inputs: tuple[Tensor, ...] | None = None
        self.avatar_reference_cache: list[AvatarReferenceKV] = []
        self.references = ()
        self.static_conditions = ()
        self._active_prepared_kv = None
        if self.pro_graph is None:
            self._release_static_kv_bufs()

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
        if self.device.type != "cuda":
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
                same_refs = (
                    not prefill
                    and self.avatar_reference_inputs is not None
                    and len(request.references) == len(self.avatar_reference_inputs)
                    and all(a is b for a, b in zip(request.references, self.avatar_reference_inputs))
                )
                reference_cache = self.avatar_reference_cache if same_refs else []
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
                reference_cache=reference_cache,
                paged=paged,
            )
            video = head
        elif self._uses_native_moe_blocks():
            video = self._infer_chunk_fast(
                frames=frames,
                height=height,
                width=width,
                channels=channels,
                prompt=prompt,
                audio=audio,
                source=source,
                references=refs,
                avatar=avatar,
                clean_sink=avatar and self.chunk_index <= (self.sink_frames - 1) // frames,
                caption_cache=caption_cache,
                reference_cache=reference_cache,
                paged=paged,
            )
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
            self._commit_chunk(pending, paged)
        return velocity

    def _commit_chunk(self, pending: tuple, paged: ViduS3PagedHistory | None) -> None:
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

    def _trim_unpaged_history(
        self,
        pending: list[tuple],
        cached_frames: list[int] | tuple[int, ...],
        past_frames: int,
        frames: int,
    ) -> list[tuple]:
        total, start, keep = past_frames + frames, 0, []
        for i, count in enumerate((*cached_frames, frames)):
            if total > self.cache_frames and start >= self.sink_frames:
                total -= count
            else:
                keep.append(i)
            start += count
        return [tuple(history[i] for i in keep) for history in pending]

    def _ensure_static_kv_bufs(
        self,
        attr_prefix: str,
        ref_t: Tensor,
        total: int,
        min_capacity: int,
    ) -> tuple[tuple[Tensor, Tensor], ...]:
        cap_needed = max(total, min_capacity)
        head_shape = (ref_t.shape[1], ref_t.shape[2], ref_t.dtype, ref_t.device)
        bufs = getattr(self, f"{attr_prefix}_bufs")
        cap = getattr(self, f"{attr_prefix}_cap")
        prev_shape = getattr(self, f"{attr_prefix}_head_shape")
        if bufs is None or cap < cap_needed or prev_shape != head_shape:
            if self.pro_graph is not None and bufs is not None:
                self.pro_graph.clear()
            setattr(self, f"{attr_prefix}_bufs", None)
            kv_shape = (cap_needed, ref_t.shape[1], ref_t.shape[2])
            with torch.inference_mode(False), torch.no_grad():
                bufs = tuple(
                    (
                        torch.empty(kv_shape, device=ref_t.device, dtype=ref_t.dtype),
                        torch.empty(kv_shape, device=ref_t.device, dtype=ref_t.dtype),
                    )
                    for _ in self.vidu_blocks
                )
            setattr(self, f"{attr_prefix}_bufs", bufs)
            setattr(self, f"{attr_prefix}_cap", cap_needed)
            setattr(self, f"{attr_prefix}_head_shape", head_shape)
            self._kv_buf_gen += 1
        return bufs

    def _prepare_reusable_avatar_kv(
        self,
        conditions: Sequence[AvatarConditions],
        histories: Sequence[Sequence[tuple[Tensor, Tensor, Tensor, Tensor]]],
        history_video_rope: RotaryPhases,
        current_len: int,
        *,
        min_capacity: int,
    ) -> tuple[PreparedProKV, ...]:
        first_cond = conditions[0]
        first_hist = histories[0]
        hist_v_len = sum(len(entry[0]) for entry in first_hist)
        hist_a_len = 0 if first_cond.history_audio_key is None else first_cond.history_audio_key.shape[0]
        ref_len = 0 if first_cond.ref_key is None else first_cond.ref_key.shape[0]
        total = (
            hist_v_len
            + hist_a_len
            + ref_len
            + current_len
            + first_cond.audio_key.shape[0]
            + first_cond.caption_key.shape[0]
        )
        bufs = self._ensure_static_kv_bufs("_pro_static_kv", first_cond.audio_key, total, min_capacity)
        return tuple(
            block.self_attention.prepare_static_avatar_kv(
                cond,
                hist,
                history_video_rope,
                current_len,
                buffers=(buf[0].narrow(0, 0, total), buf[1].narrow(0, 0, total)),
            )
            for block, cond, hist, buf in zip(self.vidu_blocks, conditions, histories, bufs, strict=True)
        )

    def _prepare_reusable_editing_kv(
        self,
        histories: Sequence[EditingHistory],
        pos: EditingPositions,
        current_len: int,
        *,
        min_capacity: int,
    ) -> tuple[PreparedProKV, ...]:
        first_cond = self.static_conditions[0]
        first_hist = histories[0]
        hist_len = sum(key.shape[0] for key, _ in first_hist)
        total = hist_len + 2 * current_len + first_cond.reference_key.shape[0] + first_cond.caption_key.shape[0]
        bufs = self._ensure_static_kv_bufs("_pro_edit_static_kv", first_cond.caption_key, total, min_capacity)
        return tuple(
            block.self_attention.prepare_static_editing_kv(
                cond,
                hist,
                pos,
                current_len,
                buffers=(buf[0].narrow(0, 0, total), buf[1].narrow(0, 0, total)),
            )
            for block, cond, hist, buf in zip(self.vidu_blocks, self.static_conditions, histories, bufs, strict=True)
        )

    def _prepare_avatar_chunk_state(
        self,
        *,
        frames: int,
        height: int,
        width: int,
        prompt: Tensor | None,
        audio: Tensor,
        references: tuple[Tensor, ...],
        caption_kv: list[AvatarCaptionKV] | None,
        caption_pending: list[AvatarCaptionKV] | None,
        reference_kv: list[AvatarReferenceKV] | None,
        reference_pending: list[AvatarReferenceKV] | None,
        paged: ViduS3PagedHistory | None,
    ):
        head_dim = self.patch_embed[0].out_features // self.num_heads
        reference_grids = tuple(tuple(ref.shape[2:]) for ref in references) if reference_kv is None else ()
        with torch.autocast(self.device.type, enabled=False):
            refs_tokens = torch.empty((0, self.patch_embed[0].out_features), device=self.device, dtype=self.dtype)
            if reference_grids:
                ref_raw = torch.cat([ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references])
                refs_tokens = self.patch_embed(ref_raw.to(self.device, self.dtype))
            caption_tokens = self.c_embed(prompt.to(self.device, self.dtype)) if caption_kv is None else None
            histories = self.history if paged is None else paged.layers
            cached = histories[0]
            cached_frames = [len(key) // (height * width) for key, _, _, _ in cached]
            past_frames = sum(cached_frames)
            past_audio = sum(len(key) for _, _, key, _ in cached)
            audio_length = audio.shape[-1]
            audio_tokens = self.a_embed(audio[0].T.to(self.device, self.dtype))
            cap_len = len(prompt) if prompt is not None else caption_kv[0][0].shape[0]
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
                cap_len,
            )
            conditions: list[AvatarConditions] = []
            new_audio: list[tuple[Tensor, Tensor]] = []
            for i, (block, history) in enumerate(zip(self.vidu_blocks, histories, strict=True)):
                audio_tokens, refs_tokens, caption_tokens, cond, cur_audio = block.prepare_avatar_conditions(
                    audio_tokens,
                    refs_tokens,
                    caption_tokens,
                    pos,
                    history,
                    caption_kv=None if caption_kv is None else caption_kv[i],
                    caption_pending=caption_pending,
                    reference_kv=None if reference_kv is None else reference_kv[i],
                    reference_pending=reference_pending,
                )
                conditions.append(cond)
                new_audio.append(cur_audio)
            curr_tokens = frames * height * width
            max_curr_tokens = max(curr_tokens, BODY_FRAMES * height * width)
            max_audio_len = max(audio_length, BODY_AUDIO)
            max_hist_audio = HEAD_AUDIO + (self.cache_frames // BODY_FRAMES + 1) * BODY_AUDIO
            ref_tokens_cap = int(reference_kv[0][0].shape[0]) if reference_kv is not None else sum(pos.reference_sizes)
            # Eager and graphed runs both size the scratch KV for the fullest
            # window up front: the pipeline budgets that capacity, and growing
            # it chunk by chunk would leave smaller cached blocks behind.
            min_cap = (
                self.cache_frames * (height * width)
                + max_hist_audio
                + ref_tokens_cap
                + max_curr_tokens
                + max_audio_len
                + cap_len
            )
            prepared_kv = self._prepare_reusable_avatar_kv(
                conditions, histories, pos.history_video, curr_tokens, min_capacity=min_cap
            )
        return pos, histories, cached_frames, past_frames, new_audio, prepared_kv

    def _avatar_step_static(
        self,
        video: Tensor,
        step: int,
        prepared_kv: Sequence[PreparedProKV],
        video_rope: RotaryPhases,
        video_counts: tuple[int, ...],
        *,
        write: bool,
    ) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], ...]]:
        frames, height, width = video.shape[2:]
        tokens = video[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype).contiguous()
        x = self.patch_embed(split_sequence(tokens, self.tp_group))
        saved: list[tuple[Tensor, Tensor]] = []
        for block, static_kv in zip(self.vidu_blocks, prepared_kv, strict=True):
            x, video_kv = block.avatar_video(
                x,
                step,
                video_rope,
                static_kv,
                video_counts=video_counts,
                write=write,
            )
            if write:
                saved.append(video_kv)
        result = self.final_layer(x, step)
        if self.tp_group is not None:
            result = gather_sequence(result, video_counts, self.tp_group)
        velocity = result.float().reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return velocity, tuple(saved)

    def _editing_step_static(
        self,
        video: Tensor,
        source: Tensor | None,
        step: int,
        prepared_kv: Sequence[PreparedProKV],
        pos: EditingPositions,
        video_counts: tuple[int, ...],
        *,
        cache_sink: bool,
        write: bool,
    ) -> tuple[Tensor, tuple[EditingKV, ...]]:
        frames, height, width = video.shape[2:]
        tokens = video[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype).contiguous()
        x = self.patch_embed(split_sequence(tokens, self.tp_group))
        src_x = None
        if source is not None:
            src_tokens = source[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype).contiguous()
            src_x = self.patch_embed(split_sequence(src_tokens, self.tp_group))
        saved: list[EditingKV] = []
        for block, static_kv in zip(self.vidu_blocks, prepared_kv, strict=True):
            x, src_x, current = block.editing_static(
                x,
                src_x,
                step,
                static_kv,
                pos,
                video_counts=video_counts,
                cache_sink=cache_sink,
                write=write,
            )
            if write:
                saved.append(current)
        if self.tp_group is not None:
            x = gather_sequence(x, video_counts, self.tp_group)
        result = self.final_layer(x, step)
        velocity = result.float().reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return velocity, tuple(saved)

    def _pro_step_graphed(
        self,
        *,
        video: Tensor,
        source: Tensor | None,
        step: int,
        video_rope: RotaryPhases,
        source_segment: RotaryPhases | None,
        video_counts: tuple[int, ...],
        cache_sink: bool,
        write: bool,
    ):
        prepared_kv = self._active_prepared_kv
        assert prepared_kv is not None
        if self.task == "avatar":
            return self._avatar_step_static(video, step, prepared_kv, video_rope, video_counts, write=write)
        assert source_segment is not None
        pos = EditingPositions(video_rope, video_rope, source_segment, 0)
        return self._editing_step_static(
            video,
            source,
            step,
            prepared_kv,
            pos,
            video_counts,
            cache_sink=cache_sink,
            write=write,
        )

    def _infer_chunk_fast(
        self,
        *,
        frames: int,
        height: int,
        width: int,
        channels: int,
        prompt: Tensor | None,
        audio: Tensor | None,
        source: Tensor | None,
        references: tuple[Tensor, ...],
        avatar: bool,
        clean_sink: bool,
        caption_cache: list[AvatarCaptionKV] | None,
        reference_cache: list[AvatarReferenceKV] | None,
        paged: ViduS3PagedHistory | None,
    ) -> Tensor:
        noise = torch.randn(
            (frames * height * width, channels),
            generator=self.generator,
            device="cpu",
            dtype=torch.float32,
        )
        video = noise.to(self.device).reshape(1, frames, height, width, channels).permute(0, 4, 1, 2, 3)
        video_counts = sequence_counts(frames * height * width, self.tp_group)
        if avatar:
            pos, histories, cached_frames, past_frames, new_audio, prepared_kv = self._prepare_avatar_chunk_state(
                frames=frames,
                height=height,
                width=width,
                prompt=prompt,
                audio=audio,
                references=references,
                caption_kv=caption_cache or None,
                caption_pending=caption_cache if caption_cache is not None and not caption_cache else None,
                reference_kv=reference_cache or None,
                reference_pending=reference_cache if reference_cache is not None and not reference_cache else None,
                paged=paged,
            )
            use_graph = self.pro_graph is not None and self.pro_graph.enabled and not clean_sink
            kv_sig = (
                int(prepared_kv[0].key.shape[0]),
                prepared_kv[0].current_start,
                prepared_kv[0].current_len,
                self._kv_buf_gen,
                video_counts,
            )
            self._active_prepared_kv = prepared_kv if use_graph else None
            try:
                with torch.autocast(self.device.type, enabled=False):
                    saved_video = ()
                    for step in range(len(self.timesteps) - 1, 0, -1):
                        t = self.timesteps[step]
                        next_t = self.timesteps[step - 1]
                        write = (next_t == 0.0) and not clean_sink
                        if use_graph:
                            velocity, saved_video = self.pro_graph(
                                video=video,
                                source=None,
                                step=step,
                                video_rope=pos.video,
                                source_segment=None,
                                video_counts=video_counts,
                                cache_sink=False,
                                write=write,
                                variant=("avatar", step, False, False, write, kv_sig),
                                keep_alive=(self._pro_static_kv_bufs, prepared_kv),
                            )
                        else:
                            velocity, saved_video = self._avatar_step_static(
                                video,
                                step,
                                prepared_kv,
                                pos.video,
                                video_counts,
                                write=write,
                            )
                        video = video + (next_t - t) * velocity
                    if clean_sink:
                        _, saved_video = self._avatar_step_static(
                            video,
                            0,
                            prepared_kv,
                            pos.video,
                            video_counts,
                            write=True,
                        )
            finally:
                self._active_prepared_kv = None
            pending_chunk = [
                (*hist, (*vid_kv, *aud_kv)) if paged is None else (*vid_kv, *aud_kv)
                for hist, vid_kv, aud_kv in zip(histories, saved_video, new_audio, strict=True)
            ]
            if paged is None:
                pending_chunk = self._trim_unpaged_history(pending_chunk, cached_frames, past_frames, frames)
            self._commit_chunk(tuple(pending_chunk), paged)
            return video

        head_dim = self.patch_embed[0].out_features // self.num_heads
        with torch.autocast(self.device.type, enabled=False):
            if not self.static_conditions:
                refs = torch.empty((0, self.patch_embed[0].out_features), device=self.device, dtype=self.dtype)
                if references:
                    ref_tokens = torch.cat([ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references])
                    refs = self.patch_embed(ref_tokens.to(self.device, self.dtype))
                caption = self.c_embed(prompt.to(self.device, self.dtype))
                reference_grids = tuple(tuple(ref.shape[2:]) for ref in references)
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
            histories = self.history if paged is None else paged.layers
            pos = self.editing_positions(frames, height, width, len(histories[0]))
            cache_sink = self.chunk_index < self.sink_frames
            curr_tokens = frames * height * width
            min_cap = (
                (self.cache_frames + 2) * curr_tokens
                + self.static_conditions[0].reference_key.shape[0]
                + self.static_conditions[0].caption_key.shape[0]
            )
            prepared_kv = self._prepare_reusable_editing_kv(histories, pos, curr_tokens, min_capacity=min_cap)
            use_graph = self.pro_graph is not None and self.pro_graph.enabled and not cache_sink
            kv_sig = (
                int(prepared_kv[0].key.shape[0]),
                prepared_kv[0].current_start,
                prepared_kv[0].current_len,
                prepared_kv[0].source_start,
                prepared_kv[0].source_len,
                self._kv_buf_gen,
                video_counts,
            )
            self._active_prepared_kv = prepared_kv if use_graph else None
            try:
                saved_editing = ()
                for evaluation, step in enumerate(range(len(self.timesteps) - 1, 0, -1)):
                    t = self.timesteps[step]
                    next_t = self.timesteps[step - 1]
                    write = next_t == 0.0
                    src_step = source if evaluation == 0 else None
                    if use_graph:
                        velocity, saved_editing = self.pro_graph(
                            video=video,
                            source=src_step,
                            step=step,
                            video_rope=pos.video,
                            source_segment=pos.source_segment,
                            video_counts=video_counts,
                            cache_sink=cache_sink,
                            write=write,
                            variant=("editing", step, src_step is not None, cache_sink, write, kv_sig),
                            keep_alive=(self._pro_edit_static_kv_bufs, prepared_kv),
                        )
                    else:
                        velocity, saved_editing = self._editing_step_static(
                            video,
                            src_step,
                            step,
                            prepared_kv,
                            pos,
                            video_counts,
                            cache_sink=cache_sink,
                            write=write,
                        )
                    video = video + (next_t - t) * velocity
            finally:
                self._active_prepared_kv = None
            self._commit_chunk(saved_editing, paged)
            return video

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
        if (
            self.task == "avatar"
            and save_kv
            and frames == 1
            and editing_window is None
            and self._uses_native_moe_blocks()
        ):
            pos, histories, cached_frames, past_frames, new_audio, prepared_kv = self._prepare_avatar_chunk_state(
                frames=frames,
                height=height,
                width=width,
                prompt=prompt,
                audio=audio,
                references=references,
                caption_kv=caption_kv,
                caption_pending=caption_pending,
                reference_kv=reference_kv,
                reference_pending=reference_pending,
                paged=paged,
            )
            with torch.autocast(self.device.type, enabled=False):
                velocity, saved_video = self._avatar_step_static(
                    video,
                    step,
                    prepared_kv,
                    pos.video,
                    sequence_counts(frames * height * width, self.tp_group),
                    write=True,
                )
            pending_chunk = [
                (*hist, (*vid_kv, *aud_kv)) if paged is None else (*vid_kv, *aud_kv)
                for hist, vid_kv, aud_kv in zip(histories, saved_video, new_audio, strict=True)
            ]
            if paged is None:
                pending_chunk = self._trim_unpaged_history(pending_chunk, cached_frames, past_frames, frames)
            return velocity, tuple(pending_chunk)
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
                    pending = self._trim_unpaged_history(pending, cached_frames, past_frames, frames)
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
        return pro_rms_norm(x, self.weight)


class Router(nn.Module):
    def __init__(self, hidden: int, experts: int, top_k: int, tp_group=None):
        super().__init__()
        self.tp_group = tp_group
        size = 1 if tp_group is None else dist.get_world_size(tp_group)
        self.proj = nn.Linear(hidden, hidden // size, bias=False, dtype=torch.bfloat16)
        self.gate = nn.Linear(hidden // size, experts, bias=False, dtype=torch.bfloat16)
        if tp_group is not None:
            self.proj.tp_partition, self.gate.tp_partition = "column", "row"
        self.register_buffer("expert_bias", torch.empty(experts, dtype=torch.float32))
        self.register_buffer("_gate_fp32", None, persistent=False)
        self._gate_fp32_version: tuple[int, int] | None = None
        self.top_k = top_k

    def _gate_cache_key(self) -> tuple[int, int]:
        w = self.gate.weight
        return (-1 if w.is_inference() else w._version, w.data_ptr())

    def refresh_fp32_gate(self) -> Tensor:
        with torch.inference_mode(False), torch.no_grad():
            gate_w = self.gate.weight.detach().float().clone()
        self._gate_fp32 = gate_w
        self._gate_fp32_version = self._gate_cache_key()
        return gate_w

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = F.gelu(self.proj(x))
        gate_w = self._gate_fp32
        w = self.gate.weight
        key = self._gate_cache_key()
        if gate_w is None or gate_w.device != w.device or self._gate_fp32_version != key:
            gate_w = self.refresh_fp32_gate()
        logits = F.linear(features.float(), gate_w)
        if self.tp_group is not None:
            dist.all_reduce(logits, group=self.tp_group)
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
    def __init__(
        self,
        hidden: int,
        experts: int,
        expert_hidden: int,
        top_k: int,
        tp_group=None,
        *,
        quantized: bool = True,
    ):
        super().__init__()
        self.tp_group = tp_group
        self.router = Router(hidden, experts, top_k, tp_group)
        if tp_group is not None:
            size = dist.get_world_size(tp_group)
            expert_hidden = _local_ffn_width(expert_hidden, size, quantized)
        self.experts = GroupedMLP(experts, hidden, expert_hidden, quantized=quantized)
        if tp_group is not None:
            self.experts.linear_fc1.tp_partition = "column"
            self.experts.linear_fc2.tp_partition = "row"

    def run_experts(self, x: Tensor, weights: Tensor, indices: Tensor) -> Tensor:
        total_experts = self.router.gate.out_features
        routing = dispatch(indices, total_experts)
        values = self.experts(x, routing)
        output = values.new_empty((x.shape[0], values.shape[1]))
        shuffle_weighted_sum(values, output, routing.reverse_indices, weights)
        return output

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group)
        if len(x) == 0:
            return x
        weights, indices = self.router(x)
        partial = self.run_experts(x, weights, indices)
        if counts is not None:
            return reduce_scatter_sequence(partial, counts, self.tp_group)
        # Replicated rows: every TP rank holds this token stream in full, so the
        # experts' partial sums are added instead of scattered back.
        if self.tp_group is not None:
            dist.all_reduce(partial, group=self.tp_group)
        return partial


class GroupedBF16Linear(nn.Module):
    """Released expert matrices are stored as [expert, input, output] on each TP rank."""

    def __init__(self, experts: int, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, in_features, out_features, dtype=torch.bfloat16))

    def forward(self, x: Tensor, routing: ExpertRouting, *, gather: bool = False) -> Tensor:
        if gather:
            x = x.index_select(0, routing.token_indices.long())
        if not x.shape[0]:
            return x.new_empty((0, self.weight.shape[-1]))
        if x.device.type == "npu":
            from vllm_omni.platforms.npu.models.vidu_s3 import grouped_bf16_linear

            return grouped_bf16_linear(x, self.weight, routing.row_offsets)
        offsets = routing.row_offsets.tolist()
        output = x.new_empty((x.shape[0], self.weight.shape[-1]))
        for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
            if start < end:
                output[start:end] = x[start:end] @ self.weight[expert]
        return output


class GroupedMLP(nn.Module):
    def __init__(self, experts: int, hidden: int, ffn: int, *, quantized: bool = True):
        super().__init__()
        linear = GroupedW4A8Linear if quantized else GroupedBF16Linear
        self.linear_fc1 = linear(experts, hidden, ffn)
        self.linear_fc2 = linear(experts, ffn, hidden)

    def forward(self, x: Tensor, routing: ExpertRouting) -> Tensor:
        hidden = self.linear_fc1(x, routing, gather=True)
        return self.linear_fc2(F.gelu(hidden), routing)


class MLP(nn.Module):
    def __init__(self, hidden: int, ffn: int, tp_group=None, *, quantized: bool = True):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            size = dist.get_world_size(tp_group)
            ffn = _local_ffn_width(ffn, size, quantized)
        linear = W4A8Linear if quantized else nn.Linear
        self.quantized = quantized
        self.linear_fc1 = linear(hidden, ffn, bias=False, dtype=torch.bfloat16)
        self.linear_fc2 = linear(ffn, hidden, bias=False, dtype=torch.bfloat16)
        if tp_group is not None:
            self.linear_fc1.tp_partition, self.linear_fc2.tp_partition = "column", "row"

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group)
        # Only the W4A8 projection fuses GELU into its row quantization.
        hidden = self.linear_fc1(x)
        out = self.linear_fc2.forward_gelu(hidden) if self.quantized else self.linear_fc2(F.gelu(hidden))
        if self.tp_group is not None:
            if counts is not None:
                return reduce_scatter_sequence(out, counts, self.tp_group)
            if len(out):
                dist.all_reduce(out, group=self.tp_group)
        return out


class MoEAttention(nn.Module):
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
    ):
        super().__init__()
        self.tp_group = tp_group
        self.last = last
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.heads, self.head_dim = heads // size, hidden // heads
        self.head_start = self.heads * (dist.get_rank(tp_group) if tp_group is not None else 0)
        self._attention = (
            None
            if current_omni_platform.is_npu()
            else Attention(
                self.heads,
                self.head_dim,
                causal=False,
                softmax_scale=self.head_dim**-0.5,
                role="vidu_s3.backbone",
                role_category="self",
                skip_sequence_parallel=True,
            )
        )
        linear = W4A8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16)
        self.x_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.c_qkv = linear(hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16)
        self.c_proj = (
            None
            if last
            else linear(
                hidden // size if avatar else hidden,
                hidden,
                bias=False,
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
            self.a_qkv = linear(hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16)
            self.a_proj = linear(hidden // size, hidden, bias=False, dtype=torch.bfloat16)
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

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Attention over ``[batch, tokens, heads, head_dim]``."""
        if q.device.type == "npu" or self._attention is None:
            out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return out.transpose(1, 2)
        return self._attention(q, k, v)

    def _project_x(self, out: Tensor, counts: tuple[int, ...] | None, *, replicated: bool) -> Tensor:
        if self.tp_group is None:
            return self.x_proj(out.flatten(1))
        assert counts is not None
        local = self.x_proj(heads_to_sequence(out, counts, self.tp_group).flatten(1))
        return gather_sequence(local, counts, self.tp_group) if replicated else local

    def prepare_avatar_conditions(
        self,
        audio: Tensor,
        refs: Tensor,
        caption: Tensor | None,
        pos: AvatarPositions,
        history,
        *,
        caption_kv: AvatarCaptionKV | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: AvatarReferenceKV | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, AvatarConditions, tuple[Tensor, Tensor]]:
        shape = (self.heads, 3, self.head_dim)
        caption_out = None
        if caption_kv is None:
            cq, ck_raw, cv = self.c_qkv(caption).unflatten(-1, shape).unbind(-2)
            ck = self.c_k_layernorm(ck_raw)
            cv = cv.contiguous()
            if caption_pending is not None:
                caption_pending.append((ck, cv))
            if self.c_proj is not None:
                cq = self.c_q_layernorm(cq)
                out = self.attend(cq[None], ck[None], cv[None])[0]
                caption_out = self.c_proj(out.flatten(1))
                if self.tp_group is not None:
                    dist.all_reduce(caption_out, group=self.tp_group)
        else:
            ck, cv = caption_kv

        hist_ak = hist_av = None
        if history:
            hist_ak = apply_rotary(torch.cat([part[2] for part in history]), pos.history_audio)
            hist_av = torch.cat([part[3] for part in history])

        aq, raw_ak, av = self.a_qkv(audio).unflatten(-1, shape).unbind(-2)
        ak_norm = self.a_k_layernorm(raw_ak)
        av = av.contiguous()
        ak = apply_rotary(ak_norm, pos.audio)
        audio_out = None
        if self.c_proj is not None:
            aq = apply_rotary(self.a_q_layernorm(aq), pos.audio)
            if hist_ak is not None:
                ak_cat = torch.cat((hist_ak, ak, ck))
                av_cat = torch.cat((hist_av, av, cv))
            else:
                ak_cat = torch.cat((ak, ck))
                av_cat = torch.cat((av, cv))
            out = self.attend(aq[None], ak_cat[None], av_cat[None])[0]
            audio_out = self.a_proj(out.flatten(1))
            if self.tp_group is not None:
                dist.all_reduce(audio_out, group=self.tp_group)

        ref_out = rk = rv = None
        if reference_kv is not None:
            rk, rv = reference_kv
        elif pos.references is not None:
            rq, rk_raw, rv = self.x_qkv(refs).unflatten(-1, shape).unbind(-2)
            rv = rv.contiguous()
            identity_ref = self.r_embed(pos.reference_ids).to(rk_raw.dtype).unsqueeze(1)
            rk = apply_rotary(self.k_layernorm(rk_raw), pos.references) + identity_ref
            if reference_pending is not None:
                reference_pending.append((rk, rv))
            if self.c_proj is not None:
                rq = apply_rotary(self.q_layernorm(rq), pos.references) + identity_ref
                outputs = [self.attend(query[None], rk[None], rv[None])[0] for query in rq.split(pos.reference_sizes)]
                ref_out = self._project_x(
                    torch.cat(outputs),
                    sequence_counts(sum(pos.reference_sizes), self.tp_group),
                    replicated=True,
                )
        return (
            caption_out,
            audio_out,
            ref_out,
            AvatarConditions(rk, rv, ak, av, hist_ak, hist_av, ck, cv),
            (ak_norm, av),
        )

    def prepare_static_avatar_kv(
        self,
        cond: AvatarConditions,
        history,
        history_video_rope: RotaryPhases,
        current_len: int,
        *,
        buffers: tuple[Tensor, Tensor],
    ) -> PreparedProKV:
        key_buf, val_buf = buffers
        pos_idx = 0
        hist_v_len = sum(len(entry[0]) for entry in history)
        if hist_v_len:
            for hk, hv, _, _ in history:
                n = hk.shape[0]
                key_buf.narrow(0, pos_idx, n).copy_(hk)
                val_buf.narrow(0, pos_idx, n).copy_(hv)
                pos_idx += n
            hist_k_view = key_buf.narrow(0, 0, hist_v_len)
            identity = self.r_embed.weight[0].to(key_buf.dtype)
            apply_rotary(hist_k_view, history_video_rope, out=hist_k_view, add_bias=identity)
        if cond.history_audio_key is not None:
            n = cond.history_audio_key.shape[0]
            key_buf.narrow(0, pos_idx, n).copy_(cond.history_audio_key)
            val_buf.narrow(0, pos_idx, n).copy_(cond.history_audio_value)
            pos_idx += n
        if cond.ref_key is not None:
            n = cond.ref_key.shape[0]
            key_buf.narrow(0, pos_idx, n).copy_(cond.ref_key)
            val_buf.narrow(0, pos_idx, n).copy_(cond.ref_value)
            pos_idx += n
        current_start = pos_idx
        pos_idx += current_len
        for sk, sv in ((cond.audio_key, cond.audio_value), (cond.caption_key, cond.caption_value)):
            n = sk.shape[0]
            key_buf.narrow(0, pos_idx, n).copy_(sk)
            val_buf.narrow(0, pos_idx, n).copy_(sv)
            pos_idx += n
        return PreparedProKV(key_buf, val_buf, current_start, current_len)

    def avatar_video(
        self,
        video: Tensor,
        video_rope: RotaryPhases,
        prepared_kv: PreparedProKV,
        *,
        video_counts: tuple[int, ...],
        write: bool,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        shape = (self.heads, 3, self.head_dim)
        q, k, v = self.x_qkv(gather_sequence(video, video_counts, self.tp_group)).unflatten(-1, shape).unbind(-2)
        identity = self.r_embed.weight[0].to(q.dtype)
        q = apply_rotary(self.q_layernorm(q), video_rope, add_bias=identity)
        k_norm = self.k_layernorm(k)
        k_slot = prepared_kv.key.narrow(0, prepared_kv.current_start, prepared_kv.current_len)
        v_slot = prepared_kv.value.narrow(0, prepared_kv.current_start, prepared_kv.current_len)
        apply_rotary(k_norm, video_rope, add_bias=identity, out=k_slot)
        if write:
            v_cont = v.contiguous()
            v_slot.copy_(v_cont)
            saved = (k_norm, v_cont)
        else:
            v_slot.copy_(v)
            saved = None
        out = self.attend(q[None], prepared_kv.key[None], prepared_kv.value[None])[0]
        return self._project_x(out, video_counts, replicated=False), saved

    def prepare_static_editing_kv(
        self,
        cond: EditingConditions,
        history: EditingHistory,
        pos: EditingPositions,
        current_len: int,
        *,
        buffers: tuple[Tensor, Tensor],
    ) -> PreparedProKV:
        key_buf, val_buf = buffers
        pos_idx = 0
        sink_count = pos.sink_frames
        for key, value in history[:sink_count]:
            n = key.shape[0]
            key_buf.narrow(0, pos_idx, n).copy_(key)
            val_buf.narrow(0, pos_idx, n).copy_(value)
            pos_idx += n
        if len(history) > sink_count:
            win_k = torch.cat([k for k, _ in history[sink_count:]])
            win_v = torch.cat([v for _, v in history[sink_count:]])
            n = win_k.shape[0]
            win_k_slot = key_buf.narrow(0, pos_idx, n)
            apply_rotary(win_k, pos.window, fused=True, out=win_k_slot)
            val_buf.narrow(0, pos_idx, n).copy_(win_v)
            pos_idx += n
        current_start = pos_idx
        pos_idx += current_len
        source_start = pos_idx
        pos_idx += current_len
        for sk, sv in ((cond.reference_key, cond.reference_value), (cond.caption_key, cond.caption_value)):
            n = sk.shape[0]
            key_buf.narrow(0, pos_idx, n).copy_(sk)
            val_buf.narrow(0, pos_idx, n).copy_(sv)
            pos_idx += n
        return PreparedProKV(key_buf, val_buf, current_start, current_len, source_start, current_len)

    def editing_static(
        self,
        video: Tensor,
        source: Tensor | None,
        prepared_kv: PreparedProKV,
        video_rope: RotaryPhases,
        source_segment: RotaryPhases,
        *,
        counts: tuple[int, ...],
        cache_sink: bool,
        write: bool,
    ) -> tuple[Tensor, Tensor | None, EditingKV | None]:
        shape = (self.heads, 3, self.head_dim)
        q, k, v = self.x_qkv(gather_sequence(video, counts, self.tp_group)).unflatten(-1, shape).unbind(-2)
        normalized_k = self.k_layernorm(k)
        q = apply_rotary(self.q_layernorm(q), video_rope, fused=True)
        k_slot = prepared_kv.key.narrow(0, prepared_kv.current_start, prepared_kv.current_len)
        v_slot = prepared_kv.value.narrow(0, prepared_kv.current_start, prepared_kv.current_len)
        apply_rotary(normalized_k, video_rope, fused=True, out=k_slot)
        if write:
            v_cont = v.contiguous()
            v_slot.copy_(v_cont)
            saved = (k_slot.clone() if cache_sink else normalized_k, v_cont)
        else:
            v_slot.copy_(v)
            saved = None
        if source is not None:
            sq, sk, sv = self.x_qkv(gather_sequence(source, counts, self.tp_group)).unflatten(-1, shape).unbind(-2)
            sq = apply_rotary(self.q_layernorm(sq), video_rope, fused=True)
            sk = apply_rotary(self.k_layernorm(sk), video_rope, fused=True)
            sq = apply_rotary(sq, source_segment, low_precision=True)
            sk_slot = prepared_kv.key.narrow(0, prepared_kv.source_start, prepared_kv.source_len)
            sv_slot = prepared_kv.value.narrow(0, prepared_kv.source_start, prepared_kv.source_len)
            apply_rotary(sk, source_segment, low_precision=True, out=sk_slot)
            sv_slot.copy_(sv)
        out = self.attend(q[None], prepared_kv.key[None], prepared_kv.value[None])[0]
        video_out = self._project_x(out, counts, replicated=False)
        source_out = None
        if source is not None and self.c_proj is not None:
            sout = self.attend(sq[None], sk_slot[None], sv_slot[None])[0]
            source_out = self._project_x(sout, counts, replicated=False)
        return video_out, source_out, saved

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
    ):
        shape = (self.heads, 3, self.head_dim)
        video_counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        audio_counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        video = gather_sequence(video, video_counts, self.tp_group)
        audio = gather_sequence(audio, audio_counts, self.tp_group)
        if caption_kv is None:
            caption_counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = gather_sequence(caption, caption_counts, self.tp_group)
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
        k_norm = self.k_layernorm(raw_k)
        k = apply_rotary(k_norm, pos.video) + identity
        aq = apply_rotary(aq, pos.audio, norm_weight=self.a_q_layernorm.weight, apply_norm=True, norm_bf16_gain=True)
        ak_norm = self.a_k_layernorm(raw_ak)
        ak = apply_rotary(ak_norm, pos.audio)
        video_keys, video_values, audio_keys, audio_values = [], [], [], []
        if history:
            hk, hv, hak, history_audio_value = (torch.cat(parts) for parts in zip(*history))
            video_keys.append(apply_rotary(hk, pos.history_video) + identity)
            video_values.append(hv)
            hak = apply_rotary(hak, pos.history_audio)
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
                outputs = [self.attend(query[None], rk[None], rv[None])[0] for query in rq.split(pos.reference_sizes)]
                ref_out = self.x_proj(heads_to_sequence(torch.cat(outputs), ref_counts, self.tp_group).flatten(1))
        video_keys.extend((k, ak, ck))
        video_values.extend((v, av, cv))
        audio_keys.extend((ak, ck))
        audio_values.extend((av, cv))
        out = self.attend(q[None], torch.cat(video_keys)[None], torch.cat(video_values)[None])
        video_out = self.x_proj(heads_to_sequence(out[0], video_counts, self.tp_group).flatten(1))
        out = self.attend(aq[None], torch.cat(audio_keys)[None], torch.cat(audio_values)[None])
        audio_out = reduce_scatter_sequence(self.a_proj(out[0].flatten(1)), audio_counts, self.tp_group)
        caption_out = None
        if self.c_proj is not None and caption_kv is None:
            out = self.attend(cq[None], ck[None], cv[None])
            caption_out = reduce_scatter_sequence(self.c_proj(out[0].flatten(1)), caption_counts, self.tp_group)
        return video_out, audio_out, ref_out, caption_out, (k_norm, v, ak_norm, av)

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
            out = self.attend(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None])
            ref_out = self.x_proj(out[0].flatten(1))
        if self.c_proj is not None:
            out = self.attend(cq[None], ck[None], cv[None])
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
        qkv = self.x_qkv(gather_sequence(video, counts, self.tp_group))
        q, k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        normalized_k = self.k_layernorm(k)
        q = apply_rotary(
            q, pos.video, norm_weight=self.q_layernorm.weight, apply_norm=True, norm_bf16_gain=True, fused=True
        )
        k = apply_rotary(normalized_k, pos.video, fused=True)
        if source is not None:
            qkv = self.x_qkv(gather_sequence(source, counts, self.tp_group))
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
        out = self.attend(q[None], kv[0][None], kv[1][None])
        del kv
        video_out = self.x_proj(heads_to_sequence(out[0], counts, self.tp_group).flatten(1))
        source_out = None
        if source is not None and self.c_proj is not None:
            out = self.attend(sq[None], sk[None], sv[None])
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
    ):
        super().__init__()
        self.first = first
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
        )
        if first:
            self.x_mlp = MLP(hidden, ffn, tp_group if avatar else None, quantized=quantized)
        else:
            self.x_mlp = MoE(
                hidden,
                num_experts,
                expert_hidden_size,
                top_k,
                tp_group,
                quantized=quantized,
            )
        self.c_mlp = None if last else MLP(hidden, condition_ffn, tp_group, quantized=quantized)
        self.a_adamod = AdaLN(hidden, dtype=torch.bfloat16) if avatar else None
        if avatar:
            self.a_mlp = MLP(hidden, condition_ffn, tp_group, quantized=quantized)

    def precompute_adaln(self, times: tuple[Tensor, ...]) -> None:
        # Each GEMM keeps its single-timestep row shape; tables are runtime activations.
        self.register_buffer(
            "x_modulation",
            torch.stack([torch.cat(self.x_adamod(time), dim=0) for time in times]),
            persistent=False,
        )
        self.register_buffer("c_modulation", torch.cat(self.c_adamod(times[0]), dim=0), persistent=False)
        if self.a_adamod is not None:
            self.register_buffer(
                "a_modulation",
                torch.cat(self.a_adamod(times[0]), dim=0),
                persistent=False,
            )
        self.x_adamod = self.c_adamod = self.a_adamod = None

    def prepare_avatar_conditions(
        self,
        audio: Tensor,
        refs: Tensor,
        caption: Tensor | None,
        pos: AvatarPositions,
        history,
        *,
        caption_kv: AvatarCaptionKV | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: AvatarReferenceKV | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, AvatarConditions, tuple[Tensor, Tensor]]:
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        ref_input = refs
        if pos.references is not None and reference_kv is None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            ref_input = pro_rms_norm_mul(refs, rs)
        cx, ax, rx, cond, cur_audio = self.self_attention.prepare_avatar_conditions(
            pro_rms_norm_mul(audio, audio_attn_scale),
            ref_input,
            pro_rms_norm_mul(caption, cs) if caption_kv is None else None,
            pos,
            history,
            caption_kv=caption_kv,
            caption_pending=caption_pending,
            reference_kv=reference_kv,
            reference_pending=reference_pending,
        )
        if not self.last:
            if rx is not None:
                refs = pro_add_rms_norm_mul(refs, rx, rg)
                refs = pro_add_rms_norm_mul(refs, self.x_mlp(pro_rms_norm_mul(refs, rms)), rmg)
            audio = pro_add_rms_norm_mul(audio, ax, ag)
            audio = pro_add_rms_norm_mul(audio, self.a_mlp(pro_rms_norm_mul(audio, ams)), amg)
            if caption_kv is None:
                caption = pro_add_rms_norm_mul(caption, cx, cg)
                caption = pro_add_rms_norm_mul(caption, self.c_mlp(pro_rms_norm_mul(caption, cms)), cmg)
        return audio, refs, caption, cond, cur_audio

    def avatar_video(
        self,
        video: Tensor,
        step: int,
        video_rope: RotaryPhases,
        prepared_kv: PreparedProKV,
        *,
        video_counts: tuple[int, ...],
        write: bool,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        vx, video_kv = self.self_attention.avatar_video(
            pro_rms_norm_mul(video, xs),
            video_rope,
            prepared_kv,
            video_counts=video_counts,
            write=write,
        )
        video = pro_add_rms_norm_mul(video, vx, xg)
        video = pro_add_rms_norm_mul(video, self.x_mlp(pro_rms_norm_mul(video, xms), video_counts), xmg)
        return video, video_kv

    def editing_static(
        self,
        video: Tensor,
        source: Tensor | None,
        step: int,
        prepared_kv: PreparedProKV,
        pos: EditingPositions,
        *,
        video_counts: tuple[int, ...],
        cache_sink: bool,
        write: bool,
    ) -> tuple[Tensor, Tensor | None, EditingKV | None]:
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        if source is not None:
            ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        vx, sx, current = self.self_attention.editing_static(
            pro_rms_norm_mul(video, xs),
            pro_rms_norm_mul(source, ss) if source is not None else None,
            prepared_kv,
            pos.video,
            pos.source_segment,
            counts=video_counts,
            cache_sink=cache_sink,
            write=write,
        )
        video = pro_add_rms_norm_mul(video, vx, xg)
        mlp_counts = None if self.first else video_counts
        if self.last or source is None:
            video = pro_add_rms_norm_mul(video, self.x_mlp(pro_rms_norm_mul(video, xms), mlp_counts), xmg)
            return video, None, current
        source = pro_add_rms_norm_mul(source, sx, sg)
        x_in, s_in = pro_rms_norm_mul(video, xms), pro_rms_norm_mul(source, sms)
        paired_counts = None if self.first else tuple(2 * count for count in video_counts)
        x_out, s_out = self.x_mlp(torch.cat((x_in, s_in)), paired_counts).split((len(x_in), len(s_in)))
        video = pro_add_rms_norm_mul(video, x_out, xmg)
        source = pro_add_rms_norm_mul(source, s_out, smg)
        return video, source, current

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
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video = video + self.norm(self.x_mlp(self.norm(video) * xms, counts)) * xmg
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
            x_out = self.x_mlp(x_in, counts)
            video = video + self.norm(x_out) * xmg
        else:
            source = source + self.norm(sx) * sg
            x_in, s_in = self.norm(video) * xms, self.norm(source) * sms
            paired_counts = tuple(2 * count for count in counts)
            x_out, s_out = self.x_mlp(torch.cat((x_in, s_in)), paired_counts).split((len(video), len(source)))
            video = video + self.norm(x_out) * xmg
            source = source + self.norm(s_out) * smg
        return video, source, current


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.norm = RMSNorm(hidden, affine=False)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=torch.bfloat16))
        self.linear = nn.Linear(hidden, video_channels, dtype=torch.bfloat16)

    def precompute_adaln(self, times: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time) for time in times]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, x: Tensor, step: int) -> Tensor:
        return self.linear(pro_rms_norm_mul(x, self.scale[step]))
