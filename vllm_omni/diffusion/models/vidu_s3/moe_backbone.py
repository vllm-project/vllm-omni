# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/moe_backbone.py).
"""W4A8 Pro inference with synchronous sequence and tensor parallelism."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from typing import NamedTuple, TypedDict

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F
from vllm.logger import init_logger

from .kernels.moe_gemm import ExpertRouting, dispatch
from .kernels.rope import RotaryPhases, apply_rotary, temporal_rotary, video_rotary
from .kernels.shuffle_weighted_sum import shuffle_weighted_sum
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

logger = init_logger(__name__)


def gather_packed_rows(quant, scale, rows, group):
    """Gather the two planes directly into the contiguous layout required by GEMM."""
    values = quant.new_empty((rows, quant.shape[1]))
    factors = scale.new_empty((rows, 1))
    a = dist.all_gather_into_tensor(values, quant, group=group, async_op=True)
    b = dist.all_gather_into_tensor(factors, scale, group=group, async_op=True)
    return (values, factors), (a, b)


def start_plane_gather(quant, scale, rows, group):
    # Keep each rank's two planes contiguous inside a single HCCL message.
    wire = torch.cat((quant.flatten(), scale.view(torch.int8).flatten()))
    ranks = rows // quant.size(0)
    recv = wire.new_empty((ranks, wire.numel()))
    work = dist.all_gather_into_tensor(recv.view(-1), wire, group=group, async_op=True)
    def finish():
        work.wait()
        return (recv[:, :quant.numel()].contiguous().view(rows, -1),
                recv[:, quant.numel():].contiguous().view(torch.float32).view(rows, 1))
    return finish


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
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        tp_group: dist.ProcessGroup | None = None,
        avatar_expert_matmul: bool = False,
        avatar_fused_linear: bool = False,
        avatar_fused_combine: bool = False,
        avatar_native_routes: bool = False,
        avatar_reuse_history: bool = False,
        tail_start: int = 0,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Pro requires BF16 activations")
        avatar = task == "avatar"
        self.task, self.dtype = task, torch.bfloat16
        self.profile_steps = os.environ.get("VLLM_OMNI_VIDU_S3_PROFILE") == "1"
        self.time_steps = task == "avatar" and os.environ.get("VLLM_OMNI_VIDU_S3_STAGE_TIMINGS") == "1"
        self.avatar_reuse_history = avatar_reuse_history
        self.avatar_spatial_history = avatar and os.environ.get("VIDU_PRO_SPATIAL_HISTORY") == "1"
        self.avatar_static_window = avatar and os.environ.get("VIDU_PRO_STATIC_WINDOW") == "1"
        self.avatar_cache_positions = avatar and os.environ.get("VIDU_PRO_CACHE_POSITIONS") == "1"
        self._avatar_phases = None
        self.device = resolve_gpu_device(device)
        self.avatar_async_noise = (
            avatar and self.device.type == "npu" and os.environ.get("VIDU_PRO_ASYNC_BACKBONE_NOISE") == "1"
        )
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
        self.sink_frames = (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        self.cache_frames = (19 if avatar else 7) if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = 3 if avatar else 1
        if (
            not 1 <= self.sink_frames < self.cache_frames
            or (self.sink_frames - 1) % chunk_frames
            or (self.cache_frames - self.sink_frames) % chunk_frames
        ):
            raise ValueError("KV cache must retain the head and whole chunks, with a nonempty rolling window")

        if path is None:
            raise ValueError("MoE requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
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
                    first=i == 0,
                    last=i == depth - 1,
                    tp_group=tp_group,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(hidden, config["video_channels"])
        tp_rank = dist.get_rank(tp_group) if tp_group is not None else 0
        load_weights(self, self.path, tp_rank=tp_rank, tp_size=tp_size)
        self.query_clock = [] if avatar and tp_rank == 0 and os.getenv("VIDU_PRO_QUERY_CLOCK") == "1" else None
        if avatar and tp_rank == 0 and os.getenv("VIDU_PRO_MOE_EVENTS") == "1":
            for i in (8, 24):
                if i < depth and isinstance(self.vidu_blocks[i].x_mlp, MoE):
                    self.vidu_blocks[i].x_mlp.event_layer = i
        if avatar and avatar_fused_linear and os.environ.get("VIDU_PRO_SHARED_FC1_QUANT") == "1":
            shared_layers = 0
            for module in self.modules():
                if isinstance(module, MoE):
                    fc1 = module.experts.linear_fc1
                    # Check the actual checkpoint rather than relying on the export name.
                    smooth = fc1.inv_smooth
                    fc1.share_input_quant = torch.equal(smooth, smooth[:1].expand_as(smooth))
                    shared_layers += int(fc1.share_input_quant)
            if tp_rank == 0:
                logger.info("Vidu Pro: sharing FC1 token quantization in %d layers", shared_layers)
        if ascend_fast_mode(self.device) and not avatar_expert_matmul:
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
        self.split_sender = None
        self.split_boundary = None
        self.compact_tail = os.environ.get("VIDU_PRO_COMPACT_TAIL") == "1"
        if tail_start:
            if not 0 < tail_start < len(self.vidu_blocks):
                raise ValueError("Invalid Avatar Pro tail start")
            self.vidu_blocks = self.vidu_blocks[tail_start:]
        self.to(self.device, non_blocking=precompute_device.type == "npu").eval().requires_grad_(False)
        if avatar_expert_matmul:
            if not avatar or not ascend_fast_mode(self.device):
                raise ValueError("Avatar expert matmul requires the Ascend Avatar fast path")
            for module in self.modules():
                if isinstance(module, GroupedW4A8Linear):
                    module.prepare_npu_expert_matmul()
                    module.fused_npu_quantization = avatar_fused_linear
                elif avatar_fused_linear and isinstance(module, W4A8Linear):
                    module.prepare_npu_dense_matmul()
        elif avatar_fused_linear:
            raise ValueError("Avatar fused linear requires the Ascend expert matmul path")
        if avatar_fused_combine or avatar_native_routes:
            if not avatar_fused_linear:
                raise ValueError("Avatar fused combine and native routing require fused W4A8 projections")
            for module in self.modules():
                if isinstance(module, MoE):
                    module.fused_combine = avatar_fused_combine
                    module.native_routes = avatar_native_routes
        if (
            avatar and tp_size == 4 and avatar_fused_combine and avatar_native_routes and config["top_k"] == 8
            and os.environ.get("VIDU_PRO_FC2_COLUMN_OVERLAP") == "1"
        ):
            stream = torch.npu.Stream(device=self.device)
            reduce_stream = (
                torch.npu.Stream(device=self.device) if os.environ.get("VIDU_PRO_FC2_COLUMN_REDUCE") == "1" else None
            )
            enabled = 0
            for module in self.modules():
                if isinstance(module, MoE) and module.prepare_fc2_column_overlap(stream):
                    module.fc2_reduce_stream = reduce_stream
                    enabled += 1
            if tp_rank == 0:
                logger.info("Vidu Pro: overlapping column-tiled FC2 in %d layers", enabled)
                if reduce_stream is not None:
                    logger.info("Vidu Pro: enabling per-column FC2 ReduceScatter in %d layers", enabled)
        self.reset()

    def reset(self) -> None:
        for block in self.vidu_blocks:
            block.self_attention.sink_workspace = None
        self.history = tuple(() for _ in self.vidu_blocks)
        self.chunk_index = 0
        self.generator = self.grid = self.prompt = None
        self.caption_cache: list[AvatarCaptionKV] = []
        self.avatar_reference_inputs: tuple[Tensor, ...] | None = None
        self.avatar_reference_cache: list[AvatarReferenceKV] = []
        self.references = ()
        self.static_conditions = ()

    @contextmanager
    def _step_event(self, name: str):
        profile = torch.profiler.record_function(f"vidu_s3::pro_{name}") if self.profile_steps else nullcontext()
        timed = self.time_steps and (self.tp_group is None or dist.get_rank(self.tp_group) == 0)
        with profile:
            if timed:
                chunk_index = self.chunk_index
                torch.accelerator.synchronize(self.device)
                start = perf_counter()
            try:
                yield
            finally:
                if timed:
                    torch.accelerator.synchronize(self.device)
                    logger.info("Vidu Pro step chunk=%d %s seconds=%.6f", chunk_index, name, perf_counter() - start)

    @torch.inference_mode()
    def infer(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        *,
        prepared_caption: AvatarPreparedCaption | None = None,
    ) -> Tensor:
        avatar = self.task == "avatar"
        prefill = request.mode == "prefill"
        if not prefill and self.generator is None:
            raise RuntimeError("Call prefill before decode")
        new_prompt = prefill or (avatar and request.prompt is not None)
        # All denoising steps share the current prompt's clean caption KV.
        if prepared_caption is not None:
            if not avatar or not new_prompt or len(prepared_caption.kv) != len(self.vidu_blocks):
                raise ValueError("Prepared caption KV requires a new Avatar prompt and all backbone layers")
            prompt, caption_cache = prepared_caption
        else:
            prompt = self.prepare_caption(request.prompt, request.prompt_mask) if new_prompt else self.prompt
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
        if head is not None:
            with self._step_event("prefill"):
                self.forward_with_context(
                    head,
                    prompt,
                    0.0,
                    audio=audio,
                    source=None,
                    references=refs,
                    commit=True,
                    caption_cache=caption_cache,
                )
            video = head
        else:
            frames = 3 if avatar else 1
            clean_sink = avatar and self.chunk_index <= (self.sink_frames - 1) // frames
            avatar_window = (
                AvatarWindow(None, [{} for _ in self.vidu_blocks])
                if avatar and self.avatar_reuse_history
                else None
            )
            height, width = grid
            noise = torch.randn(
                (frames * height * width, channels),
                generator=self.generator,
                device="cpu",
                dtype=torch.float32,
                pin_memory=self.avatar_async_noise,
            )
            video = noise.to(self.device, non_blocking=self.avatar_async_noise)
            video = video.reshape(1, frames, height, width, channels).permute(0, 4, 1, 2, 3)
            window = None
            if not avatar and len(self.timesteps) > 2:
                history = self.history
                window = EditingWindow(
                    self.editing_positions(frames, height, width, len(history[0])),
                    history,
                    tuple({} for _ in history),
                )
            for evaluation, (t, next_t) in enumerate(zip(self.timesteps[:0:-1], self.timesteps[-2::-1])):
                if self.split_sender is not None and self.split_sender.events is not None:
                    self.split_sender.mark(self.chunk_index, f"e{evaluation+1}")
                with self._step_event(f"euler_{evaluation + 1}"):
                    if window is None and caption_cache is None:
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
                            avatar_window=avatar_window,
                        )
                    if velocity is None:
                        assert self.split_sender is not None and next_t == 0.0 and not clean_sink
                        video = None  # The final latent is produced on the peer, never consumed here.
                        break
                    video = video + (next_t - t) * velocity
            if clean_sink:
                with self._step_event("clean_sink"):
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
                        avatar_window=avatar_window,
                    )
        result = video.contiguous() if video is not None else None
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
        avatar_window: AvatarWindow | None = None,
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
            avatar_window=avatar_window,
        )
        if commit:
            if self.task == "editing":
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
        avatar_window: AvatarWindow | None = None,
    ):
        frames, height, width = video.shape[2:]
        head_dim = self.patch_embed[0].out_features // self.num_heads
        reference_grids = tuple(tuple(ref.shape[2:]) for ref in references) if reference_kv is None else ()
        with torch.autocast(self.device.type, enabled=False):
            if self.compact_tail and self.split_boundary is not None:
                x = self.split_boundary
            else:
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
                cached = self.history[0]
                cached_frames = [len(chunk[0]) // (height * width) for chunk in cached]
                past_frames = sum(cached_frames)
                past_audio = sum(len(chunk[2]) for chunk in cached)
                audio_length = audio.shape[-1]
                if (self.compact_tail and self.avatar_static_window and avatar_window is not None
                        and all("audio" in layer for layer in avatar_window.layers)):
                    audio = None
                else:
                    audio = self.a_embed(split_sequence(audio[0].T.to(self.device, self.dtype), self.tp_group))
                # Reference prefill changes the reference metadata before the next step;
                # the current and history phase tables still describe the same window.
                old_pos = avatar_window.positions if avatar_window is not None else None
                phase_key = frames, height, width, past_frames, past_audio, audio_length
                if old_pos is not None:
                    phases = old_pos[:4]
                elif self._avatar_phases is not None and self._avatar_phases[0] == phase_key:
                    phases = self._avatar_phases[1]
                else:
                    phases = (
                        video_rotary(((frames, height, width),), past_frames, head_dim, self.device, mode="exp"),
                        temporal_rotary(
                            past_audio, audio_length, head_dim // 4, self.device, mode="exp",
                            interpolation=self.rope_interpolate_factor,
                        ),
                        video_rotary(((past_frames, height, width),), 0, head_dim, self.device, mode="exp"),
                        temporal_rotary(
                            0, past_audio, head_dim // 4, self.device, mode="exp",
                            interpolation=self.rope_interpolate_factor,
                        ),
                    )
                    if self.avatar_cache_positions:
                        # Relative phases depend only on window geometry, never on cached keys.
                        self._avatar_phases = phase_key, phases
                pos = AvatarPositions(
                    *phases,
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
                if avatar_window is not None:
                    avatar_window.positions = pos
                clock = self.query_clock
                if clock and clock[0][0] != self.chunk_index:
                    clock[-1][-1].synchronize()
                    print("VIDU_QUERY_MS", dist.get_rank(), " ".join(
                        f"{w}:{nq}:{nk}:{a.elapsed_time(b):.4f}" for w,nq,nk,a,b in clock), flush=True)
                    clock.clear()
                for i, (block, history) in enumerate(zip(self.vidu_blocks, self.history)):
                    if self.split_sender is not None and self.chunk_index >= 2 and save_kv and i == self.split_sender.cut:
                        return None, self.split_sender.send(self, video, x, avatar_window, caption_kv, pending)
                    if self.split_boundary is not None and i == 0:
                        x = self.split_boundary
                    if clock is not None:
                        block.self_attention.query_sample = ((self.chunk_index,clock) if self.chunk_index in
                                                            (1,3,5,10,20,40,50) else None)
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
                        history_workspace=None if avatar_window is None else avatar_window.layers[i],
                        spatial_history=self.avatar_spatial_history and save_kv,
                        static_window=self.avatar_static_window,
                    )
                    if save_kv:
                        pending.append((*history, current))
                if save_kv:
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
                    histories = self.history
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

    @torch.inference_mode()
    def precompute_avatar_caption(self, prompt: Tensor, mask: Tensor | None) -> AvatarPreparedCaption:
        """Run only the clean caption branch, preserving the video path's TP partition."""
        progress = self.begin_avatar_caption(prompt, mask)
        prepared = self.advance_avatar_caption(progress, len(self.vidu_blocks))
        assert prepared is not None
        return prepared

    @torch.inference_mode()
    def begin_avatar_caption(self, prompt: Tensor, mask: Tensor | None) -> AvatarCaptionProgress:
        if self.task != "avatar":
            raise ValueError("Caption prepass is only supported for Avatar")
        with torch.autocast(self.device.type, enabled=False):
            prompt = self.prepare_caption(prompt, mask)
            counts = sequence_counts(len(prompt), self.tp_group)
            caption = self.c_embed(split_sequence(prompt, self.tp_group))
        return AvatarCaptionProgress(prompt, caption, counts)

    @torch.inference_mode()
    def advance_avatar_caption(
        self, progress: AvatarCaptionProgress, stop: int
    ) -> AvatarPreparedCaption | None:
        with torch.autocast(self.device.type, enabled=False):
            for i in range(len(progress.kv), stop):
                progress.caption, entry = self.vidu_blocks[i].precompute_avatar_caption(
                    progress.caption, progress.counts
                )
                progress.kv.append(entry)
        return AvatarPreparedCaption(progress.prompt, progress.kv) if stop == len(self.vidu_blocks) else None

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


class AvatarPreparedCaption(NamedTuple):
    prompt: Tensor
    kv: list[AvatarCaptionKV]


class AvatarCaptionProgress:
    def __init__(self, prompt: Tensor, caption: Tensor, counts: tuple[int, ...]):
        self.prompt = prompt
        self.caption = caption
        self.counts = counts
        self.kv: list[AvatarCaptionKV] = []


class AvatarHistoryWorkspace(TypedDict, total=False):
    kv: tuple[Tensor, Tensor, Tensor, Tensor]
    audio: tuple[Tensor, Tensor, Tensor]
    attention_kv: tuple[Tensor, Tensor, int]


class AvatarSpatialHistory(NamedTuple):
    # K already includes H/W/T RoPE and the identity. Unrotated T channels
    # are used only after the rolling cache shifts that chunk's position.
    key: Tensor
    value: Tensor
    audio_key: Tensor
    audio_value: Tensor
    temporal_key: Tensor
    video_start: int


class AvatarWindow:
    def __init__(self, positions: AvatarPositions | None, layers: list[AvatarHistoryWorkspace]):
        self.positions = positions
        self.layers = layers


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


def avatar_history_key(history: tuple[AvatarSpatialHistory, ...], pos: AvatarPositions, identity: Tensor) -> Tensor:
    width = pos.history_video.widths[0]
    token = 0
    keys = []
    moved_keys, moved_temporal = [], []
    moved_start = 0

    def append_moved(end: int) -> None:
        if moved_keys:
            phases = RotaryPhases(
                pos.history_video.cos[moved_start:end, : width // 2],
                pos.history_video.sin[moved_start:end, : width // 2],
                (width,),
            )
            temporal = apply_rotary(torch.cat(moved_temporal), phases) + identity[:width]
            keys.append(torch.cat((temporal, torch.cat(moved_keys)), dim=-1))
            moved_keys.clear()
            moved_temporal.clear()

    for chunk in history:
        if chunk.video_start == token:
            append_moved(token)
            keys.append(chunk.key)
        else:
            if not moved_keys:
                moved_start = token
            moved_keys.append(chunk.key[..., width:])
            moved_temporal.append(chunk.temporal_key)
        token += len(chunk.key)
    append_moved(token)
    return torch.cat(keys)


class RMSNorm(nn.Module):
    """Pro RMSNorm: normalise in FP32, then apply the gain in BF16.

    The Pro checkpoint expects the gain in BF16. ``layers.RMSNorm``, which Mini
    uses, applies it in FP32 before the final cast and differs by up to ~1.6e-2,
    so Pro keeps this variant.
    """

    def __init__(self, dim: int, *, affine: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16)) if affine else None

    def forward(
        self, x: Tensor, *, gain: Tensor | None = None, residual: Tensor | None = None, fused: bool = False,
    ) -> Tensor:
        active_gain = self.weight if gain is None else gain
        if (
            fused and (self.weight is None or gain is None) and active_gain is not None
            and x.device.type == "npu" and x.dtype == torch.bfloat16
            and x.numel() and x.shape[-1] in (128, 4096) and x.is_contiguous()
            and active_gain.dtype == x.dtype and active_gain.numel() == x.shape[-1] and active_gain.is_contiguous()
            and (residual is None or (residual.shape == x.shape and residual.dtype == x.dtype and residual.is_contiguous()))
        ):
            from vllm_omni.platforms.npu.models.vidu_s3_pro_norm import rms_modulate

            return rms_modulate(x, active_gain, residual)
        fp32 = x.float()
        normalized = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        if self.weight is not None:
            normalized = normalized * self.weight.to(x.dtype)
        if gain is not None:
            normalized = normalized * gain
        return normalized if residual is None else residual + normalized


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

        self.native_gate = os.environ.get("VIDU_PRO_NATIVE_GATE") == "1"
        self.compact_gate = os.getenv("VIDU_PRO_COMPACT_GATE_ORDER") == "1"
        self.register_buffer("_wide_proj", None, persistent=False)
        self.register_buffer("_four_gates", None, persistent=False)

    def local_row_routes(self, local):
        if self._four_gates is None:
            p, g = self.proj.weight, self.gate.weight
            wide = p.new_empty((4096, 4096))
            gates = g.new_empty((1024, 1024))
            dist.all_gather_into_tensor(wide, p.contiguous(), group=self.tp_group)
            dist.all_gather_into_tensor(gates, g.contiguous(), group=self.tp_group)
            self._wide_proj = wide
            self._four_gates = gates.reshape(4, 256, 1024).float()
            if self.compact_gate:
                from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import compact_gate_weights
                self._four_gates = compact_gate_weights(self._four_gates, dist.get_rank(self.tp_group))
        offset = 774 * dist.get_rank(self.tp_group)
        u = F.gelu(F.linear(F.pad(local, (0, 0, 0, 250)), self._wide_proj)[:774])
        if self.compact_gate:
            from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import compact_gate_logits
            return self.select(compact_gate_logits(u, self._four_gates, offset // 774))
        # Keep the gate GEMM's full row count and this rank's original row offset.
        buf = torch.zeros((3096, 1024), device=local.device, dtype=torch.float32)
        partials = []
        for part, weight in zip(u.split(1024, dim=-1), self._four_gates):
            buf[offset:offset+774].copy_(part)
            partials.append(F.linear(buf, weight)[offset:offset+774])
        a, b, c, d = partials
        return self.select((a+c)+(b+d))

    def exchange_features(self, local):
        if self._wide_proj is None:
            shard = self.proj.weight
            wide = shard.new_empty((4096, 4096))
            dist.all_gather_into_tensor(wide, shard.contiguous(), group=self.tp_group)
            self._wide_proj = wide
        # 1024 rows select the projection tiling matching the full-sequence
        # GEMM; an unpadded local GEMM changed BF16 outputs in the TP4 probe.
        projected = F.linear(F.pad(local, (0, 0, 0, 250)), self._wide_proj)[:774]
        send = projected.view(774, 4, 1024).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        work = dist.all_to_all_single(recv, send, group=self.tp_group, async_op=True)
        return recv.view(3096, 1024), work, send

    def local_logits(self, x: Tensor) -> Tensor:
        features = F.gelu(self.proj(x))
        return F.linear(features.float(), self.gate.weight.float())

    def select(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        if self.native_gate and logits.device.type == "npu" and logits.shape == (3096, 256) and self.top_k == 8:
            import torch_npu

            weights, indices, _ = torch_npu.npu_moe_gating_top_k(
                logits, 8, bias=self.expert_bias, norm_type=1, renorm=0, eps=0.0,
            )
            return weights, indices.long()
        scores = logits.sigmoid()
        indices = (scores + self.expert_bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return weights / weights.sum(dim=-1, keepdim=True), indices

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.local_logits(x)
        if self.tp_group is not None:
            dist.all_reduce(logits, group=self.tp_group)
        return self.select(logits)


class MoE(nn.Module):
    event_layer = None
    event_count = 0
    previous_events = None

    def sample_events(self):
        self.event_count += 1
        if self.event_count % 4 != 1:
            return None
        if self.previous_events:
            old = self.previous_events
            if not all(event.query() for _, event in old):
                return None
            if any(name.startswith("tile_") for name, _ in old):
                base = dict(old)["tile_begin"]
                print("PRO_FC2_CLOCK", dist.get_rank(), self.event_layer, self.event_count - 4,
                      {name: round(base.elapsed_time(event), 4) for name, event in old
                       if name.startswith("tile_") and name != "tile_begin"}, flush=True)
                old = [(name, event) for name, event in old if not name.startswith("tile_")]
            print("PRO_MOE_MS", dist.get_rank(), self.event_layer, self.event_count,
                  {name: round(prev.elapsed_time(event), 4)
                   for (_, prev), (name, event) in zip(old, old[1:])}, flush=True)
        self.previous_events = events = []
        def mark(name):
            event = torch.npu.Event(enable_timing=True)
            event.record()
            events.append((name, event))
        mark("start")
        return mark

    def __init__(
        self,
        hidden: int,
        experts: int,
        expert_hidden: int,
        top_k: int,
        tp_group=None,
    ):
        super().__init__()
        self.tp_group = tp_group
        self.fused_combine = False
        self.native_routes = False
        self.fc2_combine_stream = None
        self.fc2_nz_tiles = None
        self.fc2_reduce_stream = None
        self.overlap_router_pack = os.environ.get("VIDU_PRO_OVERLAP_ROUTER_PACK") == "1"
        self.local_fc1_pack = os.environ.get("VIDU_PRO_LOCAL_FC1_PACK") == "1"
        self.pack_gathered = os.environ.get("VIDU_PRO_PACK_GATHERED") == "1"
        self.exchange_router = os.environ.get("VIDU_PRO_EXCHANGE_ROUTER") == "1"
        self.local_row_router = os.environ.get("VIDU_PRO_LOCAL_ROW_ROUTER") == "1"
        self.single_input_wire = os.environ.get("VIDU_PRO_SINGLE_INPUT_WIRE") == "1"
        self.expert_bridge = os.environ.get("VIDU_PRO_EXPERT_BRIDGE") == "1"
        self.split_pack_gather = os.environ.get("VIDU_PRO_SPLIT_PACK_GATHER") == "1"
        self.plane_gather = os.environ.get("VIDU_PRO_PLANE_GATHER") == "1"
        self.packed_fc1_routes = os.environ.get("VIDU_PRO_PACKED_FC1_ROUTES") == "1"
        self.router = Router(hidden, experts, top_k, tp_group)
        if tp_group is not None:
            size = dist.get_world_size(tp_group)
            expert_hidden = (expert_hidden + size * 128 - 1) // (size * 128) * 128
        self.experts = GroupedMLP(experts, hidden, expert_hidden)
        if tp_group is not None:
            self.experts.linear_fc1.tp_partition = "column"
            self.experts.linear_fc2.tp_partition = "row"

    @torch.no_grad()
    def prepare_fc2_column_overlap(self, stream) -> bool:
        fc2 = self.experts.linear_fc2
        if (
            not self.fused_combine or not self.native_routes or fc2.group_scale is not None
            or fc2.weight.dtype != torch.int8 or tuple(fc2.weight.shape) != (256, 512, 4096)
        ):
            return False
        # Store contiguous [expert, N, K] within each column tile. Replace
        # the original storage so this path does not need two FC2 copies.
        columns = 2048 if os.environ.get("VIDU_PRO_WIDE_FC2_TILE") == "1" else 1024
        if os.environ.get("VIDU_PRO_FC2_HALF_DOT") == "1":
            columns = 512
        blocks = fc2.weight.transpose(1, 2).unflatten(1, (4096 // columns, columns)).transpose(0, 1)
        if os.environ.get("VIDU_PRO_NZ_FC2_TILES") == "1":
            import torch_npu
            previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
            try:
                torch.npu.config.allow_internal_format = True
                self.fc2_nz_tiles = tuple(torch_npu.npu_format_cast(b.contiguous(), 29) for b in blocks.unbind(0))
            finally:
                torch.npu.config.allow_internal_format = previous
            fc2.weight = None
        elif os.getenv("VIDU_PRO_FC2_WIDE_MIDDLE") == "1" and columns == 1024:
            self.fc2_nz_tiles = tuple(b.contiguous() for b in
                                      fc2.weight.transpose(1, 2).split((1024, 2048, 1024), dim=1))
            fc2.weight = None
        elif os.getenv("VIDU_PRO_FC2_SHORT_TAIL") == "1" and columns == 1024:
            front = blocks.unbind(0)
            self.fc2_nz_tiles = tuple(b.contiguous() for b in (*front[:3], *front[3].split(512, dim=1)))
            fc2.weight = None
        else:
            fc2.weight = blocks.contiguous()
        self.fc2_combine_stream = stream
        return True

    def run_experts(
        self, x: Tensor, weights: Tensor, indices: Tensor, *,
        packed_input: tuple[Tensor, Tensor] | None = None, reduce_columns: bool = False,
        return_planes: bool = False, mark=None,
    ) -> Tensor:
        routed_input = None
        if self.packed_fc1_routes and self.native_routes and self.fused_combine and packed_input is not None:
            from vllm_omni.platforms.npu.models.vidu_s3 import dispatch_packed_fc1_routes

            routing, routed_input = dispatch_packed_fc1_routes(
                indices, self.router.gate.out_features, packed_input,
            )
        elif self.native_routes:
            from vllm_omni.platforms.npu.models.vidu_s3 import dispatch_topk_routes

            routing = dispatch_topk_routes(indices, self.router.gate.out_features)
        else:
            routing = dispatch(indices, self.router.gate.out_features)
        if self.fused_combine:
            if mark: mark("dispatch")
            from vllm_omni.platforms.npu.models.vidu_s3 import grouped_w4a8_cached

            fc1, fc2 = self.experts.linear_fc1, self.experts.linear_fc2
            bridged = None
            if (self.expert_bridge and routed_input is not None and x.dtype == torch.bfloat16
                    and routed_input[0].shape == (24768, 4096) and fc2.inv_smooth.shape == (256, 512)):
                from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import pack_expert_bridge

                bridged = pack_expert_bridge(routed_input, fc1.weight, fc1.channel_scale, fc2.inv_smooth, routing, mark=mark)
                if mark: mark("bridge")
                hidden = x  # Only its device and result dtype are needed with routed_input.
            elif packed_input is None:
                hidden = F.gelu(fc1(x, routing, gather=True))
            else:
                hidden = F.gelu(grouped_w4a8_cached(
                    x, fc1.weight, fc1.channel_scale, fc1.inv_smooth, routing,
                    gather=True, fused=True, share_input_quant=True, packed_input=packed_input, routed_input=routed_input,
                ))
            return grouped_w4a8_cached(
                hidden, self.fc2_nz_tiles or fc2.weight, fc2.channel_scale, fc2.inv_smooth, routing,
                routed_input=bridged,
                token_ids=(indices if os.getenv("VIDU_PRO_FC2_TOKEN_IDS") == "1" and self.native_routes
                           and indices.is_contiguous() and indices.shape == weights.shape else None),
                gather=False, fused=True, combine_weights=weights, all_routes_valid=self.native_routes,
                fc2_combine_stream=self.fc2_combine_stream,
                fc2_reduce=(self.fc2_reduce_stream, self.tp_group) if reduce_columns else None,
                return_planes=return_planes, tile_mark=mark if mark and os.getenv("VIDU_PRO_TILE_CLOCK") == "1" else None,
            )
        values = self.experts(x, routing)
        output = values.new_empty((x.shape[0], values.shape[1]))
        shuffle_weighted_sum(values, output, routing.reverse_indices, weights)
        return output

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None, *, return_planes=False) -> Tensor:
        fc1 = self.experts.linear_fc1
        overlap = (
            (self.overlap_router_pack or self.local_fc1_pack)
            and counts == (774, 774, 774, 774) and self.tp_group is not None
            and x.shape == (774, 4096) and x.device.type == "npu" and x.dtype == torch.bfloat16
            and self.fused_combine and fc1.group_scale is None and fc1.fused_npu_quantization and fc1.share_input_quant
        )
        reduce_columns = overlap and self.fc2_reduce_stream is not None and self.fc2_combine_stream is not None
        if overlap:
            mark = self.sample_events() if self.event_layer is not None else None
            from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import pack_rows

            if self.local_row_router and reduce_columns and self.packed_fc1_routes and self.expert_bridge:
                if os.getenv("VIDU_PRO_DIRECT_ROUTE_WIRE") == "1":
                    rows, width = x.shape
                    lengths = (rows*width, rows*4, rows*8*4, rows*8*4)
                    send = torch.empty(sum(lengths), dtype=torch.int8, device=x.device)
                    qp, sp, wp, ip = send.split(lengths)
                    main = torch.npu.current_stream(x.device)
                    side = self.fc2_combine_stream
                    side.wait_stream(main)
                    with torch.npu.stream(side):
                        x.record_stream(side)
                        send.record_stream(side)
                        pack_rows(x, fc1.inv_smooth[:1], outputs=(qp.view(rows,width), sp.view(torch.float32).view(rows,1)))
                    weights, ids = self.router.local_row_routes(x)
                    wp.view(torch.float32).view_as(weights).copy_(weights)
                    ip.view(torch.int32).view_as(ids).copy_(ids)
                    main.wait_stream(side)
                    recv = send.new_empty((len(counts), send.numel()))
                    dist.all_gather_into_tensor(recv.view(-1), send, group=self.tp_group)
                    q, s, w, i = (t.contiguous() for t in recv.split(lengths, dim=1))
                    return self.run_experts(
                        x, w.view(torch.float32).view(-1,8), i.view(torch.int32).view(-1,8),
                        packed_input=(q.view(-1,width), s.view(torch.float32).view(-1,1)),
                        reduce_columns=True, return_planes=return_planes)
                if os.getenv("VIDU_PRO_ROUTE_DURING_GATHER") == "1":
                    q, scale = pack_rows(x, fc1.inv_smooth[:1])
                    full = q.new_empty((sum(counts), q.shape[-1]))
                    work = dist.all_gather_into_tensor(full, q.contiguous(), group=self.tp_group, async_op=True)
                    weights, ids = self.router.local_row_routes(x)
                    meta = torch.cat((scale.reshape(len(x), 1).view(torch.int32),
                                      weights.view(torch.int32), ids.int()), dim=1)
                    received = meta.new_empty((sum(counts), meta.shape[1]))
                    dist.all_gather_into_tensor(received, meta, group=self.tp_group)
                    work.wait()
                    scale, weights, ids = received.split((1, 8, 8), dim=1)
                    return self.run_experts(
                        x, weights.contiguous().view(torch.float32), ids.long(),
                        packed_input=(full, scale.contiguous().view(torch.float32)),
                        reduce_columns=True, return_planes=return_planes)
                weights, indices = self.router.local_row_routes(x)
                if os.getenv("VIDU_PRO_PACK_TP4_SEND") == "1" and x.is_contiguous():
                    from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import pack_tp4_send
                    send, lengths = pack_tp4_send(x,fc1.inv_smooth[:1],weights,indices)
                else:
                    q, scale = pack_rows(x, fc1.inv_smooth[:1])
                    parts = (q.flatten(), scale.view(torch.int8).flatten(),
                             weights.view(torch.int8).flatten(), indices.to(torch.int32).view(torch.int8).flatten())
                    send = torch.cat(parts)
                    lengths = [p.numel() for p in parts]
                recv = send.new_empty((4, send.numel()))
                dist.all_gather_into_tensor(recv.view(-1), send, group=self.tp_group)
                if os.getenv("VIDU_PRO_UNPACK_TP4") == "1":
                    from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import unpack_tp4_payload
                    q, scale, weights, indices = unpack_tp4_payload(recv)
                    if mark: mark("route_wire")
                    return self.run_experts(x, weights, indices, packed_input=(q,scale),
                                            reduce_columns=True, return_planes=return_planes, mark=mark)
                q, scale, weights, indices = (t.contiguous() for t in recv.split(lengths, dim=1))
                return self.run_experts(x, weights.view(torch.float32).view(3096, 8),
                                        indices.view(torch.int32).view(3096, 8).long(),
                                        packed_input=(q.view(3096, 4096), scale.view(torch.float32).view(3096, 1)),
                                        reduce_columns=True, return_planes=return_planes)
            pack_gathered = self.pack_gathered and self.local_fc1_pack and self.fc2_combine_stream is not None
            exchange_router = (self.exchange_router and self.local_fc1_pack and not pack_gathered and
                               self.packed_fc1_routes and self.router.proj.weight.shape == (1024, 4096))
            if pack_gathered:
                # The router already requires the complete BF16 activation. Each
                # rank can also quantize those rows while the router computes.
                x = gather_sequence(x, counts, self.tp_group)
                side = self.fc2_combine_stream
                current_stream = torch.npu.current_stream(x.device)
                side.wait_stream(current_stream)
                with torch.npu.stream(side):
                    x.record_stream(side)
                    packed = pack_rows(x, fc1.inv_smooth[:1])
            elif self.single_input_wire and self.local_fc1_pack and not exchange_router:
                q, s = pack_rows(x, fc1.inv_smooth[:1])
                raw = x.contiguous().view(torch.int8).flatten()
                wire = torch.cat((raw, q.flatten(), s.view(torch.int8).flatten()))
                recv = wire.new_empty((len(counts), wire.numel()))
                dist.all_gather_into_tensor(recv.view(-1), wire, group=self.tp_group)
                x = recv[:, :raw.numel()].contiguous().view(torch.bfloat16).view(sum(counts), -1)
                q0 = raw.numel()
                packed = (recv[:, q0:q0+q.numel()].contiguous().view(sum(counts), -1),
                          recv[:, q0+q.numel():].contiguous().view(torch.float32).view(-1, 1))
            elif self.local_fc1_pack:
                # Shared FC1 smoothing and quantization are row-local. Only the
                # Router needs the full BF16 input; gather its input separately.
                if exchange_router:
                    features, full_work, send = self.router.exchange_features(x)
                else:
                    full = x.new_empty((sum(counts), x.shape[1]))
                    full_work = dist.all_gather_into_tensor(full, x.contiguous(), group=self.tp_group, async_op=True)
                local_quant, local_scale = pack_rows(x, fc1.inv_smooth[:1])
                width = local_quant.shape[1]
                if self.plane_gather:
                    finish_planes = start_plane_gather(local_quant, local_scale, sum(counts), self.tp_group)
                elif self.split_pack_gather:
                    packed, works = gather_packed_rows(local_quant, local_scale, sum(counts), self.tp_group)
                else:
                    wire = torch.cat((local_quant, local_scale.view(torch.int8)), dim=1)
                    packed_wire = wire.new_empty((sum(counts), wire.shape[1]))
                    pack_work = dist.all_gather_into_tensor(packed_wire, wire, group=self.tp_group, async_op=True)
                full_work.wait()
                if mark: mark("pack_and_gather")
                if not exchange_router:
                    x = full
            else:
                x = gather_sequence(x, counts, self.tp_group)
            logits = (F.linear(F.gelu(features).float(), self.router.gate.weight.float())
                      if exchange_router else self.router.local_logits(x))
            work = dist.all_reduce(logits, group=self.tp_group, async_op=True)
            if pack_gathered:
                current_stream.wait_stream(side)
                for plane in packed:
                    plane.record_stream(current_stream)
            elif self.single_input_wire and self.local_fc1_pack and not exchange_router:
                pass  # Both planes arrived in the router input collective.
            elif self.local_fc1_pack:
                if self.plane_gather:
                    packed = finish_planes()
                elif self.split_pack_gather:
                    for transfer in works:
                        transfer.wait()
                else:
                    pack_work.wait()
                    packed = (
                        packed_wire[:, :width].contiguous(),
                        packed_wire[:, width:].contiguous().view(torch.float32),
                    )
            else:
                packed = pack_rows(x, fc1.inv_smooth[:1])
            work.wait()
            if mark: mark("router_and_join")
            weights, indices = self.router.select(logits)
            if mark: mark("select")
            partial = self.run_experts(x, weights, indices, packed_input=packed, reduce_columns=reduce_columns,
                                       return_planes=return_planes, mark=mark)
            if mark: mark("fc2_and_join")
            if reduce_columns:
                return partial
        else:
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


class GroupedMLP(nn.Module):
    def __init__(self, experts: int, hidden: int, ffn: int):
        super().__init__()
        linear = GroupedW4A8Linear
        self.linear_fc1 = linear(experts, hidden, ffn)
        self.linear_fc2 = linear(experts, ffn, hidden)

    def forward(self, x: Tensor, routing: ExpertRouting) -> Tensor:
        hidden = self.linear_fc1(x, routing, gather=True)
        return self.linear_fc2(F.gelu(hidden), routing)


class MLP(nn.Module):
    def __init__(self, hidden: int, ffn: int, tp_group=None):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            size = dist.get_world_size(tp_group)
            ffn = (ffn + size * 128 - 1) // (size * 128) * 128
        linear = W4A8Linear
        self.linear_fc1 = linear(hidden, ffn, bias=False, dtype=torch.bfloat16)
        self.linear_fc2 = linear(ffn, hidden, bias=False, dtype=torch.bfloat16)
        if tp_group is not None:
            self.linear_fc1.tp_partition, self.linear_fc2.tp_partition = "column", "row"

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group)
        out = self.linear_fc2(F.gelu(self.linear_fc1(x)))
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
    ):
        super().__init__()
        self.tp_group = tp_group
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.heads, self.head_dim = heads // size, hidden // heads
        self.avatar_bsnd_attention = avatar and os.environ.get("VIDU_PRO_BSND_ATTENTION") == "1"
        self.avatar_pad_attention_queries = avatar and os.environ.get("VIDU_PRO_PAD_ATTENTION_QUERIES") == "1"
        self.split_long_queries = avatar and os.getenv("VIDU_PRO_SPLIT_LONG_QUERIES") == "1"
        self.avatar_publish_history = None
        self.avatar_wait_history = None
        self.avatar_video_tiled_rope = avatar and os.environ.get("VIDU_PRO_VIDEO_TILED_ROPE") == "1"
        self.avatar_rope_identity = avatar and os.environ.get("VIDU_PRO_ROPE_IDENTITY") == "1"
        self.avatar_split_norm = avatar and os.environ.get("VIDU_PRO_SPLIT_NORM") == "1"
        self.avatar_pack_before_gather = avatar and os.environ.get("VIDU_PRO_PACK_BEFORE_GATHER") == "1"
        self.split_pack_gather = avatar and os.environ.get("VIDU_PRO_SPLIT_PACK_GATHER") == "1"
        self.plane_gather = avatar and os.environ.get("VIDU_PRO_PLANE_GATHER") == "1"
        self.avatar_equal_exchange = avatar and os.environ.get("VIDU_PRO_EQUAL_EXCHANGE") == "1"
        self.avatar_direct_history = avatar and os.environ.get("VIDU_PRO_DIRECT_HISTORY") == "1"
        self.pair_history_rebase = avatar and os.getenv("VIDU_PRO_PAIR_HISTORY_REBASE") == "1"
        self.direct_current = avatar and os.getenv("VIDU_PRO_DIRECT_CURRENT_KV") == "1"
        self.reuse_sink = avatar and os.environ.get("VIDU_PRO_REUSE_SINK") == "1"
        self.sink_workspace = None
        self.avatar_fused_rms = avatar and os.environ.get("VIDU_PRO_FUSED_RMS") == "1"
        self.head_start = self.heads * (dist.get_rank(tp_group) if tp_group is not None else 0)
        linear = W4A8Linear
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

    @staticmethod
    def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """SDPA over ``[batch, tokens, heads, head_dim]``.

        ``F.scaled_dot_product_attention`` expects ``[batch, heads, tokens,
        head_dim]``; the caller holds the checkpoint layout, so the middle two
        axes are swapped here and back on the result.
        """
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2)

    def attend_avatar(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if self.avatar_bsnd_attention and q.device.type == "npu":
            from torch_npu import npu_fusion_attention

            return npu_fusion_attention(
                q, k, v, self.heads, "BSND", scale=self.head_dim**-0.5,
                pre_tockens=2147483647, next_tockens=2147483647,
            )[0]
        return self.attend(q, k, v)

    def rotate_avatar_video(self, value: Tensor, phases: RotaryPhases, identity: Tensor) -> Tensor:
        if (
            self.avatar_video_tiled_rope and value.device.type == "npu"
            and value.dtype == torch.bfloat16 and phases.widths == (32, 48, 48)
        ):
            from vllm_omni.platforms.npu.models.vidu_s3_rotary import video_rotary_bf16

            result = video_rotary_bf16(
                value.transpose(0, 1)[None], phases.cos, phases.sin, sequence_major=True,
                identity=identity if self.avatar_rope_identity else None,
            )[0].transpose(0, 1)
            return result if self.avatar_rope_identity else result + identity
        return apply_rotary(value, phases) + identity

    def project_avatar_video(self, video: Tensor, counts: tuple[int, ...]) -> Tensor:
        layer = self.x_qkv
        if (
            self.avatar_pack_before_gather and self.tp_group is not None and layer.unit_scale is not None
            and len(video) and min(counts) == max(counts)
        ):
            from vllm_omni.platforms.npu.models.vidu_s3 import w4a8_dense_from_packed
            from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import pack_rows

            # The input smoothing vector of a column-sharded layer is shared
            # by all TP ranks. Quantization is row-local and precedes the gather.
            packed, scale = pack_rows(video, layer.inv_smooth)
            if self.plane_gather:
                tensors = start_plane_gather(packed, scale, sum(counts), self.tp_group)()
                return w4a8_dense_from_packed(*tensors, layer.weight, layer.channel_scale, layer.unit_scale, video.dtype)
            if self.split_pack_gather:
                tensors, transfers = gather_packed_rows(packed, scale, sum(counts), self.tp_group)
                for transfer in transfers:
                    transfer.wait()
                return w4a8_dense_from_packed(*tensors, layer.weight, layer.channel_scale, layer.unit_scale, video.dtype)
            width = packed.size(1)
            wire = gather_sequence(torch.cat((packed, scale.view(torch.int8)), dim=1), counts, self.tp_group)
            return w4a8_dense_from_packed(
                wire[:, :width].contiguous(), wire[:, width:].contiguous().view(torch.float32),
                layer.weight, layer.channel_scale, layer.unit_scale, video.dtype,
            )
        return layer(gather_sequence(video, counts, self.tp_group))

    def project_avatar_caption(self, caption: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shape = (self.heads, 3, self.head_dim)
        q, k, v = (x.contiguous() for x in self.c_qkv(caption).unflatten(-1, shape).unbind(-2))
        return self.c_q_layernorm(q), self.c_k_layernorm(k), v

    def attend_avatar_caption(self, q: Tensor, k: Tensor, v: Tensor, counts: tuple[int, ...]) -> Tensor:
        out = self.attend_avatar(q[None], k[None], v[None])
        return reduce_scatter_sequence(self.c_proj(out[0].flatten(1)), counts, self.tp_group)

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
        history_workspace: AvatarHistoryWorkspace | None = None,
        spatial_history: bool = False,
        static_window: bool = False,
    ):
        shape = (self.heads, 3, self.head_dim)
        video_counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        audio_counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        cached_audio = history_workspace.get("audio") if static_window and history_workspace is not None else None
        if cached_audio is None:
            audio = gather_sequence(audio, audio_counts, self.tp_group)
        if caption_kv is None:
            caption_counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = gather_sequence(caption, caption_counts, self.tp_group)
        qkv = self.project_avatar_video(video, video_counts)
        split_norm = (self.avatar_split_norm and self.avatar_fused_rms and qkv.device.type == "npu"
                and qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and qkv.shape == (3096, 3072)
                and shape == (8, 3, 128))
        current_buffers = None
        if self.direct_current and split_norm and self.avatar_video_tiled_rope and not spatial_history and static_window and history_workspace:
            buf = history_workspace.get("attention_kv")
            if buf is not None and pos.video.widths == (32, 48, 48):
                key, value, offset = buf
                current_buffers = key[offset:offset+len(qkv)], value[offset:offset+len(qkv)]
        fused_projected = (split_norm and current_buffers is None and self.avatar_video_tiled_rope
                           and pos.video.widths == (32,48,48) and os.getenv("VIDU_PRO_BK_REGISTER_ROPE") == "1")
        if fused_projected:
            from vllm_omni.platforms.npu.models.vidu_s3_rotary import projected_rotary
            q,k,v,temporal = projected_rotary(qkv,self.q_layernorm.weight,self.k_layernorm.weight,
                                              pos.video,self.r_embed.weight[0].to(qkv.dtype),spatial_history,expanded=True)
            raw_k = None if spatial_history else qkv.unflatten(-1,shape)[:,:,1]
        elif split_norm:
            from vllm_omni.platforms.npu.models.vidu_s3_pro_norm import split_qkv_norm

            q, normalized_k, v = split_qkv_norm(qkv, self.heads, self.q_layernorm.weight, self.k_layernorm.weight,
                                                value_out=None if current_buffers is None else current_buffers[1])
            raw_k = None if spatial_history else qkv.unflatten(-1, shape)[:, :, 1]
        else:
            q, raw_k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        if cached_audio is None:
            aq, raw_ak, av = (x.contiguous() for x in self.a_qkv(audio).unflatten(-1, shape).unbind(-2))
        else:
            raw_ak, ak, av = cached_audio
        if caption_kv is None:
            cq, ck, cv = self.project_avatar_caption(caption)
            if caption_pending is not None:
                caption_pending.append((ck, cv))
        else:
            ck, cv = caption_kv
        identity = self.r_embed.weight[0].to(q.dtype)
        if not fused_projected:
            q = self.rotate_avatar_video(q if split_norm else self.q_layernorm(q, fused=self.avatar_fused_rms),
                                         pos.video, identity)
        if not split_norm:
            normalized_k = self.k_layernorm(raw_k, fused=self.avatar_fused_rms)
        if current_buffers is None and not fused_projected:
            k = self.rotate_avatar_video(normalized_k, pos.video, identity)
        elif current_buffers is not None:
            from vllm_omni.platforms.npu.models.vidu_s3_rotary import video_rotary_bf16
            k = current_buffers[0]
            video_rotary_bf16(normalized_k.transpose(0,1)[None],pos.video.cos,pos.video.sin,
                              sequence_major=True,out=k.transpose(0,1)[None],identity=identity)
        if cached_audio is None:
            aq = apply_rotary(self.a_q_layernorm(aq), pos.audio)
            ak = apply_rotary(self.a_k_layernorm(raw_ak), pos.audio)
            if static_window and history_workspace is not None:
                history_workspace["audio"] = (raw_ak, ak, av)
        current = None
        if spatial_history and self.avatar_publish_history is not None:
            if not fused_projected:
                temporal = normalized_k[..., : pos.video.widths[0]].contiguous()
            current = AvatarSpatialHistory(k, v, self.a_k_layernorm(raw_ak), av, temporal, len(pos.history_video.cos))
            self.avatar_publish_history(current)
        assembled = (
            history_workspace.get("attention_kv")
            if static_window and history_workspace is not None
            else None
        )
        video_keys, video_values, audio_keys, audio_values = [], [], [], []
        direct_history = False
        if history and assembled is None:
            if self.avatar_wait_history is not None:
                self.avatar_wait_history(history)
            cached = history_workspace.get("kv") if history_workspace is not None else None
            direct_history = (
                self.avatar_direct_history and static_window and cached is None
                and q.device.type == "npu" and q.dtype == torch.bfloat16 and self.head_dim == 128
                and pos.history_video.widths[0] == 32 and isinstance(history[0], AvatarSpatialHistory)
                and pos.history_video.cos.stride(-1) == pos.history_video.sin.stride(-1) == 1
                and all(chunk.temporal_key.is_contiguous() for chunk in history)
            )
            if direct_history:
                video_keys.extend(chunk.key for chunk in history)
                video_values.extend(chunk.value for chunk in history)
                hak = apply_rotary(torch.cat([chunk.audio_key for chunk in history]), pos.history_audio)
                history_audio_value = torch.cat([chunk.audio_value for chunk in history])
            elif cached is None:
                if isinstance(history[0], AvatarSpatialHistory):
                    hk = avatar_history_key(history, pos, identity)
                    hv, hak, history_audio_value = (
                        torch.cat([chunk[index] for chunk in history]) for index in (1, 2, 3)
                    )
                    hak = apply_rotary(hak, pos.history_audio)
                else:
                    hk, hv, hak, history_audio_value = (torch.cat(parts) for parts in zip(*history))
                    hk = apply_rotary(self.k_layernorm(hk), pos.history_video) + identity
                    hak = apply_rotary(self.a_k_layernorm(hak), pos.history_audio)
                if history_workspace is not None and not static_window:
                    history_workspace["kv"] = (hk, hv, hak, history_audio_value)
            else:
                hk, hv, hak, history_audio_value = cached
            if not direct_history:
                video_keys.append(hk)
                video_values.append(hv)
            video_keys.append(hak)
            video_values.append(history_audio_value)
            audio_keys.append(hak)
            audio_values.append(history_audio_value)

        ref_out = None
        if reference_kv is not None:
            rk, rv = reference_kv
            if assembled is None:
                video_keys.append(rk)
                video_values.append(rv)
        elif pos.references is not None:
            ref_counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = gather_sequence(refs, ref_counts, self.tp_group)
            rq, rk, rv = (x.contiguous() for x in self.x_qkv(refs).unflatten(-1, shape).unbind(-2))
            identity = self.r_embed(pos.reference_ids).to(rk.dtype).unsqueeze(1)
            rk = apply_rotary(self.k_layernorm(rk), pos.references) + identity
            if reference_pending is not None:
                reference_pending.append((rk, rv))
            video_keys.append(rk)
            video_values.append(rv)
            if self.c_proj is not None:
                rq = apply_rotary(self.q_layernorm(rq), pos.references) + identity
                # Keep each image's Q quantization boundary, as in RIST2V.
                outputs = [
                    self.attend_avatar(query[None], rk[None], rv[None])[0]
                    for query in rq.split(pos.reference_sizes)
                ]
                ref_out = self.x_proj(heads_to_sequence(torch.cat(outputs), ref_counts, self.tp_group).flatten(1))
        if assembled is None:
            current_start = sum(len(key) for key in video_keys)
            previous = self.sink_workspace if self.reuse_sink and direct_history else None
            length = current_start + len(k) + len(ak) + len(ck)
            if (os.getenv("VIDU_PRO_DIRECT_HEAD_HISTORY") == "1" and os.getenv("VIDU_PRO_HEAD_BATCH_KV") == "1"
                    and self.avatar_bsnd_attention and self.avatar_pad_attention_queries and static_window
                    and history_workspace is not None and not self.direct_current and not self.reuse_sink
                    and length >= 23000 and dist.get_rank() >= 4 and q.shape == (3096,8,128)
                    and q.dtype == torch.bfloat16 and q.device.type == "npu"):
                hk,hv = (torch.cat([part.transpose(0,1) for part in parts],dim=1)
                         for parts in ((*video_keys,k,ak,ck),(*video_values,v,av,cv)))
                vid_key,vid_value = hk.transpose(0,1),hv.transpose(0,1)
                history_workspace["head_batch_kv"] = hk.unsqueeze(2),hv.unsqueeze(2)
            elif (previous is not None and len(previous[0]) == length and len(history) >= 2
                    and previous[2] is history[0] and previous[3] is history[1]
                    and history[0].video_start == 0 and history[1].video_start == len(history[0].key)):
                vid_key, vid_value = previous[:2]
                start = len(history[0].key) + len(history[1].key)
                torch.cat((*video_keys[2:], k, ak, ck), out=vid_key[start:])
                torch.cat((*video_values[2:], v, av, cv), out=vid_value[start:])
            else:
                vid_key = torch.cat((*video_keys, k, ak, ck))
                vid_value = torch.cat((*video_values, v, av, cv))
            if self.reuse_sink and direct_history and len(history) >= 2:
                self.sink_workspace = vid_key, vid_value, history[0], history[1]
            if direct_history:
                from vllm_omni.platforms.npu.models.vidu_s3_rotary import write_history_time

                start = 0
                skip_next = False
                for index, chunk in enumerate(history):
                    if skip_next:
                        skip_next = False
                        continue
                    end = start + len(chunk.key)
                    if start != chunk.video_start:
                        if self.pair_history_rebase and vid_key.is_contiguous() and index + 1 < len(history):
                            other = history[index + 1]
                            if end != other.video_start and chunk.temporal_key.shape == other.temporal_key.shape:
                                from vllm_omni.platforms.npu.models.vidu_s3_rotary import write_two_history_segments

                                write_two_history_segments(vid_key[start:], chunk.temporal_key, other.temporal_key,
                                                           pos.history_video.cos[start:], pos.history_video.sin[start:], identity)
                                start = end + len(other.key)
                                skip_next = True
                                continue
                        write_history_time(
                            vid_key[start:end], chunk.temporal_key,
                            pos.history_video.cos[start:end], pos.history_video.sin[start:end], identity,
                        )
                    start = end
            if static_window and history_workspace is not None:
                history_workspace["attention_kv"] = (vid_key, vid_value, current_start)
        else:
            vid_key, vid_value, current_start = assembled
            if current_buffers is None and "head_batch_kv" not in history_workspace:
                vid_key[current_start : current_start + len(k)].copy_(k)
                vid_value[current_start : current_start + len(v)].copy_(v)
        queries = q[None]
        split_long = (self.split_long_queries and self.avatar_bsnd_attention and static_window
                      and q.device.type == "npu" and q.dtype == torch.bfloat16
                      and q.shape == (3096, 8, 128) and len(vid_key) >= 23000)
        if (
            not split_long and self.avatar_pad_attention_queries and self.avatar_bsnd_attention and q.device.type == "npu"
            and q.dtype == torch.bfloat16 and q.shape == (3096, 8, 128) and len(vid_key) >= 16000
        ):
            # The Ascend kernel tiles this Q length differently. Attention is
            # unmasked and queries are independent; real queries see the same KV.
            target = 3296 if os.environ.get("VIDU_PRO_QPAD3296") == "1" else 3328
            queries = F.pad(queries, (0, 0, 0, 0, 0, target - len(q)))
        sample = getattr(self,"query_sample",None)
        if sample is not None:
            begin,end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            begin.record()
        if split_long:
            out = torch.cat([self.attend_avatar(part, vid_key[None], vid_value[None])
                             for part in queries.split((2304, 792), dim=1)], dim=1)
            if not getattr(type(self), "_reported_query_split", False):
                print("Vidu Pro: backbone attention split 2304+792 real queries", flush=True)
                type(self)._reported_query_split = True
        elif (os.getenv("VIDU_PRO_TND_QUERY_VIEW") == "1" and self.avatar_bsnd_attention and static_window
                and queries.shape == (1,3328,8,128) and len(vid_key) >= 23000 and q.device.type == "npu"):
            import torch_npu
            out = torch_npu.npu_fusion_attention(
                queries[0], vid_key, vid_value, 8, "TND", scale=self.head_dim**-0.5,
                actual_seq_qlen=[queries.shape[1]], actual_seq_kvlen=[len(vid_key)],
                pre_tockens=2147483647, next_tockens=2147483647,
            )[0].unsqueeze(0)
        elif (os.getenv("VIDU_PRO_HEAD_BATCH_KV") == "1" and self.avatar_bsnd_attention and static_window
                and history_workspace is not None and current_buffers is None and queries.shape == (1,3328,8,128)
                and (os.getenv("VIDU_PRO_HEAD_BATCH_STEADY") != "1" or
                     (len(vid_key) >= 23000 and dist.get_rank() >= 4))
                and len(vid_key) >= 16000 and q.device.type == "npu"):
            head_kv = history_workspace.get("head_batch_kv")
            if head_kv is None:
                head_kv = tuple(z.transpose(0,1).contiguous().unsqueeze(2) for z in (vid_key,vid_value))
                history_workspace["head_batch_kv"] = head_kv
            elif assembled is not None:
                for dst,src in zip(head_kv,(k,v)):
                    dst[:,current_start:current_start+len(k),0].copy_(src.transpose(0,1))
            import torch_npu
            hq = queries[0].transpose(0,1).contiguous().unsqueeze(2)
            out = torch_npu.npu_fusion_attention(hq,*head_kv,1,"BSND",scale=self.head_dim**-0.5,
                        pre_tockens=2147483647,next_tockens=2147483647)[0][:,:,0].transpose(0,1).contiguous()[None]
        else:
            out = self.attend_avatar(queries, vid_key[None], vid_value[None])
        if sample is not None:
            end.record()
            sample[1].append((sample[0],queries.shape[1],len(vid_key),begin,end))
        if queries.size(1) != len(q):
            out = out[:, :len(q)]
        video_out = self.x_proj(
            heads_to_sequence(out[0], video_counts, self.tp_group, equal_splits=self.avatar_equal_exchange).flatten(1)
        )
        audio_out = None
        if cached_audio is None:
            out = self.attend_avatar(
                aq[None], torch.cat((*audio_keys, ak, ck))[None], torch.cat((*audio_values, av, cv))[None],
            )
            audio_out = reduce_scatter_sequence(self.a_proj(out[0].flatten(1)), audio_counts, self.tp_group)
        caption_out = None
        if self.c_proj is not None and caption_kv is None:
            caption_out = self.attend_avatar_caption(cq, ck, cv, caption_counts)
        if current is None and spatial_history:
            if not fused_projected:
                temporal = normalized_k[..., : pos.video.widths[0]].contiguous()
            current = AvatarSpatialHistory(k, v, self.a_k_layernorm(raw_ak), av, temporal, len(pos.history_video.cos))
        elif current is None:
            current = (raw_k, v, raw_ak, av)
        return video_out, audio_out, ref_out, caption_out, current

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
            rq = apply_rotary(self.q_layernorm(rq), rope, fused=True)
            rk = apply_rotary(self.k_layernorm(rk), rope, fused=True)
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
        q = apply_rotary(self.q_layernorm(q), pos.video, fused=True)
        k = apply_rotary(normalized_k, pos.video, fused=True)
        if source is not None:
            qkv = self.x_qkv(gather_sequence(source, counts, self.tp_group))
            sq, sk, sv = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
            del qkv
            sq = apply_rotary(self.q_layernorm(sq), pos.video, fused=True)
            sk = apply_rotary(self.k_layernorm(sk), pos.video, fused=True)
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
    ):
        super().__init__()
        self.last = last
        self.tp_group = tp_group
        self.avatar_fused_rms = avatar and os.environ.get("VIDU_PRO_FUSED_RMS") == "1"
        self.avatar_fused_audio_rms = avatar and os.environ.get("VIDU_PRO_FUSED_AUDIO_RMS") == "1"
        self.x_adamod, self.c_adamod = (
            AdaLN(hidden, dtype=torch.bfloat16),
            AdaLN(hidden, dtype=torch.bfloat16),
        )
        self.norm = RMSNorm(hidden, affine=False)
        self.norm_planes = avatar and os.environ.get("VIDU_PRO_NORM_PLANES") == "1"
        self.self_attention = MoEAttention(
            hidden,
            heads,
            reference_embeddings,
            avatar=avatar,
            last=last,
            tp_group=tp_group,
        )
        if first:
            self.x_mlp = MLP(hidden, ffn, tp_group if avatar else None)
        else:
            self.x_mlp = MoE(
                hidden,
                num_experts,
                expert_hidden_size,
                top_k,
                tp_group,
            )
        self.c_mlp = None if last else MLP(hidden, condition_ffn, tp_group)
        self.a_adamod = AdaLN(hidden, dtype=torch.bfloat16) if avatar else None
        if avatar:
            self.a_mlp = MLP(hidden, condition_ffn, tp_group)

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

    def finish_avatar_caption(self, caption: Tensor, attended: Tensor, counts: tuple[int, ...]) -> Tensor:
        _, cg, cms, cmg = self.c_modulation.unbind(0)
        caption = caption + self.norm(attended) * cg
        return caption + self.norm(self.c_mlp(self.norm(caption) * cms, counts)) * cmg

    def precompute_avatar_caption(
        self, caption: Tensor, counts: tuple[int, ...]
    ) -> tuple[Tensor, AvatarCaptionKV]:
        attn = self.self_attention
        cs = self.c_modulation[0]
        q, k, v = attn.project_avatar_caption(gather_sequence(self.norm(caption) * cs, counts, self.tp_group))
        if not self.last:
            attended = attn.attend_avatar_caption(q, k, v, counts)
            caption = self.finish_avatar_caption(caption, attended, counts)
        return caption, (k, v)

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
        history_workspace: AvatarHistoryWorkspace | None = None,
        spatial_history: bool = False,
        static_window: bool = False,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        cs = self.c_modulation[0]
        ref_input = refs
        if pos.references is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            ref_input = self.norm(refs) * rs
        vx, ax, rx, cx, current = self.self_attention.avatar(
            self.norm(video, gain=xs, fused=self.avatar_fused_rms),
            None if static_window and history_workspace is not None and "audio" in history_workspace
            else self.norm(audio, gain=audio_attn_scale, fused=self.avatar_fused_audio_rms),
            ref_input,
            self.norm(caption) * cs if caption_kv is None else None,
            pos,
            history,
            caption_kv=caption_kv,
            caption_pending=caption_pending,
            reference_kv=reference_kv,
            reference_pending=reference_pending,
            history_workspace=history_workspace,
            spatial_history=spatial_history,
            static_window=static_window,
        )
        if rx is not None:
            refs = refs + self.norm(rx) * rg
            counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * rms, counts)) * rmg
        video = self.norm(vx, gain=xg, residual=video, fused=self.avatar_fused_rms)
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        normalized = self.norm(video, gain=xms, fused=self.avatar_fused_rms)
        if self.norm_planes and self.avatar_fused_rms and isinstance(self.x_mlp, MoE) and video.is_contiguous():
            update = self.x_mlp(normalized, counts, return_planes=True)
            if update.ndim == 3:
                from vllm_omni.platforms.npu.models.vidu_s3_pro_norm import rms_from_reduced_columns

                video = rms_from_reduced_columns(update, xmg, video)
            else:
                video = self.norm(update, gain=xmg, residual=video, fused=True)
        else:
            video = self.norm(self.x_mlp(normalized, counts), gain=xmg, residual=video, fused=self.avatar_fused_rms)
        if ax is not None:
            audio = self.norm(ax, gain=ag, residual=audio, fused=self.avatar_fused_audio_rms)
            counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
            normalized_audio = self.norm(audio, gain=ams, fused=self.avatar_fused_audio_rms)
            audio = self.norm(
                self.a_mlp(normalized_audio, counts), gain=amg, residual=audio, fused=self.avatar_fused_audio_rms
            )
        if not self.last and caption_kv is None:
            counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = self.finish_avatar_caption(caption, cx, counts)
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
        return self.linear(self.norm(x) * self.scale[step])
