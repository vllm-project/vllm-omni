# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/dense_refiner.py).
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .kernels.rope import (
    RotaryPhases,
    apply_rotary,
    temporal_rotary,
    video_rotary,
)
from .layers import GatedMLP, Int8Linear, RMSNorm, TimestepEmbedding, move_adaln_to_device, vidu_attention
from .refiner_collectives import (
    PendingHeadExchange,
    RefinerAsyncAudioExchange,
    RefinerPackedAVExchange,
)
from .utils import (
    ViduS3AvatarRefinerRequest,
    ViduS3EditingRefinerRequest,
    ascend_fast_mode,
    gather_sequence,
    heads_to_sequence,
    is_gpu_collective_backend,
    is_gpu_device,
    resolve_gpu_device,
    sequence_counts,
    sequence_to_heads,
    split_sequence,
)
from .weights import load_weights, resolve_checkpoint

Positions = tuple[Tensor | int, RotaryPhases, RotaryPhases | None]


class CachedVideoProjection(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1)).bfloat16().contiguous()
        return F.linear(flat, self.weight).view(*x.shape[:-1], self.weight.size(0)).to(x.dtype)


def noise_refiner_frames(frames: Tensor, seed: int, start: int, *, async_copy: bool = False) -> None:
    noise_device = torch.device("cpu") if frames.device.type == "npu" else frames.device
    pinned = async_copy and frames.device.type == "npu"
    batch_copy = (frames.device.type == "npu" and os.environ.get("VIDU_PRO_BATCH_REF_NOISE") == "1"
                  and frames.shape[0] == 1 and frames.shape[2] == 3 and frames.dtype == torch.float32)
    if batch_copy:
        # Keep each CPU RNG call contiguous with its original CHW shape and seed.
        host = torch.empty((3, frames.size(1), *frames.shape[-2:]), device="cpu",
                           pin_memory=True, dtype=torch.float32)
    for offset in range(frames.shape[2]):
        # Keep the existing per-frame seed convention independent of chunk boundaries.
        key = f"astra-windowed-refiner-v1:{seed}:{start + offset}".encode("ascii")
        noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
        generator = torch.Generator(device=noise_device).manual_seed(noise_seed)
        frame = frames[0, :, offset]
        if batch_copy:
            torch.randn(frame.shape, generator=generator, out=host[offset])
            continue
        noise = torch.randn(
            frame.shape, generator=generator, device=noise_device, dtype=torch.float32,
            pin_memory=pinned,
        )
        frame.copy_(0.5 * frame + 0.5 * noise.to(frame.device, non_blocking=pinned))
    if batch_copy:
        noise = host.to(frames.device, non_blocking=True).transpose(0, 1).unsqueeze(0)
        frames.copy_(0.5 * frames + 0.5 * noise)


class ViduS3DenseRefiner(nn.Module):
    """A learned 2x upscaler followed by one t=0.5 refinement step."""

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
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
        compact_avatar_modulation: bool = False,
        native_avatar_norm: bool = False,
        tiled_avatar_rope: bool = False,
        transposed_avatar_int8: bool = False,
        overlap_avatar_video_values: bool = False,
        sequence_major_avatar_attention: bool = False,
        joint_avatar_qkv_buffer: bool = False,
        predequant_avatar_fc2: bool = False,
        cache_avatar_positions: bool = False,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        gemm_backend = self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(f"Refiner gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}")
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Refiner requires BF16 activations")
        self.device = resolve_gpu_device(device)
        if self.device.type != "npu" and not is_gpu_device(self.device):
            raise ValueError("Refiner requires a GPU or Ascend NPU device")
        self.task, self.gemm_backend, self.dtype = task, gemm_backend, torch.bfloat16
        self.cp_group = cp_group
        self.compact_avatar_modulation = compact_avatar_modulation

        if path is None:
            raise ValueError("Refiner requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        avatar = task == "avatar"
        channels = config["video_channels"]
        dac_channels = config["dac_channels"] if avatar else 0
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        if cp_size == 1:
            self.cp_group = cp_group = None
        else:
            backend = dist.get_backend(cp_group)
            compatible = backend == "hccl" if self.device.type == "npu" else is_gpu_collective_backend(backend)
            if not compatible:
                raise ValueError("Refiner requires an HCCL CP group on NPU or NCCL/MCCL on GPU")
        self.packed_av = None
        self.async_audio = None
        self.prune_last_audio = False
        self.skip_prefix_queries = avatar and os.environ.get("VIDU_PRO_SKIP_PREFIX_QUERIES") == "1"
        self.equal_video_splits = False
        self.cache_avatar_positions = avatar and cache_avatar_positions
        if overlap_avatar_video_values:
            if not avatar or self.device.type != "npu" or cp_group is None or cp_size != 4:
                raise ValueError("Video V exchange overlap requires the Ascend Avatar Refiner CP4 group")
            self.async_audio = RefinerAsyncAudioExchange(cp_group, "video-qkv")
            self.async_audio.pipeline_av = os.environ.get("VIDU_PRO_PIPELINE_AV") == "1"
            if self.async_audio.pipeline_av:
                self.async_audio.async_video_output = True
        if sequence_major_avatar_attention and not (
            avatar and self.device.type == "npu" and cp_size == 4 and native_avatar_norm
            and tiled_avatar_rope and hidden // heads == 128
        ):
            raise ValueError("BSND attention requires the Ascend Avatar Refiner CP4 with native norm and tiled RoPE")
        if joint_avatar_qkv_buffer and not (sequence_major_avatar_attention and overlap_avatar_video_values):
            raise ValueError("Joint QKV buffers require BSND attention and overlapping the video V exchange")
        if predequant_avatar_fc2 and not (
            avatar and ascend_fast_mode(self.device) and cp_size == 4
            and gemm_backend == "int8" and transposed_avatar_int8
        ):
            raise ValueError("Predequantized FC2 requires Ascend Avatar Refiner CP4 with transposed INT8 projections")
        self.rope_interpolate_factor = config["rope_interpolate_factor"] if avatar else 1.0
        if not math.isfinite(self.rope_interpolate_factor) or self.rope_interpolate_factor <= 0:
            raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(channels, hidden, dtype=torch.bfloat16), RMSNorm(hidden, dtype=torch.bfloat16)
            )
            self.a_embed = (
                nn.Sequential(
                    nn.Linear(dac_channels, hidden, dtype=torch.bfloat16),
                    RMSNorm(hidden, dtype=torch.bfloat16),
                )
                if avatar
                else None
            )
            self.timestep_embed = TimestepEmbedding(hidden, dtype=torch.bfloat16)
            self.vidu_blocks = nn.ModuleList(
                RefinerBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    quantized=gemm_backend == "int8",
                    cp_group=cp_group,
                    tp_group=tp_group,
                    native_avatar_norm=avatar and native_avatar_norm,
                    tiled_avatar_rope=avatar and tiled_avatar_rope,
                )
                for _ in range(depth)
            )
            self.final_layer = FinalLayer(hidden, channels)
            self.upscaler = LatentUpscaler(channels, config["upscaler_channels"], config["upscaler_blocks"]).float()
        load_weights(self, self.path)
        for block in self.vidu_blocks:
            block.self_attention.sequence_major_attention = sequence_major_avatar_attention
            block.self_attention.joint_qkv_buffer = joint_avatar_qkv_buffer
        if avatar and transposed_avatar_int8:
            for block in self.vidu_blocks:
                for layer in (block.self_attention.x_qkv, block.self_attention.x_proj,
                              block.x_mlp.linear_fc1, block.x_mlp.linear_fc2):
                    if isinstance(layer, Int8Linear):
                        layer.experimental_transposed_int8 = True
        precompute_device = self.device if ascend_fast_mode(self.device) else torch.device("cpu")
        if precompute_device.type == "npu":
            move_adaln_to_device(self.device, self.timestep_embed, (*self.vidu_blocks, self.final_layer))
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(torch.tensor([time], dtype=self.dtype, device=precompute_device))
                for time in (0.0, 0.5)
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        if predequant_avatar_fc2:
            # Build the dense cache while the checkpoint tensors are on CPU.
            # Converting each resident weight to NZ at first request is costly.
            half_fc1 = os.environ.get("VIDU_PRO_RESIDENT_HALF_FC1") == "1"
            nz_mlp = os.getenv("VIDU_PRO_REF_MLP_NZ") == "1"
            for block_index, block in enumerate(self.vidu_blocks):
                projections = [block.x_mlp.linear_fc2]
                if os.environ.get("VIDU_PRO_CACHE_AV_PROJECTIONS") == "1":
                    projections.extend((block.self_attention.x_qkv, block.self_attention.x_proj))
                for projection in projections:
                    projection.prepare_predequant_weight()
                    projection.experimental_predequant = True
                    if (projection is block.x_mlp.linear_fc2
                            and os.environ.get("VIDU_PRO_REFINER_FC2_KN") == "1"):
                        # Preserve the (N,K) logical shape while storing K,N
                        # contiguously for the matmul used by F.linear.
                        projection._predequant_weight = projection._predequant_weight.T.contiguous().T
                dense_av = os.environ.get("VIDU_PRO_DENSE_AV_ONLY") == "1"
                if dense_av or os.environ.get("VIDU_PRO_DENSE_OUT_ONLY") == "1":
                    targets = [(block.self_attention, "x_proj"), (block.x_mlp, "linear_fc2")]
                    if dense_av:
                        targets.insert(0, (block.self_attention, "x_qkv"))
                    for module, name in targets:
                        source = getattr(module, name)
                        if source._predequant_weight is None:
                            source.prepare_predequant_weight()
                        assert source.bias is None
                        setattr(module, name, CachedVideoProjection(source._predequant_weight))
                elif half_fc1 or nz_mlp:
                    mlp = block.x_mlp
                    mlp.linear_fc2 = CachedVideoProjection(mlp.linear_fc2._predequant_weight)
                    if nz_mlp or block_index < len(self.vidu_blocks) // 2:
                        mlp.linear_fc1.prepare_predequant_weight()
                        mlp.linear_fc1 = CachedVideoProjection(mlp.linear_fc1._predequant_weight)
        self.to(self.device, non_blocking=precompute_device.type == "npu").eval().requires_grad_(False)
        if predequant_avatar_fc2 and nz_mlp:
            import torch_npu
            allow = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
            try:
                torch.npu.config.allow_internal_format = True
                for block in self.vidu_blocks:
                    for fc in (block.x_mlp.linear_fc1, block.x_mlp.linear_fc2):
                        fc.weight = torch_npu.npu_format_cast(fc.weight, 29)
            finally:
                torch.npu.config.allow_internal_format = allow
        if predequant_avatar_fc2 and os.getenv("VIDU_PRO_REF_FC2_NZ") == "1":
            import torch_npu
            allow = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
            try:
                torch.npu.config.allow_internal_format = True
                for block in self.vidu_blocks:
                    fc2 = block.x_mlp.linear_fc2
                    if isinstance(fc2, Int8Linear) and fc2._predequant_weight is not None:
                        fc2._predequant_weight = torch_npu.npu_format_cast(fc2._predequant_weight, 29)
            finally:
                torch.npu.config.allow_internal_format = allow
        self._block_events = None
        if os.getenv("VIDU_PRO_REF_BLOCK_EVENTS") == "1" and cp_size == 4 and dist.get_rank(cp_group) in (0, 3):
            self._block_events = []
            block = self.vidu_blocks[12]
            def mark(label):
                e = torch.npu.Event(enable_timing=True)
                e.record()
                self._block_events.append((label, e))
            block.self_attention._fia_mark = mark
            for label, module in (("block", block), ("attn", block.self_attention),
                                  ("qkv", block.self_attention.x_qkv), ("proj", block.self_attention.x_proj),
                                  ("fc1", block.x_mlp.linear_fc1), ("fc2", block.x_mlp.linear_fc2)):
                module.register_forward_pre_hook(lambda m, args, label=label: mark(label + "_in"))
                module.register_forward_hook(lambda m, args, result, label=label: mark(label + "_out"))
        self.reset()

    @torch.inference_mode()
    def infer(self, request: ViduS3AvatarRefinerRequest | ViduS3EditingRefinerRequest) -> Tensor:
        avatar = self.task == "avatar"
        video = request.video_latent
        channels = self.patch_embed[0].in_features
        if video.ndim != 5 or video.shape[:2] != (1, channels):
            raise ValueError(f"video_latent must have shape [1,{channels},T,h,w]")
        frames, height, width = video.shape[2:]
        previous = self.previous_lr
        first = previous is None
        start, seed = request.latent_start, request.seed
        if start != self.next_start:
            raise ValueError(f"Expected latent_start={self.next_start}, got {start!r}")
        if avatar:
            body = frames - int(first)
            if not 1 <= body <= 3:
                raise ValueError(
                    "Avatar needs an LR head plus 1–3 body frames on its first call; later calls take 1–3 body frames"
                )
        elif frames != 1:
            raise ValueError("Editing requires one LR frame per call")
        reference = request.reference_latent
        prefix = int(avatar or not first)
        if prefix:
            shape = (1, channels, 1, 2 * height, 2 * width)
            if reference is None or reference.shape != shape:
                raise ValueError(f"{self.task} refiner requires an HR reference_latent shaped {shape}")
        elif reference is not None:
            raise ValueError("The first Editing chunk must have reference_latent=None")
        dac = audio = None
        if avatar:
            dac = request.audio_ref
            count, dac_channels = round(25 * body / 3), self.a_embed[0].in_features
            if dac is None or dac.shape != (1, dac_channels, count):
                raise ValueError(f"Avatar requires DAC audio_ref shaped [1,{dac_channels},{count}]")
            dac = dac.to(self.device, self.dtype)
            audio = dac if self.dac_tail is None else torch.cat((self.dac_tail, dac), dim=-1)

        video = video.to(self.device, torch.float32)
        prepared = getattr(request, "upscaled_latent", None)
        pre_noised = avatar and request.upscaled_latent_noised
        if pre_noised and prepared is None:
            raise ValueError("Precomputed Refiner noise requires a supplied upscaled latent")
        first_new = start + int(avatar and first)
        with torch.autocast(self.device.type, enabled=False):
            if prepared is None:
                window = video if first else torch.cat((previous, video), dim=2)
                state = self.upscaler(window)
            else:
                expected = (1, channels, frames + int(not first), 2 * height, 2 * width)
                if prepared.shape != expected or prepared.device != self.device or prepared.dtype != torch.float32:
                    raise ValueError("Precomputed upscaler output must match the Refiner window")
                state = prepared
            if reference is not None:
                state[:, :, :1] = reference.to(self.device, torch.float32)
            new = state[:, :, prefix:]
            if not pre_noised:
                noise_refiner_frames(new, seed, first_new)
            positions = self.prepare_positions(state, audio)
            velocity = self.forward_with_positions(state, audio, positions,
                discard_reference_mlp=bool(avatar and prefix and (os.environ.get("VIDU_PRO_DROP_REF_MLP") == "1"
                                          or os.getenv("VIDU_PRO_FINAL_LIVE_ONLY") == "1")),
                unused_prefix_tokens=height*width*4 if self.skip_prefix_queries and prefix else 0)
            new.sub_(0.5 * velocity[:, :, prefix:])
        self.previous_lr = video[:, :, -1:].clone()
        self.dac_tail = None if dac is None else dac[..., -2:].clone()
        self.next_start = start + frames
        return state if avatar and first else new

    def prepare_positions(self, state: Tensor, audio_ref: Tensor | None) -> Positions:
        _, _, frames, height, width = state.shape
        avatar = self.task == "avatar"
        key = (frames, height, width, None if audio_ref is None else audio_ref.shape[-1])
        if self.cache_avatar_positions and self._avatar_positions is not None:
            previous_key, positions = self._avatar_positions
            if previous_key == key:
                return positions
        head_dim = self.patch_embed[0].out_features // self.num_heads
        video_rope = video_rotary(((frames, height, width),), 0, head_dim, state.device, mode="exp")
        if (os.getenv("VIDU_PRO_REGISTER_ROTARY") == "1" and avatar and state.device.type=="npu"
                and (frames,height,width,head_dim)==(4,86,48,128)):
            from vllm_omni.platforms.npu.models.vidu_s3_rotary import expand_refiner_phases
            video_rope.cos._vidu_expanded = expand_refiner_phases(video_rope)
        selector = None
        if not avatar or self.compact_avatar_modulation:
            counts = sequence_counts(frames * height * width, self.cp_group)
            rank = dist.get_rank(self.cp_group) if self.cp_group is not None else 0
            start = sum(counts[:rank])
            boundary = (1 if avatar else frames - 1) * height * width
            if start >= boundary or start + counts[rank] <= boundary:
                selector = int(start >= boundary)
        if selector is None:
            selector = torch.arange(frames, device=state.device) >= (1 if avatar else frames - 1)
            selector = split_sequence(selector.repeat_interleave(height * width).long(), self.cp_group)
        audio_rope = None
        if avatar:
            audio_rope = temporal_rotary(
                0,
                audio_ref.shape[-1],
                head_dim // 4,
                state.device,
                mode="exp",
                interpolation=self.rope_interpolate_factor,
            )
        positions = selector, video_rope, audio_rope
        if self.cache_avatar_positions:
            # Relative phases always start at zero; they depend on the window
            # geometry and DAC history length, independent of the latent data.
            self._avatar_positions = key, positions
        return positions

    def forward_with_positions(self, state: Tensor, audio_ref: Tensor | None, positions: Positions,
                               *, unused_prefix_tokens: int = 0, discard_reference_mlp: bool = False) -> Tensor:
        batch, _, frames, height, width = state.shape
        selector, video_rope, audio_rope = positions
        video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
        video = self.patch_embed(split_sequence(video, self.cp_group).transpose(0, 1))
        audio = None
        if self.task == "avatar":
            audio = audio_ref.permute(2, 0, 1).to(self.dtype)
            audio = self.a_embed(split_sequence(audio, self.cp_group).transpose(0, 1))
        last = len(self.vidu_blocks) - 1
        joint_scratch = [] if os.environ.get("VIDU_PRO_REUSE_JOINT") == "1" else None
        for index, block in enumerate(self.vidu_blocks):
            video, audio = block(
                video,
                audio,
                selector,
                video_rope,
                audio_rope,
                packed_av=self.packed_av,
                joint_scratch=joint_scratch,
                async_audio=self.async_audio,
                video_only=(self.prune_last_audio or unused_prefix_tokens > 0 or
                            (self.task == "avatar" and os.getenv("VIDU_PRO_FINAL_LIVE_ONLY") == "1")) and index == last,
                unused_prefix_tokens=unused_prefix_tokens if index == last else 0,
                discard_video_mlp=(discard_reference_mlp and index == last and
                                   isinstance(selector, int) and selector == 0),
                equal_video_splits=self.equal_video_splits,
            )
        if (discard_reference_mlp and isinstance(selector, int) and selector == 0
                and os.getenv("VIDU_PRO_FINAL_LIVE_ONLY") == "1"):
            velocity = video.new_zeros((video.shape[1],video.shape[0],self.final_layer.linear.out_features))
        else:
            velocity = self.final_layer(video, selector).transpose(0, 1)
        velocity = gather_sequence(
            velocity,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        return velocity.reshape(frames, height, width, batch, -1).permute(3, 4, 0, 1, 2).float()

    def reset(self) -> None:
        if os.getenv("VIDU_PRO_MLP_MEMORY_LOG") == "1" and self.device.type == "npu":
            print("VIDU_REF_MEMORY",dist.get_rank(),torch.npu.max_memory_allocated(self.device),
                  torch.npu.max_memory_reserved(self.device),flush=True)
        if self._block_events:
            self._block_events[-1][1].synchronize()
            origin = self._block_events[0][1]
            print("VIDU_REF_BLOCK", dist.get_rank(self.cp_group), " ".join(
                f"{label}:{origin.elapsed_time(e):.3f}" for label, e in self._block_events), flush=True)
            self._block_events.clear()
        self.previous_lr = self.dac_tail = None
        self._avatar_positions = None
        self.next_start = 0


def refiner_affine(x, scale, residual=None, *, selector=None, fused_scale=False):
    if fused_scale and selector is None and ascend_fast_mode(x.device):
        from vllm_omni.platforms.npu.models.vidu_s3 import refiner_rms_norm

        # Native mixed RMS accepts BF16 activations and FP32 modulation;
        # limit to the actual per-rank video tensor measured on Ascend.
        mixed = (os.environ.get("VIDU_PRO_MIXED_VIDEO_RMS") == "1" and x.dtype == torch.bfloat16
                 and x.shape == (1, 4128, 4096) and scale.dtype == torch.float32)
        values = x if mixed else x.float()
        delta = refiner_rms_norm(values, scale).to(x.dtype)
        return delta if residual is None else residual + delta
    values = x.float()
    if ascend_fast_mode(x.device):
        from vllm_omni.platforms.npu.models.vidu_s3 import refiner_rms_norm

        normalized = refiner_rms_norm(values)
    else:
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    delta = (normalized * (scale if selector is None else scale[selector])).to(x.dtype)
    return delta if residual is None else residual + delta


class RefinerAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        avatar: bool,
        quantized: bool,
        cp_group=None,
        native_avatar_norm: bool = False,
        tiled_avatar_rope: bool = False,
    ):
        super().__init__()
        self.cp_group = cp_group
        self.native_avatar_norm = native_avatar_norm
        self.tiled_avatar_rope = tiled_avatar_rope
        self.gather_video_qkv_input = False
        self.sequence_major_attention = False
        self.rotate_local = os.environ.get("VIDU_PRO_ROTATE_BEFORE_EXCHANGE") == "1"
        self.joint_qkv_buffer = False
        self.heads, self.head_dim = heads, hidden // heads
        linear = Int8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
        self.x_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.q_layernorm, self.k_layernorm = (
            RMSNorm(self.head_dim, dtype=torch.bfloat16),
            RMSNorm(self.head_dim, dtype=torch.bfloat16),
        )
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
            self.a_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.a_q_layernorm, self.a_k_layernorm = (
                RMSNorm(self.head_dim, dtype=torch.bfloat16),
                RMSNorm(self.head_dim, dtype=torch.bfloat16),
            )

    def project_qkv(
        self, value: Tensor, projection: Int8Linear | nn.Linear, counts: tuple[int, ...], *, equal_splits: bool = False
    ) -> Tensor:
        return sequence_to_heads(self.local_qkv(value, projection), counts, self.cp_group, equal_splits=equal_splits)

    def local_qkv(self, value: Tensor, projection: Int8Linear | nn.Linear) -> Tensor:
        return projection(value).unflatten(-1, (self.heads, 3, self.head_dim)).permute(1, 2, 0, 3, 4)

    def gather_project_video_qkv(self, video: Tensor, counts: tuple[int, ...]) -> Tensor:
        from vllm_omni.platforms.npu.models.vidu_s3 import native_int8_linear

        # Keep each head's complete input dimension and INT8 weight groups.
        # Compare the changed M/N shape against the original before enabling it.
        projection = self.x_qkv
        if not isinstance(projection, Int8Linear) or not projection.experimental_transposed_int8:
            raise ValueError("Gathered video QKV requires the transposed Ascend INT8 projection")
        heads = self.heads // len(counts)
        width = heads * 3 * self.head_dim
        start = dist.get_rank(self.cp_group) * width
        if projection._native_weight_scale is None:
            projection._native_weight_scale = projection.weight_scale.bfloat16().contiguous().T
        weight = projection.weight.narrow(0, start, width).T
        scale = projection._native_weight_scale.narrow(1, start, width)
        video = gather_sequence(video.transpose(0, 1), counts, self.cp_group)
        qkv = native_int8_linear(video, weight, scale, projection.group_size)
        return qkv.unflatten(-1, (heads, 3, self.head_dim)).permute(0, 2, 1, 3, 4)

    def project_output(
        self, value: Tensor, projection: Int8Linear | nn.Linear, counts: tuple[int, ...], *, equal_splits: bool = False
    ) -> Tensor:
        local = heads_to_sequence(value, counts, self.cp_group, equal_splits=equal_splits)
        return self.local_output(local, projection)

    @staticmethod
    def local_output(local: Tensor, projection: Int8Linear | nn.Linear) -> Tensor:
        return projection(local.permute(2, 0, 1, 3).flatten(2))

    def normalize(self, value: Tensor, norm: RMSNorm) -> Tensor:
        if self.native_avatar_norm and ascend_fast_mode(value.device):
            from vllm_omni.platforms.npu.models.vidu_s3 import refiner_rms_norm

            return refiner_rms_norm(value.float(), norm.weight.float())
        return norm(value.float())

    def rotate_video(
        self, value: Tensor, norm: RMSNorm, phases: RotaryPhases, *, sequence_major: bool = False,
        out: Tensor | None = None,
    ) -> Tensor:
        expanded = getattr(phases.cos,"_vidu_expanded",None)
        if ((expanded is not None or os.getenv("VIDU_PRO_SCALED_ROTARY") == "1") and sequence_major and self.native_avatar_norm
                and value.shape == (1,8,16512,128) and value.dtype == torch.bfloat16
                and value.device.type == "npu" and out is not None
                and value.stride()[1:] == out.stride()[1:] == (128,1024,1)
                and phases.widths == (32,48,48) and phases.cos.stride() == phases.sin.stride() == (64,1)):
            if expanded is not None:
                from vllm_omni.platforms.npu.models.vidu_s3_rotary import refiner_register_rotary
                return refiner_register_rotary(value,norm.weight,expanded,out)
            from vllm_omni.platforms.npu.models.vidu_s3_rotary import refiner_scaled_rotary
            return refiner_scaled_rotary(value,norm.weight,phases,out)
        source = (
            self.normalize(value.transpose(1, 2), norm).transpose(1, 2)
            if sequence_major else self.normalize(value, norm)
        )
        if (
            self.tiled_avatar_rope and ascend_fast_mode(value.device) and value.dtype == torch.bfloat16
            and source.shape[0] == 1 and source.stride(-1) == 1 and phases.widths == (32, 48, 48)
        ):
            from vllm_omni.platforms.npu.models.vidu_s3_rotary import video_rotary_bf16
            return video_rotary_bf16(source, phases.cos, phases.sin, sequence_major=sequence_major, out=out)
        rotated = apply_rotary(source, phases, output_dtype=value.dtype)
        return rotated if out is None else out.copy_(rotated)

    def forward(
        self,
        video: Tensor,
        audio: Tensor | None,
        video_rope,
        audio_rope,
        *,
        packed_av: RefinerPackedAVExchange | None = None,
        async_audio: RefinerAsyncAudioExchange | None = None,
        video_only: bool = False,
        equal_video_splits: bool = False,
        unused_prefix_tokens: int = 0,
        joint_scratch=None,
        discard_local_output: bool = False,
    ):
        video_counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group) if audio is not None else ()
        sequence_major = (
            self.sequence_major_attention and ascend_fast_mode(video.device)
            and sum(video_counts) + sum(audio_counts) <= 65535
        )
        aqkv = None
        pending_qkv = None
        pending_v = None
        pending_k = None
        joint = None
        query_stream = None
        joint_query = None
        video_tokens = sum(video_counts)
        rotated_local = (self.rotate_local and sequence_major and self.tiled_avatar_rope and
                         async_audio is not None and audio is not None and video_counts == (4128,)*4)
        if rotated_local:
            local = self.local_qkv(video, self.x_qkv)
            start = 4128 * async_audio.rank
            phases = RotaryPhases(video_rope.cos[start:start+4128], video_rope.sin[start:start+4128],
                                  video_rope.widths)
            for plane, norm in enumerate((self.q_layernorm, self.k_layernorm)):
                field = local[..., plane, :].permute(2, 1, 0, 3)
                self.rotate_video(field, norm, phases, sequence_major=True, out=field)
            pending_video = async_audio.start_qkv(local, video_counts)
            pending_qkv = async_audio.start_qkv(self.local_qkv(audio, self.a_qkv), audio_counts)
            qkv = pending_video.wait()
        elif audio is not None and packed_av is not None and packed_av.pack_qkv:
            qkv, aqkv = packed_av.qkv(
                self.local_qkv(video, self.x_qkv), self.local_qkv(audio, self.a_qkv), video_counts, audio_counts
            )
        elif async_audio is not None and async_audio.async_video_qkv:
            # Q/K normalization and RoPE have no dependency on V. Keep the
            # projection and final joint attention shapes and token order.
            local = self.local_qkv(video, self.x_qkv)
            pipelined = getattr(async_audio, "pipeline_av", False) and audio is not None
            separate_q = (os.getenv("VIDU_PRO_EARLY_REF_QUERY") == "1" and not pipelined
                          and sequence_major and self.joint_qkv_buffer and audio is not None
                          and video_counts == (4128,) * 4)
            if separate_q:
                pending_q = async_audio.start_qkv(local[..., :1, :], video_counts)
                if async_audio.query_stream is not None and joint_scratch is None:
                    query_stream = async_audio.query_stream
                    joint_query = local.new_empty((1, video_tokens + sum(audio_counts),
                                                   local.size(1) // len(video_counts), self.head_dim))
                    query_stream.wait_stream(torch.npu.current_stream(video.device))
                    with torch.npu.stream(query_stream):
                        q = pending_q.wait().squeeze(-2).permute(2, 1, 0, 3)
                        q.record_stream(query_stream)
                        joint_query.record_stream(query_stream)
                        q = self.rotate_video(q, self.q_layernorm, video_rope, sequence_major=True,
                                              out=joint_query[:, :video_tokens].transpose(1, 2))
                    if not getattr(async_audio, "_reported_query_side", False):
                        print("Vidu Pro: processing exchanged Q on a separate stream", flush=True)
                        async_audio._reported_query_side = True
                pending_k = async_audio.start_qkv(local[..., 1:2, :], video_counts)
            elif pipelined:
                pending_qk = async_audio.start_qkv(local[..., :2, :], video_counts)
            else:
                qkv = sequence_to_heads(local[..., :2, :], video_counts, self.cp_group,
                                        equal_splits=async_audio.fixed_video_heads and
                                        video_counts == (4128, 4128, 4128, 4128))
            if self.joint_qkv_buffer and sequence_major and audio is not None:
                # RoPE writes video Q/K and HCCL writes video V into the prefix.
                # Only the small audio suffix needs a copy before attention.
                shape = (1, video_tokens + sum(audio_counts), local.size(1) // len(video_counts), self.head_dim)
                if joint_query is not None:
                    joint = joint_query, local.new_empty(shape), local.new_empty(shape)
                elif joint_scratch is None:
                    joint = tuple(local.new_empty(shape) for _ in range(3))
                else:
                    if not joint_scratch:
                        joint_scratch.extend(local.new_empty(shape) for _ in range(3))
                    joint = joint_scratch
            pending_v = async_audio.start_qkv(
                local[..., 2:, :], video_counts, out=None if joint is None else joint[2][:, :video_tokens],
            )
            if separate_q:
                if os.getenv("VIDU_PRO_EARLY_REF_AUDIO") == "1":
                    pending_qkv = async_audio.start_qkv(self.local_qkv(audio, self.a_qkv), audio_counts)
                if query_stream is None:
                    q = pending_q.wait().squeeze(-2).permute(2, 1, 0, 3)
            if pipelined:
                pending_qkv = async_audio.start_qkv(self.local_qkv(audio, self.a_qkv), audio_counts)
                qkv = pending_qk.wait()
        elif self.gather_video_qkv_input:
            qkv = self.gather_project_video_qkv(video, video_counts)
        else:
            qkv = self.project_qkv(video, self.x_qkv, video_counts, equal_splits=equal_video_splits)
            if audio is not None and async_audio is not None and async_audio.async_qkv:
                pending_qkv = async_audio.start_qkv(self.local_qkv(audio, self.a_qkv), audio_counts)
        if pending_k is None:
            qkv = qkv.permute(2, 1, 0, 3, 4)
            if pending_v is None:
                q, k, v = qkv.unbind(-2)
            else:
                q, k = qkv.unbind(-2)
        # Refiner keeps Q/K normalization and rotation in FP32 until this cast.
        q_out = None if joint is None else joint[0][:, :video_tokens].transpose(1, 2)
        k_out = None if joint is None else joint[1][:, :video_tokens].transpose(1, 2)
        if not rotated_local:
            if query_stream is None:
                q = self.rotate_video(q, self.q_layernorm, video_rope, sequence_major=sequence_major, out=q_out)
            if pending_k is not None:
                k = pending_k.wait().squeeze(-2).permute(2, 1, 0, 3)
            k = self.rotate_video(k, self.k_layernorm, video_rope, sequence_major=sequence_major, out=k_out)
        if pending_v is not None:
            v = pending_v.wait().squeeze(-2).permute(2, 1, 0, 3)
        if audio is not None:
            if pending_qkv is not None:
                aqkv = pending_qkv.wait()
            elif aqkv is None:
                aqkv = self.project_qkv(audio, self.a_qkv, audio_counts)
            aq, ak, av = aqkv.permute(2, 1, 0, 3, 4).unbind(-2)
            direct_audio = (joint is not None and os.getenv("VIDU_PRO_DIRECT_AUDIO_SUFFIX") == "1"
                            and aq.shape[:2] == (1,8) and aq.shape[-1] == 128 and audio_rope.widths == (32,))
            if direct_audio:
                from vllm_omni.platforms.npu.models.vidu_s3_rotary import write_audio_suffix
                write_audio_suffix(self.normalize(aq,self.a_q_layernorm), self.normalize(ak,self.a_k_layernorm),
                                   av, audio_rope, tuple(buf[:,video_tokens:] for buf in joint))
            else:
                aq = apply_rotary(self.normalize(aq, self.a_q_layernorm), audio_rope, output_dtype=aq.dtype)
                ak = apply_rotary(self.normalize(ak, self.a_k_layernorm), audio_rope, output_dtype=ak.dtype)
        if sequence_major:
            import torch_npu

            if joint is not None:
                if query_stream is not None:
                    torch.npu.current_stream(video.device).wait_stream(query_stream)
                if not direct_audio:
                    for buf, tail in zip(joint, (aq, ak, av)):
                        buf[:, video_tokens:].copy_(tail.transpose(1, 2))
            elif audio is not None:
                joint = tuple(
                    torch.cat((video_part.transpose(1, 2), audio_part.transpose(1, 2)), dim=1)
                    for video_part, audio_part in ((q, aq), (k, ak), (v, av))
                )
            else:
                joint = tuple(part.transpose(1, 2).contiguous() for part in (q, k, v))

            # The clean reference frame is never updated by Euler. At the last
            # block only its queries may be omitted; every K/V remains live.
            skip = unused_prefix_tokens // 128 * 128 if video_only else 0
            query = joint[0][:, skip:video_tokens] if skip else joint[0]
            fia_mark = getattr(self, "_fia_mark", None)
            if fia_mark:
                fia_mark("fia_in")
            out = torch_npu.npu_fused_infer_attention_score(
                query, joint[1], joint[2],
                num_heads=q.shape[1], num_key_value_heads=k.shape[1], input_layout="BSND",
                scale=q.shape[-1] ** -0.5, pre_tokens=65535, next_tokens=65535,
            )[0].permute(1, 2, 0, 3)
            if fia_mark:
                fia_mark("fia_out")
            if skip:
                full = out.new_zeros((video_tokens, *out.shape[1:]))
                full[skip:].copy_(out)
                return self.project_output(full, self.x_proj, video_counts, equal_splits=equal_video_splits), None
        else:
            if audio is not None:
                q, k, v = torch.cat((q, aq), dim=2), torch.cat((k, ak), dim=2), torch.cat((v, av), dim=2)
            # Convert from [batch, heads, tokens, head_dim] to the exchange layout.
            out = vidu_attention(q, k, v).permute(2, 1, 0, 3)
        if audio is None:
            return self.project_output(out, self.x_proj, video_counts), None
        x_out, a_out = out.split((video_tokens, sum(audio_counts)))
        # Keep the joint attention shape and all audio keys/values in the
        # final block. Only the audio result has no downstream consumer.
        if video_only:
            if discard_local_output:
                # All peers must still receive this rank's contribution.
                heads_to_sequence(x_out, video_counts, self.cp_group, equal_splits=equal_video_splits)
                return None, None
            return self.project_output(x_out, self.x_proj, video_counts, equal_splits=equal_video_splits), None
        if (async_audio is not None and async_audio.pad_av_output and video_counts == (4128,) * 4
                and min(audio_counts) > 0 and max(audio_counts) <= 8):
            xv, av = async_audio.output_equal_av(x_out, a_out, audio_counts)
            return self.local_output(xv, self.x_proj), self.local_output(av, self.a_proj)
        if packed_av is not None and packed_av.pack_output:
            x_out, a_out = packed_av.output(x_out, a_out, video_counts, audio_counts)
            return self.local_output(x_out, self.x_proj), self.local_output(a_out, self.a_proj)
        if async_audio is not None and async_audio.async_video_output:
            a_local = heads_to_sequence(a_out, audio_counts, self.cp_group)
            pending_video = async_audio.start_output(x_out, video_counts)
            return pending_video, self.local_output(a_local, self.a_proj)
        if async_audio is not None and async_audio.async_output:
            x_local = heads_to_sequence(x_out, video_counts, self.cp_group, equal_splits=equal_video_splits)
            pending_output = async_audio.start_output(a_out, audio_counts)
            x = self.local_output(x_local, self.x_proj)
            return x, self.local_output(async_audio.finish_output(pending_output), self.a_proj)
        return self.project_output(
            x_out, self.x_proj, video_counts, equal_splits=equal_video_splits
        ), self.project_output(
            a_out, self.a_proj, audio_counts,
        )


class RefinerAdaLN(nn.Module):
    """AdaLN with unshifted scales: the refiner adds one in FP32 when it precomputes them."""

    def __init__(self, hidden: int):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden, 4 * hidden, dtype=torch.bfloat16)

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(F.silu(time)).chunk(4, dim=-1)
        return attn_scale, attn_gate.tanh(), mlp_scale, mlp_gate.tanh()


class RefinerBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        ffn: int,
        *,
        avatar: bool,
        quantized: bool,
        cp_group=None,
        tp_group=None,
        native_avatar_norm: bool = False,
        tiled_avatar_rope: bool = False,
    ):
        super().__init__()
        self.native_avatar_norm = native_avatar_norm
        self.self_attention = RefinerAttention(
            hidden,
            heads,
            avatar=avatar,
            quantized=quantized,
            cp_group=cp_group,
            native_avatar_norm=native_avatar_norm,
            tiled_avatar_rope=tiled_avatar_rope,
        )
        self.x_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=torch.bfloat16, tp_group=tp_group)
        self.x_adamod = RefinerAdaLN(hidden)
        self.a_adamod = RefinerAdaLN(hidden) if avatar else None
        if avatar:
            self.a_mlp = GatedMLP(
                hidden,
                ffn,
                quantized=quantized,
                dtype=torch.bfloat16,
                tp_group=tp_group,
            )

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        # Keep tanh in BF16, then add one to the two scales in FP32, as the
        # refiner was trained. Adding it in BF16 rounds every scale to 1/128.
        values = torch.stack([torch.cat(self.x_adamod(time), dim=0).float() for time in embeddings])
        values[:, 0].add_(1)
        values[:, 2].add_(1)
        self.register_buffer("x_modulation", values, persistent=False)
        if self.a_adamod is not None:
            values = torch.cat(self.a_adamod(embeddings[0]), dim=0).float()
            values[0].add_(1)
            values[2].add_(1)
            self.register_buffer("a_modulation", values, persistent=False)
        self.x_adamod = self.a_adamod = None

    def update_audio(self, audio: Tensor, ax: Tensor, ag: Tensor, ams: Tensor, amg: Tensor) -> Tensor:
        fused = self.native_avatar_norm
        audio = refiner_affine(ax, ag, audio, fused_scale=fused)
        audio_input = refiner_affine(audio, ams, fused_scale=fused)
        return refiner_affine(self.a_mlp(audio_input), amg, audio, fused_scale=fused)

    def forward(
        self,
        video,
        audio,
        selector: Tensor | int,
        video_rope,
        audio_rope,
        *,
        packed_av: RefinerPackedAVExchange | None = None,
        async_audio: RefinerAsyncAudioExchange | None = None,
        video_only: bool = False,
        equal_video_splits: bool = False,
        unused_prefix_tokens: int = 0,
        discard_video_mlp: bool = False,
        joint_scratch=None,
    ):
        xs, xg, xms, xmg = self.x_modulation.unbind(1)
        if isinstance(selector, int):
            xs, xg, xms, xmg = xs[selector], xg[selector], xms[selector], xmg[selector]
            selector = None
        fused = self.native_avatar_norm
        video_input = refiner_affine(video, xs, selector=selector, fused_scale=fused)
        audio_input = None
        if audio is not None:
            audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
            audio_input = refiner_affine(audio, audio_attn_scale, fused_scale=fused)
        vx, ax = self.self_attention(
            video_input, audio_input, video_rope, audio_rope,
            packed_av=packed_av, async_audio=async_audio, video_only=video_only, equal_video_splits=equal_video_splits,
            unused_prefix_tokens=unused_prefix_tokens,
            joint_scratch=joint_scratch,
            discard_local_output=discard_video_mlp and os.getenv("VIDU_PRO_FINAL_LIVE_ONLY") == "1",
        )
        if isinstance(vx, PendingHeadExchange):
            # These branches meet only at the next layer's joint attention.
            audio = self.update_audio(audio, ax, ag, ams, amg)
            vx = self.self_attention.local_output(async_audio.finish_output(vx), self.self_attention.x_proj)
            ax = None
        if discard_video_mlp:
            # All mixing and CP exchanges are complete. The caller slices
            # out this rank's entire reference-frame velocity after gather.
            return video, None
        audio_stream = (async_audio.audio_mlp_stream if async_audio is not None
                        and ax is not None and self.a_mlp.tp_group is None else None)
        if audio_stream is not None:
            main_stream = torch.npu.current_stream(video.device)
            audio_stream.wait_stream(main_stream)
            audio.record_stream(audio_stream)
            ax.record_stream(audio_stream)
        if (os.getenv("VIDU_PRO_DUAL_AFFINE") == "1" and fused and selector is None
                and vx.device.type == "npu" and vx.shape == video.shape == (1,4128,4096)
                and vx.dtype == video.dtype == torch.bfloat16 and vx.is_contiguous() and video.is_contiguous()
                and xg.dtype == xms.dtype == torch.float32 and xg.numel() == xms.numel() == 4096
                and xg.is_contiguous() and xms.is_contiguous()):
            from vllm_omni.platforms.npu.models.vidu_s3_pro_norm import dual_refiner_affine
            video, video_input = dual_refiner_affine(vx,video,xg,xms)
        else:
            video = refiner_affine(vx, xg, video, selector=selector, fused_scale=fused)
            video_input = refiner_affine(video, xms, selector=selector, fused_scale=fused)
        video_update = self.x_mlp(video_input)
        video = refiner_affine(video_update, xmg, video, selector=selector, fused_scale=fused)
        if audio_stream is not None:
            with torch.npu.stream(audio_stream):
                audio = self.update_audio(audio, ax, ag, ams, amg)
            main_stream.wait_stream(audio_stream)
            audio.record_stream(main_stream)
        elif ax is not None:
            audio = self.update_audio(audio, ax, ag, ams, amg)
        elif video_only:
            audio = None
        return video, audio


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden, video_channels, dtype=torch.bfloat16)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=torch.bfloat16))
        self.norm = RMSNorm(hidden, affine=False, dtype=torch.bfloat16)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time).float() for time in embeddings]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, video: Tensor, selector: Tensor | int) -> Tensor:
        return self.linear((self.norm(video.float()) * self.scale[selector]).to(video.dtype))


class UpscaleBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.silu(self.norm1(self.conv1(x)))
        return F.silu(x + self.norm2(self.conv2(hidden)))


class SpatialUpsampler(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4 * channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return F.pixel_shuffle(self.conv(x), 2)


class LatentUpscaler(nn.Module):
    def __init__(self, in_channels: int, channels: int, blocks: int):
        super().__init__()
        self.initial_conv = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, channels)
        self.res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.upsampler = SpatialUpsampler(channels)
        self.post_upsample_res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.final_conv = nn.Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        batch, _, frames, _, _ = x.shape
        hidden = F.silu(self.initial_norm(self.initial_conv(x)))
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden = self.upsampler(hidden.transpose(1, 2).flatten(0, 1))
        hidden = hidden.unflatten(0, (batch, frames)).transpose(1, 2)
        for block in self.post_upsample_res_blocks:
            hidden = block(hidden)
        skip = F.interpolate(
            x.transpose(1, 2).flatten(0, 1),
            size=hidden.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.final_conv(hidden) + skip.unflatten(0, (batch, frames)).transpose(1, 2)


def load_latent_upscaler(path: Path, device: torch.device) -> LatentUpscaler:
    """Load the Refiner's FP32 upscaler independently on the Backbone leader."""
    import json

    from safetensors import safe_open

    config, weights_path = resolve_checkpoint(path)
    with torch.device("meta"):
        upscaler = LatentUpscaler(config["video_channels"], config["upscaler_channels"], config["upscaler_blocks"])
    state = {}
    if weights_path.name.endswith(".index.json"):
        weight_map = json.loads(weights_path.read_text())["weight_map"]
        files: dict[Path, list[str]] = {}
        for key in upscaler.state_dict():
            filename = weight_map[f"upscaler.{key}"]
            if Path(filename).name != filename:
                raise ValueError(f"Invalid upscaler shard filename: {filename!r}")
            files.setdefault(weights_path.parent / filename, []).append(key)
    else:
        files = {weights_path: list(upscaler.state_dict())}
    for filename, keys in files.items():
        with safe_open(filename, framework="pt", device="cpu") as source:
            for key in keys:
                state[key] = source.get_tensor(f"upscaler.{key}")
    upscaler.load_state_dict(state, assign=True)
    return upscaler.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
