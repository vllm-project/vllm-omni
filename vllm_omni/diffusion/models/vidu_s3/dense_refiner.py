# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/dense_refiner.py).
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F
from vllm.triton_utils import tl, triton

from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.platforms import current_omni_platform

from .kernels import gemm
from .kernels.rope import (
    RotaryPhases,
    apply_rotary,
    temporal_rotary,
    video_rotary,
)
from .layers import GatedMLP, Int8Linear, RMSNorm, TimestepEmbedding, move_adaln_to_device, vidu_attention
from .pro_offload import OfflineStageCache
from .pro_tp4 import exchange_heads, gather_rows
from .pro_transfer import rank_local, upload
from .utils import (
    ViduS3AvatarRefinerRequest,
    ViduS3EditingRefinerRequest,
    ascend_fast_mode,
    gather_heads,
    gather_sequence,
    heads_to_sequence,
    is_gpu_collective_backend,
    is_gpu_device,
    is_gpu_tensor,
    resolve_gpu_device,
    sequence_counts,
    sequence_to_heads,
    split_sequence,
)
from .weights import load_weights, resolve_checkpoint

Positions = tuple[Tensor | int, RotaryPhases, RotaryPhases | None]


class ViduS3DenseRefiner(nn.Module):
    """A learned 2x upscaler followed by one t=0.5 refinement step."""

    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"
    refiner_graph: GraphedForward | None = None

    def enable_refiner_graph(self) -> None:
        """Capture and replay the refiner transformer blocks with GraphedForward."""
        graph_cls = current_omni_platform.get_graphed_forward_cls()
        self.refiner_graph = graph_cls(
            self._forward_blocks,
            device=self.device,
            max_entries=8,
            group=self.cp_group,
            name="vidu-s3-refiner",
        )

    def enable_fp8_linear(self) -> None:
        """Convert every quantized ``Int8Linear`` layer in the refiner to per-channel W8A8 FP8."""
        for module in self.modules():
            if isinstance(module, Int8Linear):
                module.enable_fp8_linear()

    def enable_int8_autotune(self) -> None:
        """Opt this Pro refiner into tuning without changing Mini's shared layer defaults."""
        for module in self.modules():
            if isinstance(module, Int8Linear):
                module.autotune_int8 = True

    def enable_sm90_int8(self) -> bool:
        """Prepare the SM90 TMA+WGMMA INT8 extension and enable it on refiner ``Int8Linear`` layers."""
        from .kernels.int8_sm90 import prepare_sm90_module

        if prepare_sm90_module(self.device) is None:
            return False
        for module in self.modules():
            if isinstance(module, Int8Linear):
                module.enable_sm90_int8()
        return True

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
        stage_cache: OfflineStageCache | None = None,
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
                )
                for _ in range(depth)
            )
            self.final_layer = FinalLayer(hidden, channels)
            self.upscaler = LatentUpscaler(channels, config["upscaler_channels"], config["upscaler_blocks"]).float()
        if stage_cache is None:
            load_weights(self, self.path)
        else:
            rank = dist.get_rank(cp_group)
            stage_cache.bind(self.path, rank, self.device)
            unused = []
            for index, block in enumerate(self.vidu_blocks):
                block.self_attention.tp4_exchange = True
                if avatar:
                    unused.extend(block.shard_avatar(index, rank))
            load_weights(self, self.path, unused_checkpoint_keys=unused)
        precompute_device = self.device if ascend_fast_mode(self.device) else torch.device("cpu")
        if precompute_device.type == "npu":
            move_adaln_to_device(self.device, self.timestep_embed, (*self.vidu_blocks, self.final_layer))
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(torch.tensor([time], dtype=self.dtype, device=precompute_device))
                for time in (0.0, 0.5)
            )
            if stage_cache is None:
                for block in self.vidu_blocks:
                    block.precompute_adaln(embeddings)
                self.final_layer.precompute_adaln(embeddings)
            else:
                stage_cache.precompute((*self.vidu_blocks, self.final_layer), embeddings)
        self.timestep_embed = None
        if stage_cache is not None:
            upload(self, self.device)
        else:
            self.to(self.device, non_blocking=precompute_device.type == "npu")
        self.eval().requires_grad_(False)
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
        window = video if first else torch.cat((previous, video), dim=2)
        first_new = start + int(avatar and first)
        noise_device = torch.device("cpu") if self.device.type == "npu" else self.device
        with torch.autocast(self.device.type, enabled=False):
            state = self.upscaler(window)
            if reference is not None:
                state[:, :, :1] = reference.to(self.device, torch.float32)
            new = state[:, :, prefix:]
            for offset in range(new.shape[2]):
                # Keep the existing per-frame seed convention independent of chunk boundaries.
                key = f"astra-windowed-refiner-v1:{seed}:{first_new + offset}".encode("ascii")
                noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
                generator = torch.Generator(device=noise_device).manual_seed(noise_seed)
                frame = new[0, :, offset]
                noise = torch.randn(
                    frame.shape,
                    generator=generator,
                    device=noise_device,
                    dtype=torch.float32,
                ).to(frame.device)
                frame.copy_(0.5 * frame + 0.5 * noise)
            velocity = self.forward_with_positions(state, audio, self.prepare_positions(state, audio))
            new.sub_(0.5 * velocity[:, :, prefix:])
        self.previous_lr = video[:, :, -1:].clone()
        self.dac_tail = None if dac is None else dac[..., -2:].clone()
        self.next_start = start + frames
        return state if avatar and first else new

    def prepare_positions(self, state: Tensor, audio_ref: Tensor | None) -> Positions:
        _, _, frames, height, width = state.shape
        avatar = self.task == "avatar"
        head_dim = self.patch_embed[0].out_features // self.num_heads
        video_rope = video_rotary(((frames, height, width),), 0, head_dim, state.device, mode="exp")
        if not avatar:
            counts = sequence_counts(frames * height * width, self.cp_group)
            rank = dist.get_rank(self.cp_group) if self.cp_group is not None else 0
            start = sum(counts[:rank])
            boundary = (frames - 1) * height * width
            if start >= boundary or start + counts[rank] <= boundary:
                return int(start >= boundary), video_rope, None
        selector = torch.arange(frames, device=state.device) >= (1 if avatar else frames - 1)
        selector = selector.repeat_interleave(height * width).long()
        selector = split_sequence(selector, self.cp_group)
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
        return selector, video_rope, audio_rope

    def _forward_blocks(
        self,
        video: Tensor,
        audio: Tensor | None,
        selector: Tensor | int,
        video_rope: RotaryPhases,
        audio_rope: RotaryPhases | None,
    ) -> Tensor:
        """Run all refiner transformer blocks followed by the final projection."""
        for block in self.vidu_blocks:
            video, audio = block(video, audio, selector, video_rope, audio_rope)
        return self.final_layer(video, selector)

    def forward_with_positions(self, state: Tensor, audio_ref: Tensor | None, positions: Positions) -> Tensor:
        batch, _, frames, height, width = state.shape
        selector, video_rope, audio_rope = positions
        video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
        video = self.patch_embed(split_sequence(video, self.cp_group).transpose(0, 1))
        audio = None
        if self.task == "avatar":
            audio = audio_ref.permute(2, 0, 1).to(self.dtype)
            audio = self.a_embed(audio.transpose(0, 1))
        if self.refiner_graph is not None:
            velocity = self.refiner_graph(
                video=video,
                audio=audio,
                selector=selector,
                video_rope=video_rope,
                audio_rope=audio_rope,
            ).transpose(0, 1)
        else:
            velocity = self._forward_blocks(video, audio, selector, video_rope, audio_rope).transpose(0, 1)
        velocity = gather_sequence(
            velocity,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        return velocity.reshape(frames, height, width, batch, -1).permute(3, 4, 0, 1, 2).float()

    def reset(self) -> None:
        self.previous_lr = self.dac_tail = None
        self.next_start = 0


@triton.jit
def _refiner_affine_kernel(
    x_ptr,
    scale_ptr,
    residual_ptr,
    selector_ptr,
    out_ptr,
    scale_stride,
    width: tl.constexpr,
    has_residual: tl.constexpr,
    has_selector: tl.constexpr,
    block_w: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, block_w)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask, other=0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / width) + 1.0e-6)
    scale_row = tl.load(selector_ptr + row).to(tl.int64) if has_selector else 0
    s = tl.load(scale_ptr + scale_row * scale_stride + cols, mask, other=0).to(tl.float32)
    delta = (x * inv_rms * s).to(out_ptr.dtype.element_ty)
    if has_residual:
        res = tl.load(residual_ptr + row * width + cols, mask, other=0)
        out = res + delta
    else:
        out = delta
    tl.store(out_ptr + row * width + cols, out, mask)


def refiner_affine(x, scale, residual=None, *, selector=None):
    width = x.shape[-1]
    rows = x.numel() // width if width > 0 else 0
    has_selector = selector is not None
    can_fuse = (
        is_gpu_tensor(x)
        and rows > 0
        and width <= 8192
        and x.is_contiguous()
        and (
            residual is None
            or (
                residual.shape == x.shape
                and residual.dtype == x.dtype
                and residual.is_contiguous()
                and residual.device == x.device
            )
        )
        and scale.device == x.device
        and scale.stride(-1) == 1
        and (
            (not has_selector and scale.numel() == width)
            or (
                has_selector
                and selector.ndim == 1
                and selector.shape[0] == rows
                and selector.is_contiguous()
                and selector.device == x.device
                and scale.numel() == scale.shape[0] * width
            )
        )
    )
    if can_fuse:
        out = torch.empty_like(x)
        block_w = max(32, triton.next_power_of_2(width))
        scale_stride = scale.stride(0) if has_selector else 0
        with current_omni_platform.device(x.device):
            _refiner_affine_kernel[(rows,)](
                x,
                scale,
                residual if residual is not None else x,
                selector if has_selector else x,
                out,
                scale_stride,
                width,
                residual is not None,
                has_selector,
                block_w,
                num_warps=8 if block_w >= 2048 else 4,
                enable_fp_fusion=False,
            )
        return out
    values = x.float()
    if ascend_fast_mode(x.device):
        from vllm_omni.platforms.npu.models.vidu_s3 import refiner_rms_norm

        normalized = refiner_rms_norm(values)
    else:
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    delta = (normalized * (scale if selector is None else scale[selector])).to(x.dtype)
    return delta if residual is None else residual + delta


class RefinerAttention(nn.Module):
    tp4_exchange = False
    local_qkv = False
    audio_source: int | None = None

    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        avatar: bool,
        quantized: bool,
        cp_group=None,
    ):
        super().__init__()
        self.cp_group = cp_group
        self.heads, self.head_dim = heads, hidden // heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        self.local_heads = heads // cp_size
        self.head_start = self.local_heads * (dist.get_rank(cp_group) if cp_group is not None else 0)
        self._attention = (
            None
            if current_omni_platform.is_npu()
            else Attention(
                self.local_heads,
                self.head_dim,
                causal=False,
                softmax_scale=self.head_dim**-0.5,
                role="vidu_s3.refiner",
                role_category="self",
                skip_sequence_parallel=True,
            )
        )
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

    def _can_exchange(self, projection: nn.Module, counts: tuple[int, ...]) -> bool:
        return (
            self.tp4_exchange
            and self.cp_group is not None
            and len(counts) == 4
            and min(counts) == max(counts)
            and counts[0] >= 128
            and counts[0] % 4 == 0
            and self.head_dim % 64 == 0
            and isinstance(projection, Int8Linear)
            and projection.bias is None
            and projection.group_size == 64
            and projection.autotune_int8
        )

    def _gather_qkv(
        self, video: Tensor, counts: tuple[int, ...], audio: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Gather inputs for the local QKV heads, with the previous audio owner's residual."""
        proj = self.x_qkv
        shape = (sum(counts), self.local_heads, 1, 3, self.head_dim)
        if not self._can_exchange(proj, counts):
            if self.audio_source is not None and audio is not None:
                audio = audio.contiguous()
                dist.broadcast(audio, group=self.cp_group, group_src=self.audio_source)
            full = gather_sequence(video[0], counts, self.cp_group)
            return proj(full).reshape(shape), audio

        with current_omni_platform.device(video.device):
            q, scales = gemm._quantize_rows(video[0].contiguous(), 64)
            q, scales, audio = gather_rows(q, scales, counts, self.cp_group, audio=audio, source=self.audio_source)
            width = 3 * self.local_heads * self.head_dim
            start = 0 if self.local_qkv else self.head_start * 3 * self.head_dim
            band = slice(start, start + width)
            out = video.new_empty((sum(counts), width))
            gemm._int8_matmul(
                q, scales.t().contiguous(), proj.weight[band], proj.weight_scale[band], out, autotune=True
            )
        return out.view(shape), audio

    def project_qkv(self, value: Tensor, projection: Int8Linear | nn.Linear, counts: tuple[int, ...]) -> Tensor:
        if self._can_exchange(projection, counts):
            return self._gather_qkv(value, counts)[0]
        qkv = projection(value).unflatten(-1, (self.heads, 3, self.head_dim)).permute(1, 2, 0, 3, 4)
        return sequence_to_heads(qkv, counts, self.cp_group)

    def project_output(self, value: Tensor, projection: Int8Linear | nn.Linear, counts: tuple[int, ...]) -> Tensor:
        if self._can_exchange(projection, counts):
            with current_omni_platform.device(value.device):
                q, scales = gemm._quantize_rows(value.contiguous().view(sum(counts), -1), 64)
                q, scales = exchange_heads(q, scales, counts[0], self.cp_group)
                out = value.new_empty((counts[0], self.heads * self.head_dim))
                gemm._int8_matmul(q, scales, projection.weight, projection.weight_scale, out, autotune=True)
            return out.unsqueeze(0)
        local = heads_to_sequence(value, counts, self.cp_group)
        return projection(local.permute(2, 0, 1, 3).flatten(2))

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Attention over ``[batch, heads, tokens, head_dim]``, returning ``[tokens, heads, batch, head_dim]``."""
        if q.device.type == "npu" or self._attention is None:
            return vidu_attention(q, k, v).permute(2, 1, 0, 3)
        return self._attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).permute(1, 2, 0, 3)

    def forward(
        self,
        video: Tensor,
        audio: Tensor | None,
        video_rope: RotaryPhases,
        audio_rope: RotaryPhases | None,
        *,
        qkv: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        video_counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        if qkv is None:
            qkv = self.project_qkv(video, self.x_qkv, video_counts)
        q, k, v = qkv.permute(2, 1, 0, 3, 4).unbind(-2)
        # Refiner keeps Q/K normalization and rotation in FP32 until this cast.
        q = apply_rotary(
            q,
            video_rope,
            norm_weight=self.q_layernorm.weight,
            apply_norm=True,
            intermediate_cast=False,
            output_dtype=q.dtype,
        )
        k = apply_rotary(
            k,
            video_rope,
            norm_weight=self.k_layernorm.weight,
            apply_norm=True,
            intermediate_cast=False,
            output_dtype=k.dtype,
        )
        if audio is not None:
            heads = self.local_heads if self.local_qkv else self.heads
            aqkv = self.a_qkv(audio).unflatten(-1, (heads, 3, self.head_dim))
            if not self.local_qkv:
                aqkv = aqkv[:, :, self.head_start : self.head_start + self.local_heads]
            aq, ak, av = aqkv.transpose(1, 2).unbind(-2)
            audio_tokens = audio.size(1)
            aq = apply_rotary(
                aq,
                audio_rope,
                norm_weight=self.a_q_layernorm.weight,
                apply_norm=True,
                intermediate_cast=False,
                output_dtype=aq.dtype,
            )
            ak = apply_rotary(
                ak,
                audio_rope,
                norm_weight=self.a_k_layernorm.weight,
                apply_norm=True,
                intermediate_cast=False,
                output_dtype=ak.dtype,
            )
            q, k, v = (
                torch.cat((q, aq), dim=2),
                torch.cat((k, ak), dim=2),
                torch.cat((v, av), dim=2),
            )
        out = self.attend(q, k, v)
        if audio is None:
            return self.project_output(out, self.x_proj, video_counts), None
        x_out, a_out = out.split((sum(video_counts), audio_tokens))
        a_local = gather_heads(a_out, self.cp_group).permute(2, 0, 1, 3).flatten(2)
        video_out = self.project_output(x_out, self.x_proj, video_counts)
        return video_out, a_local if self.local_qkv else self.a_proj(a_local)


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
    ):
        super().__init__()
        self.self_attention = RefinerAttention(
            hidden,
            heads,
            avatar=avatar,
            quantized=quantized,
            cp_group=cp_group,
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

    def shard_avatar(self, index: int, rank: int) -> list[str]:
        """Load only our attention heads. One rank per layer owns the replicated audio tail."""
        attn = self.self_attention
        attn.local_qkv = True
        attn.audio_source = (index - 1) % 4 if index else None
        start = attn.head_start * 3 * attn.head_dim
        width = attn.local_heads * 3 * attn.head_dim
        for projection in (attn.x_qkv, attn.a_qkv):
            projection.checkpoint_slices = {}
            for name in ("weight", "weight_scale"):
                tensor = getattr(projection, name)
                projection.checkpoint_slices[name] = (0, 1, tensor.size(0), start)
                setattr(projection, name, tensor.narrow(0, start, width))

        if rank == index % 4:
            return []
        unused = [
            f"vidu_blocks.{index}.{prefix}.{name}"
            for prefix, module in (("self_attention.a_proj", attn.a_proj), ("a_mlp", self.a_mlp))
            for name in module.state_dict()
        ]
        attn.a_proj = self.a_mlp = None
        return unused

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

    def forward(self, video, audio, selector: Tensor | int, video_rope, audio_rope):
        xs, xg, xms, xmg = self.x_modulation.unbind(1)
        if isinstance(selector, int):
            xs, xg, xms, xmg = xs[selector], xg[selector], xms[selector], xmg[selector]
            selector = None
        video_input = refiner_affine(video, xs, selector=selector)
        audio_input = None
        qkv = None
        if audio is not None:
            if self.self_attention.local_qkv:
                counts = sequence_counts(video_rope.cos.size(0), self.self_attention.cp_group)
                qkv, audio = self.self_attention._gather_qkv(video_input, counts, audio)
            audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
            audio_input = refiner_affine(audio, audio_attn_scale)
        if qkv is None:
            vx, ax = self.self_attention(video_input, audio_input, video_rope, audio_rope)
        else:
            vx, ax = self.self_attention(video_input, audio_input, video_rope, audio_rope, qkv=qkv)
        video = refiner_affine(vx, xg, video, selector=selector)
        video_input = refiner_affine(video, xms, selector=selector)
        video_update = self.x_mlp(video_input)
        video = refiner_affine(video_update, xmg, video, selector=selector)
        if audio is not None:
            if self.self_attention.local_qkv:
                with rank_local(get_world_group().cpu_group, "refiner audio"):
                    if self.a_mlp is not None:
                        audio = self._audio_tail(audio, self.self_attention.a_proj(ax), ag, ams, amg)
            else:
                audio = self._audio_tail(audio, ax, ag, ams, amg)
        return video, audio

    def _audio_tail(self, audio: Tensor, ax: Tensor, ag: Tensor, ams: Tensor, amg: Tensor) -> Tensor:
        audio = refiner_affine(ax, ag, audio)
        audio_update = self.a_mlp(refiner_affine(audio, ams))
        return refiner_affine(audio_update, amg, audio)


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
        if isinstance(selector, int):
            return self.linear(refiner_affine(video, self.scale[selector]))
        return self.linear(refiner_affine(video, self.scale, selector=selector))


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
