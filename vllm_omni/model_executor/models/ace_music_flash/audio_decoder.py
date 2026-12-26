# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""48 kHz stereo spectral audio decoder (EAR_VAE2 SpecDecoder) for ACE-Music-V1-Flash.

Ported from ACE-Music-V1-Flash ``audio_decoder.py`` + ``audio_decoder_model.py`` with
high-VRAM GPU optimizations:
  1. Stereo L/R branches batched together (``batched_stereo=True``) instead of serial.
  2. All full 128-frame window chunks decoded in a single batched forward + single
     batched ``torch.istft`` (``batched_chunks=True``) instead of 7 serial calls.
  3. Optional ``torch.compile`` on the SpecDecoder network with FP16 compute and FP32 iSTFT.
Both optimizations are mathematically identical to upstream and toggleable for A/B testing.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import remove_parametrizations

from vllm_omni.model_executor.models.common.snake_triton_kernel import (
    fused_snake_channel,
    fused_snake_last_dim,
)


def istft_center_true(
    x: Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: Tensor,
    original_length: int,
) -> Tensor:
    """Reconstruct audio from centered complex spectrogram ``(B, n_fft//2+1, T)``."""
    pad_right = hop_length // 2
    istft_length = original_length + pad_right
    wav = torch.istft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=istft_length,
        onesided=True,
    )
    return wav[:, :original_length]


class SnakeBeta2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_freq_bins: int | None = None,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = True,
        shared_across_channels: bool = True,
    ) -> None:
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.shared = shared_across_channels
        self.eps = 1e-9
        self.num_freq_bins = num_freq_bins
        self.in_channels = in_channels
        param_shape = (num_freq_bins,) if shared_across_channels else (in_channels, num_freq_bins)
        self.alpha = nn.Parameter(torch.zeros(*param_shape), requires_grad=alpha_trainable)
        self.beta = nn.Parameter(torch.zeros(*param_shape), requires_grad=alpha_trainable)

    def forward(self, x: Tensor) -> Tensor:
        if self.shared:
            return fused_snake_last_dim(x, self.alpha, self.beta, logscale=self.alpha_logscale, eps=self.eps)
        shape = (1, -1, 1, -1)
        a = self.alpha.view(shape)
        b = self.beta.view(shape)
        if self.alpha_logscale:
            a, b = torch.exp(a), torch.exp(b)
        y = x * a
        torch.sin(y, out=y)
        y.mul_(y).mul_(1.0 / (b + self.eps)).add_(x)
        return y


class SnakeBeta1d(nn.Module):
    def __init__(
        self,
        in_features: int,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        self.alpha = nn.Parameter(torch.zeros(in_features), requires_grad=alpha_trainable)
        self.beta = nn.Parameter(torch.zeros(in_features), requires_grad=alpha_trainable)
        self.no_div_by_zero = 1e-9

    def forward(self, x: Tensor) -> Tensor:
        return fused_snake_channel(x, self.alpha, self.beta, logscale=self.alpha_logscale, eps=self.no_div_by_zero)


class _FoldedSnake(nn.Module):
    """Apply pre-exponentiated ``alpha`` and ``inverse_beta`` from the release bundle."""

    def __init__(self, snake: SnakeBeta1d | SnakeBeta2d) -> None:
        super().__init__()
        self.register_buffer("alpha", torch.empty_like(snake.alpha))
        self.register_buffer("inverse_beta", torch.empty_like(snake.beta))
        self.shape = (1, -1, 1) if isinstance(snake, SnakeBeta1d) else (1, 1, 1, -1)

    def forward(self, x: Tensor) -> Tensor:
        if self.shape == (1, -1, 1):
            return fused_snake_channel(x, self.alpha, self.inverse_beta, is_inverse_beta=True)
        return fused_snake_last_dim(x, self.alpha, self.inverse_beta, is_inverse_beta=True)


def _make_act(act_fn: str, out_channels: int, num_freq_bins: int | None) -> nn.Module:
    if act_fn == "snake":
        return SnakeBeta2d(out_channels, num_freq_bins=num_freq_bins)
    if act_fn == "silu":
        return nn.SiLU()
    if act_fn == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation {act_fn}")


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int] = (1, 1),
        num_freq_bins: int | None = None,
        act_fn: str = "snake",
    ) -> None:
        super().__init__()
        self.act = _make_act(act_fn, out_channels, num_freq_bins)
        time_stride, freq_stride = stride
        self.conv1 = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))

        def _kp(s: int) -> tuple[int, int]:
            k = max(3, 2 * s)
            return k, (k - s) // 2

        kt, pt = _kp(time_stride)
        kf, pf = _kp(freq_stride)
        self.transposed_conv = weight_norm(
            nn.ConvTranspose2d(
                out_channels,
                out_channels,
                kernel_size=(kt, kf),
                padding=(pt, pf),
                stride=stride,
            )
        )
        self.has_shortcut = (in_channels != out_channels) or (time_stride != 1) or (freq_stride != 1)
        self.stride = (time_stride, freq_stride)
        if self.has_shortcut:
            self.projection = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size=1))

    def forward(self, x: Tensor) -> Tensor:
        shortcut = self.projection(x) if self.has_shortcut else x
        if self.stride != (1, 1):
            st, sf = self.stride
            b, c, t, f = shortcut.shape
            shortcut = shortcut.unsqueeze(3).unsqueeze(5).expand(b, c, t, st, f, sf).reshape(b, c, t * st, f * sf)
        x = self.conv1(self.act(x))
        x = self.transposed_conv(self.act(x))
        if x.shape[2] != shortcut.shape[2] or x.shape[3] != shortcut.shape[3]:
            st = (x.shape[2] - shortcut.shape[2]) // 2
            sf = (x.shape[3] - shortcut.shape[3]) // 2
            x = x[:, :, st : st + shortcut.shape[2], sf : sf + shortcut.shape[3]]
        return x + shortcut


class Bottleneck1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        intermediate = max(in_channels, out_channels)
        self.act = SnakeBeta1d(in_channels)
        self.conv1 = weight_norm(nn.Conv1d(in_channels, intermediate, kernel_size=1))
        self.act2 = SnakeBeta1d(intermediate)
        self.conv2 = weight_norm(nn.Conv1d(intermediate, out_channels, kernel_size=1))
        self.shortcut: nn.Module = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size=1))

    def forward(self, x: Tensor) -> Tensor:
        shortcut = self.shortcut(x)
        x = self.conv2(self.act2(self.conv1(self.act(x))))
        return x + shortcut


class SpecDecoder(nn.Module):
    """Predict left and right complex spectra from the 128-channel audio latent."""

    def __init__(
        self,
        C0: int = 128,  # noqa: N803
        D: int = 128,  # noqa: N803
        n_fft: int = 4096,
        act_fn: str = "snake",
        *,
        channels_last: bool = False,
    ) -> None:
        super().__init__()
        self.C0 = C0
        self.D = D
        self.raw_num_freq_bins = n_fft // 2
        self.act_fn = act_fn
        self.channels_last = channels_last

        self.bottleneck_block = Bottleneck1D(D, 64 * C0)
        self.pre_split_block = DecoderBlock(
            8 * C0,
            16 * C0,
            stride=(1, 1),
            num_freq_bins=self.raw_num_freq_bins // 256,
            act_fn=act_fn,
        )
        rb = self.raw_num_freq_bins
        decoder_specs = [
            (8, 8, (2, 2), 256),
            (8, 4, (2, 2), 128),
            (4, 4, (1, 2), 64),
            (4, 4, (1, 2), 32),
            (4, 2, (1, 4), 16),
            (2, 2, (1, 2), 4),
            (2, 1, (1, 2), 2),
        ]
        self.decoder_stream = nn.ModuleList(
            [
                DecoderBlock(im * C0, om * C0, stride=st, num_freq_bins=rb // fd, act_fn=act_fn)
                for im, om, st, fd in decoder_specs
            ]
        )
        self.output_conv = weight_norm(nn.Conv2d(C0, 2, kernel_size=(7, 7), padding=3))

    def forward(self, embedding: Tensor) -> tuple[Tensor, Tensor]:
        z = self.bottleneck_block(embedding)  # (B, 64*C0, T)
        B, _, T_out = z.shape
        z = z.reshape(B, 8 * self.C0, 8, T_out).permute(0, 1, 3, 2)  # (B, 8*C0, T, 8)
        if self.channels_last:
            z = z.contiguous(memory_format=torch.channels_last)
        z = self.pre_split_block(z)  # (B, 16*C0, T, 8)
        z_left, z_right = torch.chunk(z, 2, dim=1)
        cat_in = torch.cat((z_left, z_right), dim=0)
        if self.channels_last:
            cat_in = cat_in.contiguous(memory_format=torch.channels_last)
        stereo = self._branch(cat_in)
        return stereo[:B], stereo[B:]

    def _branch(self, z: Tensor) -> Tensor:
        for block in self.decoder_stream:
            z = block(z)
        return self.output_conv(z)


def _load_folded(model: SpecDecoder, path: Path) -> None:
    """Load release bundle weights and fold SnakeBeta & weight_norm."""
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        state = {name: weights.get_tensor(name) for name in weights.keys()}
    for name, module in list(model.named_modules()):
        if isinstance(module, (SnakeBeta1d, SnakeBeta2d)):
            model.set_submodule(name, _FoldedSnake(module))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            remove_parametrizations(module, "weight", leave_parametrized=True)
            key = name + ".weight"
            value = state[key]
            if value.ndim == 2:
                value = value.reshape(module.weight.shape)
            elif isinstance(module, nn.ConvTranspose2d):
                value = value.permute(3, 0, 1, 2)
            else:
                value = value.permute(0, 3, 1, 2)
            state[key] = value.contiguous()
    model.load_state_dict(state, assign=True, strict=True)


class AceMusicFlashAudioDecoder(nn.Module):
    """48 kHz stereo decoder with batched chunk + batched L/R channel execution."""

    def __init__(
        self,
        assets: Path,
        device: torch.device | str,
        *,
        use_compile: bool = True,
        max_chunk_batch: int = 2,
    ) -> None:
        super().__init__()
        assets = Path(assets)
        self.device = torch.device(device)
        config = json.loads((assets / "config.json").read_text(encoding="utf-8"))
        self.fft_size = int(config.get("fft_size", 4096))
        self.hop_size = int(config.get("hop_size", 480))
        self.samples_per_latent = int(config.get("samples_per_latent", 1920))
        self.chunk = int(config.get("chunk_frames", 128))
        self.overlap = int(config.get("chunk_overlap", 32))
        self.max_chunk_batch = max(1, int(max_chunk_batch))
        is_cuda = self.device.type == "cuda"

        with torch.device("meta"):
            model = SpecDecoder(
                C0=int(config["width"]),
                D=int(config.get("latent_channels", 128)),
                n_fft=self.fft_size,
                channels_last=is_cuda,
            )
        _load_folded(model, assets / "weights.safetensors")
        self.model = model.requires_grad_(False).eval().to(self.device)
        self.half_precision = is_cuda
        if self.half_precision:
            self.model.half()
        if is_cuda:
            torch.backends.cudnn.benchmark = True
            for mod in self.model.modules():
                if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
                    mod.to(memory_format=torch.channels_last)
        self.register_buffer("window", torch.hann_window(self.fft_size, device=self.device), persistent=False)

        self._compiled_fn = (
            torch.compile(self.model, mode="reduce-overhead", dynamic=False)
            if (use_compile and is_cuda)
            else self.model
        )

    @torch.inference_mode()
    def _decode_batch(self, latents_btd: Tensor) -> Tensor:
        """Decode ``[B, T, 128]`` latents into ``[B, T * samples_per_latent, 2]`` fp32 PCM."""
        B, T, _ = latents_btd.shape
        features = latents_btd.transpose(1, 2).contiguous()  # [B, 128, T]
        inp = features.half() if self.half_precision else features.float()
        network = self._compiled_fn if T == self.chunk else self.model
        left, right = network(inp)  # each [B, 2, T_stft, F]
        # Stack L/R into [2*B, 2, T_stft, F] and run a SINGLE batched FP32 iSTFT.
        stereo = torch.cat((left.float(), right.float()), dim=0)
        spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)  # [2*B, F, T_stft]
        spectrum = F.pad(spectrum, (0, 0, 0, 1))  # append Nyquist bin
        wav = istft_center_true(
            spectrum,
            self.fft_size,
            self.hop_size,
            self.fft_size,
            self.window,
            T * self.samples_per_latent,
        )  # [2*B, samples]
        return torch.stack((wav[:B], wav[B:]), dim=-1)  # [B, samples, 2]

    @torch.inference_mode()
    def decode(self, latent: Tensor, *, start_sample: int = 0) -> Tensor:
        """Render the requested suffix as one contiguous ``[samples, 2]`` fp32 tensor."""
        latent = torch.as_tensor(latent, device=self.device, dtype=torch.float32)
        total = int(latent.shape[0])
        spl = self.samples_per_latent
        if not 0 <= start_sample <= total * spl:
            raise ValueError("start_sample outside latent window")
        if start_sample == total * spl:
            return self.window.new_empty((0, 2))

        last = max(0, total - self.chunk)
        starts = list(range(0, last, self.chunk - self.overlap)) + [last]

        # Plan exact chunk slices matching upstream chunk ownership convention.
        active: list[tuple[int, int, int, int]] = []
        position = start_sample
        for start in starts:
            end = min(total, start + self.chunk)
            stable_end = end if start == last else end - self.overlap // 2
            if stable_end * spl <= position:
                continue
            active.append((start, end, position - start * spl, (stable_end - start) * spl))
            position = stable_end * spl

        if not active:
            return self.window.new_empty((0, 2))

        pieces: list[Tensor] = []
        idx = 0
        while idx < len(active):
            length = active[idx][1] - active[idx][0]
            end_idx = idx + 1
            while (
                end_idx < len(active)
                and (active[end_idx][1] - active[end_idx][0]) == length
                and (end_idx - idx) < self.max_chunk_batch
            ):
                end_idx += 1
            group = active[idx:end_idx]
            batch = torch.stack([latent[s:e] for s, e, _, _ in group], dim=0)
            decoded = self._decode_batch(batch)
            for row, (_, _, s_lo, s_hi) in enumerate(group):
                pieces.append(decoded[row, s_lo:s_hi])
            idx = end_idx

        return torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]


__all__ = [
    "AceMusicFlashAudioDecoder",
    "SpecDecoder",
    "istft_center_true",
]
