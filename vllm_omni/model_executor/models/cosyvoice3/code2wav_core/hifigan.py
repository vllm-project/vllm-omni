# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adopted from https://github.com/FunAudioLLM/CosyVoice/tree/main/cosyvoice/hifigan
# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Kai Hu)


"""HIFI-GAN"""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import parametrize
from torch.nn.utils import remove_weight_norm as remove_legacy_weight_norm
from torch.nn.utils.weight_norm import WeightNorm

try:
    from torch.nn.utils.parametrizations import weight_norm
except ImportError:
    from torch.nn.utils import weight_norm
from torch.distributions.uniform import Uniform

from vllm_omni.model_executor.models.common.snake_activation import Snake

"""hifigan based generator implementation.

This code is modified from https://github.com/jik876/hifi-gan
 ,https://github.com/kan-bayashi/ParallelWaveGAN and
 https://github.com/NVIDIA/BigVGAN

"""


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


def _normalize_folded_weight(module: nn.Module, name: str = "weight") -> None:
    """Keep ordinary Parameters; replace plain or inference tensors.

    In inference_mode, the legacy API can leave an inference Parameter,
    while the parametrization API can leave a plain inference tensor.
    Rebuild those outside inference_mode so they remain usable afterward.
    """
    weight = getattr(module, name)
    if isinstance(weight, nn.Parameter) and not weight.is_inference():
        return
    with torch.inference_mode(False):
        frozen = nn.Parameter(weight.detach().clone(), requires_grad=False)
    delattr(module, name)
    module.register_parameter(name, frozen)


def _fold_weight_norm(module: nn.Module) -> int:
    """Fold one weight-normalized layer into a plain ``weight``, in place.

    Supports both APIs: the modern ``torch.nn.utils.parametrizations`` API
    (what this module is built with when torch provides it) and the legacy
    ``WeightNorm`` forward-pre-hook. Returns 1 when a weight norm was
    folded and 0 when there was nothing to fold (e.g. on a second call).
    """
    if parametrize.is_parametrized(module, "weight"):
        # Removes every parametrization registered on "weight"; only
        # weight_norm is applied to the layers in this module.
        parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
        _normalize_folded_weight(module)
        return 1
    for hook in list(module._forward_pre_hooks.values()):
        if isinstance(hook, WeightNorm):
            remove_legacy_weight_norm(module, name=hook.name)
            _normalize_folded_weight(module, hook.name)
            return 1
    return 0


class ResBlock(torch.nn.Module):
    """Residual block module in HiFiGAN/BigVGAN."""

    def __init__(
        self,
        channels: int = 512,
        kernel_size: int = 3,
        dilations: list[int] = [1, 3, 5],
        causal: bool = False,
    ):
        super().__init__()
        self.causal = causal
        self.cuda_channels_last = False
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()

        for dilation in dilations:
            self.convs1.append(
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=dilation,
                        padding=get_padding(kernel_size, dilation),
                    )
                    if causal is False
                    else CausalConv1d(channels, channels, kernel_size, 1, dilation=dilation, causal_type="left")
                )
            )
            self.convs2.append(
                weight_norm(
                    Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))
                    if causal is False
                    else CausalConv1d(channels, channels, kernel_size, 1, dilation=1, causal_type="left")
                )
            )
        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)
        self.activations1 = nn.ModuleList([Snake(channels, alpha_logscale=False) for _ in range(len(self.convs1))])
        self.activations2 = nn.ModuleList([Snake(channels, alpha_logscale=False) for _ in range(len(self.convs2))])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cuda_channels_last and x.is_cuda and not self.training:
            x = x.transpose(1, 2).contiguous().transpose(1, 2)
            for activation1, conv1, activation2, conv2 in zip(
                self.activations1, self.convs1, self.activations2, self.convs2, strict=True
            ):
                branch = self._channels_last_conv(activation1(x), conv1)
                x = self._channels_last_conv(activation2(branch), conv2) + x
            return x
        for idx in range(len(self.convs1)):
            xt = self.activations1[idx](x)
            xt = self.convs1[idx](xt)
            xt = self.activations2[idx](xt)
            xt = self.convs2[idx](xt)
            x = xt + x
        return x

    @staticmethod
    def _channels_last_conv(x: torch.Tensor, layer: nn.Conv1d) -> torch.Tensor:
        # A singleton height exposes cuDNN's channels-last kernels for this temporal convolution.
        return F.conv2d(
            x.unsqueeze(2),
            layer.weight.unsqueeze(2),
            layer.bias,
            (1, layer.stride[0]),
            (0, layer.padding[0]),
            (1, layer.dilation[0]),
            layer.groups,
        ).squeeze(2)

    def remove_weight_norm(self) -> int:
        """Fold this block's conv weight norms; returns the folded count."""
        folded = 0
        for idx in range(len(self.convs1)):
            folded += _fold_weight_norm(self.convs1[idx])
            folded += _fold_weight_norm(self.convs2[idx])
        return folded


def _istft_envelope(window: torch.Tensor, n_fft: int, hop_length: int, n_frames: int) -> torch.Tensor:
    """Trimmed overlap-add window envelope that ``torch.istft`` divides by.

    Built with the same ops as ``at::native::istft`` (squared window folded by
    ``unfold_backward``, centre padding trimmed). ``torch.istft`` also checks
    here that no sample has a vanishing envelope, which reads the result back
    to the host; the envelope only depends on the window and the frame count,
    so the check runs once per shape instead of once per call.
    """
    expected_len = n_fft + hop_length * (n_frames - 1)
    squared = window.pow(2).expand(1, n_frames, n_fft)
    envelope = torch.ops.aten.unfold_backward(squared, [1, expected_len], 1, n_fft, hop_length)
    envelope = envelope[:, n_fft // 2 : expected_len - n_fft // 2]
    if bool(envelope.abs().min().lt(1e-11)):
        raise RuntimeError("window overlap add min: True")
    return envelope


def _istft_without_host_sync(
    spec: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    envelopes: dict[tuple, torch.Tensor],
) -> torch.Tensor:
    """``torch.istft(spec, n_fft, hop_length, n_fft, window=window)`` without a host sync.

    Mirrors ``at::native::istft`` for this call (``center=True``, one-sided,
    unnormalized, ``win_length == n_fft``, no ``length``): the same inverse
    real FFT, window product, ``unfold_backward`` overlap-add, trim and
    division, so the waveform is bitwise identical. The envelope, and with it
    the only device-to-host read, comes from ``envelopes`` after the first
    call for a frame count.
    """
    batch, _, n_frames = spec.shape
    key = (n_frames, n_fft, hop_length, window.device, window.dtype, window.data_ptr())
    envelope = envelopes.get(key)
    if envelope is None:
        envelope = _istft_envelope(window, n_fft, hop_length, n_frames)
        envelopes[key] = envelope
    frames = torch.fft.irfft(spec.transpose(1, 2), n=n_fft, dim=-1)
    frames = frames * window.view(1, 1, n_fft)
    expected_len = n_fft + hop_length * (n_frames - 1)
    signal = torch.ops.aten.unfold_backward(frames, [batch, expected_len], 1, n_fft, hop_length)
    return signal[:, n_fft // 2 : expected_len - n_fft // 2] / envelope


def _carry_phase_at_boundary(
    cum_total: torch.Tensor,
    phase_acc: torch.Tensor | None,
    next_overlap: int,
    *,
    dim: int,
    trim: int = 0,
) -> torch.Tensor | None:
    """Accumulated phase (mod 1) carried into the next streaming window.

    Shared by SineGen and SineGen2 so harmonic phase stays continuous across
    chunk boundaries when HiFT runs over a bounded mel window. ``cum_total``
    must already include ``phase_acc``; falls back to it unchanged if
    ``next_overlap`` (+ ``trim``) covers the whole window.
    """
    length = cum_total.shape[dim]
    if next_overlap >= length + trim:
        return phase_acc
    idx = length + trim - next_overlap - 1
    return cum_total.narrow(dim, idx, 1) % 1


def _wrapped_slice(buf: torch.Tensor, offset: int, length: int, dim: int = 1) -> torch.Tensor:
    """``length`` elements of ``buf`` along ``dim`` starting at ``offset``,
    wrapping (mod ``buf.shape[dim]``) instead of running past the end and
    coming back short. Shared by SineGen/SineGen2/SourceModuleHnNSF's
    position-indexed noise buffers, now that streams can outlast their 300s.
    """
    n = buf.shape[dim]
    start = offset % n
    parts = []
    remaining = length
    while remaining > 0:
        take = min(remaining, n - start)
        parts.append(buf.narrow(dim, start, take))
        remaining -= take
        start = 0
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)


class SineGen(torch.nn.Module):
    """Definition of sine generator
    SineGen(samp_rate, harmonic_num = 0,
            sine_amp = 0.1, noise_std = 0.003,
            voiced_threshold = 0,
            flag_for_pulse=False)
    samp_rate: sampling rate in Hz
    harmonic_num: number of harmonic overtones (default 0)
    sine_amp: amplitude of sine-wavefrom (default 0.1)
    noise_std: std of Gaussian noise (default 0.003)
    voiced_thoreshold: F0 threshold for U/V classification (default 0)
    flag_for_pulse: this SinGen is used inside PulseGen (default False)
    Note: when flag_for_pulse is True, the first time step of a voiced
        segment is always sin(np.pi) or cos(0)
    """

    def __init__(self, samp_rate, harmonic_num=0, sine_amp=0.1, noise_std=0.003, voiced_threshold=0, causal=False):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.causal = causal
        # Fixed per model instance like SineGen2's rand_ini, not redrawn per
        # call, or each harmonic jumps to a new random phase every window.
        self.phase_vec = Uniform(low=-np.pi, high=np.pi).sample(sample_shape=(1, harmonic_num + 1, 1))
        self.phase_vec[:, 0, :] = 0
        if causal:
            self.register_buffer(
                "noise_buf",
                torch.randn(1, 300 * 24000, harmonic_num + 1),
                persistent=False,
            )

    def _f02uv(self, f0):
        # generate uv signal
        uv = (f0 > self.voiced_threshold).type(torch.float32)
        return uv

    @torch.no_grad()
    def forward(self, f0, phase_acc=None, next_overlap=0, trim=0, noise_offset=0):
        """sine_tensor, uv = forward(f0)
        input F0: tensor(batchsize=1, dim=1, length)
                  f0 for unvoiced steps should be 0
        output sine_tensor: tensor(batchsize=1, length, dim)
        output uv: tensor(batchsize=1, length, 1)

        ``next_overlap`` and ``trim`` are sample-indexed here (``f0`` arrives
        post-``f0_upsamp``), unlike SineGen2 which downsamples to mel rate
        before its own cumsum -- callers must scale both by samples-per-mel.
        """
        f0 = f0.transpose(1, 2)
        F_mat = f0.new_zeros((f0.size(0), self.harmonic_num + 1, f0.size(-1)))
        for i in range(self.harmonic_num + 1):
            F_mat[:, i : i + 1, :] = f0 * (i + 1) / self.sampling_rate

        cum = torch.cumsum(F_mat, dim=-1)
        cum_total = cum if phase_acc is None else phase_acc + cum
        theta_mat = 2 * np.pi * (cum_total % 1)
        new_phase_acc = _carry_phase_at_boundary(cum_total, phase_acc, next_overlap, dim=-1, trim=trim)
        if self.causal:
            phase_vec = self.phase_vec.to(F_mat.device)
        else:
            u_dist = Uniform(low=-np.pi, high=np.pi)
            phase_vec = u_dist.sample(sample_shape=(f0.size(0), self.harmonic_num + 1, 1)).to(F_mat.device)
            phase_vec[:, 0, :] = 0

        # generate sine waveforms
        sine_waves = self.sine_amp * torch.sin(theta_mat + phase_vec)

        # generate uv signal
        uv = self._f02uv(f0)

        # noise: for unvoiced should be similar to sine_amp
        #        std = self.sine_amp/3 -> max value ~ self.sine_amp
        # .       for voiced regions is self.noise_std
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
        if self.training is False and self.causal is True:
            noise = noise_amp * _wrapped_slice(self.noise_buf, noise_offset, sine_waves.shape[-1]).transpose(1, 2)
        else:
            noise = noise_amp * torch.randn_like(sine_waves)

        # first: set the unvoiced part to 0 by uv
        # then: additive noise
        sine_waves = sine_waves * uv + noise
        if self.causal:
            return sine_waves.transpose(1, 2), uv.transpose(1, 2), noise, new_phase_acc
        return sine_waves.transpose(1, 2), uv.transpose(1, 2), noise


class SineGen2(torch.nn.Module):
    """Definition of sine generator
    SineGen(samp_rate, harmonic_num = 0,
            sine_amp = 0.1, noise_std = 0.003,
            voiced_threshold = 0,
            flag_for_pulse=False)
    samp_rate: sampling rate in Hz
    harmonic_num: number of harmonic overtones (default 0)
    sine_amp: amplitude of sine-wavefrom (default 0.1)
    noise_std: std of Gaussian noise (default 0.003)
    voiced_thoreshold: F0 threshold for U/V classification (default 0)
    flag_for_pulse: this SinGen is used inside PulseGen (default False)
    Note: when flag_for_pulse is True, the first time step of a voiced
        segment is always sin(np.pi) or cos(0)
    """

    def __init__(
        self,
        samp_rate,
        upsample_scale,
        harmonic_num=0,
        sine_amp=0.1,
        noise_std=0.003,
        voiced_threshold=0,
        flag_for_pulse=False,
        causal=False,
    ):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = self.harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.flag_for_pulse = flag_for_pulse
        self.upsample_scale = upsample_scale
        self.causal = causal
        self.register_buffer(
            "harmonic_ids",
            torch.arange(1, self.harmonic_num + 2, dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )
        if causal is True:
            self.rand_ini = torch.rand(1, 9)
            self.rand_ini[:, 0] = 0
            self.sine_waves = torch.rand(1, 300 * 24000, 9)

    def _f02uv(self, f0):
        # generate uv signal
        uv = (f0 > self.voiced_threshold).type(torch.float32)
        return uv

    def _f02sine(self, f0_values, phase_acc=None, next_overlap=0, trim=0):
        """f0_values: (batchsize, length, dim)
        where dim indicates fundamental tone and overtones
        """
        # convert to F0 in rad. The integer part n can be ignored
        # because 2 * np.pi * n doesn't affect phase
        rad_values = (f0_values / self.sampling_rate) % 1

        # initial phase noise (no noise for fundamental component). Only applied
        # on the genuine first chunk of a stream (see rationale above the class);
        # phase_acc is None exactly when there is no carried-forward phase yet.
        if self.training is False and self.causal is True:
            if phase_acc is None:
                rad_values[:, 0, :] = rad_values[:, 0, :] + self.rand_ini.to(rad_values.device)
        else:
            rand_ini = torch.rand(f0_values.shape[0], f0_values.shape[2], device=f0_values.device)
            rand_ini[:, 0] = 0
            rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini

        # instantanouse phase sine[t] = sin(2*pi \sum_i=1 ^{t} rad)
        if not self.flag_for_pulse:
            rad_values = torch.nn.functional.interpolate(
                rad_values.transpose(1, 2), scale_factor=1 / self.upsample_scale, mode="linear"
            ).transpose(1, 2)

            cum = torch.cumsum(rad_values, dim=1)
            phase = cum if phase_acc is None else cum + phase_acc
            new_phase_acc = _carry_phase_at_boundary(phase, phase_acc, next_overlap, dim=1, trim=trim)
            phase = phase * 2 * np.pi
            phase = torch.nn.functional.interpolate(
                phase.transpose(1, 2) * self.upsample_scale,
                scale_factor=self.upsample_scale,
                mode="nearest" if self.causal is True else "linear",
            ).transpose(1, 2)
            sines = torch.sin(phase)
        else:
            # If necessary, make sure that the first time step of every
            # voiced segments is sin(pi) or cos(0)
            # This is used for pulse-train generation

            # identify the last time step in unvoiced segments
            uv = self._f02uv(f0_values)
            uv_1 = torch.roll(uv, shifts=-1, dims=1)
            uv_1[:, -1, :] = 1
            u_loc = (uv < 1) * (uv_1 > 0)

            # get the instantanouse phase
            tmp_cumsum = torch.cumsum(rad_values, dim=1)
            # different batch needs to be processed differently
            for idx in range(f0_values.shape[0]):
                temp_sum = tmp_cumsum[idx, u_loc[idx, :, 0], :]
                temp_sum[1:, :] = temp_sum[1:, :] - temp_sum[0:-1, :]
                # stores the accumulation of i.phase within
                # each voiced segments
                tmp_cumsum[idx, :, :] = 0
                tmp_cumsum[idx, u_loc[idx, :, 0], :] = temp_sum

            # rad_values - tmp_cumsum: remove the accumulation of i.phase
            # within the previous voiced segment.
            i_phase = torch.cumsum(rad_values - tmp_cumsum, dim=1)

            # get the sines
            sines = torch.cos(i_phase * 2 * np.pi)
            new_phase_acc = None
        return (sines, new_phase_acc) if self.causal else sines

    def forward(self, f0, phase_acc=None, next_overlap=0, trim=0, noise_offset=0):
        """sine_tensor, uv = forward(f0)
        input F0: tensor(batchsize=1, length, dim=1)
                  f0 for unvoiced steps should be 0
        output sine_tensor: tensor(batchsize=1, length, dim)
        output uv: tensor(batchsize=1, length, 1)
        """
        # fundamental component
        fn = torch.multiply(f0, self.harmonic_ids)

        if self.causal:
            sine_waves, new_phase_acc = self._f02sine(fn, phase_acc, next_overlap, trim)
        else:
            sine_waves = self._f02sine(fn)
            new_phase_acc = None
        sine_waves = sine_waves * self.sine_amp

        # generate uv signal
        uv = self._f02uv(f0)

        # noise: for unvoiced should be similar to sine_amp
        #        std = self.sine_amp/3 -> max value ~ self.sine_amp
        # .       for voiced regions is self.noise_std
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
        if self.training is False and self.causal is True:
            # indexed by absolute sample position, not window-relative position
            noise = noise_amp * _wrapped_slice(self.sine_waves, noise_offset, sine_waves.shape[1]).to(sine_waves.device)
        else:
            noise = noise_amp * torch.randn_like(sine_waves)

        # first: set the unvoiced part to 0 by uv
        # then: additive noise
        sine_waves = sine_waves * uv + noise
        return (sine_waves, uv, noise, new_phase_acc) if self.causal else (sine_waves, uv, noise)


class SourceModuleHnNSF(torch.nn.Module):
    """SourceModule for hn-nsf
    SourceModule(sampling_rate, harmonic_num=0, sine_amp=0.1,
                 add_noise_std=0.003, voiced_threshold=0)
    sampling_rate: sampling_rate in Hz
    harmonic_num: number of harmonic above F0 (default: 0)
    sine_amp: amplitude of sine source signal (default: 0.1)
    add_noise_std: std of additive Gaussian noise (default: 0.003)
        note that amplitude of noise in unvoiced is decided
        by sine_amp
    voiced_threshold: threshold to set U/V given F0 (default: 0)
    Sine_source, noise_source = SourceModuleHnNSF(F0_sampled)
    F0_sampled (batchsize, length, 1)
    Sine_source (batchsize, length, 1)
    noise_source (batchsize, length 1)
    uv (batchsize, length, 1)
    """

    def __init__(
        self,
        sampling_rate,
        upsample_scale,
        harmonic_num=0,
        sine_amp=0.1,
        add_noise_std=0.003,
        voiced_threshold=0,
        sinegen_type="1",
        causal=False,
    ):
        super().__init__()

        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.upsample_scale = upsample_scale

        # to produce sine waveforms
        if sinegen_type == "1":
            self.l_sin_gen = SineGen(
                sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshold, causal=causal
            )
        else:
            self.l_sin_gen = SineGen2(
                sampling_rate, upsample_scale, harmonic_num, sine_amp, add_noise_std, voiced_threshold, causal=causal
            )

        # to merge source harmonics into a single excitation
        self.l_linear = torch.nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = torch.nn.Tanh()
        self.causal = causal
        if causal is True:
            self.uv = torch.rand(1, 300 * 24000, 1)

    def forward(self, x, phase_acc=None, uv_offset=0, next_overlap=0, trim=0):
        """
        Sine_source, noise_source = SourceModuleHnNSF(F0_sampled)
        F0_sampled (batchsize, length, 1)
        Sine_source (batchsize, length, 1)
        noise_source (batchsize, length 1)
        """
        with torch.no_grad():
            if not self.causal:
                sine_wavs, uv, _ = self.l_sin_gen(x)
                new_phase_acc = None
            elif isinstance(self.l_sin_gen, SineGen):
                # next_overlap/trim arrive in mel frames; SineGen needs samples.
                sine_wavs, uv, _, new_phase_acc = self.l_sin_gen(
                    x,
                    phase_acc,
                    next_overlap * self.upsample_scale,
                    trim * self.upsample_scale,
                    noise_offset=uv_offset,
                )
            else:
                sine_wavs, uv, _, new_phase_acc = self.l_sin_gen(
                    x, phase_acc, next_overlap, trim, noise_offset=uv_offset
                )
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))

        # source for noise branch, in the same shape as uv
        if self.training is False and self.causal is True:
            noise = _wrapped_slice(self.uv, uv_offset, uv.shape[1]) * self.sine_amp / 3
        else:
            noise = torch.randn_like(uv) * self.sine_amp / 3
        return sine_merge, noise, uv, new_phase_acc


class HiFTGenerator(nn.Module):
    """
    HiFTNet Generator: Neural Source Filter + ISTFTNet
    https://arxiv.org/abs/2309.09493
    """

    def __init__(
        self,
        in_channels: int = 80,
        base_channels: int = 512,
        nb_harmonics: int = 8,
        sampling_rate: int = 22050,
        nsf_alpha: float = 0.1,
        nsf_sigma: float = 0.003,
        nsf_voiced_threshold: float = 10,
        upsample_rates: list[int] = [8, 8],
        upsample_kernel_sizes: list[int] = [16, 16],
        istft_params: dict[str, int] = {"n_fft": 16, "hop_len": 4},
        resblock_kernel_sizes: list[int] = [3, 7, 11],
        resblock_dilation_sizes: list[list[int]] = [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        source_resblock_kernel_sizes: list[int] = [7, 11],
        source_resblock_dilation_sizes: list[list[int]] = [[1, 3, 5], [1, 3, 5]],
        lrelu_slope: float = 0.1,
        audio_limit: float = 0.99,
        f0_predictor: torch.nn.Module = None,
    ):
        super().__init__()

        self.out_channels = 1
        self.nb_harmonics = nb_harmonics
        self.sampling_rate = sampling_rate
        self.istft_params = istft_params
        self.lrelu_slope = lrelu_slope
        self.audio_limit = audio_limit
        self.cuda_fp16_convolutions = False

        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        # NOTE in CosyVoice2, we use the original SineGen implementation
        scale = int(math.prod(upsample_rates) * istft_params["hop_len"])
        self.m_source = SourceModuleHnNSF(
            sampling_rate=sampling_rate,
            upsample_scale=scale,
            harmonic_num=nb_harmonics,
            sine_amp=nsf_alpha,
            add_noise_std=nsf_sigma,
            voiced_threshold=nsf_voiced_threshold,
            sinegen_type="1" if self.sampling_rate == 22050 else "2",
            causal=False,
        )
        self.f0_upsamp = torch.nn.Upsample(scale_factor=scale)

        self.conv_pre = weight_norm(Conv1d(in_channels, base_channels, 7, 1, padding=3))

        # Up
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    ConvTranspose1d(
                        base_channels // (2**i),
                        base_channels // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )

        # Down
        self.source_downs = nn.ModuleList()
        self.source_resblocks = nn.ModuleList()
        downsample_rates = [1] + upsample_rates[::-1][:-1]
        downsample_cum_rates = []
        cur = 1
        for r in downsample_rates:
            cur *= r
            downsample_cum_rates.append(cur)
        for i, (u, k, d) in enumerate(
            zip(downsample_cum_rates[::-1], source_resblock_kernel_sizes, source_resblock_dilation_sizes)
        ):
            if u == 1:
                self.source_downs.append(Conv1d(istft_params["n_fft"] + 2, base_channels // (2 ** (i + 1)), 1, 1))
            else:
                self.source_downs.append(
                    Conv1d(istft_params["n_fft"] + 2, base_channels // (2 ** (i + 1)), u * 2, u, padding=(u // 2))
                )

            self.source_resblocks.append(ResBlock(base_channels // (2 ** (i + 1)), k, d))

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = base_channels // (2 ** (i + 1))
            for _, (k, d) in enumerate(zip(resblock_kernel_sizes, resblock_dilation_sizes)):
                self.resblocks.append(ResBlock(ch, k, d))

        self.conv_post = weight_norm(Conv1d(ch, istft_params["n_fft"] + 2, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.register_buffer(
            "stft_window",
            torch.hann_window(istft_params["n_fft"], periodic=True, dtype=torch.float32),
            persistent=False,
        )
        self.f0_predictor = f0_predictor

    def enable_cuda_fp16_convolutions(self, *, channels_last_resblocks: bool = False) -> None:
        """Convert decoder convolution weights once, before graph capture."""
        for block in (
            self.conv_pre,
            self.ups,
            self.source_downs,
            self.source_resblocks,
            self.resblocks,
            self.conv_post,
        ):
            for layer in block.modules():
                if isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)):
                    layer.half()
        self.cuda_fp16_convolutions = True
        if channels_last_resblocks:
            for block in (*self.source_resblocks, *self.resblocks):
                layers = (*block.convs1, *block.convs2)
                if block.causal or not all(
                    type(layer) is nn.Conv1d and isinstance(layer.weight, nn.Parameter) for layer in layers
                ):
                    continue
                with torch.no_grad():
                    for layer in layers:
                        weight = layer.weight
                        weight.set_(weight.transpose(1, 2).contiguous().transpose(1, 2))
                for activation in (*block.activations1, *block.activations2):
                    activation.preserve_channels_last = True
                block.cuda_channels_last = True

    def enable_parallel_cuda_resblocks(self, device: torch.device) -> None:
        """Create side streams before capturing MiniCPM's inference graphs."""
        self._resblock_streams = tuple(torch.cuda.Stream(device=device) for _ in range(self.num_kernels - 1))

    def _parallel_resblocks(self, stage: int, x: torch.Tensor, streams) -> torch.Tensor:
        main = torch.cuda.current_stream(x.device)
        offset = stage * self.num_kernels
        branches = []
        for j, stream in enumerate(streams, 1):
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                branch = self.resblocks[offset + j](x)
                x.record_stream(stream)
            branch.record_stream(main)
            branches.append(branch)
        total = self.resblocks[offset](x)
        for branch, stream in zip(branches, streams, strict=True):
            main.wait_stream(stream)
            total += branch
        return total / self.num_kernels

    def enable_cached_istft(self) -> None:
        """Opt into CUDA ISTFT with a cached overlap envelope."""
        self._use_cached_istft = True

    def enable_npu_graph_stft(self) -> None:
        """Use a real-valued DFT projection in the captured HiFT body.

        Ascend's complex STFT path currently offloads to CPU. The small HiFT
        FFT (16 samples) is equivalent to these fixed, windowed filters.
        Prepare both transforms before capture; the eager ISTFT finalizer
        then stays on NPU instead of round-tripping every chunk through CPU.
        """
        n_fft = self.istft_params["n_fft"]
        basis = torch.fft.rfft(torch.eye(n_fft, dtype=torch.float32, device="cpu"), dim=-1).T
        basis = torch.cat((basis.real, basis.imag), dim=0) * self.stft_window.float().cpu()
        parameter = next(self.parameters())
        self.register_buffer("_npu_stft_basis", basis.T.contiguous().to(parameter.device), persistent=False)
        # irfft restores the omitted negative frequencies. DC and (for an
        # even FFT) Nyquist occur only once; every other bin occurs twice.
        scale = torch.full((n_fft // 2 + 1,), 2.0 / n_fft, device="cpu")
        scale[0] = 1.0 / n_fft
        if n_fft % 2 == 0:
            scale[-1] = 1.0 / n_fft
        inverse = basis * scale.repeat(2).unsqueeze(1)
        self.register_buffer("_npu_istft_basis", inverse.to(parameter.device), persistent=False)
        self._npu_istft_window = self.stft_window.detach().float().cpu().clone()
        self._npu_istft_envelopes: dict[tuple, torch.Tensor] = {}
        self._npu_istft_envelope_accesses: set[tuple] | None = None

    def remove_weight_norm(self) -> int:
        """Fold the generator's frozen weight norms into plain weights.

        Returns how many convolutions were folded. ``source_downs`` and
        ``m_source`` carry no weight norm. ``f0_predictor`` is excluded:
        causal inference runs it on CPU for precision, and folding it is
        tracked separately in RFC #6870 (C5).
        """
        folded = 0
        for layer in self.ups:
            folded += _fold_weight_norm(layer)
        for block in self.resblocks:
            folded += block.remove_weight_norm()
        folded += _fold_weight_norm(self.conv_pre)
        folded += _fold_weight_norm(self.conv_post)
        for block in self.source_resblocks:
            folded += block.remove_weight_norm()
        return folded

    def _stft(self, x):
        if x.device.type == "npu":
            basis = getattr(self, "_npu_stft_basis", None)
            if basis is not None:
                n_fft = self.istft_params["n_fft"]
                # Match the CPU FFT's FP32 accumulation even inside FP16 decode.
                with torch.autocast("npu", enabled=False):
                    padded = F.pad(x.float().unsqueeze(1), (n_fft // 2, n_fft // 2), mode="reflect").squeeze(1)
                    frames = padded.unfold(-1, n_fft, self.istft_params["hop_len"])
                    spec = (frames @ basis).transpose(1, 2).to(x.dtype)
                return spec.split(n_fft // 2 + 1, dim=1)
            return self._stft_on_cpu(x)

        spec = torch.stft(
            x,
            self.istft_params["n_fft"],
            self.istft_params["hop_len"],
            self.istft_params["n_fft"],
            window=self._get_stft_window(x),
            return_complex=True,
        )
        spec = torch.view_as_real(spec)  # [B, F, TT, 2]
        return spec[..., 0], spec[..., 1]

    def _stft_on_cpu(self, x):
        target_device = x.device
        target_dtype = x.dtype
        spec = torch.stft(
            x.float().cpu(),
            self.istft_params["n_fft"],
            self.istft_params["hop_len"],
            self.istft_params["n_fft"],
            window=self.stft_window.float().cpu(),
            return_complex=True,
        )
        spec = torch.view_as_real(spec).to(device=target_device, dtype=target_dtype)
        return spec[..., 0], spec[..., 1]

    def _istft(self, magnitude, phase):
        if magnitude.device.type == "npu":
            if getattr(self, "_npu_istft_basis", None) is not None:
                return self._istft_on_npu(magnitude, phase)
            return self._istft_on_cpu(magnitude, phase)

        magnitude = torch.clip(magnitude, max=1e2)
        real = magnitude * torch.cos(phase)
        imag = magnitude * torch.sin(phase)
        spec = torch.complex(real, imag)
        window = self._get_stft_window(magnitude)
        if (
            not getattr(self, "_use_cached_istft", False)
            or spec.dim() != 3
            or window.dim() != 1
            or window.shape[0] != self.istft_params["n_fft"]
        ):
            return torch.istft(
                spec,
                self.istft_params["n_fft"],
                self.istft_params["hop_len"],
                self.istft_params["n_fft"],
                window=window,
            )
        envelopes = self.__dict__.setdefault("_istft_envelopes", {})
        return _istft_without_host_sync(
            spec,
            self.istft_params["n_fft"],
            self.istft_params["hop_len"],
            window,
            envelopes,
        )

    def _istft_on_npu(self, magnitude, phase):
        """Small real inverse DFT and overlap-add, without per-chunk host copies."""
        n_fft, hop = self.istft_params["n_fft"], self.istft_params["hop_len"]
        batch, _, n_frames = magnitude.shape
        expected_len = n_fft + hop * (n_frames - 1)
        key = (n_frames, magnitude.device)
        envelope = self._npu_istft_envelopes.get(key)
        if envelope is None:
            # Validate NOLA once on CPU. Window-only data is independent of
            # the queued forward and is primed during HiFT graph warmup.
            envelope = _istft_envelope(self._npu_istft_window, n_fft, hop, n_frames).to(magnitude.device)
            # Bound arbitrary tail lengths in the eager cache. Captured graphs
            # retain only the exact envelope keys they touched separately.
            if len(self._npu_istft_envelopes) >= 64:
                self._npu_istft_envelopes.pop(next(iter(self._npu_istft_envelopes)))
            self._npu_istft_envelopes[key] = envelope
        if self._npu_istft_envelope_accesses is not None:
            self._npu_istft_envelope_accesses.add(key)
        magnitude = magnitude.clamp(max=1e2)
        real, imag = magnitude * phase.cos(), magnitude * phase.sin()
        with torch.autocast("npu", enabled=False):
            frames = torch.cat((real, imag), dim=1).float().transpose(1, 2) @ self._npu_istft_basis
            signal = torch.ops.aten.unfold_backward(frames, [batch, expected_len], 1, n_fft, hop)
            waveform = signal[:, n_fft // 2 : expected_len - n_fft // 2] / envelope
        return waveform.to(magnitude.dtype)

    def _istft_on_cpu(self, magnitude, phase):
        target_device = magnitude.device
        target_dtype = magnitude.dtype
        magnitude = torch.clip(magnitude, max=1e2)
        real = magnitude * torch.cos(phase)
        imag = magnitude * torch.sin(phase)
        waveform = torch.istft(
            torch.complex(real.float().cpu(), imag.float().cpu()),
            self.istft_params["n_fft"],
            self.istft_params["hop_len"],
            self.istft_params["n_fft"],
            window=self.stft_window.float().cpu(),
        )
        return waveform.to(device=target_device, dtype=target_dtype)

    def _get_stft_window(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.stft_window.device != tensor.device:
            self.stft_window = self.stft_window.to(tensor.device)
        return self.stft_window

    def _decode_pre_istft(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_stft_real, s_stft_imag = self._stft(s.squeeze(1))
        s_stft = torch.cat([s_stft_real, s_stft_imag], dim=1)

        if self.cuda_fp16_convolutions and x.is_cuda and not self.training:
            with torch.autocast("cuda", dtype=torch.float16):
                x = self._decode_convolutions(x, s_stft)
            x = x.float()
        else:
            x = self._decode_convolutions(x, s_stft)
        split = self.istft_params["n_fft"] // 2 + 1
        return torch.exp(x[:, :split]), torch.sin(x[:, split:])

    def _decode_convolutions(self, x: torch.Tensor, s_stft: torch.Tensor) -> torch.Tensor:
        streams = getattr(self, "_resblock_streams", ()) if x.is_cuda and x.shape[0] <= 8 and not self.training else ()
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = self.ups[i](x)

            if i == self.num_upsamples - 1:
                x = self.reflection_pad(x)

            # fusion
            si = self.source_downs[i](s_stft)
            si = self.source_resblocks[i](si)
            x = x + si

            if streams:
                x = self._parallel_resblocks(i, x, streams)
                continue
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        return self.conv_post(x)

    def _finalize_decode(self, magnitude, phase):
        x = self._istft(magnitude, phase)
        x = torch.clamp(x, -self.audio_limit, self.audio_limit)
        return x

    def decode(self, x: torch.Tensor, s: torch.Tensor = torch.zeros(1, 1, 0)) -> torch.Tensor:
        magnitude, phase = self._decode_pre_istft(x, s)
        return self._finalize_decode(magnitude, phase)

    def forward(
        self,
        batch: dict,
        device: torch.device,
    ) -> dict[str, torch.Tensor | None]:
        speech_feat = batch["speech_feat"].transpose(1, 2).to(device)
        # mel->f0
        f0 = self.f0_predictor(speech_feat)
        # f0->source
        s = self.f0_upsamp(f0[:, None]).transpose(1, 2)  # bs,n,t
        s, _, _, _ = self.m_source(s)
        s = s.transpose(1, 2)
        # mel+source->speech
        generated_speech = self.decode(x=speech_feat, s=s)
        return generated_speech, f0

    @torch.inference_mode()
    def _inference_pre_istft(
        self,
        speech_feat: torch.Tensor,
        cache_source: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # mel->f0
        f0 = self.f0_predictor(speech_feat)
        # f0->source
        s = self.f0_upsamp(f0[:, None]).transpose(1, 2)  # bs,n,t
        s, _, _, _ = self.m_source(s)
        s = s.transpose(1, 2)
        # use cache_source to avoid glitch
        if cache_source.shape[2] != 0:
            s[:, :, : cache_source.shape[2]] = cache_source
        magnitude, phase = self._decode_pre_istft(speech_feat, s)
        return magnitude, phase, s

    @torch.inference_mode()
    def inference(self, speech_feat: torch.Tensor, cache_source: torch.Tensor = torch.zeros(1, 1, 0)) -> torch.Tensor:
        magnitude, phase, s = self._inference_pre_istft(speech_feat, cache_source)
        generated_speech = self._finalize_decode(magnitude, phase)
        return generated_speech, s


class CausalHiFTGenerator(HiFTGenerator):
    """
    HiFTNet Generator: Neural Source Filter + ISTFTNet
    https://arxiv.org/abs/2309.09493
    """

    def __init__(
        self,
        in_channels: int = 80,
        base_channels: int = 512,
        nb_harmonics: int = 8,
        sampling_rate: int = 22050,
        nsf_alpha: float = 0.1,
        nsf_sigma: float = 0.003,
        nsf_voiced_threshold: float = 10,
        upsample_rates: list[int] = [8, 8],
        upsample_kernel_sizes: list[int] = [16, 16],
        istft_params: dict[str, int] = {"n_fft": 16, "hop_len": 4},
        resblock_kernel_sizes: list[int] = [3, 7, 11],
        resblock_dilation_sizes: list[list[int]] = [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        source_resblock_kernel_sizes: list[int] = [7, 11],
        source_resblock_dilation_sizes: list[list[int]] = [[1, 3, 5], [1, 3, 5]],
        lrelu_slope: float = 0.1,
        audio_limit: float = 0.99,
        conv_pre_look_right: int = 4,
        f0_predictor: torch.nn.Module = None,
    ):
        torch.nn.Module.__init__(self)

        self.out_channels = 1
        self.nb_harmonics = nb_harmonics
        self.sampling_rate = sampling_rate
        self.istft_params = istft_params
        self.lrelu_slope = lrelu_slope
        self.audio_limit = audio_limit

        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        scale = int(math.prod(upsample_rates) * istft_params["hop_len"])
        self.m_source = SourceModuleHnNSF(
            sampling_rate=sampling_rate,
            upsample_scale=scale,
            harmonic_num=nb_harmonics,
            sine_amp=nsf_alpha,
            add_noise_std=nsf_sigma,
            voiced_threshold=nsf_voiced_threshold,
            sinegen_type="1" if self.sampling_rate == 22050 else "2",
            causal=True,
        )
        self.upsample_rates = upsample_rates
        self.f0_upsamp = torch.nn.Upsample(scale_factor=scale)

        self.conv_pre = weight_norm(
            CausalConv1d(in_channels, base_channels, conv_pre_look_right + 1, 1, causal_type="right")
        )

        # Up
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    CausalConv1dUpsample(
                        base_channels // (2**i),
                        base_channels // (2 ** (i + 1)),
                        k,
                        u,
                    )
                )
            )

        # Down
        self.source_downs = nn.ModuleList()
        self.source_resblocks = nn.ModuleList()
        downsample_rates = [1] + upsample_rates[::-1][:-1]
        downsample_cum_rates = []
        cur = 1
        for r in downsample_rates:
            cur *= r
            downsample_cum_rates.append(cur)
        for i, (u, k, d) in enumerate(
            zip(downsample_cum_rates[::-1], source_resblock_kernel_sizes, source_resblock_dilation_sizes)
        ):
            if u == 1:
                self.source_downs.append(
                    CausalConv1d(istft_params["n_fft"] + 2, base_channels // (2 ** (i + 1)), 1, 1, causal_type="left")
                )
            else:
                self.source_downs.append(
                    CausalConv1dDownSample(istft_params["n_fft"] + 2, base_channels // (2 ** (i + 1)), u * 2, u)
                )

            self.source_resblocks.append(ResBlock(base_channels // (2 ** (i + 1)), k, d, causal=True))

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = base_channels // (2 ** (i + 1))
            for _, (k, d) in enumerate(zip(resblock_kernel_sizes, resblock_dilation_sizes)):
                self.resblocks.append(ResBlock(ch, k, d, causal=True))

        self.conv_post = weight_norm(CausalConv1d(ch, istft_params["n_fft"] + 2, 7, 1, causal_type="left"))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.register_buffer(
            "stft_window",
            torch.hann_window(istft_params["n_fft"], periodic=True, dtype=torch.float32),
            persistent=False,
        )
        self.conv_pre_look_right = conv_pre_look_right
        self.f0_predictor = f0_predictor

    def enable_decode_graphs(self) -> None:
        """Opt into exact-shape CUDA replay after frozen weights are loaded."""
        from .hift_graph import HiFTDecodeGraphs

        self.enable_cached_istft()
        self._decode_graphs = HiFTDecodeGraphs(self._decode_eager)

    def decode(self, x: torch.Tensor, s: torch.Tensor = torch.zeros(1, 1, 0), finalize: bool = True) -> torch.Tensor:
        runner = getattr(self, "_decode_graphs", None)
        if runner is not None:
            return runner.run(x, s, finalize)
        return self._decode_eager(x, s, finalize=finalize)

    def _decode_eager(self, x: torch.Tensor, s: torch.Tensor, finalize: bool = True) -> torch.Tensor:
        s_stft_real, s_stft_imag = self._stft(s.squeeze(1))
        if finalize is True:
            x = self.conv_pre(x)
        else:
            x = self.conv_pre(x[:, :, : -self.conv_pre_look_right], x[:, :, -self.conv_pre_look_right :])
            s_stft_real = s_stft_real[:, :, : -int(math.prod(self.upsample_rates) * self.conv_pre_look_right)]
            s_stft_imag = s_stft_imag[:, :, : -int(math.prod(self.upsample_rates) * self.conv_pre_look_right)]
        s_stft = torch.cat([s_stft_real, s_stft_imag], dim=1)

        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = self.ups[i](x)

            if i == self.num_upsamples - 1:
                x = self.reflection_pad(x)

            # fusion
            si = self.source_downs[i](s_stft)
            si = self.source_resblocks[i](si)
            x = x + si

            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        magnitude = torch.exp(x[:, : self.istft_params["n_fft"] // 2 + 1, :])
        phase = torch.sin(x[:, self.istft_params["n_fft"] // 2 + 1 :, :])  # actually, sin is redundancy

        x = self._istft(magnitude, phase)
        if finalize is False:
            x = x[:, : -int(math.prod(self.upsample_rates) * self.istft_params["hop_len"])]
        x = torch.clamp(x, -self.audio_limit, self.audio_limit)
        return x

    @torch.inference_mode()
    def inference(
        self,
        speech_feat: torch.Tensor,
        finalize: bool = True,
        phase_acc: torch.Tensor | None = None,
        uv_offset: int = 0,
        next_overlap: int = 0,
        trim: int = 0,
        f0_margin: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        # mel->f0
        # By default keep f0_predictor on the same device as speech_feat (GPU) in FP32
        # with TF32 disabled to prevent causal drift while avoiding CPU syncs and transfers.
        # COSYVOICE3_F0_ON_CPU=1 forces CPU reference execution.
        f0_on_cpu = os.getenv("COSYVOICE3_F0_ON_CPU", "0") == "1"
        if speech_feat.device.type == "cuda" and not f0_on_cpu:
            p = next(self.f0_predictor.parameters(), None)
            if p is not None and p.device != speech_feat.device:
                self.f0_predictor.to(device=speech_feat.device, dtype=torch.float32)
            orig_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
            orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                f0 = self.f0_predictor(speech_feat.float(), finalize=finalize).to(dtype=speech_feat.dtype)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
                torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
        else:
            p = next(self.f0_predictor.parameters(), None)
            if p is not None and p.device.type != "cpu":
                self.f0_predictor.to("cpu")
            f0 = self.f0_predictor(speech_feat.cpu().float(), finalize=finalize).to(speech_feat)

        if f0_margin > 0:
            f0 = f0[:, f0_margin:]
            speech_feat = speech_feat[:, :, f0_margin:]
        # f0->source
        s = self.f0_upsamp(f0[:, None]).transpose(1, 2)  # bs,n,t
        s, _, _, new_phase_acc = self.m_source(
            s, phase_acc=phase_acc, uv_offset=uv_offset, next_overlap=next_overlap, trim=trim
        )
        s = s.transpose(1, 2)
        if finalize is True:
            generated_speech = self.decode(x=speech_feat, s=s, finalize=finalize)
        else:
            generated_speech = self.decode(
                x=speech_feat[:, :, : -self.f0_predictor.condnet[0].causal_padding], s=s, finalize=finalize
            )
        return generated_speech, s, new_phase_acc


class CausalConv1dUpsample(torch.nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            1,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        assert dilation == 1
        self.causal_padding = kernel_size - 1
        self.upsample = torch.nn.Upsample(scale_factor=stride, mode="nearest")

    def forward(self, x: torch.Tensor, cache: torch.Tensor = torch.zeros(0, 0, 0)) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.upsample(x)
        input_timestep = x.shape[2]
        if cache.size(2) == 0:
            x = F.pad(x, (self.causal_padding, 0), value=0.0)
        else:
            assert cache.size(2) == self.causal_padding
            x = torch.concat([cache, x], dim=2)
        x = super().forward(x)
        assert input_timestep == x.shape[2]
        return x


class CausalConv1dDownSample(torch.nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        assert stride != 1 and dilation == 1
        assert kernel_size % stride == 0
        self.causal_padding = stride - 1

    def forward(self, x: torch.Tensor, cache: torch.Tensor = torch.zeros(0, 0, 0)) -> tuple[torch.Tensor, torch.Tensor]:
        if cache.size(2) == 0:
            x = F.pad(x, (self.causal_padding, 0), value=0.0)
        else:
            assert cache.size(2) == self.causal_padding
            x = torch.concat([cache, x], dim=2)
        x = super().forward(x)
        return x


# NOTE(Xiang Lyu) causal conv module used in convolution-based vocoder
class CausalConv1d(torch.nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        causal_type: str = "left",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        assert stride == 1
        self.causal_padding = int((kernel_size * dilation - dilation) / 2) * 2 + (kernel_size + 1) % 2
        assert causal_type in ["left", "right"]
        self.causal_type = causal_type

    def forward(self, x: torch.Tensor, cache: torch.Tensor | None = None) -> torch.Tensor:
        input_timestep = x.shape[2]
        if cache is None or cache.size(2) == 0:
            cache = x.new_zeros(x.shape[0], x.shape[1], self.causal_padding)
        assert cache.size(2) == self.causal_padding
        if self.causal_type == "left":
            x = torch.concat([cache, x], dim=2)
        else:
            x = torch.concat([x, cache], dim=2)
        x = super().forward(x)
        assert x.shape[2] == input_timestep
        return x


class CausalConvRNNF0Predictor(nn.Module):
    def __init__(self, num_class: int = 1, in_channels: int = 80, cond_channels: int = 512):
        super().__init__()

        self.num_class = num_class
        self.condnet = nn.Sequential(
            weight_norm(CausalConv1d(in_channels, cond_channels, kernel_size=4, causal_type="right")),
            nn.ELU(),
            weight_norm(CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")),
            nn.ELU(),
            weight_norm(CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")),
            nn.ELU(),
            weight_norm(CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")),
            nn.ELU(),
            weight_norm(CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")),
            nn.ELU(),
        )
        self.classifier = nn.Linear(in_features=cond_channels, out_features=self.num_class)
        self.left_context_frames = sum(
            layer.causal_padding
            for layer in self.condnet
            if isinstance(layer, CausalConv1d) and layer.causal_type == "left"
        )

    def remove_weight_norm(self) -> int:
        """Fold the five F0 convolutions after loading on the execution device.

        Repeated calls are no-ops. Load original checkpoints into a fresh
        predictor, before folding changes the state-dict keys.
        """
        return sum(_fold_weight_norm(layer) for layer in self.condnet)

    def forward(self, x: torch.Tensor, finalize: bool = True) -> torch.Tensor:
        if finalize is True:
            x = self.condnet[0](x)
        else:
            x = self.condnet[0](x[:, :, : -self.condnet[0].causal_padding], x[:, :, -self.condnet[0].causal_padding :])
        for i in range(1, len(self.condnet)):
            x = self.condnet[i](x)
        x = x.transpose(1, 2)
        return torch.abs(self.classifier(x).squeeze(-1))
