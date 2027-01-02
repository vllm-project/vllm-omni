# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Causal Flow graph adapters and CUDA HiFT replay for Step-Audio2."""

from copy import copy, deepcopy

import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize

from ..minicpmo_4_5.code2wav.token2wav import _timestep_frequencies, _undecorate_dynamo
from .graphs import UnitGraphs


def _istft(magnitude: torch.Tensor, phase: torch.Tensor, window: torch.Tensor, hop: int) -> torch.Tensor:
    """Centered periodic Hann synthesis without torch.istft's device-to-host NOLA check."""
    n = window.numel()
    frames = magnitude.shape[-1]
    length = (frames - 1) * hop + n

    def overlap_add(x):
        return F.fold(x, (1, length), (1, n), stride=(1, hop))[:, 0, 0, n // 2 : length - n // 2]

    magnitude = magnitude.clamp_max(1e2)
    spectrum = torch.complex(magnitude * phase.cos(), magnitude * phase.sin())
    signal = torch.fft.irfft(spectrum, n=n, dim=1)
    envelope = overlap_add(window.square()[None, :, None].expand(1, n, frames))
    return overlap_add(signal * window[None, :, None]) / envelope


class _Flow:
    def __init__(self, flow, max_graphs: int = 192, *, limit: int | None = None):
        self.flow = flow
        if limit is not None:
            max_graphs = limit
        self.graphs = UnitGraphs("causal Flow", max_graphs)

    def install(self, decoder) -> None:
        """Prepare Step-Audio2 once and wrap only its streaming inference call."""
        _undecorate_dynamo(self.flow.encoder, "forward_chunk")
        embedder = self.flow.decoder.estimator.t_embedder
        freqs = _timestep_frequencies(embedder.frequency_embedding_size).to(decoder.device)

        def timestep_embedding(t, dim):
            phase = t[:, None] * freqs.to(t)[None]
            return torch.cat((phase.cos(), phase.sin()), -1)

        embedder.timestep_embedding = timestep_embedding
        decoder.flow = copy(self.flow)
        decoder.flow.inference_chunk = self.inference_chunk

    def _can_replay(self, inputs, last_chunk):
        return all(isinstance(x, torch.Tensor) and x.is_cuda for x in inputs)

    def _run(self, key, forward, inputs):
        return self.graphs.run(key, forward, *inputs)

    def inference_chunk(self, token, spk, cache, last_chunk=False, n_timesteps=10):
        names = tuple(cache)
        inputs = (token, spk, *cache.values())
        if not self._can_replay(inputs, last_chunk):
            return self.flow.inference_chunk(
                token=token, spk=spk, cache=cache, last_chunk=last_chunk, n_timesteps=n_timesteps
            )

        def forward(ids, speaker, *history):
            mel, updated = self.flow.inference_chunk(
                token=ids,
                spk=speaker,
                cache=dict(zip(names, history, strict=True)),
                last_chunk=last_chunk,
                n_timesteps=n_timesteps,
            )
            return mel, *(updated[name] for name in names)

        mel, *history = self._run((names, last_chunk, n_timesteps), forward, inputs)
        return mel, dict(zip(names, history, strict=True))


def _prepare_hift(hift, *, hift_fp16: bool):
    """Materialize the frozen waveform filters once, before graph capture."""
    for layer in hift.modules():
        if isinstance(layer, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)) and parametrize.is_parametrized(
            layer, "weight"
        ):
            parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
    model = deepcopy(hift) if hift_fp16 else copy(hift)
    model.stft_window = model.stft_window.to(model.conv_pre.weight.device)
    if not hift_fp16:
        return model

    for block in (
        model.conv_pre,
        model.ups,
        model.source_downs,
        model.source_resblocks,
        model.resblocks,
        model.conv_post,
    ):
        for layer in block.modules():
            if isinstance(layer, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
                layer.half()
    return model


def enable_causal_graphs(
    decoder,
    *,
    hift_fp16: bool = False,
    max_flow_graphs: int = 192,
    max_hift_graphs: int = 64,
) -> None:
    """Keep setup, history trimming, pitch/phase, silence gating and final flush in the native implementation."""
    model = _prepare_hift(decoder.hift, hift_fp16=hift_fp16)
    hop = model.istft_params["hop_len"]
    if (model.istft_params["n_fft"], hop) != (16, 4):
        raise ValueError("Expected MiniCPM-o 5.5 causal HiFT's 16-point transform and 4-sample hop")
    model._istft = lambda magnitude, phase: _istft(magnitude.float(), phase.float(), model.stft_window, hop)
    decode = model.decode
    graphs = UnitGraphs("causal HiFT", max_hift_graphs)

    def decode_chunk(x, s, finalize=True):
        def synthesize(mel, source):
            with torch.autocast(mel.device.type, dtype=torch.float16, enabled=hift_fp16, cache_enabled=False):
                return (decode(mel, source, finalize=finalize),)

        with torch.device(x.device):
            return graphs.run(finalize, synthesize, x, s)[0]

    model.decode = decode_chunk
    decoder.bounded_vocoder.model = model
    decoder.bounded_vocoder.block_frames = 50
    _Flow(decoder.flow, max_flow_graphs).install(decoder)
