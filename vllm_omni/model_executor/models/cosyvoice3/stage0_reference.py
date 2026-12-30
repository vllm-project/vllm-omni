# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Packed reference encoders for short 24 kHz CosyVoice3 prompts.

One talker stream owns the static buffers. Copy the outputs before replaying
the same graph for another group. Only the conditioning sent to Flow needs
to return to the host.
"""

from itertools import product

import numpy as np
import torch
from s3tokenizer.utils import _mel_filters
from scipy.signal import firwin
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.cosyvoice3.utils import _get_mel_basis
from vllm_omni.model_executor.models.ming3_tts.batched_campplus import BatchedCampplus


@triton.jit
def _frames(
    samples, meta, window, output, width: tl.constexpr, hop: tl.constexpr, pad: tl.constexpr, block: tl.constexpr
):
    # Extract Hann-windowed STFT frames with reflection padding at each packed clip boundary.
    f = tl.program_id(0)
    start = tl.load(meta + 3 * f)
    length = tl.load(meta + 3 * f + 1)
    frame = tl.load(meta + 3 * f + 2)
    k = tl.arange(0, block)
    t = tl.abs(frame * hop + k - pad)
    t = tl.where(t < length, t, 2 * length - 2 - t)
    a = tl.load(samples + start + t, k < width, 0.0)
    w = tl.load(window + k, k < width, 0.0)
    tl.store(output + f * width + k, a * w, k < width)


@triton.jit
def _resample_24k_to_16k(samples, offsets, out, coeffs):
    # Resample each packed clip from 24 kHz to 16 kHz using a polyphase FIR filter.
    i = tl.program_id(1)
    t = tl.program_id(0) * 256 + tl.arange(0, 256)
    start = tl.load(offsets + i * 3)
    n = tl.load(offsets + i * 3 + 1)
    dst = tl.load(offsets + i * 3 + 2)
    v = tl.full((256,), 0.0, tl.float32)
    for j in tl.static_range(31):
        k = (3 * t) // 2 - 15 + j
        a = tl.load(samples + start + k, (k >= 0) & (k < n), 0.0)
        h = 30 + 3 * t - 2 * k
        v += a * tl.load(coeffs + h, h <= 60, 0.0)
    tl.store(out + dst + t, v, t < ((n * 2 + 2) // 3))


def _resample_filter() -> torch.Tensor:
    return torch.from_numpy((2 * firwin(61, 1 / 3, window=("kaiser", 5.0))).astype("float32"))


def _upload(x):
    return torch.as_tensor(x, dtype=torch.int32).pin_memory().cuda(non_blocking=True)


def _packed_mel(x, sizes, n, h, p, win, bank):
    counts = [k // h for k in sizes]
    total = sum(counts)
    meta = np.empty((total, 3), np.int32)
    a = b = 0
    for size, c in zip(sizes, counts, strict=True):
        meta[a : a + c, 0] = b
        meta[a : a + c, 1] = size
        meta[a : a + c, 2] = np.arange(c)
        a += c
        b += size
    frames = torch.empty((total, n), device=x.device, dtype=torch.float32)
    _frames[(total,)](x, _upload(meta), win, frames, n, h, p, triton.next_power_of_2(n))
    z = torch.fft.rfft(frames)
    if n == 400:
        y = (z.abs().square() @ bank).clamp_min_(1e-10).log10_()
        return [((torch.maximum(t, t.amax() - 8) + 4) * 0.25).T for t in y.split(counts)]
    y = (torch.view_as_real(z).square().sum(-1).add_(1.0e-9).sqrt_() @ bank).clamp_min_(1.0e-5).log_()
    return y, counts


class ReferenceEncoder:
    def __init__(self, model, campplus_path: str, *, max_num_seqs: int):
        self.s3 = model
        self.device = torch.device("cuda", torch.accelerator.current_device_index())
        self.s3.encoder.freqs_cis = self.s3.encoder.freqs_cis.to(self.device)
        self.filter = _resample_filter().cuda()
        self.log_window = torch.hann_window(400, dtype=torch.float32).cuda()
        self.speech_window = torch.hann_window(1920, dtype=torch.float32).cuda()
        self.log_bank = _mel_filters(self.device, 128).T.contiguous()
        self.speech_bank = _get_mel_basis(24000, 1920, 80, 0, None, "cpu").cuda().T.contiguous()
        self.batch_buckets = tuple(1 << i for i in range((max_num_seqs - 1).bit_length())) + (max_num_seqs,)
        self.frame_buckets = (256, 512, 1024)
        self.camp = BatchedCampplus.from_onnx(campplus_path, self.device)
        self.camp.frame_buckets = self.frame_buckets
        self.camp.capture_graphs()
        self.graphs = {}
        pool = torch.cuda.graph_pool_handle()
        for b, frames in product(reversed(self.batch_buckets), reversed(self.frame_buckets)):
            x = torch.zeros((b, 128, frames), device=self.device, dtype=torch.float32)
            n = torch.full((b,), frames, device=self.device, dtype=torch.int32)

            def forward(x=x, n=n):
                v, z = self.s3.encoder(x, n)
                return self.s3.quantizer.encode(v), z

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                codes, lens = forward()
            self.graphs[b, frames] = (x, n, codes, lens, graph)

    @torch.inference_mode()
    def run(self, wavs: list[torch.Tensor]):
        lengths = [wave.numel() // 960 for wave in wavs]
        sizes = [t.numel() for t in wavs]
        sizes_16k = [(2 * n + 2) // 3 for n in sizes]

        x = torch.cat(wavs).float().pin_memory().cuda(non_blocking=True)
        waves = x.split(sizes)
        offsets = []
        a = b = 0
        for n, k in zip(sizes, sizes_16k, strict=True):
            offsets.append([a, n, b])
            a += n
            b += k
        resampled = torch.empty(b, device=x.device, dtype=torch.float32)
        _resample_24k_to_16k[(triton.cdiv(max(sizes_16k), 256), len(sizes))](
            x, _upload(offsets), resampled, self.filter
        )
        mels = _packed_mel(resampled, sizes_16k, 400, 160, 200, self.log_window, self.log_bank)
        tokens = []
        max_batch = self.batch_buckets[-1]
        for i in range(0, len(sizes), max_batch):
            part = mels[i : i + max_batch]
            frame_counts = [m.shape[1] for m in part]
            longest = max(frame_counts)
            sz = next(k for k in self.batch_buckets if k >= len(part))
            frames = next(k for k in self.frame_buckets if k >= longest)
            inp, n, codes, lens, graph = self.graphs[sz, frames]
            inp.zero_()
            n.copy_(_upload(frame_counts + [frames] * (sz - len(part))))
            for row, m in enumerate(part):
                inp[row, :, : m.shape[1]].copy_(m)
            graph.replay()
            owned = codes[: len(part)].clone()
            tokens.extend(
                [t[:length].to(torch.int32) for t, length in zip(owned, lengths[i : i + max_batch], strict=True)]
            )
        feats, counts = _packed_mel(x, sizes, 1920, 480, 720, self.speech_window, self.speech_bank)
        embeddings = torch.stack(self.camp.embed([(t, 24000) for t in waves]))
        speakers = embeddings.cpu()
        features = feats.cpu().split(counts)
        return tokens, [f[: 2 * length] for f, length in zip(features, lengths, strict=True)], list(speakers)
