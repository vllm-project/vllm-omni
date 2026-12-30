# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serial graph replays for the single-session BF16 parity worker."""

from types import SimpleNamespace

import torch

from vllm_omni.model_executor.models.common.encoder_graph import CUDAEncoderGraphRunner

from .audio import HISTORY


class AudioGraphs(CUDAEncoderGraphRunner):
    """Keep the exact left-context window. Padding it would change attention."""

    def __init__(self, encoder):
        super().__init__(encoder, encoder.conv1.weight.device, torch.float32)
        self.param_ptrs = tuple(p.data_ptr() for p in self.params)
        self.buckets = {}
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for size in range(1, HISTORY + 2):
                mel = torch.zeros((size, encoder.num_mel_bins, 40), dtype=self.dtype, device=self.device)
                encoder.encode(mel)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = encoder.encode(mel)
                self.buckets[size] = graph, mel, result
        torch.cuda.current_stream().wait_stream(stream)

    def run(self, mel):
        graph, buf, result = self.buckets[len(mel)]
        buf.copy_(mel)
        graph.replay()
        return result.clone()


class ThinkerGraph:
    """Single-token decode has fixed MLA width. Audio prefill has dynamic MLA.

    For prefill, capture the three KDA layers of each group together and
    run its fourth (MLA) layer eagerly at the exact committed context width.
    Graphs never write into the scheduler's pages during capture.
    """

    def __init__(self, kernels, tokens):
        weight = kernels.norm
        self.input = weight.new_zeros((tokens, weight.numel()))
        self.decode = tokens == 1
        self.cache = SimpleNamespace(
            conv=[weight.new_zeros((1, 3, 6144)) for _ in kernels.kda],
            state=[weight.new_zeros((1, 16, 128, 128), dtype=torch.float32) for _ in kernels.kda],
            slots=weight.new_zeros(1, dtype=torch.int32),
        )
        self.context = None
        if self.decode:
            self.cache.kv = weight.new_zeros((len(kernels.mla), kernels.decode_width, 576))
            pos = torch.zeros(1, device=weight.device, dtype=torch.long)
            self.context = kernels.context(pos, kernels.decode_width)
        self.parts = []
        stream = torch.cuda.Stream(device=weight.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            x, residual = self.input, None
            depth = len(kernels.layers)
            for start in range(0, depth, depth if self.decode else 4):
                stop = depth if self.decode else start + 3
                args = (x, residual, self.cache, self.context, start, stop)
                for _ in range(2):
                    kernels.block(*args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y, skip = kernels.block(*args)
                # Static inputs for the next graph are filled by the eager MLA.
                next_inputs = None
                if stop + 1 < depth:
                    x, residual = torch.zeros_like(y), torch.zeros_like(skip)
                    next_inputs = x, residual
                self.parts.append((graph, y, skip, stop, next_inputs))
        torch.cuda.current_stream().wait_stream(stream)

    def run(self, kernels, x, cache, context):
        self.input.copy_(x)
        for dst, src in zip(self.cache.conv + self.cache.state, cache.conv + cache.state, strict=True):
            dst.copy_(src)
        if self.decode:
            self.cache.kv.copy_(cache.kv)
            for dst, src in zip(self.context, context, strict=True):
                dst.copy_(src)
        for graph, y, skip, stop, next_inputs in self.parts:
            graph.replay()
            if self.decode:
                cache.kv.copy_(self.cache.kv)
                result = y
            else:
                result, residual = kernels.block(y, skip, cache, context, stop, stop + 1)
                if next_inputs:
                    next_inputs[0].copy_(result)
                    next_inputs[1].copy_(residual)
        for dst, src in zip(cache.conv + cache.state, self.cache.conv + self.cache.state, strict=True):
            dst.copy_(src)
        return result.clone()
