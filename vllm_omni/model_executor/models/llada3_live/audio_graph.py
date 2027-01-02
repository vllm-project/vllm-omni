# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA graphs for the streaming audio encoder."""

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
