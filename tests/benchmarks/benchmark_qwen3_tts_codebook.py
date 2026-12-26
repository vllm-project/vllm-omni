# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare Qwen3-TTS RVQ graph replay with and without precomputed tables."""

import argparse
import statistics
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from vllm_omni.model_executor.models.qwen3_tts.first_frame_decoder import Qwen3TTSFirstFrameDecoder


@torch.inference_mode()
def benchmark(model: Path, codes: torch.Tensor) -> None:
    codec = Qwen3TTSFirstFrameDecoder(str(model))
    state = load_file(model / "speech_tokenizer/model.safetensors")
    codec.load_state_dict({k: v for k, v in state.items() if k.startswith("decoder.")}, strict=True)
    decoder = codec.decoder.to(device="cuda", dtype=torch.bfloat16)
    codes = codes.to(device="cuda", dtype=torch.long)
    expected = decoder.quantizer.decode(codes)

    for cached in (False, True):
        if cached:
            decoder.precompute_codebook_embeddings()
        for _ in range(3):
            decoder.quantizer.decode(codes)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = decoder.quantizer.decode(codes)
        for _ in range(20):
            graph.replay()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        events = [torch.Event(enable_timing=True) for _ in range(101)]
        events[0].record()
        for event in events[1:]:
            graph.replay()
            event.record()
        events[-1].synchronize()
        times = [a.elapsed_time(b) for a, b in pairwise(events)]
        print(f"{cached=} median={statistics.median(times):.4f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local Qwen3-TTS checkpoint directory")
    parser.add_argument("codes", type=Path, help="Codec IDs in a [batch, quantizers, frames] NumPy file")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args.model, torch.from_numpy(np.load(args.codes, allow_pickle=False)))
