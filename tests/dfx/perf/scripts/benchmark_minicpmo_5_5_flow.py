# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare eager and replayed 25-frame causal Flow chunks using the checkpoint's English reference."""

import argparse
import time
from pathlib import Path
from statistics import median

import torch
import torch_npu  # noqa: F401

from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import CausalVocoder
from vllm_omni.platforms.npu.models.minicpmo_4_5_code2wav import prepare_code2wav_graph_runtime
from vllm_omni.platforms.npu.models.minicpmo_5_5_code2wav import enable_causal_flow_graphs


@torch.inference_mode()
def benchmark(model_path: Path, flow_fp16: bool) -> None:
    torch.npu.set_device(0)
    torch.manual_seed(42)
    prepare_code2wav_graph_runtime()
    assets = model_path / "assets"
    decoder = CausalVocoder(assets / "token2wav_causal_vocoder", flow_fp16=flow_fp16).decoder
    prompt = str(assets / "ref_audio_en.wav")
    decoder.set_stream_cache(prompt)
    initial = {name: value.clone() for name, value in decoder.stream_cache.items()}
    speaker = decoder.cache[prompt][2]
    codes = torch.randint(0, 4096, (8, 28), device=decoder.device, dtype=torch.int32)

    def step(tokens):
        torch.npu.synchronize()
        start = time.perf_counter()
        with torch.autocast("npu", dtype=torch.float16, enabled=flow_fp16):
            mel, history = decoder.flow.inference_chunk(
                token=tokens, spk=speaker, cache=initial.copy(), last_chunk=False, n_timesteps=decoder.n_timesteps
            )
        torch.npu.synchronize()
        return (time.perf_counter() - start) * 1000, (mel, history)

    reference: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
    for replay in (False, True):
        torch.npu.reset_peak_memory_stats()
        if replay:
            runner = enable_causal_flow_graphs(decoder, 1)
        warmup_ms = step(codes[:1])[0]
        timings = []
        for i, tokens in enumerate(codes.split(1)):
            elapsed, (mel, history) = step(tokens)
            timings.append(elapsed)
            result = (mel.cpu(), {name: value.cpu() for name, value in history.items()})
            del mel, history
            if replay:
                torch.testing.assert_close(result, reference[i], rtol=0, atol=0)
            else:
                reference.append(result)
        print("fp16", flow_fp16, "replay", replay, "warmup_ms", warmup_ms, "samples_ms", timings)
        print("median_ms", median(timings), "peak_bytes", torch.npu.max_memory_allocated())
        if replay:
            print("graph", runner.stats)
            assert runner.stats["hits"] == len(timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--flow-fp16", action="store_true")
    args = parser.parse_args()
    benchmark(args.model_path, args.flow_fp16)
