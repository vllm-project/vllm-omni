# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare one MiniCPM-o 5.5 stage at a time. Run as a module from the repository root."""

import argparse
import asyncio
import gc
import json
import time
from pathlib import Path

import torch
import yaml

DEPLOY = Path(__file__).resolve().parents[2] / "vllm_omni/deploy"


def profile(stage: int, graph: bool) -> dict:
    name = "minicpmo_5_5_audio_kstep.yaml" if stage == 1 else "minicpmo_5_5_audio.yaml"
    return {"base_config": str(DEPLOY / name), "stages": [{"stage_id": stage, "enforce_eager": not graph}]}


def draft_run(stage, graph, iterations):
    from benchmarks.minicpmo_5_5.draft import DraftModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gc.collect()
    model = DraftModel(stage, graph, device)
    model.run()
    if model.counter:
        model.counter.graph_replays = model.counter.eager_fallbacks = 0
    if device == "cuda":
        torch.accelerator.reset_peak_memory_stats()
    timings = []
    for _ in range(iterations):
        start = time.perf_counter()
        positions, calls, audio, tail, codes = model.run()
        timings.append(1000 * (time.perf_counter() - start))
    peak = {"0": torch.accelerator.max_memory_allocated() / 2**20} if device == "cuda" else {}
    counts = (model.counter.graph_replays, model.counter.eager_fallbacks) if model.counter else (0, 0)
    return timings, peak, (*counts, None), (positions, calls, audio, tail, codes)


def compare(result, baseline):
    positions, calls, audio, tail, codes = result
    if not positions or not tail or not audio.numel() or not torch.isfinite(audio).all():
        raise ValueError("Missing Canvas positions, final chunk or finite audio")
    row = dict(
        canvas_positions_match=None,
        tool_calls_match=None,
        audio_last_chunk_max_abs_diff=None,
        audio_max_abs_diff=None,
        audio_samples=audio.numel(),
        last_chunk_samples=tail,
    )
    if baseline is not None:
        ref_positions, ref_calls, ref_audio, ref_tail, ref_codes = baseline
        row.update(
            canvas_positions_match=positions == ref_positions,
            tool_calls_match=calls == ref_calls if calls or ref_calls else None,
            audio_length_match=audio.shape == ref_audio.shape and tail == ref_tail,
        )
        if codes is not None:
            row["codec_tokens_match"] = torch.equal(codes, ref_codes)
        if row["audio_length_match"]:
            diff = (audio - ref_audio).abs()
            row["audio_last_chunk_max_abs_diff"] = diff[-tail:].max().item()
            row["audio_max_abs_diff"] = diff.max().item()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--draft-model", action="store_true")
    model.add_argument("--model")
    parser.add_argument("--stage", choices=("0", "1", "2", "all"), default="all")
    parser.add_argument("--mode", choices=("eager", "graph", "compare"), default="compare")
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.model and (not torch.cuda.is_available() or torch.accelerator.device_count() < 2):
        parser.error("the BF16 speech profile needs two CUDA GPUs")
    stages = range(3) if args.stage == "all" else [int(args.stage)]
    modes = ["eager", "graph"] if args.mode == "compare" else [args.mode]
    rows = []
    for stage in stages:
        baseline = None
        for mode in modes:
            graph = mode == "graph"
            if args.draft_model:
                timings, peak, counts, result = draft_run(stage, graph, args.iterations)
            else:
                from benchmarks.minicpmo_5_5.checkpoint import checkpoint_run

                config = yaml.safe_dump(profile(stage, graph))
                timings, peak, counts, result = asyncio.run(checkpoint_run(args.model, config, stage, args.iterations))
            p50, p95 = torch.tensor(timings).quantile(torch.tensor([0.5, 0.95])).tolist()
            rows.append(
                dict(
                    stage=stage,
                    mode=mode,
                    actual_replay_count=counts[0],
                    eager_fallback_count=counts[1],
                    encoder_replay_count=counts[2],
                    warm_p50_ms=p50,
                    warm_p95_ms=p95,
                    peak_vram_mb_per_gpu=peak,
                    **compare(result, baseline),
                )
            )
            baseline = result
    print(
        json.dumps(
            dict(
                model=args.model or "draft",
                torch=torch.__version__,
                cuda=torch.version.cuda,
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                latency_unit="draft sequence" if args.draft_model else "duplex unit",
                warmup=1,
                iterations=args.iterations,
                results=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
