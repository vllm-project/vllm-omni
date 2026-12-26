#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone accuracy evaluation for Seed-TTS models.

Generates TTS outputs from prompts, evaluates speech quality using WER/SIM/UTMOS,
and produces a summary report. Works with any Seed-TTS compatible model.

Workflow:
1. Generate TTS outputs for test prompts via vLLM API
2. Evaluate speech quality (WER via Whisper/Paraformer, SIM via WavLM, UTMOS)
3. Summarize results with per-prompt and aggregate metrics

Usage:
    # Generate and evaluate
    python benchmarks/accuracy/text_to_speech/seed_tts_bench.py \\
        --model Qwen/Qwen3-TTS \\
        --dataset-path ./seed-tts-eval \\
        --locale en \\
        --output-dir ./tts_accuracy_results

    # With different device
    python benchmarks/accuracy/text_to_speech/seed_tts_bench.py \\
        --model Qwen/Qwen3-TTS \\
        --locale zh \\
        --eval-device cuda:1 \\
        --output-dir ./tts_results_zh

Prerequisites:
- vLLM server running with Seed-TTS model
- vllm-omni[dev] installed for WER/SIM/UTMOS evaluation
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp

from vllm_omni.benchmarks.data_modules.seed_tts_dataset import (
    SeedTTSDataset,
    SeedTTSSampleRequest,
)

# Import from seed_tts_eval for reusable logic
from vllm_omni.benchmarks.data_modules.seed_tts_eval import (
    compute_seed_tts_wer_metrics,
    pcm_s16le_mono_to_wav_bytes,
    print_seed_tts_wer_summary,
)
from vllm_omni.benchmarks.patch.patch import _pcm_s16le_to_seed_tts_wer_bytes


@dataclass
class TTSBenchOutput:
    """One generation result in the shape ``compute_seed_tts_wer_metrics`` expects."""

    success: bool
    error: str = ""
    tts_output_pcm_bytes: bytes | None = None


def _utc_timestamp() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%SZ")


def _ensure_output_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


async def generate_tts_outputs(
    model_id: str,
    requests: list[SeedTTSSampleRequest],
    base_url: str = "http://localhost:8000",
) -> list[TTSBenchOutput]:
    """Generate TTS outputs for dataset requests via vLLM API.

    Args:
        model_id: Model identifier
        requests: Typed dataset requests to synthesize
        base_url: vLLM server base URL

    Returns:
        One :class:`TTSBenchOutput` per request, aligned by index with
        *requests* — the shape ``compute_seed_tts_wer_metrics`` expects.
    """
    endpoint = f"{base_url}/v1/audio/speech"

    async with aiohttp.ClientSession() as session:
        results: list[TTSBenchOutput] = []
        for request in requests:
            try:
                payload = {
                    "model": model_id,
                    "input": request.prompt,
                    "voice": "default",
                    "response_format": "pcm",
                }
                # Voice-cloning conditioning (ref_audio, ref_text, task_type,
                # ...) rides the same body keys the inline --wer-eval path
                # merges via extra_body.
                if request.seed_tts_speech_extra:
                    payload.update(request.seed_tts_speech_extra)

                async with session.post(endpoint, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as resp:
                    if resp.status != 200:
                        results.append(TTSBenchOutput(success=False, error=f"HTTP {resp.status}"))
                        continue

                    audio_bytes = await resp.read()
                    # Raw PCM carries no header; the server states the
                    # model-native format. Normalize to the 24 kHz mono the
                    # evaluator assumes (same helper the inline path uses).
                    sample_rate = int(resp.headers.get("X-Audio-Sample-Rate", 24000))
                    channels = int(resp.headers.get("X-Audio-Channels", 1))
                    pcm = _pcm_s16le_to_seed_tts_wer_bytes(audio_bytes, sample_rate, channels)
                    results.append(TTSBenchOutput(success=True, tts_output_pcm_bytes=pcm))
            except Exception as e:
                results.append(TTSBenchOutput(success=False, error=str(e)))

    return results


def save_generated_audio(
    requests: list[SeedTTSSampleRequest],
    outputs: list[TTSBenchOutput],
    output_dir: Path,
) -> None:
    """Save generated audio files to disk.

    Args:
        requests: Typed dataset requests (for stable file names)
        outputs: Outputs from generate_tts_outputs()
        output_dir: Directory to save audio files
    """
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    for request, output in zip(requests, outputs, strict=True):
        if not output.success or not output.tts_output_pcm_bytes:
            continue
        utterance_id = request.seed_tts_utterance_id or request.request_id or "prompt"
        audio_path = audio_dir / f"{utterance_id}.wav"
        wav_bytes = pcm_s16le_mono_to_wav_bytes(output.tts_output_pcm_bytes)
        audio_path.write_bytes(wav_bytes)


def evaluate_generated_audio(
    requests: list[SeedTTSSampleRequest],
    outputs: list[TTSBenchOutput],
) -> dict[str, Any] | None:
    """Evaluate generated audio using WER/SIM/UTMOS.

    Args:
        requests: Typed dataset requests sampled from the dataset
        outputs: Outputs from generate_tts_outputs()

    Returns:
        Metrics dict from ``compute_seed_tts_wer_metrics`` — the same
        evaluator the inline ``--wer-eval`` path uses — or ``None`` when
        the evaluator rejects the input shape.
    """
    return compute_seed_tts_wer_metrics(requests, outputs, include_per_item=True)


def summarize_results(
    metrics: dict[str, Any] | None,
    output_dir: Path,
) -> dict[str, Any]:
    """Summarize evaluation results.

    Args:
        metrics: Dict from evaluate_generated_audio() (may be ``None`` when
            the evaluator could not run)
        output_dir: Directory to save summary

    Returns:
        Summary statistics
    """
    if metrics is None:
        return {
            "timestamp": _utc_timestamp(),
            "error": "evaluation produced no metrics (input shape rejected)",
        }

    summary = {
        "timestamp": _utc_timestamp(),
        "num_evaluated": metrics.get("seed_tts_content_evaluated", 0),
        "num_failed": metrics.get("seed_tts_request_failed", 0),
    }

    # Extract aggregate metrics
    if metrics.get("seed_tts_content_error_mean") is not None:
        summary["mean_wer"] = metrics["seed_tts_content_error_mean"]
        summary["mean_sim"] = metrics.get("seed_tts_sim_mean")
        summary["mean_utmos"] = metrics.get("seed_tts_utmos_mean")

    # Save full metrics
    metrics_path = output_dir / f"metrics_{_utc_timestamp()}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    summary["metrics_file"] = str(metrics_path)

    return summary


async def main() -> None:
    parser = argparse.ArgumentParser(description="TTS accuracy evaluation")
    parser.add_argument("--model", required=True, help="Model ID (e.g., Qwen/Qwen3-TTS)")
    parser.add_argument("--host", default="localhost", help="vLLM server host")
    parser.add_argument("--port", type=int, default=8000, help="vLLM server port")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to Seed-TTS dataset root (default: from env or download)",
    )
    parser.add_argument("--locale", choices=["en", "zh"], default="en", help="Language locale")
    parser.add_argument("--num-prompts", type=int, default=None, help="Max prompts to evaluate")
    parser.add_argument("--output-dir", type=Path, default="./tts_accuracy_results")
    parser.add_argument(
        "--eval-device",
        type=str,
        default=None,
        help="Device for WER/SIM/UTMOS evaluation (e.g. cuda:0, cpu)",
    )

    args = parser.parse_args()

    output_dir = _ensure_output_dir(args.output_dir)
    base_url = f"http://{args.host}:{args.port}"

    # Set evaluation device if specified
    if args.eval_device:
        os.environ["SEED_TTS_EVAL_DEVICE"] = args.eval_device

    print("Generating TTS outputs...")
    print(f"  Model: {args.model}")
    print(f"  Server: {base_url}")
    print(f"  Locale: {args.locale}")
    print(f"  Output: {output_dir}")

    # Load typed requests from the dataset and carry them through generation
    try:
        from vllm_omni.benchmarks.data_modules.seed_tts_dataset import resolve_seed_tts_root

        dataset_root = resolve_seed_tts_root(None, explicit_root=args.dataset_path, locale=args.locale)
        dataset = SeedTTSDataset(
            dataset_path=str(dataset_root),
            locale=args.locale,
        )
        # The sampler derives prompt lengths from the served model's tokenizer.
        requests = list(dataset.sample(args.model, num_requests=args.num_prompts or 10))
    except Exception as e:
        print(f"  Warning: Could not load real Seed-TTS dataset: {e}")
        print("  Using standalone prompts instead")
        count = args.num_prompts or 10
        prompts = [
            "Hello, this is a test sentence.",
            "The quick brown fox jumps over the lazy dog.",
            "Please tell me a story about a magical forest.",
        ] * (count // 3 + 1)
        requests = [
            SeedTTSSampleRequest(
                prompt=prompt,
                prompt_len=0,
                expected_output_len=0,
                seed_tts_utterance_id=f"standalone-{i:03d}",
                seed_tts_locale=args.locale,
            )
            for i, prompt in enumerate(prompts[:count])
        ]

    print(f"  Prompts: {len(requests)}")

    # Generate outputs
    outputs = await generate_tts_outputs(args.model, requests, base_url)
    succeeded = sum(1 for out in outputs if out.success)
    print(f"  Generated: {succeeded}, Failed: {len(outputs) - succeeded}")

    # Save to disk
    save_generated_audio(requests, outputs, output_dir)
    print(f"  Saved audio to {output_dir / 'audio'}")

    # Evaluate
    print("Evaluating with WER/SIM/UTMOS...")
    metrics = evaluate_generated_audio(requests, outputs)

    # Summarize
    summary = summarize_results(metrics, output_dir)

    # Print results
    print("\nResults:")
    if metrics is not None:
        print_seed_tts_wer_summary(metrics)
    else:
        print("  Warning: evaluation produced no metrics")

    # Save summary
    summary_path = output_dir / f"summary_{_utc_timestamp()}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
