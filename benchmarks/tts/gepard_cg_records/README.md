# Raw records for the Gepard FULL-decode CUDA graph claims (PR #12727)

Benchmark records backing the performance and quality numbers in the PR
description. Hardware: 1x NVIDIA RTX 5090 (32GB), vLLM 0.35.0, model
`nineninesix/gepard-1.0`, seed-tts-text smoke dataset (30 prompts, en,
2 warmups, max_concurrency 4 unless noted).

## Contents

- `bench_{eager,graph}_r{1..3}_{c1,c4,c16}.json` — per-round `vllm bench serve`
  result JSONs. 3 rounds x 2 arms (enforce_eager off/on) x 3 concurrency levels.
  Throughput/latency medians in the PR description are the medians of these.
- `driver_{eager,graph}_r{1..3}.log` — the driver-side output of each round.
- `wer_items_{eager,graph}.json` — per-sample ASR/WER output (`vllm bench serve
  --seed-tts-wer-eval --seed-tts-wer-save-items`), 30 items per arm with
  utterance_id, reference, ASR hypothesis and WER. failed=0 on both arms.
- `wer_aggregate_{eager,graph}.json` — aggregate WER runs (`bench_tts.py`).
- `parity_wavs/{eager,graph}_wav_{0..2}.wav` — generated audio for the text
  parity check (eager vs graph, same prompts).
- `capture_events.log` — CUDA graph capture lines from every graph-arm server
  log: all three FULL buckets are captured during engine init
  (`Capturing CUDA graphs (FULL): 3/3`), with zero capture events after
  startup in every serving run (no runtime bucket growth/regeneration).

## Reproduction commands

Bench matrix (graph arm; eager arm uses the same yaml with
`enforce_eager: true`), via the bundled wrapper:

    vllm-omni serve nineninesix/gepard-1.0 --omni --trust-remote-code \
      --deploy-config <arm>.yaml
    python benchmarks/tts/bench_tts.py --model nineninesix/gepard-1.0 \
      --task default_voice --locale en --concurrency 1 4 16 --num-prompts 30 \
      --dataset-path benchmarks/build_dataset/seed_tts_smoke \
      --host 127.0.0.1 --port <port> --output-dir <out>

Per-sample WER (direct CLI, wrapper does not pass the save-items flag through):

    vllm bench serve --omni --backend openai-audio-speech \
      --endpoint /v1/audio/speech --dataset-name seed-tts-text \
      --num-prompts 30 --num-warmups 2 \
      --percentile-metrics ttft,e2el,audio_rtf,audio_ttfp,audio_duration,audio_underrun \
      --metric-percentiles 50,99 --dataset-path benchmarks/build_dataset/seed_tts_smoke \
      --seed-tts-locale en --extra-body '{"voice":"default"}' --trust-remote-code \
      --max-concurrency 4 --request-rate inf \
      --seed-tts-wer-eval --seed-tts-wer-save-items --save-result \
      --result-dir <out>
