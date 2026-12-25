# TTS Universal Benchmark

A model-agnostic serving benchmark for TTS models in vllm-omni. One CLI
(`bench_tts.py`) + one YAML registry (`model_configs.yaml`) drive perf and
quality runs for every registered checkpoint: **Qwen3-TTS** (Base / CustomVoice / VoiceDesign),
**VoxCPM2** and **Chatterbox Original** today, more to come.

The same three task types — `voice_clone`, `default_voice`, `voice_design` —
are wired into both the manual CLI and the DFX nightly CI matrix
(`tests/dfx/perf/tests/test_tts.json`).

## Quick start

### Chatterbox concurrency and conditioning checks

Chatterbox Original is registered in `model_configs.yaml`, so its
HTTP load, latency and streaming-continuity measurements come from the shared
`bench_tts.py` driver below (`audio_ttfp`, `audio_rtf`, `audio_underrun`,
`audio_continuity_ok`), as the nightly perf job's do. Cloned-voice capacity
needs a distinct reference per request: a repeated reference is a
conditioning-cache hit after its first use and measures cached traffic.
`chatterbox_conditioning.py` encodes 64 references serially and as one batch
on CPU or an explicit CUDA device, times both and checks real-weight
serial/batch parity: tokens must match exactly and features within 1e-4.
See the [H100 recipe](../../recipes/ResembleAI/Chatterbox-H100.md#nightly-perf-matrix)
for measured 8- to 64-client results and their capacity and quality limitations.

`chatterbox_decoder.py` sweeps batches 1–64 using real S3Gen weights and speech
codes replayed from the checkpoint's built-in voice. It measures first,
continuing, and final chunks, separates flow and vocoder costs, and exports a
CPU/CUDA trace of the largest successful steady-state batch. Its 64-stream
real-time-factor estimate assumes sequential
decoder batches; it excludes T3, conditioning, transport, and GPU contention.
It is not an end-to-end serving result.

The flow runs in BF16, as in production; use `--fp32-flow` or `--tf32` to
compare flow precision. Each precision run
also saves paired `.fp32.wav` and `.selected.wav` replay chunks beside the
JSON report for listening. Numerical similarity and these short clips do not
replace end-to-end intelligibility and speaker-quality evaluation.

Chatterbox Original is also registered in `bench_tts.py`. For a Qwen3-TTS
comparison, run its `voice_clone` task and Chatterbox's `voice_clone` task against
the same Seed-TTS metadata, references, output cap, and concurrency list after
restarting the server for each model. The universal benchmark reports audio RTF
and playback underruns as well as first-audio latency; use these to evaluate
streaming real-time performance rather than request completion alone.
Pass `--output-len 1000` for Chatterbox: the API accepts at most upstream's
1000 new speech tokens, and the Seed-TTS dataset's default request of 2048
is refused with a 400.

```bash
python benchmarks/tts/bench_tts.py \
  --model ResembleAI/chatterbox \
  --task voice_clone --locale en \
  --dataset-path /data/seed-tts-eval-ref5s \
  --host 127.0.0.1 --port 8091 \
  --concurrency 8 --num-prompts 32 \
  --output-len 1000 --output-dir results/original-c8
```

See the [H100 profiling report](../../recipes/ResembleAI/Chatterbox-H100.md)
for the full-load warmup protocol and measured batch-size tradeoffs.

```bash
uv run benchmarks/tts/chatterbox_decoder.py /path/to/snapshot original /path/to/results.json
```

### 1. Start the server

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-Base --omni --port 8000
```

The server auto-loads its Deploy YAML from `vllm_omni/deploy/qwen3_tts.yaml`
(Pipeline + Deploy schema introduced in #2383). No explicit `--deploy-config`
flag is needed for a registered model.

Start the checkpoint that matches the benchmark task below: `-Base` for
`voice_clone`, `-CustomVoice` for `default_voice`, or `-VoiceDesign` for
`voice_design`. Restart the server with the matching checkpoint when switching
tasks; changing only the benchmark's `--model` does not reload the server.

### 2. Run the benchmark (`vllm bench serve --omni`)

The primary, directly-controllable path. Copy-paste one of these and tweak
any bench flag (sampling params, endpoint, extra body, warmups, etc.):

#### voice_clone (Qwen3-TTS-Base, seed-tts dataset)

```bash
vllm bench serve --omni \
    --host 127.0.0.1 --port 8000 \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
    --backend openai-audio-speech \
    --endpoint /v1/audio/speech \
    --dataset-name seed-tts \
    --dataset-path /path/to/seed-tts-eval \
    --seed-tts-locale en \
    --num-prompts 20 --num-warmups 2 \
    --extra-body '{"task_type":"Base"}' \
    --max-concurrency 1 --request-rate inf \
    --percentile-metrics ttft,e2el,audio_rtf,audio_ttfp,audio_duration,audio_underrun \
    --save-result --result-dir ./results
```

#### default_voice (Qwen3-TTS-CustomVoice, bundled seed_tts_smoke)

```bash
vllm bench serve --omni \
    --host 127.0.0.1 --port 8000 \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --backend openai-audio-speech \
    --endpoint /v1/audio/speech \
    --dataset-name seed-tts-text \
    --dataset-path benchmarks/build_dataset/seed_tts_smoke \
    --seed-tts-locale en \
    --num-prompts 20 --num-warmups 2 \
    --extra-body '{"voice":"Vivian","language":"English","task_type":"CustomVoice"}' \
    --max-concurrency 1 --request-rate inf \
    --percentile-metrics ttft,e2el,audio_rtf,audio_ttfp,audio_duration,audio_underrun \
    --save-result --result-dir ./results
```

#### voice_design (Qwen3-TTS-VoiceDesign, bundled seed_tts_design)

```bash
vllm bench serve --omni \
    --host 127.0.0.1 --port 8000 \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
    --backend openai-audio-speech \
    --endpoint /v1/audio/speech \
    --dataset-name seed-tts-design \
    --dataset-path benchmarks/build_dataset/seed_tts_design \
    --seed-tts-locale en \
    --num-prompts 20 --num-warmups 2 \
    --extra-body '{"task_type":"VoiceDesign","language":"English"}' \
    --max-concurrency 1 --request-rate inf \
    --percentile-metrics ttft,e2el,audio_rtf,audio_ttfp,audio_duration,audio_underrun \
    --save-result --result-dir ./results
```

#### Set the sample rate for models that are not 24 kHz

Streamed PCM carries no header, so the harness derives `audio_duration` from the
byte count and a **default 24000 Hz** assumption
(`vllm_omni/metrics/definitions.py:DEFAULT_AUDIO_SAMPLE_RATE`). For a model that
emits another rate, export the real one or every duration-derived metric is
wrong by `real_sr / 24000`:

```bash
# Audio8 TTS, Fish Speech S2 Pro, Ming-omni-tts, ... all decode at 44.1 kHz
export VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE=44100
```

Without it, a 44.1 kHz model reports `audio_duration` 1.84x too long, so
`audio_rtf` looks 1.84x *better* than reality and `audio_underrun` /
`Streaming continuity OK rate` are measured against inflated chunk budgets.
A quick sanity check: compare `Mean AUDIO_DURATION (s)` against the actual
length of a saved WAV for the same prompt.

#### Soprano fixed English voice (32 kHz)

Soprano supports only `default_voice`. Start it with the explicit
`vllm_omni/deploy/soprano_streaming.yaml` deployment; it uses eager FP32
execution. No Qwen3-TTS `task_type` or reference-audio fields are needed.

```bash
export VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE=32000
python benchmarks/tts/bench_tts.py \
    --model ekwek/Soprano-1.1-80M --served-model-name soprano \
    --task default_voice --locale en \
    --dataset-path benchmarks/build_dataset/seed_tts_smoke \
    --concurrency 1 --num-prompts 20 --num-warmups 3 \
    --request-seed 44 --output-len 512 --metric-percentiles 50,95 \
    --output-dir ./results/soprano \
    -- --tokenizer /path/to/Soprano-1.1-80M --seed 0 --save-detailed
```

The benchmark prefers the server's `X-Audio-Sample-Rate` and
`X-Audio-Channels` headers; the environment setting is the raw-PCM fallback,
not a resampling request. At 32 kHz mono, 64000 PCM16 bytes are one second.
Verify this against saved audio before comparing duration-derived metrics.
Soprano's Speech API accepts one synthesis unit per request. Split a longer
source using its documented preprocessing and retain the source/unit mapping
instead of truncating text to fit.

Run at least three warmed, interleaved baseline/candidate rounds with fixed
inputs, sampling and power conditions. Save audio during collection and run
ASR/quality models after stopping the serving processes so scoring does not
compete for GPU memory. Report WER and human listening separately; speaker
SIM is not a primary acceptance metric for this fixed-voice task. With a small
corpus, prefer p50/p95 and retain failures and duration differences alongside
latency results.

#### Streaming continuity (`audio_underrun`)

`audio_underrun` (seconds) is the per-request worst-case buffer deficit
under a realtime-rate player simulation. The audio-speech backend records
chunk arrival times during the SSE stream and surfaces:

- `Mean / Median / P{50,99} AUDIO_UNDERRUN (s)` per the standard percentile
  output - any positive value means at least one inter-chunk gap was longer
  than the chunk's audio duration.
- `Streaming continuity OK rate` - fraction of requests whose worst-case
  underrun stayed under the threshold (default 100 ms, the commonly cited
  "audible gap" budget). Override the threshold with
  `VLLM_OMNI_BENCH_AUDIO_CONTINUITY_THRESHOLD_S=<float>`.

This captures the failure mode where `RTF_p50 < 1` (server keeps up in
aggregate) but per-stream chunk arrival is bursty enough that listeners
still hear gaps - common at high concurrency on streaming TTS pipelines.

Add `--save-detailed --save-result` to retain `audio_stream_details` in the
benchmark JSON. Entries follow request order and record PCM sample rate,
channels, sample width, relative arrival times, read byte counts, and response
EOF time. The EOF time is null when the stream did not finish. Uncaptured
requests have null entries; use the corresponding errors to interpret failures.
These are client HTTP read boundaries, which can split or merge server audio
chunks. They do not measure codec execution intervals.

For every `openai-audio-speech` run, including without `--save-detailed`, an
HTTP 200 response with no PCM bytes or an incomplete final PCM frame is a
failed request. It is excluded from `completed` and successful-request metrics;
the error includes the response Content-Type. Valid PCM responses are unchanged.
The DFX runner requires `completed` to equal the requested count, so these
failures also fail that gate; no performance thresholds are relaxed.

#### Save streamed audio for QA auditioning

Set `VLLM_OMNI_BENCH_SAVE_AUDIO_DIR=<dir>` to dump each streamed response as a
WAV with a correct self-describing header (raw-PCM transport itself carries
none) plus a `manifest.jsonl` mapping every file to its request id, prompt,
sample rate, frames, duration, TTFP and RTF. Each benchmark run writes into a
fresh `run_<timestamp>` subfolder, and the file counter is process-wide
(numbering continues across runs in the same process); the run's first save
writes the manifest, which always describes exactly the wav set produced so
far — never stale entries from earlier runs. Probe renders (readiness/health
requests sent during the run at `--probe-request-rate`) are saved with a
`probe_` filename prefix and carry `"probe": true` in their manifest rows, so
QA can tell them from measured requests. Saved copies are loudness normalized
(gain-up only, 0.95 peak clip) so a mixed set auditions consistently; saving
is scheduled off the request path (it holds no benchmark concurrency slot)
and the timed run flushes pending dumps right after the request gather,
outside the measured window. Pending audio is bounded at 1 GiB: once queued
dumps would exceed it (disk I/O lagging synthesis), further dumps are dropped
with a warning naming the request, so a slow disk cannot grow the benchmark's
memory with the run.

A metric definition this PR changes for every run (export on or off): WAV
responses are accounted from their RIFF structure — frame counts, duration,
TTFP and continuity come from the `data` chunk, so the 44-byte header and any
trailing metadata chunk no longer inflate them. Runs that compare a pre-change
baseline against this build should treat this as a metric redefinition, not
noise. The measured window itself is unchanged: `benchmark_duration` still
ends after the probe join and the pbar close, and the queued export flush
lands after the snapshot, outside the window.

#### Add WER / SIM / UTMOS to any of the above

Append `--seed-tts-wer-eval` (and optionally `SEED_TTS_EVAL_DEVICE=cuda:0`
in the env, per PR #2558). This triggers the seed-tts-eval protocol:
Whisper-large-v3 ASR → WER, WavLM embeddings → SIM, balacoon/utmos → UTMOS.

### 3. Convenience wrapper (`bench_tts.py`)

If you're running the **canonical** configuration for a registered model,
`bench_tts.py` loads the right defaults from `model_configs.yaml` and
emits the exact `vllm bench serve --omni` command above — useful for
concurrency sweeps and multi-task runs:

```bash
# Smallest smoke — 5 prompts, concurrency=1
python benchmarks/tts/bench_tts.py \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
    --task voice_clone \
    --dataset-path /path/to/seed-tts-eval \
    --concurrency 1 --num-prompts 5 \
    --output-dir ./results

# Full concurrency sweep
python benchmarks/tts/bench_tts.py \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
    --task voice_clone \
    --dataset-path /path/to/seed-tts-eval \
    --concurrency 1 2 4 8 16 32 \
    --num-prompts 20 \
    --output-dir ./results

# With WER / SIM / UTMOS quality eval (adds ASR + embedding compute)
python benchmarks/tts/bench_tts.py \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
    --task voice_clone \
    --dataset-path /path/to/seed-tts-eval \
    --wer-eval \
    --concurrency 4 --num-prompts 200 \
    --output-dir ./results
```

#### Fixed IndexTTS 2.5 performance sweep

IndexTTS 2.5 is registered in `model_configs.yaml` like the other TTS models.
Use `--served-model-name` when the server was launched from a local native
bundle instead of the registry key. The command below reproduces the acceptance
workload: Seed-TTS Eval EN, `n=500`, concurrency `4/8/16/32`, five warmups, and
dataset seed 0.

```bash
python benchmarks/tts/bench_tts.py \
    --model IndexTeam/IndexTTS-2.5 \
    --served-model-name /path/to/indextts-2.5 \
    --task voice_clone --locale en \
    --dataset-path /path/to/seedtts_testset \
    --host 127.0.0.1 --port 8092 \
    --concurrency 4 8 16 32 \
    --num-prompts 500 --num-warmups 5 \
    --output-dir ./results/indextts2_5 \
    -- \
    --tokenizer /path/to/indextts-2.5/qwen0.6bemo4-merge \
    --seed 0 --metric-percentiles 50,95,99 --disable-tqdm --save-detailed
```

The wrapper benchmarks an already-running server. For reproducible quality
comparisons, add `--request-seed 42`; production-performance runs should omit
it. The trailing `--seed 0` controls Seed-TTS row selection rather than model
sampling.

### 4. Plot a sweep

```bash
python benchmarks/tts/plot_results.py \
    --results ./results/*.json \
    --output ./results/curve.png
```

Outputs TTFP / RTF / throughput curves (and a markdown table) for every
`(task, concurrency)` combination in the result set.

## Task types

| Task            | Dataset           | Request body                                                            | Checkpoints that support it   |
| --------------- | ----------------- | ----------------------------------------------------------------------- | ----------------------------- |
| `voice_clone`   | `seed-tts`        | `ref_audio` + `ref_text` + `task_type=Base`                             | `Qwen3-TTS-*-Base`, `VoxCPM2` |
| `default_voice` | `seed-tts-text`   | `voice=Vivian` + `task_type=CustomVoice`                                | `Qwen3-TTS-*-CustomVoice`     |
| `voice_design`  | `seed-tts-design` | `instructions=<natural-language description>` + `task_type=VoiceDesign` | `Qwen3-TTS-*-VoiceDesign`     |

**`-CustomVoice` checkpoints do NOT ship `speaker_encoder` weights**, so
voice_clone requests raise `ValueError` at model runtime. Use `-Base` for
voice_clone.

## Adding a new TTS model

Drop an entry into `model_configs.yaml` — no Python changes required:

```yaml
models:
  <org>/<model-id>:
    supported_tasks: [voice_clone]          # or default_voice / voice_design
    backend: openai-audio-speech            # vllm bench serve backend
    endpoint: /v1/audio/speech              # OpenAI-compatible endpoint
    task_extra_body:                        # merged into every request's body
      voice_clone:
        task_type: Base
```

Then add the model's Deploy YAML under `vllm_omni/deploy/<model>.yaml`
(Pipeline + Deploy schema) and it's immediately benchable.

## Datasets

| Dataset           | Bundled? | Format                  | Source                                                               |
| ----------------- | -------- | ----------------------- | -------------------------------------------------------------------- |
| `seed-tts-design` | ✅       | 5-field meta.lst        | `benchmarks/build_dataset/seed_tts_design/en/meta.lst` (20 prompts)  |
| `seed_tts_smoke`  | ✅       | 4-field meta.lst        | `benchmarks/build_dataset/seed_tts_smoke/en/meta.lst` (20 text-only) |
| `seed-tts`        | ❌       | 4-field meta.lst + WAVs | Google-Drive: [BytedanceSpeech/seed-tts-eval][seedtts] (~1.2 GB)     |
| `seed-tts-text`   | ❌       | 4-field meta.lst        | Same archive as `seed-tts` (wav column unused)                       |

[seedtts]: https://github.com/BytedanceSpeech/seed-tts-eval

For manual voice_clone / default_voice runs against the full corpus, follow
`benchmarks/build_dataset/download_process_data_seedtts.md` and point
`--dataset-path` at the extracted `seedtts_testset` directory.

## DFX nightly CI

`tests/dfx/perf/tests/test_tts.json` wires three perf regimes plus quality:

| eval_phase   | concurrency | purpose                                                  | Baseline metrics                           |
| ------------ | ----------- | -------------------------------------------------------- | ------------------------------------------ |
| `latency`    | 1           | Single-request TTFP / RTF SLO                            | `median_audio_ttfp_ms`, `median_audio_rtf` |
| `throughput` | 8           | Codec-batching cliff sentinel (PDF #272 concurrency≥8)   | `median_audio_ttfp_ms`, `median_audio_rtf` |
| `quality`    | 4           | WER / SIM / UTMOS regression (disabled in CI by default) | `mean_audio_rtf`                           |

Why `median_*` for latency/throughput and `mean_*` for quality: latency
distributions have cold-start tails that drag the mean; quality aggregates
over 200 prompts so single-request outliers don't matter.

Quality entries are `enabled: false` in CI because seed-tts-eval is not
staged in the Buildkite container (matches the precedent in
PR #2558 — quality runs are manual / release-validation, not nightly).

## Concurrency cliff regression sentinel

Observed on H20-3e, Qwen3-TTS-1.7B (measured pre-merge on this branch):

| Task         | Model            | c=1                   | c=4          | **c=8**           | c=16          | c=32          |
| ------------ | ---------------- | --------------------- | ------------ | ----------------- | ------------- | ------------- |
| voice_clone  | 1.7B-Base        | RTF 0.15 / TTFP 165ms | 0.28 / 412ms | **0.49 / 1701ms** | 0.72 / 3355ms | 0.77 / 3772ms |
| voice_design | 1.7B-CustomVoice | RTF 0.08 / TTFP 53ms  | 0.11 / 154ms | **0.21 / 872ms**  | 0.33 / 1801ms | 0.38 / 1989ms |

The historical `voice_design` row above lists a CustomVoice checkpoint, which
current task validation rejects for VoiceDesign requests. It does not establish
a VoiceDesign checkpoint baseline; rerun with `Qwen3-TTS-12Hz-1.7B-VoiceDesign`
before comparing performance.

Both models show a **4–6× TTFP jump from c=4 to c=8** while audio throughput
saturates around c=4–8 — the codec-bs=1 bottleneck documented in
vllm-project/vllm-omni#272. The `throughput` CI regime at c=8 is the
sentinel for regressions in this area.

## File layout

```text
benchmarks/tts/
├── README.md                  (this file)
├── bench_tts.py               CLI — serve-mode benchmark driver
├── plot_results.py            Generate per-task / per-concurrency curves
└── model_configs.yaml         Model registry (supported tasks + extra body)
```

## Related

- Upstream seed-tts-eval integration: vllm-project/vllm-omni#2558
- Pipeline + Deploy schema: vllm-project/vllm-omni#2383
- Concurrency cliff RFC: vllm-project/vllm-omni#272

### Chatterbox nightly and CUDA graph comparison

The Chatterbox rows in `tests/dfx/perf/tests/test_tts.json`
(`test_chatterbox_original_{graph,eager}`) run with the other TTS
models' nightly perf cases: default-voice latency for Original,
paired with a server that differs only in stage 0's `enforce_eager`;
stage 1 remains eager, with FP32 weights, the BF16 flow decoder and FP32 HiFT.
Use the same dataset, seed, request count
and hardware when comparing graph and eager results. These are end-to-end
serving measurements, not isolated AR graph timings.

```bash
uv run python -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_tts.json \
  -m "full_model and H100 and cards_1" -k chatterbox
```

Requires H100, cached model weights and the bundled Seed-TTS smoke dataset.
H100 baselines come from the October 15 qualification run documented in the
[H100 recipe](../../recipes/ResembleAI/Chatterbox-H100.md#nightly-perf-matrix).
B200 is routed as a CI mirror without an assigned performance baseline.
The job measures the built-in voice over HTTP; cloned-voice load is
qualified separately in the H100 recipe.

## Matched Chatterbox reference qualification

`chatterbox_reference.py` compares the canonical upstream Python `generate`
API with `Omni.generate` on an exclusive GPU, one request at a time. Use pinned
local checkpoints and the same reference WAV. It measures whole utterances
with FP32 weights, TF32 off and the deploy file's flow precision (BF16 by
default; upstream is FP32 throughout), stage 0 eager unless `--cuda-graphs`,
including fresh reference conditioning for every cloned-voice
request, with two warmups per text and voice mode and three texts across three seeds.
Initialization and WAV writing are excluded. Whole-device memory includes
Omni's separate workers and is sampled every 100 ms.

```bash
uv run benchmarks/tts/chatterbox_reference.py upstream original /models/original reference.wav results/original
uv run benchmarks/tts/chatterbox_reference.py omni original /models/original reference.wav results/original
uv run benchmarks/tts/chatterbox_reference.py quality original /models/original reference.wav results/original
```

Run upstream in its reference
environment and Omni in the project's environment; record both package lists.
Quality evaluation runs in the project environment with the `dev` extra and
scores every retained waveform through the shared Seed-TTS evaluator above
(Whisper large-v3 WER; WavLM SIM to the cloned reference, since the built-in
voice ships as embeddings rather than a recording), per backend and voice,
plus final-phrase completion. These are narrow automated checks, not human
listening scores. Upstream retains its Perth watermark;
Omni uses fixed flow noise, and equal seeds do not imply equal stochastic
token draws. See the H100 recipe for exact pins, commands and measured results.
