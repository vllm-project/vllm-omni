# Qwen3-Omni dataset accuracy and performance

Qwen3-Omni uses the shared `tests/dfx/perf/scripts/run_benchmark.py` runner
with `tests/dfx/perf/tests/test_qwen3_omni_non_full_duplex.json`. Explicit accuracy
cases reuse their inference requests for performance and scoring. Accuracy
is independent of concurrency. Daily-Omni takes video and audio as input and
requests a text answer. Seed-TTS requests both text and audio output.

The combined CUDA job has a 120-minute timeout. Its label includes both
`Accuracy Test` and `Perf Test`, so `tools/nightly/run_nightly_jobs.sh` selects
it with either the `acc` or `perf` filter and schedules it before performance
report generation. The `function` filter excludes this benchmark job.

## Scenario matrix

| Platform | Deployment | Dataset | Concurrency | Measured requests | Accuracy |
| --- | --- | --- | --- | --- | --- |
| CUDA | async-prefix | Daily-Omni | 8 | 1197 | yes |
| CUDA | async-prefix | English Seed-TTS | 1 / 16 / 32 / 64 | 32 / 256 / 512 / 1088 | at 64 |
| NPU | async-prefix | English Seed-TTS | 1 / 16 / 32 / 64 | 32 / 256 / 1088 / 1088 | at 32 |

The CUDA matrix has five runs. A3 nightly runs the four async-prefix Seed-TTS
cases and uploads their performance JSON plus the evaluated Seed-TTS
`result_acc_*.json`. Seed-TTS accuracy cases use all 1088 utterances.
Performance-only tiers use fixed prefixes of the pinned manifest:
32 utterances at c1, 256 at c16 and 512 at CUDA c32. Every tier requires
complete request/audio/metric coverage for its configured sample count.
Daily-Omni uses all 1197 questions, including both 30-second and 60-second videos. Sources are
pinned by revision and manifest SHA256 in each scenario's `dataset_source`.
Shuffling and oversampling are disabled. Offline mirrors can be selected with
`QWEN3_OMNI_DAILY_ROOT` and `QWEN3_OMNI_SEED_ROOT`; their original manifests
must match the checksums.

The shared DFX parameter fixture resolves `dataset_source` and scopes
`benchmark_env`. Daily-Omni and Seed-TTS materialize their source prefixes in
their existing dataset modules, before loading can skip invalid rows. Every
case enters the ordinary `run_benchmark.py` sweep and shared result writer.
`result_validation` declares accuracy, coverage requirements and quality
thresholds; `result_metadata` declares deployment labels and device counts.
The model, backend, input packing and Seed-TTS system prompt are explicit JSON
parameters, so another model can reuse the same path with its own settings.

The async-prefix benchmark profile uses MRv2 and enables async chunk and
Thinker prefix caching only.

The CUDA nightly job inherits the production layout from `qwen3_omni_moe.yaml`.
The Thinker (TP1) and Code2Wav share GPU 0 through MPS, and the Talker runs
on GPU 1. The CUDA Seed-TTS evaluators reuse GPU 1 after measurement.

NPU inherits the production topology and memory limits: Thinker TP2 on devices
0 and 1, Talker and Code2Wav share device 2, and device 3 runs the evaluators.
These IDs identify software Devices. Each A3 physical NPU contains two Devices
(Dies); selecting one ID does not select both Dies or combine their memory.
Production deploy YAMLs are not changed; JSON applies temporary test overrides.
NPU scenarios use the production graph modes. The Thinker uses
`FULL_AND_PIECEWISE` for full decode and piecewise prefill. The Talker and
Code2Wav use `PIECEWISE`. Benchmark overrides select the async-chunk and
prefix-cache policies while preserving per-stage token budgets, tensor
parallelism, placement and memory limits.
Benchmark servers allow 1200 seconds per stage and 1800 seconds for overall
initialization, covering cold compilation before requests are measured.
Daily-Omni and Seed-TTS use separate server groups. A failed media engine therefore
does not get reused for Seed's concurrency sweep; Seed tiers share one lifetime.

The full-duplex JSON configurations use the same shared runner. CUDA and
A3 nightly run Omni-DuplexEval `PR_correction` at c8 with 120 selected IDs
and at c1 with the same fixed 16-ID subset on both platforms. Both cases
enable async chunk and Thinker prefix caching. Each job runs c1 first and then
c8 on the same model server, so c8 may reuse prefixes cached during c1. The
c1 case requires a valid response-level busy RTF measurement. Accuracy scoring
and calibrated busy RTF references apply to c8. CUDA uses device 2 for the judge and A3
uses device 3. CUDA also runs OmniInteract `1q1a_math` (60 sessions, c8).

## Completeness, accuracy and performance

Every dataset run requires the configured number of submitted and completed requests,
zero request failures or timeouts, and complete positive finite performance samples.
Seed-TTS also requires audio output for every request.
Accuracy cases also require complete scorer coverage and finite quality scores.
Invalid Daily answers count as wrong answers; they do not become missing
requests. Shared AMD and legacy accuracy helpers retain their behavior.

Quality thresholds are Daily accuracy >= 0.69; Seed-TTS WER <= 0.05 and
SIM >= 0.75. UTMOS scoring is disabled on both platforms.
WER/SIM scoring follows the request measurement window. Performance-only
Seed-TTS cases explicitly disable these evaluators. The two existing
verbatim-reading cases belong to the online function expansion suite.

Each run performs `max(2, concurrency)` warmup requests outside measurement.
`--omni-isolate-prefix-cache` gives measured requests a fresh shared cache salt;
readiness and warmups use separate salts. Reuse inside a measured group remains
possible. Multimodal processor caches retain existing behavior. The benchmark
measures a warmed service. Use the recorded case order when comparing revisions.

Daily-Omni records TTFT, TPOT, ITL, E2E latency and request throughput.
The text-only case retains the H100 mean TTFT reference of 3647.318585 ms
from the two earlier runs with text and audio output. Seed-TTS also records audio
duration and uses audio RTF and TTFP for performance regression checks.
Async-prefix Seed-TTS reports client-side audio inter-chunk latency (ICL) on
both CUDA and A3. `mean_audio_icl_ms` is the mean interval between successive
audio chunks received for successful requests, and `num_audio_icl_samples`
counts the intervals in that summary.
Throughput is an aggregate metric, not a per-request percentile.
`result_validation.metrics` checks that each metric has a valid value and
the expected number of samples. The H100 references in
`benchmark_params[].baseline` use the arithmetic mean for each scenario in
[build 20463](https://buildkite.com/vllm/vllm-omni/builds/20463), running
[commit `9d86d17f12`](https://github.com/vllm-project/vllm-omni/commit/9d86d17f1223f77c713b04dd398c24257b6c53e5).
Each async-prefix scenario uses two runs.
The CUDA and A3 async-prefix Seed-TTS nightly jobs pass `--assert-baseline`.
A metric fails the baseline check if it regresses by more than 10% against
its calibrated hardware reference. B200 and A3 collect performance
measurements until their references are available. The A3 C32 accuracy
checks apply during collection.

The H100 full-duplex reference is the arithmetic mean of each day's
response-level `mean_duplex_busy_rtf` on November 17, 18 and 20, 2026, after
the [Talker CUDA graph fix](https://github.com/vllm-project/vllm-omni/pull/10499).
The three runs give 0.1262 for OmniInteract and 0.1749 for DuplexEval.
See [build 20013](https://buildkite.com/vllm/vllm-omni/builds/20013),
[build 20145](https://buildkite.com/vllm/vllm-omni/builds/20145) and
[build 20463](https://buildkite.com/vllm/vllm-omni/builds/20463).

For A3 DuplexEval, the two completed runs in [NPU build 12466](https://buildkite.com/vllm/vllm-omni-npu-ci/builds/12466)
measured response-level mean busy RTFs of 0.716089 and 0.733625 at merge commit `541da19a71`.
Both evaluated all 120 `PR_correction` samples at concurrency 8. Their mean, 0.724857,
is the `A3` reference. This case maps the runtime label `910` reported in both
calibration files to `A3` for baseline selection and result publication.

The judge scored 89/120 (74.17%) on each run, with zero skipped or failed
evaluations. The accuracy artifacts report aggregate scores for this split.
The three H100 runs above each scored 90/120. For both H100 and A3, nightly
requires `pr.mean_all_success >= 0.70` (at least 84/120). This allows five
fewer successes on A3 and six on H100 relative to the calibration runs.
The accuracy artifact records the selected floor in `baseline.min_pr_mean_all_success`.
The numerical performance check uses mean busy RTF. The other measurements below are recorded for comparison.

| A3 DuplexEval metric | [First run](https://buildkite.com/vllm/vllm-omni-npu-ci/builds/12466#01a1fa05-f45f-45e7-8c50-511a9e51735d) | [Second run](https://buildkite.com/vllm/vllm-omni-npu-ci/builds/12466#01a1fb8d-e346-4894-a80d-66c93b09168d) | Relative change |
| --- | ---: | ---: | ---: |
| Request throughput (requests/s) | 0.170779 | 0.170158 | −0.36% |
| Mean client RTF | 0.777752 | 0.794242 | +2.12% |
| Mean audio RTF | 0.771014 | 0.788487 | +2.27% |
| Mean stall ratio | 0.053411 | 0.053518 | +0.20% |
| Mean client TTFP (ms) | 812.461 | 884.290 | +8.84% |
| Mean response TTFT (ms) | 400.083 | 449.960 | +12.47% |
| Mean response TTFP (ms) | 661.450 | 738.439 | +11.64% |
| P95 response TTFT (ms) | 520.642 | 688.189 | +32.18% |
| P95 response TTFP (ms) | 954.779 | 1427.107 | +49.47% |
| P99 response TTFT (ms) | 751.679 | 1636.654 | +117.73% |
| P99 response TTFP (ms) | 1072.009 | 2058.277 | +92.00% |

The shared runner persists one `result_test_*.json` for each dataset case,
including performance, software/data revisions, qualification scope
and validation errors, before asserting success. HTML/Excel readers consume
these ordinary performance artifacts. Performance subsets are marked
`qualification_scope: performance-subset`; accuracy cases are `full-dataset`.
Performance references must match the exact request count; subset and
full-dataset measurements are separate workloads. Unmeasurable TPOT is null.

When `ACC_BENCH_RESULT_DIR` is set, Daily-Omni and evaluated Seed-TTS cases
also publish `result_acc_*.json` and omit the prefixed quality keys from the
performance JSON. The CUDA async-prefix job writes Daily-Omni reports under
`tests/e2e/accuracy/daily_omni/results` and Seed-TTS reports under
`tests/e2e/accuracy/seed_tts/results`; the evaluated Seed-TTS case sets the
Seed-TTS directory in `benchmark_env` so both suites in the combined job keep
separate paths. The A3 async-prefix Seed-TTS job writes the Seed-TTS directory.
Both jobs upload those accuracy files together with the performance JSON.

Evaluated DuplexEval cases also publish `result_acc_*.json` under
`tests/e2e/accuracy/omni_duplex_eval/results` (or `ACC_BENCH_RESULT_DIR`). This
artifact copies the existing judge scores and coverage from the performance
result; inference and judging run once. The CUDA and A3 DuplexEval jobs upload both
result directories. Publication does not require `duplex_eval_accuracy_config`;
record-only cases retain an empty accuracy baseline and their existing score
checks. The performance JSON, metric definitions and numerical scores are
unchanged.

## Small smoke runs before full experiments

Copy selected JSON entries into a separate smoke configuration, omitting the
performance `baseline` field. Set a small
`num_prompts`, reduce `num_warmups`, and set
`result_validation.smoke` to true. Accuracy-enabled smoke runs require complete finite scores for all selected
requests. Seed-TTS smoke also requires valid audio for each request. Full-dataset
quality and calibrated performance floors apply to qualification runs. Their results
are marked `qualification_scope: smoke` and cannot qualify a full dataset.
Daily smoke can use explicit `dataset_source.sample_indices`, for example `[0, 647]`, to
exercise both clip durations. Other runs use the source manifest order.

Accuracy qualification rejects truncated request counts. Performance subsets
are regular measured cases, with their own sample counts and performance
references. A successful smoke must precede each deployment's scheduled
experiment. Do not continue after startup,
audio, scoring or result-publication errors without resolving the failure.

## Running

With matching vLLM/Omni dependencies, model, media and evaluators cached:

```bash
BENCHMARK_DIR=tests/dfx/perf/results \
SEED_TTS_EVAL_DEVICE=cuda:1 \
pytest -sv tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_qwen3_omni_non_full_duplex.json \
  -m 'full_model and cuda and cards_2' --run-level full_model
```

For the NPU candidate, use `SEED_TTS_EVAL_DEVICE=npu:3`,
`SEED_TTS_SIM_DEVICE=npu:3`, and `-m 'full_model and npu and cards_4'`.
To run only the A3 Seed-TTS c64 trial, use:

```bash
BENCHMARK_DIR=tests/dfx/perf/results \\
pytest -sv tests/dfx/perf/scripts/run_benchmark.py \\
  --test-config-file tests/dfx/perf/tests/test_qwen3_omni_non_full_duplex.json \\
  -k 'npu_async_prefix and c64' -m 'full_model and npu and A3 and cards_4' --run-level full_model
```

Run inside the host's GPU/NPU scheduler. Full-duplex uses
`test_qwen3_omni_duplex_omni_duplex_eval.json` with `cuda and cards_3` or
`npu and cards_4`. CPU contracts run without loading model weights:

```bash
pytest --noconftest -o addopts='' tests/benchmarks/test_qwen3_dataset_contract.py
```
