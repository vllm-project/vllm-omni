# Omni-DuplexEval CI Guard

The MiniCPM-o nightly runs **15 performance samples at concurrency 1**
without judging, then replays **120 `PR_correction` samples** at concurrency
**16 for 5.5 on CUDA** or **8 for 4.5 on CUDA, NPU and AMD**. The judge evaluates
the same responses after performance timing ends. All sessions must complete
and receive a score. The correction success rate must be finite.
MiniCPM-o skips the per-session `client_ttfp_ms` check because native duplex
may finish audio without a non-empty transcript. The batch still needs
measurements for each metric in `required_duplex_metrics`.

The 15 single-session samples span duration quantiles of the 120 clips in
snapshot `de63329f76daa5e0c604363ef6a2c383dfba45f6`. They retain the order
of the judged replay.

The shared `omni_duplex_eval_ci_config.json` still describes the earlier **66
soundtrack IDs** (30 RTD + 36 PR) and their calibrated floors. Callers that set
`duplex_eval_accuracy_config` keep that contract.

## Configuration and execution

| File | Responsibility |
| --- | --- |
| `tests/dfx/perf/tests/test_minicpmo_5_5_omni_duplex_eval.json` | CUDA nightly for 5.5 on three GPUs |
| `tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json` | CUDA, NPU and AMD nightlies for 4.5 on two devices |
| `omni_duplex_eval_ci_config.json` | Optional 66-ID soundtrack dataset, protocol pin, sample IDs and quality thresholds |
| `validation.py` | Coverage, protocol, score-file and RTD/PR quality checks |
| `test_omni_duplex_eval_ci.py` | CPU regressions for the accuracy contract |
| `tests/dfx/conftest.py` | Common result metadata and artifact publication |

For MiniCPM-o 4.5 on CUDA, run from the repository root with two visible GPUs.

```bash
export BENCHMARK_DIR=tests/dfx/perf/results
export ACC_BENCH_RESULT_DIR=tests/e2e/accuracy/omni_duplex_eval/results
pytest -s -v tests/dfx/perf/scripts/run_benchmark.py \
  --assert-baseline --test-config-file tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json \
  -m "full_model and H100 and B200 and cuda and omni and cards_2" \
  --run-level full_model
```

For MiniCPM-o 5.5 on CUDA, use the [5.5 speech prerequisites](../../../../recipes/OpenBMB/MiniCPM-o-5_5-H100.md#checkpoint-and-software)
and ensure the worker can access `openbmb/MiniCPM-o-5_5`. Run from the repository root
with three visible GPUs. Leave `VLLM_OMNI_MINICPMO_5_5_SESSION_MODE` unset
to select the [duplex profile](../../../../vllm_omni/deploy/minicpmo_5_5.yaml).
The Thinker runs on GPU 0, the Talker and vocoder share GPU 1, and the judge
runs on GPU 2.

Both 5.5 workloads share the default `minicpmo_5_5.yaml` `duplex` profile with
`max_sessions` and all three `max_num_seqs` values set to 16, TP1 Thinker
`gpu_memory_utilization=0.94`, `max_num_batched_tokens=2048`,
`max_model_len=32768`, and `skip_mm_profiling=true` to leave more room for
the KV cache. Skipping multimodal profiling omits the startup estimate for
multimodal activations, so larger inputs can still exhaust GPU memory.

```bash
export BENCHMARK_DIR=tests/dfx/perf/results
export ACC_BENCH_RESULT_DIR=tests/e2e/accuracy/omni_duplex_eval/results
pytest -s -v tests/dfx/perf/scripts/run_benchmark.py \
  --assert-baseline --test-config-file tests/dfx/perf/tests/test_minicpmo_5_5_omni_duplex_eval.json \
  -m "full_model and H100 and B200 and cuda and omni and cards_3" \
  --run-level full_model
```

CUDA and NPU CI use the [runtime compatibility patch](../../../../vllm_omni/model_executor/models/minicpmo_5_5/vllm_compat.py)
that `vllm_omni` registers on import with vLLM 0.36.0. Both images leave the
installed vLLM files unchanged. The CUDA CI image installs `minicpmo-utils==2.0.2`
under `/opt/minicpmo-5-5` (removing its bundled `s3tokenizer` so Omni's
`s3tokenizer==0.3.0` stays unshadowed), and only CUDA 5.5 duplex jobs put that
directory on `PYTHONPATH`, so 4.5 keeps its own Step-Audio2 implementation.

The 5.5 job checks response completion, required performance metrics and
judging coverage. It records the correction rate and performance measurements
until hardware-specific 5.5 baselines are available.

For A3, select the 4.5 configuration and `-m "full_model and npu and A3 and cards_2"`.
On all 4.5 jobs the model uses the first device and the judge uses the second.
Setting `duplex_eval_evaluate: true` writes a separate accuracy artifact from
the same responses and judge scores. The MiniCPM nightly records its
120 correction scores on CUDA, NPU and AMD. The Qwen3-Omni nightly also
checks a 70% correction success floor on H100 and A3.

Local DFX configurations can set `duplex_eval_accuracy_config` to select the
66-ID soundtrack contract and its CLI exit-code checks. Setting
`duplex_eval_require_score_floors: true` requires a floor for the runtime
hardware. The AMD queue reports MI300X (`MI300` in results) and uses the
`MI325` pytest marker for scheduling.
See [AMD qualification](../../../../.buildkite/amd/nightly-qualification.md)
for the provisional MI300 floors used by the optional accuracy-config path.

DFX maps the judge's `device_index` through the platform's visible-device
environment. The judge is `Qwen/Qwen2.5-VL-7B-Instruct`, with a 65,536-token
context, video input at 2 FPS, and four evaluation workers. Its allowed
media directory matches the configured response root.
The judge shuts down without waiting for all visible devices to become empty,
because the primary model is still running. The primary server performs that
memory wait after both servers have exited.

Input replay uses the real-time clock and 1 FPS. Each workload requests two
warmups. The server fixture waits for startup with request-based readiness
probes disabled. MiniCPM-o uses its bundled reference audio. The MiniCPM nightly
selects the same 120 `PR_correction` IDs as Qwen3-Omni and uses
`duplex_eval_mix=question`. The optional accuracy-config guard still requires
its 66 soundtrack IDs (30 RTD and 36 PR) when a caller sets
`duplex_eval_accuracy_config`. That guard rejects a benchmark with another mix,
and any score file whose response metadata records a different mix. Metadata
without a mix counts as `question`.

## Results

The MiniCPM-o `PR_correction` nightly writes the performance JSON under
`BENCHMARK_DIR` with embedded judge scores and publishes a separate accuracy JSON
under `ACC_BENCH_RESULT_DIR`. The optional 66-ID soundtrack path uses the
same artifact directories. The CUDA 5.5 outputs follow this layout.

```text
tests/dfx/perf/results/
├── result_<test>_<hardware>_<dataset>_...json
└── omni_duplex_eval_minicpmo_5_5/{c1,c16}/run-*/
    └── ... detailed audio, transcript, event and judge artifacts

tests/e2e/accuracy/omni_duplex_eval/results/
└── result_acc_<model>_omni_duplex_eval_<date>_<time>.json
```

Accuracy filenames follow the shared Daily-Omni / Seed-TTS convention, for
example `result_acc_MiniCPM-o-5_5_omni_duplex_eval_<date>_<time>.json`.
Hardware and concurrency are recorded in the JSON. `model_id` and `date`
retain the benchmark metadata, `dataset` identifies the evaluation suite, and
`dataset_path` records its Hub repository or local data path.
`name` records the optional benchmark configuration label (`null` when unnamed),
and `num_prompts` records the requested sample count.

The optional 66-ID soundtrack run on 4.5 uses this accuracy envelope.

```json
{
  "test_name": "test_minicpmo_4_5_omni_duplex_eval",
  "name": null,
  "model_id": "openbmb/MiniCPM-o-4_5",
  "dataset": "omni_duplex_eval",
  "dataset_path": "Hothan/Omni-DuplexEval",
  "date": "20261020-065052",
  "Hardware": "H100",
  "baseline": {
    "min_rtd_mean_content_score": 1.8,
    "min_rtd_mean_temporal_score": 1.4,
    "min_pr_mean_all_success": 0.28
  },
  "branch": "main",
  "num_prompts": 66,
  "max_concurrency": 8,
  "benchmark_exit_code": 0,
  "generation": {
    "completed": 66,
    "failed": 0,
    "published": 66,
    "published_with_unfinished_responses": 0,
    "artifact_errors": []
  },
  "accuracy": {
    "status": "completed",
    "protocol_pin": "ca3c122b4d4bf67afd6b18ea5e724b4561bdde48",
    "samples": 66
  }
}
```

The `generation` object preserves publication coverage and artifact errors.
The full `accuracy` object also contains RTD/PR scores, per-task results,
coverage counts, errors and the score directory. `status` describes judge
completion. The MiniCPM-o nightly asserts complete judging and a finite
correction score; the optional accuracy-config path still enforces the
soundtrack floors below. When `duplex_eval_accuracy_config` is set, both result
artifacts are saved before the assertions, preserving partial results when
judging fails or a score falls below its threshold. Buildkite uploads JSON
files from the configured directories even on test failure. The AMD job also
retains pytest logs, JUnit results and runtime/process diagnostics. Intermediate
judge inputs remain temporary and are removed when the test fixture exits.
The CLI must exit successfully; the existing NPU SIGABRT-on-shutdown exception
(`-6`) remains accepted when all artifact and score checks pass.

## Optional soundtrack accuracy-config thresholds

RTD means **Real-Time Description**: content and temporal scores each use
a 0–3 scale. PR means **Proactive Reminder**: `mean_all_success` is the
fraction of samples for which every required event succeeded, on a 0–1 scale.

| Metric | Minimum passing score | `soundtrack`, L20X/C8, 2026-10-21 | `question`, H800/C8, 2026-10-20 |
| --- | ---: | ---: | ---: |
| RTD mean content score | 1.8 | 1.96 | 2.0167 |
| RTD mean temporal score | 1.4 | 1.9361 | 1.6667 |
| PR mean all-success rate | 0.28 | 11/36 = 0.3056 | 11/36 = 0.3056 |

The thresholds were set from the `question` run at commit `2308562c`, with
the same judge, protocol and 66 IDs. The RTD thresholds allow approximately
10.7% and 16% below that run's content and temporal scores. For the 36 PR
samples, a threshold of 0.28 requires at least 11 successes: 10/36 is
approximately 0.2778, so one fewer success than the reference fails. The
`soundtrack` reference, which completed and judged all 66 sessions, meets the
same thresholds with the same one-sample PR margin, so they are unchanged.
Later runs compare against these checked-in
values; changing the thresholds requires an explicit configuration update.
These thresholds apply only to the 66-ID configuration. H100/B200 and NPU validation,
repeated-run stability checks, and hardware-specific performance baseline
calibration remain pending.

Keep per-task results when interpreting the aggregate. In the `soundtrack`
reference, PR correction scored 8/13, event reminder 3/13 and post-event
reminder 0/10. The model stayed silent for the whole clip in two correction
sessions, which therefore score 0. The `question` reference scored 11/13, 0/13 and 0/10.
Passing the aggregate establishes the stated aggregate threshold. Separate
measured task baselines can track improvements in individual tasks.

The guard checks complete generation, publication and evaluation; exact
score-file count and split/ID membership; matching protocol pins in the
configuration, runtime, summary and each score file; all nine task groups;
and finite, in-range RTD/PR scores meeting the configured thresholds. The accuracy
suite keeps its existing scoring eligibility: silent output and responses
still active at session close contribute their collected content to the judge.
The batch must include at least one session with a measured client audio
packet (`client_ttfp_ms.count > 0` and a finite mean). This catches a complete
audio outage even when text answers pass the judge, while individual silent
sessions remain eligible. The saved H800 reference has audio in all 66 sessions.
An audio-coverage ratio floor can be calibrated from repeated runs.
Artifacts retain unfinished-response counts and missing latency measurements,
so performance comparisons can account for response coverage.
Changes to the judge, protocol or selected samples call for fresh references.

## Timing interpretation

The job uses the shared benchmark's server and client latency metrics.
See [benchmark timing definitions](../../../../docs/cli/bench/serve.md)
for their measurement origins.

Server TTFT is the native-append start to the first non-empty Thinker text,
including when MiniCPM-o holds that transcript until Code2Wav and does not emit
it on the protocol wire. The engine records that observation once per producer
turn on the resident Stage-0 request (first-writer-wins); a later protocol
packet then fills TTFP only. Server TTFP is the same origin to the first audio
packet, so TTFT is slightly earlier than TTFP by the Talker and Code2Wav
first-chunk delay. Qwen3-Omni does not set this pre-protocol observation and
keeps protocol-first-text TTFT. Flattened `duplex_response_ttft_ms` still
pools both origins; `duplex_response_thinker_ttft_ms` and
`duplex_response_fallback_ttft_ms` split them. Client envelope fields such as
`response_created_to_first_text_ms` still follow the protocol packet, which
carries transcript and PCM together. Engine-side Thinker token timing remains
in the per-response `stage0_tokens` metrics.

Session E2EL and request throughput include real-time input replay.
Audio RTF retains the benchmark's documented generation-window-to-output-
duration definition. Compare like-for-like workloads, hardware and clock origins.

## CPU regression tests

```bash
pytest -q tests/e2e/accuracy/omni_duplex_eval/test_omni_duplex_eval_ci.py \
  tests/dfx/perf/tests/test_runner_metadata.py \
  tests/benchmarks/test_duplex_session_metrics.py
```

These use synthetic score files and stubbed subprocesses to exercise the real
summarizer, validation, DFX CLI assembly and result writer. GPU execution uses
the DFX command above.
