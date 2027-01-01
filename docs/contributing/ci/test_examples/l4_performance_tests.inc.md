When you want to add L4-level ***performance test*** cases, add entries to JSON files under `tests/dfx/perf/tests/` and run them via `tests/dfx/perf/scripts/run_benchmark.py`.

Qwen3-Omni CUDA nightly uses a
[combined accuracy and performance suite](./qwen3_omni_benchmark.md) so the
full accuracy requests run only once. Its smaller performance runs use the
same benchmark CLI. A3 nightly runs Qwen3-Omni on Seed-TTS and
Omni-DuplexEval. AMD nightly runs Daily-Omni, Seed-TTS, OmniInteract and
Omni-DuplexEval.

#### Config file layout (in-tree examples)

| Model type | Runner | Example JSON files |
| ---------- | ------ | ------------------ |
| Omni (nightly) | `run_benchmark.py` | `test_qwen3_omni_non_full_duplex.json`, `test_qwen3_omni_duplex_omni_duplex_eval.json` (`full_model` in `mark`) |
| TTS | `run_benchmark.py` | `test_tts.json`, `test_voxcpm2.json`, `test_higgs_audio_v3.json` |
| Diffusion (`/v1/images/generations`, `/v1/images/edits`, `/v1/videos`) | `run_benchmark.py` | `test_wan22_i2v_vllm_omni.json`, `test_cosmos3_vllm_omni.json`, … |

#### How the runner picks cases

Without **`--test-config-file`**, `run_benchmark.py` loads every `*.json` under `tests/dfx/perf/tests/` (omni, TTS, and image/video OpenAI generation via `vllm bench serve --omni`). Each `benchmark_params` row uses ``dataset_name``.

#### Running perf cases

Pass **`--test-config-file`** to load one JSON file, or omit it for the bulk scan above. In either mode, pytest **`-m`** filters each case using its JSON `mark`. A single file can contain nightly and platform-specific case objects. For example, `test_qwen3_omni_non_full_duplex.json` contains two-card CUDA and ROCm cases and four-card A3 cases.

The following example illustrates the JSON structure with a synthetic workload.

```JSON
{
    "test_name": "test_example_omni",
    "mark": [
        {"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 2}},
        "full_model",
        "omni"
    ],
    "server_params": {
        "model": "org/example-omni"
    },
    "benchmark_params": [
        {
            "name": "random_10p",
            "dataset_name": "random",
            "num_prompts": [10, 20],
            "max_concurrency": [1, 4],
            "random_input_len": 2500,
            "random_output_len": 900,
            "ignore_eos": true,
            "percentile-metrics": "ttft,tpot,itl,e2el,audio_rtf,audio_ttfp,audio_duration",
            "baseline": {
                "H100": {
                    "mean_ttft_ms": [500, 800],
                    "mean_audio_ttfp_ms": [2000, 3500],
                    "mean_audio_rtf": [0.25, 0.35]
                }
            }
        }
    ]
}
```

#### Parameter Explanation

##### Overview

| Field              | Required  | Description                                                                              |
| ------------------ | --------- | ---------------------------------------------------------------------------------------- |
| test_name          | Yes       | Unique identifier for the test case                                                      |
| mark               | No        | Pytest marks; see **`mark` field** below                                                 |
| server_params      | Yes       | Server-side configuration parameters                                                     |
| benchmark_params   | Yes       | Benchmark running parameters                                                             |
| server_type        | No        | Omit. The removed diffusion script was the only reader                                   |
| benchmark_endpoint | No        | Omit. Set `benchmark_params[].endpoint` instead                                          |

Omit `mark` only for configs not meant to be filtered by `-m`. Cases that call `/v1/images/edits`, `/v1/images/generations`, or `/v1/videos` use the same `benchmark_params` schema as Omni/TTS (`dataset_name`, `endpoint`, `extra_body`) and are executed by `run_benchmark.py` — do not set `server_type` or `task` on those cases.

#### `mark` field

Optional top-level field on each perf JSON **case object** (one per `test_name`). `run_benchmark.py` reads it via `tests.dfx.conftest.resolve_pytest_marks` and attaches the marks to the corresponding `pytest.param`, so you can filter locally with `-m`.

When `mark` is present, it must be an **array** with exactly one ``hardware_marks`` object (same shape as `@hardware_test` / `hardware_marks()` in `tests/helpers/mark.py`), followed by registered pytest marker name strings such as `full_model`, `slow`, `omni`, `tts`, `diffusion`, or `local_model`.

Supported form:

| Form | Example | Effect |
| ---- | ------- | ------ |
| Array (single platform) | `"mark": [{"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 2}}, "full_model", "diffusion"]` | Hardware marks from `hardware_marks(...)`; `num_cards` adds `cards_{n}` (including `cards_1` when omitted). String entries become extra pytest marks. |
| Array (multi-platform) | `"mark": [{"hardware_marks": {"res": {"cuda": "H100", "rocm": "MI325"}, "num_cards": 2}}, "full_model", "omni"]` | Same as above, but declares **multiple platforms** on one item. All platforms must share the same `num_cards` (int or identical dict values). Different counts need `@hardware_test` or one `hardware_marks()` per `pytest.param`. Filter examples: `-m "full_model and H100 and cards_2 and cuda"`, `-m "full_model and MI325 and cards_2 and rocm"`. |

Recommended for L4 perf cases:

```JSON
{
    "test_name": "test_bagel_single_device_single_stage_t2i",
    "mark": [
        {"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 1}},
        "full_model",
        "diffusion"
    ],
    "server_type": "vllm-omni",
    "server_params": { "...": "..." },
    "benchmark_params": [ { "name": "1024x1024_steps20", "...": "..." } ]
}
```

Multi-GPU generation via omni bench (example: Cosmos3 with `cfg-parallel-size=2`):

```JSON
{
    "test_name": "test_cosmos3_t2i_official_demo_2gpu",
    "mark": [
        {"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 2}},
        "full_model",
        "diffusion"
    ],
    "server_params": { "...": "..." },
    "benchmark_params": [
        {
            "name": "1024x1024_steps4",
            "dataset_name": "random",
            "endpoint": "/v1/images/generations",
            "num_prompts": 3,
            "max_concurrency": 1,
            "extra_body": { "width": 1024, "height": 1024, "num_inference_steps": 4 }
        }
    ]
}
```

- Omni perf: include `"omni"` in the `mark` array
- TTS perf: include `"tts"` in the `mark` array
- Diffusion perf: include `"diffusion"` in the `mark` array
- HunyuanImage local-weight cases: add `"local_model"` to the `mark` array

#### Parametrization IDs

Each `(server, benchmark index)` pair becomes one `pytest.param` with id `{test_name}-{suffix}`. The suffix comes from `benchmark_params[].name` when set (for example `test_tts-p0`, `test_omni-p1`); otherwise it is derived from fields like `task` / `eval_phase`.

#### Benchmark result filenames

Result files use the **runtime** hardware label from `get_runtime_resource_label()` (detected GPU/NPU name on the machine that ran the job), **not** `mark.hardware_marks.res`. On the default H100 CI pool, `H100` is **omitted** from filenames (`resource_label_for_filename`).

Examples:

- Omni/TTS and OpenAI generation endpoints (`/v1/images/*`, `/v1/videos`): `result_{test_name}_{optional_hw}_{dataset}_....json` under `BENCHMARK_DIR`

DFX cases with `duplex_eval_accuracy_config` keep intermediate judge inputs in a
per-test temporary directory under `duplex_eval_response_root`. Pytest teardown
removes that directory after evaluation, including failed tests and interrupts;
performance and accuracy summary JSON files remain available. This also applies
when running the DFX case locally. Direct `vllm bench serve --omni` runs retain
their normal output behavior.

#### Local commands

```bash
# Bulk load + filter by JSON mark
pytest -s -v tests/dfx/perf/scripts/run_benchmark.py -m "full_model and omni and H100"

# Run a single configuration file
pytest -s -v tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_cosmos3_vllm_omni.json \
  -m "H100 and B200 and cards_2"
pytest -s -v tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_qwen3_omni_non_full_duplex.json \
  -m "full_model and cuda and H100 and B200 and cards_2"
pytest -s -v tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_qwen3_omni_non_full_duplex.json \
  -m "full_model and omni and rocm and MI325 and cards_2"
```

<!-- markdownlint-disable-next-line MD051 -->
See also [Markers for Tests](#markers-for-tests) for registered hardware markers (`H100`, `L4`, `cuda`, `cards_1`, …).

#### `server_params` Configuration

##### Basic Parameters

| Parameter         | Required | Example                   | Description                    |
| ----------------- | -------- | ------------------------- | ------------------------------ |
| model             | Yes      | Qwen/Qwen3-Omni-30B-A3B…  | Model name or path             |
| stage_config_name | Yes      | qwen3_omni_moe.yaml       | Deploy configuration file name |

##### Dynamic Configuration (update/delete)

Supports incremental modifications based on the basic configuration:

| Operation | Description                          |
| --------- | ------------------------------------ |
| update    | Update or add configuration items    |
| delete    | Delete specified configuration items |

##### Example

```json
"update": {
    "async_chunk": true,  // Enable asynchronous chunk processing
    "stages": {
        "0": {
            "max_num_seqs": 64
        }
    }
},
"delete": {
    "stages": {
        "2": ["max_num_batched_tokens"]  // Delete this deploy override for stage 2
    }
}
```

#### `benchmark_params` Configuration

You can add any benchmark running parameters you need here. For all optional parameters, refer to the [benchmark documentation](https://github.com/vllm-project/vllm-omni/blob/main/docs/cli/bench/serve.md). General modifications are as follows:

1. Change the --xxx-xx-xx running parameters to xxx_xx_xx format and fill them as keys in the JSON file.
2. For boolean variables in the running parameters, modify them to forms such as ignore_eos: true/false and fill them into the JSON file.
3. Optionally add a `baseline` object. With `--assert-baseline`, each metric in the bucket for the machine that ran the case must stay within 10% of that baseline in the worse direction, unless the entry sets one of the tolerances described below: throughput and QPS fail when they drop below 90% of the baseline, and latency, memory, and real-time factor fail when they rise above 110%. Missing or unmatched hardware logs a warning and skips baseline validation without failing the case. Use `--require-baseline` to enforce the same comparison and also fail for missing hardware calibration; it implies checking without requiring `--assert-baseline`. The Qwen3-Omni A3 nightly jobs for Seed-TTS and Omni-DuplexEval pass `--assert-baseline`. The AMD Qwen3-Omni dataset jobs also use `--assert-baseline`.
4. Set `"name"` on each `benchmark_params` entry for stable pytest ids and readable result keys.
5. Image/video generation cases (`/v1/images/generations`, `/v1/images/edits`, `/v1/videos`) use this same schema: set `endpoint` to the API path, put width/height/steps/frames in `extra_body`, use `dataset_name: random` for text-only inputs or `random-mm` when the request needs a synthetic image/video. Do not set `server_type` or `task`, and do not use `random-request-config` or kebab-case diffusion client fields.
6. The qps and concurrency modes are recommended to be mutually exclusive. For detailed explanations, see the table below:

MiniCPM-o 4.5 and 5.5 use separate Ready Seed-TTS configurations. Each
sweeps concurrency 1, 8 and 16 with 10, 80 and 160 prompts. The 5.5 job
uses the packaged `minicpmo_5_5.yaml` on two devices. Set
`VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn` when running it locally, as
both Ready jobs do. The Thinker uses TP1 on CUDA and eager TP2 on Ascend A3.
Setting the optional
`require_audio_coverage` flag to `true` requires positive, finite audio
duration, time to first packet and real-time factor for every request
at each point while hardware-specific thresholds are uncalibrated.
The 4.5 Omni-DuplexEval nightly retains its own hardware baselines.
The separate CUDA 5.5 nightly uses two GPUs for speech and a third for judging.

The LingBot World A2 eight-card nightly job omits `--assert-baseline` and
records measurements only until its limits are validated on the eight-card
runtime. Launch, session and missing-measurement failures still fail that job.

A `benchmark_params` entry may set `baseline_tolerance` (a number in `[0, 1)`)
to replace the default 10% for that entry only. Use `0` when the recorded values
are limits that already include their margin, as in the LingBot World A2
eight-card case. Comparisons are inclusive at the limit for every tolerance, so
a measurement equal to the limit passes and anything beyond it fails.

Set `baseline_metric_tolerance` to change the tolerance of individual metrics on
one hardware label. It is nested like `baseline`; every other metric and
hardware label keeps the entry's tolerance:

```json
"baseline_metric_tolerance": {
  "H100": {"median_audio_ttfp_ms": 0.2, "mean_audio_ttfp_ms": 0.2}
}
```

Use it only for a metric whose run-to-run variation on unchanged code exceeds
the default 10%. Each name must have a baseline for that hardware.

AMD calibration uses the recorded runtime label `MI300`, even though existing
selection expressions contain the `MI325` pytest marker. An actual MI325 device
does not inherit MI300 thresholds. See the
[AMD performance qualification notes](https://github.com/vllm-project/vllm-omni/blob/main/.buildkite/amd/performance-qualification.md)
for calibration provenance, historical failures and native validation criteria.

| Parameter       | Type          | Required | Example/Values       | Description                                                         |
| --------------- | ------------- | -------- | -------------------- | ------------------------------------------------------------------- |
| name            | string        | No       | `"1024x1024_steps4"` | Stable suffix for pytest param id                                   |
| num_prompts     | int / array   | Yes      | 10, [10, 20, 30]     | Number of requests (scalar or sweep)                                |
| request_rate    | float / array | No       | 0.5, [0.5, 1, inf]   | Queries per second (QPS mode)                                       |
| max_concurrency | int / array   | No       | 1, [1, 2, 3]         | Max in-flight requests                                              |
| baseline        | object        | No       | see below            | Hardware-nested reference; `--assert-baseline` applies the 10% gate |

`num_prompts`, `request_rate`, and `max_concurrency` accept scalars or arrays; single values expand to match sweep length. QPS and concurrency modes are mutually exclusive. `baseline` top-level keys must be hardware pytest markers from `pyproject.toml`; metric names and values are free-form (scalars or sweep-aligned lists). Omit `baseline` to run without threshold assertions. Pass `--assert-baseline` to enforce the 10% regression gate described above.
