# Ascend backend comparison

PR 1994 prepares a separate SGLang-Omni path on the existing
`vllm-omni-npu-ci` pipeline. The image build is the A3 recipe in
`.buildkite/npu/scripts/comparison_image.py`. It accepts only a digest-pinned
Ascend A3 base for the SGLang release declared by upstream
`pyproject_npu.toml`. The pin covered by the comparison tests is
`lmsysorg/sglang:v0.5.23-cann9.1.0-a3`. The official recipe stays that A3 base.

The first smoke workload is still MiniCPM-o 4.5: one English Seed-TTS request,
concurrency one, no warm-up or quality scorer. Performance jobs use that same
image and the five issue 192 adapters that already resolve with `--adapter`.
They are unqualified candidates. Schedule creation, image publication, and
device execution remain outside this change.

```mermaid
flowchart LR
    A[Explicit NPU comparison request] --> B[Freeze runner and upstream main]
    B --> C[Build upstream A3 image]
    C --> D[Lock image digest and installed source]
    D --> E[MiniCPM single request]
    D --> G[Admitted adapter performance jobs]
    E --> F[Archive smoke evidence]
    G --> H[Archive resolved config and benchmark JSON]
```

## Select the smoke

For an API build, use the existing `vllm-omni-npu-ci` pipeline, branch
`refs/pull/1994/head`, and the exact 40-character PR head commit:

```text
BACKEND_COMPARISON_PLATFORM=npu
BACKEND_COMPARISON_ONLY=smoke
BACKEND_COMPARISON_CASES=minicpm-o
```

The label route requires `backend-comparison-test` and `npu-test` on PR 1994;
retain the existing `ready` admission label. The repository entry selects the
same fixed MiniCPM single-request smoke. The external label webhook and the
new image repository's push/pull permissions must be checked on its first run.
The smoke entry still needs no Settings > Steps change.

Both routes keep the ordinary NPU bootstrap closed. A NPU comparison request
also suppresses the CUDA comparison route, including its PR-ref shortcut.
Remove `npu-test` before using the CUDA comparison label route again.
Unsupported model selections and ordinary-suite flags fail before the
comparison image builder is uploaded. The smoke does not select the
performance adapters implicitly.

## Admit the performance cases

Performance jobs run only after the A3 comparison image from the same build.
The image script re-uploads this pipeline with the image lock. Each job
resolves its own adapter and passes that `resolved.json` to
`tests/dfx/perf/scripts/run_benchmark.py`. Card count comes from the resolved
A3 hardware mark: two cards use `a3_npu_2`, four cards use `a3_npu_4`.

| Case | Adapter | Cards |
| --- | --- | --- |
| MiniCPM Seed-TTS C64 | `tests/dfx/perf/adapters/minicpmo_seed_tts_npu.json` | 2 |
| Qwen3-Omni Seed-TTS C64 | `tests/dfx/perf/adapters/qwen3_omni_seed_tts_npu.json` | 2 |
| Qwen3-TTS Base C64 | `tests/dfx/perf/adapters/qwen3_tts_base_npu_c64.json` | 2 |
| HunyuanImage AR+DiT | `tests/dfx/perf/adapters/hunyuan_image3_ar_dit_npu.json` | 4 |
| HunyuanImage DiT SP4 | `tests/dfx/perf/adapters/hunyuan_image3_dit_sp4_npu.json` | 4 |

For one API build on `vllm-omni-npu-ci`, branch `refs/pull/1994/head`, and the
exact 40-character commit:

```text
BACKEND_COMPARISON_PLATFORM=npu
BACKEND_COMPARISON_ONLY=refresh
BACKEND_COMPARISON_CASES=minicpm-o-seed-tts-c64
```

`BACKEND_COMPARISON_CASES` is a comma-separated subset of the keys above.
A schedule on the same pipeline, branch, and commit uses
`BACKEND_COMPARISON_PLATFORM=npu` and `BACKEND_COMPARISON_ONLY=1`, with source
`schedule`, and runs every adapter in the table. Do not combine it with
`NIGHTLY`, `WEEKLY`, `NON_CRITICAL`, or `MIRROR_HW`. Leave that schedule
disabled until one acceptance build has passed; this repository change does
not create it.

Issue 192 rows without a matching source JSON stay unimplemented. The skip
notes live with the scenario PR and the issue, not in a new catalog. H3-image
is not an admitted case. Workload concurrency, dataset, resolution, and
topology stay on the adapter that was already resolved. A green job is still
an unqualified candidate until hardware, checkpoint, and output checks accept
it.

## Reproducible environment and inputs

The build resolves SGLang-Omni main once and stores that SHA in Buildkite
metadata. A retry uses the same source. The upstream NPU manifest selects the
compatible SGLang release and digest-pinned Ascend A3 base. The image builder
uses the upstream Dockerfile and installer, adds installed-package/source
evidence, and records the output image digest. The execution job pulls that
digest and checks its source lock against the runner checkout and build ID.

The image uses the existing Ascend ARM64 BuildKit/Vault infrastructure with a
separate SWR image and cache. The existing `ascend-a3` / `npu-2` resource preset
supplies the worker; its allocation name is not proof of the physical card/die
count. The worker requires two visible devices and archives `npu-smi` output.
Its Bash command initializes the upstream CANN environment before running Python.

The smoke materializes the existing MiniCPM shared CUDA adapter, preserving its
original P1088/C64 workload and provenance. It selects the first valid English
sample using the same manifest parser as the CUDA dataset. The single-request
overrides and separately frozen Ascend deployment are recorded explicitly.
Reference WAV, manifest, payload and deployment checksums identify the inputs.

The model revision is `503e754207c94da6bb26850b4469f367c9ea3582`, the immutable
MiniCPM checkpoint documented by upstream. This does not establish identity
with older vLLM nightly runs. The dataset is
`zhaochenyang20/seed-tts-eval@8f5e1aa2a35d42f42e940074c1983358b9491f89`;
its English manifest contains 1088 samples. The similarly named Arrow dataset
is a different source.

## Evidence and remaining acceptance

Artifacts under `tests/dfx/perf/results/` include image/source locks, the frozen
CUDA source and adapter, the executed Ascend deployment, request, generated
WAV, server log, hardware inventory and `smoke.json`. Once the Python smoke
runner starts, it writes the report on success or failure and stops only its
launched process group. Earlier image, CANN or resolver failures use the job log.

`kind=npu_speech_smoke` together with `status=passed` confirms a decodable,
non-silent PCM16 response. It is
not a formal performance or quality result. Full-waveform arrival cannot
establish streaming first-packet latency, inter-chunk latency or duplex support.
WER/SIM are off because the second visible device hosts Code2Wav. Formal
scoring needs its own resource plan. Comparisons ingestion and weekly admission
remain gated on matched hardware, checkpoint, workload and accepted output.
