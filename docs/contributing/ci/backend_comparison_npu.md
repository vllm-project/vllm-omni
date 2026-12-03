# Ascend backend comparison smoke

PR 1994 prepares a separate SGLang-Omni smoke on the existing
`vllm-omni-npu-ci` pipeline. Its first admitted workload is MiniCPM-o 4.5:
one English Seed-TTS request, concurrency one, no warm-up or quality scorer.
Image build and device execution still require validation. This preparation
does not admit NPU jobs to the weekly comparison schedule.

```mermaid
flowchart LR
    A[Explicit NPU comparison request] --> B[Freeze runner and upstream main]
    B --> C[Build upstream Ascend image]
    C --> D[Lock image digest and installed source]
    D --> E[MiniCPM single request]
    E --> F[Archive input, WAV, device and source evidence]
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
No new Buildkite schedule or pipeline Steps change is required by this entry.

Both routes keep the ordinary NPU bootstrap closed. A NPU comparison request
also suppresses the CUDA comparison route, including its PR-ref shortcut.
Remove `npu-test` before using the CUDA comparison label route again.
Unsupported model selections, schedules and ordinary-suite flags fail before
the comparison image builder is uploaded. HunyuanImage and Qwen3-Omni are
still P0 targets; this first smoke does not select them implicitly.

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
