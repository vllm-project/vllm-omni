# Ascend backend comparison smoke

PR 1994 prepares a separate SGLang-Omni smoke on the existing
`vllm-omni-npu-ci` pipeline. Its first admitted workload is MiniCPM-o 4.5:
one English Seed-TTS request, concurrency one, no warm-up or quality scorer.
Image build and device execution still require validation. The single-request
smoke stays on `vllm-omni-npu-ci`. It is not part of the CUDA weekly schedule.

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

Both smoke routes keep the ordinary NPU bootstrap closed. Labels
`backend-comparison-test` and `npu-test` together still select this smoke and
skip the CUDA comparison uploader. Remove `npu-test` before using the CUDA
comparison label route again. Unsupported model selections, schedules and
ordinary-suite flags fail before the smoke image builder is uploaded.
HunyuanImage and Qwen3-Omni are still outside this smoke; it does not select
them implicitly.

## Formal cases on the comparison upload

The implemented issue 192 cases are steps in
[`.buildkite/cuda/test-sglang-omni.yml`](../../../.buildkite/cuda/test-sglang-omni.yml).
`upload-backend-comparison` in [`.buildkite/cuda/pipeline.yml`](../../../.buildkite/cuda/pipeline.yml)
uploads that file. Set `BACKEND_COMPARISON_PLATFORM=npu` and leave
`BACKEND_COMPARISON_ONLY` empty. Do not combine that request with `NIGHTLY`,
`WEEKLY`, `NON_CRITICAL`, or `MIRROR_HW`. This is not a new Buildkite schedule.

The NPU SGLang-Omni image step in that file runs
`.buildkite/npu/scripts/comparison_image.py` through
`build-comparison-image.sh --image-only`. That builder still resolves
sglang-omni main and the `base-image-a3` pin in that checkout, then installs
sglang-omni. It copies the digest to
`swr.cn-southwest-2.myhuaweicloud.com/modelfoundry/sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3`.
MiniCPM Seed-TTS and Qwen3-TTS Base use this image.

The SGLang Diffusion image step is `image-build-sglang-diffusion-npu` on queue
`ascend-a3`. It builds `docker/Dockerfile.sglang-diffusion-npu` from the
official A3 image
`lmsysorg/sglang:v1.0.0-cann9.1.0-a3@sha256:549deeb92f366645e9b86d536389695fa0f717c697708e0763d3ecf11554eb4b`.
SGLang v1.0.0 `docker/npu.Dockerfile` installs `.[all_npu]`, and
`python/pyproject_npu.toml` sets `all_npu = ["sglang[diffusion]"]`. The image
build checks `import sglang.multimodal_gen` and that `sgl-omni` is absent.
It also installs `attentions` 0.2 from the sgl-kernel-npu `2026.11.0.post8`
A3 aarch64 zip with `--no-deps` and checks the installed distribution with
`importlib.metadata.version("attentions")`, so `laser_attn` can load later.
The build does not `import attentions`: that import loads `torch_npu`, and
the build environment cannot open `libascend_hal.so`. That wheel's torch and
torch_npu requirements stay on the base image.
Air-gapped BuildKit pulls the same tag and digest from
`quay.nju.edu.cn/ascend/sglang`. The commit tag is
`sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3-sglang-diffusion`.
This step does not install sglang-omni and does not replace the SGLang-Omni image.

Case steps set `mirror_hardwares` to `a3_npu_2` or `a3_npu_4` and invoke
`resolve_comparison_config --adapter`. The uploader expands those presets and
points each image at the comparison tag for the build that step depends on.
SGLang-Omni cases use `${BUILDKITE_COMMIT}-a3`. The MiniMax-H3 T2VA case uses
`${BUILDKITE_COMMIT}-a3-sglang-diffusion`. The weekly schedule's first upload,
`BACKEND_COMPARISON_ONLY=1`, includes both image steps and these cases without
setting `BACKEND_COMPARISON_PLATFORM`.

| Case | Adapter | Class |
| --- | --- | --- |
| MiniCPM Seed-TTS C1/C64 | `tests/dfx/perf/adapters/minicpmo_seed_tts_npu.json` | `npu-2` (official single-card recipe on gpu 0; the second card is allocated and unused) |
| MiniCPM duplexEval C1 | `tests/dfx/perf/adapters/minicpmo_duplex_eval_c1_npu.json` | `npu-2` (one inference device, two Code2Wav replicas; the second card is the VL-7B judge) |
| MiniCPM duplexEval C8 | `tests/dfx/perf/adapters/minicpmo_duplex_eval_c8_npu.json` | `npu-2` (same two-card allocation as C1; source C8 judging stays enabled) |
| Qwen3-Omni Seed-TTS C64 | `tests/dfx/perf/adapters/qwen3_omni_seed_tts_npu.json` | `npu-4` (3 devices: Thinker TP2 on 0,1 and Talker plus Code2Wav on 2, matching main `platforms.npu`; there is no 3-card class) |
| Qwen3-TTS Base C64 | `tests/dfx/perf/adapters/qwen3_tts_base_npu_c64.json` | `npu-2` |
| MiniMax-H3 T2VA 50-step | `tests/dfx/perf/adapters/minimax_h3_t2va_npu_4.json` | `npu-4` (`a3_npu_4`, SGLang Diffusion image) |

HunyuanImage AR+DiT and DiT SP4 adapters remain. Their NPU jobs stay
unscheduled, and the CUDA jobs `perf-sglang-hunyuan-image3-ar-dit` and
`perf-sglang-hunyuan-image3-dit-sp4` are unscheduled again.
[Issue 403](https://github.com/JiusiServe/omni-reviewbot/issues/403) records
the Distil deploy and load-shape gap. sglang 0.5.23 cannot match the vLLM
stage split or the DiT-only load, and A3 INT8 has no `--quantization` mapping.

Qwen-Image-2.1-Turbo has official single-A3 vLLM rows, but no NPU comparison
job. Issue 192 leaves the SGLang column empty, and the public Ascend recipe
serves that model with vLLM rather than SGLang Diffusion.

MiniMax-H3-Image has official A3 vLLM rows, but issue 192 leaves the SGLang
column empty. No NPU comparison job is scheduled for that model.

MiniMax-H3 T2VA is `perf-sglang-npu-minimax-h3-t2va-4` on `a3_npu_4` (queue
`ascend-a3`). It depends on `image-build-sglang-diffusion-npu`. The adapter
is `tests/dfx/perf/adapters/minimax_h3_t2va_npu_4.json`. The measured serve
flags stay 4 cards, `--model-variant fl2va`, TP 1, SP 4, Ulysses 4, ring 1,
`--attention-backend laser_attn`, a resident DiT, text-encoder layerwise
offload, online AdaLN, and tiled parallel VAE decode, with Cache-DiT off.
The client stays `test_minimax_h3_t2v_partial_hsdp_50step_4gpu` through
`run_benchmark.py`. Reported hardware is A3. The source workload is not
rewritten. No source case here matches the measured vLLM resident serve;
`test_minimax_h3_t2v_resident_50step_4npu_a3` is not in this checkout.
MiniMax-H3-Image and Qwen-Image NPU jobs are not added.

CUDA steps in the same file are the issue 192 H100 rows that have a source
JSON. They use `mirror_hardwares` and `resolve_comparison_config --adapter`,
and stay skipped while the platform is `npu`. Rows without a matching source
JSON stay unimplemented. H3-image is not a case. No device run or image
publish is claimed by this document.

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
