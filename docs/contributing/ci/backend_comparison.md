# Scheduled backend comparison

PR #1994 is a long-lived experimental branch, periodically synchronized with
main and kept open for CI. The CUDA comparison jobs are the issue 192 H100
rows that already have a matching source JSON: Qwen3-Omni Seed-TTS C64,
Qwen3-TTS Base C64, and Qwen-Image-2.1-Turbo text-to-image plus one-image
edit. HunyuanImage AR+DiT and DiT SP4 stay unscheduled. Each weekly build resolves
SGLang-Omni main once, uses its declared compatible SGLang dependency, and
builds one immutable image for those jobs. Reuse the existing daily vLLM-Omni
H100 artifacts for the other side of the comparison.

```mermaid
flowchart LR
    S[Buildkite native schedule: weekly] --> P[Existing pipeline: comparison-only entry]
    P --> R[Freeze upstream main SHA and declared dependencies]
    R --> I[Build and verify image; record immutable digest]
    I --> B[Six SGLang model benchmarks share this image]
    B --> A[Metrics, environment lock and media audits]
    N[Existing daily vLLM-Omni H100 job] --> V[Existing JSON artifacts]
    A --> C[Consumer verifies source and workload]
    V --> C
```

## Administrator setup

Use the existing `vllm/vllm-omni` pipeline. This document and the checked-in
entry prepare the configuration; they do not modify Buildkite settings,
create a schedule or start a build.

| Setting | Value |
| --- | --- |
| Pipeline slug | `vllm-omni` (existing) |
| Repository | Keep `https://github.com/vllm-project/vllm-omni.git` |
| Default branch / GitHub triggers | Keep existing settings |
| Initial steps | Keep the existing Steps unchanged |

The existing initial step checks for `.buildkite/.pipeline_gen_v2` and otherwise
uploads `.buildkite/cuda/pipeline.yml` from the checked-out revision. This PR
does not contain the v2 marker, so its
[CUDA entry](../../../.buildkite/cuda/pipeline.yml) owns the comparison route.
No Settings > Steps change is needed. A regression test checks the marker's
absence; if a future main rebase introduces it, adapt the new generator before
using the schedule. Do not assume the CUDA entry still controls that path.

The entry makes regular and comparison uploads mutually exclusive. A native
comparison request is selected by the dedicated environment flag or PR ref;
invalid combinations stop within that selected route. Existing label-selected
PR comparisons still use the comparison path, and ordinary builds preserve
their original upload command.

The schedule uses GitHub's upstream `refs/pull/1994/head` ref to fetch the
fork's PR head. Do not use `ci/separate-image`, which belongs to the fork,
or the webhook display name `congw729:ci/separate-image` as its branch.
Buildkite resolves `HEAD` after checkout. The uploader embeds that immutable
SHA in `BACKEND_COMPARISON_COMMIT`; both image and benchmark jobs verify their
checkout against it before executing work. Weekly image tags contain the
Buildkite build ID, runner SHA and upstream SHA; benchmark jobs pull by digest.

The CUDA and A3 SGLang-Omni images install benchmark dependencies before copying
the full runner checkout. Their registry caches can reuse that install when
only a workload or adapter changes. The image still installs the current
checkout and runs the client checks. Manual CUDA builds use their own cache
reference, while weekly CUDA builds export the shared dependency stage.

The comparison file contains `image-build-sglang-omni` and the issue 192 CUDA
rows that already have a matching source JSON. Each job calls
`resolve_comparison_config --adapter` and takes its machine from
`mirror_hardwares` in `.buildkite/common/ci_mirror_hardwares.yml`.

| Model | Step key | Preset | Adapter |
| --- | --- | --- | --- |
| Qwen3-Omni Seed-TTS C1/C64 | `perf-sglang-qwen3-omni-seed-tts` | `h100_2` | `tests/dfx/perf/adapters/qwen3_omni_seed_tts_h100.json` |
| Qwen3-TTS Base C64 | `perf-sglang-qwen3-tts-base-c64` | `h100_2` | `tests/dfx/perf/adapters/qwen3_tts_base_h100_c64.json` |
| MiniCPM Seed-TTS C1/C64 | `perf-sglang-minicpm-o-seed-tts` | `h100_1` | `tests/dfx/perf/adapters/minicpmo_seed_tts_h100.json` |
| MiniCPM duplexEval C1 | `perf-sglang-minicpm-o-duplex-eval-c1` | `h100_2` | `tests/dfx/perf/adapters/minicpmo_duplex_eval_c1_h100.json` |
| Qwen3-Omni duplexEval C1 | `perf-sglang-qwen3-omni-duplex-eval-c1` | `h100_3` | `tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c1_h100.json` |
| MiniCPM duplexEval C8 | `perf-sglang-minicpm-o-duplex-eval-c8` | `h100_2` | `tests/dfx/perf/adapters/minicpmo_duplex_eval_c8_h100.json` |
| Qwen3-Omni duplexEval C8 | `perf-sglang-qwen3-omni-duplex-eval-c8` | `h100_3` | `tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c8_h100.json` |
| Qwen-Image 2.1 Turbo T2I | `perf-sglang-qwen-image-21-turbo-t2i` | `h100_1` | `tests/dfx/perf/adapters/qwen_image_21_turbo_t2i_h100.json` |
| Qwen-Image 2.1 Turbo edit | `perf-sglang-qwen-image-21-turbo-edit` | `h100_1` | `tests/dfx/perf/adapters/qwen_image_21_turbo_edit_h100.json` |
| MiniMax-H3-Image 1 H100 | `perf-sglang-minimax-h3-image-h100-1` | `h100_1` | `tests/dfx/perf/adapters/minimax_h3_image_h100_1.json` |
| MiniMax-H3-Image 4 H100 | `perf-sglang-minimax-h3-image-h100-4` | `h100_4` | `tests/dfx/perf/adapters/minimax_h3_image_h100_4.json` |

MiniCPM Seed-TTS runs `seed-tts-c1` (32 prompts, concurrency 1) and
`seed-tts-c64` (1088 prompts, concurrency 64) from
`test_minicpmo_4_5_cuda_async_seed_tts` on one server. The machine is `h100_1`:
one GPU, three stages, two Code2Wav replicas. Thinker uses the cookbook DSpark
draft. Prefix cache stays on and async_chunk is unset. WER and SIM are off.
C16/C32 is not a job. The NPU job `perf-sglang-npu-minicpm-o-seed-tts` uses the
same two benches. Flags and placement follow official
`examples/configs/minicpm_o_npu.yaml`: every stage on gpu 0, no speculative
draft, and async_chunk unset. CI still uses `a3_npu_2`; the recipe does not
use the second card. The earlier two-card replica layout is not supported,
because that speech process group cannot span GPUs.

The H100 and A3 MiniCPM and Qwen3-Omni DuplexEval C1 adapters use
`--duplex-eval-protocol sglang-session` with an audiovisual Session server.
The Session accepts separate timestamped video frames and PCM and confirms input
drain. Frame receipts measure transport delivery. The Qwen Session retains up to
eight recent frames from each VAD utterance. The vLLM client keeps the latest
eight session image items, which can include frames before speech starts.
Equal limits therefore do not imply identical model conditioning.
SGLang's output lead budget is 1000 seconds,
above these benchmark replies, so playback pacing does not cap the delivery rate.
For Qwen, compare `real_time_factor.p90` and
`real_time_factor.count` on the same clips and concurrency. Each reply
with at least two PCM packets contributes one value: the time from receiving
its first packet to receiving its last, divided by the audio duration before
the last packet. The per-response JSON includes both packet times relative to
replay start and the PCM duration used. Both Qwen GPU and NPU C1 jobs require at least one
measured reply and a finite, nonnegative P90. The vLLM-Omni C8 job reports the
metric when available and keeps its existing busy RTF check. This measures
delivery once speech has started. Client TTFT/TTFP also depend on when each server emits `response.created`.
`real_time_factor_coverage` records attempted/successful sessions and reply counts:
zero PCM, one packet, measured, and multi-packet replies excluded because their
session failed. Interrupted and unfinished counts overlap these packet categories.

For native MiniCPM, compare `unit_lag_s.p90` and `unit_miss_rate`. Both clients
measure from sending a complete one-second input unit to receiving its completion.
The vLLM-Omni C1 case enables input-clock receipts; SPEAK completion includes
downstream audio, while LISTEN completes without audio. The client pads a final
partial unit and includes missing completions as deadline misses. Report
expected/completed units and require zero retries for the paired measurement.
Busy RTF remains a vLLM-Omni diagnostic based on server stage spans.

These adapters are manual candidates. The transport was exercised with weekly
SGLang revision `de9722c40626` on H800. The historical manual image pin
`137eaa97` still needs a run. The issue 192 DuplexEval jobs on the weekly
SGLang comparison schedule are MiniCPM and Qwen3-Omni on H100 at C1 and C8,
and MiniCPM on A3 at C1 and C8. Qwen3-Omni on A3 is not a SGLang comparison
job. The MiniCPM A3 C1 job
`perf-sglang-npu-minicpm-o-duplex-eval-c1` replays the same 15 audiovisual
samples at C1 using the native Session on one inference device. The source
reserves two devices and disables judging for C1. The C8 source benches keep
judging enabled. The Qwen3-Omni H100 Session config admits 8 sessions, matching
the C8 client concurrency.

The MiniCPM A3 C8 comparison admits eight sessions and runs for performance
only. It requires client RTF, TTFP, and TTFT. The A3 Session run did not
provide samples for busy RTF or stall ratio. The server uses a local
temporary directory for Triton compilation.

The NPU Qwen3-Omni Seed-TTS adapter stays in the tree, but
`perf-sglang-npu-qwen3-omni-seed-tts-c64` is not scheduled. talker decode
NPUGraph capture fails in sglang-omni / torch_npu (`aclnnNonzeroV2`). The H100
job `perf-sglang-qwen3-omni-seed-tts` remains. It resolves one test with both
official benches, so the server starts once. The client stays
`openai-chat-omni` on `/v1/chat/completions`. The server is the ordinary speech
deploy `tests/dfx/perf/deploy/sgl_qwen3_omni.yaml`
(`Qwen3OmniSpeechPipelineConfig`): image encoder, audio encoder, Thinker, and
Code2Wav on GPU 0, Talker on GPU 1, with radix cache disabled. Code2Wav uses
the pinned ordinary-speech window 0/10/25 and memory fraction 0.02. Talker
uses coalesce 0/10/10.
Official
`examples/qwen3_omni/session_h100.yaml`
(`tests/dfx/perf/deploy/sgl_qwen3_omni_session_h100.yaml`) serves the manual H100
DuplexEval adapter. Session stages have no `compute_fn` for ordinary chat.
The workloads are the official `async-prefix-seed-tts-c1` (32 prompts,
concurrency 1) and `async-prefix-seed-tts-c64` (1088 prompts, concurrency 64)
points. WER and SIM stay off.

HunyuanImage AR+DiT and DiT SP4 adapters, their shared deploy YAML, and the
official source JSON stay in the tree. `perf-sglang-hunyuan-image3-ar-dit` and
`perf-sglang-hunyuan-image3-dit-sp4` are not scheduled, and the NPU Hunyuan
jobs stay unscheduled. [Issue 403](https://github.com/JiusiServe/omni-reviewbot/issues/403)
records these Distil deploy and load-shape scenarios as unsupported: SGLang
has no `--stages` split, the native pipeline always loads AR, and the shared
deploy YAML does not place AR and DiT on separate devices. A3 INT8 is still
not mapped. Do not invent a topology to run them.

Qwen-Image-2.1-Turbo T2I and one-image edit use the SGLang 1.0.0 diffusion
image (`image-build-sglang-diffusion`, tag `${BUILDKITE_COMMIT}-sglang-diffusion`)
and `h100_1`. Both jobs resolve `test_qwen_image_21_turbo_single_device` from
`tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json`: `1024x1024_t2i`
(`random`) and `1024x1024_edit_1img` (`random-mm`), each sweeping concurrency
1 and 8 at 1024×1024 with the checkpoint's native 8-step schedule. The deploy
file sets one GPU, `--performance-mode speed`, FlashAttention, and
`--enable-torch-compile false`. Cache-DiT stays at the SGLang default, which
is off. WER and SIM are not enabled. The official A3 rows in that JSON are
vLLM cases. Issue 192 leaves the SGLang NPU column empty, and the public
Ascend recipe serves this model with vLLM, so no NPU comparison job is
scheduled.

MiniMax-H3-Image H100 jobs use the same diffusion image. Each topology is
one server start: `test_minimax_h3_image_single_gpu_dlo` on `h100_1` and
`test_minimax_h3_image_tp4` on `h100_4`. Both jobs run official
`t2i_2048x2048_steps6` (`random`) and `edit_2048x2048_steps6` (`random-mm`),
each sweeping concurrency 1 and 16 at 2048×2048 with six steps. The 1-card
deploy sets DiT TP1/SP1, layerwise offload of DiT and the text encoder,
online AdaLN, eager, and `--disable-conditioning-cache`. The 4-card deploy
sets DiT TP4/SP1, `--encoder-parallel fold`, resident weights, eager, and
the same cache switch. Issue 192 leaves the A3 SGLang column empty, so no
NPU comparison job is scheduled. The removed two-card profile is not a job.

MiniMax-H3 T2VA uses the same diffusion image on `h100_4`. The job resolves
`test_minimax_h3_t2v_partial_hsdp_50step_4gpu`: the custom
`tests/assets/minimax_h3/perf_t2va.jsonl` prompt, 1344×768, 50 steps, duration
5.0, task `t2va`, one warmup and three measured requests at concurrency 1.
SGLang serves fl2va weights with TP 2, Ulysses 2, `--performance-mode speed`,
and torch.compile off. Cache-DiT stays off because `--cache-dit-config` is
unset. The measured NPU serve flags (TP 1, SP 4, Ulysses 4, laser attention,
resident DiT) are scheduled on A3 as `perf-sglang-npu-minimax-h3-t2va-4` in
`tests/dfx/perf/adapters/minimax_h3_t2va_npu_4.json`. That job uses
`image-build-sglang-diffusion-npu` and `a3_npu_4`. This H100 job stays on the
CUDA diffusion image.

Two standalone Wan2.2 performance candidates use the SGLang Diffusion images and
the `random-mm` dataset at C1. The single-H100 TI2V-5B job requests one
input image and 121 frames at 1280?704 with 50 denoising steps. The two-A3
T2V-A14B W8A8 job uses text-only prompts and requests 24 frames at 1280?720
with 40 steps. Both request 24 FPS and run one warmup and three measured
requests. Baseline comparisons require matching vLLM-Omni workloads.

Rows without a matching source stay off this schedule: Qwen3-TTS 1-card C1,
the older Qwen-Image rows, and lingbot
4-card USP4. `qwen3_omni_seed_tts_replica2.json` is not a job. The old weekly
SGLang JSON files for Qwen3-Omni QPS, Qwen3-TTS
20-prompt C1, Qwen-Image, MiniCPM, MiniMax, and Wan are deleted.

Historical Cosmos3 and HunyuanVideo results remain available, and those jobs
are not in the current schedule. Cosmos3's previous formal workload passed in
[build #19030](https://buildkite.com/vllm/vllm-omni/builds/19030).
HunyuanVideo's formal workload and cached configuration audit passed in
[build #19558](https://buildkite.com/vllm/vllm-omni/builds/19558), with all 12
videos including warmups fully decoded. It uses the Diffusers fallback with
BF16 VAE; the paired native vLLM baseline uses FP32 VAE.
MiniMax's formal workload passed in
[build #19559](https://buildkite.com/vllm/vllm-omni/builds/19559), including
four fully decoded videos with 32kHz stereo audio. Its API omits video
statistics, so comparisons use end-to-end latency and request throughput.
Wan's formal workload passed in
[build #19560](https://buildkite.com/vllm/vllm-omni/builds/19560), including
all 12 fully decoded videos. This repeats the workload from #19034, whose
agent disconnected after 8 of 10 measured requests. T5 precision and native
UniPC numerical differences remain disclosed in the comparison.
Weekly GPU jobs keep the GPU count declared by their hardware preset and are
not limited by a shared concurrency group. Scheduled builds do not require PR
labels. This route does not upload the regular CUDA bootstrap/test pipelines
or hardware mirrors.

`BACKEND_COMPARISON_ONLY=1` does not set `BACKEND_COMPARISON_PLATFORM`. The
first upload still builds the CUDA SGLang-Omni comparison image, the SGLang
1.0.0 diffusion image, `image-build-sglang-omni-npu`, and
`image-build-sglang-diffusion-npu`, and it runs the
diffusion and NPU cases that depend on those images. Those NPU steps are not gated on `BACKEND_COMPARISON_PLATFORM=npu`.
After the CUDA image lock is recorded, the second upload is only the CUDA
jobs. A targeted refresh stays on the CUDA image.

`BACKEND_COMPARISON_PART` splits that scheduled upload by image family, so two
schedules can each run one part. Leave it unset to keep both families.

- `omni`: the CUDA SGLang-Omni image and its later CUDA jobs, plus
  `image-build-sglang-omni-npu` and the A3 SGLang-Omni cases.
- `diffusion`: `image-build-sglang-diffusion` and the H100 diffusion cases,
  plus `image-build-sglang-diffusion-npu` and the A3 MiniMax-H3 T2VA case.

Any other value fails before upload. `diffusion` also rejects a targeted
refresh, because refresh selects CUDA SGLang-Omni models.

Do not change labels to test the schedule: that would create a separate event.

After the branch contains the reviewed producer changes, create a disabled
Buildkite native schedule in **Settings > Schedules**:

| Schedule field | Value |
| --- | --- |
| Label | `Weekly backend comparison` |
| Message | `Scheduled backend comparison` |
| Branch | `refs/pull/1994/head` |
| Commit | `HEAD` |
| Cron interval | `0 3 * * 3` (Wednesday 11:00 Asia/Hong_Kong; default UTC) |
| Environment variables | `BACKEND_COMPARISON_ONLY=1` |
| Enabled | No, until the acceptance run below passes |

Do not copy `NIGHTLY`, `WEEKLY`, `NON_CRITICAL` or `MIRROR_HW` from another
schedule. A comparison request with any of these variables fails before any
test pipeline upload. The PR ref without the comparison flag, a wrong flag value,
a wrong repository/pipeline/ref, or an unsupported mode/source pair also fails
without falling through to ordinary CI. Normal builds without the flag or PR ref
retain the existing entry behavior. Schedule management requires
Buildkite `write_pipelines`; `write_builds` alone is insufficient. Buildkite
documents the [schedule fields](https://buildkite.com/docs/apis/rest-api/pipeline-schedules)
and [cron semantics](https://buildkite.com/docs/pipelines/configure/workflows/scheduled-builds).

Explicit API runs use `BACKEND_COMPARISON_ONLY=smoke` and
`BACKEND_COMPARISON_CASES` to select model keys in
`comparison_smoke_pipeline.py`; this route requires source `api` and the same
pipeline, repository, PR ref and immutable checkout checks. A selection such
as `cosmos3-t2i-perf` or `wan22-i2v-perf` runs that model's smoke and formal
workload. Weekly promotion requires a successful formal workload and its
applicable media/configuration audits.

The kanban consumer accepts the existing `vllm-omni` pipeline with branch
`refs/pull/1994/head`, source `schedule` or `api`, the upstream repository and
an explicitly supported step key. Import artifacts from passed jobs, including
when a sibling job causes the overall build to fail. Require experiment
metadata v1 and verify runner/build/job/source identities and immutable
configuration hashes.
New revisions may be imported as observations after these checks; equivalent
settings across revisions still require workload and deployment evidence.

Keep the schedule disabled while preparing the first GPU acceptance run.
After the source configuration and version pins are ready, use Buildkite's
**Run now** action for one acceptance build; GPU allocations follow the table
above and the shared two-job limit.
Use **Run now**, which retains source `schedule`; **Run with edits** creates
source `ui` and this entry rejects it. Confirm the resolved PR commit and
that the executed jobs contain only init, the comparison uploader, image and
selected benchmarks. The regular uploader is condition-skipped. Confirm
no NPU or ordinary CUDA tasks, each configured request count succeeds, JSON is
uploaded, kanban imports it and repeat discovery adds no duplicate. Enable the recurring
schedule after that run passes and its artifact passes the consumer checks.

To pause or remove these weekly tests, disable this schedule. Existing schedules,
Steps and triggers remain unchanged. Routing changes are versioned in PR #1994.

## CPU validation

Requires Python 3.12, pytest, PyYAML, Bash and Git; no GPU or model weights.
The entry tests execute commands with local stubs and never contact
Buildkite. From the repository root:

```bash
python -m pytest --noconftest -o addopts='' \
  tests/buildkite/test_backend_comparison_schedule.py \
  tests/buildkite/test_weekly_comparison_environment.py \
  tests/buildkite/test_diffusers_snapshot_audit.py \
  tests/dfx/perf/tests/test_experiment_metadata.py \
  tests/buildkite/test_upload_pipeline.py -m 'core_model and cpu' -q
```

## Workload and version pins

`qwen3_omni_seed_tts_h100.json` resolves
`test_qwen3_omni_datasets_cuda_async_seed` with `async-prefix-seed-tts-c1` and
`async-prefix-seed-tts-c64` from `test_qwen3_omni_non_full_duplex.json`. One
pytest invocation starts `tests/dfx/perf/deploy/sgl_qwen3_omni.yaml` once and
runs both concurrencies. The client stays `openai-chat-omni` on
`/v1/chat/completions`, so the official Session deploy is not used. C16 and
C32 are not selected. Both selected workloads inherit `audio_icl` from the
source. `mean_audio_icl_ms` is the mean interval between successive non-empty
audio chunks received for successful requests. Read the adapter for the
recorded gaps.

The weekly image step runs `build_weekly_comparison.py`. It resolves
SGLang-Omni main to a full SHA, stores it in build-scoped metadata, then reads
`pyproject.toml` and `docker/Dockerfile` at that SHA. Retries reuse the same
snapshot. The source lock records declared dependencies, UV overrides, the
base-image digest, UCX commit and source-file hashes. The bottom-level SGLang
version follows this declaration; it does not independently track SGLang main.

`docker/Dockerfile.other` receives these immutable inputs. It derives the
FlashInfer pin and dependency overrides from the same checkout, preserves
the SGLang-Omni Git installation record, and runs the compatibility patches'
CPU semantic tests. A patch already covered by upstream must pass the same
tests; a skipped or failed test stops the image build. Patches are applied
once inside the image. HunyuanVideo keeps its configured Diffusers fallback
and pinned model snapshot. No model weights or GPU inference are needed for
the image's compatibility checks.

After pushing the image, the producer records its digest, installed package
inventories, upstream installation identity, patch status and runtime source
hashes in `comparison-environment.json`. Only then are the issue 192 CUDA
jobs uploaded. They download this artifact from the image job and use the same
image digest. A failed update stops this build without silently substituting
an older backend. Retries after a completed image reuse its environment lock.

The common benchmark client stays in its separate environment, built from
the comparison checkout with the vLLM release and commit declared in
`docker/Dockerfile.ci` (0.34.0 at this synchronization). The image checks the
client's version, commit and benchmark imports on CPU. Comparison jobs use
`check_vllm_runtime.py --benchmark-client`; the standard CUDA inference gate
continues to check cuDNN and LMCache for ordinary vLLM jobs. The client sends
requests to the independently installed SGLang runtime. The vLLM comparison
data continues to come from existing nightly artifacts.

The SGLang Diffusion image keeps that client in its own venv and installs
`vllm[bench]` at the same version pin. Upstream `CustomDataset` reads custom
JSONL, including MiniMax-H3 T2VA, through pandas from that extra. The CUDA
and A3 diffusion image builds import pandas and `CustomDataset` in their
client venvs. The A3 image uses the verified aarch64 CPU wheel with the
same extra and includes FFmpeg for MiniMax-H3 media processing. Its
MiniMax-H3 AdaLN collective uses the model's NPU device, and MiniMax-H3
uses the unfused gated residual and RMSNorm path on NPU. The A3 adapter
enables expandable allocator segments for the server.

Manual diagnostic selections retain explicit historical inputs for replay
(SGLang-Omni `137eaa97b`, SGLang `0.5.22`, or the previously validated native
image digest). These fixed diagnostics do not control the weekly image.
Using `HEAD` in the schedule follows PR #1994's runner; the weekly resolver
independently refreshes SGLang-Omni main. Changes to workloads, compatibility
patches or the runner baseline still require code review.

For vLLM-Omni, select the existing
`nightly-omni-performance-async-chunk` H100 job's **audio** result from
`test_qwen3_omni_async_chunk.json`. That file also produces text-only and other
modality results with similar filenames. Check audio metrics and workload
fields before pairing records. Historical artifacts can omit seed, warmup,
or deployment details; consumers must retain those as unknown unless an
external, reviewed revision profile establishes them.

Check voice selection at the recorded vLLM-Omni revision: the current
Qwen3-Omni default is Ethan, while the comparison request explicitly selects
Chelsie. Shared request counts and chunk sizes do not establish voice
equivalence. Keep these observations labeled with that difference until the
workloads are aligned and validated.

## Reuse a CUDA workload for another backend

Comparison adapters select one existing CUDA case and one workload, using
either its name or a unique field match for cases without workload names.
The resolver inherits dataset identity, prompts, concurrency, warmup, request
settings and quality checks from that source. Adapters describe backend
deployment and explicit request differences. A source change that conflicts
with an adaptation must be reviewed before running it.
Resolution uses files from the executing checkout and freezes their bytes for
that run. Updating the PR from main updates those shared inputs; the resolver
does not fetch changing remote configuration during measurement.

```mermaid
flowchart LR
    C[CUDA case and selected workload] --> R[CPU configuration resolver]
    A[Backend adapter and deployment] --> R
    R --> E[Resolved JSON and source evidence]
    E --> B[Existing benchmark runner]
```

The resolver preserves accuracy thresholds and removes the source backend's
performance baselines. Generated configurations record the selected source,
adapter and deployment fingerprints, including inherited source YAMLs; the runner records the final JSON's
fingerprint and actual sweep values. Retain the generated evidence directory
with the result artifacts. Sharing inputs does not establish deployment or
metric equivalence.

Adapters live outside the default test-discovery directory. The initial
migration covers the manual Qwen and MiniCPM Seed-TTS candidates below; existing weekly
jobs keep their qualified configurations until individually migrated and
validated. Resolving an adapter does not start a model or schedule tests.

## Manual Qwen3-Omni Seed-TTS replica candidate

`adapters/qwen3_omni_seed_tts_replica2.json` selects the CUDA
`test_qwen3_omni_datasets_cuda_async_seed` case and its
`async-prefix-seed-tts-c64` workload from
`test_qwen3_omni_non_full_duplex.json`. Its current workload is 1088 pinned
English Seed-TTS requests, concurrency 64 and 64 warmups, on two H100s.
Thinker runs on GPU 0; one Talker and two independent Code2Wav processes share
GPU 1. The codec windows remain 4/25/25. It uses the default Ethan voice;
the Seed-TTS reference WAV does not establish voice-cloning support in this
Qwen chat path. The full candidate also collects the existing WER/SIM checks.

SGLang-Omni's audited `ec55779c82fd19cfb9efa6e767515b8e9216cef7` chat path
does not propagate `cache_salt`. This candidate disables radix cache and marks
that difference in result metadata. The existing vLLM async-prefix C64 baseline
uses prefix caching and one Code2Wav replica; it cannot qualify this candidate
as a matched comparison. The resolved workload does report client-side audio
ICL as `mean_audio_icl_ms`.
No weekly or Buildkite smoke route selects this configuration.

Use an allocated two-H100 host with the comparison image/client environment
and matching SGLang-Omni source. From the repository root, resolve the current
source once into a fresh evidence directory. This command uses no GPU:

```bash
python -m tests.dfx.perf.scripts.resolve_comparison_config \
  --adapter tests/dfx/perf/adapters/qwen3_omni_seed_tts_replica2.json \
  --output-dir /tmp/qwen3-omni-seed-replica2
```

Prepare a single-request smoke from that resolved configuration:

```bash
python - <<'PY'
import json
from pathlib import Path

source = Path("/tmp/qwen3-omni-seed-replica2/resolved.json")
config = json.loads(source.read_text())
params = config[0]["benchmark_params"][0]
params.update(num_prompts=[1], max_concurrency=[1], num_warmups=1)
params["name"] += "-smoke"
params["result_validation"].update(smoke=True, accuracy=False, accuracy_baseline={})
params["seed_tts_wer_eval"] = False
params["benchmark_env"].update(SEED_TTS_WER_EVAL="0", SEED_TTS_SIM_EVAL="0")
Path("/tmp/qwen3-omni-seed-replica2-smoke.json").write_text(json.dumps(config, indent=2) + "\n")
PY
```

When GPU execution is authorized, run only that file. This sends one measured
request plus one warmup and the runner's readiness request:

```bash
SGLANG_OMNI_EXECUTABLE=/opt/sglang/bin/sgl-omni \
BENCHMARK_DIR=tests/dfx/perf/results/qwen3-omni-seed-replica2-smoke \
pytest -sv tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file /tmp/qwen3-omni-seed-replica2-smoke.json \
  -m 'full_model and cuda and cards_2' --run-level full_model
```

For the C64 candidate after smoke passes, select `resolved.json` instead,
use a separate result directory, and set `SEED_TTS_EVAL_DEVICE=cuda:1` and
`SEED_TTS_SIM_DEVICE=cuda:1` for scoring after measurement. Results retain
`comparison_status: candidate` until the documented alignment gaps are resolved.

## Manual MiniCPM-o Seed-TTS candidates

`adapters/minicpmo_seed_tts_h100.json` selects `seed-tts-c1` and `seed-tts-c64`
from `test_minicpmo_4_5_cuda_async_seed_tts`. C64 is 1088 requests at
concurrency 64 with zero warmups. The adapter turns C64 WER and SIM off; the
source C64 workload still has those gates. `SEED_TTS_SIM_EVAL` is not set.
The duplexEval adapter `adapters/minicpmo_duplex_eval_c1_h100.json` still
selects `c1_perf`, and `perf-sglang-minicpm-o-duplex-eval-c1` is on the weekly schedule. The Seed-TTS model topology
is one GPU with two stage-2 replicas. The resolved mark is one H100.

The H100 Seed-TTS deploy keeps inference on GPU 0 with two Code2Wav processes.
The source YAML is fingerprinted and archived.
To prepare it without starting a model:

```bash
python -m tests.dfx.perf.scripts.resolve_comparison_config \
  --adapter tests/dfx/perf/adapters/minicpmo_seed_tts_h100.json \
  --output-dir /tmp/minicpmo-seed-tts-h100
```

The audited SGLang turn-speech pipeline vocodes the completed codec payload
once. Its audio TTFP therefore measures the arrival of a complete waveform;
it does not establish streaming equivalence or inter-chunk latency. The source
CUDA deployment uses Talker speculation, while the candidate disables it.
Memory capacity, quality and checkpoint identity still require validation.

`sgl_minicpmo_seed_tts_ascend.yaml` is a separate placement candidate: Thinker
and Talker on visible device 0, Code2Wav in its own process on device 1. The
Qwen NPU candidate `sgl_qwen3_omni_seed_tts_npu_replica2.yaml` uses Thinker
TP2 on visible devices 0/1, Talker on 2 and two Code2Wav processes on 2.
These indices are relative to `ASCEND_RT_VISIBLE_DEVICES`. Neither candidate
declares an NPU runner allocation or enters weekly CI. Physical-card/die
mapping, scoring allocation, runtime support and capacity need host evidence.

## Artifact metadata contract

Results remain in `tests/dfx/perf/results/*.json`, with the existing metrics
and filename pattern. SGLang runs add an `experiment_metadata` object:

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer `1` |
| `runner_commit` | Actual Git HEAD of the executing test runner checkout |
| `runner_files` | Runner source paths and SHA-256 hashes of their actual bytes |
| `server_type` | `sglang-omni` or `sglang-diffusion` |
| `server_revision` | SGLang-Omni VCS commit, or native SGLang distribution version; `null` when unavailable |
| `image_digest` | Immutable image digest for every weekly job; also present on historical native diffusion runs |
| `environment_lock` | Weekly source/build identity, dependencies, installed packages, image reference, patch results and runtime source hashes |
| `environment_lock_sha256` | SHA-256 of the exact environment artifact bytes from the image job |
| `num_gpus`, `num_gpus_source` | Declared CUDA card count from `test_config.hardware_marks.num_cards`, or `null`; source records that origin |
| `test_config` | Test JSON path and SHA-256 |
| `server_config` | Selected deployment YAML path and SHA-256, or `null` |
| `server_patches` | Applicable image or job-applied patch paths and SHA-256 hashes |
| `workload` | Configured benchmark fields, excluding baselines, with resolved scalar sweep values, warmups, and seed |
| `buildkite` | Build/job IDs, step key, pipeline slug, branch, source, and Buildkite commit |

Missing dataset seeds remain `null`; unbounded request rate is the string
`"inf"`. The server revision is read using the server's Python environment,
which is separate from the vLLM benchmark client environment. A runner
checkout's HEAD and the Buildkite commit are recorded separately. Patch
fingerprints describe the recipe and do not independently prove that a local
installation applied it.

Weekly consumers also fetch `comparison-environment.json` from the same
build's passed image job. Verify it against the embedded lock and hash,
upstream declarations at the recorded SHA, actual server identity and
reviewed patch/workload evidence. Preserve the lock artifact with each
observation. A version update alone does not establish configuration
equivalence; missing or changed workload evidence remains unverified.

Video jobs also upload `validated_*_media.json` after benchmark timing.
The audit decodes every saved MP4, including warmups, verifies count,
dimensions, frame count and frame rate, and records file hashes. MiniMax-H3
also checks decoded audio, sample rate, channels and audio/video duration.
Require the matching passed media audit before accepting a video observation;
this structural audit does not establish perceptual quality.

Metadata records provenance. Consumers must independently verify the
Buildkite API's repository/pipeline, branch, successful job, artifact owner,
and immutable commit independently; verify source file hashes against that
revision as well. Matching config hashes alone cannot establish equivalent
behavior if runner code, the benchmark client, or the image recipe changes.
Only pair records whose verified hardware and workload meet the comparison
profile. Preserve a provenance link to each original artifact.
