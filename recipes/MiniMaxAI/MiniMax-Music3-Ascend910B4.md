# MiniMax Music 3 on Ascend 910B4 64GB

## Summary

- Vendor: MiniMax
- Model: `MiniMaxAI/MiniMax-Music3`
- Task: Text-to-music generation (lyrics + style caption to 32 kHz stereo WAV)
- Mode: Online serving through the OpenAI-compatible `/v1/audio/speech` API
- Hardware: 1x Ascend 910B4-1, 65536 MB HBM as reported by `npu-smi`
- Maintainer: Community

## When to use this recipe

Serve MiniMax Music 3 on one Ascend 910B4 using vLLM-Omni 0.32.0. This is a
functional qualification: both stages run on one NPU, with single-request,
non-streaming `/v1/audio/speech` calls. Songs of 1 s to 2 min were generated and
checked for format, duration, finiteness, and silence only; listening quality
and cross-hardware output parity were not assessed.

## Supported model contract

See the [shared MiniMax Music 3 recipe](./MiniMax-Music3.md) for the request
contract (lyrics in `input`, caption in `instructions`, `seed`, and
`max_new_tokens` counted in audio frames at 25 per second).

| Input | Observed output |
| --- | --- |
| English lyrics + caption, 25 / 200 / 750 frames | 1.0 s / 8.0 s / 30.0 s WAV, 32 kHz stereo PCM16 |
| Chinese lyrics + caption, 3000 / 4500 frame budget | 61.8 s to 140.1 s WAV, 32 kHz stereo PCM16 |

The model may emit `<\|audio_end\|>` and stop before the requested frame
budget; a 3000-frame budget returned a 61.8 s song on one Chinese prompt and
the full 120.2 s on another.

## References

- [Model card](https://huggingface.co/MiniMaxAI/MiniMax-Music3)
- [NPU installation guide](../../docs/getting_started/installation/npu.md)
- [Shared MiniMax Music 3 recipe](./MiniMax-Music3.md)
- [Tested deployment configuration](https://github.com/vllm-project/vllm-omni/blob/45603043133fda3fe486d8e558c226d3391940f0/vllm_omni/deploy/minimax_music3.yaml)

## Hardware

- Accelerator: 1x Ascend 910B4-1 (910B family), 65536 MB HBM; logical device 0
  inside the container; the host also has a second 910B4-1 that was not used
- Architecture: aarch64
- Host memory: ~100 GB available during the run
- `/dev/shm`: 32 GiB (the `SharedMemoryConnector` carries ~13 MB bf16 window
  latents per hop)
- Device interconnect: no multi-device communication tested
- Qualification scope: one server, sequential single-request calls

## Software environment

The validated environment is a development checkout, not a published registry
image with an immutable digest:

| Component | Observed version |
| --- | --- |
| Container OS | openEuler 24.03 (LTS-SP4) |
| Python | 3.12.16 |
| Ascend driver / CANN | 26.1.1 / 9.2.1 (`Ascend-cann-toolkit`, aarch64) |
| PyTorch / torch-npu | `2.10.0+cpu` / `2.10.0.post2` |
| vLLM | `0.32.0+empty`, commit `5df63a7203cdb9328d824a27b682e77c7b9928be` (development checkout) |
| vLLM-Omni | `0.32.0+npu`, commit `45603043133fda3fe486d8e558c226d3391940f0` (development checkout) |
| vLLM-Ascend | `0.32.0rc1`, commit `0875da8bc578ab4bd65fa5aa544b212349d0214d` (development checkout) |
| Transformers / Triton / Triton-Ascend | 5.19.0 / 3.6.0 / 3.6.0.post2 |
| SoundFile / NumPy | 0.14.0 / 1.26.4 |
| MindIE-SD (`mindiesd`) | Not installed |

`mindiesd` was not installed, so the diffusion attention selector resolved the
acoustic DiT to PyTorch SDPA (`Resolved diffusion attention backend 'SDPA'`).
The `max_model_len=10240` of stage 0 is above vLLM-Omni's 8192-token
static-shape decode ceiling, so the NPU static-shape decode path is not engaged.

## Command

### Prepare checkpoints

```bash
hf download MiniMaxAI/MiniMax-Music3 --local-dir /models/MiniMax-Music3
```

The loadable checkpoint is 28.5 GB across `language_model/`,
`rvq_depth_decoder/`, `condition_encoder/`, `transformer/`, `vocoder/`, and
`tokenizer/`. The repository also ships 28.8 GB of reference-only files
(`qwen_7B/`, `flowmatching_vae.pth`, `dav.pth`) that vLLM-Omni does not load.
The tested files matched Hugging Face revision
`1b525ccb685ae809f33027c51c351eeb5833cf72` (all required LFS files verified by
SHA-256).

### Deployment configuration

The stock `minimax_music3.yaml` colocates both stages on device 0 and sizes them
for a 140 GB card. On a 64 GB 910B4 the qualification used a single-device
override with eager execution on both stages:

```yaml
pipeline: minimax_music3
async_chunk: true
trust_remote_code: true

connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
    extra:
      codec_streaming: true
      connector_get_sleep_s: 0.01
      connector_get_max_wait_first_chunk: 30000
      connector_get_max_wait: 10000

stages:
  - stage_id: 0
    max_num_seqs: 4
    gpu_memory_utilization: 0.50
    dtype: bfloat16
    max_model_len: 10240
    max_num_batched_tokens: 10240
    enforce_eager: true
    async_scheduling: false
    enable_prefix_caching: false
    devices: "0"
    output_connectors:
      to_stage_1: connector_of_shared_memory
    default_sampling_params:
      temperature: 1.0
      max_tokens: 9002
      extra_args:
        cfg_role: cond
        cfg_scale: 1.5

  - stage_id: 1
    max_num_seqs: 2
    gpu_memory_utilization: 0.28
    dtype: float32
    enforce_eager: true
    async_scheduling: false
    enable_prefix_caching: false
    max_model_len: 4096
    max_num_batched_tokens: 4096
    devices: "0"
    input_connectors:
      from_stage_0: connector_of_shared_memory
    default_sampling_params:
      temperature: 0.0
      max_tokens: 4096
      seed: 0
```

Save it as `music3_npu_single.yaml` and start the server:

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

vllm serve /models/MiniMax-Music3 \
    --omni --trust-remote-code \
    --host 127.0.0.1 --port 8092 \
    --deploy-config music3_npu_single.yaml
```

Startup takes about 2.5 minutes on the tested host (stage 0 loads the bf16
Qwen3-8B backbone; stage 1 loads and folds the fp32 DiT and DAC vocoder).
`--trust-remote-code` is required because the root `config.json` uses
`model_type: minimax_music3` with a registered config class.

## Verification

```bash
curl --fail http://127.0.0.1:8092/health

curl --fail http://127.0.0.1:8092/v1/audio/speech \
    -H 'Content-Type: application/json' \
    -d '{
      "model": "/models/MiniMax-Music3",
      "input": "[Verse]\nWalking down the empty street at midnight\n[Chorus]\nAnd I keep on walking",
      "instructions": "A melancholic lo-fi hip-hop track at 85 BPM in F minor: mellow Rhodes piano, soft vinyl crackle, dusty boom-bap drums, warm upright bass.",
      "seed": 7,
      "max_new_tokens": 200,
      "stream": false,
      "response_format": "wav"
    }' --output song.wav
```

### Observed results

Qualification date: 2026-12-28 / 2026-12-29. All requests returned HTTP 200 with
32 kHz, 2-channel, 16-bit PCM WAV. No NaN/Inf, no clipping, and no silent
100 ms block were observed; `RTF` is request wall time divided by audio
duration (single request, not a latency benchmark).

| Request | Budget frames | Output frames | Duration (s) | Wall time (s) | Stage 0 / Stage 1 (s) | RTF |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| English, 1 s | 25 | 25 | 0.998 | 27.0 | 3.53 / 27.02 | 27.1 |
| English, 8 s | 200 | 200 | 7.999 | 29.1 | 23.98 / 29.06 | 3.6 |
| English, 30 s | 750 | 750 | 30.023 | 101.2 | 97.35 / 101.07 | 3.4 |
| Chinese | 3000 | 1544 (model stop) | 61.835 | 191.5 | 186.78 / 191.47 | 3.1 |
| Chinese, long lyrics | 4500 | 3497 (model stop) | 140.051 | 439.1 | 433.72 / 438.77 | 3.1 |
| Chinese, regional style | 3000 | 3000 | 120.152 | 379.2 | 373.80 / 378.90 | 3.2 |

Additional observations:

- The 30 s output had 300/300 non-silent 100 ms blocks; the 8 s, 16 s, and
  22.4 s window seams showed continuous energy (RMS 0.07 to 0.14). Left/right
  channel correlation was 0.708 to 0.715.
- Audio frames are produced at roughly 8 frames/s on the 910B4, so a 2-minute
  song takes about 6.3 minutes wall time (RTF ~3.1).
- The 1 s request is overhead-dominated: the first acoustic window and its
  one-time kernel compilation take most of the 27 s.
- Module-level checks with real weights on NPU versus CPU: Qwen3-8B backbone
  bf16 vs CPU fp32 cosine 0.999945; RVQ depth decoder bf16 cosine 0.999970;
  DiT 36 layers fp32 cosine 1.000000 (max diff 5.2e-3); 30-step solver
  produced a finite `(1, 128, 689)` latent in 4.88 s; condition encoder max
  diff 2.3e-4 and vocoder max diff 1.7e-4 in the T=50 comparison.

## Notes

- Memory usage: stage 0 reported 17.2 GiB of weights plus KV cache at
  `gpu_memory_utilization: 0.50`; stage 1 holds about 10 GiB of fp32 weights
  and activations at `0.28`.
- Key flags: `enforce_eager: true` on both stages; `dtype: float32` on stage 1
  (the solver degrades in bfloat16); stage 0 keeps `dtype: bfloat16`.
- Known limitations:
  - Single-device, single-request qualification; concurrency, streaming, and
    multi-device layouts were not tested.
  - ACL/NPU graph capture was not enabled on either stage. The talker's RVQ
    depth-loop graph cache checks `sample.is_cuda` and therefore falls back to
    eager execution on NPU.
  - `mindiesd` was absent, so the DiT used SDPA in float32. If `mindiesd` is
    installed, the NPU diffusion default becomes `FLASH_ATTN`; whether that
    backend accepts the Music 3 float32 DiT inputs has not been validated
    (`_FLOAT32_UNSUPPORTED_BACKENDS` in `dit.py` lists CUDA backends only).
  - `torch_npu` casts float64 to float32, so the seeded Gumbel sampler
    (`sampling.gumbel_noise`) runs in float32 on NPU. Same-seed runs are
    deterministic on NPU, but bit-exact parity with CPU/CUDA float64 sampling
    is not guaranteed.
  - Current `main` moved MiniMax Music 3 to Model Runner V2 after the tested
    commit; this recipe records the 0.32.0 V1-path qualification and does not
    qualify current main.

## Supported features

| Feature | Qualification on this profile | Shared guide |
| --- | --- | --- |
| Online `/v1/audio/speech` | Non-streaming WAV, English and Chinese lyrics | [MiniMax Music 3 recipe](./MiniMax-Music3.md) |
| Streaming output | Not supported by the model API | [MiniMax Music 3 recipe](./MiniMax-Music3.md) |
| Multi-device or concurrent serving | Not tested | [NPU guide](../../docs/getting_started/installation/npu.md) |
| Graph capture | Not tested; eager only | [NPU guide](../../docs/getting_started/installation/npu.md) |
