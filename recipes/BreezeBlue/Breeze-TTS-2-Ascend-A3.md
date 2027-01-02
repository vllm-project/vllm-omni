# Breeze-TTS-2 on Ascend A3

> Online 24 kHz Chinese/English TTS serving (Voice Design, Voice Clone, Voice Direction, streamed PCM) on one Ascend Atlas 800I A3 die with vLLM-Omni.

## Summary

- Vendor: BreezeBlue
- Model: [`BreezeBlue/Breeze-TTS-2`](https://huggingface.co/BreezeBlue/Breeze-TTS-2)
- Task: Online 24 kHz Chinese/English TTS serving (Voice Design, Voice Clone, Voice Direction, streamed PCM; offline inference on Ascend A3 is configuration-only and not yet exercised)
- Mode: OpenAI-compatible online serving (`/v1/audio/speech`) with single-die default eager deployment (`vllm_omni/deploy/breeze_tts_2.yaml`)
- Hardware: Atlas 800I A3, 64 GB HBM per die
- Maintainer: `@HowYoung0202`
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.35.0rc1-a3`. CUDA/GPU results in [`Breeze-TTS-2.md`](./Breeze-TTS-2.md) are out of scope.
- Quick start: [Single-die quick start](#quick-start)

## When to use this recipe

Use this recipe to serve Breeze-TTS-2 on one Ascend Atlas 800I A3 die with the
default eager deployment profile. For CUDA GPUs, use the main
[`Breeze-TTS-2.md`](./Breeze-TTS-2.md) recipe.

## Quick start

### Download weights (optional)

Pre-download the checkpoint to the host Hugging Face cache before starting the
container, or skip this step to let `vllm-omni serve` download it automatically
online:

```bash
hf download BreezeBlue/Breeze-TTS-2
```

### Start the container

Mount one free A3 die (check with `npu-smi`). `--device /dev/davinci0` maps the
host's `davinci0`; if the free die is `davinci<N>`, replace `--device
/dev/davinci0` with `--device /dev/davinci<N>`. Because only that single die is
mounted, keep `ASCEND_RT_VISIBLE_DEVICES=0` inside the container.

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.35.0rc1-a3

docker run --rm --name vllm-omni-npu --shm-size=64g \
  --device /dev/davinci0 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -p 8091:8091 -it "$IMAGE" bash
```

The HF-cache mount exposes host downloads to `vllm-omni serve`.

Use a vLLM-Omni image that already includes this Ascend NPU enablement, or
install the current branch from source inside the
`quay.io/ascend/vllm-omni:v0.35.0rc1-a3` container with
`pip install -e . --no-build-isolation --no-deps`.

### Start the server

Inside the container:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

vllm-omni serve BreezeBlue/Breeze-TTS-2 --omni --host 0.0.0.0 --port 8091
```

The default `vllm_omni/deploy/breeze_tts_2.yaml` deployment defines a
`platforms.npu` override that automatically sets `enforce_eager: true` on
Stage 0 and Stage 1, clears Stage 0 `compilation_config`, and clears the codec
CUDA Graph capture list (`decode_cudagraph_batch_sizes: []`).

In offline environments with a populated Hugging Face cache, also set
`export HF_HUB_OFFLINE=1` (if serving from a local directory instead of the
repo ID, also pass `--served-model-name BreezeBlue/Breeze-TTS-2`).

### Verification

**Run in a second terminal on the host** while the server stays running. First
request Voice Design WAV output:

```bash
curl -fsS http://127.0.0.1:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "BreezeBlue/Breeze-TTS-2",
    "input": "Hello, this is a demonstration of natural speech synthesis.",
    "instructions": "A warm, clear female voice speaking English at a moderate pace.",
    "extra_params": {"guidance_scale": 4.0},
    "response_format": "wav",
    "seed": 42,
    "max_new_tokens": 250
  }' --output breeze-a3.wav
```

The response is a playable 24 kHz mono 16-bit WAV file (`breeze-a3.wav`).

Next, verify Voice Clone and Voice Direction with a reference recording. The
script requires the `requests` package on the host (run it inside the container
if `requests` is unavailable) and a local `reference.wav` with its matching
transcript in `ref_text`; for example, reuse `tests/assets/qwen3_tts/clone_2.wav`
and its transcript.

```bash
python - <<'PY'
import base64
from pathlib import Path

import requests

reference = Path("reference.wav").read_bytes()
base_payload = {
    "model": "BreezeBlue/Breeze-TTS-2",
    "input": "Please read this new sentence clearly and naturally.",
    "ref_audio": "data:audio/wav;base64," + base64.b64encode(reference).decode("ascii"),
    "ref_text": "The exact words spoken in reference.wav.",
    "response_format": "wav",
    "seed": 42,
}
payloads = {
    "clone.wav": {**base_payload, "extra_params": {"guidance_scale": 1.0}},
    "direction.wav": {
        **base_payload,
        "instructions": "Keep the reference voice. Speak gently and calmly.",
        "extra_params": {"guidance_scale": 4.0},
    },
}
for output, payload in payloads.items():
    response = requests.post(
        "http://127.0.0.1:8091/v1/audio/speech",
        json=payload,
        timeout=480,
    )
    response.raise_for_status()
    Path(output).write_bytes(response.content)
PY
```

Finally, run the L1 CPU unit tests and the Ascend A3 end-to-end tests from the
repository root inside the container. Before running
`tests/e2e/online_serving/test_breeze_tts_2.py`, stop the manually started
`vllm-omni serve` with `Ctrl+C`: the E2E suite starts its own `omni_server`, and
keeping two services on one die exceeds HBM.

```bash
pytest -v tests/model_executor/models/test_breeze_tts_2_npu_enablement.py \
  -m 'core_model and cpu'
```

```bash
BREEZE_TTS_2_TRANSCRIPT_MODEL=openai/whisper-small \
  BREEZE_TTS_2_TRANSCRIPT_ESCALATION_MODEL=openai/whisper-large-v3 \
  BREEZE_TTS_2_QUEUEING_SEED=124 \
  pytest -v -s tests/e2e/online_serving/test_breeze_tts_2.py --run-level=advanced_model
```

## Supported model contract

Requests use `/v1/audio/speech` and accept a per-request `seed` and
`max_new_tokens` (80 ms per generated frame, default 1500, 2048-token context).

| Task | Request | Output |
| --- | --- | --- |
| Voice Design | `input` text with optional `instructions` and `extra_params.guidance_scale` | Complete 24 kHz mono 16-bit WAV |
| Voice Clone | `input` text plus `ref_audio` and its exact transcript `ref_text`; use `guidance_scale: 1.0` with the default instruction | Complete 24 kHz mono 16-bit WAV |
| Voice Direction | `input` text plus `ref_audio`, its exact transcript `ref_text`, delivery `instructions`, and `guidance_scale` other than `1.0` | Complete 24 kHz mono 16-bit WAV |
| Streamed PCM | Any task above with `"stream": true`, `"stream_format": "audio"`, and `"response_format": "pcm"` | 24 kHz mono signed 16-bit little-endian PCM |

Reference audio accepts audio URLs and base64 data URLs; stereo references are
averaged to mono and resampled to 24 kHz. See the [speech API](../../docs/serving/speech_api.md)
and [main recipe](./Breeze-TTS-2.md) for sampling parameters and full request
syntax.

| Deployment profile | Status on Ascend A3 | Topology | Notes |
| --- | --- | --- | --- |
| `vllm_omni/deploy/breeze_tts_2.yaml` | Validated | 1 die, TP=1, PP=1, `max_num_seqs=2`, unquantized weights | Default profile with automatic `platforms.npu` eager overrides |
| `vllm_omni/deploy/breeze_tts_2_throughput.yaml` | Not validated | — | Untested on Ascend A3 and not covered by this guide |

## Hardware

| Item | A3 |
| - | - |
| Accelerator / HBM | 1x Ascend Atlas 800I A3 die, 64 GB HBM |
| Device count / interconnect | 1 visible die mapped to `ASCEND_RT_VISIBLE_DEVICES=0`; no multi-device interconnect is involved |
| Topology | TP=1, PP=1 |
| Qualification scope | Runtime-qualified on the default eager profile (`vllm_omni/deploy/breeze_tts_2.yaml`); `breeze_tts_2_throughput.yaml` is untested on Ascend |

## Software environment

| Item | Value |
| - | - |
| Container image | `quay.io/ascend/vllm-omni:v0.35.0rc1-a3` (digest `sha256:474ddefd9762204d855982c84bb52382e98f745519c68903af8d12d5c65753fc`; recorded from host Docker inspection) |
| OS | Linux aarch64 (recorded from host inspection) |
| Driver | `25.5.0` (recorded from host npu-smi inspection) |
| Python | `3.12.13` |
| PyTorch / torch-npu | `torch 2.13.0+cpu`, `torch_npu 2.13.0.post1` |
| vLLM / vLLM-Ascend | `vllm 0.35.0+empty`, `vllm-ascend 0.30.0.post2.dev232+ge1ee54b6c` |
| vLLM-Omni | Source install (validated branch) |
| Key libraries | `transformers 5.19.0`, `triton-ascend 3.6.0.post2`, `soxr 1.2.0` |

## Qualification evidence

### Single-card C1 Voice Design latency

Evidence from `tests/dfx/perf/tests/test_breeze_tts_2.json` on the single-die
default eager profile (`max_num_seqs=2`, `guidance_scale=4.0`, `seed-tts-text`,
concurrency 1, 20/20 requests completed, 0 failed, unquantized weights). These
values are bounded qualification evidence, not a benchmark; peak HBM and
host-memory metrics were not recorded for these runs.

| Metric | Calibration baseline (`baseline.A3`) | Verification run |
| --- | ---: | ---: |
| `mean_e2el_ms` | 10756.73 | 11125.60 (median 11222.47, P99 13957.37) |
| `mean_audio_ttfp_ms` | 268.86 | 279.60 (P99 285.51) |
| `mean_audio_rtf` | 2.3938 | 2.4777 (P99 2.5494) |
| `median_audio_ttfp_ms` | 268.47 | 279.02 |
| `median_audio_rtf` | 2.3997 | 2.4721 |
| `request_throughput` | 0.0930 req/s | 0.0899 req/s |
| `audio_throughput` | 0.4176 audio-s/s | 0.4037 audio-s/s |

The verification run passed `--assert-baseline` for 7/7 metrics within 10%
tolerance.

### Streaming continuity observation

Collected with the same request payload as `test_english_streaming` on the same
single-die default eager profile (`guidance_scale=1.0`, `seed=42`, streaming
PCM, 250 max frames, 12 PCM chunks, 4.08 s generated audio):

| Metric | Value |
| --- | ---: |
| `audio_ttfp_ms` | 284.4 ms |
| `audio_rtf` | 2.4868 |
| `total_underrun_s` | 6.10 s |
| `audio_continuity_ok` | `false` |
| Whisper similarity | 1.0000 |

With single-die eager execution `audio_rtf` remains above 1.0, so the default
eager baseline does not sustain gap-free real-time streaming playback
(`audio_continuity_ok=false`).

## Reproducibility

- **Image**: tag `quay.io/ascend/vllm-omni:v0.35.0rc1-a3`, digest in the Software environment table. For the pullable digest run:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.35.0rc1-a3 --format '{{index .RepoDigests 0}}'
  ```

  `RepoDigests` is the immutable registry digest, not Docker's local `.Id`.
- **Measured checkpoint**: `BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4`.
- **Scope**: only one Ascend Atlas 800I A3 die on `quay.io/ascend/vllm-omni:v0.35.0rc1-a3` with the default eager profile is qualified; the throughput profile and other hardware are out of scope.

## Supported features

Shared semantics are documented in the [speech API](../../docs/serving/speech_api.md)
and the [main Breeze-TTS-2 recipe](./Breeze-TTS-2.md).

| Capability | Status | Notes |
| - | - | - |
| Precision and execution | Supported | BF16 generation with FP32 reference encoding; eager execution with no `torch.compile` or graph capture |
| Device topology and scheduling | Supported | 1 die, TP=1, PP=1, `max_num_seqs=2`; two plain requests or one CFG request at a time, additional CFG requests queue |
| Voice Design | Supported | `/v1/audio/speech` with optional `instructions` and `extra_params.guidance_scale` |
| Voice Clone / Voice Direction | Supported | `ref_audio` with exact `ref_text`; `guidance_scale: 1.0` for ordinary cloning or delivery instructions with CFG for Voice Direction |
| Streamed PCM | Supported | 24 kHz mono signed 16-bit PCM output; single-die eager throughput remains below real time |
| Offline inference (`Omni.generate`) | Configuration-only | Not yet exercised on Ascend A3 |
| Non-streaming throughput profile | Not validated | `vllm_omni/deploy/breeze_tts_2_throughput.yaml` is untested on Ascend A3 and not covered by this guide |
| Quantization | Not supported | — |
| Dual CFG | Not supported | — |
| Named speaker embeddings | Not supported | — |

## References

- [`Breeze-TTS-2.md`](./Breeze-TTS-2.md) — CUDA GPU recipe
- [NPU installation](../../docs/getting_started/installation/npu.md)
- [`supported_models.md`](../../docs/models/supported_models.md)
- [Speech API](../../docs/serving/speech_api.md)
- [Hugging Face model card](https://huggingface.co/BreezeBlue/Breeze-TTS-2)
