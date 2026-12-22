# LongCat-AudioDiT2-AR-2.5B on A3

## Summary

Deploy either the DMDR or NFT checkpoint on A3 in eager FP32. LongCat-AudioDiT2 uses a block-autoregressive sampler to generate 24 kHz mono speech. [Model](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B)

## Supported model contract

| Task | Request | Output |
| --- | --- | --- |
| Chinese or English speech synthesis | Text in `input` | Complete 24 kHz mono WAV |
| Reference voice cloning | Text in `input` plus `ref_audio` and its exact transcript in `ref_text` | Complete 24 kHz mono WAV |

Both tasks use `/v1/audio/speech` and accept a request `seed`. Choose the downloaded merged `dmdr/` or `nft/` directory at startup.
The serving engine assigns a random seed when the request omits it. Pass an explicit seed to reproduce the output.
Omit `voice` or use `"default"`. The model accepts a reference waveform and transcript for cloning.
Requests with `speaker_embedding`, `extra_params.num_inference_steps`, or `extra_params.guidance_scale` return HTTP 400.

## Software environment

The A3 tests used the `quay.nju.edu.cn/atlas-ci/vllm-ascend:v0.35.0-a3` base image with a source install of vLLM-Omni. The environment used Linux aarch64, Python 3.12.13, vLLM 0.35.0, CANN 9.3.0.P253, PyTorch 2.13.0, torch-npu 2.13.0.post1, and Transformers 5.19.0. [NPU installation](../../docs/getting_started/installation/npu.md)

## Install the inference runtime

Install the [LongCat runtime](https://github.com/meituan-longcat/LongCat-AudioDiT2) with `--no-deps` to preserve the PyTorch and Transformers packages in the vLLM-Omni NPU environment. The vLLM-Omni loader restores tied text embeddings and rebuilds the non-persistent RoPE buffers after loading the checkpoint.

The vLLM-Omni NPU requirements include `torchaudio`. Keep it compatible with the installed PyTorch version. The pipeline imports it at startup and uses it to resample reference audio to 24 kHz.

```bash
python -m pip install torchdiffeq sentencepiece
python -m pip install --no-deps git+https://github.com/meituan-longcat/LongCat-AudioDiT2.git
```

## Download weights and serve

Point the model argument at the downloaded `dmdr/` or `nft/` directory. The built-in deployment configuration selects FP32 and one device.

```bash
hf download meituan-longcat/LongCat-AudioDiT2-AR-2.5B \
  --local-dir ./longcat-audiodit2 \
  --include 'dmdr/*' --include 'nft/*' --include 'assets/prompt.wav'

vllm serve ./longcat-audiodit2/dmdr --omni \
  --served-model-name longcat-audiodit2 --host 127.0.0.1 --port 8000
```

```bash
curl -f http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"longcat-audiodit2","input":"The station is just across the bridge.","seed":1024,"response_format":"wav"}' \
  --output speech.wav
```

For voice cloning, include both `ref_audio` and `ref_text`. Use a WAV URL or a base64 audio data URL for `ref_audio` and the exact spoken transcript for `ref_text`. The server returns a complete WAV in one response.

To clone the sample voice included with the checkpoint, run the following in a second terminal from the download directory.

```bash
python - <<'PY'
import base64
from pathlib import Path

import requests

reference = Path("longcat-audiodit2/assets/prompt.wav").read_bytes()
response = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "model": "longcat-audiodit2",
        "input": "雨停以后，我们沿着河边散步。",
        "ref_audio": "data:audio/wav;base64," + base64.b64encode(reference).decode("ascii"),
        "ref_text": "小偷却一点也不气馁，继续在抽屉里翻找。",
        "seed": 1024,
        "response_format": "wav",
    },
    timeout=480,
)
response.raise_for_status()
Path("clone.wav").write_bytes(response.content)
PY
```

## Regression tests

The LongCat runtime expects a merged checkpoint with UMT5 and WavVAE. The dedicated CPU and real-weight A3 tests below cover this integration in place of the common tiny diffusion model suite.

Run the CPU tests from the repository root with the vLLM-Omni test dependencies and a matching torchaudio installation. They do not load weights.

```bash
python -m pytest -q tests/entrypoints/openai_api/test_longcat_audiodit2_adapter.py \
  tests/diffusion/models/test_longcat_audiodit2.py -m cpu --run-level core_model
```

For the A3 tests, install the LongCat runtime above, stop any manual server on the test device, and set `LONGCAT_MODEL_ROOT` to the directory containing `dmdr/`, `nft/`, and `assets/`.
The suite starts its own server for each checkpoint. It checks weight tying, RoPE, bilingual synthesis, concurrent requests against serial outputs, and cloning with native and 16 kHz references.

```bash
LONGCAT_MODEL_ROOT="$PWD/longcat-audiodit2" \
  python -m pytest -q tests/e2e/online_serving/test_longcat_audiodit2.py --run-level full_model
```

## A3 serving benchmark

Four independent servers ran in parallel on four A3 compute units across two physical cards. Each server used a single device in eager FP32 with one sequence per batch. Clients kept up to 1, 2, 4 or 8 requests in flight against the local speech API. After two warmups per configuration, clients sent the same 24 [Seed-TTS](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval) inputs (12 Chinese and 12 English) with seed `1024`. All 384 measured requests succeeded.

The runs with 1, 2, 4 and 8 clients used A3 devices 4, 5, 6 and 7, respectively, for both checkpoints and both tasks. Devices 4 and 5 shared physical card 2, and devices 6 and 7 shared card 3. Because each client count stayed on one device, the results cannot separate the effect of concurrency from device differences or shared-card contention.

E2E latency includes queueing and ends when the client receives the complete WAV. P95 uses the nearest rank. RTF divides the sum of request latencies by the sum of generated audio durations. Throughput divides completed requests or generated audio seconds by elapsed wall time. TTFP and inter-chunk latency (ICL) are N/A because this endpoint returns one non-streaming WAV.

### Text-to-speech

| Checkpoint | Clients | E2E P50 (s) | E2E P95 (s) | RTF | Requests/s | Audio s/s | TTFP | ICL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| DMDR | 1 | 0.86 | 1.24 | 0.242 | 1.015 | 4.136 | N/A | N/A |
| DMDR | 2 | 1.41 | 3.81 | 0.394 | 1.224 | 4.987 | N/A | N/A |
| DMDR | 4 | 3.02 | 5.42 | 0.787 | 1.181 | 4.814 | N/A | N/A |
| DMDR | 8 | 6.31 | 8.21 | 1.448 | 1.205 | 4.912 | N/A | N/A |
| NFT | 1 | 6.11 | 115.85 | 5.247 | 0.045 | 0.191 | N/A | N/A |
| NFT | 2 | 11.72 | 280.36 | 10.155 | 0.047 | 0.196 | N/A | N/A |
| NFT | 4 | 25.50 | 301.23 | 20.892 | 0.045 | 0.189 | N/A | N/A |
| NFT | 8 | 141.86 | 324.83 | 40.888 | 0.045 | 0.189 | N/A | N/A |

### Reference voice cloning

| Checkpoint | Clients | E2E P50 (s) | E2E P95 (s) | RTF | Requests/s | Audio s/s | TTFP | ICL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| DMDR | 1 | 1.15 | 2.10 | 0.275 | 0.678 | 3.638 | N/A | N/A |
| DMDR | 2 | 1.87 | 7.87 | 0.444 | 0.829 | 4.450 | N/A | N/A |
| DMDR | 4 | 3.90 | 10.25 | 0.902 | 0.799 | 4.287 | N/A | N/A |
| DMDR | 8 | 8.58 | 14.86 | 1.650 | 0.823 | 4.415 | N/A | N/A |
| NFT | 1 | 7.69 | 77.96 | 4.259 | 0.044 | 0.235 | N/A | N/A |
| NFT | 2 | 16.99 | 314.09 | 8.458 | 0.044 | 0.235 | N/A | N/A |
| NFT | 4 | 34.32 | 338.16 | 17.036 | 0.043 | 0.232 | N/A | N/A |
| NFT | 8 | 97.83 | 363.04 | 30.693 | 0.043 | 0.233 | N/A | N/A |

For NFT cloning, the slowest request at concurrency 1 took 309.70 s. With 24 inputs, the nearest-rank P95 is the second-slowest request. At higher concurrency, requests queued behind long generations, increasing latency with little change in throughput.

## Supported features

| Feature | A3 deployment |
| --- | --- |
| Precision and execution | FP32, eager execution |
| Device topology and scheduling | One device, one sequence per batch |
| Audio response | Non-streaming WAV with synthesis and reference cloning |
| Diffusion accelerators | See the [AudioGen support table](../../docs/user_guide/diffusion_features.md#audiogen) |
