# GLM-ASR-Nano-2512 for speech transcription — L4

## Summary

- Vendor: zai-org
- Model: `zai-org/GLM-ASR-Nano-2512` (snapshot `61ba4e0b3309b6656edea3e93e419f7bd5c61957`)
- Task: Whole-utterance speech transcription (Chinese and English audio to text)
- Mode: Online serving (`POST /v1/audio/transcriptions`) and offline `Omni` inference
- Hardware: 1x NVIDIA L4 24GB
- Maintainer: Community

## When to use this recipe

Use this recipe to deploy `zai-org/GLM-ASR-Nano-2512` as a standalone single-stage speech transcription service in vLLM-Omni on a single 24 GB NVIDIA L4 GPU, reusing upstream vLLM's native `GlmAsrForConditionalGeneration` model, processor, and transcription endpoint.

## Supported model contract

| Surface | Status | Details |
| --- | --- | --- |
| `POST /v1/audio/transcriptions` | Supported | Multipart file upload (`json`, `text`, and `stream=true` SSE) |
| `POST /v1/audio/translations` | Unsupported | Rejected before inference with HTTP 400 pointing to `/v1/audio/transcriptions` |
| Offline `Omni.generate` | Supported | Use `build_glmasr_prompt(model_config, audio, sample_rate)` |

| Property | Contract |
| --- | --- |
| Input modality | 1 audio clip per prompt (`limit_mm_per_prompt: {audio: 1}`), mono waveform resampled to 16 kHz |
| Output modality | Text transcript (`max_tokens: 1024`, greedy default `temperature: 0.0`) |
| Default deployment profile | Single stage (`stage_id: 0`, `LLM_AR`, `tensor_parallel_size: 1`, `async_chunk: false`) |
| `trust_remote_code` | Not required (`False`) |

## References

- Upstream model card: [zai-org/GLM-ASR-Nano-2512 on Hugging Face](https://huggingface.co/zai-org/GLM-ASR-Nano-2512)
- User guide: [`docs/models/glm_asr.md`](../../docs/models/glm_asr.md)
- Default deploy config: [`vllm_omni/deploy/glmasr.yaml`](../../vllm_omni/deploy/glmasr.yaml)

## Hardware

- Accelerator model and per-device memory: NVIDIA L4, 24 GB (23,034 MiB)
- Number of devices: 1
- Device interconnect: Single-GPU PCIe (no multi-GPU interconnect required)
- Host memory: Standard single-GPU host RAM (no CPU offload required)
- Qualification scope: Verified on 1x NVIDIA L4 24GB (CUDA 13.0, Model Runner V2). Other NVIDIA SKUs, AMD ROCm, Intel XPU, and Ascend NPU are not qualified by this recipe.

## Software environment

- OS: Linux (x86_64)
- Python: 3.13.16
- Driver / runtime: NVIDIA driver 580.82.07, CUDA 13.0, PyTorch 2.14.0+cu130
- vLLM version: 0.34.0 (`vllm[audio]`)
- vLLM-Omni version or commit: Source checkout targeting vLLM 0.34.0

## Command

Start the standalone Omni transcription server (`--omni` is required to select the Omni pipeline):

```bash
vllm serve zai-org/GLM-ASR-Nano-2512 --omni --port 8000
```

## Verification

Transcribe an audio file (JSON response):

```bash
curl --fail-with-body http://localhost:8000/v1/audio/transcriptions \
    -F model=zai-org/GLM-ASR-Nano-2512 \
    -F file=@tests/assets/glm_tts/jiayan_zh.wav \
    -F response_format=json \
    -F temperature=0
```

Verify streaming SSE output (`stream=true`) and plain text (`response_format=text`), and confirm that `/v1/audio/translations` is rejected with HTTP 400:

```bash
curl --fail-with-body http://localhost:8000/v1/audio/transcriptions \
    -F model=zai-org/GLM-ASR-Nano-2512 \
    -F file=@tests/assets/glm_tts/jiayan_zh.wav \
    -F response_format=json \
    -F stream=true \
    -F temperature=0

curl -i http://localhost:8000/v1/audio/translations \
    -F model=zai-org/GLM-ASR-Nano-2512 \
    -F file=@tests/assets/glm_tts/jiayan_zh.wav
```

For offline inference, use the Python snippet in [`docs/models/glm_asr.md`](../../docs/models/glm_asr.md#offline-inference).

## Notes

- Memory usage: ~3.98 GiB for BF16 model weights on 1x NVIDIA L4 24GB (Model Runner V2 with `torch.compile` and CUDA graphs enabled by default).
- Key flags: `--omni` selects `GLMASR_PIPELINE` and `vllm_omni/deploy/glmasr.yaml`; `--trust-remote-code` is not needed.
- Known limitations: Translation requests to `/v1/audio/translations` return HTTP 400; corrupted audio or 1-sample clips return HTTP 400 validation errors.

## Supported features

| Feature | Status | Notes |
| --- | --- | --- |
| OpenAI `/v1/audio/transcriptions` | Supported | JSON, plain text, and SSE streaming (`stream=true`); see [`docs/models/glm_asr.md`](../../docs/models/glm_asr.md) |
| Offline `Omni.generate` | Supported | Uses `build_glmasr_prompt` with automatic mono resampling |
| OpenAI `/v1/audio/translations` | Unsupported | Blocked pre-inference via `OmniServingCapability.AUDIO_TRANSLATIONS` (HTTP 400) |
| Multi-GPU tensor parallelism / non-CUDA backends | Unqualified | Default profile is `TP=1` on CUDA L4 |
