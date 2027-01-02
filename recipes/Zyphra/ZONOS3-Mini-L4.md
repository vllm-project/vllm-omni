# ZONOS3-Mini — L4

> Online non-streaming text-to-speech with preset voices or a speaker
> embedding, served as a two-stage AR + codec pipeline on one NVIDIA L4.

## Summary

- Vendor: Zyphra
- Model: [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini)
- Task: Text-to-speech, 44.1 kHz mono audio
- Mode: Online serving through `/v1/audio/speech`, non-streaming
- Hardware: 1x NVIDIA L4 24GB
- Maintainer: [`@yassienashrafwasfy`](https://github.com/yassienashrafwasfy)

## When to use this recipe

Use this recipe to serve ZONOS3-Mini on a single 24 GB GPU. Stage 0 is a hybrid
Gated DeltaNet and attention model with latent mixture-of-experts layers that
generates ten codebooks per audio frame at 15 frames per second. Stage 1 decodes
the frames with the ZAC-1 codec.

## Supported model contract

| Item | Contract |
| --- | --- |
| Endpoint | `POST /v1/audio/speech`, non-streaming |
| Conditioning | none, a preset `voice`, or a 192-value `speaker_embedding`; `voice` and `speaker_embedding` are mutually exclusive |
| Preset voices | the embeddings under `gguf/voices/<Language>/<Name>.embedding.npy` in the model repository, for example `rupert` and `imogen` |
| Languages | the names listed in [`languages.json`](../../vllm_omni/model_executor/models/zonos3/languages.json) |
| Audio out | 44.1 kHz mono |
| Generation budget | `max_new_tokens` up to 2000 frames; a response cut at the budget is reported through the `X-Audio-Truncated` header |
| Sampling extras | `extra_params`: `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `repetition_window`, `repetition_codebooks`, `min_frames` |
| Rejected requests | `ref_audio` voice cloning, reference-code prefixes, word timestamps, streaming, instructions and voice design, steering, LACI and CFG |

## References

- Upstream model card: [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini)
- Integration package: [`vllm_omni/model_executor/models/zonos3/`](../../vllm_omni/model_executor/models/zonos3/)
- Deploy config: [`vllm_omni/deploy/zonos3.yaml`](../../vllm_omni/deploy/zonos3.yaml)
- Speech API: [`docs/serving/speech_api.md`](../../docs/serving/speech_api.md)

## Hardware

- Accelerator model and per-device memory: NVIDIA L4, 23034 MiB
- Number of devices: 1
- Device interconnect: not used (single GPU)
- Qualification scope: online serving with the default deploy config below

## Software environment

- OS: Linux x86_64
- Python: 3.12
- Driver / runtime: driver 580.82.07, CUDA 13.0, PyTorch 2.14.0, Triton 3.8.0
- vLLM version: 0.36.0
- vLLM-Omni version or commit: `99214dfcf` (main) plus the ZONOS3-Mini integration
- Other packages: transformers 5.25.1, flashinfer-python 0.7.6.post1, zyphra-textnorm 0.3.2

## Command

Install the `zonos3` extra, which provides the `zyphra-textnorm` text
normalizer:

```bash
pip install -e '.[zonos3]'
```

Serve the model with the default deploy config:

```bash
vllm serve Zyphra/ZONOS3-Mini --omni \
  --served-model-name Zyphra/ZONOS3-Mini \
  --deploy-config vllm_omni/deploy/zonos3.yaml \
  --port 8091
```

## Verification

```bash
curl -s http://localhost:8091/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "Zyphra/ZONOS3-Mini", "input": "Hello, welcome to the station.", "voice": "rupert", "response_format": "wav"}' \
  --output zonos3.wav
```

`tests/e2e/online_serving/test_zonos3_mini.py` sends four concurrent requests
(no conditioning, a preset voice, a speaker embedding and a second preset
voice), checks that each returns a 44.1 kHz WAV with distinct audio, and checks
that unsupported requests are rejected:

```bash
pytest tests/e2e/online_serving/test_zonos3_mini.py -m "slow and L4 and tts" --run-level full_model -s
```

## Notes

- Memory usage: after eight single requests the L4 reported 14608 MiB used of 23034 MiB
  with the default deploy config (bfloat16 stage 0, `gpu_memory_utilization`
  0.6 for stage 0 and 0.25 for stage 1).
- Quality check: on this L4 the served pipeline gave a word error rate of 0.00%
  on 20 English sentences, transcribed with Whisper large-v3. Whisper large-v3
  does not fit next to the server on 24 GB, so generate the audio first and
  transcribe it afterwards.
- Smaller GPUs: both stages claim a fraction of device memory through
  `gpu_memory_utilization`. Copy `vllm_omni/deploy/zonos3.yaml`, lower these
  values for your device and pass the copy with `--deploy-config`. The values
  are not measured here.
- Speed: single-request latency is behind Zyphra's own runtime, because this
  integration runs eagerly and samples on the Python side.
- Key flags: `async_scheduling`, prefix caching and tensor, pipeline or expert
  parallelism are refused when the model starts.
- Known limitations: streaming, voice cloning from `ref_audio` and fine-tuned
  checkpoints are not supported or not verified. Only the L4 is qualified for
  this recipe.

### Observation on a Tesla T4 (not a qualified profile)

This is a measured observation, not a provided profile. It was made with vLLM
0.35.0, before the versions listed above. On a Colab Tesla T4 (compute
capability 7.5):

- `dtype: bfloat16` is rejected at startup with "Bfloat16 is only supported on
  GPUs with compute capability of at least 8.0".
- Stage 0 worked with `dtype: float16` in a copy of the deploy config passed
  with `--deploy-config`.
- The first start took 250 s until the server was healthy, so pass
  `--stage-init-timeout 1800` to `vllm serve`.
- The whole-device peak read from `nvidia-smi` was 10439 MiB with one request
  at a time and 10455 MiB with four concurrent requests, using the default
  `gpu_memory_utilization` values.

## Supported features

| Feature | Status |
| --- | --- |
| Non-streaming `/v1/audio/speech` | ✅ |
| Preset voices and `speaker_embedding` | ✅ |
| Concurrent requests (`max_num_seqs` 4) | ✅ |
| Streaming | ❌ |
| Voice cloning from `ref_audio` | ❌ |
| Tensor, pipeline or expert parallelism | ❌ (refused at startup) |
| Prefix caching, async scheduling | ❌ (refused at startup) |
| CUDA graphs | ❌ (both stages run eagerly) |
