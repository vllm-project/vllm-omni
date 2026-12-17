# Qwen3-TTS 0.6B CustomVoice on RTX 5070 Laptop 12GB

## Summary

- Vendor: Qwen
- Model: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- Task: Text-to-speech
- Mode: Online serving with the OpenAI-compatible speech API
- Hardware: 1x NVIDIA GeForce RTX 5070 Laptop GPU, 12231 MiB
- Maintainer: Community

## When to use this recipe

Use this profile to serve the 0.6B CustomVoice checkpoint on one RTX 5070
Laptop GPU with 12 GB of memory. On the tested software stack, the bundled
`0.30/0.30` stage budgets do not provide enough stage-0 KV cache for a
4096-token context. The `0.35/0.15` per-stage overrides below started both
stages and completed the tested online requests.

## Supported model contract

See [`Qwen3-TTS.md`](./Qwen3-TTS.md) for the shared task, speaker, language,
and API contract. This profile qualifies only the 0.6B CustomVoice checkpoint.

| Task | Model | Profile status | Topology |
| --- | --- | --- | --- |
| CustomVoice synthesis in English and Chinese | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | Online requests completed; review audio for application-specific pronunciation and style quality | Two stages share GPU 0; TP=1 per stage |
| VoiceDesign, Base, and 1.7B checkpoints | Other Qwen3-TTS checkpoints | Not tested on this profile | — |

## References

- Shared recipe: [`Qwen3-TTS.md`](./Qwen3-TTS.md)
- Deploy config: [`vllm_omni/deploy/qwen3_tts.yaml`](../../vllm_omni/deploy/qwen3_tts.yaml)
- Online serving example: [`examples/online_serving/text_to_speech/qwen3_tts/`](../../examples/online_serving/text_to_speech/qwen3_tts/)
- Related issue: [#2645](https://github.com/vllm-project/vllm-omni/issues/2645)

## Hardware

- Accelerator model and per-device memory: NVIDIA GeForce RTX 5070 Laptop GPU, 12231 MiB
- Number of devices: 1
- Device interconnect: not applicable, single device
- Host memory: no CPU offload; host memory was not a limiting factor in this run
- Qualification scope: native Ubuntu 24.04.5 LTS, single-GPU online serving, 0.6B CustomVoice, `max_model_len=4096`, and request concurrency 1, 2, and 4

## Software environment

- OS: Ubuntu 24.04.5 LTS
- Python: 3.12.3
- Driver / runtime: NVIDIA driver 595.99.02; CUDA Toolkit 13.2
- PyTorch: 2.14.0+cu132
- Triton: 3.8.0
- FlashInfer: 0.7.6.post1
- vLLM version: 0.35.0
- vLLM-Omni version: `0.35.0rc2.dev154+gce6901b5a.d20261216`
- vLLM-Omni commit: `ce6901b5a9cc07d130be2c989cec47e70b92d729`
- Model revision: `85e237c12c027371202489a0ec509ded67b5e4b5`

## Command

Run from the vLLM-Omni repository root. Download the tested checkpoint revision
to a local directory first, then start the server from that directory:

```bash
MODEL_DIR=/path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
    --revision 85e237c12c027371202489a0ec509ded67b5e4b5 \
    --local-dir "$MODEL_DIR"

vllm serve "$MODEL_DIR" \
    --deploy-config vllm_omni/deploy/qwen3_tts.yaml \
    --omni --port 8091 \
    --stage-overrides '{"0":{"gpu_memory_utilization":0.35},"1":{"gpu_memory_utilization":0.15}}'
```

Replace `/path/to` with a writable model directory. The pinned revision keeps
the checkpoint used for this qualification reproducible.

## Verification

English synthesis:

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H 'Content-Type: application/json' \
    -d '{"input":"Hello, this is a Qwen3-TTS serving test.","voice":"vivian","language":"English"}' \
    --output english.wav
```

Chinese synthesis:

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H 'Content-Type: application/json' \
    -d '{"input":"你好，这是 Qwen3-TTS 中文语音合成测试。","voice":"vivian","language":"Chinese"}' \
    --output chinese.wav
```

Emotion/style instruction with the same text and speaker as a neutral control:

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H 'Content-Type: application/json' \
    -d '{"input":"I am delighted to share this result with you.","voice":"vivian","language":"English"}' \
    --output neutral.wav

curl -X POST http://localhost:8091/v1/audio/speech \
    -H 'Content-Type: application/json' \
    -d '{"input":"I am delighted to share this result with you.","voice":"vivian","language":"English","instructions":"Speak with excitement"}' \
    --output excited.wav
```

English and Chinese requests, the neutral/excited pair, a second preset speaker,
longer text, repeated requests, and a WebSocket streaming request returned
audio. The returned files were 24 kHz mono 16-bit PCM WAV. These checks confirm
request completion and audio output; listen to the files to assess pronunciation,
voice quality, and whether the style instruction is perceptible.

## Notes

- Memory usage: stage 0 loaded 2.16 GiB of weights and reported 1.63 GiB of KV
  cache; stage 1 loaded 0.22 GiB of weights. Whole-device `nvidia-smi`
  sampling at approximately 100 ms measured 5844 MiB idle after startup, a
  maximum of 5939 MiB during startup, and a maximum of 5868 MiB during the
  unprofiled benchmark. These are sampled device-wide values, not process-only
  or instantaneous peaks.
- Key flags: `--omni` selects the Omni pipeline. The measured memory budgets
  are stage-specific because the talker and code2wav stages share one GPU.
- Memory constraint: with `max_model_len=4096`, the default stage-0 budget of
  `0.30` provided 0.27 GiB of KV cache, below the required 0.44 GiB. The tested
  `0.35/0.15` stage budgets started successfully. Other candidate budget pairs
  were not measured.
- Blackwell compatibility: the tested GPU reports compute capability 12.0 and
  completed the listed workload with this software stack. No separate
  Blackwell-specific compatibility patch was required or identified in this
  run; this is not a qualification of other Blackwell GPUs or software stacks.
- Benchmark: `vllm bench serve --omni`, `openai-audio-speech` backend, 30
  requests per trial, 2 warmups, and 3 trials per concurrency (270 formal
  requests total). Values below are medians across the three trials.

  | Concurrency | Successes | Throughput (req/s) | E2E p50 (ms) | E2E p95 (ms) | Audio TTFP p50 (ms) | Mean RTF |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 1 | 90/90 | 0.871 | 1133 | 1379 | 30.2 | 0.2115 |
  | 2 | 90/90 | 1.484 | 1309 | 1549 | 46.7 | 0.2430 |
  | 4 | 90/90 | 2.056 | 1864 | 2236 | 73.7 | 0.3418 |

  Audio TTFP is time to the first valid audio payload. RTF is generation time
  divided by generated audio duration.
- Known limitations: tested only on the RTX 5070 Laptop GPU and the software
  and model revisions above. Latency and whole-device memory vary with host
  load. Subjective audio quality and emotion/style perception require listening
  review. VoiceDesign, Base, 1.7B variants, and concurrency above 4 were not
  tested.

## Supported features

| Feature | Status on this profile | Topology / guide |
| --- | --- | --- |
| Online CustomVoice synthesis | English and Chinese requests completed | Two stages on one GPU; see [Qwen3-TTS API and examples](./Qwen3-TTS.md) |
| Preset speaker and style instruction | Requests returned audio; perceptual effect awaits listening review | CustomVoice; see [Qwen3-TTS guide](./Qwen3-TTS.md) |
| Chunked audio streaming | WebSocket client received four chunks | Single server; see [Qwen3-TTS guide](./Qwen3-TTS.md) |
| VoiceDesign and Base tasks; 1.7B checkpoints | Not tested | Not qualified on this profile |
