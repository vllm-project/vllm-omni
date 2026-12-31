# GroovaMusic Producer on one RTX 3090

## Summary

Serve inclusionAI GroovaMusic Producer from a local checkpoint with vLLM-Omni.
One GPU handles optional ABC planning, audio generation and streaming VAE decoding.

## When to use this recipe

Use this configuration for up to four concurrent lyrics-to-music requests.
Allow time for the first VAE window and, with planning enabled, the entire ABC pass.

## Supported model contract

| Field | Contract |
| --- | --- |
| Endpoint | Online `POST /v1/audio/speech` |
| Required prompt | Nonempty `instructions` for style and `input` for lyrics |
| Planning | `extra_params.cot` is a boolean, default `false`. The server consumes the generated score internally. |
| Duration | `max_new_tokens` from 11 to 2500 audio steps. Each step adds four frames at 25 Hz. Generation can stop early. |
| Context | 8192 tokens shared by prompt, optional plan and audio budget |
| Stream | Signed 16-bit little-endian PCM, 48 kHz, interleaved stereo |
| Randomness | Top-level `seed` defaults to 42 and controls per-request Flow noise and history perturbation. |

## References

- [Model and checkpoint terms](https://huggingface.co/inclusionAI/GroovaMusic)
- [Deployment configuration](../../vllm_omni/deploy/groovamusic.yaml)
- [Online concurrency and slot reuse test](../../tests/e2e/online_serving/test_groovamusic.py)

## Hardware

One NVIDIA GeForce RTX 3090 with 24 GB of VRAM. The deployment sets
`gpu_memory_utilization` to 0.75 and `vae_batch_size` to 2.

## Software environment

Validated on Ubuntu 22.04 with driver 580.105.08, Python 3.12.3, PyTorch
2.14.0+cu130, vLLM 0.36.0 and Transformers 5.22.2. Install vLLM-Omni from
this checkout. The runtime includes the model and VAE implementations.

## Command

Run from the repository root. Point `MODEL` at the complete Producer checkpoint
with the root `config.json`, the `groova/` tokenizer and weights, and the
`msvae/` configuration and weights.

```bash
export MODEL=/path/to/GroovaMusic
python -m vllm_omni.entrypoints.cli.main serve "$MODEL" \
    --omni --host 127.0.0.1 --port 45793 --disable-log-stats \
    --deploy-config vllm_omni/deploy/groovamusic.yaml
```

## Verification

In another shell with the same `MODEL` value, run the following client.
At the full 76-step budget the WAV contains 12.16 seconds of audio.

```python
import os
import wave

import requests

payload = {
    "model": os.environ["MODEL"],
    "instructions": "Acoustic folk, warm male vocal, fingerpicked guitar",
    "input": "[verse]\nRiver stones remember rain\nClouds return along the lane\n" * 4,
    "extra_params": {"cot": False},
    "seed": 42,
    "max_new_tokens": 76,
    "stream": True,
    "stream_format": "audio",
    "response_format": "pcm",
}
with requests.post(
    "http://127.0.0.1:45793/v1/audio/speech", json=payload, stream=True, timeout=900
) as response, wave.open("folk.wav", "wb") as wav:
    response.raise_for_status()
    wav.setparams((2, 2, 48000, 0, "NONE", "NONE"))
    for chunk in response.iter_content(None):
        wav.writeframesraw(chunk)
    assert 0 < wav.getnframes() <= 76 * 7680
    print(wav.getnframes() / 48000, "seconds")
```

In one warm run without profiling, four simultaneous requests with different
lyrics and styles, seeds 420–423, `cot=false` and 200 steps each produced
128 seconds of audio in 55.26 seconds. First audio arrived in 19.74–20.60
seconds. Aggregate throughput was 2.32 seconds of audio per wall second.

## Notes

- The first 300 frames cover 12 seconds. The VAE emits 10 seconds and keeps
  context for the next window. Finalization flushes the remaining samples.
- `enforce_eager: true` disables engine graph capture. The worker captures
  ABC and Audio LM graphs for decode and for prefill or mixed batches up to
  2048 tokens. Flow shares their pool. Larger LM inputs run eagerly.
- The VAE uses a separate stream and pool for 300- and 350-frame windows.
  Variable tails run eagerly. All graphs are captured at startup.
- Request seeds follow batch reordering. Floating-point differences across
  batch shapes can still change the generated audio.

## Supported features

| Feature | Support |
| --- | --- |
| [Speech API](../../docs/serving/speech_api.md) | Online PCM streaming with optional internal ABC planning |
| Scheduling | Async, single stage, separate ABC and audio batches |
| Prefix caching and chunked prefill | Disabled |
| Offline generation, external scores, ABC-only output and reference audio | Unsupported |
