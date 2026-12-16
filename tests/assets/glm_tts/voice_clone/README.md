# GLM-TTS voice-clone regression samples

These are the original 24 kHz mono PCM outputs for
[`test_offline_voice_clone_zh`](../../../e2e/offline_inference/test_glm_tts_expansion.py).
Compare each pair to hear the regression in #10979. Neither the test nor the
model uses these files as synthesis inputs.

- Target text — 今天天气真不错，适合出去散散步。
- [Reference](../jiayan_zh.wav) — 他当时还跟线下其他的站姐吵架，然后，打架进局子了。
- Base — `9ca49bcf22d7b9c77691ce817d5e1f4d26177338` with only the CUDA skip removed.
- Fixed — `b1c41dd4d55901b8ab5c4b3cc6b7015b8f5ade47`. The capture copied each WAV
  before the ASR check, without resampling or trimming.

| Mode | Base | Fixed | Whisper small text cosine |
| --- | --- | --- | --- |
| Sync | [20.20 s](base_sync.wav) | [3.38 s](fixed_sync.wav) | 0.160 → 1.000 |
| Async chunk | [20.20 s](base_async_chunk.wav) | [3.38 s](fixed_async_chunk.wav) | 0.094 → 1.000 |

One request per mode on an NVIDIA L20X with vLLM 0.35.0, PyTorch 2.14.0+cu130,
Transformers 5.22.0 and `zai-org/GLM-TTS` at
`b3feb691fa4cf590eec4418f6275f95220e58844`. Both stages use eager execution.
Stage 0 uses bfloat16 and seed 42. Stage 1 uses float32. The offline caller
receives the complete output in both modes.

The test checks a text cosine above 0.9 and output shorter than this 5.469 s
reference. Use those criteria across platforms. Exact WAV equality only
identifies the captured run. It is not a portability requirement.

## Recorded stage events

Each run processed one prompt with 137 reference speech tokens. Times are
from the engine logs on 2026-12-14 (UTC+8). The last two columns record
the shutdown of each replica after the offline call returned.

| Run | AR ready | DiT ready | Output samples | AR stopped | DiT stopped |
| --- | --- | --- | --- | --- | --- |
| Base `sync` | 13:07:29 | 13:08:05 | 484800 | 13:08:59 | 13:09:03 |
| Base `async_chunk` | 13:09:46 | 13:10:18 | 484800 | 13:11:11 | 13:11:15 |
| Fixed `sync` | 16:31:58 | 16:32:34 | 81120 | 16:33:16 | 16:33:20 |
| Fixed `async_chunk` | 16:33:59 | 16:34:34 | 81120 | 16:34:47 | 16:34:51 |

```bash
python -m pytest -q -s tests/e2e/offline_inference/test_glm_tts_expansion.py
sha256sum tests/assets/glm_tts/voice_clone/*.wav
```
