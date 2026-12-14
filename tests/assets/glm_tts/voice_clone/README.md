# GLM-TTS voice-clone regression samples

These are the original 24 kHz mono PCM outputs for
[`test_offline_voice_clone_zh`](../../../e2e/offline_inference/test_glm_tts_expansion.py).
Compare each pair to hear the regression in #10979. Neither the test nor the
model uses these files as synthesis inputs.

- Target text — 今天天气真不错，适合出去散散步。
- [Reference](../jiayan_zh.wav) — 他当时还跟线下其他的站姐吵架，然后，打架进局子了。
- Base — `9ca49bcf22d7b9c77691ce817d5e1f4d26177338` with only the CUDA skip removed.
- Fixed — the GLM-TTS implementation in this checkout. The PR records the
  tested commit and SHA-256 comparison against these files.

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

```bash
python -m pytest -q -s tests/e2e/offline_inference/test_glm_tts_expansion.py
sha256sum tests/assets/glm_tts/voice_clone/*.wav
```
