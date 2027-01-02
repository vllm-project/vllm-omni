# VibeVoice-Realtime-0.5B on NVIDIA H20

## Summary

- Vendor: Microsoft
- Model: `microsoft/VibeVoice-Realtime-0.5B`
- Task: cached-prompt English text-to-speech
- Mode: model-level non-streaming `forward` validation; full OpenAI service is not claimed
- Hardware: 1x NVIDIA H20 96GB

## Supported contract

The local `VibeVoiceRealtimeForConditionalGeneration` wrapper loads the official realtime model directly from `model.safetensors`, uses a cached voice preset and returns 24 kHz mono audio through `OmniOutput`. It does not accept arbitrary `ref_audio`; use `voice` to select a preset. Streaming responses are rejected by the serving adapter.

## Pinned assets and environment

- Checkpoint revision: `6bce5f06044837fe6d2c5d7a71a84f0416bd57e4`
- Official source revision: `16fb2cb1217c9934a886e1948ffb06120caa2df5`
- Tokenizer: `Qwen/Qwen2.5-0.5B`
- Voice preset: `en-Carter_man.pt`
- Runtime used for validation: vLLM 0.36.0 and Transformers 5.22.0

Set these paths for the official source and processor:

```bash
export VIBEVOICE_SOURCE=/path/to/VibeVoice
export VIBEVOICE_QWEN_TOKENIZER=/path/to/qwen2.5-0.5b
export VIBEVOICE_VOICE_PRESET_DIR="$VIBEVOICE_SOURCE/demo/voices/streaming_model"
```

The Transformers 5.22 validation environment used compatibility-only changes in the external official source: duplicate tokenizer registration is allowed, `tie_weights` accepts the new keyword, and the old cached `DynamicCache` objects are converted to the new layer representation. These are not model-weight changes.

## Validation

- Adapter tests: 3 passed.
- Official realtime generation: 32,000 samples at 24 kHz, 1.333 seconds.
- Omni wrapper forward: 32,000 finite samples at 24 kHz, 1.333 seconds, with non-zero RMS.
- Pre-commit on the adaptation files passed; shellcheck was unavailable on the host.

The full vLLM-Omni server and `/v1/audio/speech` were not validated. The wrapper result is a real model-level result, not a claim of complete online serving support.
