# Magenta RealTime 3

Magenta RealTime 3 is a 2.3B streaming music accompaniment model. It accepts
48 kHz stereo `pcm_f32le` and emits 48 kHz stereo PCM16/WAV over the unified
duplex endpoint.

## Serve

```bash
python -m vllm_omni.entrypoints.cli.main serve \
  /path/to/google/magenta-realtime-3 \
  --omni \
  --deploy-config vllm_omni/deploy/magenta_realtime_3.yaml
```

The official checkpoint is CC BY 4.0. The service keeps FP32 weights and
matmul/norm precision by default to preserve parity with the JAX reference.

Install the optional style-conditioning runtime when using text instructions
or `ref_audio`:

```bash
pip install 'vllm-omni[magenta-realtime]'
```

## Session

Use `WS /v1/realtime?duplex=1` with `input_audio_format: pcm_f32le`,
`sample_rate_hz: 48000`, and `output_audio_format: pcm16`. Set `turn_detection`
to `null` and send one stereo 40 ms append (3,840 float samples) per live
input tick. The model produces one 40 ms stereo output frame after the
one-frame causal codec delay.

Optional `extra_body` controls:

- `role`: `bass`, `drums`, `other`, or a role combination.
- `guidance`: `musiccoca`, `audio`, and `role` scales.
- `style_tokens`: 12 MusicCoCa RVQ tokens for precomputed style conditioning.

Text `instructions` is converted to MusicCoCa style tokens at session open.
