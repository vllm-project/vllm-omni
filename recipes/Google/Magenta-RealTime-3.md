# Magenta RealTime 3

Magenta RealTime 3 is a 2.3B streaming music accompaniment model. It accepts
48 kHz stereo `pcm_f32le` and emits 48 kHz stereo PCM16/WAV over the unified
duplex endpoint.

## Tested environment

- NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB, one GPU
- Python 3.12, PyTorch 2.14.0+cu130, vLLM 0.35.0
- Google MRT3 Base `d432ee581d834114ee99e1b11cca1b1d91f5b61b`

## Serve

```bash
python -m vllm_omni.entrypoints.cli.main serve \
  /path/to/google/magenta-realtime-3 \
  --omni \
  --deploy-config vllm_omni/deploy/magenta_realtime_3.yaml
```

The [official checkpoint](https://huggingface.co/google/magenta-realtime-3)
is CC BY 4.0. MRT3 Base requires unquantized FP32 to preserve the JAX
reference's RVQ decisions. Use a single CUDA GPU per replica. The deployment
admits four sessions by default. Eight sessions are a stress configuration:
measure tail latency and playout stalls before increasing the limit. Adjust
`max_sessions`, `max_num_seqs`, `ar_default_generation_min_batch_size` and
`mrt3_graph_sizes` together. Set `enforce_eager: true` to disable frame graphs.

Keep `max_num_batched_tokens` at `max_model_len - 1` or higher. Each append adds
one prompt token, and vLLM 0.36.0 lowers `max_model_len` to fit this budget for
models without a KV cache, which ends sessions early. The default of 90112 is a
limit of about one hour per session at 25 appends per second. On an RTX PRO 4500
it raised GPU memory after startup by about 1 GiB compared with a budget of 64.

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
one-frame causal codec delay. The first output is masked for decoder priming.
For continuous input, open with the following `session.update` and wait for
`session.updated` before sending `input_audio_buffer.append` events:

```json
{
  "type": "session.update",
  "session": {
    "modalities": ["audio"],
    "input_audio_format": "pcm_f32le",
    "sample_rate_hz": 48000,
    "output_audio_format": "pcm16",
    "turn_detection": null,
    "extra_body": {"clock": "input", "auto_response": true}
  }
}
```

Each append carries base64-encoded interleaved left/right PCM (15,360 bytes
before encoding). Each full PCM16 output frame contains 7,680 bytes. The
`input_audio_buffer.processed` event reports position in milliseconds per
channel, including the priming input. Send at the input cadence rather than
waiting for audio from the first append.

Optional `extra_body` controls:

- `role`: `bass`, `drums`, `other`, or a role combination.
- `guidance`: `musiccoca`, `audio`, and `role` scales.
- `style_tokens`: 12 MusicCoCa RVQ tokens for precomputed style conditioning.

Text `instructions` is converted to MusicCoCa style tokens at session open.

## Verification

Run the model contract tests from the checkout with the test dependencies installed:

```bash
python -m pytest -q tests/model_executor/models/test_magenta_realtime_3.py
```

With the server running, send the session above, followed by 100 appends at
40 ms intervals. Expect 100 ordered acknowledgements, a final `audio_end_ms`
of 4000, and 99 output frames (760,320 PCM16 bytes). End with `session.close`
and wait for `session.closed`. On the tested GPU, four synchronized streams
kept p95 below the 40 ms frame period in two 30 s loopback runs. Eight
exceeded that budget. These observations exclude client network latency.
