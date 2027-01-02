# MiniCPM-o 5.5 duplex audio CUDA graphs on NVIDIA H20

Use the [H20 overlay](MiniCPM-o-5_5-H20.yaml) with two H20-3e GPUs when
long listening sessions repeatedly reach 950 cached audio positions. The
Thinker runs in BF16 on GPU 0. The Talker and Code2Wav share GPU 1.

The default audio encoder captures history buckets `[250, 500, 750, 900]`.
Steady rows use the smallest bucket that fits their effective history. The
overlay captures one additional bucket at `950`. Before adding buckets,
count steady overflows by history length after the window reset check and
count non-steady rows separately. Each additional capture consumes device
memory. See the [duplex design](../../docs/design/fullduplex.md#minicpm-o-55-duplex).

## Start the server

Use a local `openbmb/MiniCPM-o-5_5` snapshot and the
[CUDA duplex environment](../../docs/serving/realtime_duplex_api.md#minicpm-o-55).
Run from the repository root and set `MODEL_PATH` to the snapshot directory.

```bash
DEPLOY=recipes/OpenBMB/MiniCPM-o-5_5-H20.yaml
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=duplex \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    python -m vllm_omni.entrypoints.cli.main serve "$MODEL_PATH" \
    --omni --trust-remote-code --host 127.0.0.1 --port 8099 \
    --deploy-config "$DEPLOY" --stage-init-timeout 1800 --init-timeout 1800
```

Check `curl -fsS http://127.0.0.1:8099/health`. The `Captured MiniCPM-o streaming
audio encoder CUDA graphs` log should report batch sizes 1 and 2 and the
five cache buckets. For the baseline, restart with `DEPLOY` set to
`vllm_omni/deploy/minicpmo_5_5.yaml` and keep the rest of the command fixed.

## H20 comparison

The trace used two interleaved [duplex sessions](../../docs/serving/realtime_duplex_api.md#open-a-session)
at `ws://127.0.0.1:8099/v1/realtime?duplex=1`. Repeat the repository's
`tests/assets/minicpmo_4_5/response_required_16k.wav` and
`tests/assets/minicpmo_4_5/text_stream_number_16k.wav` to 34 seconds of
16 kHz mono PCM16, one input per session. Use checkpoint voices
`assets/ref_audio_en.wav` and `assets/ref_audio_zh.wav` respectively.
Set `force_listen_count: 48` and `ls_speak_threshold: 0.0` in session
`extra_body`, with temperature 0 and `max_output_tokens: 16`. Send one
second of audio per second, with the second session starting 200 ms later.
Send a final 250 ms from the tail and commit with `create_response=False`.
Repeat the pair twice for each configuration. Record CUDA events around
encoder calls, sample device memory every 100 ms, and use a separate replay
to compare embeddings, valid KV for the last audio unit, and cache lengths.

The measurements used snapshot `22e33b1e4e59ae15bf1ea925605e6c79917dfd32`
and vLLM-Omni `a623d2a2e6e5c21a82e6349de2a92a5c599b722d`.

| Metric | Default | H20 overlay |
| --- | ---: | ---: |
| Graph replay rows | 96 / 140 (68.57%) | 100 / 140 (71.43%) |
| Non-steady eager rows | 4 | 4 |
| Steady overflow rows | 40 | 36 |
| Encoder GPU p50 / p95 | 3.65 / 7.11 ms | 3.41 / 6.65 ms |
| Sampled peak GPU 0 / GPU 1 | 134,971 / 63,663 MiB | 134,989 / 63,609 MiB |

Each history length from 950 to 1,400, in steps of 50, overflowed four
times with the default buckets. The overlay recovered the four rows at
950 and allocated 72.1 MiB more during audio graph capture. The 16 matched
embedding and KV comparisons were bitwise equal, including two window
resets. These measurements cover the listening trace and encoder stage.
[E02 experiment and scope](https://github.com/vllm-project/vllm-omni/issues/13382#issuecomment-8298298216)
