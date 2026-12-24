# Vidu S3 Avatar Pro on Ascend 910B2C

This example uses the official W4A8 Avatar Pro checkpoint, a TP4 backbone and a
CP4 refiner on separate cards. It reuses the official Mini example **inputs** and
stream validation code; the Pro path loads `avatar-pro/backbone/quantized`.
The `best` profile is byte-identical to the staged Pro control at 768×1376
and remains above the real-time limit. The `v28` profile was verified at
576×1024 with the same 721 frames, seed and step counts. All nine tested
warm requests passed both timing limits and matched the same-resolution
reference media.

On the prepared host, run from the workspace root:

```bash
bash reports/vidu_avatar_pro_realtime_20261215/reproduce.sh \
  best official-full /tmp/vidu-pro-721-replay 2
bash reports/vidu_avatar_pro_realtime_20261215/reproduce.sh \
  gmm official-full /tmp/vidu-pro-721-control 2
bash reports/vidu_avatar_pro_realtime_20261215/reproduce.sh \
  v28 official-full /tmp/vidu-pro-576-v28 4 --resolution 384
bash reports/vidu_avatar_pro_realtime_20261215/pair_576_v28.sh \
  /tmp/vidu-pro-576-v28-pair
```

The first request is cold; subsequent requests reuse the loaded engine. Each
request saves the playable MP4 prefix, the full MP4 and per-window timestamps.
The `eager` profile is the original staged W4A8 arithmetic and is intended for
short reference checks. Use `smoke … 2 --frames 49 --resolution 512` for the
paired baseline in InferRSI. Runs hold eight NPU locks and exit after the last
request.

The launch scripts use the workspace `tools/npu-run` and CANN environment shim.
`VIDU_MODEL_ROOT`, `VIDU_RUNTIME_ROOT`, `VIDU_PYTHON`, `VIDU_RUN_TIMEOUT` and
`VIDU_REQUEST_TIMEOUT` can override the prepared defaults.
