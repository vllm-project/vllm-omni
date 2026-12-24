# Vidu S3 Avatar Pro video WebSocket

The launcher runs the Ascend 910B2C TP4/CP4 profile on `127.0.0.1`.
It uses Pro BSND attention, tiled video Q/K rotary, single-pass expert FC2
activation packing, INT8 input gathers for video QKV, transposed INT8
expert weights and unrolled Top8 accumulation (v19). Set
`VIDU_PRO_UNROLLED_COMBINE=0` to replay v18. Set `VIDU_PRO_FUSED_RMS=1`
to evaluate v20. One uninstrumented v20 online smoke had different
video bytes; the subsequent original and traced replays matched.
Select `VIDU_PRO_PROFILE=v28-576` and client `--resolution 384` for the
721-frame 576×1024 profile that passed the warm real-time checks. The
768×1376 workload remains above the real-time limits.

The example uses local image and audio paths that are readable by the server.
Run both commands from the Pro checkout in separate terminals. Stop the
foreground server with Ctrl-C after sending requests.

```bash
VIDU_PRO_PROFILE=v28-576 \
  bash examples/online_serving/vidu_s3/avatar_pro/serve_pro.sh --port 8091
```

```bash
bash examples/online_serving/vidu_s3/avatar_pro/request_pro.sh \
  --url ws://127.0.0.1:8091/v1/realtime/video \
  --frames 721 --resolution 384 --output /tmp/vidu-pro-online-721
```

The client writes `first-playable.mp4`, `avatar.mp4` and `results.json` after
receiving `session.done`. Run the single-process, bounded WebSocket smoke check
by adding `--self-test-output /tmp/vidu-pro-online-smoke` to the server command.
For the full warm check, also pass
`--self-test-frames 721 --self-test-resolution 384 --self-test-repeat 4`.
