# Serve Vidu S3 Avatar Mini on one Ascend 910B2C

For the measured single-card realtime configurations and the full eight-card
Refiner configuration, use the [shared launcher](../../../vidu_s3/avatar_mini/README.md).
The commands below serve the older single-card reference profile.

From the single-card checkout, create the optional startup warmup request and
start the server in the foreground:

```bash
python3 examples/online_serving/vidu_s3/avatar_mini/make_warmup_request.py \
  ../Vidu-S3-reference/assets /tmp/avatar-single-warmup.json
VIDU_CARD=0 VIDU_PORT=8000 bash examples/online_serving/vidu_s3/avatar_mini/serve_single_card.sh \
  --video-output-warmup /tmp/avatar-single-warmup.json
```

Once startup is complete, run the WebSocket client in another terminal:

```bash
VIDU_PORT=8000 bash examples/online_serving/vidu_s3/avatar_mini/request_single_card.sh \
  /tmp/avatar-single-241.mp4 241
```

The endpoint is `/v1/realtime/video` on `127.0.0.1:8000`. The official sample
uses local image and audio paths that must be readable by the server. The
default backbone preset `512` generates 768 × 1376 at 24 FPS. Restart the
server after changing `VIDU_CONFIG` or the device. A startup warmup loads the
resident weights before the service admits requests. This deployment streams
the media as it is generated; it has not reached real-time throughput.

The workspace runtime wrapper uses CANN 9.2.1 and the vLLM 0.34.0 /
vLLM-Ascend 0.34.0rc1 overlay. `VIDU_MODEL_ROOT`, `VIDU_RUNTIME_ROOT`, and
`VIDU_PYTHON` can override the local model snapshot, runtime overlay, and
interpreter. Use `VIDU_ASSETS` to point the request client at different
copies of the official example assets.
