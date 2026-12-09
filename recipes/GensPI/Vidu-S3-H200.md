# Vidu S3 realtime video — NVIDIA H200

## Summary

- Vendor: Shengshu Technology (Vidu)
- Model: [`GensPI/Vidu-S3`](https://huggingface.co/GensPI/Vidu-S3)
- Tasks: Audio-driven Avatar Mini and reference-guided Editing Mini
- Mode: AR-Diffusion streaming over `/v1/realtime/video`
- Hardware: One NVIDIA H200
- Maintainer: Community

## Supported model contract

| Profile | Inputs | Stream |
| --- | --- | --- |
| `avatar-mini` | A text prompt, one portrait, and driving audio | 24 fps video with 48 kHz AAC audio |
| `editing-mini` | A text prompt, a source video, and one or two ordered reference images | 24 fps video |

The server runs one active session. Avatar accepts 25 to 1441 frames in steps
of 12 and applies `session.interaction` prompt updates at generation window
boundaries. Editing uses one prompt for the session. Each request streams
fragmented MP4 as its windows complete.

## Hardware and software

Both Mini profiles were validated on one H200 with vLLM 0.34.0, PyTorch
2.14.0+cu130, the published INT8 checkpoints, and BF16 activations. The
default `stage_residency: auto` keeps the backbone and refiner on this GPU.
The AR-Diffusion runner reserves paged KV for the session.

Install vLLM-Omni using the [installation guide](../../docs/getting_started/installation/README.md)
and assemble the local Mini weights using [checkpoint preparation](Vidu-S3-RTX-5090.md#prepare-the-checkpoint).
Keep `ffmpeg` and `ffprobe` on `PATH`. Put the [official sample inputs](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets)
in the locations used by the commands below.

## Avatar Mini

Start the server from the repository root. Use your local checkpoint directory
in place of `/path/to/Vidu-S3`.

```bash
vllm serve /path/to/Vidu-S3 --omni --served-model-name vidu-s3-mini \
  --host 127.0.0.1 --deploy-config vllm_omni/deploy/vidu_s3_mini_realtime.yaml \
  --allowed-local-media-path /media
```

In a second terminal on the same host, send a request and save the resulting
audio and video. The server reads the Avatar inputs from `/media`.

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3-mini --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params '{"image_path":"/media/avatar_example_image.png",
                   "audio_path":"/media/avatar_example_audio.wav","backbone_resolution":"512"}' \
  --output avatar.mp4
```

The server accepts local media only under `--allowed-local-media-path`. Avatar
can also use an inline `image_reference` and `extra_params.audio_base64` when
the server is started without local media access.

## Editing Mini

Copy `vllm_omni/deploy/vidu_s3_mini_realtime.yaml` and set the stage's
`model_config.model_variant` to `editing-mini`. Start the server with that copy
as `--deploy-config`. The client uploads the source video and reference images,
so this command can run with the server's default media permissions. Provide
the two reference images in the order used by the sample prompt.

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3-mini --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 832 --height 1248 --seed 42 \
  --prompt "$(cat /path/to/assets/editing_example_prompt.txt)" \
  --source-video /path/to/assets/editing_example_source.mp4 \
  --image-reference /path/to/assets/editing_example_subject.webp \
  --image-reference /path/to/assets/editing_example_background.png \
  --extra-params '{"backbone_resolution":"512"}' \
  --output editing.mp4
```

For custom clients, set `source_video_size` in `session.start` to the size in
bytes, then send that many bytes in binary WebSocket messages. Use
`image_reference` for the reference images. Generation starts after the
server receives the source video.

## Verification

```bash
for video in avatar.mp4 editing.mp4; do
  ffprobe -v error -count_frames \
    -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate \
    -of json "$video"
done
```

Both examples yield 37 video frames at 24 fps. The Avatar file also has a
48 kHz audio track. The Avatar validation exercised a prompt update in a
61-frame session and stopped a separate session after its first 13-frame
window. A new connection then completed a 37-frame session.

## Deployment parameters

| Field | Default | Effect |
| --- | --- | --- |
| `backbone_resolution` | `512` | Sets the input canvas area. The refiner doubles both axes. |
| `model_config.ar_diffusion_max_grid_tokens` | `1152` | Bounds the canvas at one token per 16 × 16 pixels. Increasing it reserves more GPU memory before serving. |
| `model_config.stage_residency` | `auto` | Keeps both stages resident on GPUs with at least 64 GiB. `cpu_offload` moves the backbone and refiner between CPU and GPU and requires room for the active stage and AR KV together. |

The [Pro realtime configuration](../../vllm_omni/deploy/vidu_s3_pro_realtime.yaml)
uses TP4 across four devices. The single-H200 verification covers Mini.
