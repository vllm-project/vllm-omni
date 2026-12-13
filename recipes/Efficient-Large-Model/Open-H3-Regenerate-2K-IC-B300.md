# Open-H3-Regenerate-2K-IC at UHD on one B300

Start the [IC server](Open-H3-Regenerate-2K-IC.md#3-serve-the-refiner) and run
this request from the directory containing `pika-draft.mp4` and its original
`prompt.txt`. The server configuration is the same for 2K and UHD.

```bash
curl --fail-with-body --max-time 3600 http://127.0.0.1:8001/v1/videos/sync \
  --form-string "prompt=$(cat prompt.txt)" \
  -F 'source_video=@pika-draft.mp4' -F 'size=1344x768' \
  -F 'num_frames=124' -F 'fps=24' -F 'seed=42' \
  -F 'extra_params={"regenerate":true,"latent_upscale":{"width":3840,"height":2160},"preencode_mp4":true,"preencode_batch_frames":4}' \
  --output ic-4k.mp4
```

Use the draft size in `size` and the requested output size in `latent_upscale`.
IC refines directly from 1344×768, denoising on a 3840×2176 canvas and
center-cropping to 3840×2160 during output. For 1920×1080, set those output
dimensions in `latent_upscale`. That request uses a 1920×1088 canvas before
cropping.

## Check the result

```bash
ffprobe -v error \
  -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate,sample_rate,channels \
  ic-4k.mp4
```

The [verified UHD sample](https://github.com/lishunyang12/vllm-omni/releases/download/pr9777-pika-ic-837701736/ic-4k.mp4)
has 124 frames at 24 fps and stereo 32 kHz audio.
