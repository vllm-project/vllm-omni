# Open-H3-Regenerate-2K-IC at UHD on one B300

Start the [IC server](Open-H3-Regenerate-2K-IC.md#3-serve-the-refiner) and run
this request from the directory containing `source.mp4` and the scene
`prompt.txt`. The server configuration is the same for 2K and UHD.

```bash
curl --fail-with-body --max-time 3600 http://127.0.0.1:8001/v1/videos/sync \
  --form-string "prompt=$(cat prompt.txt)" \
  -F 'source_video=@source.mp4' -F 'output_size=3840x2160' \
  -F 'seed=42' -F 'extra_params={"preencode_mp4":true,"preencode_batch_frames":4}' \
  --output ic-4k.mp4
```

IC refines directly from 1344×768, denoising on a 3840×2176 canvas and
center-cropping to 3840×2160 during output. For 1920×1080, use
`output_size=1920x1080`. That request uses a 1920×1088 canvas before
cropping.

## Check the result

```bash
ffprobe -v error \
  -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate,sample_rate,channels \
  ic-4k.mp4
```

The [verified UHD sample](https://github.com/lishunyang12/vllm-omni/releases/download/pr9777-pika-ic-837701736/ic-4k.mp4)
has 124 frames at 24 fps and stereo 32 kHz audio.
