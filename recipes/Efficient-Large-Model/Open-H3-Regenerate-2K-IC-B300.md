# Open-H3-Regenerate-2K-IC at UHD on one B300

Start the [IC server](Open-H3-Regenerate-2K-IC.md#3-serve-the-refiner) and run
this request from the directory containing `source.mp4` and the scene
`prompt.txt`. Use a 1344×768 MP4 at 24 fps, with 24–360 frames or 362
frames for a grid-aligned Pika draft. The server configuration is the same
for 2K and UHD. Set both `VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600` and
`VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=3600` when starting the server to allow
time for sequential refinement passes.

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

## Refine a 15-second Pika draft

Use the same request for the entire draft. With no duration fields, the
output has the same number of frames as the source. Pika's frame grid can
extend a 15-second draft to 362 frames. To deliver exactly 360 frames from
that draft, add `-F 'seconds=15'` or `-F 'num_frames=360'` to the request.

IC processes a 360-frame video in three 124-frame windows on one GPU.
Each pair of adjacent windows shares six frames. IC blends frames with
matching timestamps before encoding the output once. It copies the
original AAC soundtrack from the MP4 in one pass. Silent input also works.
Windowed requests produce one output and automatically enable
`preencode_mp4`, so you can omit the explicit setting above.

## Check the result

```bash
ffprobe -v error \
  -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate,duration,sample_rate,channels \
  ic-4k.mp4
```

For exactly 15 seconds, check for 3840×2160 at 24 fps and 360 frames.
For a Pika draft with sound, check the stereo 32 kHz AAC track and listen
across the joins near 5 and 10 seconds. Inspect fast motion for visible
transitions where the windows overlap.

The [verified UHD sample](https://github.com/lishunyang12/vllm-omni/releases/download/pr9777-pika-ic-837701736/ic-4k.mp4)
has 124 frames at 24 fps and stereo 32 kHz audio.
