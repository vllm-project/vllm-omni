# Open-H3 Regenerate IC on one B300

Refine a 1344×768, 24 fps MP4 to 1920×1080, 2560×1440 (default) or 3840×2160.
Use an existing draft or generate one with [MiniMax H3](../MiniMaxAI/MiniMax-H3.md).
Stop the draft server before reusing its GPU. IC loads its own adapters and
the native Ref2VA base at the pinned revisions. Use eager, unquantized inference
with local encoders. The token limit includes the draft, target and prompt.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=8 \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600 VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=3600 \
VLLM_OMNI_VAE_LEGACY_TEMPORAL=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
vllm serve Efficient-Large-Model/Open-H3-Regenerate-2K-IC --omni \
  --trust-remote-code --task-type ref2va --enforce-eager --num-gpus 1 \
  --vae-use-tiling --diffusion-attention-backend CUDNN_ATTN \
  --additional-config '{"latent_refine_max_tokens_per_rank":380000,"latent_upscaler_chunk_frames":8}' \
  --host 127.0.0.1 --port 8001
```

Save the scene description in `prompt.txt` and submit the full draft once.

```bash
curl --fail-with-body --max-time 3600 http://127.0.0.1:8001/v1/videos/sync \
  --form-string "prompt=$(cat prompt.txt)" -F 'source_video=@source.mp4' \
  -F 'output_size=3840x2160' -F 'seed=42' -o ic-4k.mp4
ffprobe -v error -show_entries stream=width,height,nb_frames,duration,sample_rate,channels ic-4k.mp4
```

IC defaults to three steps (`up3`). The original 124-frame path uses H3's
audio codec. Other lengths use a single MP4 output with the source AAC track
copied once, or no audio for silent input. Use continuous timestamps from
zero and 24–360 frames. A 362-frame Pika draft keeps its aligned length unless
you set `seconds=15` or `num_frames=360`. The defaults 1 and 124 follow the
source length for windowed inputs.

At exactly 15 seconds, expect 360 frames and matching audio duration.
IC runs three 124-frame passes, blending six shared frames at each boundary.
Inspect motion near 5 and 10 seconds. A short clip is padded inside the model
and trimmed at delivery. The UHD output keeps the center 2160 rows of a
3840×2176 canvas.
