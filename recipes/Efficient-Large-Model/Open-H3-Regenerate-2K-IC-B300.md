# Open-H3-Regenerate-2K-IC on one B300

## Supported model contract

Use this recipe to refine one 1344x768 MiniMax-H3 draft directly to UHD.
Supply an MP4 with 124 frames at 24 fps and its caption. IC defaults to three
steps (`up3`), uses the original H3 VAE and retains the draft soundtrack via
the audio codec. The 4K request uses no custom schedule, CFG, request LoRA
or approximate cache. Allow enough memory for both the low-resolution
reference and the full-resolution denoising sequence.

## Serve the refiner

Use the CUDA runtime matching this checkout (vLLM 0.35.0, PyTorch 2.14.0,
Diffusers 0.42.1). Select one B300 with `CUDA_VISIBLE_DEVICES`. Stop the draft
server on that device before loading IC. The following configuration limits
the combined sequence to 380000 tokens per rank and chunks the latent upscaler.
The limit includes reference, target and conditioning tokens. It does not
reserve GPU memory.

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VAE_LEGACY_TEMPORAL=1 \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600 PYTORCH_ALLOC_CONF=expandable_segments:True \
vllm serve Efficient-Large-Model/Open-H3-Regenerate-2K-IC --omni \
  --revision 54a7104b204fb46486cf85c2f600942118186d57 \
  --trust-remote-code --task-type ref2va --num-gpus 1 \
  --tensor-parallel-size 1 --text-encoder-tp-size 1 --usp 1 --ring 1 \
  --vae-use-tiling --vae-parallel-mode tile --vae-patch-parallel-size 1 \
  --enforce-eager --diffusion-attention-backend CUDNN_ATTN \
  --additional-config '{"latent_refine_max_tokens_per_rank":380000,"latent_upscaler_chunk_frames":8}' \
  --host 127.0.0.1 --port 8001
```

The [IC loading instructions](Open-H3-Regenerate-2K-IC.md#serve-the-ic-refiner)
also describe how to reuse downloaded IC assets and the native Ref2VA base.

## Refine directly from 768p to UHD

Set the final dimensions in `latent_upscale`, leaving `size` at the source
dimensions. No 2K intermediate is needed.

```bash
curl --fail-with-body http://127.0.0.1:8001/v1/videos/sync \
  --form-string "prompt=$(cat prompt.txt)" \
  -F 'source_video=@pika-draft.mp4' -F 'size=1344x768' \
  -F 'num_frames=124' -F 'fps=24' -F 'seed=42' \
  -F 'extra_params={"regenerate":true,"latent_upscale":{"width":3840,"height":2160},"preencode_mp4":true,"preencode_batch_frames":4}' \
  --output ic-4k.mp4
```

IC denoises complete 32-pixel patches at 3840x2176 and keeps the center
2160 rows after decoding. An explicit 1920x1080 target uses the same rule
at 1920x1088. Explicit 3840x2176 and the default 2560x1440 retain all rows.
Both tensor output and chunked MP4 encoding apply the crop before conversion
to uint8. See the [released IC output sizes](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/blob/54a7104b204fb46486cf85c2f600942118186d57/config.json).

## Check the result

```bash
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate,sample_rate,channels ic-4k.mp4
```

Expect 3840x2160 at 24 fps, 124 frames and stereo 32 kHz audio for a draft
with sound. Inspect motion and alignment against the source clip. This is
a functional check. It does not establish numerical parity with other
runtimes or validate `up4` and `hf8` on this hardware.
