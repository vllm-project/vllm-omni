# Open-H3-Regenerate-2K-IC

Refine a 1344×768 source video to 2560×1440 with Open-H3-Regenerate-2K-IC. The
three-step `up3` preset is the default. The example runs on one B300 using
the original H3 VAE and carries the source soundtrack into the output.

## 1. Prepare a source MP4

Place a 1344×768 MP4 with 124 frames at 24 fps at `source.mp4`. Save a
description of its scene in `prompt.txt`. You can use an existing clip or
generate one with the [Pika H3 Flex recipe](../MiniMaxAI/Pika-H3-Flex.md#generate-a-draft).
If you reuse a GPU occupied by the generator, stop that server before starting IC.

## 2. Download the IC assets

Use a vLLM-Omni CUDA environment with the Hugging Face `hf` CLI available. Run the download and serve commands from the same
working directory. The models go into `./models`.

```bash
hf download Efficient-Large-Model/Open-H3-Regenerate-2K-IC \
  config.json LICENSE NOTICE lora/lora_config.json \
  lora/open_h3_regenerate_2k_ic_lora.safetensors \
  lora/minimax_h3_hyperflow_8step_v1.0.safetensors \
  lora/minimax_h3_lms_v1.0_r64.safetensors \
  assets/silence_audio_124f.safetensors \
  latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors \
  --revision 54a7104b204fb46486cf85c2f600942118186d57 \
  --local-dir ./models/Open-H3-Regenerate-2K-IC

hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include 'Ref2VA/**' --local-dir ./models/MiniMax-H3
```

## 3. Serve the refiner

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 \
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VAE_LEGACY_TEMPORAL=1 \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600 PYTORCH_ALLOC_CONF=expandable_segments:True \
vllm serve ./models/Open-H3-Regenerate-2K-IC --omni --trust-remote-code \
  --task-type ref2va --num-gpus 1 --tensor-parallel-size 1 \
  --text-encoder-tp-size 1 --vae-use-tiling --enforce-eager \
  --diffusion-attention-backend CUDNN_ATTN \
  --additional-config '{"regenerate_base_model_path":"./models/MiniMax-H3/Ref2VA","latent_refine_max_tokens_per_rank":380000,"latent_upscaler_chunk_frames":8}' \
  --host 127.0.0.1 --port 8001
```

The token limit counts the draft, the output canvas, and conditioning
together. IC loads its own adapters and uses local encoding. Leave request
LoRA, custom sigma grids, CFG, and approximate caches unset.

## 4. Refine the source

```bash
curl --fail-with-body --max-time 3600 http://127.0.0.1:8001/v1/videos/sync \
  --form-string "prompt=$(cat prompt.txt)" \
  -F 'source_video=@source.mp4' -F 'output_size=2560x1440' \
  -F 'seed=42' \
  --output ic-2k.mp4
```

Choose `output_size=1920x1080`, `2560x1440` or `3840x2160`. If omitted,
IC outputs 2560×1440. The server defaults to a 1344×768 input canvas,
124 frames and 24 fps. The existing `size` field still describes the input
canvas. Clients that use `extra_params.latent_upscale` can keep that field
and omit `output_size`.

Set `num_inference_steps=4` for `up4` or `8` for `hf8`.
The linked B300 run covers `up3`.

Use the [UHD request](Open-H3-Regenerate-2K-IC-B300.md) to refine the same
video directly to 3840×2160.

## Validation

The [B300 recording and reproduction files](https://github.com/lishunyang12/vllm-omni/releases/tag/pr9777-pika-ic-837701736)
include the source draft and fully decoded 2K and UHD results. Each contains
124 frames at 24 fps and stereo 32 kHz audio.
