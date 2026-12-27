# MiniMax-H3-Image with ComfyUI weights on one A100

Use the three [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2) files (38.1 GiB total) for text-to-image generation and reference editing. The worker memory-maps the packed DiT and text encoder weights on the host and transfers each projection to the accelerator during inference. The original files remain unchanged.

## Supported model contract

| Setting | Tested configuration |
| --- | --- |
| Checkpoint | Pruned W4A8 DiT, INT8 ConvRot Qwen3-VL encoder, FP16 VAE |
| Execution | One device, eager mode, one request at a time |
| Sampling | Six steps, positive prompt only, guidance scale omitted |
| Output | One 2048×2048 or 4096×4096 PNG per request |
| Editing | One reference at the requested output size |

Use the default offload and quantization settings. The checkpoint already contains the quantized projections. For editing, the pipeline scales the reference to a 1024-pixel short edge for Qwen3-VL and limits the VAE input to a 2048-pixel short edge. The output canvas retains the requested size.

## Prepare the ComfyUI weights

Use a [vLLM-Omni source installation](../../docs/getting_started/installation/README.md) that includes this adapter. Run the following commands in Bash with the Hugging Face CLI and `jq` installed. If the files already exist, skip the first command block and set `weights` to the absolute path of the ComfyUI `models` directory.

```bash
weights="$PWD/comfy-models"
hf download Comfy-Org/MiniMax-H3-Image \
  diffusion_models/minimax_h3_image_pruned_w4a8.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_image_vae_fp16.safetensors \
  --revision bacff39403ac8e4a4cb6e34d5a130455b3da3bf2 --local-dir "$weights"
```

Stage the [MiniMax configuration](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d) in a fresh directory. The pruned DiT uses eight time coordinates. The model index selects the ComfyUI loader. Keep the link targets visible inside the serving container.

```bash
set -euo pipefail
model="$PWD/h3-comfy"
mkdir "$model"
hf download MiniMaxAI/MiniMax-H3-Image \
  --revision 8ced60068623def5b74b4d10558117cb61d6482d --local-dir "$model" \
  --include 'model_index.json' --include 'pdd_config.json' --include 'transformer/config.json' \
  --include 'text_encoder/config.json' --include 'vae/config.json' --include 'processor/*' --include 'tokenizer/*'
jq '._minimax_h3.comfy_image = true' "$model/model_index.json" > "$model/index.tmp"
mv "$model/index.tmp" "$model/model_index.json"
jq '.time_embed_dim = 8' "$model/transformer/config.json" > "$model/dit.tmp"
mv "$model/dit.tmp" "$model/transformer/config.json"

ln -s "$weights/diffusion_models/minimax_h3_image_pruned_w4a8.safetensors" "$model/transformer/model.safetensors"
ln -s "$weights/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" "$model/text_encoder/model.safetensors"
ln -s "$weights/vae/minimax_h3_image_vae_fp16.safetensors" "$model/vae/diffusion_pytorch_model.safetensors"
```

## Serve on one A100

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 vllm serve "$PWD/h3-comfy" \
  --omni --host 127.0.0.1 --port 18469 --enforce-eager
```

## Generate and edit

After the server is ready, run this block in a second Bash session. Each edit uses the PNG generated at the same resolution. The client reports seconds from the start of the request to the end of the response, including image transfer and excluding local decoding.

```bash
set -euo pipefail
api=http://127.0.0.1:18469/v1
model_id=$(curl -fsS "$api/models" | jq -er '.data[0].id')
prompt='Studio photograph of a glossy red ceramic teapot with a curved spout on a light oak table, soft daylight, plain cream background.'
edit='Change the red teapot to cobalt blue. Keep the shape, wooden table and background unchanged.'
for size in 2048x2048 4096x4096; do
  payload=$(jq -n --arg model "$model_id" --arg prompt "$prompt" --arg size "$size" \
    '{model: $model, prompt: $prompt, size: $size, seed: 42, num_inference_steps: 6, response_format: "b64_json"}')
  curl -fsS "$api/images/generations" -H 'Content-Type: application/json' -d "$payload" \
    -o "generate-$size.json" -w "$size generate %{time_total} s\n"
  jq -er '.data[0].b64_json' "generate-$size.json" | base64 -d > "generate-$size.png"
  curl -fsS "$api/images/edits" --form-string "model=$model_id" --form-string "prompt=$edit" \
    -F "image=@generate-$size.png" -F "size=$size" -F seed=42 -F num_inference_steps=6 -F response_format=b64_json \
    -o "edit-$size.json" -w "$size edit %{time_total} s\n"
  jq -er '.data[0].b64_json' "edit-$size.json" | base64 -d > "edit-$size.png"
done
```

## A100 results

One NVIDIA A100-SXM4-80GB, driver 580.126.16, 1 TiB host RAM, Ubuntu 24.04.3, Python 3.12.3, PyTorch 2.14.0+cu132 and vLLM 0.35.0. The measurements used the ComfyUI adapter on vLLM-Omni base `1c0a2708e`. Each cell is one request after server warmup. The host RAM figure describes the test machine.

| Output | Generate | Edit |
| --- | ---: | ---: |
| 2048×2048 | 22.38 s | 30.05 s |
| 4096×4096 | 46.61 s | 61.36 s |

Both edits changed the red teapot to blue. The background showed speckling, especially at 4096×4096. Check the edited images for detail preservation before using them in a workflow.
