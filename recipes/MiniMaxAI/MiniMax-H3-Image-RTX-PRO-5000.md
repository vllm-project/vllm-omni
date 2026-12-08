# MiniMax-H3-Image for text-to-image and image editing — RTX PRO 5000 Blackwell 72GB

## Summary

- **Model** [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
- **Mode** Online text-to-image generation and single-reference editing through the OpenAI-compatible Images API.
- **Recommended deployment** One RTX PRO 5000 72GB with the DiT resident and text encoder offloaded.

## Choose a profile

| Profile | Peak / GPU | 2048² t2i | 2048² edit |
| --- | ---: | ---: | ---: |
| DiT resident + text-encoder offload | 47.95 GiB | 7.66 s | 11.51 s |
| Layerwise offload (DiT + text encoder) | 10.77 GiB | 8.21 s | 11.65 s |

Offloading both components reduced peak GPU memory by 37.18 GiB. The unrounded client-side medians give a 0.54 s increase for generation (8.205474 s vs. 7.663204 s) and a 0.14 s increase for editing.

## Supported model contract

These runs used six steps, one output per request and one edit reference. See the [H200 model contract](./MiniMax-H3-Image-H200.md#supported-model-contract) for the full API.

## Hardware

One NVIDIA RTX PRO 5000 Blackwell 72GB (SM120). Allow about 62 GiB of host memory
for the offloaded text encoder and another 62 GiB for DiT offload, plus runtime overhead.
The [RTX PRO 6000 guide](./MiniMax-H3-Image-RTX-PRO-6000.md#one-gpu) describes the same two offload options.

## Software environment

| Item | Version |
| --- | --- |
| Container OS / Python | Ubuntu 24.04.3 LTS / 3.12.3 |
| NVIDIA driver / CUDA | 580.126.09 / 13.0 |
| PyTorch / Transformers | 2.14.0 / 5.22.2 |
| vLLM / vLLM-Omni | 0.34.0 / `304a7cc01` |

## Deployment

### One GPU

**DiT resident + text-encoder offload.** On SM120 the DiT stages AdaLN projections from CPU memory on cache misses.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve MiniMaxAI/MiniMax-H3-Image --omni \
  --revision 8ced60068623def5b74b4d10558117cb61d6482d --num-gpus 1 \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}' \
  --host 127.0.0.1 --port 8000
```

**DiT + text-encoder offload.** Both components stream their weights from host memory layer by layer.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve MiniMaxAI/MiniMax-H3-Image --omni \
  --revision 8ced60068623def5b74b4d10558117cb61d6482d --num-gpus 1 \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}' \
  --host 127.0.0.1 --port 8000
```

## Verification

Run these commands in a second terminal. Both use the model release's prompts.
The edit takes the original 1024×1024 reference and returns a 2048×2048 PNG.

```bash
model=MiniMaxAI/MiniMax-H3-Image
hf download "$model" examples/request.t2i.json examples/prompt.edit.txt examples/reference1.png \
  --revision 8ced60068623def5b74b4d10558117cb61d6482d --local-dir h3-inputs
examples=h3-inputs/examples
url=http://127.0.0.1:8000/v1/images

set -o pipefail
jq --arg model "$model" '{model:$model, prompt, size:"2048x2048", seed:42,
  generator_device:"cpu", num_inference_steps:6, n:1, response_format:"b64_json",
  output_format:"png"}' "$examples/request.t2i.json" |
  curl -fsS "$url/generations" -H 'Content-Type: application/json' --data-binary @- |
  jq -er '.data[0].b64_json' | base64 -d > t2i.png

curl -fsS "$url/edits" -F "model=$model" -F "image=@$examples/reference1.png" \
  --form-string "prompt=$(cat "$examples/prompt.edit.txt")" -F size=2048x2048 \
  -F seed=42 -F generator_device=cpu -F num_inference_steps=6 -F n=1 \
  -F response_format=b64_json -F output_format=png |
  jq -er '.data[0].b64_json' | base64 -d > edit.png
```

The edit should show the two hosts touching fists above the desk sign and the left host without headphones. At seed 42 the two profiles produced identical RGB pixels for each task.

## Qualification evidence

Each profile completed one warm-up and three timed requests per task at concurrency one.
All 16 responses returned HTTP 200 and decoded to 2048×2048 PNG images. The DiT used
`CUDNN_ATTN` and VAE tile decoding used CUDA graphs. The profile table reports median
client end-to-end latency and peak device memory over the six timed requests (`nvidia-smi` every 0.5 s, including the CUDA context).

| Offloaded components | Generation range (s) | Edit range (s) |
| --- | ---: | ---: |
| Text encoder | 7.65–7.67 | 11.47–11.55 |
| DiT + text encoder | 8.20–8.21 | 11.60–11.66 |
