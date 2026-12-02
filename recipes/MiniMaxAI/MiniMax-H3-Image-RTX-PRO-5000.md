# MiniMax-H3-Image on RTX PRO 5000 Blackwell 72GB

Two single-GPU profiles from the
[RTX PRO 6000 guide](./MiniMax-H3-Image-RTX-PRO-6000.md#one-gpu)
ran on one RTX PRO 5000 Blackwell 72GB.
Each profile generated 2048×2048 images and completed three consecutive
single-reference edits on the same server.

| GPUs | Profile | Peak/GPU (GiB) | 2048² generation (s) | 2048² edit (s) |
| ---: | --- | ---: | ---: | ---: |
| 1 | DiT resident, text-encoder offload | 47.95 | 7.66 | 11.51 |
| 1 | DiT and text-encoder offload | 10.77 | 8.21 | 11.65 |

Times are client end-to-end medians across three requests per task, after one
warm-up per task, at concurrency one. Peak/GPU is the highest device-memory
sample on any selected GPU during those six timed requests (`nvidia-smi`,
0.5 s interval). Startup and warm-up memory can differ.

With a single GPU, the DiT can stay resident while the text encoder is offloaded.
Moving both components layer by layer lowered the sampled peak to 10.77 GiB.
Allow roughly 62 GiB of host memory for encoder weights and another 62 GiB
when offloading the DiT, plus runtime overhead. With the default DiT
placement on SM120, AdaLN projections are staged from CPU memory on cache misses.

## Start one deployment

Define the server command in Bash, then select one deployment below.

```bash
serve_h3() {
  vllm serve MiniMaxAI/MiniMax-H3-Image --omni \
    --revision 8ced60068623def5b74b4d10558117cb61d6482d \
    --host 127.0.0.1 --port 8000 "$@"
}
```

### One GPU

#### DiT resident, text-encoder offload

```bash
CUDA_VISIBLE_DEVICES=0 serve_h3 --num-gpus 1 \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}'
```

#### DiT and text-encoder offload

```bash
CUDA_VISIBLE_DEVICES=0 serve_h3 --num-gpus 1 \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'
```

## Reproduce the two requests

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

## Validation

The test container ran Ubuntu 24.04.3 LTS with Python 3.12.3, vLLM-Omni
`304a7cc01`, vLLM 0.34.0, PyTorch 2.14.0,
Transformers 5.22.2 and CUDA 13.0. The host used NVIDIA driver 580.126.09.
Each deployment served eight requests, including one warm-up per task.
All requests returned HTTP 200 and decoded to 2048×2048 PNG images.
The DiT used `CUDNN_ATTN` and VAE tile decoding used CUDA graphs.

### Single-GPU results

| Offloaded components | Generation range (s) | Edit range (s) |
| --- | ---: | ---: |
| Text encoder | 7.65–7.67 | 11.47–11.55 |
| DiT + text encoder | 8.20–8.21 | 11.60–11.66 |

At seed 42, both single-GPU profiles produced pixel-identical images for each
task. The edit retained the desk sign and showed the two hosts touching fists,
with the left host's headphones removed.
