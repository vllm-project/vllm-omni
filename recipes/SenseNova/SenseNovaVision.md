# SenseNova-Vision-7B-MoT

> SenseNova-Vision-7B-MoT unified image understanding, generation, dense perception, and 3D reconstruction through the model-specific offline example and the OpenAI-compatible online serving example.

## Summary

- Vendor: SenseNovaVision
- Model: `sensenova/SenseNova-Vision-7B-MoT`
- Task: Text-to-image, image-to-image, image-to-text, text-to-text, dense perception (depth / normal / segmentation), dense detection, dense OCR, multi-view camera pose estimation, and multi-view 3D reconstruction
- Mode: Offline inference and OpenAI-compatible online serving
- Maintainer: Community

## When to use this recipe

Use this recipe when you want to run SenseNova-Vision-7B-MoT through the
model-specific example clients. The offline example
(`examples/offline_inference/sensenova_vision/end2end.py`) covers the full modality
matrix with `--modality` flags, official per-mode default prompts, and
client-side decoders for dense and 3D outputs. The online example
(`examples/online_serving/sensenova_vision/openai_chat_client.py`) covers image
understanding and image generation through the OpenAI chat completions API.
For the single-stage server's `mixed` / `caption_generate` request behavior,
see the online limitation below.

## References

- Upstream model:
  [`sensenova/SenseNova-Vision-7B-MoT`](https://huggingface.co/sensenova/SenseNova-Vision-7B-MoT)
- Related offline example:
  [`examples/offline_inference/sensenova_vision/end2end.py`](../../examples/offline_inference/sensenova_vision/end2end.py)
- Related online example:
  [`examples/online_serving/sensenova_vision/openai_chat_client.py`](../../examples/online_serving/sensenova_vision/openai_chat_client.py)
- Default deploy config:
  [`vllm_omni/deploy/sensenova_vision.yaml`](../../vllm_omni/deploy/sensenova_vision.yaml)

## Hardware Support

This recipe documents the CUDA layout used by the in-repo SenseNovaVision deploy
config. The default two-stage config shares one 80 GB GPU; for more headroom,
move the diffusion stage to a second GPU in a custom deploy config.

## Execution modes

Both deployments use request execution (`step_execution: false`). Streaming
returns the final result once the request finishes. For a single-stage run,
pass `--deploy-config vllm_omni/deploy/sensenova_vision_single_stage.yaml`
to the offline example. This keeps text and image generation in one
diffusion worker and avoids inter-stage KV transfer.

The example scripts default to `RzZ/SenseNova-Vision-7B-MoT`. To select a
local checkpoint, use `--model` offline or set `MODEL` for `run_server.sh`.
Keep the tokenizer files from the same revision as the weights. Checkpoint
directories can be read-only.

## GPU

### 1x A100 80GB

#### Environment

- OS: Linux
- Python: Match the repository requirements for your checkout
- Driver / runtime: NVIDIA CUDA environment with one A100 80 GB GPU
- vLLM version: Match the repository requirements for your checkout
- vLLM-Omni version or commit: Use the commit you are deploying from

#### Offline Commands

Run the full modality matrix from the repository root with the model-specific
offline example. The default deploy config is `vllm_omni/deploy/sensenova_vision.yaml`
(two-stage Thinker + DiT sharing GPU 0); override with `--deploy-config` for
custom topologies.

Text-to-text:

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality text2text \
  --prompts "What is the capital of France?" \
  --output /tmp/sensenova_vision
```

Image-to-text (captioning):

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality img2text \
  --image-path /path/to/photo.jpg \
  --output /tmp/sensenova_vision
```

Dense detection (structured `<bbox>` text parsed with `parse_bbox`):

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality dense_detection \
  --image-path /path/to/photo.jpg \
  --output /tmp/sensenova_vision
```

Dense OCR (structured text parsed with `parse_points`):

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality dense_OCR \
  --image-path /path/to/photo.jpg \
  --output /tmp/sensenova_vision
```

Text-to-image:

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality text2img \
  --prompts "A cute corgi astronaut on the moon, cinematic" \
  --height 1024 \
  --width 1024 \
  --steps 50 \
  --output /tmp/sensenova_vision
```

Image-to-image (edit):

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality img2img \
  --image-path /path/to/photo.jpg \
  --prompts "Turn this image into a vibrant cartoon-style illustration." \
  --output /tmp/sensenova_vision
```

Image-to-dense (depth / normal / segmentation decoded with
`decode_depth` / `decode_normal` / `decode_segmentation`):

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality img2dense \
  --dense-task depth \
  --image-path /path/to/photo.jpg \
  --output /tmp/sensenova_vision

python examples/offline_inference/sensenova_vision/end2end.py \
  --modality img2dense \
  --dense-task normal \
  --image-path /path/to/photo.jpg \
  --output /tmp/sensenova_vision

python examples/offline_inference/sensenova_vision/end2end.py \
  --modality img2dense \
  --dense-task segmentation \
  --image-path /path/to/photo.jpg \
  --output /tmp/sensenova_vision
```

Multi-view camera pose estimation (at least two images; parsed with
`parse_camera_pose`):

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality multi-img2text \
  --image-path /path/to/view1.png /path/to/view2.png /path/to/view3.png \
  --output /tmp/sensenova_vision
```

Multi-view 3D reconstruction (per-view point maps decoded with
`decode_point_map`):

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality recon3d \
  --image-path /path/to/view1.png /path/to/view2.png /path/to/view3.png \
  --output /tmp/sensenova_vision
```

Mixed text + image (`caption_generate` returns an image plus the intermediate
caption text):

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality mixed \
  --image-path /path/to/photo.jpg \
  --output /tmp/sensenova_vision
```

Outputs are written to `--output` with deterministic names (`text2img_0.png`,
`img2text_0.txt`, `img2dense_0_depth.npy`, `recon3d_0_view0.npy`, ...).

By default, the example saves images as 8-bit PNG files. Offline evaluation of dense/recon3d
can opt into the raw VAE tensors (the official
`inferencer.decode_image(..., output_raw_tensor=True)` float output) with
`--output-type raw_tensor`: the pipeline then returns raw float32 HxWx3
arrays, saved as `.npy` instead of `.png`. The dense decoders
(`decode_depth` / `decode_normal` / `decode_segmentation` / `decode_point_map`)
accept both representations — raw arrays in `[-1, 1]` VAE space are
range-remapped so the decoded maps match the 8-bit path exactly and keep full
float precision:

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality recon3d \
  --output-type raw_tensor \
  --image-path /path/to/view1.png /path/to/view2.png /path/to/view3.png \
  --output /tmp/sensenova_vision
```

The OpenAI-compatible server always requests PIL images and is unaffected by
the offline-only flag.

Model-specific generation parameters can be forwarded with the dedicated CLI
flags (`--cfg-text-scale`, `--cfg-img-scale`, `--timestep-shift`,
`--max-text-tokens`) or as a JSON object through `--extra-args`:

```bash
python examples/offline_inference/sensenova_vision/end2end.py \
  --modality text2img \
  --prompts "A cute corgi astronaut on the moon, cinematic" \
  --height 1024 \
  --width 1024 \
  --steps 50 \
  --seed 42 \
  --extra-args '{"cfg_text_scale": 4.0, "cfg_img_scale": 1.5, "timestep_shift": 3.0}' \
  --output /tmp/sensenova_vision
```

#### Online Commands

Start the OpenAI-compatible server:

```bash
bash examples/online_serving/sensenova_vision/run_server.sh
```

Equivalently, run `vllm serve` directly:

```bash
vllm serve RzZ/SenseNova-Vision-7B-MoT \
  --omni \
  --port 8092 \
  --deploy-config vllm_omni/deploy/sensenova_vision.yaml
```

Send a mixed text + image request with the Python client:

```bash
cd examples/online_serving/sensenova_vision
python openai_chat_client.py \
  --modality mixed \
  --image-url /path/to/photo.jpg \
  --prompt "Please briefly describe the contents of the image. Please respond with interleaved segmentation masks for the corresponding parts of the answer." \
  --output /tmp/sensenova_vision_mixed.png
```

##### `gcg_seg` / `mixed` single-stage workaround

The single-stage chat handler currently treats any request whose output
`modalities` include `"text"` as a text-only response. A true mixed request
(`['image', 'text']`) therefore completes the image denoising stage but
serializes only the text response, dropping the returned image.

The bundled client works around this by sending `mixed` requests with
`modalities: ["image"]`. The generated segmentation image is consequently
returned and saved to `--output`. This workaround does **not** return the
intermediate caption in the OpenAI response, so `--text-output` is not created
for this case. Returning both artifacts requires a serving-layer mixed-response
implementation; no core serving behavior is changed by this recipe/client
workaround.

Image understanding (img2text):

```bash
python openai_chat_client.py \
  --modality img2text \
  --image-url /path/to/photo.jpg \
  --prompt "What are the main objects in this scene and their relationships?"
```

Text-to-image (text2img):

```bash
python openai_chat_client.py \
  --modality text2img \
  --prompt "A cute corgi astronaut on the moon, cinematic" \
  --output /tmp/sensenova_vision_text2img.png
```

The default deployment handles ordinary images and caption-conditioned images
without a restart. Both clients accept `--max-text-tokens` (legacy alias:
`--max-think-tokens`). For direct two-stage requests set `max_tokens` to 1 for
plain images, or omit it or use a larger limit for captions and understanding.
Single-stage decoding uses `extra_args.max_think_tokens` instead.

Equivalent curl for text2img with SenseNovaVision-specific generation parameters:

```bash
curl http://localhost:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "<|im_start|>A cute corgi astronaut on the moon, cinematic<|im_end|>"}
        ]
      }
    ],
    "modalities": ["image"],
    "max_tokens": 1,
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 50,
    "extra_args": {"sensenova_vision_mode": "generate", "cfg_text_scale": 4.0, "cfg_img_scale": 1.5},
    "seed": 42
  }'
```

Put model-specific overrides such as `cfg_text_scale`, `cfg_img_scale` and
`timestep_shift` inside `extra_args`, not at the request root.

#### Verification

Decode the returned data URL into an image:

```bash
curl http://localhost:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "<|im_start|>A ceramic teapot on a wooden table<|im_end|>"}
        ]
      }
    ],
    "modalities": ["image"],
    "max_tokens": 1,
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 25,
    "seed": 42
  }' | jq -r '.choices[]?.message.content[]? | select(.image_url.url) | .image_url.url' \
    | head -n 1 \
    | cut -d',' -f2- \
    | base64 -d > /tmp/sensenova_vision_online.png

ls -lh /tmp/sensenova_vision_online.png
```

### 2x CUDA GPUs

Create a custom deploy config from `vllm_omni/deploy/sensenova_vision.yaml` and move
the diffusion stage to GPU 1:

```yaml
stages:
  - stage_id: 0
    devices: "0"
    # keep the remaining stage-0 settings from sensenova_vision.yaml
  - stage_id: 1
    devices: "1"
    # keep the remaining stage-1 settings from sensenova_vision.yaml
```

Then start serving with that config:

```bash
vllm serve RzZ/SenseNova-Vision-7B-MoT \
  --omni \
  --port 8092 \
  --deploy-config /path/to/custom_sensenova_vision_2gpu.yaml
```

Use the online curl request from the `1x A100 80GB` section to verify that the
server returns an image.
