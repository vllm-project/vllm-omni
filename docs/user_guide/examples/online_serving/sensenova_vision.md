# SenseNova-Vision-7B-MoT

Source <https://github.com/vllm-project/vllm-omni/tree/main/examples/online_serving/sensenova_vision>.

## Installation

Please refer to [README.md](https://github.com/vllm-project/vllm-omni/tree/main/README.md)

## Architecture

SenseNova-Vision-7B-MoT is a Mixture-of-Transformers (MoT) model supporting
image generation, image understanding, dense perception, and 3D reconstruction
from a single unified pipeline. Choose a deployment based on where text generation runs.

| Topology | Stages | Description |
| :------- | :----- | :---------- |
| **Two-stage** (default) | Stage 0 (Thinker, AR) + Stage 1 (DiT, Diffusion) | Thinker handles text/understanding via the vLLM AR engine; DiT handles image generation. KV cache is transferred between stages. |
| **Single-stage** | Stage 0 (DiT) | One worker handles text and images using `sensenova_vision_single_stage.yaml`. |

The modality matrix includes `text2text`, `img2text` (captioning, dense
detection, dense OCR), `text2img` (generate), `img2img` (edit), `img2dense`
(depth / normal / segmentation), multi-image camera pose estimation, multi-view
reconstruction (`recon3d`), and the `caption_generate` segmentation-image mode.

## Launch the Server

```bash
vllm serve RzZ/SenseNova-Vision-7B-MoT --omni --port 8092 \
    --deploy-config vllm_omni/deploy/sensenova_vision.yaml
```

Or use the convenience script:

```bash
bash examples/online_serving/sensenova_vision/run_server.sh
```

See [`sensenova_vision.yaml`](https://github.com/vllm-project/vllm-omni/tree/main/vllm_omni/deploy/sensenova_vision.yaml) for the default two-stage deploy configuration.

Keep `step_execution: false` for both deployments. Streaming returns a
single final result.

## Send Requests

```bash
cd examples/online_serving/sensenova_vision
```

The default deployment handles both plain and caption-conditioned images.
For direct chat requests, set `max_tokens: 1` for plain generation, editing,
and dense prediction. For `mixed`, set `extra_args.sensenova_vision_mode` to
`caption_generate` and omit `max_tokens` to keep the two-stage deployment's
8192-token budget. Smaller limits can truncate captions and omit instances.
The client supplies the prompt markers and token limits automatically.

### Text to Image (text2img)

**Python client:**

```bash
python openai_chat_client.py \
    --prompt "A cute corgi astronaut on the moon, cinematic" \
    --modality text2img \
    --output sensenova_vision_text2img.png
```

**curl:**

```bash
curl http://localhost:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": [{"type": "text", "text": "<|im_start|>A cute corgi astronaut on the moon, cinematic<|im_end|>"}]}],
    "modalities": ["image"],
    "max_tokens": 1,
    "extra_args": {"sensenova_vision_mode": "generate"},
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 50,
    "seed": 42
  }'
```

### Image to Text (img2text)

**Python client:**

```bash
python openai_chat_client.py \
    --prompt "What are the main objects in this scene and their relationships?" \
    --modality img2text \
    --image-url /path/to/photo.jpg
```

**curl:**

```bash
IMAGE_BASE64=$(base64 -w 0 photo.jpg)

cat <<EOF > payload.json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "What are the main objects in this scene and their relationships?"},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,${IMAGE_BASE64}"}}
    ]
  }],
  "modalities": ["text"]
}
EOF

curl http://localhost:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d @payload.json
```

### Caption-Conditioned Segmentation Image (caption_generate)

The client requests `modalities: ["image"]`, so the OpenAI response contains
the generated segmentation image. The intermediate caption is not serialized
alongside the image by the chat endpoint. Use the offline inference example
when both the mask and caption are required from one request.

```bash
python openai_chat_client.py \
    --prompt "<image> Please briefly describe the contents of the image. Please respond with interleaved segmentation masks for the corresponding parts of the answer." \
    --modality mixed \
    --image-url /path/to/photo.jpg \
    --output sensenova_vision_mixed.png
```

### Image to Image (img2img)

**Python client:**

```bash
python openai_chat_client.py \
    --prompt "Turn this image into a vibrant cartoon-style illustration." \
    --modality img2img \
    --image-url /path/to/photo.jpg \
    --output sensenova_vision_img2img.png
```

### Text to Text (text2text)

**Python client:**

```bash
python openai_chat_client.py \
    --prompt "What is the capital of France?" \
    --modality text2text
```

## Python Client Arguments

| Argument | Default | Description |
| :------- | :------ | :---------- |
| `--prompt` / `-p` | per-mode default | Text prompt |
| `--output` / `-o` | `sensenova_vision_output.png` | Output file path (image results) |
| `--server` / `-s` | `http://localhost:8092` | Server URL |
| `--image-url` / `-i` | `None` | Input image URL or local path (img2text/img2img/mixed) |
| `--modality` / `-m` | `text2img` | `text2img`, `img2img`, `img2text`, `text2text`, `mixed` |
| `--height` | `1024` | Image height (image-output modes) |
| `--width` | `1024` | Image width (image-output modes) |
| `--num-steps` | `50` | Number of inference steps (image-output modes) |
| `--seed` | `42` | Random seed |
| `--cfg-text-scale` | `None` | Text CFG scale (forwarded to `extra_args`) |
| `--cfg-img-scale` | `None` | Image CFG scale (forwarded to `extra_args`) |
| `--timestep-shift` | `None` | Flow-match timestep shift (forwarded to `extra_args`) |
| `--max-text-tokens` / `--max-think-tokens` | `None` | Token limit for text and captions; defaults to the server budget |

## FAQ

- If you encounter OOM errors, try decreasing `max_model_len` or `gpu_memory_utilization` in the deploy YAML.
- The dense perception, camera pose, and reconstruction modes are exercised by the offline example (`examples/offline_inference/sensenova_vision/end2end.py`), which runs the decoders client-side (e.g. `parse_bbox`, `decode_depth`, `parse_camera_pose`, `decode_point_map`).

## Example materials

??? abstract "openai_chat_client.py"
    ``````py
    --8<-- "examples/online_serving/sensenova_vision/openai_chat_client.py"
    ``````
??? abstract "run_server.sh"
    ``````sh
    --8<-- "examples/online_serving/sensenova_vision/run_server.sh"
    ``````
