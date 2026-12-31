# SenseNova-Vision: Online serving

Use the OpenAI-compatible chat completions API for
[SenseNova-Vision-7B-MoT](https://huggingface.co/sensenova/SenseNova-Vision-7B-MoT).
The client supports text and image generation, image editing, visual questions,
dense prediction, detection, OCR, multi-view camera pose and grounded segmentation.
Use the [offline example](../../offline_inference/sensenova_vision/README.md)
for multi-view 3D reconstruction or to retrieve a caption and mask together.

## Launch the Server

```bash
bash examples/online_serving/sensenova_vision/run_server.sh
# or, with overrides
MODEL=RzZ/SenseNova-Vision-7B-MoT \
DEPLOY_CONFIG=vllm_omni/deploy/sensenova_vision.yaml \
PORT=8092 \
    bash examples/online_serving/sensenova_vision/run_server.sh
```

Equivalently, run `vllm serve` directly:

```bash
vllm serve RzZ/SenseNova-Vision-7B-MoT \
    --omni \
    --port 8092 \
    --deploy-config vllm_omni/deploy/sensenova_vision.yaml
```

The default deployment runs the autoregressive model and diffusion model on GPU 0.
Set `DEPLOY_CONFIG=vllm_omni/deploy/sensenova_vision_single_stage.yaml` to run
both text and image generation in one diffusion worker.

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
  "modalities": ["text"],
  "chat_template_kwargs": {"sensenova_plain": true},
  "extra_args": {"sensenova_vision_mode": "understanding"}
}
EOF

curl http://localhost:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d @payload.json
```

### Dense prediction (img2dense)

For dense predictions and grounded segmentation, omit `--height` and `--width` to keep the output aligned with the resized input. Forcing a square output on a rectangular input can distort the prediction.

```bash
python openai_chat_client.py --modality img2dense --dense-task depth \
    --image-url /path/to/photo.jpg --output depth.png
```

### Caption-conditioned segmentation image (caption_generate)

```bash
python openai_chat_client.py \
    --prompt "<image> Please briefly describe the contents of the image. Please respond with interleaved segmentation masks for the corresponding parts of the answer." \
    --modality mixed \
    --image-url /path/to/photo.jpg \
    --output sensenova_vision_mixed.png
```

The client requests `modalities: ["image"]`, so the OpenAI response contains
the generated segmentation image. The intermediate caption is not serialized
alongside the image by the chat endpoint. Use the
[offline example](../../offline_inference/sensenova_vision/README.md) when both
the mask and caption are required from one inference request.

### Image to Image (img2img)

```bash
python openai_chat_client.py \
    --prompt "Turn this image into a vibrant cartoon-style illustration." \
    --modality img2img \
    --image-url /path/to/photo.jpg \
    --output sensenova_vision_img2img.png
```

### Text to Text (text2text)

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
| `--text-output` | `None` | Optional output file for text results |
| `--dense-task` | `depth` | Select `depth`, `normal` or `segmentation` for `img2dense` |
| `--server` / `-s` | `http://localhost:8092` | Server URL |
| `--image-url` / `-i` | `None` | Input image URL or local path for image-conditioned tasks |
| `--modality` / `-m` | `text2img` | `text2img`, `img2img`, `img2text`, `text2text`, `img2dense`, `dense_detection`, `dense_OCR`, `multi-img2text`, `mixed` |
| `--height` | Automatic | Output height. Defaults to 1024 for text2img and follows the resized input for image-conditioned tasks. |
| `--width` | Automatic | Output width. Defaults to 1024 for text2img and follows the resized input for image-conditioned tasks. |
| `--num-steps` | `50` | Number of inference steps (image-output modes) |
| `--seed` | `42` | Random seed |
| `--cfg-text-scale` | `None` | Text CFG scale (forwarded to `extra_args`) |
| `--cfg-img-scale` | `None` | Image CFG scale (forwarded to `extra_args`) |
| `--timestep-shift` | `None` | Flow-match timestep shift (forwarded to `extra_args`) |
| `--max-text-tokens` / `--max-think-tokens` | `None` | Token limit for text and captions; defaults to the server budget |
