# WeVisOne-VL-4B on a single RTX 4090

[Tencent WeVisOne-VL-4B on ModelScope](https://modelscope.cn/models/tencent-community/WeVisOne-VL-4B)
is a Qwen3-VL-based vision-language model for object localization, OCR and
pixel-level perception. This recipe serves its vision-language backbone in
the vLLM-Omni nightly container on one NVIDIA RTX 4090 (24 GB).

## Start the server

On a host with Docker and NVIDIA Container Toolkit, expose GPU 0 and the
default API port. The checkpoint identifier below is Tencent's Hugging Face
release of the model. The container runs the standard vLLM chat server with
the model defaults.

```bash
docker run --rm --gpus device=0 --ipc=host -p 127.0.0.1:8000:8000 \
  vllm/vllm-omni:nightly vllm serve tencent/WeVisOne-VL-4B
```

## Try an image question

Once the server is ready, send an image and a question in the same message.
The server needs network access to fetch the example image.

```bash
curl -fsS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "tencent/WeVisOne-VL-4B",
    "messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "https://huggingface.co/spaces/hugging-apps/wevisone-vl-4b/resolve/main/examples/dogs.jpg"}},
      {"type": "text", "text": "Describe the dogs in this image."}
    ]}]
  }'
```

Read the answer in `choices[0].message.content`.

## Vision tasks

The [interactive demo](https://huggingface.co/spaces/hugging-apps/wevisone-vl-4b)
exposes these ten tasks. Its menu labels select task-specific prompts and
postprocessing in the demo client. The chat request above illustrates Caption / VQA.

| Demo task | Purpose and output | Example query |
| --- | --- | --- |
| Grounding | Locate the objects matching a referring expression with bounding boxes. | Boys holding a microphone |
| Dense Detection | Detect instances of the requested categories with boxes. Supply one category per line. | Sofa, pillow and lamp on separate lines |
| Counting (boxes) | Count matching objects and show a box around each instance. | White chess pieces |
| Counting (points) | Count matching objects and mark each with a point for visual checking. | White chess pieces |
| Pointing | Mark the locations of the requested objects with points. | Dogs |
| OCR (all text) | Read all visible text and locate it with boxes. | No query required |
| OCR (locate text) | Find the boxes containing a specific string. | COFFEE |
| Caption / VQA | Generate a description or answer a question about the image. | What are the dogs doing? |
| Segmentation | Produce a binary foreground mask for the object described. | The person holding a parasol |
| Matting | Produce an alpha matte with soft boundaries for compositing. | The person in the foreground |

For overlays, masks and cutouts, use the demo or the
[upstream inference implementation](https://huggingface.co/tencent/WeVisOne-VL-4B).
Segmentation and matting require WeVisOne's pixel decoder. The plain chat
endpoint returns generated text; it does not run that decoder or render images.
