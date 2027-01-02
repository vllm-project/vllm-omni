# SenseNova-Vision-7B-MoT on one NVIDIA A100 80 GB

Use the same checkpoint to answer questions about a photo, generate an image,
or edit an existing image. For dense prediction, grounded segmentation and
multi-view geometry, see the [model guide](../../docs/models/sensenova_vision.md).

## Setup

Follow the [CUDA installation guide](../../docs/getting_started/installation/gpu.md)
for this checkout. Run the commands from the repository root on Linux with
Python 3.12. Place an RGB photo at `photo.jpg`.

The examples use [RzZ/SenseNova-Vision-7B-MoT](https://huggingface.co/RzZ/SenseNova-Vision-7B-MoT).
Keep tokenizer files and weights together. The tested checkpoint revision was
`8a04321e792e7ed70b6c064f8b892e66fee30cbc`. See also the
[authors' model card](https://huggingface.co/sensenova/SenseNova-Vision-7B-MoT).

```bash
export MODEL=RzZ/SenseNova-Vision-7B-MoT
export DEPLOY=vllm_omni/deploy/sensenova_vision.yaml
```

| Profile under `vllm_omni/deploy/` | When to use it |
| --- | --- |
| `sensenova_vision.yaml` | Start here. The autoregressive and diffusion stages share GPU 0. |
| `sensenova_vision_think.yaml` | Reproduce the earlier two-stage settings with eager execution. |
| `sensenova_vision_single_stage.yaml` | Run both parts in one diffusion worker without transferring KV cache. |

## Offline inference

### Ask a question about a photo

Run the [shared text example](../../examples/offline_inference/x_to_text/x_to_text.py)
with the default two-stage profile. It writes the answer to `answer.txt`.

```bash
python examples/offline_inference/x_to_text/x_to_text.py \
  --model "$MODEL" --deploy-config "$DEPLOY" \
  --image photo.jpg --prompt "What are the main objects in this scene?" \
  --output answer.txt
```

### Generate and edit images

Save this as `images.py` and run `python images.py`. Both calls reuse one
engine. The sampling helper limits the first stage to one token for plain
image requests. Leave the canvas size unset for edits to preserve the
conditioning image's aspect ratio.

```python
import os
from PIL import Image
from vllm_omni import Omni
from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_prompt
from vllm_omni.model_extras.sensenova_vision import build_sampling_params


def render(engine, task, prompt, images=None):
    request = build_prompt(task, prompt, images)
    params = build_sampling_params(engine.default_sampling_params_list, task)
    results = list(engine.generate(prompts=[request], sampling_params_list=params))
    return results[-1].images[0]


if __name__ == "__main__":
    engine = Omni(model=os.environ["MODEL"], deploy_config=os.environ["DEPLOY"])
    try:
        render(engine, "text2img", "A ceramic teapot on a wooden table").save("teapot.png")
        photo = Image.open("photo.jpg").convert("RGB")
        render(engine, "img2img", "Turn this photo into a watercolor.", [photo]).save("edit.png")
    finally:
        engine.close()
```

## Online serving

Stop the offline engine first. Start the server with the same environment variables.

```bash
vllm serve "$MODEL" --omni --deploy-config "$DEPLOY" --port 8092
```

From another terminal, use the OpenAI Python client. Only the `openai` package
and the photo are needed on the client machine. Change `base_url` for a remote
server. The plain chat template applies the checkpoint's visual question format.

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8092/v1", api_key="EMPTY")
jpeg = base64.b64encode(Path("photo.jpg").read_bytes()).decode()
reply = client.chat.completions.create(
    model="RzZ/SenseNova-Vision-7B-MoT",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "What are the main objects in this scene?"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg}"}},
    ]}],
    modalities=["text"],
    seed=42,
    extra_body={
        "chat_template_kwargs": {"sensenova_plain": True},
        "extra_args": {"sensenova_vision_mode": "understanding"},
    },
)
print(reply.choices[0].message.content)
```

## Verification

Check that the answer describes the photo and that both PNG files open as RGB images.
The generation and editing prompts are independent.

On one A100-SXM4 80 GB with vLLM 0.36.0, both two-stage profiles passed offline
understanding and grounded segmentation with seed 42 and 50 diffusion steps.
After warmup, the default profile had 40,960 KV tokens available and the eager
profile had 56,320. Both exceeded the 32,768-token context requirement.
Earlier sequential HTTP checks used vLLM 0.34.0. Concurrent serving remains
unverified. These measurements cover the model requests, not the runtime
of the code samples above.

Maintained by the community. See [supported models](../../docs/models/supported_models.md)
and [feature compatibility](../../docs/user_guide/feature_compatibility.md).
