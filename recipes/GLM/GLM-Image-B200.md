# GLM-Image generation and editing on one NVIDIA B200

Use this recipe to serve `zai-org/GLM-Image` with vLLM-Omni on one B200.
The autoregressive stage generates visual tokens and the diffusion stage
uses them to render the image. Both stages run on GPU 0 in the same service.
See the [model card](https://huggingface.co/zai-org/GLM-Image) and
the [GLM-Image serving guide](../../docs/user_guide/examples/online_serving/glm_image.md).

## Verified requests

| Task | Endpoint | Input | Output |
| --- | --- | --- | --- |
| [Text-to-image](../../docs/user_guide/examples/online_serving/text_to_image.md) | `POST /v1/images/generations` | One text prompt | One 1024×1024 PNG |
| [Image editing](../../docs/user_guide/examples/online_serving/image_to_image.md) | `POST /v1/chat/completions` | One reference PNG and one text prompt | One 1024×1024 PNG |

## Hardware and software

| Component | Tested configuration |
| --- | --- |
| GPU | 1× NVIDIA B200 ([180 GB HBM3e](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html)) |
| OS and driver | Ubuntu 22.04, NVIDIA driver 580.173.02 |
| Python and PyTorch | Python 3.12.16, PyTorch 2.13.0+cu130 |
| Serving runtime | vLLM 0.32.0 and vLLM-Omni 0.32.0 release wheels |
| Model dependencies | Transformers 5.19.0, Diffusers 0.40.0, cuDNN 9.25.1.1 |

## Installation

Start in the vLLM-Omni repository root. The two example clients and the cuDNN
requirements file used in this run are available at
[revision `dcfaf263c`](https://github.com/vllm-project/vllm-omni/tree/dcfaf263cee69632a96ece5522e5142899d7c025).
The checkpoint occupies 33.3 GiB.

```bash
export GLM_IMAGE_DIR="$HOME/glm-image"
mkdir -p "$GLM_IMAGE_DIR"
uv venv --python 3.12 "$GLM_IMAGE_DIR/.venv"
source "$GLM_IMAGE_DIR/.venv/bin/activate"
uv pip install --torch-backend=cu130 vllm==0.32.0 vllm-omni==0.32.0 transformers==5.19.0
hf download zai-org/GLM-Image --revision 2c433cc0cbc293bde2ac8ca9624f279b5d23fcf4 \
    --local-dir "$GLM_IMAGE_DIR/models/GLM-Image"
```

The diffusion warmup on this host required the repository's pinned cuDNN
9.25.1 runtime. Load it in the server terminal.

```bash
uv pip install --target "$GLM_IMAGE_DIR/cudnn-runtime" --no-deps \
    --only-binary=:all: --require-hashes -r requirements/cudnn-runtime.txt
CUDNN_LIB="$GLM_IMAGE_DIR/cudnn-runtime/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$CUDNN_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$CUDNN_LIB/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
python -c 'import torch; assert torch.backends.cudnn.version() == 92501'
```

## Command

Start the server in that terminal. The stage 0 memory fraction leaves space
for the diffusion stage on the same GPU.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 vllm serve "$GLM_IMAGE_DIR/models/GLM-Image" \
    --omni --host 127.0.0.1 --port 8091 \
    --stage-overrides '{"0":{"devices":"0","gpu_memory_utilization":0.30,"enforce_eager":true},"1":{"devices":"0"}}'
```

## Verification

Once the server is ready, open a second terminal in the same repository and run

```bash
source "$HOME/glm-image/.venv/bin/activate"
```

Run the [generation client](../../examples/online_serving/text_to_image/openai_chat_client.py)
and pass its output to the [editing client](../../examples/online_serving/image_to_image/openai_chat_client.py).

```bash
python examples/online_serving/text_to_image/openai_chat_client.py \
    --server http://127.0.0.1:8091 --width 1024 --height 1024 --steps 50 --seed 42 \
    --prompt 'Close-up product photograph of one red ceramic mug on a wooden table. A single white Chinese character "山" is printed on the front of the mug.' \
    --output generated.png

python examples/online_serving/image_to_image/openai_chat_client.py \
    --server http://127.0.0.1:8091 --width 1024 --height 1024 --steps 50 --seed 42 \
    --guidance 1.5 --input generated.png \
    --prompt 'Recolor the entire glazed surface of the mug, including its handle and rim, a saturated cobalt blue. The mug is blue all over, with a small white "山" on the front. Preserve the wooden tabletop, lighting and composition of the reference photograph.' \
    --output edited.png
```

Stop the server with Ctrl+C after the edit returns.

Both requests returned HTTP 200 in one serving session. The times below
measure one client invocation per request, including PNG download and save,
after the server was ready.

| Request | Output | Client wall time | Observed result |
| --- | --- | ---: | --- |
| Text-to-image | `generated.png`, 1024×1024 | 44.07 s | Red ceramic mug on a wooden table, with a stylized white mark approximating “山”. |
| Image editing | `edited.png`, 1024×1024 | 41.85 s | The mug body and handle turned blue. The wooden table and white “山” remained visible, with changes to the framing and lettering. |
