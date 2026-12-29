# Image Generation API

vLLM-Omni provides an OpenAI DALL-E compatible API for text-to-image generation using diffusion models.

Each server instance runs a single model (specified at startup via `vllm serve <model> --omni`).

## Quick Start

### Start the Server

For example...

```bash
# Qwen-Image
vllm serve Qwen/Qwen-Image --omni --port 8000

# Z-Image Turbo
vllm serve Tongyi-MAI/Z-Image-Turbo --omni --port 8000
```

### Generate Images

**Using curl:**

```bash
curl -X POST http://localhost:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a dragon laying over the spine of the Green Mountains of Vermont",
    "size": "1024x1024",
    "seed": 42
  }' | jq -r '.data[0].b64_json' | base64 -d > dragon.png
```

**Using curl save to file:**

```bash
curl -o dragon.png -X POST http://localhost:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a dragon laying over the spine of the Green Mountains of Vermont",
    "size": "1024x1024",
    "seed": 42,
    "response_format":"file"
  }'
```

**Using Python:**

```python
import requests
import base64
from PIL import Image
import io

response = requests.post(
    "http://localhost:8000/v1/images/generations",
    json={
        "prompt": "a black and white cat wearing a princess tiara",
        "size": "1024x1024",
        "num_inference_steps": 50,
        "seed": 42,
    }
)

# Decode and save
img_data = response.json()["data"][0]["b64_json"]
img_bytes = base64.b64decode(img_data)
img = Image.open(io.BytesIO(img_bytes))
img.save("cat.png")
```

**Using Python save to file:**

```python
import requests
import base64
from PIL import Image
import io
import re

response = requests.post(
    "http://localhost:8000/v1/images/generations",
    json={
        "prompt": "a black and white cat wearing a princess tiara",
        "size": "1024x1024",
        "num_inference_steps": 50,
        "seed": 42,
        "response_format":"file"
    }
)

# save to file
content_disposition = response.headers.get("Content-Disposition", "")
match = re.search(r'filename="?(.+)"?', content_disposition)
filename = match.group(1) if match else "save.png"
with open(filename, "wb") as f:
    for chunk in response.iter_content(8192):
        f.write(chunk)
print("saved:", filename)
```

**Using OpenAI SDK:**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")

response = client.images.generate(
    model="Qwen/Qwen-Image",
    prompt="a horse jumping over a fence nearby a babbling brook",
    n=1,
    size="1024x1024",
    response_format="b64_json"
)

# Note: Extension parameters (seed, steps, cfg) require direct HTTP requests
```

## API Reference

### Endpoint

Both endpoints accept a JSON request body.

- `POST /v1/images/generations` returns the generated images in the response.
- `POST /v1/images` returns a job ID for [asynchronous generation](#asynchronous-jobs).

### Request Parameters

#### OpenAI Standard Parameters

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `prompt` | string | **required** | Text description of the desired image |
| `model` | string | server's model | Model to use (optional, should match server if specified) |
| `n` | integer | 1 | Number of images to generate (1-10) |
| `size` | string | model defaults | Image dimensions in WxH format (e.g., "1024x1024", "512x512") |
| `response_format` | string | "b64_json" | Response format (`"b64_json"` or `"file"`) |
| `user` | string | null | User identifier for tracking |

#### vllm-omni Extension Parameters

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `negative_prompt` | string | null | Text describing what to avoid in the image |
| `num_inference_steps` | integer | model defaults | Number of diffusion steps |
| `guidance_scale` | float | model defaults | Classifier-free guidance scale (typically 0.0-20.0) |
| `true_cfg_scale` | float | model defaults | True CFG scale (model-specific parameter, may be ignored if not supported) |
| `seed` | integer | null | Random seed for reproducibility |

#### FLUX.2 Klein and FLUX.3 samplers

Set `"sampler"` in `extra_args` to select the sampler. Supported values are
`euler` (default), `res_multistep`, `heun`, and `dpmpp_2m`. Omitting `sampler`
or selecting `euler` keeps the Flow Matching Euler update over the model's
sigma schedule. `res_multistep` and `dpmpp_2m` use one model evaluation per
step; `heun` evaluates the model again at the Euler proposal, so an N-step
schedule ending at zero uses `2N - 1` evaluations. Disable cache acceleration
when using Heun. The FLUX.3 flow-map (sd) variant accepts only `euler`, and
FLUX.2 Klein rejects schedulers configured with `stochastic_sampling`.

```bash
curl -X POST http://localhost:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a fox sitting in a sunlit forest",
    "num_inference_steps": 20,
    "extra_args": {"sampler": "dpmpp_2m"}
  }' | jq -r '.data[0].b64_json' | base64 -d > fox.png
```

### Response Format

By default, `POST /v1/images/generations` returns JSON in the following format. Asynchronous jobs with `response_format` set to `b64_json` use the same format for the downloaded result.

```json
{
  "created": 1701234567,
  "data": [
    {
      "b64_json": "<base64-encoded PNG>",
      "url": null,
      "revised_prompt": null
    }
  ]
}
```

## Asynchronous Jobs

Use `POST /v1/images` when generation may outlast the client connection. It accepts the same [request parameters](#request-parameters) as `POST /v1/images/generations`. The response contains an `id` and an initial `status` of `queued`. Use that `id` as `{job_id}` in subsequent requests.

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | `/v1/images` | Submit a generation request |
| GET | `/v1/images` | List image jobs using `after`, `limit`, and `order` |
| GET | `/v1/images/{job_id}` | Retrieve status and metadata |
| GET | `/v1/images/{job_id}/content` | Download the completed result |
| DELETE | `/v1/images/{job_id}` | Cancel an active job or delete a finished job and its output |

### Submit, Poll, and Download

The following example requests two images in a ZIP archive.

```bash
base=http://localhost:8000/v1/images
job_id=$(curl -fsS "$base" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A small robot reading beside a window","n":2,"response_format":"file"}' \
  | jq -r '.id')

while true; do
  job=$(curl -sS "$base/$job_id") || break
  case $(jq -r '.status' <<< "$job") in
    queued|in_progress) sleep 2 ;;
    completed) curl -fSL "$base/$job_id/content" -o images.zip; break ;;
    *) echo "$job" >&2; break ;;
  esac
done
```

With `response_format: "file"`, a single image downloads directly. Multiple images download as a ZIP. The default `b64_json` saves the same JSON response as synchronous generation, with one Base64 image per entry in `data`. `output_format` selects the image encoding in either mode. Status and list responses contain only metadata.

### Status and Storage

Jobs progress from `queued` to `in_progress` and then `completed` or `failed`. The server sets `progress` to 100 after saving the output. Intermediate percentages are unavailable. A failed status query returns the job record with the stored error's HTTP status. Downloads return 404 for unfinished or missing jobs and 422 for failed jobs. An aborted generation or an empty image result fails the job without publishing a file.

If the engine cannot confirm cancellation while the job is active, or cleanup is still in progress, DELETE returns 409. Check the job status and retry deletion using the same ID.

Generation continues after the client disconnects. Job records require a single API worker and are lost on restart. The server stores outputs under `VLLM_OMNI_SERVER_STORAGE__PATH`. Image jobs use the same [storage expiration settings](videos_api.md#storage-expiration) as video jobs. A successful expiration sweep removes both the output and its job record.

## Examples

### Multiple Images

```bash
curl -X POST http://localhost:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a steampunk city set in a valley of the Adirondack mountains",
    "n": 4,
    "size": "1024x1024",
    "seed": 123
  }'
```

This generates 4 images in a single request.

### With Negative Prompt

```python
response = requests.post(
    "http://localhost:8000/v1/images/generations",
    json={
        "prompt": "a portrait of a skier in deep powder snow",
        "negative_prompt": "blurry, low quality, distorted, ugly",
        "num_inference_steps": 100,
        "size": "1024x1024",
    }
)
```

## Parameter Handling

The API passes parameters directly to the diffusion pipeline without model-specific transformation:

- **Default values**: When parameters are not specified, the underlying model uses its own defaults
- **Pass-through design**: User-provided values are forwarded directly to the diffusion engine
- **Minimal validation**: Only basic type checking and range validation at the API level

### Parameter Compatibility

The API passes parameters directly to the diffusion pipeline without model-specific validation.

- Unsupported parameters may be silently ignored by the model
- Incompatible values will result in errors from the underlying pipeline
- Recommended values vary by model - consult model documentation

**Best Practice:** Start with the model's recommended parameters, then adjust based on your needs.

## Error Responses

### 400 Bad Request

Invalid parameters (e.g., model mismatch):

```json
{
  "detail": "Invalid size format: '1024x'. Expected format: 'WIDTHxHEIGHT' (e.g., '1024x1024')."
}
```

### 422 Unprocessable Entity

Validation errors (missing required fields):

```json
{
  "detail": [
    {
      "loc": ["body", "prompt"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

### 503 Service Unavailable

Diffusion engine not initialized:

```json
{
  "detail": "Diffusion engine not initialized. Start server with a diffusion model."
}
```

## Troubleshooting

### Server Not Running

```bash
# Check if server is responding
curl http://localhost:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "test"}'
```

### Out of Memory

If you encounter OOM errors:

1. Reduce image size: `"size": "512x512"`
2. Reduce inference steps: `"num_inference_steps": 25`
3. Generate fewer images: `"n": 1`

## Testing

Run the test suite to verify functionality:

```bash
# All image generation tests
pytest tests/entrypoints/openai_api/test_image_server.py -v

# Specific test
pytest tests/entrypoints/openai_api/test_image_server.py::test_generate_single_image -v
```

## Development

Enable debug logging to see prompts and generation details:

```bash
vllm serve Qwen/Qwen-Image --omni \
  --uvicorn-log-level debug
```
