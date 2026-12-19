# API Server

vLLM-Omni exposes OpenAI-compatible HTTP APIs plus vLLM-Omni extensions for
image, audio, video, realtime, and robot-policy workloads. Use this page to
choose an endpoint; follow the linked reference page for model-specific fields,
wire protocols, and response details.

Each server instance hosts one model. An endpoint is usable only when the
loaded model supports that task.

This guide focuses on vLLM-Omni's primary task endpoints. Compatible models
may also expose standard routes inherited from vLLM, such as
`POST /v1/completions`; those routes remain model- and task-dependent.

`POST /tokenize`, `POST /detokenize`, and the opt-in `GET /tokenizer_info`
require a model with a configured tokenization handler. Pure diffusion servers
do not expose these routes and return HTTP 404; token counting is unavailable
for those servers.

## Start and Verify the Server

Start a model with the shared serving command:

```bash
vllm serve <model> --omni --port 8091
```

Some models require additional flags or a deployment configuration. Use the
model-specific guide when one is provided.

After the server starts, check its health and served model name:

```bash
export VLLM_OMNI_BASE_URL=http://localhost:8091

curl "$VLLM_OMNI_BASE_URL/health"
curl "$VLLM_OMNI_BASE_URL/v1/models" | jq .
curl "$VLLM_OMNI_BASE_URL/v1/omni/capabilities" | jq .
```

Use `http://localhost:8091/v1` as the `base_url` for an OpenAI SDK client. If
the server was started with `--api-key`, include an `Authorization` header with
`Bearer <api-key>` in requests.

[Capability discovery](capabilities.md) describes model request profiles,
endpoint exposure, and the observed execution gate. Clients can use it to
select a supported operation and input mode for each served model name.

### Served model aliases

Use `--served-model-name primary-name alternate-name` to expose multiple names
for the same model. `GET /v1/models` lists these names. Chat, image generation,
image editing, image and video segmentation, video depth estimation, and video
generation accept any configured name in their `model` field. Generated-video
WebSocket sessions and the OpenAI Realtime handler at `/v1/realtime` also accept
these names. The first configured name remains the default response name.

Omitting an optional `model` field retains the default model. Image generation,
image editing, image and video segmentation, and video depth estimation also
retain the `model: "auto"` shorthand. The OpenAI Realtime handler does not treat
`auto` as a shorthand; it must be a configured name to be accepted there.

An unconfigured name is rejected before generation. In particular, pure
diffusion Chat Completions return a model-not-found error (HTTP 404), matching
the other Chat Completions serving paths.

## Browser Access (CORS)

A web page calling the server directly from another origin needs CORS
permission. vLLM-Omni inherits vLLM's CORS middleware and CLI options. By
default, `--allowed-origins` is an empty list: no cross-origin browser access
is allowed. Server-to-server clients, including Python SDKs, do not require
CORS configuration.

For a local web page served on port 8000 and an API server on port 8091:

```bash
vllm serve <model> --omni --host 127.0.0.1 --port 8091 \
  --allowed-origins '["http://localhost:8000", "http://127.0.0.1:8000"]' \
  --allowed-methods '["GET", "POST"]' \
  --allowed-headers '["Content-Type", "Authorization"]'
```

An origin is a scheme, hostname, and port, with no path or trailing slash.
`localhost` and `127.0.0.1` are different origins, as are different ports or
schemes. The options above accept JSON lists. `--allowed-methods` and
`--allowed-headers` default to `["*"]`; this example restricts both.
`--allow-credentials` is disabled by default. Enable it only when the browser
needs credentialed requests, such as cookies, and use explicit allowed origins.

Check a browser-style preflight request before sending a generation request:

```bash
curl -i -X OPTIONS http://127.0.0.1:8091/v1/models \
  -H 'Origin: http://localhost:8000' \
  -H 'Access-Control-Request-Method: GET' \
  -H 'Access-Control-Request-Headers: authorization'
```

With the configuration above, this returns HTTP 200 and
`Access-Control-Allow-Origin: http://localhost:8000`. An unlisted origin,
method, or header fails preflight with HTTP 400. An ordinary request from an
unlisted origin can still execute and return HTTP 200 without an allow-origin
header; the browser prevents the page from reading that response. CORS is not
authentication or network access control. Keep a local-only server bound to
loopback, and configure authentication separately when exposing it.

## Choose a Core HTTP Endpoint

Prefer a task-specific endpoint when one matches your workload. Use Chat
Completions for conversational or heterogeneous omni pipelines, rather than as
the default wrapper for every generation task.

| Task | Endpoint | Request | Response | Details |
| ------ | ---------- | --------- | ---------- | --------- |
| Conversation or multimodal understanding/generation | `POST /v1/chat/completions` | JSON | OpenAI-style JSON or SSE | [Chat Completions](chat_completions_api.md) |
| Text-to-speech | `POST /v1/audio/speech` | JSON | Audio bytes or SSE | [Speech](speech_api.md) |
| Sound, music, or ambient audio generation | `POST /v1/audio/generate` | JSON | Audio bytes | [Audio Generation](audio_generate_api.md) |
| Text-to-image | `POST /v1/images/generations` | JSON | Base64 JSON or an image file | [Image Generation](image_generation_api.md) |
| Image editing | `POST /v1/images/edits` | Multipart form | Base64 JSON or SSE | [Image Edit](image_edit_api.md) |
| Promptable image segmentation | `POST /v1/images/segmentations` | Multipart form | Instance masks, boxes, scores (JSON) | [Image Segmentation](image_segmentation_api.md) |
| Video concept segmentation and tracking | `POST /v1/videos/segmentations` | Multipart form | Per-frame tracked instance masks, boxes, scores (JSON); optional mask videos | [Video Segmentation](video_segmentation_api.md) |
| Video depth estimation | `POST /v1/videos/depth` | Multipart form | Per-frame depth as a rendered MP4; optional raw float16 depth (NPZ); camera intrinsics and extrinsics from multi-view models | [Video Depth](video_depth_api.md) |
| 3D human body estimation | `POST /v1/videos/bodies` | Multipart form | Per person and frame: 3D keypoints, camera-frame position, body rig parameters (JSON); optional meshes (NPZ) | [Video Bodies](video_bodies_api.md) |
| Video generation (recommended) | `POST /v1/videos` | Multipart form | Asynchronous job JSON | [Videos](videos_api.md) |
| Video generation (blocking) | `POST /v1/videos/sync` | Multipart form | Video bytes | [Videos](videos_api.md#synchronous-response) |

`POST /v1/videos/sync` is intended for tests and simple scripts. Use the
asynchronous job API for production requests so clients can poll, download,
and delete generated videos independently.

## Minimal Requests

The examples below assume a compatible model is already running. TTS voices,
media inputs, generation controls, and output capabilities vary by model.

=== "Chat"

    ```bash
    curl "$VLLM_OMNI_BASE_URL/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d '{
        "messages": [{"role": "user", "content": "Describe vLLM-Omni briefly."}],
        "modalities": ["text"]
      }'
    ```

=== "Speech"

    ```bash
    curl "$VLLM_OMNI_BASE_URL/v1/audio/speech" \
      -H "Content-Type: application/json" \
      -d '{
        "input": "Hello from vLLM-Omni.",
        "voice": "vivian"
      }' \
      --output speech.wav
    ```

=== "Audio"

    ```bash
    curl "$VLLM_OMNI_BASE_URL/v1/audio/generate" \
      -H "Content-Type: application/json" \
      -d '{
        "input": "Ocean waves on a quiet beach",
        "audio_length": 5.0
      }' \
      --output audio.wav
    ```

=== "Image"

    ```bash
    curl "$VLLM_OMNI_BASE_URL/v1/images/generations" \
      -H "Content-Type: application/json" \
      -d '{
        "prompt": "A small robot reading beside a window",
        "size": "1024x1024",
        "response_format": "file"
      }' \
      --output image.png
    ```

=== "Image edit"

    ```bash
    curl "$VLLM_OMNI_BASE_URL/v1/images/edits" \
      -F "image=@input.png" \
      -F "prompt=Turn the background into a snowy mountain" \
      | jq -r '.data[0].b64_json' \
      | base64 --decode > edited.png
    ```

=== "Video"

    ```bash
    curl "$VLLM_OMNI_BASE_URL/v1/videos" \
      -F "prompt=A cinematic tracking shot of a mountain lake at sunrise" \
      -F "size=1280x720" \
      -F "seconds=5"
    ```

    The response contains a video job `id`. Poll and download it with:

    ```bash
    curl "$VLLM_OMNI_BASE_URL/v1/videos/<video_id>"
    curl -L "$VLLM_OMNI_BASE_URL/v1/videos/<video_id>/content" --output video.mp4
    ```

## Choose a Streaming or Realtime Endpoint

These WebSocket APIs have different event schemas and cannot be used
interchangeably.

| Workload | Endpoint | Interaction model | Details |
| ---------- | ---------- | ------------------- | --------- |
| Incremental text input for speech synthesis | `WS /v1/audio/speech/stream` | Send text events and receive audio | [Streaming Text to Speech](speech_api.md#streaming-text-input-websocket) |
| Live video understanding | `WS /v1/video/chat/stream` | Send video frames and receive text/audio | [Streaming Video Input](video_stream_api.md) |
| Turn-based realtime audio | `WS /v1/realtime` | Stream one audio input and receive transcript/audio events | [Realtime Audio](realtime_openai_duplex_api.md) |
| Continuous speech-to-speech interaction | `WS /v1/realtime?duplex=1` (alias `WS /v1/duplex`) | Listen and speak concurrently with session control | [Full Duplex](full_duplex_api.md) |
| Generated video chunks | `WS /v1/realtime/video` | Start a diffusion request and receive fragmented MP4 | [Streaming Video Output](streaming_video_output_api.md) |
| Robot policy inference | `WS /v1/realtime/robot/openpi` | Send MessagePack observations and receive action arrays | [OpenPI Robot Policy](openpi_api.md) |

All six routes are model- or configuration-dependent. In particular,
`/v1/realtime` is full duplex when the server is a duplex server: the model's
pipeline declares a `duplex_plugin` and its deploy configuration sets
`session_mode: duplex` (with `session_mode: turn` the same model boots the
ordinary turn-based serving stack instead). On a duplex server a stock
Realtime client needs no vendor query parameter; `duplex=0` opts out of native
duplex and selects the turn-based Realtime handler. It runs generation on the
same stages, alongside live websocket sessions, and opens no duplex session
or consumes a `duplex_session.max_sessions` slot -- see
[Full Duplex](full_duplex_api.md).
Such a server serves the websocket route plus `POST /v1/chat/completions`,
`/v1/models` and `/health`, and no other turn-based HTTP route. On a server
that is not duplex, an explicit `?duplex=1` is refused rather than answered by
the turn-based handler, so a client that requested duplex never silently gets
the other protocol.

## Related Endpoints

| Purpose | Endpoints | Reference |
| --------- | ----------- | ----------- |
| Discovery and readiness | `GET /health`, `GET /v1/models` | This page |
| Batched conversations | `POST /v1/chat/completions/batch` | [Batch requests](chat_completions_api.md#batch-requests) |
| Batched speech | `POST /v1/audio/speech/batch` | [Batch speech generation](speech_api.md#batch-speech-generation) |
| TTS voice management | `GET/POST /v1/audio/voices`, `DELETE /v1/audio/voices/{name}` | [Voices](speech_api.md#voices-endpoint) |
| Video job lifecycle | `GET /v1/videos`, `GET/DELETE /v1/videos/{video_id}`, `GET /v1/videos/{video_id}/content` | [Video endpoints](videos_api.md#endpoints) |
| Release and restore stage memory | `POST /v1/omni/sleep`, `POST /v1/omni/wakeup` | [Sleep Mode](../features/sleep_mode.md) |
| Run one stage per call (experimental) | `POST /v1/run` | [Independent Stage Execution](../features/independent_stage_execution.md) |

## Standalone Servers

JoyVL provides a stateful HTTP interaction orchestrator in front of another
model server. Mage-VL provides a WebSocket service backed by Transformers.
Both run as separate processes with their own routes. See
[Standalone Servers](standalone_servers.md) for deployment and module locations.

## Compatibility Notes

- A registered path does not mean every model supports it. Unsupported tasks
  return an OpenAI-style error or a WebSocket `error` event.
- Use JSON for Chat, Speech, Audio Generation, and Image Generation. Use
  `multipart/form-data` when uploading images, videos, or other files.
- Generation can take minutes for large diffusion models. Configure client
  timeouts accordingly; prefer asynchronous video jobs over long blocking
  requests.
- Model-specific parameters are vLLM-Omni extensions. Check the endpoint
  reference before assuming an OpenAI SDK exposes them directly.
