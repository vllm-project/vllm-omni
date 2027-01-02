# Videos API

vLLM-Omni provides an OpenAI-compatible video generation API for diffusion
video models. The API supports asynchronous video jobs through `/v1/videos` and
a synchronous benchmark-oriented endpoint through `/v1/videos/sync`.

Each server instance runs a single model specified at startup with
`vllm serve <model> --omni`.

## Quick Start

### Start the Server

```bash
vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers --omni --port 8091
```

### Create a Video Job

```bash
create_response=$(curl -s http://localhost:8091/v1/videos \
  -F "prompt=A cinematic tracking shot of a mountain lake at sunrise" \
  -F "width=1280" \
  -F "height=720" \
  -F "num_frames=80" \
  -F "fps=16" \
  -F "num_inference_steps=40")

video_id=$(echo "${create_response}" | jq -r '.id')
```

### Poll and Download

```bash
curl -s "http://localhost:8091/v1/videos/${video_id}" | jq .
curl -L "http://localhost:8091/v1/videos/${video_id}/content" -o output.mp4
```

## API Reference

### Endpoints

| Endpoint | Method | Description |
| ---------- | -------- | ------------- |
| `/v1/videos` | `POST` | Create an asynchronous video generation job |
| `/v1/videos/sync` | `POST` | Generate a video synchronously and return raw video bytes |
| `/v1/videos/{video_id}` | `GET` | Retrieve job status and metadata |
| `/v1/videos` | `GET` | List stored video jobs |
| `/v1/videos/{video_id}/content` | `GET` | Download generated content; `variant=video` (default) returns the MP4, `variant=lidar` returns a job's numeric LiDAR file when its record carries a `lidar` descriptor |
| `/v1/videos/{video_id}` | `DELETE` | Delete a video job and stored output |

Use the `id` returned by `POST /v1/videos` as `{video_id}`. Video jobs require a single API worker. Restarting the server clears the job records, so status and download requests for previous IDs return HTTP 404. MiniMax H3 can still use or delete persisted continuation sources when `latent_cache_dir` is set.

### Request Parameters

`POST /v1/videos` and `POST /v1/videos/sync` accept `multipart/form-data`.

#### OpenAI-style fields

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `prompt` | string | **required** | Text prompt for video generation |
| `model` | string | server's model | Optional model name |
| `seconds` | string | null | Requested clip duration in seconds |
| `size` | string | null | Requested output size in `WIDTHxHEIGHT` format |
| `user` | string | null | Optional user identifier |

#### vLLM-Omni extension fields

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `input_reference` | file | null | Uploaded reference image or video for image-to-video/video-to-video requests |
| `input_references` | repeated file | null | Ordered reference uploads; supported media types and mapping to model inputs depend on the active model |
| `timeline_guides` | string | null | MiniMax H3 JSON manifest of ordered timeline guides; see [MiniMax H3 Timeline Guides](#minimax-h3-timeline-guides) |
| `guide_files` | repeated file | null | Guide uploads addressed by zero-based `upload_index` in `timeline_guides` |
| `control_reference` | file | null | Optional uploaded image/video control, up to 512 MiB, for models that declare control-upload support |
| `source_reference` | file | null | H3 inpainting source video, up to 512 MiB; requires `mask_reference` |
| `mask_reference` | file | null | H3 static mask image or temporal mask video, up to 512 MiB; white means regenerate |
| `control_type` | string | null | Cosmos3: `edge`, `blur`, `depth`, `seg`, `wsm`; H3: `canny`, `depth`, `hed`, `mlsd`, `pose`, `inpaint`. See model-specific requirements below |
| `image_reference` | string | null | JSON-encoded reference image payload; do not combine with `input_reference` or `video_reference` |
| `video_reference` | string | null | JSON-encoded reference video payload; do not combine with `input_reference` or `image_reference` |
| `audio_reference` | string | null | JSON-encoded audio reference for speech-to-video: `{"audio_url": "..."}` — supports HTTP(s) URLs or base64 data URLs |
| `source_video` | file | null | Source for MiniMax H3 or MAGI-2 latent editing, or H3 IC refinement (`.mp4` or `.mov`, up to 512 MiB) |
| `output_size` | string | 2560x1440 | [Regenerate IC](gh-file:recipes/Efficient-Large-Model/Open-H3-Regenerate-2K-IC-B300.md) delivery dimensions. Use `size` for the input canvas. |
| `source_audio` | file | null | Optional source audio for MiniMax H3 or MAGI-2 latent editing (`.wav` or `.mp3`, up to 512 MiB) |
| `video_noise_mask` | file | null | MiniMax H3 or MAGI-2 video mask in UTF-8 JSON. `0` preserves and `1` regenerates a token |
| `audio_noise_mask` | file | null | MiniMax H3 or MAGI-2 audio mask in UTF-8 JSON. `0` preserves and `1` regenerates a token |
| `width` | integer | model default | Output video width |
| `height` | integer | model default | Output video height |
| `num_frames` | integer | 1 | Number of generated frames |
| `fps` | number | model default | Output frames per second. MAGI-2 supports 25 and 12.5. |
| `num_inference_steps` | integer | model default | Number of diffusion steps |
| `guidance_scale` | number | null | CFG guidance scale for the low-noise stage |
| `guidance_scale_2` | number | null | CFG guidance scale for the high-noise stage |
| `boundary_ratio` | number | null | Boundary split ratio for multi-stage denoising |
| `flow_shift` | number | null | Scheduler flow-shift value |
| `true_cfg_scale` | number | null | True CFG scale when supported by the model |
| `seed` | integer | null | Random seed for reproducibility |
| `generate_sound` | boolean | false | Request model-generated audio for video models that support sound generation |
| `sound_duration` | number | null | Duration in seconds for generated audio; defaults to generated video duration |
| `negative_prompt` | string | null | Text describing what to avoid in the generated video |
| `enable_frame_interpolation` | boolean | null | Enable post-generation frame interpolation |
| `frame_interpolation_exp` | integer | null | Interpolation exponent; `1=2x`, `2=4x`, and so on |
| `frame_interpolation_scale` | number | null | RIFE inference scale |
| `frame_interpolation_model_path` | string | null | Local path or Hugging Face repo for the interpolation model |
| `lora` | string | null | JSON-encoded LoRA configuration object |
| `extra_params` | string | null | JSON-encoded object for additional model-specific parameters |

### Create Response

`POST /v1/videos` returns a job record:

```json
{
  "id": "video-123",
  "status": "queued",
  "created_at": 1701234567
}
```

The final content is available from `/v1/videos/{video_id}/content` after the
job status becomes `completed`.

`queued` means the request is still waiting for diffusion scheduler admission.
The status changes to `in_progress` when the scheduler first selects the
request for execution.

`DELETE /v1/videos/{video_id}` issues a bounded engine abort
(`VLLM_OMNI_ABORT_TIMEOUT`, default 2s), then cancels the frontend
task. Cancellation cleanup is also bounded and best-effort: it confirms
the abort was submitted. In request execution mode, MiniMax-H3 checks
cancellation at model boundaries,
including before and after input preparation, after each denoising step, and
before decode, and skips the remaining generation when cancelled. Input
preparation or decoding already in progress may finish before the next boundary.
Successful steps do not force device synchronization for cancellation.
Parallel ranks agree before stopping; independent requests sharing a distributed
AllGather offload wave can stop that wave early only when all its requests are
cancelled, so a cancelled request cannot strand its live peers in a collective.
The step scheduler handles queued requests and cancellations between steps.
MAGI-2 also checks for cancellation before and after denoising work and
before decoding, in both request and step execution. This lets a cancellation
during the last denoising step skip both video and audio decoding. A decoder
already in progress may finish. Other pipelines may still drain their current
request batch.
The job is then re-read so a completed save is not orphaned.

### Synchronous Response

`POST /v1/videos/sync` blocks until generation finishes and returns raw video
bytes. It is useful for benchmarks and simple scripts that do not need job
storage or polling. Disconnecting from this endpoint cancels the generation
task and triggers a bounded engine abort for an active request. Asynchronous
jobs created with `POST /v1/videos` continue until completion or deletion.

### Storage Expiration

Set `VLLM_OMNI_SERVER_STORAGE__FILE_TTL` to enable expiration of locally stored
videos. `VLLM_OMNI_SERVER_STORAGE__TTL_SWEEP_INTERVAL` controls how often expired
files are swept (default: 300 seconds).

When a sweep successfully deletes a video file, it also removes the matching
job record. The job then disappears from `GET /v1/videos`, and both its metadata
and content endpoints return 404. A record may remain visible between its
`expires_at` timestamp and the next sweep. If file deletion fails, its metadata
is retained and deletion is retried on a later sweep.

## Examples

### Image-to-Video

```bash
curl -s http://localhost:8091/v1/videos \
  -F "prompt=animate this image with subtle camera movement" \
  -F "input_reference=@input.png" \
  -F "width=1280" \
  -F "height=720" \
  -F "num_frames=80" \
  -F "fps=16"
```

### Video-to-Video

For models that support video conditioning, upload the reference video with
`input_reference`:

```bash
curl -s http://localhost:8091/v1/videos \
  -F "prompt=continue this motion with consistent subjects and lighting" \
  -F "input_reference=@input.mp4;type=video/mp4" \
  -F "width=1280" \
  -F "height=720" \
  -F "num_frames=80" \
  -F "fps=16"
```

You can also pass a JSON-safe video URL or `data:video/...;base64,...` payload
through `video_reference`. Do not send `video_reference` together with
`input_reference` or `image_reference`.

```bash
curl -s http://localhost:8091/v1/videos \
  -F "prompt=continue this motion with consistent subjects and lighting" \
  -F 'video_reference={"video_url":"https://example.com/input.mp4"}' \
  -F "width=1280" \
  -F "height=720" \
  -F "num_frames=80" \
  -F "fps=16"
```

JSON references currently support `image_url`/`video_url`; `file_id` references
are not implemented yet. Models may expose additional V2V controls through
`extra_params`. For example, Cosmos3 supports
`condition_frame_indexes_vision` and `condition_video_keep` to select which
decoded reference frames are used as clean conditioning. Cosmos3 transfer mode
also accepts `edge`, `blur`, `depth`, `seg`, or `wsm` control hints. Each hint
may specify its own `control_path` and `control_weight`. Request-level transfer
options include
`control_guidance`, `control_guidance_interval`,
`emphasize_control_in_prompt`, `num_video_frames_per_chunk`,
`num_conditional_frames`, `show_control_condition`, and `show_input`. Transfer
uses its transfer-specific system prompt and, by default, appends a
control-adherence directive to the positive prompt. It adds duration/FPS and
resolution metadata to both CFG branches but does not add a negative prompt
automatically. The Cosmos3 recipe includes an optional reference negative
prompt and shows how to pass it. Set `emphasize_control_in_prompt`,
`use_duration_template`, or `use_resolution_template` to `false` to disable the
corresponding addition. `negative_metadata_mode` accepts `same`, `inverse`, or
`none` and defaults to `same` for transfer. See the Cosmos3 recipe for complete
examples.

Set `extra_params.video_encoder_backend` to `"ffmpeg"` to encode non-streaming
VAE output with the `ffmpeg` executable instead of PyAV. The default is
`"pyav"`; streaming responses continue to use PyAV fragmented MP4. The ffmpeg
backend uses MPEG-4 Part 2 (`mpeg4`) by default rather than PyAV's H.264, so
clients must support that codec. The server rejects combining this backend
with `preencode_mp4=true`, including when that flag comes from deployment
sampling defaults, with HTTP 400 before generation. Set
`extra_params.preencode_mp4` to `false` to override that default when selecting
ffmpeg.

A client that cannot place the control on the server filesystem can upload one
control with `control_reference` and identify it with `control_type`. The API
streams the upload to request-scoped storage, supplies its path to the model,
and removes it after synchronous or asynchronous generation completes. Other
options for the selected control can remain in `extra_params`; do not also set
`control` or `control_path` there. Uploads larger than 512 MiB are rejected.

```bash
curl -s http://localhost:8091/v1/videos/sync \
  -F "prompt=Preserve the scene while following the world-state control" \
  -F "input_reference=@input.mp4;type=video/mp4" \
  -F "control_reference=@wsm.mp4;type=video/mp4" \
  -F "control_type=wsm" \
  -F 'extra_params={"wsm":{"control_weight":1.0}}' \
  -o output.mp4
```

HTTP redirects for `image_reference.image_url` follow vLLM's
`VLLM_MEDIA_URL_ALLOW_REDIRECTS` setting. Before starting the server, set it to
`1` (the default) to allow redirects or `0` to reject them. Each remote media
URL must resolve to a public IP address, including every redirect target.
Downloads connect directly to a checked address. Redirect cookies stay within
the origin that set them. For private media, use an upload where supported or a
data URL.

Remote and base64 data-URL references are bounded before decoding. Images and
videos use vLLM's `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB` limit (256 MiB by default),
while audio uses `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` (25 MiB by default). Set
these environment variables before starting the server to change the limits. A
non-positive general media limit disables that ceiling. When enabled, the
general ceiling can further lower the audio limit. An audio limit of zero or
less rejects non-empty HTTP and data URL audio references.
HTTP responses are read incrementally and rejected when they exceed the
applicable limit, including responses without `Content-Length`. The same
limits apply to the URL fields in `image_reference`, `video_reference`, and
`audio_reference`. Each remote download also has a 60-second total time limit.
Responses with non-identity `Content-Encoding` are rejected before decoding.

### MiniMax H3 Samplers

Set `"sampler"` in `extra_params` to select the sampler. Supported values are
`euler` (default), `res_multistep`, `heun`, and `dpmpp_2m`. Both request and
step execution support them, and compatible requests share packed model
evaluations, including Heun's correction stage. An N-step schedule ending at zero
uses `2N - 1` model evaluations with Heun. Fixed distilled schedules remain
Euler-only. Disable cache acceleration, including `quality=high`, when using Heun.

### MiniMax H3 control and inpainting

MiniMax H3 accepts preprocessed control videos when the server is started with
`--controlnet-model-path /absolute/path/to/control.safetensors`. The control
branch binds to the server's one DiT: an FL2VA server (`--task-type fl2va`)
takes control on T2VA requests, and a Ref2VA server (`--task-type ref2va`, or
the FastH3 Omni checkpoint) takes it on Ref2VA requests with references. A
combined server serves no control.
A control request may include `input_reference`/`input_references` or other
reference inputs only when `extra_params.task` is `ref2va`; keyframes,
latent-mask editing and continuation are rejected with control.
Use the original MiniMax H3 Fun ControlNet Union checkpoint. The checkpoint
is loaded at startup; requests cannot select or download weights.

Both `POST /v1/videos` and `POST /v1/videos/sync` accept these multipart fields:

| Field | Meaning |
| --- | --- |
| `control_type` | `canny`, `depth`, `hed`, `mlsd`, `pose`, or `inpaint` |
| `control_reference` | Prepared hint video; required for every type except `inpaint` |
| `source_reference` | Optional source video for inpainting; requires `mask_reference` |
| `mask_reference` | Static mask image or temporal mask video; required for `inpaint` |
| `extra_params.<control_type>.control_context_scale` | Finite, non-negative strength, default `1.0`; `0` bypasses conditioning |

Generated-audio quality validation is incomplete: Turbo control samples and
a Base inpainting sample were very quiet despite valid audio streams. See
the [H3 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3.md#validation-status) for
the tested configuration and current limitations.

The hint type describes supplied pixels. Selecting `pose` does not detect
poses, and selecting `canny` does not extract edges. Clients and ComfyUI
preprocessing workflows prepare those videos before uploading them.

```bash
curl -s http://localhost:8091/v1/videos/sync \
  -F "prompt=A person walking through a garden" \
  -F "aspect_ratio=16:9" \
  -F "control_type=canny" \
  -F "control_reference=@canny.mp4;type=video/mp4" \
  -F 'extra_params={"canny":{"control_context_scale":1.0}}' \
  -o controlled.mp4
```

For inpainting, upload the source and mask using their explicit roles:

```bash
curl -s http://localhost:8091/v1/videos/sync \
  -F "prompt=A red jacket on the person" \
  -F "aspect_ratio=16:9" \
  -F "control_type=inpaint" \
  -F "source_reference=@source.mp4;type=video/mp4" \
  -F "mask_reference=@mask.png;type=image/png" \
  -F 'extra_params={"inpaint":{"control_context_scale":1.0}}' \
  -o inpainted.mp4
```

White mask values (`1`) mean regenerate; black (`0`) means preserve through
conditioning. Masks are thresholded at `> 0.5`. Static masks broadcast across
frames; prefer PNG for static masks and lossless FFV1/MKV for temporal masks.
Inpainting is learned conditioning and does not guarantee pixel-exact
compositing outside the mask. A mask without a source is permitted and uses
zero source pixels. Missing control pixels use zero hint channels. To combine
an edge/pose/etc. hint with inpainting, select that hint's `control_type` and
upload all three roles.

Output uses H3's 24 FPS and `17k+5` frame grid. Media is aligned to the requested
output canvas and time grid; extra frames are truncated and short inputs hold
their final frame. Frames are resized on the CPU before the sampled clip is
retained or transferred to the accelerator, so retained pixel storage scales
with the requested canvas rather than the uploaded resolution. Masks follow
the same geometry as the source. Control
videos' audio streams are not conditioning inputs; generated H3 audio is
returned with the video.

These fields are separate from `input_reference`, `input_references`,
`image_reference`, `video_reference`, and `audio_reference`. Combining those
reference/keyframe inputs with control is currently rejected. In particular,
do not send an inpainting source via `video_reference`: that role selects
Ref2VA rather than inpainting.

Each uploaded role has a 512 MiB limit. Empty, oversized, undecodable inputs
and invalid upload-role/control-namespace combinations return HTTP 400 before
a job is queued. Pipeline-level validation may instead fail a queued job. Media
validation inspects a bounded prefix; decoder errors later in a stream may
still fail the generation job. The server owns
the temporary upload paths and releases them on completion, failure, or
cancellation. Send files, not server-local paths or tensors in `extra_params`.
Only the selected control namespace may appear in the request. Models without
H3 inpainting support continue to reject source and mask uploads.

CTRL-02 can transport these fields through the existing Generate Video node;
media must remain multipart files, separate from JSON scalar parameters.
IMAGE batches from pose preprocessors can use ComfyUI's built-in video
adapters at 24 FPS. Control and source are distinct roles even when they
originate from the same clip; detector selection belongs to the client
workflow.

### MiniMax H3 Latent-Mask Editing

MiniMax H3 accepts request-scoped source media and video/audio noise masks.
At least one mask is required. A nontrivial `video_noise_mask` requires
`source_video`, while a nontrivial `audio_noise_mask` requires either
`source_audio` or a `source_video` with an audio stream. Mask values are in
`[0, 1]`: `0` preserves the source, `1` regenerates it, and fractional values
blend the two behaviors. Exact all-one masks are no-ops and do not require a
source. Source uploads without a mask are rejected. Masks may be a JSON scalar,
an array matching the H3 latent/token grid, or (video only) a frame-space
array that the server resizes to the latent grid.

For an aligned output of `F` frames at `W x H`, the video latent grid is
`[Tv, H/16, W/16]`, where `Tv = 2 + 5 * ((F - 5) / 17)`. The video mask may be
a scalar, a flat token vector, `[Tv, H/32, W/32]`, the full latent grid, a
spatial `[h, w]` mask applied to every frame, or a frame-space `[T, h, w]` mask
with one slice per 24 fps output frame. A shape that matches the token or full
latent grid is always read as that grid. Frame-space masks are area-resized to
`[H/16, W/16]`; along time, a mask shorter than `F` is padded with its last
slice (as the source video is) and a longer one is truncated, then each latent
takes the maximum over the frames the causal video VAE folds into it, so any
regenerated frame regenerates its latent. Because the 8 MiB limit below applies
to the JSON file, clients should area-downsample frame-space masks by 16
spatially before upload. For
the model input, timestep, and velocity, a full-grid mask is max-pooled over
each 2x2 spatial token and fractional values are rounded upward to 1/256
levels. The final x0 restore uses the original, unquantized mask, so full-grid
masks retain cell-level preservation inside a model token. The audio length is
`Ta = round(F * 40 / 24)`, and its mask may be a scalar, `[Ta]`, `[2, Ta]`, or
a flat `2 * Ta` vector. If source audio is short, its missing latent tail is
forced to mask value `1` so H3 generates that portion. Each mask must be sent
as a UTF-8 JSON file part and is limited to 8 MiB. A file may contain either a
JSON scalar or an array.

```bash
curl -s http://localhost:8091/v1/videos/sync \
  -F "prompt=Partially restyle the complete clip and soundtrack" \
  -F 'extra_params={"task":"t2va","duration":4.0,"aspect_ratio":"16:9"}' \
  -F "source_video=@source.mp4;type=video/mp4" \
  -F "source_audio=@source.wav;type=audio/wav" \
  -F "video_noise_mask=@video-mask.json;type=application/json" \
  -F "audio_noise_mask=@audio-mask.json;type=application/json" \
  -o edited.mp4
```

For example, each mask file in the request above may contain the JSON scalar
`0.5`.

The server streams source files to temporary request-scoped storage and removes
them after synchronous or asynchronous generation finishes. Models that do not
declare latent-mask editing support reject these fields.

### MAGI-2 generation

MAGI-2 defaults to 720p, 16:9, 25 fps and 10 seconds. Set `fps` to
`12.5` or `25` and select `540p` or `720p` independently in `extra_params`.
Alternatively, specify `size` using one of the
[native dimensions](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-B300.md#output-sizes-and-timing).
For example, `size=896x512` selects 540p at 16:9. The same options apply
to text, first-frame and mixed-reference requests.

Prepare [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) and its encoders
using the [checkpoint instructions](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-B300.md#prepare-the-checkpoint).
Start the [MAGI-2 server on eight B300s](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-B300.md#online-serving).
In Bash with `curl` and `jq`, define this helper once for generation and
editing. It submits `POST /v1/videos`, polls `GET /v1/videos/{id}` and
downloads `GET /v1/videos/{id}/content` only when the job completes.
On failure it prints the server response and returns a nonzero status.

```bash
url=http://127.0.0.1:8000/v1/videos
magi2_video() {
  local output=$1 job id
  shift
  job=$(curl -sS "$url" "$@") || return 1
  id=$(jq -er '.id' <<< "$job") || { printf '%s\n' "$job" >&2; return 1; }
  printf 'Job %s\n' "$id" >&2
  while true; do
    job=$(curl -sS "$url/$id") || return 1
    case $(jq -r '.status' <<< "$job") in
      queued|in_progress) sleep 3 ;;
      completed) curl -fsS "$url/$id/content" -o "$output"; return ;;
      *) printf '%s\n' "$job" >&2; return 1 ;;
    esac
  done
}

magi2_video heron.mp4 \
  -F 'prompt=A heron takes flight. Water ripples and reeds rustle.' \
  -F 'seconds=10' -F 'fps=12.5' -F 'seed=42' \
  -F 'extra_params={"resolution":"540p","aspect_ratio":"16:9"}'
```

This request returns 125 frames and 44.1 kHz stereo audio. At 25 fps, the
same duration gives 249 decoded frames plus one copy of the last frame.
At 12.5 fps, the model omits the extra copy.

### MAGI-2 local editing (experimental)

Use the [`magi2_video` helper](#magi-2-generation) with a single request
replica. Describe the **desired scene** in a MAGI-2 caption. The example
below asks the model to redraw the upper right of a four-second clip and keeps
the source soundtrack. The model can redraw unrelated details inside the mask
or ignore the requested object. This uses the base checkpoint and no ControlNet.

```bash
python - <<'PY'
import json
from pathlib import Path

mask = [[int(1 <= y < 26 and 49 <= x < 79) for x in range(80)] for y in range(45)]
Path("sky.json").write_text(json.dumps(mask))
Path("keep-audio.json").write_text("0")
PY
magi2_video edited.mp4 \
  --form-string "prompt=$(cat caption.json)" \
  -F 'seconds=4' -F 'size=1280x720' -F 'seed=42' \
  -F 'extra_params={"edit_feather_px":16}' \
  -F 'source_video=@source.mp4;type=video/mp4' \
  -F 'video_noise_mask=@sky.json;type=application/json' \
  -F 'audio_noise_mask=@keep-audio.json;type=application/json'
```

Upload at least one JSON mask (up to 8 MiB per file). Zero protects the source,
one generates from noise, and fractions allow partial denoising. A missing mask
or an all-one mask leaves that stream on the usual generation path.

- Video preservation requires `source_video` and cannot be combined with a
  locked first frame. The server samples at the requested frame rate, scales
  to cover the chosen canvas, center-crops and pads short videos with the
  last frame. Draw masks relative to this canvas. A scalar applies
  everywhere, `[h,w]` repeats over
  time, and `[F,h,w]` specifies a mask per frame. Extra slices are trimmed and
  the last slice repeats when short. Masks are area-resized to the latent grid.
- A mask matching `[T,H/16,W/16]` takes precedence over frame-space interpretation.
  Flat vectors of exactly this many values use time, row, column order.
  `T = max(1, 1 + ceil((fps * seconds - 1 - tail) / 4))`, where `tail` is
  one at 25 fps and zero at 12.5 fps. Frame zero occupies the first latent.
  Each following latent takes the maximum over four frames. At 25 fps, the
  repeated final frame shares the last latent. The four-second example returns
  102 frames with a `[26,45,80]` grid. At 12.5 fps it would return 53 frames
  with a `[14,45,80]` grid.
- Audio preservation uses `source_audio` if supplied, else the video soundtrack.
  Use a scalar or a length-`ceil((F / fps) * 44100 / 1024)` vector for the actual
  output frame count `F` (176 rows here). Each row controls both channels.
  Hops entirely beyond the source are generated.
- After decoding, zero-valued pixels and samples are copied back from the
  aligned source. The guarantee applies before any lossy video or audio encoding.
- Optional `edit_feather_px` blends the generated RGB with the source just
  inside the mask. It defaults to zero. Leave room between the object and the
  edge of the mask when using this option. It does not affect protected pixels,
  denoising, or audio.

#### Magnify a small subject for editing

Set `extra_params.edit_region` to `[left, top, width, height]` in integer pixels
of the final canvas. Supply both `source_video` and `video_noise_mask`. The model
processes the same rectangle throughout the clip in the closest native aspect
ratio for the requested resolution, with edge padding as needed. After decoding,
the pipeline scales the result back into the rectangle. The returned video
keeps the requested canvas and frame rate. This option uses OpenCV for resizing.

Draw the mask **relative to the rectangle**. A scalar `1` redraws the rectangle
and keeps everything outside it. Describe what is visible in this closer view.
In the following example the 416 × 560 rectangle is processed at 832 × 1120.

```bash
magi2_video detail.mp4 \
  --form-string "prompt=$(cat detail-caption.json)" \
  -F 'seconds=4' -F 'size=1280x720' -F 'seed=42' \
  -F 'extra_params={"edit_region":[384,64,416,560],"edit_feather_px":4}' \
  -F 'source_video=@source.mp4;type=video/mp4' \
  -F 'video_noise_mask=@detail.json;type=application/json' \
  -F 'audio_noise_mask=@keep-audio.json;type=application/json'
```

For precise edges, the same mask file can instead contain a JSON object
with `noise` and `alpha` arrays, for example
`{"noise":[[1,1],[1,1]],"alpha":[[0,0.5],[1,0]]}`. The usual noise mask
controls denoising. An independent `alpha` in `[0,1]` controls the fraction of
decoded RGB to keep, before optional feathering. It accepts a static `[h,w]`
or moving `[frames,h,w]` array and uses nearest-neighbor scaling. Use a wider
noise mask for context and a tighter alpha following the subject. Zero noise
always protects the source, even where alpha is positive. Provide the masks
yourself, including any motion tracking. The server does not infer outlines.

### MiniMax H3 Regenerate

A server started with the
[Open-H3-Regenerate-2K](gh-file:recipes/Efficient-Large-Model/Open-H3-Regenerate-2K-H200.md)
release re-renders a 768P H3 draft at a higher resolution. Send the draft as
`source_video` with `extra_params` `{"regenerate": true}` and no noise masks;
`width`, `height` and the frame count describe the draft canvas, and
`latent_upscale` the output size (2560x1440 by default):

```bash
curl -s http://localhost:8091/v1/videos/sync \
  -F "prompt=The prompt the draft was generated from" \
  -F "width=1344" -F "height=768" -F "aspect_ratio=16:9" -F "num_frames=124" -F "fps=24" \
  -F 'extra_params={"task":"t2va","regenerate":true}' \
  -F "source_video=@draft.mp4;type=video/mp4" \
  -o regenerated.mp4
```

The output is refined at the upscaled size, so `latent_upscale` must land on
the 32-pixel grid (`align` 32, the default). A regenerated video is not cached
for `continue_from`: continue the draft, then regenerate the result.

### MiniMax H3 Timeline Guides

MiniMax H3 accepts ordered timeline guides: a still image or a clip, optionally
plus audio, anchored at an explicit pixel frame of the generated video. Guides
are clean conditions packed ahead of any references; they never enter the Qwen
reference presentation or change `<Picture N>` labels. Send the manifest as the
`timeline_guides` JSON form field and the media as repeated `guide_files`
uploads:

```bash
curl -s http://localhost:8091/v1/videos/sync \
  -F 'prompt=A bird flies across the lake and lands beside the reeds.' \
  -F 'width=1344' -F 'height=768' -F 'num_frames=124' -F 'fps=24' \
  -F 'num_inference_steps=50' -F 'seed=1101' -F 'quality=lossless' \
  -F 'extra_params={"task":"t2va","aspect_ratio":"16:9"}' \
  -F 'timeline_guides=[{"frame_index":36,"image":{"upload_index":0}},{"frame_index":-22,"video":{"upload_index":1},"audio":{"upload_index":2}}]' \
  -F 'guide_files=@middle.png;type=image/png' \
  -F 'guide_files=@tail.mp4;type=video/mp4' \
  -F 'guide_files=@tail.flac;type=audio/flac' \
  -o guided.mp4
```

- Each entry has a JSON integer `frame_index` and at least one of `image`,
  `video`, or `audio`, each `{"upload_index": N}`. `image` and `video` cannot be
  combined. An upload may be reused by several entries but only for one
  modality; every upload must be referenced. At most 8 entries and 16 uploads.
- Images use JPEG/PNG/WEBP (30 MiB), clips MP4/MOV (50 MiB), and audio
  WAV/MP3/FLAC (15 MiB). A clip's soundtrack is never used; upload audio
  explicitly.
- Let `N` be the aligned output frame count. A negative `frame_index` resolves
  to `N + frame_index`. Clips are decoded at 24 FPS, center-cropped to the
  output canvas and shortened to `5 + 17k` frames (1-4 frames keep the first
  frame); the result must fit in `[start, N)`. Audio starts at the same frame
  and is cropped to the remaining timeline.
- Guided requests need `quality=lossless` and the media encoder in the
  diffusion stage. They run on base H3 weights, on the FastH3 Omni checkpoint
  (Ref2VA, on its pinned eight-step schedule), and with LoRA adapters active,
  including Turbo and other few-step adapters on their own schedule. Cache
  acceleration, FastH3 Preview/V2, continuation, latent refine/upscale, latent-mask
  editing, and `audio_mode=lock_source` are rejected. With first/last frames, the FL2VA
  keyframes are packed as image guides; with references, references are scaled
  down to the output area.

Guide uploads use the same request-scoped temporary storage and cleanup as
latent-mask editing sources. Models that do not declare timeline-guide support
reject these fields.

### MiniMax H3 Continuation Across Requests

A MiniMax H3 job can continue a previous job's clip so picture and sound carry
across the cut. Set `continue_from` to that job's id. The server keeps each
finished H3 job's denoised video and audio latents, keyed by its job id, in the
DiT worker, and samples the new request as a window whose first
`continue_overlap_frames` frames repeat the end of the previous clip. Those
frames are hidden: they are guided by the cached latents (no decode and
re-encode, the same guides as in-request
[latent-tail continuation](gh-file:recipes/MiniMaxAI/MiniMax-H3.md#latent-tail-continuation-with-global-temporal-positions-ab))
and trimmed after decoding. By default the window sits on the chain's global
AV timeline; `continuation_clock` below can start it at zero instead.

Everything else in the request describes only the clip it returns, exactly as
without `continue_from`:

- Task inference, references, `<Picture N>` labels, LoRA, sampling, quality,
  `num_outputs_per_prompt`, `preencode_mp4`, latent upscale, long-video
  windows and step execution work unchanged. `latent_refine` is rejected with
  `continue_from`, because the refine pass would re-denoise the window without
  the hidden tail.
- Continuations run on the base canvas: a job is cached as the latents it
  decodes (after `latent_refine`), or, when it was upscaled, as its latents
  before the upscale. A T2VA continuation that sets neither a size nor an
  `aspect_ratio` keeps the source canvas; an explicit size or aspect ratio
  must match it, and a lone `height` or `width` is rejected. Timeline guides
  on a T2VA continuation need that explicit size or aspect ratio unless the
  source has the default 16:9 canvas (1344x768), since guide frames are
  encoded before the source canvas is known.
- Timeline guide `frame_index`, FL2VA `frame_indices`, latent-edit masks and
  source media, and `audio_mode=lock_source` driving audio refer to the returned
  clip: frame 0 is its first new frame, and negative indices count from its end.

```bash
first=$(curl -s http://localhost:8091/v1/videos \
  -F 'prompt=A lighthouse keeper climbs the stairs at dusk.' \
  -F 'input_reference=@keeper.png;type=image/png' -F 'num_frames=124' | jq -r .id)
# ...poll until completed...
second=$(curl -s http://localhost:8091/v1/videos \
  -F 'prompt=At the top, the keeper lights the lamp and the beam sweeps the sea.' \
  -F 'num_frames=124' \
  -F "extra_params={\"continue_from\":\"$first\"}" | jq -r .id)
```

- The tail rides as a frame-0 timeline guide. The FL2VA checkpoint (T2VA and
  FL2VA requests) follows it closely; the Ref2VA checkpoint follows it far more
  loosely, so a Ref2VA continuation can start with a visible cut. Prefer T2VA
  or FL2VA continuations, which need the FL2VA partition (or a combined
  service).
- `continuation_pin` (default `none`) also holds the hidden overlap rows of the
  sampled window to the cached tail: at every denoising step their x0
  prediction is replaced by the cached latents. `video` holds the video rows and
  leaves the overlap audio to the guide; `all` holds the audio rows too, except
  a last overlap audio latent that runs past the overlap's final frame, which
  the window regenerates. It requires `continue_from`, `continue_into` or
  `long_video_mode=continuation`, cannot be combined with latent-mask editing
  or `--kv-isolate`, and `all` cannot be combined with `audio_mode=lock_source`.
- `continue_return_overlap: true` returns the hidden overlap instead of
  trimming it: the clip starts with the `continue_overlap_frames` frames that
  repeat the end of the previous clip, with their audio (`124` requests return
  141 frames), so a client can cut from one clip to the next inside the
  overlap. Those frames are decoded from the cached tail latents as part of
  this clip, not copied from the previous clip. The cached latents do not
  change, and frame-addressed inputs still count from the first new frame. It
  requires `continue_from`; with long-video windows it returns the overlap in
  front of the first window. The second request above, with the video overlap
  held and returned (141 frames):

  ```bash
  curl -s http://localhost:8091/v1/videos \
    -F 'prompt=At the top, the keeper lights the lamp and the beam sweeps the sea.' \
    -F 'num_frames=124' \
    -F "extra_params={\"continue_from\":\"$first\",\"continuation_pin\":\"video\",\"continue_return_overlap\":true}"
  ```

- `continue_into` regenerates one clip of a chain in place. Repeat the replaced
  clip's request (its `continue_from`, or none for a chain's first clip, its
  length and `continue_overlap_frames`) with `continue_into` set to the id of
  the job that continued it. The last `continue_overlap_frames` frames of the
  sampled window then reproduce that job's hidden overlap: its cached latents
  ride as a second AV timeline guide at that frame, the window's video rows
  there are held to them at every step as with `continuation_pin` (the audio
  rows too with `continuation_pin=all`), and the clip ends with exactly those
  latents, so the next job can be continued from the new clip unchanged. The
  returned clip keeps those last frames. The next job must be a completed job
  of this server on the same canvas, continued with the same
  `continue_overlap_frames`, that starts where the window's last overlap starts
  on the chain's timeline. FL2VA keyframes and timeline guides must end before
  those last frames: a last-frame keyframe (`frame_indices` `[-1]` or
  `[0, -1]`, the default for two images) or a guide whose frames or audio reach
  them is refused.
  The window minus the overlap must be a multiple of 3 frames and longer than
  any hidden overlap, so that new frames separate the two overlaps (with the
  default overlap and 4 to 15 seconds: a first clip of 124, 175, 226, 277 or
  328 frames, or a `continue_from` clip of 102, 153, 204, 255 or 306 frames). It
  samples one window in request execution and cannot be combined with
  `long_video_mode=continuation`, step execution, control, `keep_steps`,
  `latent_refine`, regenerate, latent-mask editing, `audio_mode=lock_source` or
  `--kv-isolate`. Its tail guide has the sampling limits of a timeline guide:
  it needs `quality=lossless` and base H3 weights or FastH3 Omni, and cache
  acceleration and an active LoRA under startup-merge refuse it. Latent upscale
  is accepted; as with `continue_from`, the clip is cached before the upscale.
  With `continue_return_overlap`, the clip also starts with its hidden overlap,
  so it returns both overlaps. Holding both ends does not make the new frames
  continuous with the held tail: a clip regenerated with another prompt, or
  with some few-step adapters even with the same prompt, can change abruptly
  where the held tail starts. Once the second request above has completed, the
  request below regenerates the first clip with another seed, and the second
  clip stays a valid continuation of the new one. The second clip itself cannot
  be regenerated: its window minus the overlap is 119 frames, so request
  `num_frames=102` for a clip you may regenerate.

  ```bash
  curl -s http://localhost:8091/v1/videos \
    -F 'prompt=A lighthouse keeper climbs the stairs at dusk.' \
    -F 'input_reference=@keeper.png;type=image/png' -F 'num_frames=124' \
    -F 'seed=7' -F 'quality=lossless' \
    -F "extra_params={\"continue_into\":\"$second\"}"
  ```

- `continuation_clock` (default `global`) sets where the window sits on the AV
  timeline. `global` places it at its frame on the chain's timeline (a temporal
  RoPE offset of `start * 5 / 3`, where `start` is the window's first frame on
  that timeline, hidden overlap included); `window` starts the request's media
  positions at zero, as for a standalone clip, while the hidden overlap, its
  guide and the cached chain timeline stay the same. The offset moves the
  target, every audio row, video references, latent guides and frame-indexed
  guides together, so the two clocks differ only in the RoPE distance between
  those rows and the text and static image references. `POST /v1/videos` and
  `POST /v1/videos/sync` refuse any other value with 400. `window` cannot be
  combined with `long_video_mode=continuation`, the Ref2VA default with
  `long_video=true`: `POST /v1/videos/sync` returns 400 for it, and a
  `POST /v1/videos` job fails with error code 400. A request without
  `continue_from` already starts at time zero, so there the two clocks give
  the same positions.
- The returned length is the requested length rounded to whole 17-frame groups
  (`124` requests return 119 frames), because the hidden overlap occupies the
  first `17n+5` frames of the sampled window.
- `continue_overlap_frames` defaults to `22`, must be on the `17n+5` grid and no
  longer than the source clip. Use the source clip's canvas; a different `size`
  is rejected, since latents cannot change size.
- The source must be a completed job of this server. `/v1/videos/sync` can
  continue such a job, but its own output is neither addressable nor cached.
  With `num_outputs_per_prompt > 1`, the first output is the one a later
  request continues. A chain may span up to 300 seconds of global timeline.
- Latents live in each DiT worker process, in an LRU of 16 clips; serve with
  `--additional-config '{"latent_cache_clips": N}'` to change it (`0` disables
  it). They are lost on restart and not shared across data-parallel replicas.
  A missing or evicted source returns 400; regenerate it or start a new chain.
- To keep sources across evictions and restarts, set an absolute
  `latent_cache_dir` in `--additional-config`. Rank 0 writes each cached clip to
  `<dir>/<job id>.pt`, and every DiT rank reloads a clip it no longer holds
  from there. While a `POST /v1/videos` job runs, the API server keeps
  `<dir>/<job id>.pending`, and a completed job is marked with
  `<dir>/<job id>.done` instead. Rank 0 keeps a `.pt` only while one of the two
  exists, so a job that fails, is cancelled or is deleted leaves no `.pt`, even
  when rank 0 finishes writing it later. `DELETE` removes the `.pt` and its
  marker; if a file cannot be removed it returns 500, and repeating the
  `DELETE` finishes the removal. If storage expiration cannot remove them,
  the job stays `failed` until a `DELETE` does. For an id the server no
  longer holds, such as one from before a restart, it removes them only when
  `<id>.done` exists and returns 404 otherwise. An id is accepted as
  `continue_from` or `continue_into` only while both files exist, before and
  after a restart. The `/v1/realtime/video` WebSocket endpoint rejects
  both, since it does not run these checks. The API server and every DiT
  rank must see the same
  directory. When storage expiration (`VLLM_OMNI_SERVER_STORAGE__FILE_TTL`)
  deletes a video, both files go with it. The server refuses to start with
  `latent_cache_dir` under rank-local data parallelism
  (`data_parallel_size > 1` with `hsdp_data_parallel` or an allgather
  layerwise offload), where each DP rank runs its own request.
- The API server bounds `latent_cache_dir` with three `--additional-config`
  keys, in seconds:
    - `latent_cache_ttl` (default `86400`): a completed clip is removed this
      long after its last use, which is its completion or the last request that
      named it as `continue_from` or `continue_into` (accepting such a request
      touches `<id>.done`; a request the API server refuses because one of
      its ids is unknown, expired or not completed, or because its
      `continuation_clock` is not `global` or `window`, touches neither). An
      expired id is refused as `continue_from` or
      `continue_into` with 400 (`... is unknown, expired or has not
      completed.`) from its deadline on; the video itself stays until `DELETE`
      or storage expiration. `0` or `null` keeps completed clips until they
      are deleted.
    - `latent_cache_sweep_interval` (default `300`): how often the API server
      removes expired clips and orphans. It also sweeps once at startup.
    - `latent_cache_orphan_age` (default `3600`): a `.pending`, a `.pt` without
      `.done`, a `.done` without `.pt` or a temporary `.<id>.pt.<pid>.tmp` older
      than this is removed, such as the files of a job whose server was killed.
      Set it above the longest job, since another API server may share the
      directory. The files of a `POST /v1/videos` job this server holds as
      queued or in progress, and the clips such a job names as `continue_from`
      or `continue_into`, are never removed.

  A sweep removes a clip's files in the order `DELETE` uses, so a file it
  cannot remove is retried by the next sweep. The server refuses to start when
  a key is not a positive number of seconds (`latent_cache_ttl` also takes `0`
  or `null`).

### MiniMax H3 Early-Only Video Conditioning (`keep_steps`)

MiniMax H3 Ref2VA requests can drop the video reference after the leading
denoise steps and finish from the image + text presentation. This follows the
[CodeVideoModel](https://github.com/code-video-model/CodeVideoModel)
[tech report](https://code-video-model.github.io/tech_report.pdf), whose
text → proxy video → high-fidelity video pipeline introduced the mechanism and
the `keep_steps` parameter; this port applies it to H3's packed layouts inside
vLLM-Omni. The reference video's rows dominate the packed sequence, but its
structural influence — layout and motion timing — is absorbed early in the
schedule, so later steps only need the remaining conditions to finish
appearance and detail. Requests opt in per call with `keep_steps` in
`extra_params`:

```bash
curl -s http://localhost:8091/v1/videos/sync \
  -F "prompt=A photorealistic scene of the tabby cat from Picture 1 walking the sunlit forest path of Picture 1. Follow Video 1 for structure: ..." \
  -F "short_edge=768" \
  -F "aspect_ratio=16:9" \
  -F "fps=24" \
  -F "num_inference_steps=20" \
  -F 'extra_params={"task":"ref2va","duration":5.17,"keep_steps":5}' \
  -F "input_references=@appearance.png;type=image/png" \
  -F "input_references=@structure.mp4;type=video/mp4" \
  -o keep_steps.mp4
```

- `keep_steps` is the number of leading steps that keep the video reference;
  it must be an integer in `[1, num_inference_steps]`. The remaining steps run
  on an image-only packed layout (the running rows transfer by index copy, so
  both layouts share the target geometry). Requests without `keep_steps` keep
  the video reference for every step — the historical behaviour, unchanged —
  and `keep_steps == num_inference_steps` also degrades to full-video
  conditioning. `keep_steps=0` is rejected: the video would never condition a
  step while the request still pays for its VAE encode and the
  full-presentation encoder pass (an interface choice for serving;
  CodeVideoModel's reference implementation permits 0). Checkpoints with a
  pinned distilled sigma schedule (including FastH3) are rejected as well.
- References are packed in their upload order: the encoder keeps the order of
  the `input_references` list across images and videos, and within one kind
  that order is what `Picture 1`/`Video 1` in the prompt refer to. The switch
  locates the image rows by kind, so the layout after the switch is the same
  image-only layout for either order.
- Measured on Atlas 800I A2 (910B3, TP4) with the image packed ahead of the
  video, a 20-step Ref2VA request with one image and one proxy video finished
  in 981.9 s instead of 1176.4 s (-16.5%)
  with an identical per-card memory profile; per-step time drops ≈24% after
  the switch.
- `keep_steps=5` is the value validated for 20-step Ref2VA with the image
  packed ahead of the video; a video-first order has not been re-validated.
  Smaller values still follow the macro timeline but can lose fine contact
  details: at `keep_steps=3` the same benchmark kept the walk → stop → sit → groom
  structure yet misplaced the tongue during the paw-lick close-up. The two
  measured points (keep_steps=3 and keep_steps=5) differ by only 4.3% in
  engine time, so there is little reason to go below 5.
- Requires task `ref2va` with image reference(s) plus exactly one silent video
  reference. Rejected with explicit client errors when combined with audio
  references (`audio_mode=lock_source` included), latent-mask editing, control
  media, `continue_from`/continuation, timeline guides, latent
  refine/upscale, `pad_seq_len`, reference-KV offload, pinned distilled sigma
  schedules, attention schedules, Cache-DiT quality profiles, the AdaLN sidecar cache, turbo/native
  LoRA, FastH3, or step execution. Deployments that split the encoder into
  its own stage reject `keep_steps` requests that would switch at intake
  (HTTP 400) until the second encoder pass is wired there; the
  `keep_steps == num_inference_steps` no-op passes through unchanged. Intake
  judges by the requested (or default) step count, so on checkpoints with a
  pinned distilled schedule a value the diffusion stage would treat as a
  no-op can be conservatively rejected at intake.

### Speech-to-Video

For models that support audio-driven generation (e.g., Wan2.2-S2V), pass both
an image reference and an audio reference. The `audio_reference` field accepts a
JSON string with `audio_url` pointing to an HTTP(s) URL or base64 data URL.

```bash
curl -s http://localhost:8091/v1/videos \
  -F "prompt=A person singing" \
  -F 'image_reference={"image_url": "https://example.com/face.png"}' \
  -F 'audio_reference={"audio_url": "https://example.com/speech.mp3"}' \
  -F "width=832" \
  -F "height=480" \
  -F "num_inference_steps=40" \
  -F "guidance_scale=4.5" \
  -F "fps=16"
```

### Synchronous Generation

```bash
curl -X POST http://localhost:8091/v1/videos/sync \
  -F "prompt=A small robot walking through a neon city" \
  -F "width=854" \
  -F "height=480" \
  -F "num_frames=80" \
  -F "fps=16" \
  -o output.mp4
```

## Output Encoding

These `extra_params` control how the server turns decoded frames into MP4 bytes.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `preencode_mp4` | boolean | false | Encode the MP4 on the worker while the VAE is still decoding, instead of after the full video is materialized |
| `preencode_batch_frames` | positive integer | 17 (H3, Wan T2V/I2V); 1 (Wan S2V) | Minimum accumulated frames per worker transfer/encoding batch; used only with `preencode_mp4=true` |
| `video_codec_options` | object | null | Encoder options passed through to the H.264 encoder, such as `{"preset": "ultrafast", "threads": "0"}` |

With `preencode_mp4` enabled, each committed VAE chunk leaves the accelerator and
is encoded while later chunks are still decoding, so host transfer and CPU
encoding overlap the remaining decode instead of following it. The response is
unchanged: the same complete MP4, byte-for-byte equivalent frames.
MiniMax-H3 also starts AAC encoding of the decoded audio early, overlapping it
with video VAE decoding.

```bash
curl -X POST http://localhost:8091/v1/videos/sync \
  -F "prompt=A small robot walking through a neon city" \
  -F 'extra_params={"preencode_mp4": true, "preencode_batch_frames": 33, "video_codec_options": {"preset": "ultrafast"}}' \
  -o output.mp4
```

Set `preencode_batch_frames` in `extra_params` (or `extra_args` for offline
sampling) to tune batching. The worker accumulates complete VAE chunks until
it has at least this many frames, then transfers and encodes them together.
It always flushes the final partial batch. This is a threshold, not an exact
chunk length: a value of 1 submits every native chunk immediately, and a value
smaller than a native chunk does not split it. Larger values reduce transfers
but retain more frames on the accelerator and delay encoding. The VAE decode
window and output frame count stay unchanged. Wan S2V keeps its existing
per-clip behavior by default. Zero, negative, fractional, boolean, string, and
null values are rejected when pre-encoding is enabled.

The transfer ring applies backpressure before another D2H copy when both of
its two slots are occupied or the combined pending uint8 payload would exceed
256 MiB. This byte bound keeps large resolutions and uneven final chunks from
turning a fixed item count into unexpectedly large memory growth. A native VAE
chunk larger than 256 MiB is admitted only when the ring is otherwise empty,
so supported chunk shapes cannot deadlock.

`preencode_mp4` applies to the complete-MP4 response paths only. The
`/v1/realtime/video` WebSocket endpoint rejects it, because that path already
overlaps encoding through its own incremental fragmented-MP4 encoder. Wan also
rejects it together with `enable_frame_interpolation`, which needs the decoded
frames the pre-encoded path no longer materializes.

Support is per model: MiniMax-H3 and Wan 2.2 (T2V, I2V, and S2V) implement it,
and other models ignore the flag and take the full-decode path.

## Storage

Set `VLLM_OMNI_SERVER_STORAGE__PATH` to control where asynchronous video outputs are
stored:

```bash
export VLLM_OMNI_SERVER_STORAGE__PATH=/var/tmp/vllm-omni-videos
```

> `VLLM_OMNI_STORAGE_PATH` is deprecated and will be removed in a future release;
> use `VLLM_OMNI_SERVER_STORAGE__PATH` instead.

## Model-Specific Examples

For complete text-to-video, image-to-video, and model-specific video-to-video
walkthroughs, see:

- [Text-to-Video](../user_guide/examples/online_serving/text_to_video.md)
- [Image-to-Video](../user_guide/examples/online_serving/image_to_video.md)
- [Speech-to-Video](../user_guide/examples/online_serving/speech_to_video.md)
  for Wan2.2-S2V audio-driven lip-sync generation
- [Cosmos3 recipes](https://github.com/vllm-project/vllm-omni/blob/main/recipes/cosmos3/Cosmos3-Nano.md)
  for model-specific video-to-video examples and conditioning controls
