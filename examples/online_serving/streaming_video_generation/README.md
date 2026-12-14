# Streaming Video Generation

This example uses the custom WebSocket endpoint `WS /v1/realtime/video` to receive a video byte stream as chunks are produced.
It covers text-to-video, and image-conditioned models through `--image-reference`.

The Python client disables WebSocket compression because MP4 chunks are already
compressed. Recompressing them can delay delivery and return of playback credit
while saving little bandwidth. Browser clients negotiate compression separately;
this Python client setting does not change the server or browser defaults.

For browser video streaming, add `--disable-websocket-compression` to the server
command, for example `vllm serve MODEL --omni --disable-websocket-compression`.
This opts out of per-message deflate on **all WebSocket routes** served by that
process, including every frontend with `--api-server-count`; it preserves the
video codec compression. Without the flag, existing negotiation defaults apply.

## Live Avatar with a microphone

Use the [Vidu S3 checkpoint instructions](../../../recipes/GensPI/Vidu-S3-RTX-5090.md#prepare-the-checkpoint)
to prepare Avatar Mini. From the repository root, start the model and the
static page in separate terminals on the same Linux host.

```bash
vllm serve /path/to/Vidu-S3 --omni --host 127.0.0.1 --port 8000 \
  --served-model-name vidu-s3-mini --disable-websocket-compression \
  --deploy-config vllm_omni/deploy/vidu_s3_mini_realtime.yaml
```

```bash
python -m http.server 7860 --bind 127.0.0.1 \
  --directory examples/online_serving/streaming_video_generation
```

Open `http://localhost:7860/live-avatar.html` in a browser with AudioWorklet
and H.264/AAC Media Source Extensions support. For a remote host, forward
both ports over SSH. Microphone capture needs localhost or HTTPS. For HTTPS,
configure a trusted `wss://` endpoint in **Server settings**.

1. Choose a JPEG, PNG or WebP portrait up to 3 MB. Set a prompt, duration
   (10, 30 or 60 seconds) and backbone resolution preset. The server's deploy
   config selects Avatar Mini or Pro. The portrait determines the aspect ratio.
2. Wear headphones, select **Start live session** and allow microphone access.
   Speak when **Listening** appears. The microphone level and timer show input
   progress. The model receives your portrait and audio. Playback starts after
   a short buffer and may fall behind the microphone on slower deployments.
3. **Stop session** releases the microphone and cancels generation. At the
   selected duration capture ends automatically and the video finishes playing.

The page uses the existing [streaming video endpoint](../../../docs/serving/streaming_video_output_api.md#microphone-input-for-vidu-s3-avatar).
The model server and rank zero must share a Linux network namespace.

## Start The Server

Start a diffusion video model with streaming output enabled:

```bash
vllm serve BestWishYsh/Helios-Distilled \
  --omni \
  --diffusion-streaming-output \
  --port 8000
```

The `--diffusion-streaming-output` CLI flag is forwarded as `streaming_output=True` in the default diffusion stage `engine_args`, then loaded by `OmniDiffusionConfig.from_kwargs()`.

## WebSocket Protocol

| Direction | Message | Format | Description |
| --- | --- | --- | --- |
| Client to server | `session.start` | JSON text: `{"type":"session.start","model":"...","prompt":"...","format":"m4s"}` | Starts generation. `format` is optional and accepts `m4s` (default). Sampling fields such as `width`, `height`, `fps`, `num_frames`, and `extra_params` may be included. Image-conditioned models take a first frame as `image_reference`: `{"image_url":"https://..."}` or a `data:` URL. |
| Client to server | `session.interaction` | JSON text: `{"type":"session.interaction","interaction":{"event_id":"xxx","event":{"prompt":"..."},"transition_chunks":3}}` | Updates the active prompt and/or camera midway through generation. The schema at `event.multi_modal_data.camera` depends on the model. LingBot accepts structural SE3 (`mode` + `translation`/`rotation`), and Hy-Nomas accepts a named `camera_trajectory` or null. `event_id` is optional and `transition_chunks` defaults to the model setting. |
| Server to client | `video.start` | JSON text: `{"type":"video.start","request_id":"...","format":"m4s","config":{...}}` | Confirms the session and mirrors the accepted `format`. |
| Server to client | `video.chunk_metadata` | JSON text: `{"type":"video.chunk_metadata","request_id":"...","kind":"media","transport_chunk_index":0,"generation_chunk_index":0,"num_frames":9,"byte_length":1234,"started_event_ids":[],"active_event_ids":[],"completed_event_ids":[]}` | Precedes each binary frame and describes the immediately following payload. |
| Server to client | Video chunk | Binary WebSocket frame | Fragmented MP4 (`m4s`) video bytes. |
| Client to server | `session.stop` | JSON text: `{"type":"session.stop"}` | Requests cancellation of the active session. |
| Client to server | `session.playback` | JSON text: `{"type":"session.playback","position_seconds":1.25}` | Playback progress for sessions that opt into `streaming_pacing`. Position must be finite and non-negative. |
| Client to server | `session.ping` | JSON text: `{"type":"session.ping"}` | Optional keepalive; refreshes the server stall clock. |
| Server to client | `session.interaction.queued` | JSON text: `{"type":"session.interaction.queued","request_id":"...","event_id":"xxx"}` | Confirms the server queued the interaction for the active request. |
| Server to client | `session.done` | JSON text: `{"type":"session.done","request_id":"...","chunks":3,"stopped":false}` | Ends a completed or stopped session. Sessions stopped by `session.stop` also carry `stop_latency_s`: seconds from stop receipt to the done frame. |
| Server to client | `session.pong` | JSON text: `{"type":"session.pong"}` | Reply to `session.ping`. |
| Server to client | `error` | JSON text: `{"type":"error","message":"..."}` | Reports invalid input, unsupported formats, inactive requests, unsupported prompt updates, generation failures, control-message errors, or stall timeout. |

Backpressure is a request/session option. Set the canonical `streaming_pacing` object in `session.start`; omitting it or setting `enabled` to `false` keeps unpaced generation. The server requires `streaming_output=True`, step execution, `max_num_seqs=1`, and an interactive chunked pipeline. `streaming_buffer_seconds` remains a compatibility alias for existing clients.

After opting in, send `session.playback` repeatedly as the displayed video playhead advances. This message is runtime feedback, not the switch that enables pacing: `position_seconds` updates the generated-versus-played watermark, wakes a paused boundary, and is clamped to generated media. The engine admits a chunk only if generated media plus that chunk, minus reported playback, fits the window. The window must fit one complete chunk; a smaller value fails explicitly. No feedback pauses generation after filling the window. Controls, pings and cancellation still work while paused; releasing playback resumes generation. Backwards positions are ignored. A paced session blocked without consumption progress expires after `streaming_pacing.idle_timeout_s` (default 30 seconds). Pings and repeated playback positions do not reset this timeout. Budget enough lead for chunk generation, encoding and the playback-feedback round trip; a window smaller than this combined delay causes repeated underruns. Report the actual playhead rather than advancing it to hide stalls. A client's startup buffering threshold must stay below the generation window, with room for frames still held by the encoder.

For paced sessions, the engine opens an observation window when a chunk starts, sized by that chunk's actual media duration. The next chunk waits for the window deadline, playback credit, and delivery of reserved controls. The engine supplies both event arrival times and resume-boundary timestamps to workers; clients cannot assign these internal timestamps. This avoids mixing engine and worker clocks. If inference exceeds the media duration, no additional clock wait is imposed. Unpaced sessions keep their original boundary timing.

The generic runtime keeps interaction ingress ordered and reports engine-owned timestamps. Camera velocity events before the window deadline are integrated continuously onto latent control samples, including short presses mixed with targets. Events at or after the deadline remain queued for the next window. Controls deferred across a pause retain their relative intervals, shifted to the next window's start; fresh controls keep their window timestamps, shifted only when a backlog overlaps them. Events that do not fit the media window carry their remaining interval into a following window instead of collapsing press/release pairs. The wall-clock pause does not add camera travel. Consecutive pending targets coalesce, while intervening velocity events retain their intervals. A target arriving after the media deadline but before the resume boundary can affect the resumed chunk's last control sample. It supersedes older deferred controls so they cannot replay after that target.

`session.interaction.queued` confirms ingress, not application. Paced acknowledgements include an engine-clock `received_at`. Chunk metadata reports `started_event_ids`, `active_event_ids`, `completed_event_ids`, and, when non-empty, `coalesced_event_ids` for commands replaced before application. `generation_chunk_index` identifies their reporting/application chunk. Metadata does not establish when the browser displays camera movement. Direct AsyncOmni clients should pass `track_playback=True` to `submit_interaction_async` for paced sessions. Prompt updates reuse their existing revision and cache-invalidation path and report replaced pending IDs.

A pause with no new controls adds no camera travel. Explicit press/release intervals queued during a pause are preserved in media time and can replay across multiple resumed chunks. This keeps brief controls from disappearing; clients wanting to discard or shorten paused input must apply that policy before submitting it. Pending controls and replacement IDs count against the per-modality budget below.

Interactions are queued in order separately from playback feedback and aborts. The pending interaction queue is bounded to 64 messages; overflow reports an error and terminates the affected video request rather than silently dropping a control command. This does not shut down the model engine. Each worker modality retains at most 256 pending control records, including coalesced prompt IDs; overflow rejects the update before changing any modality. Interaction event IDs are limited to 128 characters and the duplicate-ID history to 4096 entries. Start a new session when that history fills.

During generation the client normally sends only `session.start` and then receives binary chunks; silence on the client socket is expected. The server closes the session with a stall error only when there is no engine progress and no `session.ping` for about 60 seconds.

Paced sessions retain at most one generation chunk until its consumer finishes encoding/sending and resumes iteration. `streaming_pacing.max_output_bytes` (default 64 MiB) limits each decoded payload and encoded fragment; an oversized chunk terminates the request. This bounds queued output, not model workspace, transient decode allocations or codec/transport copies. Final chunks retain the same delivery credit. Direct `AsyncOmni.generate` callers return credit by advancing their async iterator; abandoning it requires closing/aborting the request.

Chunk metadata includes `pacing` with `lead_seconds`, cumulative `wait_seconds` and `retained_bytes`. The lead includes the admitted chunk; camera IDs still describe generation-time application rather than browser display time. Cancellation, disconnect and idle expiry retire worker request state even if no new inference follows. Other requests keep the existing single-stream queueing behavior.

The WebSocket control reader uses a bounded response outbox so a blocked media send cannot stop playback/Stop reception. Output send timeouts also apply to the final `session.done`. This preserves metadata/binary ordering and bounds outstanding control replies.

## Install Client Dependency

```bash
pip install av websockets
# For the Gradio demo:
pip install 'vllm-omni[demo]' websockets
```

The command-line client needs only `av` and `websockets`, including when saving
video; it does not require PyTorch or a local vLLM/vLLM-Omni installation.

For the Gradio demo in this 0.34 source checkout, install `.[demo]` with the temporary Gradio wheel
using the [source dependency instructions](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/#source-development-and-demo-dependencies)
from the repository root, while retaining the `av` and `websockets` client
dependencies above. The published-package command above applies to released
versions and does not replace the source setup.

## Run The Client

```bash
python streaming_video_client.py \
  --host 127.0.0.1 \
  --port 8000 \
  --model BestWishYsh/Helios-Distilled \
  --prompt "A serene lakeside sunrise with mist over the water." \
  --width 640 \
  --height 384 \
  --fps 16 \
  --num-frames 99 \
  --guidance-scale 1.0 \
  --seed 42 \
  --output helios_stream.mp4
```

The example client sends one `session.start` message, prints each received binary video chunk with its byte size and elapsed time, and saves the received bytes to `--output` after `session.done`.
Video-only streams are converted to a regular MP4 at the session FPS. Streams
with audio retain their compressed audio/video tracks and timestamps. Saving
also runs after interruption using the received chunks. If media cannot be
decoded or remuxed, the received bytes are retained as a best-effort fallback;
such a file is not guaranteed to be playable. No file is created when no chunks
were received, and a failed save does not replace an existing output file.

Frame accounting uses one background decoder for the session, retaining the
fragmented MP4 context without repeatedly decoding earlier frames. On each chunk
line, `frames` is the server's declared `num_frames` (`unknown` if absent), while
`total_frames` is a snapshot of frames actually decoded so far. These snapshots
can lag reception due to worker scheduling, input buffering (up to a 1 KiB
read), and codec buffering; differences between snapshots are not per-chunk
frame counts or instantaneous generation FPS.
At shutdown, the client signals end-of-input and prints a final `[decode]` total
and elapsed time after draining the decoder, including any frames in the trailer.
For interrupted streams, this counts the decodable received media only; it need
not equal the sum of declared frame counts. The elapsed time includes reception
and the final drain, not just model inference.

Counting never waits for queued media to be decoded in the receive loop. Its
pending input is limited to 64 MiB; overflow or a decoder error disables counting
and reports `total_frames=unknown` with a reason in the final `[decode]` line.
Shutdown waits up to five seconds for the decoder off the event loop; a timeout
also reports an unknown total. Cancellation during this drain disables counting,
preserves the received bytes for saving, and then propagates cancellation. The
client waits for decoder and scheduled-control cleanup unless cancellation is
requested again. A native codec call cannot be forcibly interrupted by this
thread-based helper, so the worker is a daemon. These limits apply to
accounting only: the client still retains all received chunks for saving, and
final remuxing is unchanged.

Schedule midway prompt updates with `--prompt-updates`. None are sent unless you ask for them, and only pipelines that implement midway prompt updates accept them. Each entry uses `"at"` as seconds on the client clock after the server sends `video.start`:

```bash
python streaming_video_client.py \
  --prompt "A serene lakeside sunrise with mist over the water." \
  --prompt-updates '[
    {"at": 2.5, "prompt": "A sea turtle glides past the reeds"},
    {"at": 5.0, "prompt": "Sunlight breaks through the morning mist", "transition_chunks": 2}
  ]'
```

Schedule midway camera updates with `--camera-updates` when the served model
registers the camera modality (e.g., LingBot World 2).
It accepts `["camera"]["data"]["translation"/"rotation"]` in the endpoint's required SE3 format.
It also accepts `["actions"]` at the update level and converts keystrokes to the SE3 format.

```bash
python streaming_video_client.py \
  --model robbyant/lingbot-world-v2-14b-causal-fast-diffusers \
  --image-reference /path/to/first_frame.png \
  --camera-updates '[
    {"at": 1.0, "actions": ["w"]},
    {"at": 3.0, "camera": {"mode": "target", "data": {"translation": [0.0, 0.0, 1.0], "rotation": [0.0, 0.0, 0.0, 1.0]}}, "transition_chunks": 2}
  ]'
```

The Helios demo continues the default prompt into an underwater storm:

```bash
python streaming_video_client.py \
  --model BestWishYsh/Helios-Distilled \
  --prompt-updates '[
    {"at": 4,
     "prompt": "An underwater tornado appears and affects the ocean floor in a dramatic and chaotic scene. The water is murky, swirling violently, carrying debris and marine life into the vortex. The tropical fish on the scene all swim in panic, trying to avoid the powerful currents. The camera remains stationary, capturing the intensity of the underwater tornado as it disrupts the serene ocean floor. Close-up shot emphasizing the turbulent motion and destruction."},
    {"at": 11,
     "prompt": "The swirling underwater vortex now seizes a heavy, encrusted treasure chest, its lid flapping open as it is smashed onto the ocean floor. Gold coins and silver trinkets spill out, glittering briefly in the murky water before being swept instantly into the violent funnel. The heavy wooden box tumbles end over end, colliding with floating rocks and adding to the debris field. Swirling sediment and bubbles surround the spilling fortune, highlighting the chaotic power of the storm as it ravages the seabed. Close-up shot emphasizing the turbulent motion and destruction."}
  ]'
```

## Run The Gradio Demo

```bash
python gradio_demo.py \
  --host 127.0.0.1 \
  --port 7860
```

The Gradio demo requests fMP4 (`m4s`) chunks and appends them directly in the browser with a Media Source Extensions player.

### Hy-Nomas camera controls

Run this command from the repository root to start the two-GPU streaming deployment.

```bash
vllm serve tencent/Hy-Nomas-Diffusers --omni --port 8000 \
  --deploy-config vllm_omni/deploy/hy_nomas_ar.yaml
```

In the Gradio demo, select **Hy-Nomas** under **Model preset**. If the server
uses a local path or a served model name, enter that name in **Model**. The
preset starts at 640 × 384, 24 fps, 241 frames and eight sampling steps.
Each preset has its own editable model, frame count, step count, FPS and prompt updates.
Enter a prompt and start streaming. Focus the camera panel and hold an arrow
key, or hold one of its directional buttons with a pointer or touch. Left and
right pan the camera. Up and down tilt it. Releasing the last direction clears
the camera trajectory. Scheduled prompt updates for this model use zero
transition chunks.

Camera updates apply at generation chunk boundaries. A second update can
supersede an earlier command before either appears on screen. The queue
acknowledgment confirms receipt. The chunk metadata identifies the event IDs
that actually took effect and those that were coalesced.

## Model Choice

### Helios

The example uses `BestWishYsh/Helios-Distilled` model by default.

To ensure streaming-level generation speed, `pyramid_num_inference_steps_list` is suggested to be as low as `[1, 1, 1]`. Both example clients uses the following Helios-Distilled preset by default:

```json
{
  "is_enable_stage2": true,
  "pyramid_num_stages": 3,
  "pyramid_num_inference_steps_list": [1, 1, 1],
  "is_amplify_first_chunk": true
}
```

Disable it in the CLI example with `--no-helios-distilled-preset`, or override/extend it with `--extra-params`:

```bash
python streaming_video_client.py \
  --extra-params '{"pyramid_num_inference_steps_list":[2, 2, 2]}'
```

### LingBot-World 2.0

`robbyant/lingbot-world-v2-14b-causal-fast-diffusers` is image-conditioned and runs on the
AR-Diffusion engine, so it needs the stepwise deploy config and a first frame. See
[the recipe](../../../recipes/Robbyant/LingBot-World-2.0.md) for the constraints on
`width`/`height` and `num_frames`.

```bash
vllm serve robbyant/lingbot-world-v2-14b-causal-fast-diffusers \
  --omni \
  --deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml \
  --port 8000
```

```bash
python streaming_video_client.py \
  --model robbyant/lingbot-world-v2-14b-causal-fast-diffusers \
  --prompt "The camera moves slowly forward through the scene." \
  --image-reference /path/to/first_frame.png \
  --width 832 --height 480 --num-frames 33 --fps 16 --seed 42 \
  --extra-params '{"camera_action_script":[[["w"],["w"],["w"]],[["a"],[],[]],[[],[],[]]]}' \
  --output lingbot_world_v2_stream.mp4
```

`camera_action_script` is an optional request-scoped WASD script (one
three-latent-frame action list per generated chunk). Prefer mid-session
`session.interaction` camera control via `--camera-updates` when you need
live motion; the engine wire format is structural SE3 only.
