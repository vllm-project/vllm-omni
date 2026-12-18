# Realtime Audio WebSocket API

This page documents the OpenAI-compatible, turn-based `/v1/realtime` handler.
It is used on deployments without a native duplex runtime and is selected with
`duplex=0` on a duplex server. It is distinct from the vLLM-Omni full-duplex
protocol at `/v1/realtime?duplex=1` and `/v1/duplex`; see
[Full-Duplex WebSocket API](full_duplex_api.md).

The handler supports a subset of the OpenAI Realtime GA API, including streamed
audio input, manual or server VAD turns, text and audio output, and function
calling.

## Quick Start

The endpoint is currently only supported for Qwen3-Omni. To start:

Start vLLM-Omni with port `8000` bound to an address reachable from Docker:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8000 --host 0.0.0.0
```

Then start the docker compose:

```bash
cd examples/online_serving/qwen3_omni/fullduplex-livekit-frontend
VLLM_OMNI_HOST=$VLLM_OMNI_HOST docker compose up --build
```

Where `VLLM_OMNI_HOST` is a network address. If vLLM-Omni is running on
localhost, use `host.docker.internal`.

Open [http://localhost:3000](http://localhost:3000) and begin chatting.

## Protocol

Messages in both directions are JSON text frames. Audio carried inside an event
is base64-encoded raw PCM16.

| Direction | Event | Purpose |
| --------- | ----- | ------- |
| Server to client | `session.created` | Confirms that the WebSocket connection is ready |
| Client to server | `session.update` | Partially updates the session configuration |
| Client to server | `input_audio_buffer.append` | Appends base64 PCM16 audio |
| Client to server | `input_audio_buffer.commit` | Commits the pending audio as a conversation item |
| Client to server | `conversation.item.create` | Adds a text, audio, or image item to the conversation |
| Client to server | `response.create` | Starts a response from the current session and conversation state |
| Server to client | `session.updated` | Returns the effective session after an update |
| Server to client | `response.created` | Starts a response |
| Server to client | `response.output_text.delta` / `.done` | Carries text output |
| Server to client | `response.output_audio_transcript.delta` / `.done` | Carries the transcript of audio output |
| Server to client | `conversation.item.input_audio_transcription.completed` | Finalizes the transcript of committed input audio when captions are enabled |
| Server to client | `conversation.item.input_audio_transcription.delta` | Streams caption text only for a transcription-only session or generic prompted recognition |
| Server to client | `conversation.item.input_audio_transcription.failed` | Reports a failed input audio transcription |
| Server to client | `response.output_audio.delta` | Carries incremental PCM16 response audio |
| Server to client | `response.output_audio.done` | Marks the end of response audio |
| Server to client | `response.done` | Completes the response and reports its status and usage |
| Server to client | `error` | Reports an invalid event, model, or audio payload |

A minimal text-input turn is:

```json
{"type":"session.update","session":{"type":"realtime","audio":{"output":{"voice":"ethan","speed":1.0}},"output_modalities":["audio"]}}
{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"What is the capital of France?"}]}}
{"type":"response.create","response":{"audio":{"output":{"voice":"chelsie"}}}}
```

The voice names above are examples from a Qwen3-Omni checkpoint. The
response-level `chelsie` voice overrides the session voice for this response
only. An empty `response.create` uses the session settings without an override.

For an audio-input turn, append one or more chunks, commit the buffer, and then
create the response:

```json
{"type":"input_audio_buffer.append","audio":"<base64-pcm16>"},
{"type":"input_audio_buffer.commit"},
{"type":"response.create"}
```

## Session Configuration

`session.update` is a partial, deep merge: omitted fields keep their current
values, while an explicit `null` clears a value. The server replies with
`session.updated` containing the normalized, effective session. Each
`response.create` resolves its settings from the current session.

### Model selection

Choose the served model on the WebSocket connection, for example
`ws://host:8000/v1/realtime?model=Qwen/Qwen3-Omni-30B-A3B-Instruct`. The query
parameter is optional when the server serves one model. If supplied, it must
match that model; otherwise the server returns an `invalid_request_error` with
`code: "unsupported_model"` and `param: "model"`, then closes the connection.

`session.update` cannot change the connection model. A value in `session.model`
is ignored, and `session.updated` echoes the model chosen at connect time.

### Voice

Set the persistent session voice with `session.audio.output.voice`. Override it
for one response with `response.audio.output.voice`; the response value wins
for that response only and does not change the session voice. Voice names are
matched case-insensitively against the checkpoint's speaker mapping and are
normalized to lower case.

- An unknown name returns `type: "invalid_request_error"`,
  `code: "invalid_value"`, and `param: "session.audio.output.voice"` or
  `param: "response.audio.output.voice"`. The previous session voice remains in
  effect, and a rejected response is not created.
- A custom voice reference such as `{"id": "voice_1234"}` is not supported. It
  returns `param: "voice_id"` with a `null` error code and a `null`
  `error.event_id`.
- If the checkpoint exposes no speaker mapping, names are accepted without
  validation and passed to the model.

### Output speed

`session.audio.output.speed` accepts values from `0.25` through `1.5`,
inclusive. Values outside that range return `code: "decimal_below_min_value"` or
`code: "decimal_above_max_value"`, with `param: "session.audio.output.speed"`;
the previous speed remains in effect. Output speed is session-scoped. A
non-default per-response speed is rejected, and a response-level speed of `1`
does not override the session speed.

Speed is implemented by time-stretching each emitted audio delta independently.
Adjacent deltas are therefore not phase-continuous, and audible clicks or other
artifacts can occur at delta boundaries. A stateful streaming time-stretcher
would be required to remove this limitation; use speed `1.0` when artifact-free
concatenation is required.

### Reasoning

`reasoning.effort` can be set at the session level or overridden for a
response. The effort is honored only for text-only responses. If the effective
`output_modalities` contains `"audio"`, vLLM-Omni ignores the requested effort
and uses the checkpoint template's default because explicitly disabling
thinking corrupts Qwen3-Omni audio generation.

Reasoning support also depends on the model and chat template. To separate
reasoning from client-visible content, start the server with a matching parser,
for example `--reasoning-parser qwen3` for Qwen3-Omni. Without a reasoning
parser, thinking markup may be streamed in response text or an audio transcript.
With a parser, thinking blocks are stripped from both text output and audio
transcripts, but the parser does not make the effort override effective for
audio responses.

### Tools

Function tools require both `--enable-auto-tool-choice` and a matching
`--tool-call-parser`; Qwen3-Omni uses `--tool-call-parser hermes`. Without both,
`response.create` with function tools is rejected. Tool-call markup is removed
from output. Audio output stops once a function call is detected, but audio
deltas already sent to the client cannot be retracted.

Remote MCP tools are not supported. An MCP entry in `tools` or an MCP
`tool_choice` is rejected in both `session.update` and `response.create` with
`code: "unsupported_feature"` and `param: "session.tools"`,
`"session.tool_choice"`, `"response.tools"`, or `"response.tool_choice"`.

### Input processing and turn detection

Input noise reduction is not implemented. `audio.input.noise_reduction` is
accepted for client compatibility and cleared. A non-null noise-reduction value
on `response.create` is rejected, as is a non-null per-response input
transcription setting. Preprocess audio in the client when noise reduction is
required. Neither this handler nor native Duplex calls
`/v1/audio/transcriptions` for a caption.

Input captions are optional and off unless the session enables them. On an
ordinary `realtime` session, send either nested `audio.input.transcription` or
flat `input_audio_transcription`. The two spellings must agree when both are
present. Omitting the object preserves the current setting. Explicit `null`
disables captions for future commits only; those commits and their answers still
proceed. `include` logprob requests are cleared and are not honored.

`session.type: "transcription"` is a Turn mode, not native Duplex. It replaces
answers with a streamed transcript of each committed recording and rejects
`response.create` with `invalid_request_error`. That mode, and generic prompted
recognition below, are the only paths that send
`conversation.item.input_audio_transcription.delta`.

On a conversational `realtime` session, the choice below is between native
recognition and generic prompted recognition. It does not apply to
`session.type: "transcription"`.

When a qualifying transcription-capable comprehension/text stage is loaded,
recognition uses that same stage. A new transcription object replaces the
previous settings. An omitted model becomes the served model. Only `language`
and `prompt` may be added, and `language` must be one the stage supports. An
unknown model, unsupported language, or any other option is rejected. A native
recognition error is not retried through the generic prompt path. This
recognition is private in-process generation. The HTTP service is separate and
can share the recognizer. Same-model non-streaming `/v1/audio/transcriptions`
accepts `response_format` `json` or `text`, but both return JSON with `text` and
duration `usage`, not bare text. No timestamps or translation. Streaming responses
are a separate path. The native Duplex stage matrix is in
[Optional input transcription](realtime_duplex_api.md#optional-input-transcription).
This handler uses 24 kHz mono PCM16, not the native duplex input format.

Without that stage, the conversational session still captions by prompting the
already loaded conversational model. No extra ASR model is loaded. Partial
updates merge. The server normalizes `model` to the served model, honors
`language` and `prompt`, and clears `delay`, `keywords`, and `languages`.

The original recording stays on the item either way. The item is announced
before the terminal caption event. Read `item_id` from
`input_audio_buffer.committed`, then correlate
`conversation.item.input_audio_transcription.completed` or `.failed` by
`item_id` and `content_index`. `response.create` is not required for a caption,
and the caption is independent of `response.output_audio_transcript.*`, which
captions generated assistant audio.

Treat `.delta` text as provisional until `.completed`. A blank result fails
with `transcription_empty`. If the engine aborts or truncates a partial
transcript, the item gets `.failed` with `transcription_error` instead of
`.completed`.

A connection can have 32 transcriptions running or queued across modes. At the
limit, only the new caption fails (`transcription_queue_full`). The audio
commit still succeeds.

Server VAD with `create_response: false` still commits. Do not also send a
manual commit. Disable turn detection to commit manually. An empty manual commit
returns `invalid_request_error`. The native empty-buffer code
`input_audio_buffer_empty` does not apply here.

To answer one retained original recording, set `response.metadata.input_item_id`
to that recording's `item_id` string. Do not also send `response.input`.
Selecting that item chooses the context. Placing the answer before the next
user item is separate from that selection. Native Duplex history-policy limits
are not part of this handler; see the
[native section](realtime_duplex_api.md#optional-input-transcription) for those
constraints and the Qwen policies.

`audio.input.turn_detection` supports `server_vad` and `semantic_vad`;
`semantic_vad` requires `interrupt_response: true`. Set `turn_detection` to
`null` to drive commits manually with `input_audio_buffer.commit` and
`response.create`.

## Audio Handling

- Input and output are mono PCM16 at 24 kHz. Other rates or formats return
  `code: "unsupported_audio_format"`.
- `response.output_audio.delta.delta` contains base64-encoded PCM16 bytes.
  Concatenate the decoded deltas in receive order to construct the output
  waveform; the response audio rate is always 24 kHz.
- `output_modalities: ["audio"]` produces audio and the corresponding
  `response.output_audio_transcript.*` events. The effective modalities come
  from the session and can be overridden by `response.output_modalities`.

## Conversation Items and Image Input

Use `conversation.item.create` to add `input_text` or `input_image` content to
the conversation history. Images do not start a response; send `response.create`
after adding the item. The `input_image.image_url` value is passed through the
model's chat multimodal renderer, which validates and materializes supported
image URLs. Image understanding requires a model with image input support.

## Availability and Limitations

The path is registered on the unified API server, but it is usable only when the
loaded pipeline implements realtime audio input and produces compatible audio
output. Unsupported deployments return an `error` event. The endpoint does not
provide duplex session resume, playback acknowledgement, overlap policy, or
barge-in controls internally. Those must be driven by the client application
via the relevant WS events (for example, `response.cancel` and
`conversation.item.truncate`). Out-of-band responses (`conversation: "none"`)
are not supported.

See the [Qwen3-Omni online serving example](https://github.com/vllm-project/vllm-omni/tree/main/examples/online_serving/qwen3_omni)
for concurrency options, chunk pacing, and per-delta audio debugging.
