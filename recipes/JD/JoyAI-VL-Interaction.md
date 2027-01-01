# JoyAI-VL-Interaction

> Real-time streaming video-language interaction (proactive speak / silence / delegate)

## Summary

- Vendor: JD (Joy Future Academy)
- Model: [`jdopensource/JoyAI-VL-Interaction-Preview`](https://huggingface.co/jdopensource/JoyAI-VL-Interaction-Preview) (8B, Qwen3-VL architecture with weights retrained for streaming interaction)
- Task: Decide when to speak, stay silent or delegate a question based on camera observations.
- Mode: Online serving with `vllm serve --omni` and the shared Realtime API
- Maintainer: Community

## When to use this recipe

Use the duplex profile for continuous camera observations, session memory and
client-side tool delegation. For one request at a time, use the
[native multi-stage pipeline](#native-multi-stage-pipeline).

Clients migrating from the retired JoyVL HTTP server should open one Realtime
session per interaction and send the observation events below. Replace the
per-frame `x-session-id` and `interaction` response handling with session and
response events:

- **Text-only output** (matching the retired HTTP server): request
  `"modalities": ["text"]` in `session.update` (or `modalities=("text",)` in
  `SessionConfig`) so JoyAI completes directly with text, skips Talker/Code2Wav,
  and does not wait for audio playback acknowledgements before the next observation.
- **Custom persona / system prompt**: pass standing tasks in `session.instructions`,
  or override the default system prompt via `session.extra_body.joyai_system_prompt`.
- **Reset**: close the current Realtime session (`session.close` or disconnect) and
  open a new session.

## Environment

- OS: Linux
- Python: 3.10+
- Hardware: The bundled profiles place all stages on one GPU (80 GB+ recommended;
  67.1 GiB peak measured for the 3-stage visual duplex profile on a 96 GB card). See
  the [RTX PRO 6000 recipe](./JoyAI-VL-Interaction-RTX-PRO-6000.md) for a tested
  configuration.
- vLLM / vLLM-Omni: versions from your current checkout

## Unified Realtime Session (text/video)

The duplex profile connects JoyAI to the shared Session runtime and Realtime
client, using the JoyAI → Qwen3-TTS CustomVoice → Code2Wav pipeline.

The native turn and duplex profiles use Model Runner V2 for every stage on CUDA,
including Qwen3-ASR in the speech-input profile. The visual duplex profile (`joyai_vl_interaction_duplex.yaml`)
streams JoyAI text, per-sentence Talker handoffs, and Talker codec chunks into
Code2Wav. The ASR duplex profile keeps `async_chunk: false` and passes complete
stage outputs so cancelling an in-flight spoken response and reconnecting
cannot resume stale speech from the preceding observation; the turn profiles
also pass complete outputs. Session memory and tool delegation use the same
JoyAI plugin.

The Talker follows Qwen3-TTS's `recompute_preemption: fail` policy: a request
whose KV is preempted fails explicitly, since replaying its codec IDs cannot
reconstruct the MTP embeddings used to generate the speech.

```bash
vllm serve jdopensource/JoyAI-VL-Interaction-Preview --omni \
  --deploy-config vllm_omni/deploy/joyai_vl_interaction_duplex.yaml \
  --port 8099
```

Connect to `ws://localhost:8099/v1/realtime?duplex=1` and open the session with
`session.update` (set the task with `instructions` or a user `conversation.item.create`
text item).

For **text-only** observations (such as clients migrating from the retired HTTP server),
request `["text"]` output modalities so responses finish at JoyAI without running
Talker/Code2Wav or requiring audio playback acknowledgements:

```json
{
  "type": "session.update",
  "session": {
    "modalities": ["text"],
    "instructions": "Tell me when the pot starts smoking.",
    "extra_body": {"auto_response": false}
  }
}
```

To enable **spoken audio + text** replies, set `"modalities": ["audio", "text"]`
(or omit `"modalities"` to use the default). Optionally set
`"joyai_system_prompt"` inside `extra_body` to replace the default system prompt.

For each camera observation, send these events:

```json
{"type":"input_audio_buffer.append","video_frames":["<base64 JPEG or PNG>"]}
{"type":"input_audio_buffer.commit","final":true,"create_response":true}
```

The shared Python `DuplexClient` supports both modes with
`append_audio(b"", video_frames=[frame])` and `commit(create_response=True)`:

- **Text-only**: `SessionConfig(modalities=("text",), auto_response=False, instructions="Tell me when the pot starts smoking.")`
- **Audio + text** (`SessionConfig` default): `SessionConfig(modalities=("audio", "text"), auto_response=False, instructions="Tell me when the pot starts smoking.")`

The client controls observation cadence; each commit submits the latest pending
camera frame. A silent decision completes the response with empty output. With
`modalities=("text",)`, a spoken decision returns assistant text directly and
completes with `response.done` without waiting for playback acknowledgements. With
`modalities=("audio", "text")`, a spoken decision produces text and audio followed by
`response.done`, and playback acknowledgement is required before the next camera
commit. `response.cancel`, `session.close`, and reconnect use the shared Session
lifecycle.

The visual profile runs observations sequentially. Text streams as it is generated,
and the Talker streams codec frames to Code2Wav during synthesis. Incoming frames
can be buffered while an answer is in progress. The model retains recent
observations and summarizes older history within its context budget.

The current profile accepts
text, images, and camera frames, and uses the existing CustomVoice
`tts_speaker`, `tts_language`, and `tts_instruct` fields in `session.extra_body`.
The default `joyai_vl_interaction.yaml` remains turn-based.

### Speech input

Select the ASR duplex overlay to accept microphone input on the same Session:

```bash
vllm serve jdopensource/JoyAI-VL-Interaction-Preview --omni \
  --deploy-config vllm_omni/deploy/joyai_vl_interaction_asr_duplex.yaml \
  --port 8099
```

Send PCM audio through `input_audio_buffer.append`, then
`input_audio_buffer.commit` with `create_response: true`; alternatively configure
`session.audio.input.turn_detection` with `type: "server_vad"`. Session owns
buffering, cancellation, VAD and playback acknowledgements. Qwen3-ASR transcribes
each committed utterance; JoyAI receives that transcript together with the original
visual inputs, standing instructions and committed conversation. Transcripts are
added to the matching user history item, so later camera observations retain the
spoken task. Text/video-only turns bypass ASR on this deployment. The final
expanded prompt is checked against JoyAI's context budget after transcription.

Speech output on this profile uses complete stage outputs (`async_chunk: false`)
for both spoken (ASR → JoyAI) and bypassed text/video observations. This trades
first-packet streaming for a fail-closed cancellation and reconnect boundary;
use the visual duplex profile when chunked output is required without ASR.

### Tool delegation

The duplex profile can hand a hard question to the client instead of answering it.
Declare the one supported function with a `session.update`; the `tools` field is a
top-level session key:

```json
{"type":"session.update","session":{"tools":[{
  "type":"function","name":"delegate",
  "description":"Ask a background helper to answer one question the current view cannot answer reliably.",
  "parameters":{"type":"object","properties":{
    "question":{"type":"string"},"note":{"type":"string"}},
    "required":["question"],"additionalProperties":false}}]}}
```

Any other declaration is refused. With the tool declared, JoyAI may answer with
`</response> <note> </delegation> <question>`; the session then publishes a standard
function call instead of failing the observation:

```json
{"type":"response.function_call_arguments.done","call_id":"call_…",
 "arguments":"{\"note\":\"Checking the pot.\",\"question\":\"Is the pot overheated?\"}"}
```

The client executes the question however it likes and returns the digest:

```json
{"type":"conversation.item.create","item":{
  "type":"function_call_output","call_id":"call_…","output":"It is smoking."}}
```

The session ledger admits that result once; a duplicate, unknown or cancelled
`call_id` is refused with `invalid_function_call_output`. An accepted result does not
enter the conversation history — it becomes a `[Delegated Results]` block in later
JoyAI prompts, so the model can answer it in a following observation.

The block holds about 4000 characters, filled from the newest result. A result that
does not fit is cut at its end. If the cut would leave fewer than 100 characters of
its answer, or less than a tenth of it, the result is left out and stays pending for
a later observation. Keep answers short: text past 2000 characters is dropped, and
the rest of a cut answer is not shown in a later block.

Two behaviours to plan for in a client:

- A delegating observation publishes **two** terminal responses: the synthesised
  function-call response and the note response. When `"audio"` output is enabled, the
  note's audio belongs to that note response, so its playback acknowledgement must
  name that `response_id`; acking the function-call response is refused with
  `playback_item_not_found`.
- The duplex profile is serial: the next camera commit is admitted only after the
  note response completes (and, with `"audio"` output, its playback is acknowledged in
  full). Ask the model to answer once the helper has replied (a short user turn such
  as "Answer now with the result you received."), which is what makes a delegated
  answer spoken.

### Browser client

The shared [Realtime Web UI](../../examples/online_serving/realtime_web/README.md#joyai-camera-observations-and-spoken-replies)
provides text instructions, camera observations, transcript display, and speech
playback for this profile:

```bash
python -m examples.online_serving.realtime_web --profile joyai-turn \
  --ws-backend ws://127.0.0.1:8099 --port 7862
```

Set the instruction, start the session, and enable Camera. Observations are
committed once per second while idle; **Send observation** submits the current
frame manually. The client waits for response completion and playback before
submitting the latest pending frame. With the ASR duplex deployment, add
`--speech-input` for **Hold to talk**, releasing to commit a spoken instruction.
Add `--speech-input --vad` for automatic speech commits with server VAD; camera
frames accompany utterances, while automatic camera-only observations are paused
in VAD mode. Starting speech clears queued reply audio immediately, including
after reply generation has completed. Use push-to-talk for continuous camera
observations between utterances.

## Native multi-stage pipeline

The turn-based profile generates speech for a single request.

```text
one request with image/video and text
  -> JoyAI complete action text
  -> Qwen3-TTS Talker
  -> Code2Wav
  -> 24 kHz audio
```

It runs behind one `vllm serve --omni` endpoint:

```bash
vllm serve jdopensource/JoyAI-VL-Interaction-Preview --omni \
  --deploy-config vllm_omni/deploy/joyai_vl_interaction.yaml \
  --port 8091
```

With `modalities: ["text", "audio"]`, its behavior is:

| JoyAI action | Native output |
| --- | --- |
| `</response> <text>` | action text + speech for `<text>` |
| `</silence>` | action text + empty audio output (zero samples) |
| `</response> <note> </delegation> <question>` | action text + speech for `<note>` only |

Native speech supports the Qwen3-TTS `CustomVoice` task. The request-level `voice` and
`language` fields select the speaker and language; when omitted, they default to
`Vivian` and `Auto`. Values supplied as `tts_speaker` and `tts_language` inside
`additional_information` take priority.

Each request is stateless. For persistent instructions, camera observations
or delegated questions, use the [Realtime profile](#unified-realtime-session-textvideo).

For actions with spoken text, the Talker starts only after the complete JoyAI action is
available, and Code2Wav starts only after the Talker completes. Silence actions skip both
TTS stages and return an empty audio output with zero samples. All three stages are placed
on GPU 0 by the provided
[`deploy config`](../../vllm_omni/deploy/joyai_vl_interaction.yaml).

### Duplex profile: streamed text, per-sentence speech, chunked codec

The duplex overlay ([`joyai_vl_interaction_duplex.yaml`](../../vllm_omni/deploy/joyai_vl_interaction_duplex.yaml))
adds three streaming behaviors on top of the request-scoped path above, all of them
gated by the deploy-level `async_chunk` flag:

- **Action text is projected while it is generated.** The JoyAI stage runs with DELTA
  output, so the assistant transcript reaches the client before the answer is complete.
  Text that may still grow into an action marker (`</res`, `</deleg`) is held back.
- **The Talker starts per sentence.** `joyai_action_to_tts` receives one confirmed
  sentence at a time through `plan_partial_stage_output`; later sentences wait until the
  Talker parks on codec EOS (2150), then the next one is submitted as a resumable update
  on the same request id. The last sentence is followed by a close-only sentinel so
  Code2Wav finishes instead of aborting a parked request.
- **Codec frames stream into Code2Wav.** The Talker→Code2Wav edge uses
  `talker2code2wav_async_chunk`, so audio is delivered chunk by chunk as the Talker
  decodes rather than after the whole utterance.

`async_chunk: false` turns all three off and returns the deployment to the one-shot
behavior described above: single text projection at the segment boundary, FINAL_ONLY
JoyAI/Talker stages, and a full-payload Code2Wav decode. The two settings are not
independent — per-sentence handoff needs a prewarmed, connector-fed Code2Wav, so the
plugin disables it whenever the edge is off.

Silence actions still skip both TTS stages and return an empty audio output with zero
samples. Playback acknowledgements, `response.cancel`, `session.close` and reconnect use
the shared Session lifecycle.

#### CUDA performance options

On CUDA the duplex profile also enables five existing Qwen3-TTS options under
`platforms.cuda.connectors`: the fused residual-codebook predictor
(`code_predictor_kv_cache`, `code_predictor_fused_sampling`, `code_predictor_fused`)
and the Code2Wav convolution options (`decode_cudnn_benchmark`,
`decode_time_major_conv`). They lower the Talker and Code2Wav time per codec frame.
See [the Qwen3-TTS options](../../docs/design/qwen3_omni_tts_performance_optimization.md#experimental-qwen3-tts-single-gpu-throughput-profile)
for what each does.

Measured on 1x H100 SXM (vLLM 0.34.0), with a text question and 8 camera frames
per turn: server-side busy RTF fell by about a quarter at 1, 4 and 8 sessions. Time to
first audio did not change measurably at 1 and 4 sessions, and at 8 sessions it rose by
about 30 ms on average (about 4%). To restore the previous behavior, set the five
options to `false` under `platforms.cuda` in an overlay.

[NVIDIA MPS](../../docs/configuration/stage_configs.md#experimental-mps-deployment)
is not enabled by default. On the same setup, adding
`cuda_mps: true` on top of these options brought time to first audio at 8 sessions
below the baseline, but its effect at 4 sessions varied between runs.
Compare both settings on your own load before enabling it, for example with this
overlay saved beside the bundled deployment files:

```yaml
base_config: joyai_vl_interaction_duplex.yaml
cuda_mps: true
```

### Audio input: opt-in native ASR profile

The ASR profile accepts spoken input and text/video requests in one deployment.

```text
with audio:    Qwen3-ASR transcript -> JoyAI action -> Qwen3-TTS Talker -> Code2Wav
without audio: JoyAI action -> Qwen3-TTS Talker -> Code2Wav   (the ASR stage is skipped)
```

```bash
vllm serve jdopensource/JoyAI-VL-Interaction-Preview --omni \
  --deploy-config vllm_omni/deploy/joyai_vl_interaction_asr.yaml \
  --port 8092
```

Send the spoken query as an `input_audio` / `audio_url` part next to the frames or video:

```bash
curl -s http://127.0.0.1:8092/v1/chat/completions -H 'content-type: application/json' -d '{
    "model": "jdopensource/JoyAI-VL-Interaction-Preview",
    "modalities": ["text", "audio"],
    "messages": [{"role": "user", "content": [
      {"type": "input_audio", "input_audio": {"data": "<base64 wav>", "format": "wav"}},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
    ]}]
  }'
```

- With audio, JoyAI sees the transcript under the `[User Query ...]` header, followed
  by the images/video, so `silence` / `response` / `delegate` behave as above. A `system`
  message and text parts go to Qwen3-ASR as transcription context; set
  `additional_information.joyai_system_prompt` to replace JoyAI's default system prompt.
- Without audio, the request never reaches the ASR stage and is rendered for JoyAI exactly
  as in the text/video profile.
- In both cases, sampling parameters and the `voice` / `language` fields apply as in the
  text/video profile.

The first request that reaches JoyAI pays a one-off setup of about 22 s, because its input
processor is built lazily; send a warm-up request after startup.
