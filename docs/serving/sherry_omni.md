# SherryOmni 1.0

SherryOmni uses Qwen4Exp with a FastConformer speech encoder. Qwen3-Omni
Talker and Code2Wav synthesize the visible answer. The encoder runs inside
the model; serving requires no separate ASR service or additional model.

## Serve the BF16 snapshot

Download the complete snapshot, including `speech_tokenizer/`. Allow about
115 GiB for its files:

```bash
hf download valendra/sherryomni-1.0 --local-dir ./sherryomni-1.0
SNAPSHOT="$PWD/sherryomni-1.0"
```

See the [RTX PRO 6000 recipe](../../recipes/Valendra/SherryOmni-RTX-PRO-6000.md)
for hardware requirements, the serving command and a smoke test. Use
`--chat-template-content-format openai` to preserve the order of text and audio.
The six output voices are Dave (default), Alba, Bruno, Clara, Mateo and Piper.

The Thinker has a 32,768-position context; the Talker has a separate
8,192-position budget and uses only the current user's text for conditioning.
The model preserves the original audio placeholder IDs for n-gram lookup
during chunked prefill. The speech stage retokenizes visible text at stable
word boundaries.

## Reasoning and function calls

The bundled template defaults to `high`. Use `reasoning_effort: "low"`
for interactive speech or `"none"` to disable reasoning.
`enable_thinking` must agree with the requested effort. Use
`include_reasoning: false` to omit reasoning from the response. In assistant
history, only explicit `reasoning` or `reasoning_content` fields populate
think blocks. `preserve_thinking: false` drops reasoning before the last
user message.

Use the bundled tool-aware template and start the server with
`--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3`.
The model supports one function call per turn. Speech waits for the full
decision when tools are active; tool calls and private reasoning are silent.
Validate the completed function name and arguments against the schema before
executing the call. Return its original ID with the result. Set
`tool_choice: "none"` on the result turn to resume incremental speech.

- **Chat Completions** (`POST /v1/chat/completions`): declare tools under
  `function` with `type: "function"` at the top level. Send a user
  `input_audio` part containing a base64 WAV. Accumulate `delta.tool_calls`
  by index until `finish_reason: "tool_calls"`. Append the assistant call
  and a `role: "tool"` message with `tool_call_id` and string `content`.
  Request `modalities: ["text", "audio"]` and
  `audio: {"format": "pcm16", "voice": "dave"}` for speech.
- **Responses** (`POST /v1/responses`): text only. Send flat function
  definitions, then append the returned `function_call` and a
  `function_call_output` item with `call_id` and string `output`.
- **Realtime** (`/v1/realtime?duplex=0`): follow the
  [turn-based protocol](realtime_openai_duplex_api.md). Supply flat tools
  in `session.update`. Append mono 24 kHz raw PCM16, commit, and send
  `response.create` for a manual turn. After a completed call, send
  `conversation.item.create` with a `function_call_output` item and
  issue `response.create` again.

Check `/tokenize` with both `[text, audio]` and `[audio, text]` and verify
that the audio span appears in the requested position. Compare streaming
and complete replies, including a cancelled request alongside a request
that completes. CPU processor checks do not validate accelerator inference.
