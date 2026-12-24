# SherryOmni 1.0

SherryOmni uses the native Qwen4Exp language model with a FastConformer
encoder and a two-frame projection. The speech stages use Qwen3-Omni
Talker and Code2Wav. The two tokenizers are different: the language model
sees audio pad 248076, while speech consumes retokenized visible text.
Text-only requests should bypass synthesis.

## Local validation

Use a vLLM build with Qwen4Exp and Engram host offload and the normal
CUDA dependencies (Transformers 5.22.0). The native PyTorch SherryOmni encoder
and log-mel frontend require neither an ASR decoder nor another model
download. The separate Transformers integration is not a serving dependency.
The validation profile targets a single 96 GB GPU, BF16, two requests
and 32,768 positions. These are configuration settings, not measured
capacity or throughput.
Plan for at least 38.2 GiB of host memory for PLE alone, plus runtime
overhead. Input clips must be mono at 16 kHz, 20 ms to 30 seconds.
The Talker has a separate 8192-position budget. By default it keeps at
most 4082 user tokens, reserving 14 control positions and 4096 codec steps.
The Thinker's prompt and cache remain independent of this speech-only limit.

Prepare a new local directory from immutable checkpoint inputs. The
destination parent must share a filesystem with the language shards.
The packer reuses those files by hard link. Never update their contents
in place. The source backbone must have a `thinker/` directory with a
tokenizer and a Safetensors index.

```bash
python -m vllm_omni.model_executor.models.sherry_omni.pack \
  --backbone "$BACKBONE" --cohere "$COHERE" --alignment "$ALIGNMENT" \
  --projector "$PROJECTOR" --omni "$OMNI" --profiles "$PROFILES" \
  --output "$SNAPSHOT"
```

The packer selects encoder, adapter, projector, speech embedding, Talker
and codec tensors. It excludes the ASR decoder and the original Omni
language model. The six speaker rows are Dave (default), Alba, Bruno,
Clara, Mateo and Piper. `--staging-links` is for temporary cross-device
tests only; the resulting directory depends on the original shards.

To export an existing staging directory to a **different** filesystem
without duplicating it on the source disk, stream the manifest inventory
to an empty directory on the destination. Allow at least 115 GiB there.
Run the following from the source checkout, using Bash:

```bash
set -eo pipefail
mkdir "$DESTINATION"
python vllm_omni/model_executor/models/sherry_omni/export.py "$SNAPSHOT" |
    tar -xf - -C "$DESTINATION"
test -f "$DESTINATION/checksums.json"
SNAPSHOT="$DESTINATION"
```

The stream contains ordinary files, including the resolved backbone shards.
The exporter verifies each file and emits an updated manifest last. Discard
incomplete output if either process fails. Never serve from a partial export.

Run the local startup check:

```bash
HF_HUB_OFFLINE=1 vllm serve "$SNAPSHOT" --omni --host 127.0.0.1 \
  --chat-template-content-format openai
```

The bundled template supports automatic detection of OpenAI content parts.
Use `--chat-template-content-format openai` with older snapshots as well:
string mode can move the audio before the instructions. Check `/tokenize`
with both `[text, audio]` and `[audio, text]` and verify that the audio span
appears on the requested side of the text.

Before using a build, check `/health` and submit both text and audio inputs
to `/v1/chat/completions`. Check streaming against the complete response,
including an interrupted request alongside an uninterrupted one. The
template accepts `reasoning_effort` values `off`, `low`, `high`, `xhigh`.
The [Qwen4 compatibility template](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja)
defaults to `high`. Set `low` explicitly for interactive speech or use
`none` in Chat Completions for `off`. Older Sherry snapshots defaulted to
`off`; rebuilding the tokenizer metadata is required to change the template.
With reasoning
enabled, the default parser separates `reasoning` from `content`; set
`include_reasoning: false` to omit the former. A request cut short before
the end of reasoning should finish without audio.
Do not treat passing processor tests as evidence of end-to-end inference.

## Implementation notes

The frontend seeds dither by clip length so batching does not change it.
It rounds the mel filters to FP32 before Slaney normalization. Three
stride-two convolutions and frame pairing each round up. Padding applies
only along the time axis, and frame pairs never cross clip boundaries.
The encoder casts inverse frequencies with the BF16 weights but computes
rotary angles in FP32. Attention omits all-valid masks to match Cohere's
SDPA dispatch; convolutions still use the frame mask.

Cached clips retain their audio spans. The Thinker keeps the original
placeholder IDs for n-gram lookup during chunked prefill. The deployment
profile reserves 1,792 MiB of KV cache for the Thinker and 384 MiB for
the Talker. Code2Wav has no autoregressive cache.

The speech handoff reads cumulative token IDs even on steps without hidden
states. It waits for stable word boundaries before retokenizing the visible
answer. The Talker replaces the three assistant header tokens with nine
control rows. Its asynchronous prefill consumes the first text row and
queues the remaining rows for decode. Only the current user's text can
condition speech. A tool-enabled turn waits for the full decision before
releasing any preamble. A result turn with `tool_choice: "none"` can
stream immediately without changing the session's tool list.

## Reasoning and tool history

`enable_thinking` must agree with the requested effort. In assistant history,
only explicit `reasoning_content` or `reasoning` fields populate think blocks.
Omit these fields to keep prior reasoning out of the prompt. As in Qwen4,
`preserve_thinking=false` drops reasoning before the last user message but
retains it within the current turn. Sherry keeps one bare `<|audio_pad|>`
per acoustic input in original order and supports one function call per turn.

## Function calls from speech

Use the tool-aware checkpoint template. Older snapshots that lack the
`<tools>` section silently omit function schemas. Qwen4 uses XML function
tags, so use `qwen3_xml` rather than the Hermes parser in the Qwen3-Omni
example:

```bash
vllm serve "$SNAPSHOT" --omni --host 127.0.0.1 \
  --chat-template-content-format openai \
  --served-model-name "SherryOmni 1.0" \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
```

Declare a function, for example:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather for a city.",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"]
  }
}
```

Use `tool_choice: "auto"` and one call per turn. The client must validate
the completed name and JSON arguments against the allowed schema, execute
the function, and send the result with the original call ID. Never execute
partial, cancelled or truncated calls.
The XML parser cannot enforce named choices. Chat Completions rejects
such requests with HTTP 400. Use `auto` and validate the selected name.

- **Chat Completions** (`POST /v1/chat/completions`): nest the name,
  description and parameters under `function` and keep `type` at the
  top level. Send a user `input_audio` part containing a base64 WAV.
  Accumulate `delta.tool_calls` by index until `finish_reason: "tool_calls"`.
  Append the assistant call and a `role: "tool"` message with `tool_call_id`
  and string `content`. Request `modalities: ["text", "audio"]` with
  `audio: {"format": "pcm16", "voice": "dave"}` for speech.
- **Responses** (`POST /v1/responses`): send the flat function definition.
  Append the returned `function_call` and a `function_call_output` item
  with `call_id` and string `output` to the input history. The SherryOmni
  extension accepts `{"type":"input_audio","input_audio":{"data":"…","format":"wav"}}`
  in a user message. Use Chat Completions or Realtime for spoken output.
- **Realtime** (`/v1/realtime?duplex=0`): follow the
  [turn-based protocol](realtime_openai_duplex_api.md). Use WSS with TLS
  configured on the server or at the ingress. Supply flat tools in
  `session.update`. Append mono **24 kHz raw PCM16**, commit, and send
  `response.create` for manual turns. After a completed call, send
  `conversation.item.create` with a `function_call_output` item and
  `response.create` again. This is distinct from the `duplex=1` plugin.

When tools are active, speech waits for classification of the complete
turn. Calls produce no audio, even if a preamble precedes the call.
For a final spoken answer, disable further tools with `tool_choice: "none"`
to resume incremental playback. Do not send the tool payload as user text.
