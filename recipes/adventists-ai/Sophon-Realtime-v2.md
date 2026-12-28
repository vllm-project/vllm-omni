# Sophon-Realtime v2

> Native full-duplex speech-to-speech on one GPU: the model decides when to speak and thinks while it speaks

## Summary

- Vendor: Adventists AI
- Model: [`adventists-ai/Sophon-Realtime-v2-29B`](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B) (Apache-2.0)
- Tasks: full-duplex spoken conversation with turn-taking, barge-in, client tools and pictures; chat with text or speech output
- Mode: `/v1/realtime` (one native full-duplex session per connection) and `/v1/chat/completions`
- Maintainer: Community

## Overview

One weight, DuplexJev-27B (a Qwen3-ASR audio encoder, an Ultravox-style projector and the hybrid Qwen3.5 language model,
with its vision tower), does three jobs:

- at the user's pauses it answers the turn question ("has the user finished?"), which decides when to speak;
- as the thinker, it writes a thought about the user's turn;
- as the speaker, it writes the reply clause by clause, each clause seeing the thought that has arrived so far.

A Qwen3-TTS CustomVoice talker says the reply. The pipeline has three stages on one GPU: the thinker, the Qwen3-TTS
talker and its code2wav, both unchanged from vLLM-Omni's Qwen3-TTS. The realtime session sends the thinker text
requests and the talker speech requests in process, and joins them.

The checkpoint is the released package: `thinker/`, `vision/`, `talker/` and `prompts/`, with a root `config.json`
whose architecture is `SophonRealtimeV2`.

## CUDA

### Command

One H100 80GB (about 69 GB in use):

```bash
vllm serve adventists-ai/Sophon-Realtime-v2-29B --omni --port 8000 \
  --served-model-name sophon-realtime-v2 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

The deploy profile `sophon_realtime_v2.yaml` is picked up from the checkpoint. `--default-chat-template-kwargs` makes a
chat request answer without a visible thought unless it asks for one; the realtime session sets its own prompts.

## Realtime sessions

The client streams the user's side as PCM16 in `input_audio_buffer.append` (24 kHz unless the session says otherwise)
and never commits: the session decides when the user has finished and answers with 24 kHz PCM16 audio and its text.

```python
import asyncio, base64, json, websockets

async def main(pcm16_16k: bytes):
    async with websockets.connect("ws://localhost:8000/v1/realtime") as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {
            "instructions": "You are a friendly assistant.",
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}}))
        for i in range(0, len(pcm16_16k), 640):  # 20 ms at a time, in real time
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm16_16k[i:i + 640]).decode()}))
            await asyncio.sleep(0.02)
        # ... keep sending the microphone; read response.output_audio.delta events
```

How a session behaves:

- **Taking the turn.** A 20 ms energy detector finds the user's speech. At 0.2, 0.35, 0.5, 0.8, 1.3 and 2.0 s of
  silence the model answers the turn question, and the reply is released once P(finished) reaches 0.8, 0.7, 0.55,
  0.4, 0.3 or 0.2 at that point; 1.4 s of silence releases it whatever the model says. The reply is already being
  prepared from the first pause, so it starts at once.
- **Barge-in.** 450 ms of the user's voice over a playing reply stops it. If the user goes on within 2 s after the
  turn was taken, the reply is withdrawn and the next one hears both parts of the utterance.
- **Thinking while speaking.** The thinker starts with the reply. A clause that states an answer, a verdict or a
  number before the thought is complete is not said yet: the speaker first says a short lead-in it writes itself,
  then waits at most 3 s for the thought.
- **Tools.** With `tools` in the session, the thinker may call them. The call goes out as
  `response.function_call_arguments.done` and closes the response; the client answers with a `function_call_output`
  item (`conversation.item.create`), and the answer comes as a new response.
- **Pictures.** `input_image_buffer.append` (`image`: base64 JPEG or PNG) shows the model a picture with what the
  user says within 10 s.
- **Words the client gives.** `session.say` (`text`) is said verbatim as its own response, after the reply that is
  speaking; the user's voice stops it. To tell the model something without it being said, send `session.update`
  with new `instructions`.
- **History.** The last four exchanges (the user's speech and what the assistant said) are part of every reply.

`session.update` also takes `voice` (a talker speaker, such as `chelsie` or `brand`), `output_modalities` and
per-session engine options in `extra_body.engine`:

| Option | Effect |
| --- | --- |
| `fallback` | Silence (seconds) that always takes the turn, 0.5 to 4 |
| `vad_k` | The voice threshold over the noise floor, 1.5 to 8 |
| `long_hold` | Seconds the first sound waits after an utterance of 6 s or more |
| `twait` | The longest wait for a tool result; keep it above the longest time the client holds a call |
| `direct_tools` | Tools whose result is the answer: the thinker does not think again |
| `silent_tools` | Nothing more is said after their call; the client speaks for them with `session.say` |
| `fill_hist`, `fill_once` | `false` keeps the session's lead-ins out of the history; `true` does not repeat a lead-in |

The server's own defaults are those of the released Sophon-Realtime v2 package: the turn question is asked in
Chinese (`turn_question_language: zh`, which the 27B answers more decisively whatever the conversation's language),
the turn is taken at P(finished) 0.7, 0.6, 0.5, 0.35, 0.25, 0.15 after 0.2, 0.35, 0.5, 0.8, 1.3, 2.0 s of silence
(`turn_thresholds`, `turn_checks`) or after 2.0 s whatever the model says (`fallback`). The package also holds the
first sound for 0.5 s after an utterance of 6 s or more (`long_hold`); here that is off by default, since it made the
first sound 0.46 s later and no answer better on 200 Big Bench Audio questions. A deployment changes them in its
deploy config, under `duplex_session.model_custom_options`:

```yaml
duplex_session:
  model_custom_options:
    turn_question_language: auto   # follow the conversation's language
    turn_thresholds: [0.8, 0.7, 0.55, 0.4, 0.3, 0.2]
    fallback: 1.4
    long_hold: 0.5                 # as the released package
    tool_thinking: true            # a tool round thinks before it calls
```

Other names there: `language`, `voice`, `turn_question_version`, `barge_ms`, `merge_t`, `side_gate`,
`think_budget`, `first_min_words`, `lead`, `hold_max`, `end_max`. A name that is not an option, or a value out of range (a
negative or infinite number of seconds, a count below one), stops the server at startup.

The SGLang-Omni names of the same events (`sglang.say`, `sglang.input_image.append`, `session.sglang`) are accepted
too, so a client written for either server works with both.

## Chat Completions

The same server answers chat requests with the thinker; with `"modalities": ["text", "audio"]` (the default) the
talker says the reply. Pictures go in `image_url` parts and speech in `input_audio` parts.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "sophon-realtime-v2", "modalities": ["text"],
  "messages": [{"role": "user", "content": "What is 17 times 23?"}]}'
```

## Notes

- The talker speaks with its built-in speakers; the voice-clone files of the package (`voices/`) are not used.
- The reply is said sentence by sentence (the first clause at once), not token by token.
