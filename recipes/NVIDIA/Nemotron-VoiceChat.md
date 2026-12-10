# Nemotron VoiceChat

> Online serving for full-duplex speech with tool calling

## Summary

- Vendor: NVIDIA
- Model: `nvidia/NVIDIA-NemotronLabs-VoiceChat-11B`
- Task: Full-duplex speech-to-speech conversation with tool calling
- Mode: Online serving via the `/v1/realtime` WebSocket endpoint
- Maintainer: Community

## When to use this recipe

Use this recipe as a practical baseline for running
`nvidia/NVIDIA-NemotronLabs-VoiceChat-11B` with the duplex realtime
serving path exercised by repository examples and tests.

## References

- Example guide:
  [`examples/offline_inference/nemotron_voicechat/README.md`](../../examples/offline_inference/nemotron_voicechat/README.md)
- Example script:
  [`examples/offline_inference/nemotron_voicechat/end2end.py`](../../examples/offline_inference/nemotron_voicechat/end2end.py)
- E2E test:
  [`tests/e2e/online_serving/nemotron_voicechat_realtime_duplex.py`](../../tests/e2e/online_serving/nemotron_voicechat_realtime_duplex.py)

## Environment

- OS: Linux
- Python: 3.10+
- vLLM / vLLM-Omni: use versions from your current checkout, >=0.18.0
- GPU: NVIDIA H100 80GB (1 GPU minimum)

## Start server (single command)

From repository root:

```bash
vllm-omni serve nvidia/NVIDIA-NemotronLabs-VoiceChat-11B \
  --omni \
  --deploy-config vllm_omni/deploy/nemotron_labs_voicechat_duplex.yaml \
  --served-model-name nemotron-voicechat \
  --host 0.0.0.0 --port 8091
```

Notes:

- `--omni` is required.
- The duplex deploy config
  `vllm_omni/deploy/nemotron_labs_voicechat_duplex.yaml` sets up the
  three-stage pipeline (thinker, talker, code2wav) with frame-locked
  80 ms duplex streaming.
- The model requires `NEMOTRON_VOICECHAT_LLM_PATH` to point to the
  Nemotron Nano 9B v2 tokenizer if it is not co-located.

## Connect a client

The server exposes the OpenAI-compatible `/v1/realtime` WebSocket endpoint:

```python
import websockets
import json

async with websockets.connect(
    "ws://localhost:8091/v1/realtime",
    extra_headers={"Authorization": "Bearer none"},
) as ws:
    # Declare a tool with an on-hold message
    await ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "model": "nemotron-voicechat",
            "tools": [{
                "type": "function",
                "name": "generate_random_number",
                "description": "Generate a random number",
                "parameters": {
                    "type": "object",
                    "properties": {"min": {"type": "integer"}, "max": {"type": "integer"}},
                    "required": ["min", "max"],
                },
                "ack_messages": ["One moment while I generate a number."],
            }],
        },
    }))

    # Send audio and receive speech
    # ... (see examples/offline_inference/nemotron_voicechat/end2end.py)
```

## Tool calling

Nemotron VoiceChat supports tool calling during full-duplex conversation:

1. The client declares tools with optional `ack_messages` in the session
2. When the model decides to call a tool, it emits a `function_call` event
3. The runtime speaks the declared on-hold message while the call is pending
4. The client executes the tool and sends `function_call_output`
5. The model speaks the grounded result after receiving the output

## Known limitations

- Single session per GPU replica (max_sessions: 1 in the deploy config)
- No barge-in (the model does not stop mid-word when the user interrupts)
- No user transcription (the model has no ASR output channel)
- Audio delivery has a ~3-second latency floor after tool-call fast-path exit
  (see [#11412](https://github.com/vllm-project/vllm-omni/issues/11412))
- Maximum 5 tools per session
- The model may answer from its own knowledge instead of calling the
  appropriate tool in mixed conversations (documented NVIDIA limitation)

## Offline example

See [`examples/offline_inference/nemotron_voicechat/end2end.py`](../../examples/offline_inference/nemotron_voicechat/end2end.py)
for a complete end-to-end example with audio input and speech output.
