# Hy-SimulMT Realtime translation

The Hy-SimulMT serving extension uses `/v1/realtime?model=<served-model>`.
It requires the separate `HYV3SpeechForCausalLM` model/processor integration
and its `SupportsTranscription` implementation. This serving change does not
register the checkpoint or establish translation accuracy. Other model
architectures retain their existing Realtime handlers.

## Configure a session

After `session.created`, explicitly negotiate replacement hypotheses:

```json
{
  "type": "session.update",
  "session": {
    "translation": {
      "language": "zh",
      "cadence_ms": 1600,
      "reset_ms": 30000,
      "max_pending_requests": 2
    },
    "audio": {
      "input": {
        "format": {"type": "audio/pcm", "rate": 16000, "channels": 1},
        "turn_detection": null
      }
    },
    "output_modalities": ["text"]
  }
}
```

`language` is required: `zh` produces English and `en` produces Chinese.
The server does not detect language. Model selection can also be supplied as
`session.model`. Settings freeze after the first accepted audio append.
Only PCM16 little-endian mono at 16 kHz, manual turns and text output are
supported. Unknown configuration fields are rejected.

The [session contract](../design/feature/hy_simulmt_streaming.md) defines
configuration limits, coalescing, bounded context and revision validity.
These events extend the upstream STT protocol; an append-only STT client must
not interpret them as `transcription.delta`.

## Audio, acknowledgements and lifecycle

- Send base64 PCM in `input_audio_buffer.append.audio`. An
  `input_audio_buffer.appended` event acknowledges `accepted_samples` and
  reports `epoch`, `segment_id` and `remaining_samples` before the reset
  boundary. `request_event_id` echoes the command's required nonempty
  `event_id` (at most 64 characters, unique per attempt). Wait for each audio
  command's acknowledgement or rejection before sending the next command.
- A partial retranslates the complete current segment. Backpressure can skip
  a partial without discarding the acknowledged audio.
- `input_audio_buffer.commit` with `final: false` seals the current segment.
  Only admitted finalization produces `input_audio_buffer.committed`.
  Wait for its final `transcription.segment` before appending the next segment.
- At `remaining_samples: 0`, commit the segment. No partial is scheduled at
  that boundary. A crossing append is rejected in full; split it to fit the
  reported budget. After the boundary's final, the next segment uses a new
  epoch with empty context.
- `commit` with `final: true` gracefully completes input. It finalizes residual
  audio, emits the final segment, then `transcription.done` and closes the
  connection. Empty input completion needs no inference or commit acknowledgement;
  its `transcription.done` echoes `request_event_id` directly.
- `response.cancel` aborts the session, awaits engine cleanup, emits
  `response.done` with `response.status: cancelled`, and closes. Disconnect
  also aborts and releases buffers. Neither produces a successful final.
  If a WebSocket send stalls for 10 seconds, the server ends the session and
  aborts outstanding work.
- Errors retain the upstream STT envelope: `type: error`, `code`, and an
  `error` string, with `request_event_id`, `retryable`, `epoch`, `segment_id`
  and `remaining_samples` extensions. `backpressure` means retry after capacity
  is released or final delivery opens the barrier. `audio_boundary` means
  split the rejected append to fit. Both are retryable with a new command ID.
  `invalid_request` consumes no input; fix the command. `processing_error`
  terminates the connection. Never resend an append that already received
  `input_audio_buffer.appended`; IDs provide correlation, not deduplication.

Each `transcription.segment` contains `epoch`, `segment_id`, `revision_id`,
`status` (`partial` or `final`), `text_mode: replacement`, and complete `text`.
Replace the displayed text for that segment, even when the new text is empty.
The final can rewrite the entire partial. `transcription.done.text` repeats
only the last final segment; it is a non-additive summary, not a transcript
of the entire connection.

## Minimal client

Install `websockets`, save this snippet as `translate.py`, and run
`python translate.py ws://localhost:8000/v1/realtime?model=MODEL audio.wav zh`.
Use a PCM16 mono 16 kHz WAV. Set `VLLM_API_KEY` in the client environment
when the server requires a bearer token. This deliberately waits for each partial to keep
the example small; production clients can send while inference runs and must
handle explicit finalization backpressure.

```python
import asyncio
import base64
import json
import os
import sys
import wave
from uuid import uuid4

from websockets.asyncio.client import connect


async def translate(url, path, language):
    revisions = {}
    displayed = {}
    api_key = os.getenv("VLLM_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    async with connect(url, additional_headers=headers) as ws:
        async def send(event):
            await ws.send(json.dumps({"event_id": uuid4().hex, **event}))

        async def until(kind, status=None):
            while True:
                event = json.loads(await ws.recv())
                if event["type"] == "error":
                    raise RuntimeError(event["error"])
                if event["type"] == "transcription.segment":
                    key = (event["epoch"], event["segment_id"])
                    if event["revision_id"] > revisions.get(key, 0):
                        revisions[key] = event["revision_id"]
                        displayed[key] = event["text"]  # Replace, never +=.
                        print("\r" + " ".join(displayed.values()), end="\x1b[K", flush=True)
                if event["type"] == kind and (status is None or event.get("status") == status):
                    return event

        await until("session.created")
        await send({"type": "session.update", "session": {"translation": {"language": language}}})
        await until("session.updated")
        remaining = 480000
        with wave.open(path, "rb") as audio:
            assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
            while True:
                pcm = audio.readframes(min(25600, remaining))
                eof = audio.tell() == audio.getnframes()
                if pcm:
                    await send({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})
                    ack = await until("input_audio_buffer.appended")
                    remaining = ack["remaining_samples"]
                if eof or remaining == 0:
                    await send({"type": "input_audio_buffer.commit", "final": eof})
                    if pcm:
                        await until("input_audio_buffer.committed")
                    if eof:
                        await until("transcription.done")
                        break
                    await until("transcription.segment", "final")
                    remaining = 480000
                else:
                    await until("transcription.segment", "partial")
        print()


asyncio.run(translate(*sys.argv[1:]))
```

## Serving adapter and validation

The adapter converts PCM to float32 samples and passes explicit source/target
languages and the controller's bounded context through `SpeechToTextParams`.
The model owns prompt construction and output processing. The existing renderer
prepares one engine input; generation uses a unique controller request ID,
greedy decoding and final-only output. The output budget uses the model's
sampling defaults and remaining context after rendering. An output that
hits the token limit is rejected so truncated text never becomes context.
Cancellation calls the engine's abort API and closes the result iterator.

App initialization creates the speech serving adapter for
`HYV3SpeechForCausalLM` even when the engine reports only the `generate` task.
The model integration must register that architecture, implement
`SupportsTranscription`, and supply the speech config and prompt hooks.
In particular, `get_generation_prompt(SpeechToTextParams)` must encode
the translation history in `request_prompt` alongside the growing waveform,
using the checkpoint's expected prompt format. It must handle
`task_type="transcribe"` and the explicit source and target languages for
both directions. The renderer must emit one engine input containing the
associated audio. The adapter calls the vLLM 0.35 speech hook
`post_process_output(text, model_config)` before publishing. Validating the
checkpoint requires the registered model and processor.

## Serving metrics and concurrency harness

At the server's `/metrics` endpoint, the queue, inference and delivery
histograms use the `vllm_omni:hy_simulmt_` prefix and `_s` duration suffix.
They label samples by revision status. Queue time runs from controller
admission to dispatch. Inference time
includes the backend call, including rendering and any engine queueing.
These two histograms cover results reported by the controller. Delivery time
runs from admission until the WebSocket send completes for a published
hypothesis. Client receipt time also includes transport and client overhead.
The pending high-water histogram and work outcome counters update at session
close, including cancellation and disconnect. Session IDs and text are absent
from metric labels.

From the repository root in a supported vLLM-Omni environment:

```bash
python -m benchmarks.hy_simulmt_realtime --fake --rounds 3
python -m benchmarks.hy_simulmt_realtime --url ws://localhost:8000/v1/realtime --model MODEL --wav audio.wav --language zh --rounds 3
```

The harness paces 200 ms PCM chunks and runs separate batches of 1, 4 and 8
concurrent sessions. It reports completion/failure counts, partial counts,
backpressure retries, start-to-first-partial and commit-to-final p50/p95.
Fake mode also reports controller queue delay p50/p95 for results emitted by
the controller. Time waiting for a simulated worker counts as inference time.
With `--url`, it uses `VLLM_API_KEY` from the environment if set.
Start-to-first-partial includes paced audio time. Commit-to-final includes
any admission retries. Use a nonempty 16 kHz mono PCM16 WAV up to 30 seconds
for a served checkpoint. The default fake workload uses one second of silence
and a configurable pool of simulated inference workers. For real comparisons,
record the checkpoint, waveform, hardware, server revision and launch options
with the JSON output. Model quality and StreamLAAL require a separate evaluation.

CPU tests use controllable inference and model-serving fakes, including the
actual route. No weights or GPU are required:

```bash
python -m pytest tests/entrypoints/openai_api/test_hy_simulmt_realtime.py tests/entrypoints/openai_api/test_hy_simulmt_backend.py -q
python -m pytest tests/entrypoints/openai_api/test_hy_simulmt_realtime.py tests/entrypoints/openai_api/test_hy_simulmt_backend.py -m 'core_model and cpu' --run-level core_model
```

These tests establish serving behavior, not checkpoint parity, translation
quality, StreamLAAL or GPU performance. Those require the model integration
and separate measured validation.
