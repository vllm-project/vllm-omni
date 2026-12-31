# LLaDA3.0-Live continuous speech

Install vLLM-Omni with vLLM 0.36.0 and the HF dependencies of
[inclusionAI/LLaDA3.0-Live](https://github.com/inclusionAI/LLaDA3.0-Live/tree/978590d/hf).
Use a trusted local checkout at 978590d. Set MODEL_ROOT to the local checkpoint
containing both thinker/ and talker/. Only the Thinker parity profile needs
the checkout's CUDA kernels. The native Talker reads config.json, tokenizer.json
and model.safetensors directly from talker/. It never executes checkpoint code.
The same decoder runs in the standalone example and the Stage 1 worker.

```bash
export PYTHONPATH="/path/to/LLaDA3.0-Live/hf:${PYTHONPATH}"
python examples/offline_inference/llada3_live/speech.py "$MODEL_ROOT" \
  tests/assets/minicpmo_4_5/response_required_16k.wav reply.wav
```

The example takes mono PCM16 at 16 kHz, pads a short last frame, appends
eight 400 ms silence blocks and writes only emitted speech at 24 kHz.
The Talker defaults to CPU to leave GPU 0 for the Thinker. Pass
`--talker-device cuda:1` for a dedicated second GPU. When playing live,
clear buffered audio on a SpeechEvent epoch change. Close the async generator
on disconnect. Each runtime serves one conversation at a time.

## Deployment profiles

Pass the **thinker/** directory as the model to the engine.

- `llada3_live_parity.yaml` runs greedy AR with the official arithmetic
  kernels, TP1, eager execution, one sequence and a 4096-token context.
  Set the same capacity on the HF reference. The final im_end of each block
  is computed on the next input. Prefix caching and async scheduling must stay off.
- `llada3_live_duplex.yaml` enables the Duplex Plugin with that same profile.
  It accepts audio and emits **text only**. The example above runs Talker
  alongside AsyncOmni in the client process. It is separate from the server.
- `llada3_live_thinker_only.yaml` uses native Bailing kernels. BF16 rounding
  can change later greedy decisions. Use the parity profile for comparisons.

The session has a fixed context limit. Start a new session before exhaustion.
No automatic history truncation, speculative decoding or delegation execution
is enabled.

## Native two-stage Duplex session

Use `llada3_live_speech.yaml` with the same checkout and local checkpoint
layout. The Thinker runs on Stage 0. Stage 1 owns the codec backbone, temporal MTP
and causal waveform decoder on GPU 0. A scheduled step emits at most one
80 ms frame. If the next step needs text, the worker parks the request and
retains its KV, convolution, overlap and sampling state. Interruption and
request cleanup release that state without draining a background generator. The plugin
forwards only spoken text and style attributes. The client need not load a
Talker or execute a delegation.

```python
import asyncio
from pathlib import Path
from vllm_omni.entrypoints.duplex_omni import DuplexOmni
from vllm_omni.engine.duplex.events import AudioDelta, ErrorEvent

async def conversation(root, microphone, play):
    engine = DuplexOmni(
        model=str(Path(root) / "thinker"),
        deploy_config=str(Path("vllm_omni/deploy/llada3_live_speech.yaml").resolve()),
    )
    try:
        async with await engine.open_session(
            {"modalities": ["audio", "text"], "response_format": "pcm"}
        ) as session:
            async def receive():
                async for event in session.events():
                    if isinstance(event, AudioDelta):
                        play(event.audio, event.sample_rate_hz)
                    elif isinstance(event, ErrorEvent):
                        raise RuntimeError(str(event))

            receiver = asyncio.create_task(receive())
            try:
                async for pcm16, interrupt in microphone:
                    if interrupt:
                        await session.barge_in()
                    await session.append_audio(pcm16, format="pcm16", sample_rate_hz=16000)
            finally:
                await session.close()
                await receiver
    finally:
        engine.shutdown()
```

Supply mono PCM16 bytes at microphone cadence, including silence between
utterances. The plugin frames 6400 input samples per tick. Queue playback
without blocking the receiver. On explicit interruption also clear any
client-side playback queue. The server inserts one 400 ms silent control
tick and mutes the cancelled reply until its boundary while retaining
Thinker history. This does not rewind audio already played.

Set `LLADA_LIVE_SPEECH_ROOT` to the directory containing both checkpoints
to run the opt-in `test_llada3_live_speech_interrupt` regression.

### Concurrent speech sessions

Use `llada3_live_speech_batch.yaml` to open up to four sessions on one
`DuplexOmni` engine. Construct the engine once outside the conversation
handler and call `open_session` for each client. Close each session on
disconnect and call `engine.shutdown()` only after all clients have left.
The default speech profile still admits one session.

Stage 0 processes packed rows in order with separate KDA and MLA pages.
Stage 1 batches ready frames without waiting for slower clients. It captures
graphs for batch sizes 1 through 4 and masks left padding for unequal KV
lengths. Each request keeps its own RNG, waveform history and interrupt
epoch. Batched floating-point reductions may change sampled speech relative
to single-session execution.

### CUDA acceleration

The speech profile enables model-owned graphs on both stages with
`additional_config.llada_cuda_graphs`. Keep the engine in eager mode and
TP at one. To compare eager execution, set this flag to false on both
stages and retain `llada_hf_kernels: true` on Stage 0.

Stage 0 uses the vLLM BailingMoE V3 model and scheduler cache pages.
The parity path captures single-token decode and fixed KDA/MoE work in
the regular audio block. Variable-width MLA stays eager. The audio encoder
captures each of the nine exact history lengths. Duplex sends contiguous
FP32 Mel bytes without changing the client PCM protocol.

Stage 1 captures fixed decoder operations between KV appends and attention.
A worker keeps up to eight read-only speaker, language and style prefixes.
Generated tokens, sampling state, waveform overlap and per-turn KV belong
to the active stream. Clear queued playback on interruption even when
generation has already finished on the server.

Set `LLADA_LIVE_SPEECH_ROOT` and run `test_llada3_live_talker_graph_replay`
in the same test file to compare eager and graph PCM across turns.
