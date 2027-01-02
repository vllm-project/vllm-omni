# LLaDA3.0-Live continuous speech

Install vLLM-Omni with vLLM 0.36.0 and set `MODEL_ROOT` to the local
checkpoint containing both `thinker/` and `talker/`. All native profiles use
vLLM's BailingMoE V3 decoder. The native Talker reads config.json,
tokenizer.json and model.safetensors directly from talker/. Neither stage
executes checkpoint code or requires a checkout of the reference model.

```bash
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

- `llada3_live_thinker_only.yaml` runs greedy AR with a 32768-token
  engine limit. The standalone example caps its session at 4096 tokens.
- `llada3_live_duplex.yaml` enables the text-only Duplex Plugin with a
  4096-token limit. The speech profiles below use the same context limit.

The final im_end of each block is computed on the next input. Keep prefix
caching and async scheduling disabled to preserve audio and token history.

The session has a fixed context limit. Start a new session before exhaustion.
No automatic history truncation, speculative decoding or delegation execution
is enabled.

## Native two-stage Duplex session

Use `llada3_live_speech.yaml` with the local checkpoint. The Thinker runs on Stage 0. Stage 1 owns the codec backbone, temporal MTP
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
        async with await engine.open_session({"modalities": ["audio", "text"], "response_format": "pcm"}) as session:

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

Stage 0 sends the entire packed batch to vLLM's BailingMoE V3 decoder.
vLLM handles KDA, MLA, fused MoE and all decoder cache pages. BF16
rounding can change greedy tokens, turn boundaries and subsequent replies
relative to the reference model.

Stage 1 batches ready frames without waiting for slower clients. It captures
graphs for batch sizes 1 through 4 and masks left padding for unequal KV
lengths. Each request keeps its own RNG, waveform history and interrupt
epoch. Batched floating-point reductions may change sampled speech relative
to single-session execution.

### CUDA acceleration

The speech profiles use vLLM CUDA graphs for Bailing decode and piecewise
graphs for prefill. To run Bailing eagerly, set `enforce_eager: true` on
Stage 0. This leaves the audio encoder graphs enabled.

`additional_config.llada_cuda_graphs` controls audio encoder graphs on
Stage 0 and Talker graphs on Stage 1 independently. The audio encoder
captures each of the nine exact history lengths. Duplex sends contiguous
FP32 Mel bytes without changing the client PCM protocol.

Stage 1 captures fixed decoder operations between KV appends and attention.
A worker keeps up to eight read-only speaker, language and style prefixes.
Generated tokens, sampling state, waveform overlap and per-turn KV belong
to the active stream. Clear queued playback on interruption even when
generation has already finished on the server.

Set `LLADA_LIVE_SPEECH_ROOT` and run `test_llada3_live_talker_graph_replay`
in the same test file to compare eager and graph PCM across turns.

### Experimental fixed-slot Talker

Select `llada3_live_speech_slots.yaml` to use four Stage 1 slots. The
worker preallocates about 188 MiB per slot for backbone, MTP and waveform
KV in FP32, plus convolution histories and graph buffers. Each non-tail
batch replays one graph, with independent request RNGs and 50 uniforms per
residual codebook. Batches containing a tail split at codec-0 sampling so
EOS rows do not advance acoustic state. KV compaction retains the speaker
prefix and 32 recent MTP frames. Waveform attention uses a 72-frame window.

On CUDA this profile enables two independent Stage 1 options in
`additional_config`. Set both to `false` for the original slot implementation.

- `llada_fused_mtp` fuses embedding lookup, conditioning and RMSNorm
  before the merge projection. It combines Q/K normalization, interleaved
  RoPE and slot writes, then applies the sigmoid gate inside attention.
  Prefix prefill still uses the reference layers.
- `llada_streaming_wave` packs the LLaDA speech decoder weights into
  Qwen3-TTS's `StreamingCodecDecoder` in FP32. It folds the input projections
  and LayerScale and reuses the streaming convolution kernels. The optimized
  decoder owns the waveform ring and convolution histories. The worker also
  keeps the eager decoder weights for fallback.

Long sampled utterances can diverge from the segmented graph profile.
Keep the original speech profiles for exact regression comparisons.

### Experimental BF16 codec backbone

Select `llada3_live_speech_paged.yaml` on a single CUDA worker with vLLM
0.36 FlashAttention support. This enables `llada_paged_codec` alongside
the existing MTP and waveform optimizations. Use
`llada3_live_speech_slots.yaml` for the FP32 baseline.

The 28-layer codec backbone runs vLLM's `Qwen3Model` and codec head in
BF16. The acoustic predictor and waveform decoder stay in FP32. A separate
forward context keeps these layers out of the Thinker's cache registry.
Stage 1 reserves eight 64-token pages per active slot, one guard page
per slot for the masked sentinel and a scratch slot for speaker prefill.
The worker supplies block tables and write positions to vLLM. It manages
page lifetime locally because only generated frames advance the codec.
The outer scheduler cannot evict or share those pages. Compaction rotates
retained keys before the next decode, as in the FP32 path.

Changing precision can change sampled codes and subsequent waveform
feedback even with the same seed. Compare fixed input histories when
checking numerical drift. For a local checkpoint, set
`LLADA_LIVE_SPEECH_ROOT` and run `test_paged_codec_ragged_decode` in
`tests/model_executor/models/llada3_live/test_speech_slots.py`.

### Concurrent speech sessions and CUDA graph sizes

Choose `llada3_live_speech_paged_8.yaml`, `llada3_live_speech_paged_16.yaml`
or `llada3_live_speech_paged_32.yaml` for 8, 16 or 32 sessions on one
CUDA worker. For a custom capacity, align `duplex_session.max_sessions`
with `max_num_seqs` on both stages. Stage 1 allocates KV and waveform
state for every slot even when the largest graph is smaller. Check GPU
memory headroom before increasing capacity.

Graph sizes count **ready rows in one step**. The 16- and 32-session
profiles capture powers of two up to the configured capacity.

- The Thinker uses vLLM's native BailingMoE V3. Stage 0's
  `compilation_config.decode_cudagraph_capture_request_sizes` selects
  total row counts and nonzero leading decode counts for auxiliary
  `chunk_kda` graphs. Only exact packed layouts replay. Other layouts
  use native KDA without padding recurrent state.
- The Talker uses Stage 1's `additional_config.llada_talker_graph_sizes`.
  For example, 23 ready rows in the 32-session profile replay as
  16 + 4 + 2 + 1 in input order. Any remainder below the smallest
  bucket runs eagerly. Set the list to `[]` to keep slots and disable
  their graphs. Omitting it captures widths 1 through 8 and powers of
  two above 8, up to the slot count.

### Optional batch invariance

The default profile allows BF16 rounding to vary with batch composition.
For a vLLM version and backend that support batch invariance, set
`VLLM_BATCH_INVARIANT=1` before launching the engine. This process-wide
option leaves KDA execution to vLLM and skips the auxiliary KDA graphs.
It does not guarantee identical sampled speech.

vLLM 0.36.0 rejects this option for Bailing's `GDN_ATTN` backend.
Leave the variable unset on that version. LLaDA Live does not override
the backend check or provide a separate implementation.

On a supported backend, set `LLADA_LIVE_MODEL` to the Thinker directory
and `LLADA_LIVE_WAV` to a 16 kHz mono PCM16 recording of at least four
seconds. Run `test_llada3_live_batch_consistency` in
`tests/e2e/offline_inference/test_llada3_live.py` with the flag enabled
to compare greedy decisions and token histories at concurrency 1, 4 and 8.

### Reference checks

For test-only comparisons, add the [official HF checkout](https://github.com/inclusionAI/LLaDA3.0-Live/tree/978590d/hf)
to `PYTHONPATH`. The optional `test_hf_continuous_parity` compares prompt
construction and cache updates under forced tokens. With `LLADA_LIVE_MODEL`
and `LLADA_LIVE_WAV` set, `test_llada3_live_greedy` checks exact per-block
outputs against HF. This strict diagnostic can fail when native BF16
decoding diverges. Use `test_llada3_live_speech_interrupt` for native
continuous conversation and interruption coverage.
