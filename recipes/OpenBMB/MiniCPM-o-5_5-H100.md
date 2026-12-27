# MiniCPM-o 5.5 realtime duplex on NVIDIA H100

## Summary

OpenBMB MiniCPM-o 5.5 uses a streaming Thinker for turn decisions and text.
Start with the Thinker-only profile to check input processing. The speech
profile adds the Talker and causal vocoder on the same two GPUs.
This community recipe targets online serving
from a local checkpoint. Maintenance follows the MiniCPM-o model code.

## Supported model contract

| Task | Input | Output |
| --- | --- | --- |
| Realtime duplex | Mono 16 kHz PCM16 audio in one-second units, optionally paired with a video frame | Listen or Speak decisions and text |
| Realtime duplex with speech | Same input plus an optional reference WAV for the assistant voice | Text and mono 24 kHz PCM16 speech |

| Profile | H100 placement | Settings |
| --- | --- | --- |
| [Thinker](../../vllm_omni/deploy/minicpmo_5_5.yaml) | GPUs 0 and 1 | BF16, TP2, up to eight sessions |
| [Speech](../../vllm_omni/deploy/minicpmo_5_5_audio.yaml) | Thinker on GPUs 0 and 1, Talker on GPU 0, vocoder on GPU 1 | BF16 Thinker, TP2, up to eight sessions |

## References

- [OpenBMB model family](https://github.com/OpenBMB/MiniCPM-o)
- [Supported models](../../docs/models/supported_models.md)
- [Duplex API and session options](../../docs/serving/realtime_duplex_api.md#minicpm-o-55)
- [Shared interruption client](../../examples/online_serving/barge_in_client.py)

## Checkpoint and software

Set `MODEL_PATH` to a local snapshot of `openbmb/MiniCPM-o-5_5`. The configuration
must specify text model type `qwen3_5_moe_text` and 16x vision
downsampling. The tokenizer and processor must support duplex sessions.

| Component | Requirement |
| --- | --- |
| vLLM | A build providing `MiniCPMO5_5` in `vllm.model_executor.models.minicpmo5_5` |
| vLLM-Omni | A checkout containing both profiles above, with the CUDA runtime installed |
| Speech only | Causal StepAudio2 from `minicpmo-utils[tts]>=2.0.2`, a working WAV decoder and `assets/token2wav_causal_vocoder` under the checkpoint |

The stock vLLM 0.35.0 build lacks this model. Until a compatible release
is available, use a build containing [vLLM PR #76852](https://github.com/vllm-project/vllm/pull/76852).
The default CUDA image alone is insufficient. Check both installed versions
and run this import check in the serving environment before allocating devices.

```bash
python -m pip show vllm vllm-omni
python -c "from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5"
```

## Hardware and qualification

Both profiles target two 80 GB NVIDIA H100 GPUs on one host. The speech
profile sets `gpu_memory_utilization` to 0.67 for each Thinker rank,
0.15 for the Talker and 0.18 for the vocoder. When running multiple
instances, assign each instance a separate pair of visible GPUs.

On two 80 GB H100s, the original eager speech profile produced 24 kHz audio from
interleaved audio and video. A separate run on the same server completed
eight concurrent voice sessions with function calls and tool results.
The Thinker-only profile has configuration test coverage.

## Command

Run from the repository root. Use one profile at a time. Allow up to 30 minutes
for cold initialization. Reuse a writable FlashInfer cache across launches
with the same CUDA and GPU configuration.

```bash
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/flashinfer}"
```

```bash
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800 \
    --deploy-config vllm_omni/deploy/minicpmo_5_5.yaml
```

For speech, verify that StepAudio2 imports and the reference WAV decodes
before starting the three-stage profile. If your torchaudio build uses
TorchCodec, make sure it can load the FFmpeg shared libraries.

```bash
python -c "from stepaudio2 import Token2wav; import torchaudio; torchaudio.load('reference.wav')"
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800 \
    --deploy-config vllm_omni/deploy/minicpmo_5_5_audio.yaml
```

## Verification

Check readiness with `curl -fsS http://127.0.0.1:8099/health`. For text,
[open a duplex session](../../docs/serving/realtime_duplex_api.md#open-a-session)
using the served model name and `create_duplex_session_config(modalities=("text",))`.
Send a spoken question and inspect the response text when the model speaks.

For speech, run the shared client in a second terminal with the same
`MODEL_PATH`. Provide two mono 16 kHz PCM16 input files and a reference voice.
The MiniCPM-o 4.5 preset configures the shared audio transport.

```bash
python examples/online_serving/barge_in_client.py \
    --url ws://127.0.0.1:8099/v1/realtime --model "$MODEL_PATH" \
    --preset minicpmo_4_5 --ref-audio reference.wav \
    --question-wav question.wav --interrupt-wav follow_up.wav \
    --output-dir ./duplex_out
```

Check that spoken responses produce playable 24 kHz WAV files and that the
session closes. A Listen decision alone produces no waveform.
Repeat without `--ref-audio` to use the bundled `assets/ref_audio_en.wav`
or, when absent, `assets/ref_audio_zh.wav`. On explicit cancellation the
runner discards the interrupted request and starts a new epoch. Do not
assume that the old request's KV cache survives cancellation.

## Compare one stage at a time

The base profiles keep every stage eager. Set
`VLLM_USE_BREAKABLE_CUDAGRAPH=0` in the launching shell as shown above.
vLLM resolves the capture mode before stage workers inherit their YAML
environment. The benchmark sets the variable for the run.

For a manual comparison, copy
the speech YAML and change only the selected stage's `enforce_eager`
from `true` to `false`. For Stage 1, use the
[K-step overlay](../../vllm_omni/deploy/minicpmo_5_5_audio_kstep.yaml)
in the same directory for both runs. It selects 25 frames per step
and starts with only Stage 1 enabled. Set its `enforce_eager` to `true`
for the matching baseline.

| Stage | Capture boundary | What stays eager |
| --- | --- | --- |
| 0 · Thinker | Compiled `PIECEWISE` language model and steady streaming Whisper units | Canvas updates, variable frame grids and tool decisions. Keep `VLLM_USE_BREAKABLE_CUDAGRAPH=0`. Full graphs are rejected. |
| 1 · Talker | Native nonterminal K-step or decoder replay | Unsupported sampling and ineligible blocks can fall back. The base profile keeps single-frame scheduling. |
| 2 · Code2Wav | StepAudio2 DiT blocks at 25 codes plus lookahead | Short chunks, the final flush and HiFT. Set `additional_config.token2wav_float16: true` separately to try native FP16 Flow. Both comparison modes default to FP32. |

From the repository root, run the seed-55 synthetic test with PyTorch,
PyYAML and Pydantic 2. It uses three image/audio units, constrained
spoken and tool slots, two full chunks and a seven-code tail. On CPU,
the graph cases measure fallback. The synthetic audio is a numeric
fixture and cannot establish speech quality or checkpoint performance.

```bash
python -m benchmarks.minicpmo_5_5.bench_stage_cudagraph --draft-model --stage all --mode compare --iterations 10
```

Once the checkpoint and compatible vLLM build are available, run the
same sweep on two dedicated 80 GB GPUs. A local snapshot path also works.

```bash
python -m benchmarks.minicpmo_5_5.bench_stage_cudagraph --model openbmb/MiniCPM-o-5_5 --stage all --mode compare --iterations 10
```

Choose `--stage 0`, `1` or `2` to isolate a pair. Use `--mode eager`
or `graph` for a single run. Each JSON row excludes one warmup. Draft
latency covers a whole sequence. Checkpoint latency spans each one-second
input append through its processed event, including transport and all
stages. Checkpoint VRAM is device-wide usage sampled every 10 ms in MiB.
The draft reports the CUDA allocator peak or an empty map on CPU.

Check `actual_replay_count` before interpreting latency. Checkpoint
counts use rank zero of the selected stage. Stage 0 counts replayed
language pieces and forwards without replay, with Whisper replays
reported separately. Stage 1 counts K-step graph launches and eager
fallback calls in the frame loop. Stage 2 counts DiT calls during
streaming. The eager baseline has no fallback attempts. Compare all
samples and the last chunk, and check exact positions and function
calls. A missing comparison or absent calls in both runs produce
`null`. The checkpoint run requires a completed speech response within
16 input units. Hardware replay, speech parity and speedups remain
unverified for these opt-in profiles.

## Supported features

| Feature | Status |
| --- | --- |
| [Realtime duplex](../../docs/serving/realtime_duplex_api.md) | Both profiles use the realtime WebSocket endpoint |
| [Canvas positions and turn policy](../../docs/design/fullduplex.md#minicpm-o-55-duplex) | Unsliced frames, fixed slot protocol per session, sliding window off |
| Function calling | Declare tools at session creation and return each result before sending the next observation |
| Speech synthesis | Three-stage profile only, with a 4,096-position Talker budget per turn |
| Offline inference, HTTP chat completions and action capture | Outside these profiles |
