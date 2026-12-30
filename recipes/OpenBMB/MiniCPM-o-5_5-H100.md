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

On two 80 GB NVIDIA H100 GPUs, use one of the TP2 launch commands below.
Both profiles shard the Thinker across the two GPUs and enable multimodal
profiling with a 98,304-token context. Without either selector the
[default deployment](../../docs/serving/realtime_duplex_api.md#minicpm-o-55)
places the full BF16 Thinker on GPU 0 and skips multimodal profiling.
Its memory headroom on an 80 GB H100 has not been verified.

The TP2 speech profile sets `gpu_memory_utilization` to 0.67 for each
Thinker rank, 0.15 for the Talker and 0.18 for the vocoder. The Talker's
explicit 4 GiB KV cache takes precedence over automatic cache sizing.
The Talker uses CUDA graphs for decode while the Thinker and FP32 vocoder
run in eager mode. When running multiple instances, assign each instance
a separate pair of visible GPUs.

The current TP2 speech profile has not been verified on two 80 GB H100s.
The earlier run predates Talker ngram decoding, CUDA decode graphs, the
4 GiB KV cache and the 13-frame opening block.

On two 80 GB H100s, the speech profile at `133588dc5` completed five
two-turn audio sessions with the bundled voice. In each of two batches
of eight concurrent tool-enabled sessions, seven function names matched,
five calls also matched the arguments, and one session asked for
clarification. The Thinker-only profile returned text from interleaved
audio and video input.

## Command

Run from the repository root. Use one profile at a time. Allow up to 30 minutes
for cold initialization. Reuse a writable FlashInfer cache across launches
with the same CUDA and GPU configuration.

```bash
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/flashinfer}"
```

```bash
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker \
    vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800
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

## Supported features

| Feature | Status |
| --- | --- |
| [Realtime duplex](../../docs/serving/realtime_duplex_api.md) | Both profiles use the realtime WebSocket endpoint |
| [Canvas positions and turn policy](../../docs/design/fullduplex.md#minicpm-o-55-duplex) | Unsliced frames, fixed slot protocol per session, sliding window off |
| Function calling | Declare tools at session creation and return each result before sending the next observation |
| Speech synthesis | Three-stage profile only, with a 4,096-position Talker budget per turn |
| Offline inference, HTTP chat completions and action capture | Outside these profiles |
