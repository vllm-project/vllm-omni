# MiniCPM-o 5.5 duplex speech on one NVIDIA RTX PRO 6000

## Summary

- Vendor: OpenBMB
- Model: `openbmb/MiniCPM-o-5_5`
- Task: Realtime spoken dialogue with optional video input
- Mode: Online serving over the realtime WebSocket endpoint
- Hardware: 1x NVIDIA RTX PRO 6000 Blackwell 96GB
- Maintainer: Community

## When to use this recipe

Use this [speech profile](MiniCPM-o-5_5-RTX-PRO-6000.yaml) to run the BF16
Thinker, the Talker and the causal vocoder on a single 96 GB card. It serves
up to two sessions. For more sessions, use the
[two-GPU H100 recipe](MiniCPM-o-5_5-H100.md). For text only on one card, see
[`thinker_tp1`](../../docs/serving/realtime_duplex_api.md#minicpm-o-55).

## Supported model contract

| Item | Value |
| --- | --- |
| Input | Mono 16 kHz PCM16 audio in one-second units, optionally with one video frame per second |
| Output | Text and mono 24 kHz PCM16 speech |
| Context limit | 98,304 tokens per session, about 18 minutes of audio with 1 fps video |
| Sessions | Two. The 4 GiB KV cache holds 200,791 tokens, but two full contexts at once were not tested |

The profile places every stage on GPU 0 without tensor parallelism:

| Stage | Precision | Memory settings |
| --- | --- | --- |
| Thinker | BF16 | 66.7 GiB after loading and a 4 GiB KV cache |
| Talker | BF16 | 0.8 GiB after loading and a 1 GiB KV cache, 4,096 tokens per turn |
| Vocoder | FP16 Flow with 10 steps, FP32 HiFT | 1.5 GiB after loading, CUDA graphs off |

## References

- [Model card](https://huggingface.co/openbmb/MiniCPM-o-5_5)
- [Duplex API and session options](../../docs/serving/realtime_duplex_api.md#minicpm-o-55)
- [Realtime client example](../../examples/online_serving/minicpmo/README.md)
- [MiniCPM-o 5.5 roadmap](https://github.com/vllm-project/vllm-omni/issues/13382)

## Hardware

- Accelerator: NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB
- Number of devices: 1
- Qualification scope: one and two concurrent sessions with the bundled voice,
  and one session with video run to the context limit. Video in both sessions
  was not tested

## Software environment

- OS: Ubuntu 24.04
- Python: 3.12.11
- Driver / runtime: 595.112.13, CUDA 13.2
- PyTorch: 2.14.0+cu132
- vLLM version: 0.36.0
- vLLM-Omni version or commit: measured at `5815cb316` with
  [PR #13375](https://github.com/vllm-project/vllm-omni/pull/13375). On `main`
  at `0ab1b4de7`, this profile resolves to the same settings but was not rerun
- Checkpoint: `openbmb/MiniCPM-o-5_5` at `360ce87c`, including
  `assets/token2wav_causal_vocoder`

Speech also needs FFmpeg and these packages. `--no-deps` avoids conflicting
pins in `minicpmo-utils`.

```bash
uv pip install step-audio2==1.0.0
uv pip install --no-deps minicpmo-utils==2.0.7
uv pip install --no-deps --reinstall s3tokenizer==0.3.0
```

## Command

Run from the repository root. The first launch compiles FlashInfer kernels and
took 12 minutes in the test. Later launches with the same cache took three to
four. `nvcc` and `ninja` must be on `PATH`.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/flashinfer}"
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
    --host 127.0.0.1 --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800 \
    --deploy-config recipes/OpenBMB/MiniCPM-o-5_5-RTX-PRO-6000.yaml
```

## Verification

Record a short question as a mono 16 kHz PCM16 WAV file, then run the client in
a second shell with the same `MODEL_PATH`.

```bash
python examples/online_serving/minicpmo/realtime_duplex_demo.py \
    --url "ws://127.0.0.1:8099/v1/realtime?duplex=1" --model "$MODEL_PATH" \
    --input-wav question.wav --ref-audio "$MODEL_PATH/assets/ref_audio_en.wav" \
    --modalities audio,text --temperature 0 --require-audio \
    --final-create-response --tail-silence-s 8 --output-dir ./duplex_out
```

Run the client twice after each launch. The first run can end without audio,
likely because the vocoder is still compiling. For "What is the capital of
France?" the second run returned "The capital of France is Paris." and a
playable `output.wav`.

## Notes

Measured with this profile on the hardware above, using synthesized English
questions sent in real time and the bundled voice:

| Metric | One session | Two sessions |
| --- | ---: | ---: |
| Turns answered | 24 of 24 | 24 of 24 |
| First audio after the end of speech, p50 / p95 | 1.1 s / 2.1 s | 1.9 s / 2.4 s |
| Processing time per one-second unit while speaking, p50 / p95 | 0.47 s / 0.63 s | 0.53 s / 0.97 s |

- First audio: The model listens in one-second units and decides when to
  answer, which accounts for most of the delay.
- Two sessions: This is the practical limit. After many voice changes, a second
  run took 0.81 s / 1.15 s per one-second unit, with first audio at 2.2 s / 2.7 s.
- Warmup: The first spoken answer after a launch took 14 seconds, likely
  because the vocoder compiles on first use. Send a spoken question before
  real traffic.
- Pauses: Playback paused once for 4.9 seconds in the 24 single-session turns,
  likely because of a new input shape.
- Playback: Buffer about 0.8 seconds of audio to cover the other late packets.
- Memory usage: 83.6 GiB at peak in the context-limit run, with a second
  session for the first 15.5 minutes. In a separate run, 12 reference lengths
  followed by one-session and two-session turns raised it to 89.1 GiB, and it
  was still rising. PyTorch keeps freed blocks, so monitor
  memory and restart the server if it nears the card's limit.
- Context limit: The audio and video session reached 98,304 tokens after 18.5
  minutes. The server returned `context_length_exceeded` and closed that
  session. A new session opened afterwards answered normally.
- Key flags: Keep `tts_causal_cuda_graphs: false`. With graphs on, replies
  start without the compile pause, but each new reply or reference length adds
  graph memory. The vocoder stage ran out of memory after 10 minutes.

## Supported features

| Feature | Status |
| --- | --- |
| [Realtime duplex](../../docs/serving/realtime_duplex_api.md) | Text and speech output from audio, or from audio with 1 fps video |
| [Custom reference voice](../../docs/serving/realtime_duplex_api.md#minicpm-o-55) | Tested with the bundled English voice trimmed to 12 lengths from 4.0 to 8.4 s. New lengths can pause playback |
| Function calling, HTTP chat completions and offline inference | Not tested with this profile |
