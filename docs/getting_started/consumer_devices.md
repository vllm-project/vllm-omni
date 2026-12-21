# Consumer devices (8 GiB and below)

vLLM-Omni is usually documented on data-centre GPUs. This page collects what has actually been
measured to fit on a single small consumer GPU, and how to run it.

All numbers below come from one machine, one configuration and one manual run: **1× RTX 3060 Laptop,
6 GiB (6144 MiB) of device memory, driver 617.42, vLLM 0.34.0**, with one sentence in, one reference
clip cloned, and `nvidia-smi` sampled during that run. The sampler trace was not retained in the
repository, so treat these as single-run observations rather than a reproducible benchmark; they are
a starting point for other 8 GiB cards, not a bound on what they can run.

Structured recipes record a minimum device memory per variant, and this page keeps to what one such
machine was measured to do. Anything a recipe does not bound is *not yet measured*, not unsupported,
so the absence of a number below is not evidence either way.

## A verified 6 GiB speech stack

Speech is the only modality that fits comfortably here. Two localhost services cover it: text to
speech from vLLM-Omni, and speech to text from vLLM itself, which already ships the audio encoder
path. Both memory figures were read from `nvidia-smi` during that single run while both servers were
under load.

| Role | Model | Weights | Latency measured |
| --- | --- | --- | --- |
| Text to speech | `OpenMOSS-Team/MOSS-TTS-Nano` | 0.31 GiB | 6.0 s for 5.5 s of audio (RTF ≈ 1.1) |
| Speech to text | `Qwen/Qwen3-ASR-0.6B` | 1.53 GiB + 0.58 GiB KV | 0.76 s for 7.9 s of audio (RTF ≈ 0.10) |

With both services up, `nvidia-smi` reports **3,212 MiB** while idle and peaks at **3,246 MiB** with
both serving, so ~2.8 GiB of the 6,144 MiB stays free for the desktop. The TTS figure is a short
sentence; longer prompts land closer to RTF 3 on this card. Sending both requests at the same time
costs latency on both sides, each a single sample: TTS 6.0 s → 9.2 s, speech to text 0.76 s → 0.89 s
(~17%).

### 1. Text to speech

```bash
vllm-omni serve OpenMOSS-Team/MOSS-TTS-Nano --omni --port 8123
```

The 100M talker plus the `MOSS-Audio-Tokenizer-Nano` codec load in about two minutes on a cold cache,
most of it downloading the codec. It is voice-cloned: `ref_audio` is required and must be an HTTP(S)
URL, a `file://` URI under `--allowed-local-media-path`, or a base64 data URL.

```bash
# data URL, so no extra flags are needed; supply your own 10-30 s reference clip
REF=$(base64 -w0 reference.wav)
curl -X POST http://localhost:8123/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d "{\"model\": \"OpenMOSS-Team/MOSS-TTS-Nano\",
       \"input\": \"Hello from a 6 GiB laptop.\",
       \"ref_audio\": \"data:audio/wav;base64,${REF}\",
       \"response_format\": \"wav\"}" --output reply.wav
```

The shipped deploy config `vllm_omni/deploy/moss_tts_nano.yaml` pins `max_num_seqs: 1`,
`gpu_memory_utilization: 0.3` and `enforce_eager: true`; it is the authoritative source for flags.

### 2. Speech to text

`/v1/audio/transcriptions` is not wired into the vLLM-Omni API server yet, so use the vLLM server for
the transcription model and point clients at a second port in the meantime:

```bash
vllm serve Qwen/Qwen3-ASR-0.6B --served-model-name qwen3-asr --port 8100 \
  --gpu-memory-utilization 0.55 --max-model-len 2048 --max-num-seqs 1 \
  --enforce-eager --trust-remote-code
```

```bash
curl -X POST http://localhost:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-asr",
       "messages": [{"role": "user", "content": [
         {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,'"$(base64 -w0 clip.wav)"'"}},
         {"type": "text", "text": "Transcribe the audio."}]}],
       "max_tokens": 256, "temperature": 0}'
```

The reply wraps the transcript in `<asr_text>…</asr_text>` and may prefix a detected language, so
strip both before handing the text to a user or to a downstream pipeline:

```text
language Chinese<asr_text>...</asr_text>
```

`--gpu-memory-utilization 0.55` is what the measured stack used with both services up; lower it if a
desktop or other workload shares the card, and prefer `--max-num-seqs 1` on cards this small.

## What does not fit

- **Image and video generation** is documented from 13 GiB up (the lowest entry is
  `flux-3-image-klein` in nvfp4), which no 6 GiB card can hold. Nothing below that has been measured.
- **Multi-stage audio models** need per-stage budgets. Qwen3-TTS-0.6B, for example, only starts on
  6 GiB when both stages are pinned explicitly, because the default single value cannot be shared
  across stages (the recipe's recorded 8 GiB minimum assumes the default single-value budget; the
  pinned overrides below bring it to 6 GiB):

  ```bash
  vllm-omni serve Qwen/Qwen3-TTS-12Hz-0.6B-Base --omni --port 8124 \
    --stage-overrides '{"0": {"gpu_memory_utilization": 0.62, "max_model_len": 2048},
                        "1": {"gpu_memory_utilization": 0.25, "max_model_len": 2048}}'
  ```

  Its 1.7B sibling does not fit at any setting tried on 6 GiB: weights alone take 4.11 GiB and the
  remaining memory is below the KV cache floor.
- **Apple Silicon and CPU** are not serving targets yet: MPS has no platform plugin, and the CPU
  platform only exists as a fallback for argument parsing. No recipe's recorded minimum is
  reachable from either.

## Reporting your own numbers

The numbers above are measurements, not recipe bounds. If you measure a model on a small card, record
it by adding `vram_minimum_gb` to its variant in `recipes/models/<vendor>/<model>.yaml`, and say what
the machine was so the next reader can tell whether it applies to them. The TTS and speech-to-text
numbers on this page were measured for this page and are not yet recorded in an in-tree recipe.
