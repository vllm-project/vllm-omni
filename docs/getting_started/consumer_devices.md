# Consumer devices (8 GiB and below)

vLLM-Omni is usually documented on data-centre GPUs. This page collects configuration notes for
running speech models on small consumer GPUs. It reports no benchmark results or measured latency or
memory-fit figures. It is a starting point for experimenting on such a card, not a guarantee that a
model fits: memory use and latency depend on the model, prompt length, precision and what else is
using the card. Measure on your own hardware.

Structured recipes record a minimum device memory per variant. Anything a recipe does not bound is
*not yet measured*, not unsupported, so the absence of a number here is not evidence either way.

## A small speech stack

Two localhost services cover speech: text to speech from vLLM-Omni, and speech to text from vLLM
itself, which ships the audio encoder path. The text-to-speech command uses MOSS-TTS-Nano and the
memory budget shipped in its deploy config; the speech-to-text command passes a starting budget,
not a measured bound. Lower `--gpu-memory-utilization` further if the card is shared with a desktop,
and expect to tune budgets for your model and prompt lengths.

### 1. Text to speech

```bash
vllm-omni serve OpenMOSS-Team/MOSS-TTS-Nano --omni --port 8123
```

It is voice-cloned: the inline request below requires `ref_audio`, which must be an HTTP(S) URL, a
`file://` URI under `--allowed-local-media-path`, or a base64 data URL.

The examples send the JSON body over stdin rather than as a command-line argument, because a
base64-encoded 10-30 s clip can exceed Linux's per-argument size limit.

```bash
# data URL, so no extra flags are needed; supply your own 10-30 s reference clip
REF=$(base64 -w0 reference.wav)
curl -X POST http://localhost:8123/v1/audio/speech \
  -H "Content-Type: application/json" \
  --data-binary @- --output reply.wav <<EOF
{
  "model": "OpenMOSS-Team/MOSS-TTS-Nano",
  "input": "Hello from a small consumer GPU.",
  "ref_audio": "data:audio/wav;base64,${REF}",
  "response_format": "wav"
}
EOF
```

The shipped deploy config `vllm_omni/deploy/moss_tts_nano.yaml` pins `max_num_seqs: 1`,
`gpu_memory_utilization: 0.3` and `enforce_eager: true`; it is the authoritative source for flags.
Its comment records that the AR LM plus codec fit in about 2 GiB on the 24 GiB card it was verified
on; that is a planning hint, not a bound for every card or prompt length.

### 2. Speech to text

`/v1/audio/transcriptions` is not wired into the vLLM-Omni API server yet, so use the vLLM server for
the transcription model and point clients at a second port in the meantime:

```bash
vllm serve Qwen/Qwen3-ASR-0.6B --served-model-name qwen3-asr --port 8100 \
  --gpu-memory-utilization 0.55 --max-model-len 2048 --max-num-seqs 1 \
  --enforce-eager --trust-remote-code
```

```bash
AUDIO=$(base64 -w0 clip.wav)
curl -X POST http://localhost:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data-binary @- <<EOF
{
  "model": "qwen3-asr",
  "messages": [{"role": "user", "content": [
    {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,${AUDIO}"}},
    {"type": "text", "text": "Transcribe the audio."}]}],
  "max_tokens": 256,
  "temperature": 0
}
EOF
```

The reply may prefix a detected language and insert `<asr_text>` before the transcript. Strip the
language prefix and the `<asr_text>` marker before handing the text to a user or to a downstream
pipeline (a trailing `</asr_text>` should also be removed if one appears):

```text
language Chinese<asr_text>...
```

`--gpu-memory-utilization 0.55` is a starting budget, not a measured bound; lower it if a desktop or
other workload shares the card, and prefer `--max-num-seqs 1` on cards this small. If both services
serve at the same time they share the card, so expect latency on both sides to rise, especially for
longer TTS prompts.

## Multi-stage audio models

Some audio models run as more than one stage. On a multi-stage pipeline, a flat
`--gpu-memory-utilization` is rejected when it would override more than one stage, so use
`--stage-overrides` (or the deploy YAML) to set each stage's budget; per-stage values always win
over global flags. See the [CLI guide](../cli/serve.md) and
[stage configuration guide](../configuration/stage_configs.md). The values below are illustrative;
choose budgets for your card and measure them:

```bash
vllm-omni serve Qwen/Qwen3-TTS-12Hz-0.6B-Base --omni --port 8124 \
  --stage-overrides '{"0": {"gpu_memory_utilization": 0.5},
                      "1": {"gpu_memory_utilization": 0.25}}'
```

Leave `max_model_len` at the shipped defaults: the codec stage must cover the accumulated reference
and output stream, so lowering it caps the usable duration. Larger multi-stage variants need
correspondingly more memory; check the recipe and model card before serving. No fit for a
multi-stage model on a specific small card is recorded here.

## What the repository records

- **Structured image and video recipes** record a minimum from 13 GiB up (the lowest entry is
  `flux-3-image-klein` in nvfp4). Free-form prose recipes can report lower peaks for specific
  configurations. No sub-8 GiB peak or fit measurement is recorded for those modalities.
- **Apple Silicon and CPU** are not covered by this guide. Apple Silicon has no MPS platform
  plugin. CPU is selected only for explicitly configured `devices: "cpu"` stages, not as an
  auto-detected serving target.
- **Sub-8 GiB measurements**: no raw measurement records are committed for the configurations on
  this page yet. Treat the budgets above as starting points, not verified bounds.

## Adding a measurement

If you measure a model on a small card, add `vram_minimum_gb` to its variant in
`recipes/models/<vendor>/<model>.yaml`, include the machine, driver, vLLM version and exact command,
and retain the raw outputs (logs, sampler traces, benchmark scripts) alongside the PR so the number
can be reproduced.
