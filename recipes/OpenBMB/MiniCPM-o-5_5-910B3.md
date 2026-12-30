# MiniCPM-o 5.5 turn-based chat on four Ascend 910B3 NPUs

## Summary

- Vendor: OpenBMB
- Model: `openbmb/MiniCPM-o-5_5`
- Task: turn-based chat with text and streamed speech output
- Mode: online serving with the `turn` profile
- Hardware: 4x Ascend 910B3 (A2), 64 GiB each
- Maintainer: community; follows the MiniCPM-o model code

## When to use this recipe

Use it to serve MiniCPM-o 5.5 turn requests on A2 hosts. The default
[`minicpmo_5_5.yaml`](../../vllm_omni/deploy/minicpmo_5_5.yaml) targets
80 GB GPUs. On 64 GiB 910B3 cards its duplex profile runs out of memory at
startup. Its turn profile fits on two cards with less than 0.4 GiB to spare
and serves a quarter to just over a third of this file's throughput, as
shown under [Qualification evidence](#qualification-evidence). Realtime
duplex speech on two 910B2 NPUs is covered by the
[910B2 recipe](MiniCPM-o-5_5-910B2.md).

## Supported model contract

| Task | Input | Output |
| --- | --- | --- |
| Turn chat | Text, image or audio in a chat completion | Text |
| Turn chat with speech | Same input, `modalities: ["text", "audio"]` | Text and 24 kHz speech, streamed |

| Profile | 910B3 placement | Settings |
| --- | --- | --- |
| [A2 turn](../../vllm_omni/deploy/minicpmo_5_5_a2.yaml) | Thinker on devices 0 and 1, Talker on device 2, Code2Wav replicas on devices 2 and 3 | BF16, Thinker TP2, Thinker and Talker decode graphs, Code2Wav NPU CFM graphs, 16 sequences per stage |

The file changes only the `turn` profile of
[`minicpmo_5_5.yaml`](../../vllm_omni/deploy/minicpmo_5_5.yaml). Set
`VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn`. Other session modes resolve
before the A2 overlay is applied and get an unintended layout.

## References

- [OpenBMB model family](https://github.com/OpenBMB/MiniCPM-o)
- [Supported models](../../docs/models/supported_models.md)
- [Turn-based speech](../../docs/serving/realtime_duplex_api.md#minicpm-o-55)
- [NPU installation guide](../../docs/getting_started/installation/npu/npu.inc.md)

## Hardware

- Accelerator: Ascend 910B3, 64 GiB HBM per device
- Devices: 4 of the 8 on an Atlas 800T A2 host
- Interconnect: HCCS within the host
- Qualification scope: runtime-qualified for the `turn` profile only

## Software environment

| Component | Version |
| --- | --- |
| OS | Linux aarch64, container `quay.io/atlas-ci/vllm-ascend:v0.36.0` |
| Python | 3.12.13 |
| CANN | 9.3.0.P036 |
| torch / torch-npu | 2.13.0 / 2.13.0.post1 |
| vLLM / vLLM-Ascend | 0.36.0 / `3f7a35b5c` |
| vLLM-Omni | Commit `04e65ff07` plus this deployment (tested tree `c7cdd449`) |
| Checkpoint | ModelScope `OpenBMB/MiniCPM-o-5_5` `master`, downloaded 2026-12-30, `config.json` SHA-256 `c4be68bf9f475e26…` |

## Command

Run from the repository root with four visible devices. From the first vLLM
log line to the API server accepting requests took about 6 to 9 minutes in
our runs. Code2Wav captures an NPU graph the first time it sees
a new batch shape, so the first requests on a fresh server and the first burst
at each higher concurrency are slower. On a fresh server the first two speech
requests took 4.7 s and 4.1 s to the first audio packet, and later ones about
1.0 s. Warm the server up at the concurrency you plan to serve.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn \
  vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
  --deploy-config vllm_omni/deploy/minicpmo_5_5_a2.yaml \
  --stage-init-timeout 1800 --init-timeout 1800
```

## Verification

Ask for speech output:

```bash
curl -s http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "'"$MODEL_PATH"'",
  "messages": [{"role": "user", "content": "Say: The sun is shining brightly today."}],
  "modalities": ["text", "audio"]
}'
```

The response holds the sentence as text and a base64 WAV at 24 kHz.

## Qualification evidence

All results come from physical devices 0-3 of one Atlas 800T A2 host, with
the command above, the default single API server and a fresh server for each
layout.

- **Workload:** `vllm bench serve --omni --dataset-name seed-tts --backend
  openai-chat-omni` with text and audio output. The prompts were 160 English
  sentences in the Seed-TTS `meta.lst` format with one English reference
  voice, not the official Seed-TTS test set. Compare these numbers only with
  runs on the same prompts.
- **Method:** each level ran 10 prompts per concurrent request after two
  warmup requests, cycling the prompts above concurrency 16. Concurrency 8
  and 32 ran three times on the same server, and the tables show the mean.
- **Quality guard:** every run completed with no failed request, a 100%
  streaming continuity rate and a P99 audio underrun of 0 s, so playback
  never stalled after the first packet. The RTF includes the time to first
  packet, which dominates for these short clips, so an RTF above 1.0 reflects
  queueing before the first packet rather than stalled playback.

| Concurrency | Audio TTFP mean / P99 (s) | Audio RTF | Requests/s |
| --- | --- | --- | --- |
| 1 | 1.19 / 1.23 | 0.39 | 0.63 |
| 4 | 1.71 / 1.92 | 0.58 | 1.88 |
| 8 | 2.09 / 2.48 | 0.74 | 2.95 |
| 16 | 3.11 / 4.07 | 1.33 | 3.29 |
| 32 | 3.92 / 6.89 | 1.52 | 5.70 |
| 64 | 7.68 / 12.59 | 2.87 | 6.05 |

The same prompts on other layouts of the same host:

| Layout | Devices | Requests/s at concurrency 8 / 32 | Audio TTFP mean at 8 (s) | Peak HBM per device (GiB) |
| --- | --- | --- | --- | --- |
| This file | 0-3 | 2.95 / 5.70 | 2.09 | 42.8, 42.8, 42.6, 40.8 |
| This file with one Code2Wav replica on device 3 | 0-3 | 1.94 / 3.23 | 2.50 | 42.7, 42.6, 7.4, 42.7 |
| Default `minicpmo_5_5.yaml`, `turn` profile | 0, 1 | 0.77 / 2.07 | 7.44 | 45.5, 63.6 |

The default layout ran concurrency 32 once. Peak HBM includes about 3.4 GiB
of idle usage per device. The second Code2Wav replica raises throughput 1.52x
at concurrency 8 and 1.76x at concurrency 32. At concurrency 8 the median
Thinker and Talker stage times change by less than 4% between one and two
replicas, while the median Code2Wav stage time drops by a third, so Code2Wav
limits turn throughput on A2.

Whisper large-v3 transcripts of all 160 prompts at concurrency 8 had a word
error rate of 0.72% with this file and 0.50% with the default layout, 13 and 9
errors in 1818 words. Half of them are "7 o'clock" for "seven o'clock". On 40
of the prompts, two runs gave 7 and 4 errors with this file and 3 and 5 with
the default layout, so the gap is within run-to-run variation.

A 123-word passage, about 37 s of speech, also streamed with no underrun. Over
three runs the first audio arrived after 3.2 to 3.3 s at concurrency 1 and
4.9 to 5.5 s at concurrency 8. All 11 saved clips were transcribed from the
first sentence to the last, and most of their word errors are spellings such
as "harbor" for "harbour".

Speech much longer than that degrades. A reply that speaks for 70 s, and a
245-word passage read through the benchmark, both become unintelligible after
35 to 45 s, and no output ran past 70.16 s of audio, well under the 2048 codec
frames, about 82 s, that the Talker's resolved sampling allows. Both reproduce
on the default `minicpmo_5_5.yaml` with everything eager, so this file is not
the cause. Keep a single reply within about half a minute of speech.

A short streamed text-to-speech request returned the requested sentence with
2.12 s of 24 kHz audio, and its first audio chunk arrived after 0.99 s.

## Supported features

| Feature | Status |
| --- | --- |
| [Turn-based chat and speech](../../docs/serving/realtime_duplex_api.md#minicpm-o-55) | Supported with `VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn` |
| Thinker and Talker decode graphs | `FULL_DECODE_ONLY`, capture sizes 1, 2, 4, 8 and 16 |
| Code2Wav | Two replicas with NPU CFM graphs and reference routing |
| Realtime duplex and Thinker-only profiles | Not qualified with this file; see the [910B2 recipe](MiniCPM-o-5_5-910B2.md) for duplex speech |
| Offline inference | Exercised only by the A2 test this change adds, run locally and not yet in project CI; no qualified command here |
