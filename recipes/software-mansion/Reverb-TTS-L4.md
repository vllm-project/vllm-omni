# Reverb-TTS — L4

> Offline and online text-to-speech in seven languages, with preset voices and voice cloning

## Summary

- Vendor: Software Mansion
- Model: `software-mansion/Reverb-TTS`, release tag `v1.0.0`, fp16 weights
- License: the model weights are CC BY-NC 4.0, for non-commercial use only, with attribution. The code is Apache-2.0.
- Task: Text-to-speech in German, English, Spanish, French, Italian, Polish and Portuguese
- Mode: Offline inference and online serving through `/v1/audio/speech`
- Hardware: 1x NVIDIA L4 24 GB; the server peaked at 3,308 MiB with 8 concurrent requests
- Maintainer: Community

## When to use this recipe

Reverb-TTS is a 297M-parameter OmniVoice, pruned and distilled so it needs no
classifier-free guidance. vLLM-Omni serves it with `ReverbPipeline`: one
diffusion stage that keeps OmniVoice's front end (reference preparation,
Whisper transcription, long-text chunking, output post-processing) and audio
codec, and runs Reverb's sampler, 8 main passes then 2 polish passes over a
prompt prefix that is computed once per batch.

Do not use the weights commercially: their CC BY-NC 4.0 license allows
non-commercial use only.

## Supported model contract

| Task | Speech API | Offline prompt |
| --- | --- | --- |
| Preset voice | `voice` | `"voice"` |
| Voice cloning | `ref_audio`, optional `ref_text`, or an uploaded `voice`; `language` required | `multi_modal_data` audio and optional `ref_text`, as in the OmniVoice script; `lang` required |
| Language | `language` | `lang` |

| Input | Contract |
| --- | --- |
| Language | `de`, `en`, `es`, `fr`, `it`, `pl`, `pt`, as a code or an English name (`en` or `English`). Defaults to the preset voice's language. Other languages, including Chinese and `Auto`, are rejected. |
| Text | Written out as words (numbers, dates, money, units) by Verbalis in the target language, as Reverb's training transcripts were. Needs `vllm-omni[reverb]`; without it, send written-out text with `prepare_text` false. |
| Reference audio | One recording. The model card recommends 3 to 10 seconds of clean speech from one speaker with a word-for-word transcript. Without `ref_text`, Whisper transcribes it. |
| Rejected | `instructions` (no voice design), a preset voice together with reference audio, `temperature`, quantized (int8, int4) checkpoints |
| `seed` | Integer in `[0, 2**63)`. The same seed and input give the same take, except that in bf16 a batch with requests of other lengths can change it; chunk `k` of a long text uses `seed + k`. |
| `num_inference_steps` | Main sampler passes, default 8. The two polish passes are fixed. |

| Output | Value |
| --- | --- |
| Audio | Mono, 24 kHz, returned whole (no streaming) |

The 16 preset voices are the release's `voices/*.json` files.
`GET /v1/audio/voices` lists them on a running server.

| Language | Preset voices |
| --- | --- |
| German | `de_female_standard`, `de_male_standard` |
| English | `en_female_narrator`, `en_female_whisper`, `en_male_angry`, `en_male_narrator_1`, `en_male_narrator_2` |
| Spanish | `es_male_standard_1`, `es_male_standard_2` |
| French | `fr_female_standard`, `fr_male_standard` |
| Italian | `it_male_expressive`, `it_male_standard` |
| Polish | `pl_male_standard` |
| Portuguese | `pt_female_standard`, `pt_male_standard` |

A voice can speak any of the seven languages; set `language` to the language
of the text.

## References

- [Hugging Face model](https://huggingface.co/software-mansion/Reverb-TTS)
- [Reference package `reverb-tts`](https://github.com/software-mansion-labs/Reverb-TTS)
- [Verbalis](https://github.com/software-mansion-labs/Verbalis)
- [Offline text-to-speech examples](../../examples/offline_inference/text_to_speech/README.md#reverb-tts)
- [Online text-to-speech examples](../../examples/online_serving/text_to_speech/README.md#reverb-tts)
- [Speech API](../../docs/serving/speech_api.md#reverb-tts)
- [Deploy config](../../vllm_omni/deploy/reverb_tts.yaml)

## Requirements

```bash
pip install 'vllm-omni[reverb]'
```

From a source checkout, use `pip install -e '.[reverb]'`. The `reverb` extra
installs Verbalis. Voice cloning needs
`transformers>=5.3.0`, as for OmniVoice.

The first load downloads the whole repository, about 6 GB with its fp32,
quantized and ExecuTorch variants. The pipeline then reads only the `v1.0.0`
fp16 weights (0.6 GB), the tokenizer and the preset voices, and the audio codec
from `eustlb/higgs-audio-v2-tokenizer` at a pinned revision. The repository's
root `config.json` names the `ReverbModel` architecture, which routes it to the
`reverb_tts` pipeline, as it does a single checkpoint folder. The `v1.0.0` tag
keeps its `config.json` under `model/` only, so a copy of that tag is routed by
a folder name containing `Reverb-TTS`; under any other name, including the hub
cache's snapshot folder, pass `--deploy-config vllm_omni/deploy/reverb_tts.yaml`.
The pipeline uses
`vllm_omni/deploy/reverb_tts.yaml`, which runs the generator in bfloat16 and
the codec in float32.

## Hardware

- Accelerator model and per-device memory: NVIDIA L4, 24 GB
- Number of devices: 1; the generator and the codec share it
- Device interconnect: none used
- Host: two L4 hosts. Speed and the comparison with `reverb-tts` ran on one
  with driver 615.71.09 and a 72 W power limit; quality and the end-to-end and
  unit tests on a Google Colab L4 with driver 580.82.07 and the CUDA 13.2
  compatibility package
- Memory: the server holds 1,808 MiB after start and peaked at 3,308 MiB with
  8 concurrent requests
- Qualification scope: CUDA only. Parity with `reverb-tts` and the serving
  checks of the documented commands ran on an A100-SXM4 40 GB with the same
  code and deploy file; GPUs without bf16 (T4, V100) were not tested.

## Software environment

| Field | Value |
| --- | --- |
| OS | Ubuntu 22.04 on the speed host; the Colab image on the other |
| Python | 3.12 |
| Driver / runtime | 580.82.07 (CUDA 13.2 compatibility) or 615.71.09; PyTorch 2.14.0+cu132, torchaudio 2.11.1+cu132, Triton 3.8.0 |
| vLLM | 0.35.0 |
| vLLM-Omni | `4f3ac3d8` plus this change |
| Transformers / Diffusers | 5.25.1 / 0.42.1 |
| Text normalization | `verbalis` 0.1.1 |
| Reference package | `reverb-tts` 1.0.1, in the same environment |
| Checkpoint | `software-mansion/Reverb-TTS` `v1.0.0`, fp16 |

The measurements are from 2026-12-18.

## Command

Online:

```bash
vllm serve software-mansion/Reverb-TTS --omni --port 8091
```

```bash
curl -sS http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{
        "model": "software-mansion/Reverb-TTS",
        "input": "The train leaves at 7 and costs 25 euros.",
        "voice": "en_male_narrator_1",
        "seed": 42,
        "response_format": "wav"
    }' -o reverb.wav
```

Offline voice cloning, with the shared OmniVoice script:

```bash
python examples/offline_inference/text_to_speech/omnivoice/end2end.py \
    --model software-mansion/Reverb-TTS \
    --deploy-config vllm_omni/deploy/reverb_tts.yaml \
    --text "Hello, this is a cloned voice." \
    --ref-audio ref.wav \
    --ref-text "The exact transcript of the reference recording." \
    --lang en \
    --seed 42 \
    --output reverb_clone.wav
```

The [online](../../examples/online_serving/text_to_speech/README.md#reverb-tts)
and [offline](../../examples/offline_inference/text_to_speech/README.md#reverb-tts)
examples cover cloning over HTTP, the OpenAI client, preset voices offline, and
`prepare_text`.

## Verification

```bash
python -c "import soundfile as sf; i = sf.info('reverb.wav'); print(i.samplerate, i.channels)"
```

Expected output: `24000 1`.

## Qualification evidence

### Parity with `reverb-tts` 1.0.1

16 cases on A100: each preset voice speaking a sentence with numbers in its
language, one seed each. `reverb-tts` samples the same prompt with the same
seed, at the pace vLLM-Omni sets (see Notes). In fp32, prompt token ids and
frame counts match in 16/16 cases and the generated codes in 15/16; the other
case agrees on 99.84% of its codes. In bf16, ids and frames match in 16/16, and codes agree on 17% to 76%
per case (median 41%). Each engine drifts about as far from its own fp32 take:
in bf16 `reverb-tts` keeps a median 39% of its fp32 codes, vLLM-Omni 44%. bf16
is judged by quality below, not by codes.

### Quality against `reverb-tts`

The same 112 takes from both, in bf16 on one L4: 56 cases (48 preset, 6
cloned, 1 long text of about 45 s, 1 uploaded voice) in 7 languages, 2 seeds
each. WER is pooled over the takes, from `openai/whisper-large-v3-turbo`
transcripts. SIM-o is the cosine similarity of
`microsoft/wavlm-base-plus-sv` embeddings between a take and its voice's
reference recording: a relative check between the two engines, not the
Seed-TTS-eval SIM.

| Slice | Takes | WER, vLLM-Omni | WER, `reverb-tts` | SIM-o, vLLM-Omni | SIM-o, `reverb-tts` |
| --- | --- | --- | --- | --- | --- |
| All | 112 | 0.0014 | 0.0021 | 0.9575 | 0.9568 |
| Preset | 96 | 0.0 | 0.0 | 0.9632 | 0.9618 |
| Cloned | 12 | 0.0 | 0.0076 | 0.9062 | 0.9114 |
| Long text | 2 | 0.0093 | 0.0093 | 0.9854 | 0.9876 |
| Uploaded voice | 2 | 0.0 | 0.0 | 0.9668 | 0.9611 |

Paired over the 112 takes, vLLM-Omni minus `reverb-tts`: WER -0.0007 (95%
bootstrap interval -0.0022 to +0.0000), SIM-o +0.0007 (-0.0020 to +0.0035).
The takes average 4.71 s against 4.42 s (see Notes).

### Speed

One L4, both servers resident on the card, `bench_tts.py` on `seed_tts_smoke`
(en), 32 prompts per run, 3 interleaved rounds; medians over the rounds.
Reverb-TTS: this recipe's deploy (bf16, 8 passes, a preset voice). OmniVoice:
`vllm_omni/deploy/omnivoice.yaml` (fp32, 32 steps with guidance, no voice).
Both with `--max-num-seqs 8 --request-batch-max-wait-ms 50`.

| Concurrency | Reverb-TTS req/s | OmniVoice req/s | Reverb-TTS median latency (ms) | OmniVoice median latency (ms) | Reverb-TTS median RTF |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.85 | 0.825 | 259 | 1,292 | 0.050 |
| 4 | 12.40 | 0.948 | 321 | 4,190 | 0.063 |
| 8 | 13.97 | 0.981 | 575 | 8,029 | 0.110 |

This compares the two deploys as shipped, not the models at equal settings:
OmniVoice captures CUDA graphs, Reverb-TTS runs eagerly. Against `reverb-tts`
1.0.1 on the same card, both in bf16 at batch or concurrency 8 on the
quality cases, the server produced 14.41 takes/s to 14.14 (1.02x), with a
peak of 3,308 MiB against 3,418 MiB.

## Notes

- Differences from the reference package `reverb-tts` 1.0.1:
    - Reference audio goes through OmniVoice's preparation and target-length
      rule, for preset voices too; the reference package paces the take by the
      reference's measured speech length, so takes here run longer. Over the
      112 paired quality takes, the median take is 6% longer, 29 are more than
      10% longer and the longest is 35% longer; the longest takes hold longer
      pauses.
    - Long texts use OmniVoice's chunker and post-processing, and reference
      transcripts get OmniVoice's closing punctuation.
    - A cloned voice's reference transcript is written out by Verbalis in the
      target language, not the recording's (this matters only when cloning
      across languages).
- Each take loses its last 0.2 seconds, where the codec can leave a burst of
  noise.
- Requests in one batch (up to `max_num_seqs: 8`) return together, when the
  longest has finished all its chunks.
- Whisper for references without `ref_text` loads on first use; configure it
  with `additional_config.omnivoice_asr`, as for OmniVoice.

## Supported features

| Feature | Status |
| --- | --- |
| [Request batching](../../docs/user_guide/diffusion/execution_modes.md) | Supported: `max_num_seqs: 8` in `reverb_tts.yaml` |
| [Step execution](../../docs/user_guide/diffusion/execution_modes.md), diffusion streaming output | Not supported |
| HTTP streaming responses | Not supported |
| CUDA graphs | Not used: the stage runs eagerly |
| [Cache acceleration, parallelism, CPU offload](../../docs/user_guide/diffusion_features.md#audiogen) | Not supported |
| LoRA | Not supported |
| Quantization | fp16 release weights only; int8 and int4 checkpoints are rejected |
