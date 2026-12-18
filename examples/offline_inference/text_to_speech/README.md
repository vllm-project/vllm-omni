# Text-To-Speech

vLLM-Omni supports several autoregressive TTS models. They share a mostly
common CLI shape (`--text`, `--ref-audio`, `--ref-text`, plus an
output-path flag — `--output-dir` for most, `--output` for OmniVoice) and
live together in this hub. Each model has its own subdirectory containing
a single `end2end.py` script; this README is the single doc entry point.

For online serving, see [`examples/online_serving/text_to_speech/`](../../online_serving/text_to_speech/README.md). For the full
list of supported architectures across all modalities, see
[Supported Models](../../../docs/models/supported_models.md).

## Supported Models

| Model | HuggingFace repo | Stages | Voice cloning | Streaming | Special modes | Sample rate |
| --- | --- | --- | --- | --- | --- | --- |
| AuK | `tencent/AuK`, `tencent/AuK-Flash` (assembled with `tools/prepare_auk_checkpoint.py`) | 2 (thinker encoder + DiT) | ✓ | — | instruction-driven editing, enhancement, separation; no example script (use `vllm_omni.model_extras.auk`) | 24 kHz |
| Audio8 TTS Preview | `Audio8/Audio8-TTS-Preview-0.6b` | dual-AR | ✓ | ✓ | 11 languages | 44.1 kHz |
| Breeze-TTS-2 | `BreezeBlue/Breeze-TTS-2` | 2 (talker + codec) | ✓ | ✓ (async chunk) | voice design / voice direction (`--instruction`) | 24 kHz |
| Chatterbox Turbo / Original | `ResembleAI/chatterbox-turbo`, `ResembleAI/chatterbox` | 2 (AR + S3Gen/HiFT) | ✓ (no transcript) | ✓ (async chunk) | English; Original CFG / exaggeration | 24 kHz |
| CosyVoice3 | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | 2 (talker + code2wav) | ✓ | ✓ | — | 24 kHz |
| Confucius4-TTS | `netease-youdao/Confucius4-TTS` | 2 (talker + S2A diffusion/BigVGAN) | ✓ (required) | — | 14 languages (`--lang`) | 22.05 kHz |
| Fish Speech S2 Pro | `fishaudio/s2-pro` | dual-AR | ✓ | ✓ | — | 44.1 kHz |
| Gepard-1.0 | `nineninesix/gepard-1.0` | single (native AR + NanoCodec) | — (zero-shot; cloning later) | ✓ (online) | zero-shot | 22.05 kHz |
| GLM-TTS | `zai-org/GLM-TTS` | 2 (AR + DiT) | ✓ (required) | ✓ | — | 24 kHz |
| Ming-omni-tts | `inclusionAI/Ming-omni-tts-0.5B` | 2 (AR + audio VAE) | ✓ | ✓ | style / IP / dialect / TTA / podcast | 44.1 kHz |
| Ming-flash-omni-TTS | `Jonathan1909/Ming-flash-omni-2.0` | single (talker only) | — (caption-controlled) | — | style / IP / basic captions | 44.1 kHz |
| MOSS-TTS-Nano | `OpenMOSS-Team/MOSS-TTS-Nano` | single (AR + codec) | ✓ (required) | ✓ | voice_clone, continuation | 48 kHz |
| Miso TTS | `MisoLabs/MisoTTS` | 2 (talker + Mimi) | — (speaker id) | ✓ | multi-speaker ids | 24 kHz |
| OmniVoice | `k2-fsa/OmniVoice` | 2 (gen + dec) | ✓ | — | voice design, language hint | 24 kHz |
| Qwen3-TTS | `Qwen/Qwen3-TTS-12Hz-1.7B-{CustomVoice,VoiceDesign,Base}` | 2 (talker + code2wav) | ✓ (Base) | ✓ | 3 task variants | 24 kHz |
| Reverb-TTS | `software-mansion/Reverb-TTS` (weights CC BY-NC 4.0) | 1 (diffusion) | ✓ | — | 16 preset voices; 7 languages (`lang`) | 24 kHz |
| VibeVoice-1.5B | `vibevoice/VibeVoice-1.5B-hf` | 1 (LLM_AR, eager) | ✓ (optional) | — | requires the retired V1 runner | 24 kHz |
| VoxCPM2 | `openbmb/VoxCPM2` | single (native AR) | ✓ | ✓ (online) | continuation | 48 kHz |
| IndexTTS-2 | `IndexTeam/IndexTTS-2` | 2 (AR talker + S2Mel DiT + BigVGAN) | ✓ (required) | — | emotion control (`--emo-audio`, `--emo-text`, `--emo-vector`) | 22.05 kHz |
| IndexTTS-2.5 | native `checkpoints/` bundle | 2 (AR talker + EnhancedCodec + S2Mel DiT + BigVGAN) | ✓ (required) | — | multilingual (`--lang`) + emotion control | 22.05 kHz |
| Voxtral TTS | `mistralai/Voxtral-4B-TTS-2603` | varies | ✓ | ✓ | voice presets | 24 kHz |

For the earlier Fish Audio deployment, see [Drama 3](#fish-audio-drama-3).

## Chatterbox Turbo and Original

Two-stage English speech synthesis at 24 kHz, with a built-in voice or a single
reference recording. No reference transcript is needed. Install the conditioning
extra with `uv pip install -e '.[chatterbox]'`.

Use the production `load_text_tokenizer`, `tokenize_text`, `build_prompt`, and
`VoiceConditioning` helpers with `Omni.generate`; Original's `build_prompt` takes
`exaggeration` and `cfg_weight` (upstream's defaults are 0.5 each). The [offline command in the
H100 recipe](../../../recipes/ResembleAI/Chatterbox-H100.md#command)
saves a complete mono 24 kHz WAV and uses the same preparation as serving.

See the [H100 recipe](../../../recipes/ResembleAI/Chatterbox-H100.md) for
profiles, qualification scope and concurrency limitations.

---

## Common Quick Start

Most models share this invocation shape:

```bash
python examples/offline_inference/text_to_speech/<model>/end2end.py \
    --text "Hello, this is a test." \
    --ref-audio /path/to/reference.wav \
    --ref-text  "Transcript of the reference audio."
```

For most models, `--ref-audio` and `--ref-text` are optional for text-only synthesis but must be provided together for voice cloning. OmniVoice also accepts `--ref-audio` without `--ref-text` and transcribes the reference lazily with Whisper. Qwen3-TTS, Voxtral TTS, and CosyVoice3 accept additional model-specific flags documented in their sections below. Qwen3-TTS uses its own argparse surface with options such as `--query-type` and `--audio-path`, so it does not follow the common command shape.

---

## Audio8 TTS Preview

0.6B DualAR text-to-speech model (Audio8) with its own 44.1 kHz neural audio
codec: a slow AR transformer predicts one semantic token per codec frame, and a
4-layer fast AR predicts that frame's remaining 9 codebooks.

### Prerequisites

No extra packages: the codec architecture ships in tree and its weights
(`codec.pth`) come with the checkpoint.

### Quick start

```bash
python examples/offline_inference/text_to_speech/audio8_tts/end2end.py \
    --text "Welcome to Audio8 TTS, a compact multilingual text to speech model."
```

### Voice cloning

```bash
python examples/offline_inference/text_to_speech/audio8_tts/end2end.py \
    --text "Welcome to Audio8 TTS." \
    --ref-audio /path/to/reference.wav \
    --ref-text  "The exact transcript of the reference recording."
```

The reference transcript must match what is actually spoken in the clip;
a mismatch degrades both stability and speaker similarity.

### Streaming

```bash
python examples/offline_inference/text_to_speech/audio8_tts/end2end.py \
    --text "Welcome to Audio8 TTS." --streaming
```

### Notes

- Output: 44.1 kHz mono WAV; the codec emits ~21.5 frames/s (2048 samples per frame).
- Context is 2048 packed text+audio positions, so `max_model_len` is 2048.
- Greedy decoding (`temperature: 0`) is degenerate for this checkpoint — it
  ends the utterance almost immediately. Keep the deploy defaults
  (`temperature 0.7`, `top_k 50`, `top_p 0.9`), which also match
  `generation_config.json`.
- Repetition-Aware Sampling is applied to the semantic token: a repeat inside
  the last 10 frames is re-drawn from a flatter distribution instead of being
  masked out.
- `--num-prompts 4` smoke-tests concurrency (stage 0 runs `max_num_seqs: 4`).

### Measured behaviour (1x H20, shared GPU)

`--streaming` on a 58-character English sentence: TTFA ~0.74 s (4-frame first
chunk), 7 chunks, 1.55 s wall for 3.16 s of audio (RTF ~0.49). Treat these as
smoke-test magnitudes, not a benchmark.

---

## Confucius4-TTS

Confucius4-TTS uses a native vLLM GPT-2 talker followed by an S2A diffusion
decoder and BigVGAN. Reference audio is required, and inference is currently
non-streaming.

On the first connected run, vLLM-Omni downloads the model plus
`facebook/w2v-bert-2.0`, `funasr/campplus`, and
`nvidia/bigvgan_v2_22khz_80band_256x` as needed. For a fully offline host,
prepare one self-contained directory:

```bash
MODEL_DIR=/models/Confucius4-TTS
hf download netease-youdao/Confucius4-TTS --local-dir "$MODEL_DIR"
hf download facebook/w2v-bert-2.0 \
    --local-dir "$MODEL_DIR/pretrained/w2v-bert-2.0"
hf download funasr/campplus campplus_cn_common.bin \
    --local-dir "$MODEL_DIR/pretrained/campplus"
hf download nvidia/bigvgan_v2_22khz_80band_256x \
    --local-dir "$MODEL_DIR/bigvgan"
```

Use the packaged request helpers with either the Hugging Face model ID or
`MODEL_DIR`. The same self-contained directory works for OpenAI Speech API
serving.

```python
import soundfile as sf

from vllm_omni import Omni
from vllm_omni.model_extras.confucius4_tts import (
    SAMPLE_RATE,
    confucius4_tts_audio,
    confucius4_tts_prompt,
    confucius4_tts_sampling_params,
)

model = "netease-youdao/Confucius4-TTS"
omni = Omni(model=model)
try:
    output = omni.generate(
        confucius4_tts_prompt(
            model,
            "你好，这是一个语音合成测试。",
            "/path/to/reference.wav",
            lang="zh",
        ),
        sampling_params_list=confucius4_tts_sampling_params(),
        use_tqdm=False,
    )[0]
finally:
    omni.shutdown()

sf.write("output.wav", confucius4_tts_audio(output).numpy(), SAMPLE_RATE)
```

Supported language codes are `zh`, `en`, `ja`, `ko`, `de`, `fr`, `es`, `id`,
`it`, `th`, `pt`, `ru`, `ms`, and `vi`. The formatted prompt, including the
language instruction, is limited to 520 tokens. The integration does not add
text normalization or automatic long-text segmentation, so callers should
split longer input into suitable utterances.

Stage 0 generates at most 1518 semantic tokens; Stage 1 recomputes the
matching latent rows from the finished sequence. At about 50 semantic tokens
per second, one request yields at most about 30 seconds of audio; longer text
is cut off without an error, and a truncation warning is logged.
`confucius4_tts_sampling_params(max_new_tokens=...)` sets that budget and
configures token 8193 as the stop token. Output is 22.05 kHz mono audio.

---

## CosyVoice3

2-stage TTS pipeline (`talker` + `code2wav`) at 24 kHz.

### Prerequisites

```bash
uv pip install -e .
# Includes soundfile, onnxruntime, x-transformers, einops via requirements.
```

Download the model snapshot:

```python
from huggingface_hub import snapshot_download
snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512',
                  local_dir='pretrained_models/Fun-CosyVoice3-0.5B')
```

If your downloaded checkpoint lacks `config.json`, add it:

```json
{
    "model_type": "cosyvoice3",
    "architectures": ["CosyVoice3Model"]
}
```

This is required because `AutoConfig.register("cosyvoice3", CosyVoice3Config)` only registers the class mapping; the loader still reads `model_type` from `config.json` to select the class.

### Quick start

```bash
python examples/offline_inference/text_to_speech/cosyvoice3/end2end.py \
    --model pretrained_models/Fun-CosyVoice3-0.5B \
    --tokenizer pretrained_models/Fun-CosyVoice3-0.5B/CosyVoice-BlankEN
```

### Voice cloning

If `--ref-audio` is omitted, the script downloads the upstream
[`zero_shot_prompt.wav`](https://github.com/FunAudioLLM/CosyVoice/blob/main/asset/zero_shot_prompt.wav) from the CosyVoice repo into the current directory.
To use your own clip, pass `--ref-audio /path/to/reference.wav`, and modify `--prompt-text` correspondingly.

```bash
python examples/offline_inference/text_to_speech/cosyvoice3/end2end.py \
    --model pretrained_models/Fun-CosyVoice3-0.5B \
    --tokenizer pretrained_models/Fun-CosyVoice3-0.5B/CosyVoice-BlankEN \
    --ref-audio /path/to/reference.wav \
    --prompt-text "You are a helpful assistant.<|endofprompt|>Trascript in your ref audio clip"
```

### Streaming

Streaming is enabled by default via `async_chunk: true` in `vllm_omni/deploy/cosyvoice3.yaml`. Pass `--no-async-chunk` on `vllm serve` to switch to the legacy synchronous path.

### Packed Flow precision

The opt-in packed profiles (`cosyvoice3_full_response.yaml` and
`cosyvoice3_packed_streaming.yaml`) disable BF16 reduced-precision GEMM
reductions during each packed Flow solve, including eager solves, graph warmup,
capture and replay. The previous setting is restored after every solve, so other
models in the worker keep their own. Batch composition and graph padding can
otherwise select a different GEMM with larger intermediate rounding errors.

FlashInfer graph plans can choose different attention tiles from eager plans,
so bitwise graph/eager equivalence is not guaranteed. Validate audio quality
and performance using the same hardware, software and final deployment settings.
This precision setting does not change streaming position noise or chunk-causal
attention semantics.

### Notes

- Stage 0 (`talker`) emits speech tokens; stage 1 (`code2wav`) runs flow matching + HiFiGAN to synthesize waveform.
- Deploy config auto-loads from `vllm_omni/deploy/cosyvoice3.yaml` based on HF `model_type`. Pass `--deploy-config <path>` to override.

---

## GLM-TTS

2-stage TTS pipeline (AR + DiT flow-matching) at 24 kHz. Every request requires reference audio and its transcript for zero-shot voice cloning.

### Quick start

```bash
python examples/offline_inference/text_to_speech/glm_tts/end2end.py \
    --model zai-org/GLM-TTS \
    --text "你好，这是语音合成测试。" \
    --ref-audio /path/to/reference.wav \
    --ref-text "这是参考音频的文本内容。" \
    --output-dir ./output
```

### Architecture

```text
Text → [Stage 0: AR] → Speech Tokens → [Stage 1: DiT + HiFT] → Audio (24 kHz)
        (Llama-based)    (32k vocab)      (Flow Matching)
```

### Notes

- `--ref-audio` and `--ref-text` are **required** together; GLM-TTS does not support text-only synthesis.
- Reference audio should be 3-10 seconds.
- First run may be slow due to lazy loading of WhisperVQ tokenizer and CampPlus ONNX speaker embedder.
- Default sampling: temperature=1.0, top_k=25, top_p=0.8 (RAS method).
- The `--model` path should point to the repository root (not `llm/` subdirectory).

---

## Fish Audio Drama 3

On vLLM 0.34, the default profile resolves both the AR and DAC stages to Model
Runner V2. End-to-end speech generation with this profile is unvalidated.
The following example documents the earlier deployment.

35B-total / 3B-active MoE TTS at 44.1 kHz with the same DAC codec stage as
Fish Speech S2 Pro. There is no separate example script: build the request
with `additional_information` and size the placeholder prompt with
`estimate_prompt_len_from_additional_information`, which returns the exact
prompt row count. See the [Drama 3 recipe](../../../recipes/fishaudio/Drama-3.md) for details.

```python
import soundfile as sf
import torch
from transformers import AutoTokenizer

from vllm_omni import Omni
from vllm_omni.model_executor.models.fish_omni.fish_omni_model import FishOmniForConditionalGeneration


def main() -> None:
    model = "fishaudio/drama-3"
    wav, sample_rate = sf.read("reference.wav", dtype="float32")
    info = {
        "text": "The quarterly report is due on Thursday, so please finish it by noon.",
        "ref_text": "Transcript of the reference audio.",
        "ref_audio_wav": torch.from_numpy(wav),
        "ref_audio_sr": sample_rate,
    }
    prompt_len = FishOmniForConditionalGeneration.estimate_prompt_len_from_additional_information(
        info, tokenizer=AutoTokenizer.from_pretrained(model)
    )
    omni = Omni(model=model)
    for output in omni.generate([{"prompt_token_ids": [1] * prompt_len, "additional_information": info}]):
        audio = output.outputs[0].multimodal_output["audio"]
        audio = torch.cat(audio, dim=-1) if isinstance(audio, list) else audio
        sf.write("output.wav", audio.float().cpu().numpy().reshape(-1), samplerate=44100)


if __name__ == "__main__":  # Omni starts its stages in subprocesses.
    main()
```

Leave out `ref_text`, `ref_audio_wav` and `ref_audio_sr` for synthesis without a reference voice.

---

## Fish Speech S2 Pro

4B dual-AR text-to-speech model from FishAudio with the DAC codec at 44.1 kHz.
No extra packages are required; the DAC codec is vendored in vLLM-Omni.

### Quick start

```bash
python examples/offline_inference/text_to_speech/fish_speech/end2end.py \
    --text "Hello, this is a test of the Fish Speech text to speech system."
```

### Voice cloning

```bash
python examples/offline_inference/text_to_speech/fish_speech/end2end.py \
    --text "Hello, this is a cloned voice." \
    --ref-audio /path/to/reference.wav \
    --ref-text  "Transcript of the reference audio."
```

### Streaming

```bash
python examples/offline_inference/text_to_speech/fish_speech/end2end.py \
    --text "Hello, this is a streaming test." \
    --streaming
```

Streaming requires `async_chunk: true` in the deploy config.

### Notes

- Output: 44.1 kHz mono WAV.
- DAC codec weights (`codec.pth`) are loaded lazily from the model directory.

---

## Ming-omni-tts

Dense 0.5B two-stage TTS pipeline (`AR + flow` + audio VAE) at 44.1 kHz. The example covers style, IP voice, music-only generation, text-to-audio events, emotion, dialect, zero-shot cloning, podcast, speech+BGM, and speech+environment-sound cases.

### Quick start

```bash
python examples/offline_inference/text_to_speech/ming_tts/end2end.py \
    --case style \
    --deploy-config vllm_omni/deploy/ming_tts.yaml \
    --enforce-eager
```

### Voice cloning

```bash
python examples/offline_inference/text_to_speech/ming_tts/end2end.py \
    --case zero_shot \
    --ref-audio /path/to/reference.wav \
    --ref-text "在此奉劝大家别乱打美白针。" \
    --deploy-config vllm_omni/deploy/ming_tts.yaml \
    --enforce-eager
```

### Streaming

```bash
python examples/offline_inference/text_to_speech/ming_tts/end2end.py \
    --case basic \
    --ref-audio /path/to/reference.wav \
    --streaming \
    --deploy-config vllm_omni/deploy/ming_tts.yaml \
    --enforce-eager
```

### Notes

- `style`, `ip`, `bgm`, and `tta` do not require reference audio.
- Reference-audio cases use `--ref-audio`; `zero_shot` also requires `--ref-text`.
- `podcast` uses multiple references via `--ref-audio-paths`.
- Full case details live in [`ming_tts/README.md`](ming_tts/README.md).

---

## Ming-flash-omni-TTS

Standalone talker-only deployment of Ming-flash-omni-2.0 at 44.1 kHz. Voice is controlled through caption fields (`风格` / `IP` / `语速`/`基频`/`音量`) rather than reference audio.

### Prerequisites

The example calls into `vllm_omni.model_executor.models.ming_flash_omni.prompt_utils` for the default prompt and instruction builder; no extra pip install on top of the base vLLM-Omni install.

### Quick start

```bash
python examples/offline_inference/text_to_speech/ming_flash_omni_tts/end2end.py --case style
```

### Cases

```bash
# ASMR-style whisper (caption-driven)
python examples/offline_inference/text_to_speech/ming_flash_omni_tts/end2end.py --case style

# IP voice (preset character voice via caption)
python examples/offline_inference/text_to_speech/ming_flash_omni_tts/end2end.py --case ip

# Basic speed/pitch/volume control
python examples/offline_inference/text_to_speech/ming_flash_omni_tts/end2end.py --case basic
```

Override the default text per case with `--text`, write to a custom path with `--output`.

### Notes

- Talker-only deployment — for the multimodal Ming-flash-omni example, see [`examples/offline_inference/ming_flash_omni/`](../ming_flash_omni/).
- Deploy config: `vllm_omni/deploy/ming_flash_omni_tts.yaml` (single GPU, `enforce_eager`, `max_num_seqs: 1`).
- Decode defaults from the Ming cookbook: `max_decode_steps=200`, `cfg=2.0`, `sigma=0.25`, `temperature=0.0`, `use_zero_spk_emb=True`.

---

## MOSS-TTS-Nano

Single-stage 0.1B AR LM + MOSS-Audio-Tokenizer-Nano codec at 48 kHz mono (mixed down from upstream stereo). ZH / EN / JA. Every request requires a reference clip via `--ref-audio`.

> **No built-in speaker presets.** `--ref-audio` is required on every call. Default `--mode voice_clone` matches upstream's recommended workflow; `--mode continuation` is exposed for completeness but upstream's continuation-with-prompt path emits very short / near-silent output, so it is rarely useful in practice. Sample reference clips ship in the upstream repo under [`assets/audio/`](https://github.com/OpenMOSS/MOSS-TTS-Nano/tree/main/assets/audio) (e.g. `zh_1.wav`, `en_2.wav`, `jp_2.wav`).

### Quick start

```bash
# Fetch a sample reference clip (one-off, user-scoped cache).
REF_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/moss-tts-nano"
mkdir -p "$REF_DIR"
[ -s "$REF_DIR/zh_1.wav" ] || \
    curl -L -o "$REF_DIR/zh_1.wav" https://raw.githubusercontent.com/OpenMOSS/MOSS-TTS-Nano/main/assets/audio/zh_1.wav

python examples/offline_inference/text_to_speech/moss_tts_nano/end2end.py \
    --text "你好，这是MOSS-TTS-Nano的语音合成演示。" \
    --ref-audio "$REF_DIR/zh_1.wav"
```

The first run downloads `OpenMOSS-Team/MOSS-TTS-Nano` and `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` from Hugging Face.

### Reproducible runs

```bash
python examples/offline_inference/text_to_speech/moss_tts_nano/end2end.py \
    --text "Deterministic test." \
    --ref-audio "$REF_DIR/en_2.wav" \
    --seed 42
```

### Notes

- Output: 48 kHz mono WAV (the tokenizer is internally stereo at 48 kHz; the wrapper averages to mono before reaching the engine).
- Deploy config: `vllm_omni/deploy/moss_tts_nano.yaml` (auto-loaded; override with `--deploy-config`).
- Default `--max-new-frames 375` ≈ 14 s of audio; raise for longer outputs.
- `--ref-text` is rejected in `voice_clone` mode and required only with `--mode continuation`.
- Run `--help` for the full sampling-knob surface (`--audio-temperature`, `--audio-top-k`, `--audio-top-p`, `--text-temperature`).

---

## Miso TTS

8B Llama 3.2 backbone + 300M codebook decoder (talker stage), then Mimi codec decode (stage 1) at 24 kHz with ``async_chunk`` streaming like Qwen3-TTS.

### Prerequisites

```bash
uv pip install -e ".[miso_tts]"
```

### Quick start

```bash
python examples/offline_inference/text_to_speech/miso_tts/end2end.py \
    --text "I'm just honestly not that into him, you know?" \
    --speaker 0 \
    --output miso_out.wav
```

### Notes

- Deploy config: `vllm_omni/deploy/miso_tts.yaml` is loaded by default (sets `hf_overrides` when the HF repo lacks `config.json`); pass `--deploy-config` to override.
- Default `--max-generation-frames 125` ≈ 10 s of audio (80 ms per frame).
- Online serving: pass OpenAI `voice` as the speaker id string (`"0"`, `"1"`).
- Optional multi-turn context can be supplied offline via `additional_information["context"]` (list of `{text, speaker, audio}`).

---

## OmniVoice

OmniVoice creates speech in more than 600 languages. It supports text-to-speech without a reference clip, voice cloning, and voice design.

### Prerequisites

```bash
huggingface-cli download k2-fsa/OmniVoice
```

Voice cloning requires `transformers>=5.3.0`. Automatic voice and voice design use `transformers>=4.57.0`.

### Quick start (auto voice)

```bash
python examples/offline_inference/text_to_speech/omnivoice/end2end.py \
    --model k2-fsa/OmniVoice \
    --text "Hello, this is a test."
```

### Voice cloning

With an explicit transcript, voice cloning does not load Whisper:

```bash
python examples/offline_inference/text_to_speech/omnivoice/end2end.py \
    --model k2-fsa/OmniVoice \
    --text "Hello, this is a test." \
    --ref-audio ref.wav \
    --ref-text  "This is the reference transcription."
```

Omit `--ref-text` to use automatic transcription. The default OmniVoice deploy config loads Whisper on the worker device when the first request needs it. Set `load_asr_on_startup: true` in `additional_config.omnivoice_asr` to load it during worker startup. Set `asr_device: "cuda:0"` or `asr_device: "cpu"` in the same block to override the worker device:

```bash
python examples/offline_inference/text_to_speech/omnivoice/end2end.py \
    --model k2-fsa/OmniVoice \
    --text "hello" \
    --ref-audio trump_ref.wav
```

### Reference audio processing

OmniVoice prepares the reference clip before it transcribes the clip or builds the voice cloning input. It performs these steps:

- It converts the clip to mono and resamples it to 24 kHz.
- It measures the original root mean square (RMS) level. When the RMS is greater than zero and below `0.1`, it raises the waveform level to `0.1` and keeps the original RMS for output volume control.
- When `--ref-text` is omitted, it trims a clip longer than 20 seconds at a detected silence.
- It removes middle silence and trims silence at both edges whether the transcript is automatic or supplied by the caller.
- It aligns the sample count down to the audio tokenizer hop size.
- When `--ref-text` is omitted, it sends the prepared waveform to Whisper.
- It adds a final period for English text or a Chinese full stop for Chinese text when the reference text has no ending punctuation.
- It sends the same prepared waveform to the audio tokenizer.

After decoding, OmniVoice applies silence removal, RMS scaling, fades, and padding only to voice-cloning output. Text-only output returns the decoder tensor unchanged. Output audio is mono at 24 kHz.

### Precomputed reference codes

An offline prompt can pass `ref_audio_codes` with `ref_text` in place of `ref_audio`: the audio tokenizer's codes for the reference, as integers shaped `[8, frames]`. The reference is then not prepared or encoded again, and with no reference level to match, the output gets no post-processing. Reverb-TTS passes its preset voices this way. The speech API rejects `ref_audio_codes` for OmniVoice and Reverb-TTS.

### Voice design

```bash
python examples/offline_inference/text_to_speech/omnivoice/end2end.py \
    --model k2-fsa/OmniVoice \
    --text "Hello, this is a test." \
    --instruct "female, low pitch, british accent"
```

### Language hint

```bash
python examples/offline_inference/text_to_speech/omnivoice/end2end.py \
    --model k2-fsa/OmniVoice \
    --text "你好，这是一个测试。" \
    --lang zh
```

### Seed for Reproducibility

```bash
python examples/offline_inference/text_to_speech/omnivoice/end2end.py \
    --model k2-fsa/OmniVoice \
    --text "Hello, this is a test." \
    --seed 42
```

### Notes

- Stage 0 (Generator): Qwen3-0.6B with 32-step iterative unmasking.
- Stage 1 (Decoder): HiggsAudioV2 RVQ + DAC at 24 kHz.
- The default deploy config uses `openai/whisper-large-v3-turbo` for lazy ASR on
  the worker device. Set `load_asr_on_startup: true` in `additional_config.omnivoice_asr`
  to load it during worker startup. Set `asr_device` in the same block to use a
  different GPU or the CPU. Supplying `--ref-text` avoids ASR.
- Generated audio remains mono at 24 kHz.

---

## Reverb-TTS

Reverb-TTS is a 297M-parameter OmniVoice, pruned and distilled so it needs no
classifier-free guidance. It speaks German, English, Spanish, French, Italian,
Polish and Portuguese, with one of 16 preset voices or a voice cloned from a
reference recording. vLLM-Omni runs it in one diffusion stage with
`vllm_omni/deploy/reverb_tts.yaml` and returns mono 24 kHz audio. See the
[recipe](../../../recipes/software-mansion/Reverb-TTS-L4.md) for the full contract.

The model weights are licensed CC BY-NC 4.0: non-commercial use only.

### Prerequisites

```bash
pip install 'vllm-omni[reverb]'
```

From a source checkout, use `pip install -e '.[reverb]'`. The extra installs
Verbalis. Reverb was trained on text with numbers, dates,
money and units written out as words, and Verbalis rewrites the input that way.
Without it, a request fails unless it sets `prepare_text` to false and its text
is already written out ("seven", not "7"). Voice cloning needs
`transformers>=5.3.0`, as for OmniVoice.

The first load downloads the whole repository, about 6 GB with its fp32,
quantized and ExecuTorch variants; the pipeline reads only the fp16 weights at
tag `v1.0.0`, and the audio codec from `eustlb/higgs-audio-v2-tokenizer`.

### Voice cloning

The OmniVoice script runs Reverb-TTS when given its model and deploy config.
`--lang` is required when cloning:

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

Omit `--ref-text` to transcribe the reference with Whisper, as for OmniVoice.
`--lang` takes a code or an English name (`en` or `English`). `--instruct` is
rejected: Reverb-TTS has no voice design.

### Preset voices

The script has no preset voice flag, so call `Omni` directly, under a main guard
because `Omni` starts its workers in subprocesses. The language defaults to the
voice's; add `"lang"` to the prompt to speak another one.

```python
import numpy as np
import soundfile as sf

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

if __name__ == "__main__":
    omni = Omni(model="software-mansion/Reverb-TTS", deploy_config="vllm_omni/deploy/reverb_tts.yaml")
    prompt = {"prompt": "The train leaves at 7 and costs 25 euros.", "voice": "en_male_narrator_1"}
    params = OmniDiffusionSamplingParams(seed=42)
    for output in omni.generate(prompt, sampling_params_list=[params]):
        mm = getattr(output, "multimodal_output", None) or output.outputs[0].multimodal_output
        audio = mm["audio"]
        if not isinstance(audio, np.ndarray):
            audio = audio.cpu().numpy().squeeze()
        sf.write("reverb_preset.wav", audio, mm.get("sr", 24000))
    omni.close()
```

The preset names are the release's `voices/*.json` files, such as
`en_female_narrator`, `en_male_narrator_1` and `de_female_standard`; the
[recipe](../../../recipes/software-mansion/Reverb-TTS-L4.md#supported-model-contract)
lists all 16. A prompt with both `voice` and reference audio is rejected.

### Sampling options

- `seed`: an integer in `[0, 2**63)`. The same seed and input give the same take,
  except that in bf16 a batch with requests of other lengths can change it.
- `num_inference_steps`: main sampler passes, 8 by default. Two polish passes
  always follow.
- `extra_args={"prepare_text": False}`: skip Verbalis for text that is already
  written out.
- `extra_args={"audio_chunk_duration": ..., "audio_chunk_threshold": ...}`: long
  texts are split as for OmniVoice; see the
  [speech API](../../../docs/serving/speech_api.md#omnivoice).

---

## Qwen3-TTS

3-task-variant TTS with 24 kHz output. Has its own argparse surface (this script does not follow the common `--text` / `--ref-audio` shape).

### Prerequisites

For ROCm builds, replace `onnxruntime` with `onnxruntime-rocm`:

```bash
pip uninstall onnxruntime
pip install onnxruntime-rocm
```

### Task variants

- `CustomVoice`: predefined speaker (speaker ID) with optional style instruction.
- `VoiceDesign`: text + descriptive instruction designs a new voice.
- `Base`: voice cloning from reference audio + transcript.

```bash
# Single sample
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py --query-type CustomVoice
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py --query-type VoiceDesign
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py --query-type Base

# Base with a custom reference audio (Qwen3-TTS uses --audio-path, not --ref-audio):
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py \
    --query-type Base --audio-path /path/to/reference.wav

# Base variant has an additional mode flag:
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py --query-type Base --mode-tag icl       # default
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py --query-type Base --mode-tag xvec_only # x_vector_only_mode

# Batch (multiple prompts in one run)
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py --query-type CustomVoice --use-batch-sample
```

### Streaming

```bash
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py \
    --query-type CustomVoice \
    --streaming \
    --output-dir /tmp/out_stream
```

Streaming requires `async_chunk: true` in the deploy config.

### Word Timestamps

Word-level timestamps are currently a serving-path feature: launch
`vllm-omni serve` with `--forced-aligner` and request `word_timestamps`
(see `examples/online_serving/text_to_speech/README.md`). An offline
example is not provided in this release.

### Batched decoding

The Code2Wav stage supports batched decoding through the SpeechTokenizer. Pass multiple prompts via `--txt-prompts` and set `--batch-size` accordingly. To raise `max_num_seqs` on either stage, create an overlay based on `vllm_omni/deploy/qwen3_tts.yaml` and pass it with `--deploy-config`:

```bash
python examples/offline_inference/text_to_speech/qwen3_tts/end2end.py \
    --query-type CustomVoice \
    --txt-prompts examples/offline_inference/text_to_speech/qwen3_tts/benchmark_prompts.txt \
    --batch-size 4 \
    --deploy-config /path/to/qwen3_tts_batched.yaml
```

`--batch-size` must match a CUDA-graph capture size (1, 2, 4, 8, 16…).

### Notes

- Run `--help` for the full argument surface.
- See `qwen3_tts/end2end.py` for the prompt-length-estimation logic the Talker uses.

---

## Gepard-1.0

Single-stage native AR TTS at 22.05 kHz. Pipeline: `Qwen3.5 backbone → 32 FSQ codebook heads (one frame/step) → NeMo NanoCodec`. Backbone runs under vLLM paged attention; the 32-head sampling + learned embedding feedback ride the native-AR runner hooks. `enforce_eager` (CUDA graph is a perf follow-up).

### Prerequisites

The NanoCodec decoder needs NeMo (NVIDIA Open Model License), installed separately:

```bash
uv pip install "nemo_toolkit[tts]==2.7.3" \
    --overrides <(printf '%s\n' "transformers>=5.5.3" "huggingface-hub>=1.0")
```

The overrides are what make that command work. `nemo_toolkit[tts]` declares
`transformers~=4.57.0`, so a plain install downgrades the version
`requirements/common.txt` pins and takes `huggingface-hub` back to 0.x with it — after
which `import vllm` fails. Both packages are named here rather than left to resolve on
their own: transformers 5.x happens to require `huggingface-hub` 1.x, but relying on
that would make the second repair an accident of the first. `--constraint` cannot be
used instead, since it narrows a version range rather than overriding a dependency a
package declares, and the two sets never intersect. NeMo 2.7.3 decodes correctly
against transformers 5.x, so nothing is lost by holding it there.

(The same clash is why this is documented here rather than declared in
`pyproject.toml`: an extra resolves together with the base dependencies, so
`vllm-omni[gepard]` would be unsatisfiable rather than opt-in.)

On a host whose CUDA toolkit cannot build kernels for the GPU — no `nvcc`/`ninja`, or a
consumer Blackwell (`sm_120`) card — also set `VLLM_USE_FLASHINFER_SAMPLER=0`. vLLM's
sampler JIT-compiles through FlashInfer on first use, and where that build fails the engine
dies inside `profile_run` long after every import has succeeded, which reads as a model
failure rather than an environment one. The PyTorch sampler it falls back to costs nothing
here.

### Quick start (zero-shot, default voice)

```bash
python examples/offline_inference/text_to_speech/gepard/end2end.py \
    --text "Hello, this is a Gepard demo."
```

### Voice cloning

Not yet — PR1 is zero-shot only (the learned `null_prefix` default voice). Reference-audio cloning (`ref_compressor` speaker prefix) is a follow-up PR.

### Notes

- Output: 22.05 kHz mono WAV.
- First run downloads two checkpoints, not one: the model itself, and the NanoCodec decoder it names in `codec_id` (`nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps` by default). Both are fetched automatically; expect the first startup to be correspondingly slower.
- Offline and online: `examples/offline_inference/text_to_speech/gepard/end2end.py` and `/v1/audio/speech` (see the [online Gepard section](../../online_serving/text_to_speech/README.md#gepard-10)).
- Deploy config: `vllm_omni/deploy/gepard.yaml` (the example's default; copy it and pass `--deploy-config` to change it). Online serving **must** pass `--deploy-config vllm_omni/deploy/gepard.yaml` because the checkpoint self-identifies as `qwen3_5_text`.
- Generation length and reproducibility are stage settings, not script flags. One output token is one audio frame, so `max_tokens` in the YAML is the frame budget; `seed` makes the in-model 32-head sampling reproducible. The script deliberately passes no `SamplingParams`: one supplied by a caller replaces the stage defaults wholesale rather than merging, which would drop the pipeline's stop token and run every request to `max_tokens`.
- Text length: short texts are repeated internally to match the training layout (the checkpoint's `text_repetition` block); the upper bound is the stage's `max_model_len`, enforced by the engine. Empty text is rejected rather than voiced.
- `VLLM_GEPARD_GREEDY=1` swaps the 32-head Gumbel-max sampling for argmax, for reproducible comparisons that do not depend on a seed.

## VoxCPM2

Single-stage native AR TTS at 48 kHz. Pipeline: `feat_encoder → MiniCPM4 → FSQ → residual_lm → LocDiT → AudioVAE`.

### Prerequisites

The native model requires `voxcpm==2.0.3`, including its Gradio dependency.
After the matching vLLM and Omni source installation, run from the repository
root using the [source dependency instructions](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/#source-development-and-demo-dependencies):

```bash
python tools/build_gradio_pillow13.py --output-dir /tmp/gradio-pillow13
uv pip install 'voxcpm==2.0.3' \
  /tmp/gradio-pillow13/gradio-6.31.0+omni.pillow13-py3-none-any.whl
# Alternatively, add an editable VoxCPM checkout with matching 2.0.3 metadata:
uv pip install 'voxcpm==2.0.3' -e /path/to/voxcpm \
  /tmp/gradio-pillow13/gradio-6.31.0+omni.pillow13-py3-none-any.whl
uv pip check
```

The selected CPU dependency/serialization checks do not establish native
VoxCPM inference or output acceptance.

### Quick start

```bash
python examples/offline_inference/text_to_speech/voxcpm2/end2end.py \
    --model openbmb/VoxCPM2 \
    --text "Hello, this is a VoxCPM2 demo."
```

### Voice cloning

Pass a reference audio for isolated cloning, or both `--ref-audio` + `--ref-text` for prompt continuation:

```bash
python examples/offline_inference/text_to_speech/voxcpm2/end2end.py \
    --text "Hello, this is a voice clone demo." \
    --ref-audio /path/to/reference.wav \
    --ref-text  "Transcript of the reference audio."
```

### Streaming

Streaming is exposed through the online OpenAI Speech API (`stream=true`). See [`examples/online_serving/text_to_speech/voxcpm2/gradio_demo.py`](../../online_serving/text_to_speech/voxcpm2/gradio_demo.py) for an AudioWorklet-based gapless streaming player; the offline `end2end.py` script does not expose a streaming path.

### Notes

- Output: 48 kHz mono WAV.
- Deploy config: `vllm_omni/deploy/voxcpm2.yaml` (auto-loaded by HF `model_type`).

---

## IndexTTS-2 and IndexTTS-2.5

Both versions use a 2-stage TTS pipeline and produce 22.05 kHz mono audio. Stage 0 is a GPT AR talker. IndexTTS-2 Stage 1 uses RepCodec semantic embeddings, GPT latent, S2Mel CFM/DiT, and BigVGAN. IndexTTS-2.5 replaces RepCodec with EnhancedCodec and uses the official code-only path (`use_gpt_latent=false`). Every request requires reference audio for zero-shot voice cloning.

### Quick start

IndexTTS-2:

```bash
python examples/offline_inference/text_to_speech/indextts2/end2end.py \
    --model IndexTeam/IndexTTS-2 \
    --text "你好，这是一个语音合成测试。" \
    --ref-audio /path/to/reference.wav
```

IndexTTS-2 uses its existing frontend and does not require the IndexTTS-2.5 text dependencies. Before running IndexTTS-2.5, install its optional frontend dependencies:

```bash
pip install 'vllm-omni[indextts2]'
```

IndexTTS-2.5 with a native repository/lab bundle whose model root contains `checkpoints/`:

```bash
python examples/offline_inference/text_to_speech/indextts2/end2end.py \
    --model /path/to/indextts-2.5 \
    --model-version 2.5 \
    --lang ja \
    --text "こんにちは、音声合成のテストです。" \
    --ref-audio /path/to/reference.wav
```

### Emotion control

```bash
# Emotion from reference audio
python examples/offline_inference/text_to_speech/indextts2/end2end.py \
    --model IndexTeam/IndexTTS-2 \
    --text "今天天气真好！" \
    --ref-audio /path/to/ref.wav \
    --emo-audio /path/to/happy.wav

# Emotion from 8-dim vector (happy angry sad afraid disgusted melancholy surprised calm)
python examples/offline_inference/text_to_speech/indextts2/end2end.py \
    --model IndexTeam/IndexTTS-2 \
    --text "今天天气真好！" \
    --ref-audio /path/to/ref.wav \
    --emo-vector 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0

# Emotion from text description
python examples/offline_inference/text_to_speech/indextts2/end2end.py \
    --model IndexTeam/IndexTTS-2 \
    --text "今天天气真好！" \
    --ref-audio /path/to/ref.wav \
    --emo-text "happy and excited"
```

### Notes

- `--ref-audio` is **required** — neither version provides text-only synthesis.
- IndexTTS-2.5 Stage 0 (AR Talker) generates mel codes from text + reference audio using plain vLLM sampling. It does not reproduce the official default `num_beams=3` beam search. For parity comparisons, run upstream with `num_beams=1`; output quality can differ from the official beam-search result.
- IndexTTS-2.5 accepts language codes such as `zh`, `en`, `zhen` (mixed Chinese/English), `ja`, and `yue`. `Mandarin` is a vLLM-Omni convenience alias for `zh`. Japanese (`ja`) uses `fugashi` tokenization and produces audio, but it does not automatically expand numbers, dates, or percentages; write those inputs as readable Japanese text before calling the model. Use `--no-text-normalization` only when the input is already normalized.
- A seed controls Stage 0 AR sampling and per-request CFM noise. Different concurrent batch compositions do not guarantee a bit-identical waveform.
- Stage 1 (semantic codec + S2Mel + BigVGAN): CFM/DiT converts the complete semantic-code sequence to waveform.
- Deploy configs: `vllm_omni/deploy/indextts2.yaml` and `indextts2_5.yaml`.
- `async_chunk=false` is intentional for IndexTTS-2.5 correctness: S2Mel consumes the completed semantic sequence.

---

## Voxtral TTS

Voxtral-4B-TTS (Mistral). Has its own argparse surface; uses voice presets and the `mistral_common` `SpeechRequest` protocol.

### Prerequisites

Latest `mistral_common` with `SpeechRequest` support:

```bash
pip install -e /path/to/mistral-common  # or upgrade from PyPI when available
```

### Quick start (voice preset)

```bash
python examples/offline_inference/text_to_speech/voxtral_tts/end2end.py \
    --write-audio --voice cheerful_female \
    --model mistralai/Voxtral-4B-TTS-2603 \
    --text "That eerie silence after the first storm was just the calm before another round of chaos, wasn't it?"
```

### Voice cloning (capability gated upstream)

```bash
python examples/offline_inference/text_to_speech/voxtral_tts/end2end.py \
    --write-audio \
    --model mistralai/Voxtral-4B-TTS-2603 \
    --text "This is a test message." \
    --ref-audio path/to/reference_audio.wav
```

### Streaming + concurrency

```bash
python examples/offline_inference/text_to_speech/voxtral_tts/end2end.py \
    --num-prompts 32 --concurrency 8 --streaming --write-audio --voice neutral_female \
    --model mistralai/Voxtral-4B-TTS-2603 \
    --text "..."
```

Available voice presets are listed on the HF model card (`mistralai/Voxtral-4B-TTS-2603`).

### Notes

- `--num-prompts N` replicates the prompt for performance measurement.
- `--concurrency M` requires `--streaming` and must evenly divide `--num-prompts`.
- Run `--help` for the full argument surface.

---

## Breeze-TTS-2

Two-stage AR TTS (T5Gemma2 + Qwen3 talker with a depth decoder → bundled Qwen3-TTS codec) at 24 kHz mono. The prompt builder picks one of four templates automatically: plain, voice design (`--instruction`), clone (`--ref-audio` + `--ref-text`), or voice direction (reference + `--instruction`).

### Quick start

```bash
python examples/offline_inference/text_to_speech/breeze_tts_2/end2end.py \
    --model BreezeBlue/Breeze-TTS-2 \
    --text "Hello, this is Breeze TTS 2 running on vLLM Omni."
```

### Voice direction

```bash
python examples/offline_inference/text_to_speech/breeze_tts_2/end2end.py \
    --text "We need to discuss what happened last night." \
    --ref-audio /path/to/reference.wav \
    --ref-text "The exact transcript of the reference audio." \
    --instruction "Speak slowly with a restrained, serious tone."
```

### Notes

- Output: 24 kHz mono WAV; `--max-new-tokens` caps generated frames (80 ms each).
- Speaker tags `--voice S0`..`S9` (default `S0`) select the timbre in non-reference modes; with `--ref-audio` the timbre comes from the reference clip.
- Deploy config: `vllm_omni/deploy/breeze_tts_2.yaml` (auto-loaded by HF `model_type`); see [`recipes/BreezeBlue/Breeze-TTS-2.md`](../../../recipes/BreezeBlue/Breeze-TTS-2.md) for the online-serving recipe.

## VibeVoice

This example requires Model Runner V1. VibeVoice offline TTS is unavailable with vLLM 0.34. The historical example uses the native Transformers checkpoint `vibevoice/VibeVoice-1.5B-hf` (single speaker, 24 kHz mono).

```python
import soundfile as sf
import torch
from vllm import SamplingParams

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.model_executor.models.vibevoice.prompt import render_vibevoice_prompt

text = "Hello from VibeVoice."
cloned = {
    "prompt": render_vibevoice_prompt(text),
    "multi_modal_data": {"audio": sf.read("reference.wav", dtype="float32")},  # (waveform, sample_rate)
}
no_reference = {"prompt": render_vibevoice_prompt(text, reference=False)}
omni = Omni(model="vibevoice/VibeVoice-1.5B-hf")  # loads vllm_omni/deploy/vibevoice.yaml
try:
    for name, prompt in (("cloned", cloned), ("no_reference", no_reference)):
        output = omni.generate([prompt], [SamplingParams(max_tokens=2048)])[0].outputs[0]
        mm = output.multimodal_output
        audio = mm.get("audio")
        if audio is None:
            audio = mm.get("model_outputs")
        if audio is None:
            raise RuntimeError("VibeVoice returned no audio.")
        if isinstance(audio, list):
            if not audio:
                raise RuntimeError("VibeVoice returned empty audio.")
            audio = torch.cat([torch.as_tensor(chunk).reshape(-1) for chunk in audio])
        else:
            audio = torch.as_tensor(audio).reshape(-1)
        sf.write(f"{name}.wav", audio.detach().cpu().numpy(), 24000)
finally:
    omni.close()
```

### Notes

- Reference audio: at most one clip, any channel layout and sample rate (mixed to mono, resampled to 24 kHz), up to 60 s. A reference prompt without audio is rejected.
- Without a reference there is no default voice, as in Transformers: the voice is sampled per request from the diffusion noise, so it changes between requests. Pass a reference for a stable voice.
- Limits: offline `Omni` only, eager, single speaker, no streaming and no `/v1/audio/speech`. See [`recipes/Microsoft/VibeVoice-1.5B-H100.md`](../../../recipes/Microsoft/VibeVoice-1.5B-H100.md).
