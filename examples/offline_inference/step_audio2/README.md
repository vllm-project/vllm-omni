# Step-Audio2: Offline inference

This directory contains examples for running offline inference with Step-Audio2 using vLLM-Omni.

## Model Overview

Step-Audio2 is a two-stage audio model:

- **Stage 0 (Thinker)**: Audio understanding → Text + Audio tokens
    - Input: Audio (16kHz)
    - Output: Text transcription + Audio tokens for synthesis

- **Stage 1 (Token2Wav)**: Audio synthesis
    - Input: Audio tokens + Speaker prompt wav
    - Output: Synthesized audio waveform (24kHz)

Long audio inputs are automatically split into chunks of up to 25 seconds before encoding,
following the [official implementation](https://github.com/stepfun-ai/Step-Audio2/issues/65#issuecomment-3349733269).
Pass the full audio as a single input item; no caller-side splitting is needed.
Each audio item is limited to 60 seconds, based on the upstream guidance about quality
beyond one minute. Longer inputs raise `ValueError` instead of being truncated.

## Hardware Requirements

| Mode | GPU Configuration | VRAM Required |
| ------ | ------------------- | --------------- |
| ASR (S2T) | 1x GPU | ~20-25GB |
| TTS/S2ST (single GPU) | 1x GPU | ~40-50GB |
| TTS/S2ST (multi GPU) | 2x GPU | GPU0: ~28GB, GPU1: ~22GB |

**Tested on:**

- 1x NVIDIA H100 80GB (single-card S2ST)
- 2x NVIDIA A10 40GB (multi-card S2ST)

**Notes:**

- Single GPU mode requires high VRAM due to both stages sharing memory
- Multi GPU mode separates Stage 0 (Thinker) and Stage 1 (Token2Wav) across GPUs
- VRAM usage can be adjusted via `gpu_memory_utilization` in the deploy config

## Performance Benchmark

### vLLM-Omni vs Official Step-Audio2

Single request latency comparison between vLLM-Omni and official Step-Audio2 implementation.

| Task | Tokens | vllm-omni | Step-Audio2 | Speedup |
| ------ | -------- | ----------- | ------------- | --------- |
| S2ST | ~85 | 5.45s | 7.36s | **1.35x** |
| S2ST | ~160 | 6.67s | 13.92s | **2.09x** |
| S2ST | ~315 | 9.42s | 31.50s | **3.34x** |
| TTS | ~1024 | 16.65s | ~87s | **~5.2x** |

**Key observations:**

- Speedup increases with sequence length due to vLLM's efficient KV cache management
- TTS (pure generation) shows the largest speedup (~5x)
- S2ST benefits from optimized multi-stage pipeline

**Benchmark environment:**

- GPU: NVIDIA H100 80GB (single card)
- Model: Step-Audio-2-mini
- Warmup: 1 run, Measured: 3 runs (averaged)

### Async Chunk Streaming Performance

Comparison between sequential (non-async) and async chunk modes via `/v1/audio/speech` TTS endpoint.

| Mode | Mean TTFP | Mean E2E | Mean RTF | Audio Throughput |
| ------ | ----------- | ---------- | ---------- | ----------------- |
| Sequential | 4316ms | 4316ms | 0.938 | 1.07x realtime |
| **Async Chunk** | **1437ms** | 4362ms | 0.949 | 1.06x realtime |
| **Improvement** | **-67% (3x faster)** | ~same | ~same | ~same |

**Key observations:**

- Async chunk reduces **time-to-first-audio (TTFP) by 67%** (4.3s → 1.4s)
- E2E latency remains comparable — async chunk overlaps Thinker decode with Token2Wav synthesis
- RTF < 1 in both modes (real-time capable)
- Sequential mode: TTFP ≈ E2E (must wait for all audio tokens before synthesis starts)
- Async chunk mode: Token2Wav starts after first 28 tokens (chunk_size=25 + lookahead=3)

**Benchmark environment:**

- GPU: 4x NVIDIA RTX 3090 24GB (TP=2 for Thinker, 1 GPU for Token2Wav)
- Model: Step-Audio-2-mini
- Endpoint: `/v1/audio/speech` (10 prompts, concurrency=1)
- Measured via `bench_tts_serve.py`

## Installation

Make sure you have installed vLLM-Omni and all required dependencies:

```bash
# Install vLLM-Omni
pip install vllm-omni

# Install Step-Audio2 (REQUIRED for Token2Wav stage)
pip install step-audio2
```

## Model Setup

Step-Audio2 ships a custom Transformers configuration, so this model-specific
example enables remote code loading when it initializes the model.

### Option 1: Auto-download from HuggingFace (Recommended)

The script will **automatically download** the model on first run when a
HuggingFace model id is passed:

```bash
python end2end.py --query-type audio_to_text --model stepfun-ai/Step-Audio-2-mini
```

Models will be cached in `~/.cache/huggingface/hub/` for future use.

**Supported models and recommended task mapping** (matching upstream Step-Audio2):

| Task | Recommended Checkpoint | `--query-type` | Default Deploy Config |
| --- | --- | --- | --- |
| **ASR / S2ST** | `stepfun-ai/Step-Audio-2-mini` | `audio_to_text`, `audio_to_audio` | `step_audio_2_asr.yaml` / `step_audio_2.yaml` |
| **Verbatim TTS** | `stepfun-ai/Step-Audio-2-mini-Base` | `text_to_audio` | `step_audio_2_base.yaml` |
| **Deep-Thinking Speech (2-pass)** | `stepfun-ai/Step-Audio-2-mini-Think` | `think` | `step_audio_2_think.yaml` |

### Option 2: Manual Download (for offline use)

Download and use locally:

```bash
# Download from HuggingFace
hf download stepfun-ai/Step-Audio-2-mini --local-dir ./models/Step-Audio-2-mini

# Then use the local path
python end2end.py --query-type audio_to_text --model ./models/Step-Audio-2-mini
```

Ensure the model directory contains:

```text
Step-Audio-2-mini/
├── config.json
├── model.safetensors (or pytorch_model.bin)
├── tokenizer.json
├── tokenizer_config.json
└── token2wav/                           # Token2Wav models (REQUIRED)
    ├── speech_tokenizer_v2_25hz.onnx   # Audio tokenizer
    ├── campplus.onnx                    # Speaker encoder
    ├── flow.yaml                        # Flow model config
    ├── flow.pt                          # Flow model weights
    └── hift.pt                          # HiFT vocoder weights
```

## Usage Examples

### 1. Audio to Text (ASR - Speech Recognition)

Transcribe audio to text:

```bash
# Quick start - Using default model and test audio
python end2end.py --query-type audio_to_text \
    --model stepfun-ai/Step-Audio-2-mini

# Using your own audio file (model will auto-download)
python end2end.py --query-type audio_to_text \
    --audio-path /path/to/input.wav \
    --model stepfun-ai/Step-Audio-2-mini

# With custom question
python end2end.py --query-type audio_to_text \
    --audio-path input.wav \
    --model stepfun-ai/Step-Audio-2-mini \
    --question "What is the speaker saying?"
```

**Output**: Text transcription saved to `output_step_audio2/00000_text.txt`

### 2. Text to Audio (TTS - Speech Synthesis, Recommended: `Step-Audio-2-mini-Base`)

Convert text to speech using upstream `examples-base.py`'s two-segment `prompt_token_ids` encoding. Offline `--query-type text_to_audio` requires `Step-Audio-2-mini-Base` (or an explicit `--deploy-config` setting `step_audio2_variant: base`) and raises an error for non-Base checkpoints (for `Step-Audio-2-mini`, use online `/v1/audio/speech` or `/v1/chat/completions`):

```bash
# Step-Audio-2-mini-Base (default for --query-type text_to_audio)
python end2end.py --query-type text_to_audio \
    --text "你好呀，我是你的AI助手，很高兴认识你！" \
    --model stepfun-ai/Step-Audio-2-mini-Base
```

**Note**: Speaker voice is controlled by the `STEP_AUDIO2_DEFAULT_PROMPT_WAV` environment variable or the default prompt wav bundled with the model.

**Output**:

- Text: `output_step_audio2/00000_text.txt`
- Audio: `output_step_audio2/00000_output.wav` (24kHz)

### 3. Audio to Audio (S2ST)

Process input audio and generate output audio:

```bash
# Speech-to-speech (Step-Audio-2-mini)
python end2end.py --query-type audio_to_audio \
    --audio-path /path/to/source_audio.wav \
    --model stepfun-ai/Step-Audio-2-mini
```

### 4. Deep-Thinking Speech Dialogue (2-pass, `Step-Audio-2-mini-Think`)

Matches upstream `examples-think.py`: Pass 1 generates `<think>...</think>` reasoning text and Pass 2 appends `</think>\n\n<tts_start>` to generate the spoken response stopping at `<|EOT|>` (`151665`):

```bash
python end2end.py --query-type think \
    --audio-path /path/to/question.wav \
    --model stepfun-ai/Step-Audio-2-mini-Think
```

**Output**:

- Reasoning trace: `output_step_audio2/00000_think.txt`
- Final text: `output_step_audio2/00000_text.txt`
- Final audio: `output_step_audio2/00000_output.wav` (24kHz)

### Advanced Options

```bash
# Use custom deploy configuration
python end2end.py --query-type audio_to_text \
    --model stepfun-ai/Step-Audio-2-mini \
    --deploy-config /path/to/step_audio_2_asr.yaml

# Multiple prompts (for batch testing)
python end2end.py --query-type audio_to_text \
    --audio-path input.wav \
    --num-prompts 5

# Custom output directory
python end2end.py --query-type text_to_audio \
    --text "Test synthesis" \
    --output-dir ./my_outputs

# Enable detailed logging
python end2end.py --query-type audio_to_text \
    --audio-path input.wav \
    --enable-stats

# Adjust generation parameters
python end2end.py --query-type audio_to_text \
    --audio-path input.wav \
    --max-tokens 2048

# Use custom speaker voice via environment variable
STEP_AUDIO2_DEFAULT_PROMPT_WAV=/path/to/speaker.wav python end2end.py \
    --query-type text_to_audio \
    --text "Hello world"

# Use Ray backend for distributed processing
python end2end.py --query-type text_to_audio \
    --text "Hello world" \
    --worker-backend ray \
    --ray-address "auto"
```

## Configuration

### Deploy Configuration

`end2end.py` automatically selects the matching deploy config in `vllm_omni/deploy/` unless `--deploy-config` is provided:

- `step_audio_2.yaml`: Default 2-stage config for `Step-Audio-2-mini` (`Stage 0` Thinker on GPUs 0-1 with `tensor_parallel_size: 2` and 70% memory; `Stage 1` Token2Wav on GPU 1 with 20% memory)
- `step_audio_2_asr.yaml`: Single-stage Thinker-only config used for `--query-type audio_to_text`
- `step_audio_2_base.yaml`: Inherits `step_audio_2.yaml` and sets `step_audio2_variant: base` for `Step-Audio-2-mini-Base`
- `step_audio_2_think.yaml`: Inherits `step_audio_2.yaml`, selects the `step_audio_2_think` pipeline (enforcing `<|EOT|>` / `151665` stopping), sets `step_audio2_variant: think`, and raises default `max_tokens` to `2048`

For **single GPU** setup, edit a deploy config copy to use `devices: "0"` and `tensor_parallel_size: 1`.

### Sampling Parameters

- **Thinker (Stage 0)**:
    - Temperature: 0.7 (balanced creativity)
    - Top-p: 0.9
    - Max tokens: 2048 for `think`, 1024 otherwise (configurable via `--max-tokens`)
    - Repetition penalty: `1.0` for TTS (`Step-Audio-2-mini-Base`), `1.05` for ASR / Think, `1.1` for S2ST
    - Stop tokens: `step_audio_2_think` enforces `<|EOT|>` (`151665`); Think Pass 1 also sets `stop=["</think>"]`

- **Token2Wav (Stage 1)**:
    - Temperature: 0.0 (deterministic)
    - Operates in generation mode (not sampling)

## Common Issues

### 1. ImportError: No module named 's3tokenizer'

**Solution**: Install Step-Audio2 package:

```bash
pip install step-audio2
```

### 2. FileNotFoundError: prompt_wav file not found

**Solution**: Set the `STEP_AUDIO2_DEFAULT_PROMPT_WAV` environment variable to a valid audio file:

```bash
export STEP_AUDIO2_DEFAULT_PROMPT_WAV=/path/to/speaker.wav
python end2end.py --query-type text_to_audio --text "Hello"
```

Or ensure the default prompt wav (`default_female.wav`) exists in your model directory.

### 3. FileNotFoundError: token2wav models not found

**Solution**: Ensure your model directory has the complete `token2wav/` subdirectory with all ONNX and PyTorch models.

### 4. CUDA Out of Memory

**Solutions**:

- Use single GPU mode (set both stages to `devices: "0"`)
- Reduce `gpu_memory_utilization` in config
- Reduce `max_num_batched_tokens`
- Process fewer prompts at once

### 5. Model not found in registry

**Solution**: Ensure you're using vLLM-Omni's entry point with `--omni` flag or install vllm-omni properly:

```bash
pip install vllm-omni
```

## Output Files

The script generates files in the output directory (default: `output_step_audio2/`):

```text
output_step_audio2/
├── 00000_think.txt       # Reasoning trace from Thinker Pass 1 (--query-type think only)
├── 00000_text.txt        # Text output from Thinker stage
├── 00000_output.wav      # Audio output from Token2Wav stage (24kHz)
├── 00001_text.txt        # (if multiple prompts)
└── 00001_output.wav
```

## Performance Tips

1. **First run is slow**: Stage initialization takes 20-60 seconds
2. **Single GPU**: Set both stages to `devices: "0"` in config
3. **Multiple prompts**: Use `--num-prompts N` for batch testing
4. **Ray backend**: For multi-node or advanced scheduling
5. **Logging**: Use `--enable-stats` to debug performance issues

## Speaker Voice Configuration

The Token2Wav stage requires a speaker prompt wav for voice conditioning. It is automatically resolved in this order:

1. `STEP_AUDIO2_DEFAULT_PROMPT_WAV` environment variable (if set)
2. `{model_dir}/assets/default_female.wav`
3. `{model_dir}/default_female.wav`

If none are found, set the environment variable explicitly:

```bash
export STEP_AUDIO2_DEFAULT_PROMPT_WAV=/path/to/speaker.wav
```

**Guidelines for custom speaker prompt:**

- **Duration**: 3-10 seconds recommended
- **Quality**: Clean audio, minimal background noise
- **Format**: WAV, MP3, FLAC (will be resampled internally)
- **Content**: Clear speech, representative of target voice

## Example Workflow

Complete example from audio to final output:

```bash
# 1. ASR: Transcribe audio
python end2end.py --query-type audio_to_text \
    --audio-path interview.wav \
    --model ./models/Step-Audio-2-mini \
    --output-dir ./outputs

# 2. Check the transcription
cat ./outputs/00000_text.txt

# 3. TTS: Synthesize new speech (with custom voice using Step-Audio-2-mini-Base)
STEP_AUDIO2_DEFAULT_PROMPT_WAV=./speaker_samples/female_voice.wav \
python end2end.py --query-type text_to_audio \
    --text "The quick brown fox jumps over the lazy dog" \
    --model ./models/Step-Audio-2-mini-Base \
    --output-dir ./outputs

# 4. Listen to the result
# Audio saved to: ./outputs/00000_output.wav
```

## References

- [Step-Audio-2-mini-Base Guide](../../../docs/models/step_audio2_base.md)
- [Step-Audio-2-mini-Think Guide](../../../docs/models/step_audio2_think.md)
- [Step-Audio2 Paper](https://arxiv.org/abs/2507.16632)
- [vLLM-Omni Documentation](https://vllm-omni.readthedocs.io)
- [Step-Audio-2-mini on HuggingFace](https://huggingface.co/stepfun-ai/Step-Audio-2-mini)
- [Step-Audio-2-mini-Base on HuggingFace](https://huggingface.co/stepfun-ai/Step-Audio-2-mini-Base)
- [Step-Audio-2-mini-Think on HuggingFace](https://huggingface.co/stepfun-ai/Step-Audio-2-mini-Think)
