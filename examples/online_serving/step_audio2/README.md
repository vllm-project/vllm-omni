# Step-Audio2: Online serving

This directory contains examples for running Step-Audio2 variants with vLLM-Omni's online serving API.

## Recommended Checkpoint and Endpoint by Task

Following upstream Step-Audio2 (`examples.py`, `examples-base.py`, `examples-think.py`):

| Task | Recommended Checkpoint | Deploy Config | Chat Template | Endpoint |
| --- | --- | --- | --- | --- |
| **Verbatim TTS** | `stepfun-ai/Step-Audio-2-mini-Base` | `step_audio_2_base.yaml` | `step_audio2_base.jinja` | `/v1/audio/speech` (`openai_speech_client.py`) |
| **ASR / S2TT / S2ST / Conversation** | `stepfun-ai/Step-Audio-2-mini` | `step_audio_2_async_chunk.yaml` or `step_audio_2.yaml` | `step_audio2.jinja` | `/v1/chat/completions` (`openai_chat_completion_client.py`) |
| **Deep-Thinking Speech Dialogue (2-pass)** | `stepfun-ai/Step-Audio-2-mini-Think` | `step_audio_2_think.yaml` | `step_audio2.jinja` | `/v1/chat/completions` (`--query-type think`) |

See the [Step-Audio-2-mini-Base guide](../../../docs/models/step_audio2_base.md) and [Step-Audio-2-mini-Think guide](../../../docs/models/step_audio2_think.md) for deployment details, stop-token handling, and tokenization boundary notes.

## Installation

Please refer to [README.md](../../../README.md)

## Launch the Server

Run these commands from the repository root. `--chat-template` is required for all
variants because the checkpoints bundle a generic Qwen `<|im_start|>` template.

### 1. Step-Audio-2-mini (ASR / S2ST / Conversation)

```bash
# Async chunk mode (recommended — lower first-packet latency)
vllm serve stepfun-ai/Step-Audio-2-mini --omni --port 8092 \
    --deploy-config vllm_omni/deploy/step_audio_2_async_chunk.yaml \
    --chat-template vllm_omni/transformers_utils/chat_templates/step_audio2.jinja \
    --trust-remote-code
```

Sequential mode:

```bash
vllm serve stepfun-ai/Step-Audio-2-mini --omni --port 8092 \
    --deploy-config vllm_omni/deploy/step_audio_2.yaml \
    --chat-template vllm_omni/transformers_utils/chat_templates/step_audio2.jinja \
    --trust-remote-code
```

### 2. Step-Audio-2-mini-Base (Recommended for Verbatim TTS)

```bash
vllm serve stepfun-ai/Step-Audio-2-mini-Base --omni --port 8092 \
    --deploy-config vllm_omni/deploy/step_audio_2_base.yaml \
    --chat-template vllm_omni/transformers_utils/chat_templates/step_audio2_base.jinja \
    --trust-remote-code
```

### 3. Step-Audio-2-mini-Think (Two-Pass Reasoning + Speech)

```bash
vllm serve stepfun-ai/Step-Audio-2-mini-Think --omni --port 8092 \
    --deploy-config vllm_omni/deploy/step_audio_2_think.yaml \
    --chat-template vllm_omni/transformers_utils/chat_templates/step_audio2.jinja \
    --trust-remote-code
```

## Step-Audio R1.1 single-turn streaming

R1.1 uses the Step-Audio2 Thinker and the decoder from Step-Audio-2-mini. The
R1.1 profile loads the Mini `token2wav/` assets separately and runs both stages
on one GPU. The BF16 profile was tested on an RTX 6000D (84 GB).

```bash
vllm serve stepfun-ai/Step-Audio-R1.1 --omni --port 8092 --trust-remote-code \
    --served-model-name step-audio-r11 \
    --deploy-config vllm_omni/deploy/step_audio_r11.yaml \
    --chat-template vllm_omni/transformers_utils/chat_templates/step_audio2.jinja
```

For offline use, pass a local R1.1 checkpoint as the model argument and add
`--stage-overrides '{"1":{"hf_overrides":{"token2wav_path":"/models/Step-Audio-2-mini/token2wav"}}}'`.
The voice prompt can be selected with `STEP_AUDIO2_DEFAULT_PROMPT_WAV`.

Send a complete WAV and read the response as SSE. Each audio delta contains a
base64-encoded WAV chunk at 24 kHz. The stream ends with `[DONE]`.

```bash
python - input.wav <<'PY' | curl -NsS http://localhost:8092/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
import base64
import json
import sys
from pathlib import Path

audio = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode()
print(json.dumps({
    "model": "step-audio-r11",
    "messages": [
        {"role": "system", "content": "Listen to the caller and repeat the sentence."},
        {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio}"}}]},
        {"role": "assistant", "content": "<tts_start>"},
    ],
    "modalities": ["audio"],
    "audio": {"format": "wav", "voice": "default"},
    "continue_final_message": True,
    "add_generation_prompt": False,
    "stream": True,
    "sampling_params_list": [
        {"temperature": 0, "max_tokens": 256, "detokenize": True, "stop_token_ids": [151665, 151694]},
        {"temperature": 0, "max_tokens": 1, "detokenize": False},
    ],
}))
PY
```

## Send Requests

### Verbatim TTS via `/v1/audio/speech` (Recommended: `Step-Audio-2-mini-Base`)

```bash
cd examples/online_serving/step_audio2

# Python client (defaults to stepfun-ai/Step-Audio-2-mini-Base)
python openai_speech_client.py --text "你好呀，我是你的AI助手，很高兴认识你！"

# With custom instruction
python openai_speech_client.py --text "Hello, welcome to Step-Audio2." \
    --instructions "Read this paragraph at a natural pace."

# Save to specific file
python openai_speech_client.py --text "你好世界" -o output.wav

# Or against a Step-Audio-2-mini server
python openai_speech_client.py --model stepfun-ai/Step-Audio-2-mini --text "你好世界"
```

Or via curl:

```bash
bash run_curl.sh tts

# Or direct curl:
curl -X POST http://localhost:8092/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"model":"stepfun-ai/Step-Audio-2-mini-Base","input":"你好呀，我是你的AI助手，很高兴认识你！","voice":"default"}' \
    --output output.wav
```

This endpoint bypasses the chat template and directly triggers TTS mode (using upstream two-segment `prompt_token_ids` encoding for Base).

**Note**: Speaker voice is controlled by `STEP_AUDIO2_DEFAULT_PROMPT_WAV` env var on the server side.

### Chat Completions (ASR / S2ST / Think)

```bash
# Audio to Text (ASR, Step-Audio-2-mini)
python openai_chat_completion_client.py --query-type audio_to_text

# Audio to Audio (S2ST, Step-Audio-2-mini)
python openai_chat_completion_client.py --query-type audio_to_audio --audio-path /path/to/input.wav

# Deep-thinking speech dialogue (2-pass, Step-Audio-2-mini-Think)
python openai_chat_completion_client.py --query-type think --audio-path /path/to/round1.wav

# Multi-turn deep-thinking dialogue (strips <think> between rounds)
python openai_chat_completion_client.py --query-type think \
    --audio-path /path/to/round1.wav \
    --extra-audio-paths /path/to/round2.wav
```

| Argument | Description |
| --- | --- |
| `--query-type`, `-q` | `audio_to_text`, `text_to_audio`, `audio_to_audio`, `think` |
| `--audio-path`, `-a` | Path to input audio file (local or URL) |
| `--extra-audio-paths` | Additional audio inputs for multi-turn `think` mode |
| `--text`, `-t` | Text to synthesize (for `text_to_audio` mode) |
| `--prompt`, `-p` | Custom system prompt / instruction |
| `--model`, `-m` | Model name (defaults to `stepfun-ai/Step-Audio-2-mini-Think` for `think`, or `stepfun-ai/Step-Audio-2-mini` otherwise) |
| `--max-tokens` | Max Thinker tokens (default: `2048` for `think`, `1024` otherwise) |
| `--output-dir`, `-o` | Output directory for audio files (default: `output_online`) |
| `--api-base` | API base URL (default: `http://localhost:8092/v1`) |

### Curl

```bash
# ASR (Step-Audio-2-mini)
bash run_curl.sh audio_to_text

# Verbatim TTS via /v1/audio/speech (Step-Audio-2-mini-Base)
bash run_curl.sh tts

# S2ST (Step-Audio-2-mini)
bash run_curl.sh audio_to_audio

# Two-pass reasoning + speech (Step-Audio-2-mini-Think)
bash run_curl.sh think
```

## Output

- **Text output**: Printed to console (in `think` mode, both Pass 1 `<think>...</think>` reasoning and Pass 2 spoken transcript are logged)
- **Audio output**: Saved to `output_online/audio_0.wav` (or `output_online/round_0_audio.wav` in `think` mode, 24kHz WAV)

## Performance

### Async Chunk vs Sequential

Benchmark via `/v1/audio/speech` (4x RTX 3090, 10 prompts, concurrency=1):

| Mode | Mean TTFP | Mean E2E | Mean RTF |
| --- | --- | --- | --- |
| Sequential | 4316ms | 4316ms | 0.938 |
| **Async Chunk** | **1437ms** | 4362ms | 0.949 |

Async chunk reduces TTFP by **67%** by streaming audio token chunks from Thinker to Token2Wav as they are generated. RTF < 1 in both modes (real-time capable).

### Token2Wav Performance Options

The Token2Wav stage (`StepAudio2Token2WavForConditionalGeneration`) exposes several optimization controls (via deploy config or `STEP_AUDIO2_TOKEN2WAV_*` environment variables, where env vars take precedence).

Measured on **1x NVIDIA A100 80GB PCIe** (CUDA 13.0, PyTorch 2.14, TensorRT 11.5, single-GPU overlay with `stepfun-ai/Step-Audio-2-mini` on `seed-tts-eval`):

| Option | Default | Effect & Scope | Tradeoff / Notes |
| --- | --- | --- | --- |
| Flow FP16 (`STEP_AUDIO2_TOKEN2WAV_FLOAT16` or Stage 1 `dtype: float16` on CUDA) | Off (opt-in) for all bundled deploy configs (`step_audio_2.yaml`, `step_audio_2_base.yaml`, `step_audio_2_async_chunk.yaml`) | Cuts Token2Wav VRAM by ~2.0 GiB and speeds up offline 5s synthesis by 17.5%; pairs with FP16 DiT TRT. HiFT vocoder stays FP32. | Left opt-in for stock CUDA deploys because without TRT, pure PyTorch eager streaming is ~13.8% slower than FP32 (2509.2 -> 2856.2 ms) due to autocast/small-kernel overhead. Enable via `STEP_AUDIO2_TOKEN2WAV_FLOAT16=1` (or Stage 1 `dtype: float16`) when pairing with DiT TRT or prioritizing VRAM savings. |
| Device CAM++ (`STEP_AUDIO2_TOKEN2WAV_DEVICE_SPK`, `STEP_AUDIO2_TOKEN2WAV_SPK_TRT`) | Off on stock CUDA (`On` on Ascend NPU, and `On` when `STEP_AUDIO2_TOKEN2WAV_TRT=1`; `SPK_TRT` follows TRT) | Runs speaker embedding on CUDA/NPU (Torch or TRT) instead of CPU `onnxruntime`, cutting cold prompt setup by ~42.8% (200 -> 115 ms). | Applies only to cold / uncached prompts; steady-state requests using cached `STEP_AUDIO2_DEFAULT_PROMPT_WAV` see no end-to-end change. |
| DiT TensorRT (`STEP_AUDIO2_TOKEN2WAV_TRT`) | Off (opt-in) | Accelerates Token2Wav 5s by 5.74x (offline) / 7.72x (streaming) with unchanged WER/UTMOS. | Default profile (`b16/l3000/c1000`) adds ~4.5 GiB device memory (`nvidia-smi`). First run builds `.plan` engines into `STEP_AUDIO2_TOKEN2WAV_TRT_CACHE_DIR`. |
| Multi-request Batched CFM (`STEP_AUDIO2_TOKEN2WAV_BATCHED_CFM`) | Off (opt-in) | Isolates per-request stream state and batches compatible Euler CFM steps when `STEP_AUDIO2_TOKEN2WAV_TRT=1` and Stage 1 `max_num_seqs > 1` (falling back to single-stream execution otherwise). | Bundled deploy configs keep Stage 1 at `max_num_seqs: 1`. Enable via `STEP_AUDIO2_TOKEN2WAV_BATCHED_CFM=1` alongside `STEP_AUDIO2_TOKEN2WAV_TRT=1` for concurrent streaming; at `max_num_seqs: 8` on 1x A100 80GB, Batched CFM adds +16.5% throughput and -21.5% TTFP over unbatched concurrency. |

#### Deployment Notes and Limitations

- **Tightening the DiT TRT profile**: When overriding `STEP_AUDIO2_TOKEN2WAV_TRT_MAX_CACHE_LEN` for streaming, set it to `>= 600` (e.g., `640` or `768`). The default `default_female.wav` prompt plus `estimator_cache_keep=100` uses 552 cache frames, so `512` falls back to PyTorch on the first request.
- **Single-GPU high concurrency vs. streaming continuity**: Increasing Stage 1 `max_num_seqs` from `1` to `8` (`async_chunk: true`) on a single A100 80GB cuts C=8 TTFP P50 by 6.60x (10.26s -> 1.55s) and doubles throughput (2.02x, 3.57 -> 7.21 audio_s/s), while Batched CFM lowers `Underrun P50` from 0.253s to 0.029s. However, co-locating Thinker + 8 concurrent Token2Wav streams on one GPU adds ~9.1 GiB VRAM (50.4 -> 59.5 GiB) and causes compute/scheduling contention after early playback starts (C=8 continuity OK rate drops from 98.44% to 57.81%, `Underrun P99 = 4.83s`). For high-concurrency low-underrun serving, cap single-GPU Stage 1 `max_num_seqs` at `2`–`4`, place Thinker and Token2Wav on separate GPUs, or add a `200`–`500 ms` client-side playback buffer.

Example launch enabling DiT TensorRT:

```bash
STEP_AUDIO2_TOKEN2WAV_TRT=1 \
vllm serve stepfun-ai/Step-Audio-2-mini --omni --port 8092 \
    --deploy-config vllm_omni/deploy/step_audio_2_async_chunk.yaml \
    --chat-template vllm_omni/transformers_utils/chat_templates/step_audio2.jinja \
    --trust-remote-code
```

## Troubleshooting

### Server not responding

- Check if the server is running: `curl http://localhost:8092/v1/models`
- Verify the port number matches

### FileNotFoundError: prompt_wav file not found

- Ensure `default_female.wav` exists at `{model_dir}/assets/default_female.wav`
- Or set `STEP_AUDIO2_DEFAULT_PROMPT_WAV` environment variable when launching the server

### Audio not generated

- For verbatim TTS, use `/v1/audio/speech` (`openai_speech_client.py`) with `Step-Audio-2-mini-Base`
- For chat completions speech output, ensure the final assistant turn ends with `<tts_start>` and `continue_final_message=true`, `add_generation_prompt=false`
- For `Step-Audio-2-mini-Think`, use `--query-type think` (two-pass `/v1/chat/completions`); `/v1/audio/speech` is rejected for the `think` variant

### Out of memory

- Reduce `gpu_memory_utilization` in the deploy config
- Use a smaller batch size
