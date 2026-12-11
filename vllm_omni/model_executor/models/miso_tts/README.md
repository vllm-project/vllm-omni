# Miso TTS Installation

## Prerequisites

- Linux system with CUDA GPU
- Python 3.11+
- `uv` package manager

## Installation Steps

1. **Install Python headers** (Triton compiles a small C helper at first use):
   ```bash
   sudo apt-get update && sudo apt-get install -y python3.12-dev  # match your Python version
   ```

2. **Install vLLM**:
   ```bash
   uv pip install vllm==0.34.0 --torch-backend=auto
   ```

3. **Install vLLM-Omni with Miso TTS dependencies** (from the repo root):
   ```bash
   uv pip install -e ".[miso_tts]"
   ```

4. **Log in to Hugging Face**: Miso uses the Llama 3.2 text tokenizer from the gated
   [`meta-llama/Llama-3.2-1B`](https://huggingface.co/meta-llama/Llama-3.2-1B) repo.
   Accept its license on Hugging Face, then:
   ```bash
   hf auth login
   ```

## Running the Server

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve MisoLabs/MisoTTS \
  --omni \
  --port 8091
```

`vllm_omni/deploy/miso_tts.yaml` is loaded by default; pass `--deploy-config <path>` to override it.

## Making a Request

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MisoLabs/MisoTTS",
    "input": "Hello from Miso TTS",
    "voice": "0"
  }' \
  --output output.wav
```

## Notes

- The Mimi codec is loaded with `transformers.MimiModel` from [`kyutai/mimi`](https://huggingface.co/kyutai/mimi)
- `voice` is the speaker id as a string (`"0"` to `"9"`, default `"0"`); `max_new_tokens` caps generated frames (80 ms each)
