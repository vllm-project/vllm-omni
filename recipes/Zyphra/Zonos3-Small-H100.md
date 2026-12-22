# ZONOS3-Small on NVIDIA H100

> **Prerequisite** — This recipe requires a vLLM-Omni build with the ZONOS3-Small
> pipeline and deployment files listed below. Upstream `main` at
> `865b0c4` lacks those files. This recipe alone does not enable the model.

## Summary

- Vendor: Zyphra
- Model: `Zyphra/ZONOS3-Small` (61B parameters, 3.9B active per token)
- Task: Streaming TTS, voice cloning, sound generation, audio continuation, ASR, speech translation, audio captioning and text chat
- Mode: Online OpenAI-compatible serving
- Hardware: One or two NVIDIA H100 80 GB GPUs
- Maintainer: vLLM-Omni community

## When to use this recipe

Use the single-GPU profile to fit the model and codec on one H100 with INT8
expert weights. Use two H100s to keep the weights in BF16 and split the
language model across both GPUs with tensor parallelism (TP).

## Supported model contract

Stage 0 (`Zonos3SmallForConditionalGeneration`) returns text directly for
chat and speech recognition. For audio generation it streams 10 codebooks at
15 frames per second to Stage 1 (`Zonos3CodecDecoderStage`), which decodes
them into 44.1 kHz mono audio.

| Task | Endpoint | Input and controls |
| --- | --- | --- |
| TTS | `/v1/audio/speech` | Text in `input`, optional `instructions`, `extra_params.pauses` and `extra_params.history` |
| Voice cloning | `/v1/audio/speech` | Supply `ref_audio` or `ref_audio_codes`. Pre-encoded codes require `ref_text` and 10 equal-length rows of frame IDs. |
| Sound generation | `/v1/audio/speech` | Describe the sound in `input` and set `extra_params.task` to `generate`. |
| Audio continuation | `/v1/audio/speech` | Set `extra_params.task` to `continue` and supply a reference waveform or codes. |
| ASR and audio captioning | `/v1/chat/completions` | Supply `audio_url` or `input_audio` and set `chat_template_kwargs.task` to `asr` or `caption`. |
| Speech translation and chat | `/v1/chat/completions` | Use a text prompt with the audio for translation, or text alone for chat. |

## References

- [ZONOS3-Small model card](https://huggingface.co/Zyphra/ZONOS3-Small) and [ZAC-1 codec](https://huggingface.co/Zyphra/ZAC-1-hf)
- [Speech API](../../docs/serving/speech_api.md)
- Pipeline: `vllm_omni/model_executor/models/zonos3_small/pipeline.py`

## Hardware

| Profile | Stage 0 | Stage 1 | File under `vllm_omni/deploy/` |
| --- | --- | --- | --- |
| 1x H100 80 GB | BF16 linear layers and INT8 W8A16 MoE on GPU 0 | Shares GPU 0 via CUDA MPS | `zonos3_small_1gpu.yaml` |
| 2x H100 80 GB | BF16 with TP=2 on GPUs 0 and 1 | Shares GPU 1 via CUDA MPS | `zonos3_small.yaml` |

## Software environment

The development environment used Linux x86_64, Python 3.12, CUDA 13.0, PyTorch
`2.14.0+cu130` and vLLM `0.35.0` with a development build of vLLM-Omni.
The exact Omni revision was not recorded.

## Command

Run one of the following commands from the root of a checkout that includes
the selected deployment file. The server resolves `Zyphra/ZAC-1-hf` by
default. To use a local codec directory, export `ZONOS3_CODEC_PATH=/path/to/zac1`
before starting the server. Raw waveform inputs require the w2v-BERT teacher
(`teacher.safetensors`) and ZAC-1 encoder (`codec_encoder.safetensors`).

### One H100 with INT8 expert weights

```bash
vllm serve Zyphra/ZONOS3-Small \
  --omni \
  --served-model-name zonos3-small \
  --deploy-config vllm_omni/deploy/zonos3_small_1gpu.yaml \
  --port 8000
```

### Two H100s with BF16 and TP=2

```bash
vllm serve Zyphra/ZONOS3-Small \
  --omni \
  --served-model-name zonos3-small \
  --deploy-config vllm_omni/deploy/zonos3_small.yaml \
  --port 8000
```

## Verification

### Stream speech to a WAV file

Set `stream_format` to `audio` to save raw WAV bytes. With `stream` alone
the server sends server-sent events. Keep `out.wav` for the next examples.

```bash
curl -fsS http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "zonos3-small",
    "input": "The quick brown fox jumps over the lazy dog.",
    "response_format": "wav",
    "stream": true,
    "stream_format": "audio"
  }' \
  -o out.wav
```

### Clone the voice from the generated clip

```bash
curl -fsS http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -o cloned.wav --data-binary @- <<EOF
{
  "model": "zonos3-small",
  "input": "Hello from a voice cloned directly from a raw waveform.",
  "ref_audio": "data:audio/wav;base64,$(base64 < out.wav | tr -d '\n')",
  "ref_text": "The quick brown fox jumps over the lazy dog.",
  "response_format": "wav"
}
EOF
```

### Generate a sound

```bash
curl -fsS http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "zonos3-small",
    "input": "A loud thunderclap followed by heavy rain.",
    "response_format": "wav",
    "extra_params": {"task": "generate"}
  }' \
  -o rain.wav
```

### Transcribe the generated speech

Check that the transcript in `choices[0].message.content` matches the original
sentence. Change `asr` to `caption` to request a description of the audio.

```bash
curl -fsS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data-binary @- <<EOF
{
  "model": "zonos3-small",
  "messages": [{
    "role": "user",
    "content": [{
      "type": "audio_url",
      "audio_url": {"url": "data:audio/wav;base64,$(base64 < out.wav | tr -d '\n')"}
    }]
  }],
  "chat_template_kwargs": {"task": "asr"},
  "temperature": 0.0
}
EOF
```

## Notes

### Measure streaming performance

Use the [serving benchmark](../../docs/cli/bench/serve.md) with the
`openai-audio-speech` backend. Record the exact vLLM-Omni revision, deployment
file, prompts, warmup and request count for each profile. Keep the generated
audio and timing logs with the results.

- For burst traffic, submit 1, 4 or 16 requests together and let each batch finish.
- For sustained traffic on one H100, keep 1, 16 or 32 requests in flight by replacing each completed request immediately.
- Report p50 and p95 time to first audio, real-time factor (generation time divided by audio duration) and aggregate throughput (seconds of decoded audio per second of wall time).
- Measure peak memory per GPU, including the KV cache and ZAC-1 decoder. Check the output for gaps and truncation before comparing throughput.

## Supported features

| Feature | Configuration in the development build |
| --- | --- |
| [Streaming speech](../../docs/serving/speech_api.md) | PCM or WAV via the two-stage [async chunk](../../docs/design/feature/async_chunk.md) pipeline and `SharedMemoryConnector` |
| CUDA graphs | `FULL_AND_PIECEWISE` for Stage 0 and per-batch and frame-count graphs for the Stage 1 ZAC-1 decoder |
| [Quantization](../../docs/user_guide/quantization/int8.md) | `int8_per_channel_weight_only` on one H100 with SM90 CuTe-DSL skinny GEMM and W8A16 MoE |
| Tensor parallelism | TP=2 for the BF16 language model on two H100s |
