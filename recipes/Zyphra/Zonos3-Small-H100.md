# ZONOS3-Small

Use the [ZONOS3-Small Docker image](https://hub.docker.com/r/vllm/vllm-omni/tags?name=zonos3-small)
for the BF16 and INT8 H100 deployment files, or install from this repository
to also use the 1x H100 NVFP4 profile.

## Summary

- Vendor: Zyphra
- Model: `Zyphra/ZONOS3-Small` (61B parameters, 3.9B active per token)
- Task: Streaming TTS, voice cloning, sound generation, audio continuation, ASR, speech translation, audio captioning and text chat
- Mode: Online OpenAI-compatible serving
- Hardware: One or two NVIDIA H100 80 GB GPUs
- Maintainer: vLLM-Omni community

## When to use this recipe

Use a single-GPU profile to fit the model and codec on one H100 with NVFP4
or INT8 expert weights. Use two H100s to keep the weights in BF16 and split the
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
| 1x H100 80 GB (NVFP4) | BF16 linear layers and NVFP4 W4A16 CuTe-DSL MoE on GPU 0 | Shares GPU 0 via CUDA MPS | `zonos3_small_1gpu_nvfp4.yaml` |
| 1x H100 80 GB (INT8) | BF16 linear layers and INT8 W8A16 CuTe-DSL MoE on GPU 0 | Shares GPU 0 via CUDA MPS | `zonos3_small_1gpu.yaml` |
| 2x H100 80 GB (BF16) | BF16 with TP=2 on GPUs 0 and 1 | Shares GPU 1 via CUDA MPS | `zonos3_small.yaml` |

## Software environment

The `vllm/vllm-omni:zonos3-small` image bundles vLLM `0.35.0` and is available
for Linux amd64 and arm64. The host needs Docker and the NVIDIA Container
Toolkit.

## Command

Start a shell in the image. The working directory below makes the relative
deployment paths resolve to the files bundled in the image.

```bash
docker run --rm -it --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -w /app/vllm-omni vllm/vllm-omni:zonos3-small bash
```

Inside the container, choose one of the profiles below. The server
resolves `Zyphra/ZAC-1-hf` automatically. For a local copy, mount the codec
directory into the container and set `ZONOS3_CODEC_PATH` to the mounted
path. Checkpoints that include `wave_encoder.safetensors` (such as the
merged RL release on `Zyphra/ZONOS3-Small`) encode context audio (voice
references, ASR, translation, and chat inputs) through the wave encoder at
`refcomp_x_asr` frames per row; audio continuation (`task: "continue"`) and
earlier checkpoints without a wave encoder use `teacher.safetensors` and
`codec_encoder.safetensors`.

### One H100 with NVFP4 expert weights

```bash
vllm serve Zyphra/ZONOS3-Small \
  --omni \
  --host 0.0.0.0 \
  --deploy-config vllm_omni/deploy/zonos3_small_1gpu_nvfp4.yaml \
  --stage-init-timeout 600 \
  --port 8000
```

### One H100 with INT8 expert weights

```bash
vllm serve Zyphra/ZONOS3-Small \
  --omni \
  --host 0.0.0.0 \
  --deploy-config vllm_omni/deploy/zonos3_small_1gpu.yaml \
  --port 8000
```

### Two H100s with BF16 and TP=2

```bash
vllm serve Zyphra/ZONOS3-Small \
  --omni \
  --host 0.0.0.0 \
  --deploy-config vllm_omni/deploy/zonos3_small.yaml \
  --stage-init-timeout 600 \
  --port 8000
```

## Verification

Run the following examples in a second terminal on the host.

### Stream speech to a WAV file

Set `stream_format` to `audio` to save raw WAV bytes. With `stream` alone
the server sends server-sent events. Keep `out.wav` for the next examples.

```bash
curl -fsS http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Zyphra/ZONOS3-Small",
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
  "model": "Zyphra/ZONOS3-Small",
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
    "model": "Zyphra/ZONOS3-Small",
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
  "model": "Zyphra/ZONOS3-Small",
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

### Original H100 results

The image includes the development team's measurements for both H100
profiles, including burst and sustained throughput, latency, memory use
and the speech-to-text round trip. To read the original report without
starting the model, run this command on the host.

```bash
docker run --rm --entrypoint cat \
  vllm/vllm-omni@sha256:62e55bf4cc6adb15c79b945f0252d46a21616de5ddf6efb0962e579f31d6f0ac \
  /app/vllm-omni/recipes/Zyphra/Zonos3-Small-H100.md
```

Those runs used Python 3.12, CUDA 13.0, PyTorch `2.14.0+cu130` and vLLM
`0.35.0`. The report does not identify the exact vLLM-Omni revision.
Use the steps below to measure the build you deploy.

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
| Quantization | `nvfp4_per_token` (SM90 CuTe-DSL NVFP4 W4A16 MoE) or `int8_per_channel_weight_only` ([INT8 guide](../../docs/user_guide/quantization/int8.md), W8A16 MoE) on one H100, with BF16 CuTe-DSL skinny GEMM |
| Tensor parallelism | TP=2 for the BF16 language model on two H100s |
