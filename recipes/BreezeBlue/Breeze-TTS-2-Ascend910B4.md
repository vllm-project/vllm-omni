# Breeze-TTS-2 on Ascend 910B4

Serve [Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) on a single
Ascend 910B4, with one talker stage and one codec stage on the same device.
The validated streaming path returns 24 kHz mono, signed 16-bit PCM in SSE.

## Hardware and software

| Component | Validated configuration |
| --- | --- |
| Accelerator | 1 × Ascend 910B4, 32 GiB HBM, TP=1, PP=1 |
| Driver and toolkit | HDK 26.1.1, CANN 9.3.0.P253, matching NNAL ATB |
| Python and PyTorch | Python 3.12.13, torch 2.13.0+cpu, torch-npu 2.13.0.post1 |
| Serving runtime | vLLM 0.35.0+empty, vLLM-Ascend development build `0.30.0.post2.dev232+ge1ee54b6c` |

Follow the [NPU installation guide](../../docs/getting_started/installation/npu.md)
for the checked-out vLLM-Omni revision. Load the matching CANN and NNAL ATB
environments. Set `MODEL_DIR` to a local copy of the released, unquantized
checkpoint, including its tokenizer. This recipe does not qualify other
Ascend hardware or runtime combinations.

## Start the server

From the vLLM-Omni checkout:

```bash
vllm-omni serve "$MODEL_DIR" --omni \
  --deploy-config vllm_omni/deploy/breeze_tts.yaml \
  --served-model-name breeze-tts-2 --host 127.0.0.1 --port 8091
```

Do not supply a separate tokenizer path. The deployment uses eager execution
and leaves two sequence slots for classifier-free guidance (CFG).

## Verify SSE PCM

```bash
curl --fail http://127.0.0.1:8091/health
curl --fail --no-buffer http://127.0.0.1:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "breeze-tts-2",
    "input": "你好，欢迎收听。",
    "response_format": "pcm",
    "stream": true,
    "stream_format": "sse",
    "seed": 42,
    "max_new_tokens": 192,
    "extra_params": {"temperature": 0.0, "guidance_scale": 1.0}
  }' > breeze.sse
```

Expect nonempty `speech.audio.delta` events followed by `speech.audio.done`
with `truncated: false`. See the [speech API](../../docs/serving/speech_api.md)
for event fields and audio decoding.

## Optional greedy depth replay

Restart the same server with `VLLM_OMNI_BREEZE_NPU_GREEDY_GRAPH=1` to opt into
depth replay for supported single-request BF16 greedy decoding with CFG
scale 1. Replay is off by default. Requests outside the supported shape or
sampling conditions use the ordinary path. Leave the flag unset to use
eager execution without replay.

When benchmarking, warm up both arms and hold the checkpoint, text, and
sampling parameters fixed. Save the received audio chunks and assembled WAV;
measure total time, first audio, real-time factor and audio underruns.
A lower end-to-end latency does not imply continuous real-time playback.
