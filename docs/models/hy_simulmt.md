# Hy-SimulMT

[Hy-SimulMT-30B-A3B](https://huggingface.co/tencent/Hy-SimulMT-30B-A3B) translates
speech between Chinese and English. Both endpoints return translated text.
Send an explicit source language with each upload.

| Endpoint | Source language | Output language |
| --- | --- | --- |
| `/v1/audio/translations` | `zh` | English |
| `/v1/audio/transcriptions` | `en` | Chinese |
| `/v1/audio/transcriptions` | `zh` | English |

Clips must be nonempty and at most 30 seconds after resampling to 16 kHz.
The model rejects unsupported languages and directions. Set `stream=true` to
receive translation deltas after uploading the full clip. The `prompt` field
provides optional text context before the audio marker. The Realtime adapter
uses that same field internally through `SpeechToTextParams.request_prompt`
when it submits a full audio snapshot with prior translation context.

## Serve the checkpoint

```bash
vllm-omni serve tencent/Hy-SimulMT-30B-A3B --omni --port 8000
```

```bash
curl --fail-with-body http://localhost:8000/v1/audio/translations \
  -F file=@chinese.wav -F language=zh -F response_format=json

curl --fail-with-body http://localhost:8000/v1/audio/transcriptions \
  -F file=@english.wav -F language=en -F response_format=json
```

The deployment uses one BF16 stage and greedy decoding, with a 64-token
generation budget from the checkpoint configuration. A translation can hit
this limit before the end of the clip. For longer clips, increase the output
budget with a form field such as `-F max_completion_tokens=128` on either audio
endpoint. The 30-second input limit still applies.

The decoder and output head use upstream vLLM Hunyuan V3 numerics. The native
head runs at the loaded model dtype even though the checkpoint enables the
reference FP32 head.

The audio tower resets convolution positions every 100 mel frames and groups
eight such chunks per attention window. Convolution padding produces 13
encoder frames per full chunk. The adapter pairs frames across the encoded
clip, zero-pads an odd final frame, and projects to the decoder hidden size.
At 30 seconds, the 3,000 mel frames produce 195 decoder audio embeddings.

See the [GPU validation recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Tencent/Hy-SimulMT.md)
for model pins, hardware requirements and reference comparison commands.
