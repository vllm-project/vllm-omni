# Qwen3-Omni speech chat on Ascend A5 (950DT)

Serve `Qwen/Qwen3-Omni-30B-A3B-Instruct` on three Ascend 950DT NPUs with
one vLLM-Omni server. First check the Thinker with a text request. Then
generate a spoken reply and send the resulting WAV back for transcription.
You can test both audio paths without downloading a sample clip.

## Supported model contract

| Task | Input for this check | Requested modalities | Expected output |
| --- | --- | --- | --- |
| Text chat | One text prompt | `["text"]` | Nonempty text |
| Spoken reply | One short sentence | `["text", "audio"]` | Text and a base64-encoded, mono 24 kHz PCM16 WAV |
| Transcription | The generated WAV and a text instruction | `["text"]` | The spoken sentence |

Send non-streaming requests to [Chat Completions](../../docs/serving/chat_completions_api.md).
Use the [Instruct checkpoint](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/tree/26291f793822fb6be9555850f06dfe95f2d7e695)
with all 15 weight shards, the index, configuration, tokenizer and processor
files. The Thinking variant lacks the Talker needed to generate speech.

## Hardware and deployment

The test used one host with three 96 GiB NPUs. `npu-smi info -t topo`
reported `UB` between each pair of devices. The
[bundled configuration](../../vllm_omni/deploy/qwen3_omni_moe.yaml)
applies `platforms.npu` automatically. The tested profile uses BF16 and one
replica per stage. Device IDs are relative to `ASCEND_RT_VISIBLE_DEVICES`.

| Stage | Logical NPU | Tensor parallel size | `gpu_memory_utilization` per device |
| --- | --- | --- | --- |
| 0 · Thinker | 0, 1 | 2 | 0.60 |
| 1 · Talker | 2 | 1 | 0.60 |
| 2 · Code2Wav | 2 | 1 | 0.30 |

The Talker and Code2Wav share NPU 2, so their configured fractions add up
to 0.90 on that device. The text-only check uses just the Thinker,
but this launch loads all three stages.

## Software environment

For a new installation, follow the [NPU source installation steps](https://github.com/vllm-project/vllm-omni/blob/ebbdef53946f64ec1dbcdb7f1b9350af9a04aab1/docs/getting_started/installation/npu/npu.inc.md#L75-L97).
To match the tested Omni source, check out `ebbdef53946f64ec1dbcdb7f1b9350af9a04aab1`
in a fresh clone before installing. The test used that source on `PYTHONPATH`
in an existing Ascend development container. The published A5 image in the
guide was not independently tested.

| Component | Tested version |
| --- | --- |
| OS and Python | Ubuntu 22.04.5 LTS, Python 3.12.13 |
| Driver and CANN | `25.6.rc3.1`, `9.3.0.P253` |
| PyTorch and torch-npu | `2.13.0+cpu`, `2.13.0.post1` |
| Transformers | `5.19.0` |
| vLLM and vLLM Ascend | `0.35.0+empty`, `0.30.0.post2.dev232+ge1ee54b6c` |
| vLLM-Omni | [`ebbdef53`](https://github.com/vllm-project/vllm-omni/commit/ebbdef53946f64ec1dbcdb7f1b9350af9a04aab1) |

## Start the server

From the repository root, set `MODEL` to the local checkpoint directory.
Keep the served model name below so the [shared client](../../examples/online_serving/qwen3_omni/run_curl_multimodal_generation.sh)
can use its default model ID. The timeouts allow for weight loading and graph capture.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_TARGET_DEVICE=npu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MODEL=/path/to/Qwen3-Omni-30B-A3B-Instruct

vllm serve "$MODEL" --omni \
    --host 127.0.0.1 --port 8091 \
    --served-model-name Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --deploy-config vllm_omni/deploy/qwen3_omni_moe.yaml \
    --stage-init-timeout 600 --init-timeout 1200
```

## Verification

In a second terminal at the repository root, check that
`curl -fsS http://127.0.0.1:8091/v1/models` lists the served model.
Run the shared text example with Bash, curl and jq.
Expect a nonempty answer about an audio generation pipeline.

```bash
export NO_PROXY=localhost,127.0.0.1
bash examples/online_serving/qwen3_omni/run_curl_multimodal_generation.sh text '["text"]'
```

In the same terminal, run this check with Python and `requests`. It overwrites
`reply.wav` in the current directory, then sends that audio back to the
Thinker. Compare the two printed sentences.

```bash
python - <<'PY'
import base64
import wave
from pathlib import Path

import requests

def chat(content, modalities):
    body = {
        "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "messages": [{"role": "user", "content": content}],
        "modalities": modalities,
        "max_tokens": 64,
        "temperature": 0,
        "stream": False,
    }
    if "audio" in modalities:
        body["audio"] = {"format": "wav"}
    response = requests.post("http://127.0.0.1:8091/v1/chat/completions", json=body, timeout=180)
    response.raise_for_status()
    message = response.json()["choices"][0]["message"]
    assert message["content"].strip()
    print(message["content"])
    return message

message = chat("Say exactly: The sky is blue.", ["text", "audio"])
data = message["audio"]["data"]
Path("reply.wav").write_bytes(base64.b64decode(data, validate=True))
with wave.open("reply.wav", "rb") as wav:
    assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 24000, 2)
    assert any(wav.readframes(wav.getnframes()))
    print(wav.getnframes(), "frames")

chat([
    {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + data}},
    {"type": "text", "text": "Transcribe the speech in English."},
], ["text"])
PY
```

## Supported features and verification results

| Feature | Scope on this profile |
| --- | --- |
| [Stage configuration](../../docs/configuration/stage_configs.md) | Default NPU placement, `PIECEWISE` mode and internal `async_chunk` enabled |
| [Online serving](../../examples/online_serving/qwen3_omni/README.md) | Text and speech checks above, one request at a time |
| Other [model capabilities](../../docs/models/supported_models.md) | Image and video input, HTTP streaming, offline inference and concurrent requests were not tested here |

On one server instance, the shared text request and both speech requests
returned HTTP 200. The speech check printed `The sky is blue.`, `28245 frames`
and `The sky is blue.` again. The frame count can vary. Check for non-silent
audio and a matching transcript. This short round trip does not measure
speech quality or throughput.

Maintained by the vLLM-Omni community.
