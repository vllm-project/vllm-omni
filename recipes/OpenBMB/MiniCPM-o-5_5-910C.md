# MiniCPM-o 5.5 duplex speech on two Ascend 910C NPUs

Two 64 GiB Ascend 910C NPUs can serve short audio-only duplex sessions
with the existing [910B2 audio profile](MiniCPM-o-5_5-910B2.yaml). The BF16
Thinker uses TP2 across logical devices 0 and 1. The Talker shares device 0
and Code2Wav shares device 1. Start with the profile's 8192-token context
and two-session limit.

## Requirements

Follow the [NPU installation guide](../../docs/getting_started/installation/npu/npu.inc.md)
and the [Ascend speech prerequisites](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes).
Speech requires an external NPU port of StepAudio2 from `minicpmo-utils[tts]`
2.0.2. The smoke tests used this port with ONNX Runtime 1.32.0 in an image
built from `quay.nju.edu.cn/atlas-ci/vllm-ascend:v0.36.0rc0-a3` (aarch64).
Prepare a trusted local OpenBMB MiniCPM-o 5.5 snapshot with its reference
audio and vocoder assets. The tested snapshot was
`b2edea784972888c43d42ce5c76d97ea5814d4b9`.

To reproduce the smoke-test stack, check out vLLM-Omni
`053e2b07b117e1a3dd679d972981ed09a396d3f9` and use vLLM 0.36.0 built
from `770a0d5eab903ce8c34f7fd24334cb190dabae94` with the
[MiniCPM-o 5.5 implementation](https://github.com/vllm-project/vllm/pull/76852)
and a compatible vLLM-Ascend build.

## Serve

Run from the repository root with exactly two visible devices.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python -c 'import torch, torch_npu; assert torch.npu.device_count() == 2'
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
  --deploy-config recipes/OpenBMB/MiniCPM-o-5_5-910B2.yaml \
  --host 127.0.0.1 --port 8099 --parallel-stage-init \
  --stage-init-timeout 650 --init-timeout 750
```

## Verify

In a second shell, set `MODEL_PATH` to the same snapshot and follow the
[duplex client check](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes)
with `TAIL=2`. Check for the expected answer to the spoken question, a
successful `result.json` and a playable `output.wav`.

On the tested revision, the service returned text and nonempty audio for
a short Mandarin question and for two concurrent sessions. A separate
smoke test with server VAD enabled interrupted a response and received
text and audio for the follow-up question. These checks cover basic
operation. FDB v1.5 model-card score parity remains unverified.
