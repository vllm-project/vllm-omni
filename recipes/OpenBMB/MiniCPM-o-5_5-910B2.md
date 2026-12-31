# MiniCPM-o 5.5 duplex speech on two Ascend 910B2 NPUs

Use this experimental [audio profile](MiniCPM-o-5_5-910B2.yaml) for a short
spoken question and a streamed text and speech response. The BF16 Thinker
uses TP2 across logical devices 0 and 1. The Talker shares device 0 and
Code2Wav shares device 1. The profile limits the Thinker context to 8192
tokens and disables video and multimodal memory profiling to fit on two
64 GiB cards. Recheck memory before increasing the two-session limit.

## Requirements

Follow the [NPU installation guide](../../docs/getting_started/installation/npu/npu.inc.md)
and the [Ascend speech prerequisites](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes).
The test used Linux aarch64, driver 26.1.1.1 and CANN 9.3.0.P036. Speech
requires an external NPU port of StepAudio2. Use the three-stage pipeline
from this checkout with a trusted local OpenBMB MiniCPM-o 5.5 snapshot.

## Serve

Run from the repository root with exactly two visible devices. Keep the
scheduler's device assignment. The deployment uses parallel stage startup.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
python -c 'import torch, torch_npu; assert torch.npu.device_count() == 2'
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
  --deploy-config recipes/OpenBMB/MiniCPM-o-5_5-910B2.yaml \
  --host 127.0.0.1 --port 8099 --parallel-stage-init \
  --stage-init-timeout 650 --init-timeout 750
```

## Verify

In a second shell, set `MODEL_PATH` as above. Follow the
[duplex client check](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes)
with `TAIL=2`. With the Chinese reference voice, the Mandarin capital
question returned “中国的首都是北京。” and three nonempty audio chunks in
the single-session check. Chunk count can vary with the input. Allow for
playback buffering even after the first audio arrives.
