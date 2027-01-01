# MiniCPM-o 5.5 duplex speech on one Ascend 950DT

Use this experimental [audio profile](MiniCPM-o-5_5-950DT.yaml) for a short
spoken question and a streamed text and speech response. The BF16 Thinker
uses TP1. All three stages share logical device 0. The overlay inherits the
Ascend audio settings and changes the placement and memory budgets. Keep
the YAML files together in the checkout. Video is disabled, the Thinker
context is 8192 tokens and the session limit is two.

## Requirements

Follow the [NPU installation guide](../../docs/getting_started/installation/npu/npu.inc.md)
and the [Ascend speech prerequisites](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes).
The test used Linux aarch64, driver 25.6.rc3, CANN 9.3.0.P253 and about
80 GiB of visible device memory. Speech requires an external NPU port of
StepAudio2 and a trusted local OpenBMB MiniCPM-o 5.5 snapshot.

## Serve

Run from the repository root with one visible NPU. Use serial stage startup.
Parallel initialization exceeded the memory budget in the single-card test.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
python -c 'import torch, torch_npu; assert torch.npu.device_count() == 1'
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
  --deploy-config recipes/OpenBMB/MiniCPM-o-5_5-950DT.yaml \
  --host 127.0.0.1 --port 8099 --stage-init-timeout 650 --init-timeout 750
```

## Verify

In a second shell, set `MODEL_PATH` as above. Follow the
[duplex client check](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes)
with `TAIL=0.5`. With two seconds of trailing silence the model could
answer before the final commit and the client waited for a second reply.
With the shorter tail and the Chinese reference voice, the Mandarin capital
question returned “中国的首都是北京。” and four nonempty audio chunks in
the single-session check. Playback may need buffering between chunks.
