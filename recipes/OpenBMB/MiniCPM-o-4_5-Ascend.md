# MiniCPM-o 4.5 on two Ascend cards

## Features

- The Thinker runs on the second visible NPU with the model's 40,960-token context.
- Talker and Code2Wav have one replica per card. Talker uses K16 codec feedback.
  Code2Wav uses five CFM steps and micro-batches of eight and four.
- The profile uses MRv2 and serves ordinary chat and native duplex sessions.
  The public checkpoint uses Ngram 7 by default.

## Start the service

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 vllm serve openbmb/MiniCPM-o-4_5 \
  --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_2device.yaml
```

For Turn-only HTTP serving, use `vllm_omni/deploy/minicpmo_4_5_2device_turn.yaml`
instead. This is the A3 Seed-TTS Nightly profile. It uses fixed YaRN so Thinker
can reuse KV prefixes with Ngram. Keep the Duplex profile above for native sessions.

If upgrading, replace the former two-device `2gpu` filename with the `2device`
path above. The A3 Nightly keeps its Seed-TTS test ID. Starting with the Turn
switch in #11863, client TTFT measures the first streamed text delta. Earlier
Duplex runs waited for the complete Thinker text. Start a new TTFT baseline
at that boundary. The C64 run also records WER and speaker similarity.

On Ascend, stage 0 uses `additional_config.enable_per_request_rope` to switch
between native RoPE and YaRN per request. Disable it when using prefix caching.
Older configurations can still use `minicpmo_request_rope`. Update overlays to
the new name because it takes precedence when both keys are present.

Use a local model directory in place of the model ID for offline serving.
Wait for `/health` before sending requests. The chat-capable frontend qualifies
prefill graphs during startup. The session-only frontend selected by
`--duplex-engine-backend-as-process` skips this warmup.

## Optional Thinker DSpark

Set the following on stage 0 under `platforms.npu.stages` in the deployment
YAML. An upstream model ID uses the normal Hub cache and download path.
You can also download the draft with `hf download` and set `model` to the
local directory.

```yaml
async_scheduling: false
speculative_config:
  method: dspark
  model: Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm
  num_speculative_tokens: 7
  draft_tensor_parallel_size: 1
```

DSpark can accelerate ordinary chat generation. Native duplex requests use
their session sampler and skip drafts.
