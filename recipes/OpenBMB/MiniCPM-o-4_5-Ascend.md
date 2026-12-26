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

On Ascend, stage 0 uses `additional_config.per_request_rope` to switch
between native RoPE and YaRN per request. Disable it when using prefix caching.
Older configurations can still use `enable_per_request_rope` or
`minicpmo_request_rope`. The canonical key takes precedence.

Use a local model directory in place of the model ID for offline serving.
Wait for `/health` before sending requests.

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

DSpark can accelerate ordinary chat generation. For native duplex DSpark,
use a dedicated endpoint with synchronous MRv2 Thinker scheduling
(`async_scheduling: false`). The session sampler verifies deterministic
drafts. Keep ordinary chat requests on a separate endpoint.

On a dedicated 910B1 duplex endpoint with a separate MRv2 Thinker, opt in
to CPU vision prefetch and batched audio preparation by adding this setting
to the same stage 0 entry under `platforms.npu.stages`. Merge it into any
existing `additional_config` mapping.

```yaml
additional_config:
  duplex_dedicated_preparation: true
```

This option defaults to off for separate stages. It does not enable DSpark
or bypass the 910B1 hardware check. A colocated single-NPU deployment
selects preparation automatically from its resolved placement.
