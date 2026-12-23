# MiniMax-H3 standalone encoder with Independent Stage Execution

The `minimax_h3_s0_only` pipeline runs only Encoder Stage 0 and returns its
conditioning through the native `POST /v1/run` endpoint. It does not create or
execute a DiT or decoder stage. It reuses the unified text/video/audio encoder:
video and audio VAEs are loaded with `encode_only=True` for conditioning.

!!! note "Validation status"
    A manual `/v1/run` text-encoder request was exercised on vLLM-Omni
    `4b63581` (v0.33.0rc1), an earlier revision than this branch. The client
    payload contract below is covered on this revision by the synthetic
    round-trip tests in `test_minimax_h3_run_output.py`, which use the real
    encoder publication and runner client-key partition paths. The multimodal
    path (image/video/audio conditioning) has not been validated end to end.

## Start the service

Use a Linux environment with matching vLLM-Omni, vLLM and, on Ascend,
vLLM-Ascend dependencies. From the repository root:

```bash
VLLM_OMNI_ENABLE_RUN_ENDPOINT=1 vllm serve /models/MiniMax-H3 \
  --omni \
  --deploy-config vllm_omni/deploy/minimax_h3_s0_only.yaml \
  --port 8000
```

The supplied configuration uses devices `0,1` and text-encoder TP=2. Adjust
`devices`, `tensor_parallel_size` and memory limits for your hardware. The
encoder component roles are explicit in the YAML. The checkpoint resolver
accepts the model root, an `FL2VA`/`Ref2VA` partition, or its `text_encoder`
directory; the selected partition must also contain `video_vae` and `audio_vae`.

Keep `async_chunk: false`: `/v1/run` does not support async chunking. Keep
`enable_prefix_caching: false` for complete prompt features: the current H3
backbone does not opt into MRv2 hidden-state prefix-cache reconstruction.
Chunked prefill is supported by concatenating token rows in the client output.

`/v1/run` must be explicitly enabled by the environment variable above. See
[Independent Stage Execution](independent_stage_execution.md) for
its experimental wire format and trusted-caller requirements. A single-stage
pipeline does not need a separate headless stage or `--stage-id none`.

## Separate frontend and headless stage

Alternatively, deploy the frontend and Encoder Stage 0 as separate processes.
Use the same deploy configuration in both processes. The following commands
run both on one host; for separate hosts, replace `127.0.0.1` with a reachable
master address. Replace `/path/to/MiniMax-H3/FL2VA` with your checkpoint path.
The Ref2VA partition can be selected in the same way.

Start the frontend in the first terminal:

```bash
export VLLM_OMNI_ENABLE_RUN_ENDPOINT=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600

vllm serve /path/to/MiniMax-H3/FL2VA \
  --omni \
  --trust-remote-code \
  --no-async-chunk \
  --stage-id none \
  --deploy-config vllm_omni/deploy/minimax_h3_s0_only.yaml \
  --omni-master-address 127.0.0.1 \
  --omni-master-port 21212 \
  --init-timeout 7200 \
  --stage-init-timeout 7200 \
  --port 8000
```

Wait for the frontend to report pre-allocated addresses for stage `[0]` and
that the Omni master is listening. Then start the encoder in a second terminal:

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn

vllm serve /path/to/MiniMax-H3/FL2VA \
  --omni \
  --trust-remote-code \
  --no-async-chunk \
  --stage-id 0 \
  --deploy-config vllm_omni/deploy/minimax_h3_s0_only.yaml \
  --headless \
  --omni-master-address 127.0.0.1 \
  --omni-master-port 21212 \
  --text-encoder-tp-size 2
```

Only stage 0 is registered. Neither deployment starts a DiT or decoder stage.
Wait for the encoder to finish loading and the frontend to become ready before
sending the request below.

## Request and decode

Stage 0 uses ordinary vLLM `SamplingParams` and accepts exactly one entry in
`sampling_params`. Supply H3 task and canvas options
under `extra_args`; use `target.aspect_ratio`, `target.short_edge` and
`target.duration_seconds` for the shared H3 shape planner. These describe the
conditioning canvas, even though no video is generated. `t2va` requires an
explicit `target.aspect_ratio`; the bundled deploy defaults do not set one, so
a text-only request that omits `sampling_params` is rejected with HTTP 400.
`extra_args.return_hidden_states=true` is also rejected with HTTP 400: the
conditioning already carries the prompt features as `hidden_states.output`, and
the extra hidden-state export is neither needed nor valid across chunked
prefill.

```python
import httpx

from vllm_omni.entrypoints.openai.serving_run import decode_output
from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning

response = httpx.post(
    "http://127.0.0.1:8000/v1/run",
    json={
        "stage_id": 0,
        "stage_input": {"prompt": "A quiet lake at sunrise."},
        "sampling_params": [{
            "max_tokens": 1,
            "temperature": 0.0,
            "detokenize": False,
            "extra_args": {
                "task": "t2va",
                "target": {"aspect_ratio": "16:9", "duration_seconds": 4},
            },
        }],
    },
    timeout=600,
)
response.raise_for_status()
body = response.json()
assert "output" in body and "stage_input" not in body
result = decode_output(body["output"])
payload = result.outputs[0].multimodal_output
assert "hidden" not in payload
features = payload["hidden_states"]["output"]
assert features.ndim == 2 and features.shape[1] == 5120
conditioning = MiniMaxH3EncoderConditioning.from_omni_payload(payload)
assert conditioning.token_tags.shape[0] == features.shape[0]
print(features.shape, features.dtype)
print(conditioning.task, conditioning.height, conditioning.width, conditioning.num_frames)
```

The JSON `output` is a base64-encoded native Omni message, not a JSON tensor
list. Use `decode_output` from the matching server revision. For media inputs,
reuse the unified encoder's `stage_input.multi_modal_data` contract and select
the appropriate task (`fl2va` or `ref2va`) and checkpoint partition.

## Output contract

The decoded `multimodal_output` is a nested mapping. The output processor
unflattens the runner's dotted keys before the payload reaches the client, and
the `/v1/run` codec preserves that nesting.

| Client access | Meaning |
| --- | --- |
| `payload["hidden_states"]["output"]` | `[N, 5120]` Qwen3-VL residual stream, equivalent to `hidden_states[50]` before final RMSNorm |
| `payload["meta"]["token_role_ids"]` | `[N, 1]` token roles; the conditioning decoder restores `[N]` |
| `payload["embed"]["embedding"]` | Packed visual conditioning, or an empty FP32 tensor |
| `payload["embed"]["speech_feat"]` | Packed audio conditioning, or an empty FP32 tensor |
| `payload["kv_metadata"]["minimax_h3_encoder_layout"]` | Integer layout/schema and conditioning metadata |

`N` covers the complete H3 presentation, including visual tokens, excluding
graph padding. The backbone executes decoder blocks 0 through 49 and merges
the residual without applying the final RMSNorm. It emits one EOS token to
finish the AR request; useful output is the prompt feature sequence.

The stage payload contains exactly the five entries above. The text backbone
emits the hidden states and token roles, and the unified encoder adds the
packed media conditioning and layout. The backbone sets
`omni_pooler_payload_include_hidden` to false, so the same feature matrix is
not emitted under a second `hidden` key.

The standalone stage keeps its public output type `latent` but sets
`engine_output_type: text`, so MRv2 publishes only the client keys declared in
`MiniMaxH3StandaloneEncoder.omni_client_multimodal_output_keys` (flattened
names such as `hidden_states.output`) through its client-key-only path. The
pooler and inter-stage channels stay empty, so the scheduler does not serialize
a duplicate conditioning payload alongside the client keys, and the standalone
encoder needs no runner changes. The ordinary `MiniMaxH3Encoder` and official
multi-stage topologies keep their existing full-payload behavior.

## Migration notes

The 0.34.0 native feature key is `hidden_states.output`, replacing the
extension's old `hidden_states_output` spelling. Clients receive it nested, so
replace `payload["hidden_states_output"]` with
`payload["hidden_states"]["output"]`, and pass the decoded payload directly to
`MiniMaxH3EncoderConditioning.from_omni_payload`. There is only one feature
key in the response, with no duplicate compatibility alias.
