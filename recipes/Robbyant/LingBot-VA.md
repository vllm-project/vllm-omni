# LingBot-VA LIBERO-10 policy

## Summary

- Vendor: Robbyant
- Model: `robbyant/lingbot-va-posttrain-libero-long`, revision `0e89d1e753019988aba484e8da2dc0810e264d9f`
- Task: LIBERO-10 7-DoF delta action chunks from a task prompt and two RGB camera views
- Mode: OpenPI realtime robot WebSocket serving, one worker and one active session
- Hardware: Ascend 950DT (chunk 0 parity validated; later chunks experimental)
- Maintainer: community contribution

## When to use this recipe

Use this recipe to serve the LIBERO-10 LingBot-VA checkpoint inside vLLM-Omni
and drive it through the OpenPI robot API. The pipeline owns a real checkpoint
backend and the native transformer/streaming-VAE caches. Chunk 0 is verified
against the native LingBot-VA reference. Chunks after the first follow the same
request path but are experimental until a multi-chunk parity run passes.

## References

- Checkpoint: <https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long>
- Upstream implementation: <https://github.com/Robbyant/lingbot-va/tree/7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb>
- Deployment: [`vllm_omni/deploy/lingbot_va_libero.yaml`](../../vllm_omni/deploy/lingbot_va_libero.yaml)
- Protocol guide: [OpenPI API](../../docs/serving/openpi_api.md)

## Checkpoint

Download the pinned revision into a local directory. The loader reads
`transformer/`, `vae/`, `tokenizer/` and `text_encoder/` from it and runs with
`local_files_only=True`.

```bash
hf download robbyant/lingbot-va-posttrain-libero-long \
  --revision 0e89d1e753019988aba484e8da2dc0810e264d9f \
  --local-dir /path/to/lingbot-va-posttrain-libero-long
```

## Supported model contract

| Input / output | Contract |
| --- | --- |
| Cameras | `observation.images.agentview_rgb`, `observation.images.eye_in_hand_rgb`; RGB uint8 `(128, 128, 3)` |
| Reset request | `robot_obs` carries the task prompt and the two camera views; optional integer `sampling_params.seed` seeds Torch/NPU |
| Follow-up request | `key_frames` plus `state`, the previous float32 chunk as `(16, 7)` wire layout or `(7, 4, 4)` native layout |
| Key frames | Exactly 12 after chunk 0 (the first 4 rows are skipped); exactly 16 after every later full chunk |
| Actions | float32 `(16, 7)`, frame-major execution order, action space `libero_7d_delta` |
| Handshake | `action_horizon=16`, `action_dim=7`, `first_chunk_skip_steps=4`, `image_resolution=[128, 128]`, `needs_wrist_camera=true`, `n_external_cameras=1`, `needs_session_id=true`, `supports_close_session=true` |
| Deployment settings | `dtype=bfloat16`, `max_num_seqs=1`, `devices="0"`, `enforce_eager=true` |

The runtime keeps one active session per worker. A reset starts a new
generation, each follow-up must carry the state returned by the immediately
previous chunk, and `close_session` clears the native caches.

## Serve

```bash
vllm serve /path/to/lingbot-va-posttrain-libero-long \
  --omni --port 8000 --served-model-name lingbot-va \
  --deploy-config vllm_omni/deploy/lingbot_va_libero.yaml \
  --enforce-eager --disable-log-stats
```

Robot clients connect to `ws://127.0.0.1:8000/v1/realtime/robot/openpi`: send
the prompt and two camera views with `reset`, then send the key frames observed
while executing the chunk together with the chunk itself as `state`.

## Software environment validated

| Component | Version |
| --- | --- |
| Image | `quay.io/ascend/vllm-omni:nightly-20261229-1a1507a-a5` |
| Accelerator | 2x Ascend950DT_9582, one device per worker |
| CANN | 9.3.0 |
| vLLM | 0.36.0 |
| vLLM-Omni | 0.36.0rc2.dev33+g1a1507ae9.npu |
| torch / torch_npu | 2.13.0+cpu / 2.13.0.post1+dev20261216 |
| transformers / diffusers | 5.19.0 / 0.42.1 |
| numpy / pytest | 2.3.5 / 9.2.0 |

The runtime pins the numerical behaviour of the older native reference stack:
UMT5 eager attention, the diffusers 0.36 `WanRMS_norm` formula, an fp32
RMSNorm formula bound to the transformer attention norms, and RoPE frequency
tables built on CPU in float64.

## Validation

Fixed sample: LIBERO-10 task 0, episode 0, seed 100. The reset prompt is
"put both the alphabet soup and the tomato sauce in the basket" with the two
recorded 128x128 uint8 camera views and `seed=100`. Pre-registered acceptance:
finite float32 `(16, 7)` actions, matching channel signs and gripper direction,
and maximum absolute difference `<= 1e-3` against the native reference chunk.

| Path | Chunk 0 result | Time |
| --- | --- | --- |
| Direct pipeline, real NPU (`npu_reference` attention) | `accepted=true`, `native_array_equal=true`, `max_abs_diff=0.0`, wire SHA256 `599b8fb62f710f9e59a23ac3e6a97ce6db7ad55568e6cde08d95cce2ba585c80` | 5.42 s (5.77 s on the review-fix revision) |
| Full OpenPI WebSocket path | `accepted=true`, `native_array_equal=true`, `max_abs_diff=0.0`, same wire SHA256 | 5.84 s |

Chunk 1 (diagnostic only, not accepted): direct pipeline and OpenPI path agree
bitwise, but differ from the native reference by `max_abs=0.0066336691` with one
symbol difference. Later chunks stay experimental until this residual is fixed.
The direct pipeline was re-run after the review fixes and still produced the
same chunk 0 wire SHA256 and chunk 1 residual.

CPU entry tests on the same stack:

```bash
python3 -m pytest -c /dev/null --noconftest tests/diffusion/models/lingbot_va -q -p no:cacheprovider
```

Result on the validated stack: **120 passed** (14.52 s).

## Limitations

- Only Ascend 950DT is validated, with a single worker and one active session.
- Chunk 0 is the parity-verified unit. Chunks after the first are experimental.
- Configurations without classifier-free guidance are covered by CPU unit tests
  only, not by an end-to-end NPU run.
- Simulator rollouts and physical-robot qualification are out of scope here.
