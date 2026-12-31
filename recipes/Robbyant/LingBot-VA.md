# LingBot-VA LIBERO-10 policy

## Summary

- Vendor: Robbyant
- Model: `robbyant/lingbot-va-posttrain-libero-long`, revision `0e89d1e753019988aba484e8da2dc0810e264d9f`
- Task: LIBERO-10 7-DoF delta action chunks from a task prompt and two RGB camera views
- Mode: OpenPI realtime robot WebSocket serving, one worker and one active session
- Hardware: Ascend 950DT (chunks 0 and 1 parity validated; later chunks experimental)
- Maintainer: community contribution

## When to use this recipe

Use this recipe to serve the LIBERO-10 LingBot-VA checkpoint inside vLLM-Omni
and drive it through the OpenPI robot API. The pipeline owns a real checkpoint
backend and the native transformer/streaming-VAE caches. Chunks 0 and 1 are
bitwise equal to the same-stack native reference on the fixed sample. Later
chunks reuse the same request path and are covered by consistency tests only.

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
| First observation (session reset) | first `infer` message on an OpenPI connection (or a pipeline request) carries the task prompt, both camera views and the seed (top-level `seed` on OpenPI); the first sighting of a session id is treated as reset |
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

Robot clients connect to `ws://127.0.0.1:8000/v1/realtime/robot/openpi`. The
first `infer` message of a session carries the prompt, both camera views and
the top-level `seed`; the first sighting of a session id on the connection is
treated as the reset. The `endpoint="reset"` control message only closes the
connection's tracked sessions and answers `{"status": "reset successful"}`; it
does not run inference. After the chunk is executed, send the key frames
observed while executing the chunk together with the chunk itself as `state`.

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

The runtime applies the same four numerical-compatibility shims as the
same-stack native reference: UMT5 eager attention, the diffusers 0.36
`WanRMS_norm` formula, an fp32 RMSNorm formula bound to the transformer
attention norms, and RoPE frequency tables built on CPU in float64.

## Validation

Fixed sample: LIBERO-10 task 0, episode 0, seed 100. The reset prompt is
"put both the alphabet soup and the tomato sauce in the basket" with the two
recorded 128x128 uint8 camera views and `seed=100`.

Reference: Robbyant upstream `lingbot-va` @ `7c6ffa9` `VA_Server` code on
the same Ascend 950DT stack (CANN 9.3.0 / torch 2.13.0 / torch_npu 2.13.0),
with the four compatibility shims listed above. Two reference runs produced
identical output (reference variability 0). Acceptance: finite float32 actions
in the native `(7, 4, 4)` layout (wire `(16, 7)`), bitwise equal to this
same-stack native reference.

| Path | Chunk 0 | Chunk 1 (first feedback update) |
| --- | --- | --- |
| Direct pipeline, real NPU (`npu_reference` attention) | `max_abs=0.0`, equal, native SHA256 `4e5c61b3d89ec7515a1e3336ce8e8703fb533d20f80d4d9773f6b88577f88f1d` | `max_abs=0.0`, equal, native SHA256 `0b101d6d77475ff8bfc9ad4915f50c130ce601329deff444ce272c45eca3feeb` |
| Full OpenPI WebSocket path | `max_abs=0.0`, equal | `max_abs=0.0`, equal |

Executed controls for the first two chunks (12 rows after the initial 4-row skip,
then 16 rows; 28 x 7 float32) are bitwise equal across the native reference,
direct pipeline and OpenPI path. Chunks after the first feedback update are
covered only by consistency checks with synthetic feedback and remain
experimental.

CPU entry tests on the same stack:

```bash
python3 -m pytest -c /dev/null --noconftest tests/diffusion/models/lingbot_va -q -p no:cacheprovider
```

Result on the validated stack: **121 passed** (15.01 s).

## Limitations

- Only Ascend 950DT is validated, with a single worker and one active session.
- Chunk 0 and the first feedback chunk (chunk 1) are bitwise equal to the
  same-stack native reference on the fixed sample. Later chunks remain
  experimental.
- Configurations without classifier-free guidance are covered by CPU unit tests
  only, not by an end-to-end NPU run.
- Simulator rollouts and physical-robot qualification are out of scope here.
