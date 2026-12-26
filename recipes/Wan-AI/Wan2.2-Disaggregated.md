# Wan2.2 encode / generation / decode disaggregation

These opt-in configurations extend the existing `Wan22Pipeline` T2V and
image-conditioned TI2V path. They do not add disaggregation to the separate
`WanImageToVideoPipeline`, S2V or VACE implementations.

Select `vllm_omni/deploy/wan2_2_eg.yaml` for two stages, or
`vllm_omni/deploy/wan2_2_egd.yaml` for three stages, using `--deploy-config`.
Both configs use shared memory by default for same-host stages that share an IPC
namespace. For NIXL, explicitly select `vllm_omni/deploy/wan2_2_eg_nixl.yaml` or
`vllm_omni/deploy/wan2_2_egd_nixl.yaml`. These inherit the corresponding default
config through `base_config` and override only the connectors, preserving stage
roles, device placement and sampling settings.

Adjust device placement and connector settings for the deployment. Device defaults
are local examples, not a validated cross-node deployment recipe. Separate
containers need access to the same shared-memory namespace for the default
transport; otherwise select and validate NIXL. The existing single-stage
`wan2_2.yaml` remains unchanged and is still the default Wan topology.

| Mode | E | G | D |
| --- | --- | --- | --- |
| EG | UMT5 + optional TI2V VAE encoder | DiT + VAE decoder | Fused with G |
| EGD | UMT5 + optional TI2V VAE encoder | DiT only | VAE decoder |

Pure T2V E does not load a VAE. TI2V E retains its encoder and `quant_conv`;
GD/D retain the decoder and `post_quant_conv`. The checkpoint loader initially
loads both VAE halves, then removes unused components before device placement.
This reduces resident weights, not peak host loading memory. FULL retains both
halves. Wan's high/low-noise transformer scheduling stays within G.

## Conditioning contract

E emits per-request `prompt_embeds` and CFG `negative_prompt_embeds`. For TI2V
models it additionally emits:

- `wan_image_condition`: normalized float32 BCTHW first-frame latents, B=T=1,
  before replication for `num_outputs_per_prompt`; absent without an image.
- `wan_conditioning_metadata`: version 1, normalization `wan_latents_mean_std`,
  layout `BCTHW`, effective height/width/frame count, spatial/temporal scale,
  and `has_image`. Metadata remains mandatory for TI2V's no-image path.

Image encoding uses posterior mode and does not advance request RNGs. G checks
the contract before preparing noise, repeats per-request conditioning for output
fan-out, and reconstructs the first-frame mask. G never falls back to an absent
text/VAE encoder. FULL uses the same image normalization helper while preserving
its noise-before-image-encode ordering.

Declared payload keys use the existing generic stage connector. Successful
transfers replace inline payloads with a handle; failed sends retain the inline
copy. The generic handoff drops original image data after E and forwards only
the current producer's payload. G -> D carries denoised `latents`, not encoder
conditioning. D emits typed video media; non-owner VAE ranks retain empty legacy
output placeholders. Explicit latent output bypasses decoding.

The scheduler groups compatible requests. Stage entry validation also rejects
incompatible manually constructed batches rather than applying request 0's
dimensions, CFG or generation settings silently.

## Validation scope

CPU helper tests cover a real tiny Diffusers Wan VAE, FULL-vs-E conditioning,
fan-out, batching, RNG preservation and malformed contracts. Runtime tests cover
stage ownership, CFG, dummy inputs, typed media and non-owner results. These are
not pretrained-model numerical equivalence or performance measurements.

Before production use, run fixed-seed single-stage/EG/EGD comparisons with the
target checkpoints and validate the selected transport (shared memory on the same
host or NIXL across the intended ranks/nodes), offload,
VAE tiling and decoder ownership. Do not infer support for other Wan variants
from these tests.

## CPU encode stage with multi-replica generation (EG)

For `Wan-AI/Wan2.2-T2V-A14B-Diffusers` on memory-constrained accelerators (for
example, 8× Intel Arc Pro B60), aggregated TP4 replicates the full BF16 UMT5
encoder (~10.6 GiB) on every rank alongside both DiT experts and the VAE, which
exceeds per-card memory without offload and forces a single 1×TP8 replica.

Setting `devices: "cpu"` on Stage 0 moves UMT5 execution onto host CPU/AMX and
frees accelerator memory so the same 8 accelerators can run **2×TP4**
generation replicas behind one CPU encode stage. Use
`vllm_omni/deploy/wan2_2_eg_cpu_nixl.yaml` with an orchestrator and headless
stage workers:

```bash
# 1. Orchestrator / API frontend (no accelerator required)
vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --omni \
  --host 0.0.0.0 \
  --port 8000 \
  --deploy-config vllm_omni/deploy/wan2_2_eg_cpu_nixl.yaml \
  --stage-id none \
  --omni-master-address "${MASTER_IP}" \
  --omni-master-port 21212 \
  --omni-lb-policy round-robin

# 2. Stage 0: CPU encode worker (no accelerator required)
OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 \
vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --omni \
  --headless \
  --stage-id 0 \
  --deploy-config vllm_omni/deploy/wan2_2_eg_cpu_nixl.yaml \
  --omni-master-address "${MASTER_IP}" \
  --omni-master-port 21212 \
  --omni-replica-address "${ENCODE_IP}"

# 3. Stage 1: Launch two TP4 generation replicas (each with 4 accelerators)
vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --omni \
  --headless \
  --stage-id 1 \
  --deploy-config vllm_omni/deploy/wan2_2_eg_cpu_nixl.yaml \
  --omni-master-address "${MASTER_IP}" \
  --omni-master-port 21212 \
  --omni-replica-address "${GEN_REPLICA_IP}"
```

Notes:

- Pass a routable address (such as the pod or host IP, not `0.0.0.0`) to
  `--omni-master-address` when workers run in separate containers or pods.
- Keep `OMP_NUM_THREADS` scoped to the CPU encode worker's core budget and pin
  it to a single NUMA socket when available to avoid contention with TP4 host
  threads.
- Measured BF16 UMT5 encode latency (`Wan2.2-T2V-A14B`): **~2.7–3.5 s/req** on
  32 Xeon AMX CPU cores (`OMP_NUM_THREADS=32`) vs **~1.3 s/req** on a single
  Intel Arc Pro B60 XPU. With Stage 1 TP4 generation taking **~44.7 s/req**
  (`384×384`, 33 frames, 16 steps), one CPU encode replica (`max_num_seqs: 1`)
  can feed roughly **12–15 TP4 generation replicas** before becoming the
  bottleneck.
- On a shared host/container where accelerators are visible to the CPU encode
  process, `transformers`' `is_tracing()` check calls
  `torch.{cuda,xpu}.is_current_stream_capturing()` during the first UMT5
  forward, which creates a small driver context on device 0 (~174 MiB on B70).
  In Kubernetes/disaggregated deployments where the CPU encode pod has no
  accelerator devices mounted, no device context is created.
