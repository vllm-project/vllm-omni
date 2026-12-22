# MindIE-SD distributed sparse attention

Diffusion models can call the shared `Attention` layer with a single video sequence, `AttentionMetadata.video_layout` and the RainFusion parallel configuration below. The layer checks eligibility before native sequence-parallel communication. MiniMax-H3 additionally supports moving token reordering before sharding. Other models must supply globally reordered shards to use CP.

Use a matching MindIE-SD dev build and native plugin/OPP exposing `mindiesd.build_rf_attention_plan` and `mindiesd.parallel.{ParallelState, distributed_sparse_attention}`. A2/A3: `rf_v2` BF16/FP16 with `cann`, or `rf_v3` BF16/FP16 with `eagle`; communication uses the selected precision. A5: `rf_v3` with `mix`/`eagle` or `mxfp8`/`cann`; communication defaults to BF16. Admission requires equal `[1,S_local,H,D]` Q/K/V on NPU, strict Ulysses and divisible heads. CP requires U>1, CP>1, hoisting, one complete sequence world and D128; pure-Ulysses MXFP8 also requires D128. The installed SDK validates degree support; rejection propagates after RF reordering without fallback or replay. Ring, paged KV, reference isolation, joint attention, VDN and gate compression decline delegation. Hoisting requires compatible main-DiT layers, no schedule, one request and no reference isolation. Pass the [RainFusion configuration](../attention_backends/rainfusion.md) through `--diffusion-attention-config`; include `block_sparse.parallel: {}` for this executor, or omit it for ordinary Omni attention. `overlap_comm=false` selects serial SDK execution; `optimize_attention_pipeline` reuses preparation/buffers, and `rainfusion_reorder_hoist=true` relabels rows/timestep caches before sharding. `quantized_comm=true` sends INT8 Q/K and FP8 V for mix, or MXFP8 Q/K/V and E8M0 scales; enable consistently on all workers. Confirm SDK rank/world/mode logs at a sparse step and follow the [benchmark contract](../../../design/feature/attention_backend_selection.md#mindie-sd-benchmarking).

## MiniMax-H3 reference images and packet KV

Set `block_sparse.image_sparsity` independently of video sparsity. For example,
the following options use an eight-step refresh interval and keep each rank's
reference heads on its device.

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparse_type":"rf_v3","precision":"mix","sparsity":0.8,"image_sparsity":0.9,"parallel":{"overlap_comm":true,"rainfusion_reorder_hoist":true}}}}' \
--kv-offload-config '{"mode":"on","kv_refresh_interval":8,"kv_packet_io":true,"kv_packet_resident":true}'
```

Use A5, pure Ulysses, BF16 communication and a MindIE-SD build supporting
`image_spans` and `post_ulysses_attention`. Each head packet stores the
reference rows on refresh and prepends them to the target KV on reuse. A5
pads target queries for the sparse kernel and discards the extra outputs.
The cache and the reverse collective use the physical row order.

Both packet options default to false. Packet IO alone uses host storage.
Device residence requires `kv_packet_io=true` and `kv_host_quantization=none`.
Allow space per rank for two tensors of shape
`[layers, reference rows, local heads, head dimension]` in the input dtype.
Disable residence if device memory is limited. Without packet IO, reference
reuse stays on the ordinary attention path.

## MiniMax-H3 fixed-mask ordering regression

Run the synthetic test from the repository root with eight visible Atlas 350
(A5) NPUs in the Ascend vLLM-Omni A5 environment. Use a MindIE-SD build with the
RF-v3 Mix/Eagle CP executor and the matching Eagle operator. The test uses
BF16 communication and generates its own inputs.

```bash
export VLLM_TARGET_DEVICE=npu
export OMP_NUM_THREADS=1
export MINIMAX_H3_CP_GATHER_RESULTS_DIR="$(mktemp -d)"
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
    -m pytest -s -q tests/diffusion/attention/test_minimax_h3_cp_gather_order_npu.py
```

The test runs Ulysses 4 × CP 2 with 4,224 distinct valid tokens and eight
padding rows. The CP split at packed row 2,116 is inside a 128-token block.
Both configurations use the same fixed mask and compare the restored gather
output with the single-rank Mix/Eagle reference at zero tolerance. The overlap
configuration also enables pipeline optimization. Each rank checks seven
modality position maps, verifies that mask selection preserves the encoded
token identities, and detects the mismatch introduced by skipping inverse reorder.
The fixture covers the sparse path and uses synthetically permuted Q/K/V.
Pytest writes one JSON record per rank and mode to
`MINIMAX_H3_CP_GATHER_RESULTS_DIR`.

The [16 rank/mode records](mindiesd-evidence/fixed-mask-per-rank.jsonl) come
from the eight-device test using the legacy FP16 fix, image
`quay.io/ascend/vllm-omni:v0.34.0-a5` and MindIE-SD tree
`0493892d1577b94e31364ee9e06b61011604ccda`. All 16 comparisons had maximum
absolute error 0.0 and passed the seven position checks.

With `block_sparse.parallel` unset, the legacy RainFusion SDK call preserves
the incoming FP16 Q/K/V for the default and `float` cache policies. An explicit
BF16 metadata override still casts to BF16. Verify these cases with
`pytest -q tests/diffusion/attention/test_rainfusion_legacy_precision.py`.

## MiniMax-H3 Ref2VA benchmark records

The [24 formal request records](mindiesd-evidence/ref2va-formal-requests.csv)
were collected on Omni `a1f6d4515a06` and MindIE-SD tree
`0493892d1577b94e31364ee9e06b61011604ccda` using the A5 vLLM 0.34.0 image.
The eight Atlas 350 devices ran the same Ref2VA conditioning at seed 42, with
an INT8 transformer, RF-v3 Mix/Eagle, sparsity 0.8, strict Ulysses 8, encoder
TP8, eight-way VAE tiling, four DiT steps and 362 frames at 1024 × 768 and 24 fps.
Each arm had four warm-ups and three formal requests. The CSV records each
applied switch, stage and end-to-end time, rank-0 peak reserved memory and
output hashes. The [generated MP4s and checksums](https://github.com/kryocode/omni-review-artifacts/releases/tag/omni-10352-a1f6d451-ref2va)
map to the hashes in the CSV. BF16 communication matched the native output
byte-for-byte for this workload. Quantized communication changes the output.
