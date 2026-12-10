# MiniMax-H3 scheme2: paired overlap and reorder recipe

Use this repository's `scheme2-20261203` branch together with
[MindIE-SD-1112 scheme2-20261203](https://gitcode.com/gcw_LqYBdzql/MindIE-SD-1112/tree/scheme2-20261203).
Scheme2 means the existing SDK overlap/reorder path plus two measured changes:
two heads per packet (seven groups on four ranks), and immutable RF metadata caching.
This name does not refer to the older brandneway comparison branch.

## Prerequisites and start

Use an Ascend-compatible vLLM-Omni environment and build/install both source
branches with their existing installation instructions. Check the imported
package paths; an installed SDK from another branch is insufficient. The
launcher performs a preflight geometry/cache-symbol check before starting workers.
The checked full-model environment was Ascend950DT, CANN9.3.0,
torch_npu2.10.0.post7 and MindIE-SD3.3.1 native operator binaries, using image
`quay.io/ascend/vllm-omni:nightly-20261201-aea2647-a5` with digest
`sha256:c7b6b72db576223f51c0aa1b3da46c07aaa5068289258a7419e8e9f2445bf1ca`.
Source-only checkout does not install CANN or compile native operators.

```bash
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export ASCEND_VISIBLE_DEVICES=4,5,6,7
bash recipes/h3_ref_optimizations/scheme2/serve.sh /path/to/MiniMax-H3 \
  --host 127.0.0.1 --port 19243 \
  --lora-backend distill --lora-path /path/to/minimax_h3_turbo_v4_step600_ema.safetensors \
  --lora-scale 1.0
```

The two-head optimization is intentionally limited to four ranks, total56
heads, head dimension128, batch1, resident Ref KV, mix FA quantization and
unquantized communication. It rejects unsupported geometry rather than silently
falling back. Eight-card two-head packet performance has not been validated.
Do not override the recipe's parallel/attention/KV flags with additional options.
Use the ordinary OpenAI video endpoint for the same eight-step Ref2VA workload;
pass `preencode_mp4:false` in `extra_params` for baseline-aligned output checks.

## Explicit enablement

`serve.sh` exports `WXG_RF_METADATA_CACHE=1`,
`VLLM_OMNI_HEAD_OVERLAP_EXECUTOR=sdk`, and `VLLM_OMNI_H3_REF_LAYOUT_COMPOSE=1`.
The attention JSON sets `block_sparse.parallel.packet_heads` to 2 and enables `overlap_comm`, `optimize_attention_pipeline` and
`rainfusion_reorder_hoist`; `quantized_comm` remains false. DiT MXFP8 and FA mix
quantization are independent of communication precision. Global sparsity0.8
means nominal20% retention; image_sparsity0.9 means nominal10% Ref-image block
retention subject to RF protected/partial-block rules. Ref cache is NPU-resident,
refresh8, with no host quantization. HCCL is AI_CPU with allgather:mesh.

The launcher disables VAE tile stacking explicitly. Upstream PR10860 made
stacked VAE decode default-on in this source, while the a13644b baseline lacks
that path. Turning it off restored byte-identical baseline MP4 in two original
scheme1 requests. Scheme2 and original scheme1 were byte-identical with stacking
on. The archived scheme2 launcher and SDK were then verified in two complete
eight-step requests with stacking off: both MP4 files matched the independent
baseline byte for byte. All four ranks entered seven-group overlap; each rank
recorded RF plan and static-index cache hits. VAE choice does not alter attention.

## Evidence and limits

On the four-card case01 run, two warmup and eight formal requests per group:
baseline DiT30.484026s/E2E56.249621s; original scheme1
DiT31.150649s/E2E55.277118s; scheme2 DiT30.375274s/E2E54.552817s.
These were separate sequential processes with matched request positions, not
same-process ABBA. The historical scheme runs used default VAE stacking, so
their E2E difference includes non-attention changes. The recipe now aligns VAE
configuration and must be remeasured before quoting those E2E values for it.
Profiling has not yet proved a reduction of exposed communication.

To return to original scheme1, stop the service and use its original command
with `packet_heads` set to 1 (or omitted) in the attention JSON and
`WXG_RF_METADATA_CACHE=0`. This is not a claim that
scheme1 with all features disabled equals the independent a13644b baseline.
