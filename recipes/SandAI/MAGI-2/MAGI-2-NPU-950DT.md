# MAGI-2 on Ascend 950DT

Use eight devices on one host with [Ascend support](../../../docs/getting_started/installation/npu.md),
HCCL and vLLM 0.35.0. The reference environment used CANN `9.3.0.P253`,
PyTorch `2.13.0+cpu` and `torch_npu` `2.13.0.post1` from the same image
with Python 3.12.13. Mount the checkout at `/work` and make the
[assembled checkpoint](README.md#prepare-the-checkpoint) and all symlink
targets visible to every worker.

## Expert precision

Use BF16. MAGI-2's [multi-head experts](../../../vllm_omni/diffusion/models/magi2/layers/npu/mh_moe.py)
do not support MXFP8 on Ascend. RainFusion's `mix` setting applies only
to attention.

## Start a server

Run from `/work` with `/work` first on `PYTHONPATH`. Each worker holds
different experts, so keep AllGather disabled. The checkpoint cache
requires 16 GiB of pinned host memory per worker (128 GiB total).
If the host cannot pin that much memory, omit `--custom-pipeline-args`.
For [MindIE-SD](#optional-mindie-sd-operators), set the operator paths
before launch.

```console
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_TARGET_DEVICE=npu \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200 \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --ring-degree 1 \
  --text-encoder-tp-size 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 7200 --stage-init-timeout 7200
```

Run the [text example](MAGI-2-requests.md#text). Use the `id` in
`t2va.job.json` to [download `output.mp4`](MAGI-2-requests.md#poll-and-download)
and [check both streams](MAGI-2-requests.md#check-the-output).

## Optional MindIE-SD operators

For BF16 MHMoE, every head-parallel rank needs the PyTorch plugin,
the two-stage API (`prepare_mhmoe_weights` and `fused_mhmoe`),
`mindie_moe_gating_top_k` and `local_moe_ffn_bf16_d512`. Otherwise
all ranks use native MoE. Check the `MAGI-2 MoE backend` log entry.

If needed, mount the host's HCCL topology file read-only. Before initializing
the NPUs, locate `ops/vendors/aie_ascendc` inside the installed `mindiesd`
package. Prepend its absolute path to `ASCEND_CUSTOM_OPP_PATH` and its
`op_api/lib` subdirectory to `LD_LIBRARY_PATH`.

Native MoE and MHMoE process up to 250,000 rows per chunk by default.
To reduce the limit, add `"magi2_moe_chunk_rows":125000` to the existing
`--custom-pipeline-args` object. Eagle V2 QKV fusion requires FP32 gamma
support. Set `MAGI2_MHC_FUSION=0` to disable mHC fusion.

## Optional RainFusion attention

RainFusion requires eager BF16, pure Ulysses and a version of MindIE-SD
that supports GQA, LSE and mode 6.
For mixed precision attention, append
`--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8}}}'`
to the command.

## Validation

The text-to-video test used eight 950DT devices with native BF16 MoE,
DiT TP1, Ulysses 8, HP8 and a 16 GiB DLO cache per worker. It used text
encoder TP1 and a single video decoder. The TP8/VPP8 command above still
needs end-to-end validation on 950DT.
