# MAGI-2 on Ascend 910B (64 GB)

Use eight 64 GB NPUs on one host with [Ascend support](../../../docs/getting_started/installation/npu.md),
HCCL, vLLM 0.35.0, PyTorch 2.13.0, torch-npu 2.13.0.post1 and Transformers
5.17.0. Make the [assembled checkpoint](README.md#prepare-the-checkpoint)
and all symlink targets visible to every worker.

## Start a server

Run from the repository root with that directory first on `PYTHONPATH`.
The command limits MoE chunks to 16,384 rows to bound temporary allocations.
Keep `magi2_dlo_cache_gib` at zero because the host staging buffers are unpinned.

```console
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --ring-degree 1 \
  --text-encoder-tp-size 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_moe_chunk_rows":16384}' \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 7200 --stage-init-timeout 7200
```

## Optional RainFusion attention

For BF16 RainFusion, install a version of MindIE-SD that supports GQA and LSE.
Append
`--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"bf16","sparsity":0.8}}}'`
to the command. Keep eager execution and pure Ulysses.

Run the [text example](MAGI-2-requests.md#text). Use the `id` in
`t2va.job.json` to [download `output.mp4`](MAGI-2-requests.md#poll-and-download)
and [check both streams](MAGI-2-requests.md#check-the-output).

## Validation

The offline [D05](MAGI-2-requests.md#text-variations) run used eight
910B2 devices on an Atlas 800T A2 with text encoder TP4 and decoder VPP4.
The TP8/VPP8 command above, HTTP media requests and other 910B subtypes
still need hardware validation.
