# MAGI-2 on Moore Threads MUSA

Use eight MTT S5000 GPUs with `torch-musa`, Triton and the
[assembled checkpoint](README.md#prepare-the-checkpoint).
Optional BF16 kernels use MATE/FlashAttention-3 for attention,
TileLang for packed QKV and routing, and `deep_gemm` or `vllm_musa`
for grouped routed experts. Missing providers fall back to native operations.

## Start a server

The BF16 command uses 72 GiB of pinned host cache per worker (576 GiB
across eight workers). Allow additional host memory for weights and staging.
The DLO timeout is six hours for ten-second videos. If host memory is
limited, omit `--custom-pipeline-args` to run without the cache.

```console
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600 VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --text-encoder-tp-size 1 --vae-patch-parallel-size 1 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --custom-pipeline-args '{"magi2_dlo_cache_gib":72}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --stage-init-timeout 1200 --init-timeout 1800
```

## W8A8-FP8 (Block-128)

For W8A8-FP8 (Block-128), replace `/models/MAGI-2` with the assembled
FP8 checkpoint path, remove the BF16 cache flag (`--custom-pipeline-args`),
keep DiT TP1 and append
`--diffusion-quantization-config '{"transformer":{"method":"fp8","is_checkpoint_fp8_serialized":true,"activation_scheme":"dynamic","weight_block_size":[128,128]}}'`
to the command. MATE accelerates grouped FP8 GEMMs. SageAttention and
Sage Ulysses are optional. Set `MAGI2_DETERMINISTIC=1` for reference arithmetic.

## W4A16 checkpoints

Use the [BF16 server command](#start-a-server) with the assembled W4A16
checkpoint path. Keep DiT TP1 and rank-local offload. Remove the BF16 cache
flag (`--custom-pipeline-args`) or set `magi2_dlo_cache_gib` to `0`.
Omit HSDP, LoRA and online quantization.

The loader detects symmetric INT4 weights with one scale per group of 128.
Each rank unpacks its dense weights and local experts into BF16 host memory
and keeps the router in FP32. Plan host memory for the unpacked weights.

## Send a request

Run the [text example](MAGI-2-requests.md#text). Use the `id` in
`t2va.job.json` to [download `output.mp4`](MAGI-2-requests.md#poll-and-download)
and [check both streams](MAGI-2-requests.md#check-the-output).

## Validation

The ten-second BF16 [D05](MAGI-2-requests.md#text-variations) run used
72 GiB of pinned host cache per worker. A full ten-second run without
the cache and requests with media inputs still need validation.
