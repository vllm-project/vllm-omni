# MAGI-2 on Intel XPU

Use eight Intel GPU D-series cards with 160 GB each and
`vllm-xpu-kernels` with the Xe3P fused gate/up MoE kernel. Follow the
[XPU source installation guide](../../../docs/getting_started/installation/gpu/xpu.inc.md)
for the vLLM version that matches your checkout.
Both configurations load the [BF16 checkpoint](README.md#prepare-the-checkpoint).
The tested oneCCL build needs `CCL_SYCL_CCL_BARRIER=1` to prevent hangs.
Keep one VAE decoder. Tiled decoding across eight cards failed on some requests.

## Online MXFP8 without DiT offload

Only the routed experts use MXFP8. This mode requires the full DiT on the
cards. The first card also runs the text encoder and VAE decoder.

```console
CCL_SYCL_CCL_BARRIER=1 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 4 --ring-degree 2 \
  --text-encoder-tp-size 1 --vae-patch-parallel-size 1 \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 3600 --stage-init-timeout 3500
```

Without [DeepSymm](https://github.com/intel/DeepSymm), replace `--ulysses-degree 4 --ring-degree 2` with
`--ulysses-degree 8 --ulysses-a2a-backend auto`. The MXFP8 test used
DeepSymm with Ring 2.

## BF16 with distributed layerwise offload

Use Ulysses 8 with no Ring or MXFP8. Each worker keeps 24 of 40 DiT
layers on its card and streams the other 16 from host memory. The pinned
checkpoint cache uses 48 GiB per worker (384 GiB across eight workers).
Reserve additional host memory for weights and staging buffers.

```console
CCL_SYCL_CCL_BARRIER=1 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --ulysses-a2a-backend auto \
  --text-encoder-tp-size 1 --vae-patch-parallel-size 1 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 24 \
  --custom-pipeline-args '{"magi2_dlo_cache_gib":48}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 3600 --stage-init-timeout 3500
```

Run the [text example](MAGI-2-requests.md#text). Use the `id` in
`t2va.job.json` to [download `output.mp4`](MAGI-2-requests.md#poll-and-download)
and [check both streams](MAGI-2-requests.md#check-the-output).

## Validation

Both configurations were tested with the [ten-second D05 caption](MAGI-2-requests.md#text-variations),
vLLM 0.35.0 for XPU, the original BF16 checkpoint, 16 steps and seed 42. Only text requests
have been tested. MXFP8 results can vary even with the same seed.
