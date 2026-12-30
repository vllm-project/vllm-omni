# MAGI-2 on NVIDIA RTX PRO 6000 Blackwell Server Edition

## Start a server

Use FlashInfer NVFP4 and keep eight layers on each GPU. The other 32
load from host memory during generation.
[Prepare the checkpoint](README.md#prepare-the-checkpoint) and open the
[Docker shell](MAGI-2-CUDA.md#run-with-docker) or use a
[source installation](MAGI-2-CUDA.md#install-from-source) on a machine with eight GPUs.

```console
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 --text-encoder-tp-size 8 \
  --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --diffusion-quantization-config '{"moe":"nvfp4_per_token"}' \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dlo-resident-layers 8 --init-timeout 2400 --stage-init-timeout 1800
```

[Check the server](MAGI-2-CUDA.md#check-the-server), then
[submit a request](MAGI-2-requests.md#text) and
[download the MP4](MAGI-2-requests.md#poll-and-download).

## Four-second requests on eight GPUs

We timed one request per input after warmup with `sand-ai/MAGI-2` at 1280×720,
25 fps and 16 steps.

| Input | Dense | Sol-Attn |
| --- | ---: | ---: |
| Text | 128.97 s | 79.32 s |
| First frame | 145.56 s | 84.33 s |
| Mixed references | 229.60 s | 180.46 s |

See the [test setup](MAGI-2-CUDA.md#four-second-serving-measurements) and
[Sol-Attn option](MAGI-2-CUDA.md#sol-serving-results).

## Single-GPU NVFP4 streaming

See the [single-GPU guide](MAGI-2-single-GPU.md) for requirements, benchmarks and
the [RTX PRO 6000 launch command](MAGI-2-single-GPU.md#rtx-pro-6000).
