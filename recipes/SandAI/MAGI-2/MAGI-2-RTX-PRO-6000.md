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

Use one RTX PRO 6000 Blackwell Server Edition with 96 GB of device memory for one text request.
[Pack the experts](MAGI-2-single-GPU.md#pack-once) before starting.
The [scope and limits](MAGI-2-single-GPU.md#scope) apply to this configuration.

Keep the dense DiT on the GPU. The cache sizes below assume at least
320 GiB of available host RAM. Reduce the host cache on smaller machines.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:8
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 1 --max-num-seqs 1 \
  --dtype bfloat16 --enforce-eager \
  --custom-pipeline-args '{"magi2_nvfp4_path":"/ssd/magi2-nvfp4","magi2_nvfp4_vram_gib":42,"magi2_nvfp4_ram_gib":204,"magi2_nvfp4_preload":true,"magi2_nvfp4_chunk_rows":16384}' \
  --init-timeout 2400 --stage-init-timeout 1800
```

### Verification

Check [server health](MAGI-2-CUDA.md#check-the-server) and use the
[explicit 720p request fields](MAGI-2-single-GPU.md#request-size).
Allow time for loading all 288 expert pairs before the first request.

We verified model loading, Qwen encoding and **two in-process steps**
on Linux with Python 3.12, PyTorch 2.14.0+cu132, vLLM 0.36.0,
FlashInfer 0.7.6.post1 and CuTe DSL 4.8.0. Use a vLLM-Omni checkout
with `magi2_nvfp4_path` support. With preload enabled, 49 pairs stayed
in VRAM and 239 in host memory. Both steps ran without further expert reads.
The server command and full generation remain unverified.
