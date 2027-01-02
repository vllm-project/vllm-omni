# MAGI-2 on NVIDIA B200

## Start a server

This example uses eight GPUs. For fewer GPUs, see the
[one-, two- and four-GPU settings](MAGI-2-CUDA.md#one-two-or-four-gpus).

Use FlashInfer BF16. All 40 layers fit on the GPUs.
[Prepare the checkpoint](README.md#prepare-the-checkpoint) and open the
[Docker shell](MAGI-2-CUDA.md#run-with-docker) or use a
[source installation](MAGI-2-CUDA.md#install-from-source) on a machine with eight GPUs.

```console
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 --text-encoder-tp-size 8 \
  --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --moe-backend flashinfer_cutedsl --init-timeout 2400 --stage-init-timeout 1800
```

[Check the server](MAGI-2-CUDA.md#check-the-server), then
[submit a request](MAGI-2-requests.md#text) and
[download the MP4](MAGI-2-requests.md#poll-and-download).

## Four-second requests on eight GPUs

We timed one request per input after warmup with `sand-ai/MAGI-2` at 1280×720,
25 fps and 16 steps.

| Input | Dense | Sol-Attn |
| --- | ---: | ---: |
| Text | 31.72 s | 25.12 s |
| First frame | 32.10 s | 30.68 s |
| Mixed references | 54.48 s | 79.76 s |

See the [test setup](MAGI-2-CUDA.md#four-second-serving-measurements) and
[Sol-Attn option](MAGI-2-CUDA.md#sol-serving-results).
