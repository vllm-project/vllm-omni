# MAGI-2 on CUDA

## Recommended setup

Use **1, 2, 4 or 8 GPUs** of the same model on one machine. The server
handles one request at a time.

### One, two or four GPUs

Use Sol-Attn 0.5.0 and a vLLM-Omni build that supports multiple pairs of
MoE heads per FlashInfer worker. In the [interactive recipe](#open-the-interactive-recipe),
select your GPU and **GPU count** to get the matching parallelism and
offload settings. Keep tensor parallelism at 1.

The table shows how many of the 40 layers stay on each GPU. The server
loads the remaining layers from host memory at each denoising step.

| GPU | FlashInfer experts | 1 GPU | 2 GPUs | 4 GPUs |
| --- | --- | ---: | ---: | ---: |
| H100 80 GB | FP8 | 0 | 3 | 8 |
| H200 | FP8 | 4 | 10 | 24 |
| RTX PRO 6000 | NVFP4 | 3 | 8 | 20 |
| B200 | NVFP4 | 8 | 20 | 40 |
| [B300](MAGI-2-B300.md#four-gpus) | NVFP4 | 16 | 40 | 40 |

### Eight GPUs

Select your GPU below for the eight-GPU launch command.

| GPU | Expert format | Layers kept on each GPU | Peak GPU memory with Dense |
| --- | --- | --- | ---: |
| [H100 80 GB](MAGI-2-H100.md#start-a-server) | FlashInfer FP8 W8A8 | 8 of 40 | 38.53 GiB |
| [H200](MAGI-2-H200.md#start-a-server) | FlashInfer FP8 W8A8 | 8 of 40 | 38.52 GiB |
| [RTX PRO 6000 Blackwell Server Edition](MAGI-2-RTX-PRO-6000.md#start-a-server) | FlashInfer NVFP4 W4A4 | 8 of 40 | 32.74 GiB |
| [B200](MAGI-2-B200.md#start-a-server) | FlashInfer BF16 | 40 of 40 | 173.14 GiB |
| [B300](MAGI-2-B300.md#online-serving) | Native BF16 | 40 of 40 | 183.78 GiB |

With 8 layers on each GPU, the server loads the other 32 from host memory
during each denoising step. The table reports the highest memory reading
on any GPU during the [three requests](#four-second-serving-measurements).
We sampled once per second on B300 and every 200 ms on the other cards.
Startup can use more memory.

### Open the interactive recipe

Select `sand-ai/MAGI-2` in [vLLM Recipes](https://recipes.vllm.ai/) or
[open the local preview](../../README.md#open-the-interactive-recipe).
Choose **Hardware** and **GPU count**, then select the recommended
**Variant** and choose **Text**.

## Start a server

FlashInfer requires CuTe DSL and `--enforce-eager`. Before downloading
the weights, run this check in the server environment, including inside
the container if you use Docker. Skip it for native BF16.

```console
python -c "from inspect import signature; from flashinfer.fused_moe.multi_head_latent_moe import prepare_multi_head_latent_moe_weights as prepare; print('quantization' in signature(prepare).parameters)"
```

Expect `True`, even for FlashInfer BF16. If the import fails or the result
is `False`, [install FlashInfer from source](https://docs.flashinfer.ai/installation.html#install-from-source)
and repeat the check.

[Prepare the checkpoint](README.md#prepare-the-checkpoint) on the host.
Reserve 955 GiB for the downloads. FlashInfer stages about 864 GiB of BF16
experts in host RAM across the node before packing. Using fewer GPUs
increases the amount each worker stages.
Allow additional memory for buffers and layer offload.

### Run with Docker

This command opens a shell in the container. If you downloaded the model
elsewhere, change only the path after `src=`. The container still sees
`/models/MAGI-2`. You need Linux and NVIDIA Container Toolkit.

```console
docker run --rm -it --gpus all --network host \
  --shm-size=64g --ulimit memlock=-1:-1 \
  --mount "type=bind,src=/models/MAGI-2,dst=/models/MAGI-2,readonly" \
  --entrypoint /bin/bash vllm/vllm-omni:magi-2
```

### Install from source

Follow the [CUDA installation guide](../../../docs/getting_started/installation/gpu/cuda.inc.md)
using a checkout with `Magi2VideoPipeline` and the matching vLLM version.

### Start serving

Run the command for your GPU in the [setup table](#recommended-setup).
The eight-GPU B300 configuration uses native BF16. Its transformer runs eagerly
even if you omit the flag.

### Check the server

In a second terminal on the same host, wait for HTTP 200.

```console
curl --noproxy 127.0.0.1 -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
```

## Generate your first video

[Submit a text prompt](MAGI-2-requests.md#text), then use the job ID in
`t2va.job.json` to [download the video](MAGI-2-requests.md#poll-and-download).
[Check both streams](MAGI-2-requests.md#check-the-output) before trying
a [first frame](MAGI-2-requests.md#first-frame) or [mixed references](MAGI-2-requests.md#mixed-refs).

## Four-second serving measurements

On eight B300 GPUs, the server took **34.34 seconds** to turn a text prompt
into a four-second video. Adding an image, a video and an audio clip as
references brought that to **57.11 seconds**.

Each pair in the table shows **Dense → Sol-Attn** in seconds.
The eight-GPU B300 measurements used Dense attention only.

| Eight GPUs | Text (s) | First frame (s) | Mixed references (s) |
| --- | ---: | ---: | ---: |
| H100 | 62.04 → **51.08** | 62.39 → **58.56** | **99.63** → 109.24 |
| H200 | 62.30 → **50.73** | 63.06 → **58.23** | **99.42** → 107.22 |
| RTX PRO 6000 | 128.97 → **79.32** | 145.56 → **84.33** | 229.60 → **180.46** |
| B200 | 31.72 → **25.12** | 32.10 → **30.68** | **54.48** → 79.76 |
| B300 (Dense only) | 34.34 | 35.08 | 57.11 |

We ran each example once after a one-step warmup on eight GPUs using
[`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2). Each request used 1280×720, 25 fps, 16 steps and seed 42.
The times include generating and saving the MP4. They exclude server
startup, warmup and download time.

We used vLLM 0.35.0 and PyTorch 2.14.0+cu132. For each GPU model, both
attention backends used the same launch settings. The runs could be on
different machines.

### SOL serving results

On RTX PRO 6000, Sol-Attn saved 49–61 seconds per video across all three
inputs. On H100, H200 and B200 it reduced text latency, but mixed references
finished faster with Dense. For example, B200 took 54.48 s with Dense and
79.76 s with Sol-Attn for the mixed request.

To reproduce the sparse runs, install Sol-Attn 0.5.0 and CuTe DSL.
Append `--diffusion-attention-config.per_role.self.backend SOL_ATTN` to
the launch command. Keep `--fa-deterministic` off. Look for
`MAGI-2 approximate DiT self-attention enabled (sol_attention)` in the log.
