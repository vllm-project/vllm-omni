# MAGI-2 on CUDA

## Recommended setup

Use eight GPUs of the same model on one machine. Select your GPU below
for the launch command. The server handles one request at a time.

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
Choose your GPU under **Hardware**, select the format in the table under
**Variant**, then choose **Text**.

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
Reserve 955 GiB for the downloads. FlashInfer stages about 108 GiB of BF16
experts per worker in host RAM before packing (864 GiB across eight workers).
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
B300 uses native BF16. Its transformer runs eagerly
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
We tested only Dense on B300.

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

## Try Sol-Attn2 on Blackwell

`SOL_ATTN2` enables experimental 4-bit sparse self-attention in the
MAGI-2 transformer. Dense remains the default. This integration requires
the **SM103a** kernel to return the normalization state for learned
attention sinks. Use a CUDA toolkit with `nvcc` support for `sm_103a`.

In the [serving environment](#install-from-source), install Ninja and
`sol-attn` 0.6.0 from the pinned source revision. The first server start
compiles the CUDA extension.

```console
uv pip install ninja 'sol-attn @ git+https://github.com/NVlabs/Sana.git@03bd0029455e1295cd9055352c7ea67bc2adfb9d#subdirectory=techniques/sparse_backends'
```

[Prepare the checkpoint](README.md#prepare-the-checkpoint), then start the
server with BF16 experts and pure Ulysses sequence parallelism. Leave
`--fa-deterministic`, `magi2_sparse_window`, `--diffusion-attention-schedule`
and `--diffusion-kv-cache-dtype` unset.

```console
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 \
  --text-encoder-tp-size 8 --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 2400 --stage-init-timeout 1800 \
  --diffusion-attention-config.per_role.self.backend SOL_ATTN2 \
  --diffusion-attention-config.per_role.self.sol_attn2_beta 0.85
```

Look for `MAGI-2 approximate DiT self-attention enabled (sol_attention2)`
in the log. Run the [text request](MAGI-2-requests.md#text) and
[check both streams](MAGI-2-requests.md#check-the-output).

The routing coefficient `sol_attn2_beta` defaults to 0.85. Higher values
generally select fewer blocks. The actual sparsity depends on the input.
By default, each request uses dense BF16 attention for the first quarter
of denoising steps (rounded up) and the first two layers of every step.
For 16 steps, Sol-Attn2 runs in the last 38 layers of steps 5 through 16.
**Keep this protection enabled.** Appending
`--diffusion-attention-config.per_role.self.sol_attn2_warmup false`
disables both safeguards and can cause severe artifacts late in the video.

Restart the server to switch backends. For Dense, omit both
`--diffusion-attention-config` options. The pinned package also includes
Sol-Attn v1. To use it, install CuTe DSL and `cuda-python`, then replace
both options with `--diffusion-attention-config.per_role.self.backend SOL_ATTN`.
