# MAGI-2

<img src="https://recipes.vllm.ai/providers/sand-ai.jpeg" alt="Sand AI" width="64" height="64" align="right">

Generate video with stereo audio from text, a first frame or media
references using [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2).
For `sand-ai/MAGI-2-preview`, use the [Preview guides](../MAGI-2-preview/README.md).

## Choose a server configuration

| Platform | Start here |
| --- | --- |
| NVIDIA | [Recommended setup and Docker](MAGI-2-CUDA.md#recommended-setup) · [H100](MAGI-2-H100.md) · [H200](MAGI-2-H200.md) · [B200](MAGI-2-B200.md) · [B300](MAGI-2-B300.md) · [RTX PRO 6000](MAGI-2-RTX-PRO-6000.md) |
| AMD | [Instinct MI325X](MAGI-2-ROCm.md) |
| Ascend | [Interactive BF16 profiles](MAGI-2-NPU.md#interactive-recipe) · [Builds with Magi2BasePipeline](MAGI-2-NPU.md#builds-with-magi2basepipeline) |
| Intel | [GPU D-series](MAGI-2-XPU.md) |
| Moore Threads | [MTT S5000](MAGI-2-MUSA-MTTS5000.md) |

To generate a command, [open the interactive recipe](../../README.md#open-the-interactive-recipe).
Select **Hardware**, keep the recommended **Variant** and choose **Text**.

## Prepare the checkpoint

Install the Hugging Face CLI on the host and download all five components.
Allow about **955 GiB** for the full checkpoint. All expert formats use
the same BF16 weights.

```console
pip install huggingface_hub
hf download sand-ai/MAGI-2 --local-dir /models/MAGI-2/base
hf download sand-ai/MAGI-2-TurboVAED --local-dir /models/MAGI-2/turbo_vae
hf download Qwen/Qwen3.5-27B --local-dir /models/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /models/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /models/MAGI-2/ear_vae
```

The transformer repository stores all 41 shards at its root, so download
it into `base/`. Pass the parent directory `/models/MAGI-2` to the server.
Every worker needs access to all five directories.

| Directory | Required files |
| --- | --- |
| `base/` | 41 transformer shards, `model.safetensors.index.json` and `audio_latent_stats.safetensors` |
| `turbo_vae/` | `config.json` and `model.safetensors` for the Turbo video decoder |
| `text_encoder/` | Qwen3.5-27B weights, configuration, processor and tokenizer |
| `vae/` | `Wan2.2_VAE.pth` |
| `ear_vae/pretrained_weight/` | `ear_vae_44k.pyt` |

## Reuse a first frame

Add `--custom-pipeline-args '{"magi2_first_frame_cache_mib":32}'` when serving
MAGI-2 to reserve up to 32 MiB of host memory for first-frame latents per output
worker. The cache is off by default. It reuses the VAE result when requests
produce the same resized first frame, even when their prompts differ. It applies
when reference parallelism and VAE encoder parallelism both have degree one.
The output worker logs a startup warning if a higher degree bypasses the cache.

## Generate a video

**We highly recommend the [MAGI-2 prompt-writing skill](https://github.com/vllm-project/vllm-omni/blob/main/.agents/skills/magi2-prompt-writing/SKILL.md) for text-to-video and first-frame image-to-video.**
vLLM-Omni sends your prompt to the model as written. Give the skill your
idea, clip duration and, for image-to-video, the first frame. It produces
a structured JSON caption with timing, camera movement and sound.

Save the caption as `caption.json` and replace the example's `-F 'prompt=...'`
with `-F 'prompt=<caption.json'`. Keep prompts that use `ref_1`, `ref_2`
or other numbered references unchanged.

1. Start the server in the [guide for your hardware](#choose-a-server-configuration).
2. In another terminal on the same host, [submit a text prompt and download the MP4](MAGI-2-requests.md#text). No media files are needed.
3. [Verify video and audio](MAGI-2-requests.md#check-the-output). Then try a [locked first frame](MAGI-2-requests.md#first-frame) or [mixed references](MAGI-2-requests.md#mixed-refs) on supported hardware.

[Compare measured NVIDIA latency and peak GPU memory](MAGI-2-CUDA.md#four-second-serving-measurements).
