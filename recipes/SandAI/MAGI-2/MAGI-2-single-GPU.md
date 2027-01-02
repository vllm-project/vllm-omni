# MAGI-2 on a single GPU

Generate a 5.2-second video with stereo audio from text at **1280×720, 65 frames, 12.5 fps**.
Both cards use FlashInfer NVFP4 experts packed once from the original BF16 weights.

## Requirements

| GPU | VRAM | Recommended host RAM | Expert cache in RAM | SSD usage during inference |
| --- | ---: | ---: | ---: | --- |
| RTX 5090 | 32 GB | 128 GiB | 54 GiB | Stream 223 of 288 expert pairs per step from local NVMe |
| RTX PRO 6000 Blackwell Server Edition | 96 GB | 320 GiB | 217 GiB | Preload all pairs into VRAM and RAM at startup |

- Use Linux and a [source build](MAGI-2-CUDA.md#install-from-source) of vLLM-Omni with `magi2_nvfp4_path` support.
  [Check FlashInfer](MAGI-2-CUDA.md#start-a-server) before packing. We used PyTorch 2.14.0+cu132, vLLM 0.36.0, FlashInfer 0.7.6.post1 and CuTe DSL 4.8.0.
- **Disk space.** Allow about 955 GiB for the [original checkpoint](README.md#prepare-the-checkpoint)
  plus 278 GiB for packed weights. On a single drive, budget 1,233 GiB plus filesystem overhead.
  If you [reuse a packed cache](#pack-once), you can skip the `base/` download.
- **Host memory.** The totals include the expert cache. With less RAM, lower `magi2_nvfp4_ram_gib`.
  Each uncached pair adds about 864 MiB of reads per step. Keep Qwen on a filesystem that supports memory mapping.
- **SSD speed.** The 5090 read 188.16 GiB in 78.57 s on step two. The 2.4 GiB/s average includes compute time.
  Use a fast local NVMe drive with headroom for bursts. We did not measure a minimum drive speed.
  The PRO 6000 needed no further expert reads after preload.

## Two-step benchmarks

One run per setup on a MAGI-2 development checkpoint with full attention, fixed text features, seed 42 and no warmup.
We measured the **first two steps of a 16-step schedule**. Bold entries are the recommended settings.

| GPU | Experts | Step 1 | Step 2 | Peak reserved VRAM | Step 2 reads | Video / audio error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | **W4A16** | 109.41 s | 78.57 s | 29.35 GiB | 188.16 GiB | 1.731% / 3.107% |
| RTX 5090 | W4A4 | 109.75 s | 79.34 s | 30.42 GiB | 184.79 GiB | 2.889% / 4.692% |
| RTX PRO 6000 | **W4A4** | 43.29 s | 23.77 s | 80.11 GiB | 0 GiB | 2.696% / 3.925% |
| RTX PRO 6000 | W4A16 | 61.28 s | 27.02 s | 80.11 GiB | 0 GiB | 1.892% / 2.842% |

Error measures the relative L2 difference from the BF16 latent update after two steps.
The 5090 runs used different cards and GPU cache budgets (1.75 GiB for W4A16, 5.25 GiB for W4A4).
Both PRO 6000 runs used the same card and cache budgets.

## Recommended configuration

| GPU | Experts | DiT | Expert cache (VRAM / RAM) | Measured prompt to MP4 |
| --- | --- | --- | ---: | ---: |
| [RTX 5090](#rtx-5090) | W4A16 | Layerwise offload | 1.75 / 54 GiB | **23 min 59.61 s** |
| [RTX PRO 6000](#rtx-pro-6000) | W4A4 | GPU resident | 27.1 / 217 GiB | **7 min 42.13 s** |

The 5090 keeps BF16 activations for lower error at similar step times.
On the PRO 6000, W4A4 took 12% less time than W4A16 on step two.

We timed one complete 16-step HTTP request per card with MAGI-2-Dev at seed 42.
The timer ran from submitting the [text request](#submit-a-text-request) through downloading the MP4 to local disk.
It includes live Qwen encoding, denoising, audio and video decoding, export and polling every 0.5 s.
Both MP4s decoded to 65 frames at 12.5 fps with 44.1 kHz stereo audio.
An earlier 5090 attempt lost the GPU during denoising. The successful run used another machine.
We have not timed the released weights.

<details>
<summary>Setup time excluded from the measurements</summary>

Packing from BF16 took 46 min 24 s on one PRO 6000 with shared storage and produced 277.81 GiB.
Both cards reused that cache. The 5090 copied it to local NVMe in 278.6 s before starting the server.
From launch to a healthy server took 144.1 s on the 5090 and 606.4 s on the PRO 6000,
which preloaded directly from shared storage. Startup depends on storage throughput.

</details>

## Quick start

### Check FlashInfer

Run this check in the packing and serving environments. It verifies the
FlashInfer streaming API and prints `version@commit`.
Use the same FlashInfer version and Git commit in both environments.

```console
python -c "from vllm_omni.diffusion.models.magi2.layers.cuda.nvfp4_stream import expert_metadata; print(expert_metadata()['flashinfer_build'])"
```

### Pack once

If you already have compatible `dense/` and `experts/` directories in `/ssd/magi2-nvfp4`,
skip the `base/` download and the packing command. Keep `text_encoder/`, `turbo_vae/`,
`vae/` and `ear_vae/` under `/models/MAGI-2`.

To create a cache, [download all five components](README.md#prepare-the-checkpoint)
and pack into a new or empty directory. Repack caches that lack versioned expert headers.

```bash
python -m vllm_omni.diffusion.models.magi2.pack_nvfp4 /models/MAGI-2 /ssd/magi2-nvfp4
```

Run only the server command for your GPU. Leave online quantization disabled.

### RTX 5090

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:8,pinned_max_round_threshold_mb:1
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 1 --max-num-seqs 1 \
  --tensor-parallel-size 1 --text-encoder-tp-size 1 --ulysses-degree 1 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 1 --dtype bfloat16 --enforce-eager \
  --diffusion-offload-config '{"mode":"layer","components":["dit"]}' \
  --custom-pipeline-args '{
    "magi2_nvfp4_path":"/ssd/magi2-nvfp4","magi2_nvfp4_preload":true,
    "magi2_nvfp4_vram_gib":1.75,"magi2_nvfp4_ram_gib":54,
    "magi2_nvfp4_chunk_rows":8192,"magi2_nvfp4_w4a16":true
  }' --init-timeout 2400 --stage-init-timeout 1800
```

### RTX PRO 6000

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:8,pinned_max_round_threshold_mb:1
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 1 --max-num-seqs 1 \
  --tensor-parallel-size 1 --text-encoder-tp-size 1 --ulysses-degree 1 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 1 --dtype bfloat16 --enforce-eager \
  --custom-pipeline-args '{
    "magi2_nvfp4_path":"/ssd/magi2-nvfp4","magi2_nvfp4_preload":true,
    "magi2_nvfp4_vram_gib":27.1,"magi2_nvfp4_ram_gib":217,
    "magi2_nvfp4_chunk_rows":16384
  }' --init-timeout 2400 --stage-init-timeout 1800
```

### Submit a text request

In a second terminal, [check the server](MAGI-2-CUDA.md#check-the-server) and submit the full 16-step request.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Wind moves the branches in a blue forest. Leaves rustle and a bird calls.' \
  -F 'num_frames=65' -F 'size=1280x720' -F 'fps=12.5' \
  -F 'num_inference_steps=16' -F 'seed=42' -o t2va.job.json
```

Use the `id` in `t2va.job.json` to [poll and download the MP4](MAGI-2-requests.md#poll-and-download),
then [check the output](MAGI-2-requests.md#check-the-output).

<details>
<summary>Packed weights and memory use</summary>

The packer stages `dense/` and `experts/` beside the destination and publishes them in one rename.
Before staging any experts, the reader checks each shard's format, FlashInfer build, layout and scale metadata.

Cache budgets round down to whole pairs of 864 MiB plus four bytes.
Allow up to 6.75 GiB of pinned host buffers and 1.69 GiB of GPU staging buffers beyond the caches.
W4A16 expands one pair at a time and needs another 3 GiB plus conversion overhead.
It expects interleaved gate and up rows, restores block scale order and reverses the packing multiplier of 1024.
Only W4A4 uses the fifth tensor, the FP32 activation bound.

</details>
