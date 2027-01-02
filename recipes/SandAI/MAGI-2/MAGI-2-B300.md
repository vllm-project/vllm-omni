# MAGI-2 on NVIDIA B300

Generate a 10-second, 720p video with stereo audio on four or eight B300
GPUs in one machine. Both profiles use the same [`sand-ai/MAGI-2` checkpoint](https://huggingface.co/sand-ai/MAGI-2).

| Profile | When to use it | What runs |
| --- | --- | --- |
| **Lossless** | Check quality, use a first frame or add references | Native BF16, dense attention, no caching |
| **Performance** | Reduce text-to-video latency | NVFP4 routed experts, Sol-Attn after three dense steps, Cache-DiT W8-S5 |

Lossless keeps the original model precision. Output can still vary across
GPU counts and kernels.

## Prepare the checkpoint

[Download the checkpoint and companion models](README.md#prepare-the-checkpoint)
to `/models/MAGI-2`. [Install from source](MAGI-2-CUDA.md#install-from-source)
or use the [Docker container](MAGI-2-CUDA.md#run-with-docker) for 8× Lossless.

For Performance, [check FlashInfer and host RAM](MAGI-2-CUDA.md#start-a-server).
Allow about 864 GiB of host RAM for BF16 expert staging across the node,
plus buffers. Use a build with MAGI-2 modality caching, Cache-DiT 1.5.11,
CuTe DSL and [Sol-Attn 0.5.0](MAGI-2-CUDA.md#sol-serving-results).

<details>
<summary>Install the pinned Sol-Attn build for Performance</summary>

```console
uv pip install --no-deps 'git+https://github.com/NVlabs/Sana.git@a95ad62f8ef298a4fab78476f7258751d7c3516e#subdirectory=techniques/sparse_backends'
```

</details>

## Online serving

In the [interactive recipe](../../README.md#open-the-interactive-recipe),
select **B300** and **Text**, then choose the GPU count and profile under
**Variant**. Alternatively, expand one command below. Restart the server
when switching profiles.

**4× Performance requires [four-GPU FlashInfer support](https://github.com/vllm-project/vllm-omni/pull/13255).**
A build restricted to Ulysses 8 cannot run it.

<details open>
<summary>8× Lossless</summary>

All 40 layers fit on the GPUs.

```console
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 \
  --text-encoder-tp-size 8 --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 2400 --stage-init-timeout 1800
```

</details>

<details>
<summary>8× Performance</summary>

All 40 layers stay on the GPUs. FlashInfer packs the routed experts at load time.

```console
CACHE_CONFIG='{
  "Fn_compute_blocks":2, "Bn_compute_blocks":2,
  "max_warmup_steps":8, "max_continuous_cached_steps":2,
  "residual_diff_threshold":0.08,
  "enable_taylorseer":true, "taylorseer_order":2,
  "scm_steps_mask":[1,1,1,1,1,1,1,1,0,1,0,0,1,0,0,1],
  "scm_steps_policy":"static"
}'
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:4 \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 --ulysses-degree 8 --ulysses-a2a-backend auto \
  --text-encoder-tp-size 8 --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --moe-backend flashinfer_cutedsl --diffusion-quantization-config '{"moe":"nvfp4_per_token"}' \
  --diffusion-attention-config.per_role.self.backend SOL_ATTN \
  --custom-pipeline-args '{"magi2_sol_dense_steps":3,"magi2_cache_mode":"recompute"}' \
  --cache-backend cache_dit --cache-config "$CACHE_CONFIG" \
  --enable-cache-dit-summary --enable-execution-summary \
  --init-timeout 3200 --stage-init-timeout 2800
```

</details>

<details>
<summary>4× Lossless</summary>

This configuration keeps 30 layers on the GPUs and streams ten from
pinned host memory. It has not been qualified for the ten-second request.

```console
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 4 --tensor-parallel-size 1 \
  --text-encoder-tp-size 4 --ulysses-degree 4 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 4 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 30 \
  --custom-pipeline-args '{"magi2_dlo_retain_resident":true,"magi2_dlo_striped":true}' \
  --init-timeout 3200 --stage-init-timeout 2800
```

</details>

<details>
<summary>4× Performance</summary>

Use the [four-GPU FlashInfer build](https://github.com/vllm-project/vllm-omni/pull/13255/commits/17313599b4a8fa729f9117e3dc35c860116168ec).
All 40 layers stay on the GPUs.

```console
CACHE_CONFIG='{
  "Fn_compute_blocks":2, "Bn_compute_blocks":2,
  "max_warmup_steps":8, "max_continuous_cached_steps":2,
  "residual_diff_threshold":0.08,
  "enable_taylorseer":true, "taylorseer_order":2,
  "scm_steps_mask":[1,1,1,1,1,1,1,1,0,1,0,0,1,0,0,1],
  "scm_steps_policy":"static"
}'
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:4 \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 --ulysses-a2a-backend auto \
  --text-encoder-tp-size 4 --vae-patch-parallel-size 4 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --moe-backend flashinfer_cutedsl --diffusion-quantization-config '{"moe":"nvfp4_per_token"}' \
  --diffusion-attention-config.per_role.self.backend SOL_ATTN \
  --custom-pipeline-args '{"magi2_sol_dense_steps":3,"magi2_cache_mode":"recompute"}' \
  --cache-backend cache_dit --cache-config "$CACHE_CONFIG" \
  --enable-cache-dit-summary --enable-execution-summary \
  --init-timeout 3200 --stage-init-timeout 2800
```

</details>

## Verification

In another terminal, [check the server](MAGI-2-CUDA.md#check-the-server).
When it returns 200, send the same request for either profile. The
Performance cache schedule requires exactly 16 steps.

```console
curl -sS --noproxy 127.0.0.1 --fail-with-body http://127.0.0.1:8000/v1/videos \
  --form-string 'prompt=Wind moves the branches in a blue forest. Leaves rustle and a bird calls.' \
  -F seconds=10 -F size=1280x720 -F fps=25 -F num_inference_steps=16 -F seed=42 \
  -o t2va.job.json
```

[Poll and download](MAGI-2-requests.md#poll-and-download), then
[check the MP4](MAGI-2-requests.md#check-the-output) for 250 frames at
1280×720, 25 fps and 44.1 kHz stereo audio. Compare motion, sound and
timing with Lossless using the same seed. Repeat the request after it
finishes. Record the first and warm `inference_time_s` separately from
the time between submitting and downloading the job.

For the [four-second text request](MAGI-2-requests.md#text), expect 102
frames. In the [eight-GPU Lossless test](MAGI-2-CUDA.md#four-second-serving-measurements),
the server took **34.34 s** for text, **35.08 s** with a first frame
and **57.11 s** with mixed references. The highest memory reading on any
GPU was **183.78 GiB**.

### Cancel a job

Replace `VIDEO_ID` with the `id` from the POST response. Deleting a
completed job removes the stored result.

```console
curl -sS --noproxy localhost --fail-with-body -X DELETE \
  http://localhost:8000/v1/videos/VIDEO_ID
```

## Ten-second clips with Sol-Attn and Cache-DiT

The Performance commands follow the [SGLang MAGI-2 Fast recipe](https://github.com/sgl-project/sglang/blob/e19fb0f1ff3da9553346485c6c81dddc386a5d10/docs/cookbook/diffusion/SandAI/MAGI-2.mdx#L290-L354)
for the cache schedule. Choose `magi2_s5` in SGLang. Its `fast` cache
alias skips six steps. SGLang uses FP8 experts on four B300s, while
vLLM-Omni uses NVFP4 on either GPU count.

### Check the cache schedule

Steps start at zero. The first and last two layers process all tokens at
every step. The middle 36 layers follow this schedule.

| Steps | Self-attention | Middle layers |
| --- | --- | --- |
| 0–2 | Dense | Compute all tokens |
| 3–7, 9, 12, 15 | Sol, tau 1 | Compute all tokens |
| 8, 10–11, 13–14 | Video cache hit | Predict video with second-order TaylorSeer. Recompute audio and text with the latest full step's video keys and values. |

Look for `"cached_steps": 5` in the `OmniExecution` summary and a
`MAGI-2 recomputed` log entry at each hit. If a GPU lacks space for the
video cache, all ranks switch to first-order audio prediction and reuse
the latest text residual. The log reports `mode=disabled` for video KV.
Neither path transfers cached video keys or values from the host.

Use pure Ulysses without overlap chunks. The audio and text rows must fit
on the last rank. Modality caching supports text prompts only. For a
first frame, references or edits, restart with [Lossless](#online-serving).

## Offline generation

Stop the server to free the GPUs. Run this command from the repository root.

```console
python examples/offline_inference/text_to_video/text_to_video.py \
  --model /models/MAGI-2 --model-class-name Magi2VideoPipeline \
  --prompt 'Wind moves the branches in a blue forest. Leaves rustle and a bird calls.' \
  --enforce-eager --ulysses-degree 8 --seed 42 --fps 25 \
  --extra-body '{"seconds":4}' --output magi2.mp4
```

For a locked first frame, add `--image tests/e2e/accuracy/magi2/inputs/sample_000.jpeg`.
For multiple files, see the [mixed-reference request](MAGI-2-requests.md#mixed-refs).

## Video settings

Each request takes one prompt and produces one video with stereo audio.
The defaults are 10 seconds, 16 steps, 720p, 16:9 and 25 fps. The maximum
duration is 30 seconds. See [request modes](MAGI-2-requests.md#request-modes)
for first frames, references and experimental editing.

### Output sizes and timing

| Aspect ratio | 720p | 540p |
| --- | --- | --- |
| `16:9` | 1280×720 | 896×512 |
| `9:16` | 720×1280 | 512×896 |
| `4:3` | 1120×832 | 832×624 |
| `3:4` | 832×1120 | 624×832 |
| `1:1` | 960×960 | 720×720 |
| `21:9` | 1472×640 | 1120×480 |

The decoder produces `1 + 4k` frames at 12.5 fps and appends a copy of
the final frame at 25 fps. A 10-second request produces 125 or 250 frames,
respectively. Set `fps` independently of resolution.

## Reference inputs

For the mixed-reference benchmark, put these five files in the same directory.

| Files | Source |
| --- | --- |
| `sample_000.txt`, `sample_000.jpeg`, `sample_001.jpeg` | [Bundled caption and images](../../../tests/e2e/accuracy/magi2/inputs/) |
| `motion.mp4` | Three seconds of FFmpeg `testsrc2` at 320×192, 25 fps, H.264 `yuv420p`, with a 440 Hz tone in stereo AAC at 44.1 kHz. |
| `tones.wav` | Three seconds of 44.1 kHz stereo PCM, signed 16-bit little-endian. Use 660 Hz left and 880 Hz right, each with amplitude 0.08. |
