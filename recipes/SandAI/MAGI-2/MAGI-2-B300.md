# MAGI-2 on NVIDIA B300

Use native BF16 and Dense attention on eight B300 GPUs. All 40 layers
fit on the GPUs.

In our [four-second MAGI-2 test](MAGI-2-CUDA.md#four-second-serving-measurements),
the server took **34.34 s** for text, **35.08 s** with a first frame
and **57.11 s** with image, video and audio references. The highest
memory reading on any GPU during these requests was **183.78 GiB**.

## Prepare the checkpoint

[Download the checkpoint and companion models](README.md#prepare-the-checkpoint)
to `/models/MAGI-2`. Start the [Docker container](MAGI-2-CUDA.md#run-with-docker)
or [install from source](MAGI-2-CUDA.md#install-from-source).

## Online serving

Start the server on the host with all eight GPUs.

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

## Verification

In a second terminal on the same host, [check the server](MAGI-2-CUDA.md#check-the-server)
and submit the [four-second text request](MAGI-2-requests.md#text).
Use the returned job ID to [poll and download](MAGI-2-requests.md#poll-and-download).
[Check both streams](MAGI-2-requests.md#check-the-output) for 102 frames at
1280×720 and 25 fps (4.08 seconds), with 44.1 kHz stereo audio.

To see the server time, check `inference_time_s` in the completed job.

### Cancel a job

Replace `VIDEO_ID` with the `id` from the POST response. Deleting a
completed job removes the stored result.

```console
curl -sS --noproxy localhost --fail-with-body -X DELETE \
  http://localhost:8000/v1/videos/VIDEO_ID
```

## Ten-second clips with Sol-Attn and Cache-DiT

For text-to-video with audio, this optional configuration keeps all 40
DiT layers on eight B300 GPUs. FlashInfer packs the routed experts into
NVFP4 at load time. The other weights remain in BF16. Stop the previous
server, [check FlashInfer and host RAM](MAGI-2-CUDA.md#start-a-server)
and [install Sol-Attn and CuTe DSL](MAGI-2-CUDA.md#sol-serving-results).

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
  --custom-pipeline-args '{"magi2_sol_dense_steps":3,"magi2_audio_never_skip":true}' \
  --cache-backend cache_dit --cache-config "$CACHE_CONFIG" \
  --enable-cache-dit-summary --enable-execution-summary \
  --init-timeout 3200 --stage-init-timeout 2800
```

After the [health check](MAGI-2-CUDA.md#check-the-server) returns 200,
send exactly 16 steps to match the mask.

```console
curl -sS --noproxy 127.0.0.1 --fail-with-body http://127.0.0.1:8000/v1/videos \
  --form-string 'prompt=Wind moves the branches in a blue forest. Leaves rustle and a bird calls.' \
  -F seconds=10 -F size=1280x720 -F fps=25 -F num_inference_steps=16 -F seed=42 \
  -o t2va.job.json
```

[Poll and download](MAGI-2-requests.md#poll-and-download), then
[check the MP4](MAGI-2-requests.md#check-the-output) for 250 frames at
25 fps and 44.1 kHz stereo audio. Repeat the request after it finishes
and compare `inference_time_s` separately from the first request.

### Check the cache schedule

The [SGLang MAGI-2 Fast recipe](https://github.com/sgl-project/sglang/blob/e19fb0f1ff3da9553346485c6c81dddc386a5d10/docs/cookbook/diffusion/SandAI/MAGI-2.mdx#L290-L354)
uses `magi2_s5` (W8-S5). Its `fast` cache alias selects six skips.
The table compares the 16-step settings. Step indices start at zero.

| Setting | SGLang Fast on B300 | vLLM-Omni command above |
| --- | --- | --- |
| GPUs and routed experts | 4 GPUs, FP8 | 8 GPUs, NVFP4 |
| Self-attention | Dense steps 0–2, then Sol with tau 1 | Same dense prefix and tau |
| Video cache hits | 8, 10, 11, 13, 14 | Same five zeros in the static mask |
| Video prediction | TaylorSeer order 2 | TaylorSeer order 2 |
| Audio and text | Recompute with cached video KV when memory permits | Recompute with GPU-resident video KV |

Check for `"cached_steps": 5` in the `OmniExecution` summary and a
`MAGI-2 recomputed` log entry at each of the five steps. The first and last
two layers still process every token. The middle 36 layers update audio
and text using the most recent full step's video keys and values. For
this clip the keys and values alone require about 3.9 GiB per GPU.

Use pure Ulysses without overlap chunks. The audio and text rows must
fit on the last rank. This mode accepts text only. For references, or
to check motion, speech and timing against a same-seed reference, use
the [dense BF16 server](#online-serving). Matching the cache schedule
does not guarantee identical output across kernels or precisions.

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
