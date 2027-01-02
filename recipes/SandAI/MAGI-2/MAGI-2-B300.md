# MAGI-2 on NVIDIA B300

Keep all 40 layers resident with [four B300s](#four-gpus) using NVFP4
or [eight B300s](#online-serving) using native BF16. For one or two
GPUs, see the [CUDA guide](MAGI-2-CUDA.md#one-two-or-four-gpus).

On eight B300s with Dense attention, our [four-second MAGI-2 test](MAGI-2-CUDA.md#four-second-serving-measurements)
took **34.34 s** for text, **35.08 s** with a first frame
and **57.11 s** with image, video and audio references. The highest
memory reading on any GPU during these requests was **183.78 GiB**.

## Prepare the checkpoint

[Download the checkpoint and companion models](README.md#prepare-the-checkpoint)
to `/models/MAGI-2`. Start the [Docker container](MAGI-2-CUDA.md#run-with-docker)
or [install from source](MAGI-2-CUDA.md#install-from-source).

## Four GPUs

Use a [compatible build](MAGI-2-CUDA.md#one-two-or-four-gpus) with Sol-Attn
0.5.0. Run the [FlashInfer check](MAGI-2-CUDA.md#start-a-server) first.

```console
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 4 --tensor-parallel-size 1 \
  --text-encoder-tp-size 4 --ulysses-degree 4 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 4 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --moe-backend flashinfer_cutedsl \
  --diffusion-quantization-config '{"moe":"nvfp4_per_token"}' \
  --diffusion-attention-config.per_role.self.backend SOL_ATTN \
  --init-timeout 3200 --stage-init-timeout 2800
```

## Online serving

For eight GPUs, use native BF16 and Dense attention.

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
