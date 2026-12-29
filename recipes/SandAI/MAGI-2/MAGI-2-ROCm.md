# MAGI-2 on AMD Instinct MI325X

Use native BF16 and Dense attention on eight MI325X GPUs. All 40 layers
fit on the GPUs. vLLM-Omni runs attention through AITER and the row, mHC
and routed-expert kernels through Triton.

## Prepare the checkpoint

[Download the checkpoint and companion models](README.md#prepare-the-checkpoint)
to `/models/MAGI-2`.

## Start a shell

Use a vLLM-Omni ROCm image built from a commit that includes this recipe.

```console
docker run -it --rm --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video \
  -v /models/MAGI-2:/models/MAGI-2:ro \
  --entrypoint bash rocm/vllm-omni:<commit>
```

## Online serving

Start the server with all eight GPUs.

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

The first request after startup is slower than the following ones.

## Verification

In a second terminal on the same host, submit the four-second
[text request](MAGI-2-requests.md#text) or
[first-frame request](MAGI-2-requests.md#first-frame), then
[poll and download](MAGI-2-requests.md#poll-and-download) the result.
[Check both streams](MAGI-2-requests.md#check-the-output) for 102 frames at
1280×720 and 25 fps, with 44.1 kHz stereo audio.

## Measured on eight MI325X GPUs

PLACEHOLDER
