# MAGI-2 on AMD Instinct MI325X

Use native BF16 and Dense attention on eight MI325X GPUs. All 40 layers
fit on the GPUs. vLLM-Omni runs attention through AITER and the row, mHC
and routed-expert kernels through Triton.

## Tested environment

| Component | Value |
| --- | --- |
| GPU | 8x AMD Instinct MI325X, 256 GB each, one host |
| Image | `rocm/vllm-omni:85bf73ba1c9cd428ebe640201781e17fb92f39c1`, checkout mounted |
| Libraries | vLLM 0.36.0+rocm100, PyTorch 2.13.0+rocm10.0.0, HIP 7.15, AITER 0.1.28 |
| Weights | `sand-ai/MAGI-2` revision `b2622a9d` |

AITER attention is used on gfx942 (MI300-series). Without AITER, on other
architectures and in deterministic mode the server runs the reference
attention, which is many times slower.

Only the configuration above is qualified. MI300X, other AMD GPUs, offline
generation, references other than a first frame, quantization, sparse
attention and layerwise offload have not been measured.

## Prepare the checkpoint

[Download the checkpoint and companion models](README.md#prepare-the-checkpoint)
to `/models/MAGI-2`.

## Start a shell

Run this from a vLLM-Omni checkout that includes this recipe. The image
below was built before the recipe was added, so the checkout is mounted
over it.

```console
docker run -it --rm --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video \
  -v /models/MAGI-2:/models/MAGI-2:ro \
  -v "$PWD":/work/vllm-omni:ro -w /work/vllm-omni \
  -e PYTHONPATH=/work/vllm-omni -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash rocm/vllm-omni:85bf73ba1c9cd428ebe640201781e17fb92f39c1
```

Check that the server code comes from the checkout. This prints a path
under `/work/vllm-omni`.

```console
python -c "import vllm_omni; print(vllm_omni.__file__)"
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

Four-second requests at 1280x720, 25 fps and 16 steps, with `sand-ai/MAGI-2`
at revision `b2622a9d`, one request per row:

| Request | Server time |
| --- | ---: |
| Text, first request after startup | 130.3 s |
| First frame | 82.5 s |
| Text, repeated | 80.5 s |

The highest VRAM held by any server process during these requests was
173.6 GiB.
