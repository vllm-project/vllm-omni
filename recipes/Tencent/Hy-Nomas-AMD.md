# Hy-Nomas video generation on AMD Instinct

## Summary

[`tencent/Hy-Nomas-Diffusers`](https://huggingface.co/tencent/Hy-Nomas-Diffusers)
generates text-controlled video with optional camera control. This recipe runs
the BF16 checkpoint on AMD Instinct MI325X (`gfx942`, 256 GiB): offline
generation on one GPU with `hy_nomas.yaml`, and realtime streaming with prompt
and camera updates on two GPUs with `hy_nomas_ar.yaml` (Ulysses degree 2).
MI300X shares the `gfx942` code path; the end-to-end runs below were not
repeated on it. The model contract, deployment profiles, and request
parameters are the same as in the [H200 recipe](./Hy-Nomas.md).

No ROCm-specific setting is required. The DiT uses FlexAttention compiled by
Inductor, PixelUMM local attention uses the aiter variable-length flash
attention, and the text token refiner uses PyTorch scaled dot-product
attention. PixelUMM's fused Triton QK-norm and MRoPE kernel serves CUDA only;
ROCm uses the `torch.compile` tier, which matches eager PyTorch bit for bit.

Optional FP8 PixelUMM decoding was not validated on ROCm.

## Environment

The runs used a ROCm vLLM-Omni image with this checkout of vLLM-Omni mounted
over it. See the
[ROCm installation guide](../../docs/getting_started/installation/gpu/rocm.inc.md)
for the container setup.

| Component | Version |
| --- | --- |
| Image | `rocm/vllm-omni:e1d3986225697e7761eca14790f59b647bb4f704` |
| vLLM | `0.35.0` |
| PyTorch | `2.13.0+rocm10.0.0` |
| Triton | `3.8.0` |

Download the checkpoint as described in
[Software and checkpoints](./Hy-Nomas.md#software-and-checkpoints).

## Offline generation

Run from the vLLM-Omni repository on one GPU:

```bash
python examples/offline_inference/text_to_video/text_to_video.py \
  --model ./Hy-Nomas-Diffusers \
  --deploy-config vllm_omni/deploy/hy_nomas.yaml \
  --prompt 'A forest beside a river.' \
  --height 704 --width 1280 --num-frames 121 --num-inference-steps 8 \
  --guidance-scale 1 --fps 24 --seed 42 \
  --output hy_nomas.mp4
```

The first request includes FlexAttention kernel compilation.

## Realtime streaming

Start the two-GPU AR-Diffusion deployment:

```bash
vllm serve ./Hy-Nomas-Diffusers --omni --port 8098 \
  --deploy-config vllm_omni/deploy/hy_nomas_ar.yaml
```

Connect the shared streaming client from another terminal:

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model ./Hy-Nomas-Diffusers --port 8098 --no-helios-distilled-preset \
  --prompt 'A forest beside a river.' --height 704 --width 1280 \
  --num-frames 241 --num-inference-steps 8 --guidance-scale 1 --fps 24 --seed 42 \
  --prompt-updates '[{"at":2,"prompt":"The camera approaches a wooden bridge.","transition_chunks":0}]' \
  --camera-updates '[{"at":3,"camera":{"camera_trajectory":"pan_left"},"transition_chunks":0}]' \
  --output hy_nomas_stream.mp4
```

`at` is seconds after the server's `video.start` message. An update sent while
a chunk is generating applies at a later chunk boundary, so the chunk it lands
in depends on generation speed. Each media chunk lists the events it was
generated with in `active_interactions`.

## Verify the output

```bash
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames -of json hy_nomas.mp4
```

The GPU tests compare the decoder, attention, and staging paths with reference
implementations. The two-GPU real-weight decoder test reads the checkpoint
from `HY_NOMAS_MODEL` and runs in its own pytest invocation:

```bash
pip install -e ".[dev]"
pytest -v tests/diffusion/models/hy_nomas \
  --ignore=tests/diffusion/models/hy_nomas/test_pixelumm_parallel_cuda.py
HY_NOMAS_MODEL=./Hy-Nomas-Diffusers \
  pytest -v tests/diffusion/models/hy_nomas/test_pixelumm_parallel_cuda.py
```

On ROCm the Triton-tier decoder cases and the FP8 decoder cases are skipped.

## Validated output

All runs used seed 42, eight steps, 704×1280, and 24 fps.

| Run | Devices | Output | Output inspection |
| --- | --- | --- | --- |
| Offline | 1x MI325X | 121 frames, 1280×704, 24 fps; peak reserved memory 62.3 GiB | A forest beside a river with coherent motion between frames. |
| Realtime | 2x MI325X, Ulysses 2 | 241 frames in four media chunks, then the trailer; 1280×704, 24 fps; session 123.0 s | On MI325X the prompt update landed in chunk 1 and `pan_left` in chunk 2; the camera turns toward the river. |

The realtime run streams correctly but below real-time speed: its four media
chunks of 24, 64, 64 and 89 frames arrived after 26.0, 26.7, 35.9 and 34.3 s,
so the 10.0 s of video took 123.0 s, about 0.08x real time. Memory per chunk
was not measured.

`tests/e2e/accuracy/test_hy_nomas.py` passed all 12 cases on one MI325X,
comparing latents bit for bit and decoded video within the pixel tolerance
against the reference implementation. On ROCm the test runs the reference
token refiner with PyTorch scaled dot-product attention, since the reference's
`flash_attn` call is a different kernel there.

These runs cover BF16 offline generation and realtime streaming. The accuracy
test also runs the pipeline with CPU offload, and
`test_pixelumm_parallel_cuda.py` compares distributed PixelUMM window decoding
with serial decoding on two MI325X. FP8 PixelUMM decoding, recent and archived
history, multi-turn continuation, and serving with CPU offload or window
decoding require separate validation on ROCm.
