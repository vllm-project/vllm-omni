# SandAI MAGI-2 Preview

Choose the serving command for the four GPUs on your host.

| GPUs on one host | Four-GPU deployment guide |
| --- | --- |
| 4× NVIDIA B200 (SM100) | [Deploy on B200](B200.md) |
| 4× NVIDIA H200 (SM90) | [Deploy on H200](H200.md) |
| 4× NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120) | [Deploy on RTX PRO 6000](RTX-PRO-6000.md) |

For Ascend hardware, see the [four-NPU serving guide](NPU.md).

## Prepare the NVIDIA runtime

Start in a CUDA vLLM-Omni installation with this integration, CuTe DSL,
`uv`, the Hugging Face CLI and FFmpeg. The local BF16 expert operator ships
in [FlashInfer 0.7.8](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8).
It requires SM90, SM100 or SM120/121. L20X (SM89) cannot run this operator.

If both imports below already work, keep your installed packages. For a
runtime pinned to an older FlashInfer, use a temporary directory in the
serving shell so other vLLM processes keep their installed version.

```bash
fi_dir=$(mktemp -d)
uv pip install --no-deps --target "$fi_dir" flashinfer-python==0.7.8
export PYTHONPATH="$fi_dir${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import cutlass.cute; from flashinfer.fused_moe import multi_head_latent_moe, prepare_multi_head_latent_moe_weights'
```

## Prepare the checkpoint

Allow about 274 GiB for the Preview files. Set `MAGI2_CKPT` to the
directory containing `preview/` and `text_encoder/`. To download the
revision used for qualification, run the following in the serving shell.

```bash
export MAGI2_CKPT=/path/to/MAGI-2-preview
hf download sand-ai/MAGI-2-preview \
  --revision 2dea51b64db47ee5b4402d36fd90829a0c58913b \
  --include 'preview/*' 'text_encoder/*' 'vae/*' 'turbo_vae/*' 'stable-audio-open-1.0/*' \
  --local-dir "$MAGI2_CKPT"
```

Follow the guide for your hardware in the same shell. The four-GPU
configuration keeps prepared expert weights across denoising steps.
The output rank releases them to make room for prompt encoding and
rebuilds them directly from the host checkpoint tensors when the
transformer returns to the GPU. HSDP excludes
rank-local experts from sharding, so those weights can also be reused.
Layerwise offload prepares each incoming weight bank on demand because
the same device buffer may hold different layers across calls.

FlashInfer uses a fixed reduction order for routed experts in both
`MAGI2_DETERMINISTIC` modes. This guarantees repeatability of the local
operation with identical inputs. Changing the implementation can still
change the generated video at the same seed.

## Check the local expert operator

The adapter test compares its output bit for bit with a direct FlashInfer
call. It also checks relative L2 error below 1% against PyTorch. The
PyTorch reference rounds the BF16 projections before SwiGLU7, while
FlashInfer fuses the activation and combines expert outputs in FP32.
Run the test in a vLLM-Omni checkout with test dependencies installed
and one supported GPU visible.

```bash
python -m pytest -sv tests/diffusion/models/magi2/test_flashinfer_moe.py
```

## Verify serving

Once the server is ready, run this one-step smoke test in a second
terminal. Use 100 steps for a full Preview request.

```bash
curl -fsS http://127.0.0.1:8091/health
curl --fail-with-body -sS http://127.0.0.1:8091/v1/videos/sync \
  -F 'prompt=A red fox walks through fresh snow.' -F seed=42 \
  -F size=896x512 -F seconds=10 -F num_frames=125 -F fps=12.5 \
  -F num_inference_steps=1 -F 'extra_params={"resolution":"540p"}' \
  -o magi2-preview.mp4
ffprobe -v error -count_frames -of json \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,duration,sample_rate,channels \
  magi2-preview.mp4
```

Expect 125 video frames at 896 × 512 and 12.5 fps, plus 44.1 kHz stereo
audio. Both tracks should last 10 seconds.
