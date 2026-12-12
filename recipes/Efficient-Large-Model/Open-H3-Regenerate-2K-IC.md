# Open-H3-Regenerate-2K-IC

Use IC as the default 2K stage after a Pika draft. It extends the existing
Regenerate implementation with the released Ref2VA, HyperFlow and IC contracts.
The [original FL2VA Regenerate recipe](Open-H3-Regenerate-2K-H200.md) remains
available for deployments that explicitly select those weights.

## Serve the IC refiner

The default is `up3`: three Euler steps on the tail of HyperFlow's shift-12
grid. Four steps selects `up4`; eight selects `hf8`. IC keeps the low-resolution
draft in context, with its prescribed reference noise and clean silence rows.
The HyperFlow, LMS Sharp and IC deltas are applied in release order. The loader
checks all Sharp curve branches are inert for the supported release.

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VAE_LEGACY_TEMPORAL=1 \
vllm serve Efficient-Large-Model/Open-H3-Regenerate-2K-IC --omni \
  --revision 54a7104b204fb46486cf85c2f600942118186d57 \
  --trust-remote-code --task-type ref2va --num-gpus 1 \
  --tensor-parallel-size 1 --text-encoder-tp-size 1 --usp 1 --ring 1 \
  --vae-use-tiling --enforce-eager --diffusion-attention-backend CUDNN_ATTN \
  --additional-config '{"latent_refine_max_tokens_per_rank":200000}' \
  --host 127.0.0.1 --port 8001
```

This configuration targets a B200 with enough memory for the native BF16
Ref2VA DiT, encoder and original H3 VAE with default decode autocast. The higher token budget includes
the draft reference, 2K target and text/vision conditioning; it is not a memory guarantee on other
hardware. Local text/vision and VAE encoding, eager request execution and
unquantized IC weights are required. Approximate denoising caches, request
LoRA overrides, CFG and custom sigma grids are unsupported.

The resolver downloads the pinned IC assets and native MiniMax-H3 Ref2VA base
at `42ed227ee7df40d41602854ae760620d6eb651fe`. Reuse an existing base with
`additional_config.regenerate_base_model_path`. The IC bundle may also be a
local directory. The IC adapters are loaded once; do not pass `--lora-path`.

This implementation uses the original standard VAE. The release's optional
24-layer fast VAE and its acceleration engine are not integrated here.

## Regenerate a Pika draft

First generate a 1344x768, 124-frame, 24 fps draft with
[Pika NVFP4](../MiniMaxAI/Pika-H3-Flex.md#nvfp4-qad). Send it to the IC server
with the same prompt. `size` describes the input canvas; the default refinement
target is 2560x1440.

```bash
curl --fail-with-body http://127.0.0.1:8001/v1/videos/sync \
  --form-string "prompt=$(cat prompt.txt)" \
  -F 'source_video=@pika-draft.mp4' -F 'size=1344x768' \
  -F 'num_frames=124' -F 'fps=24' -F 'seed=42' \
  -F 'extra_params={"regenerate":true}' --output ic-2k.mp4
```

Omitting `num_inference_steps` selects `up3`. Use `num_inference_steps=4` or
`8` for the other released grids. The current silence asset fixes the request
at 124 frames and 24 fps. The draft's audio follows the existing Regenerate
audio-preservation path. Direct latent transfer and automatic multi-model
orchestration are outside this recipe; the MP4 handoff works across separate
serving processes.

For explicit 1080p or UHD output, see the [single-B300 IC recipe](Open-H3-Regenerate-2K-IC-B300.md).

## Validation

A real `up3` request on one B200 completed with HTTP 200 using Diffusers
0.42.1, the original H3 VAE with default decode autocast and a 200,000-token budget. Its Pika NVFP4 input
is 1344x768; decoding the output confirms 2560x1440, 124 frames at 24 fps and
stereo 32 kHz audio. The request omitted `num_inference_steps` and selected
three steps. The first successful complete-MP4 request after the integration
fixes took 178.28 seconds; this is a functional sample, not a warmed benchmark.

[Validation record and artifact publication status](https://github.com/vllm-project/vllm-omni/pull/9777).
This sample does not establish comparative quality, numerical equivalence to
another engine, other hardware/shapes, or GPU qualification of `up4`/`hf8`.

CPU tests cover release grids, noise order, native endpoint conditioning,
fused adapter layouts, fixed audio, the complete denoise input path and
cross-device refinement/audio handoff. Original Regenerate and keep-steps
contracts are included in the regression checks.

## References

- [IC model and inference contract](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC)
- [Original Regenerate integration](https://github.com/vllm-project/vllm-omni/pull/9562)
