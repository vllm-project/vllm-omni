# FastPAN2 on B300

> Text-to-video and image-to-video in eight transformer forwards with FastPAN2

## Summary

- Vendor: IFM
- Model: [`IFM/FastPAN2`](https://huggingface.co/IFM/FastPAN2)
- Tasks: text-to-video (T2V) and image-to-video from a first frame (I2V)
- Mode: offline `Omni.generate` and OpenAI-compatible `/v1/videos` serving
- Hardware: 1x NVIDIA B300 (288 GB)
- Maintainer: IFM

## When to use this recipe

FastPAN2 is the distilled student of [PAN 2](PAN2.md): the same 29B
architecture, text encoder, VAE and prompt format, sampled in 8 transformer
forwards without classifier-free guidance instead of PAN 2's 100 (50 guided
steps), with VSA2 block-sparse attention at 90% sparsity. Use it when latency
matters more than the last bit of fidelity to the teacher; the model card
reports where it differs from PAN 2.

## Supported model contract

| Item | Contract |
| --- | --- |
| Tasks | T2V; I2V from one first-frame image |
| Prompt | One PAN 2 structured-caption prompt per request ([prompt format](PAN2.md#prompt-format)); no negative prompt |
| Output | 704x1248 at 24 fps, 5-20 s; `num_frames` of the form `4k+1` (`121` = 5 s, `241` = 10 s, `481` = 20 s) |
| Sampling | Fixed by the checkpoint's `fastvideo_inference.json`: 8 fused PDD blocks, shift 9, no CFG |
| Attention | VSA2 on 128-token (4x4x8) tiles at sparsity 0.9; needs `--diffusion-attention-backend FASTVIDEO_VSA` |
| Rejected | `num_inference_steps` other than 8, `guidance_scale` other than 1, a negative prompt, another `flow_shift` (HTTP 400) |

The pipeline reads `fastvideo_inference.json` at load and refuses a contract it
does not implement. Without `--diffusion-attention-backend FASTVIDEO_VSA` the
server refuses to start, because any other backend would run the student with
dense attention.

## References

- [Model card](https://huggingface.co/IFM/FastPAN2)
- Reference implementation: [FastVideo PR #2124](https://github.com/hao-ai-lab/FastVideo/pull/2124)
- [PAN 2 recipe](PAN2.md) (prompt format, guardrails, request fields)
- Shared examples: [`text_to_video.py`](../../examples/offline_inference/text_to_video/text_to_video.py),
  [`image_to_video.py`](../../examples/offline_inference/image_to_video/image_to_video.py)

## Hardware

- Accelerator: NVIDIA B300 SXM6, 288 GB
- Devices: 1
- Qualification: runtime-qualified on 1 GPU at 704x1248, 121 frames;
  Ulysses SP=2 runtime-checked on 2x B300 at the same size

## Software environment

- OS: Ubuntu 24.04, driver 595.112.07, CUDA 13.2
- Python 3.12, torch 2.14.0+cu130, vLLM 0.34.0, fastvideo-kernel 0.3.4
- vLLM-Omni: this PR

## Command

```bash
pip install git+https://github.com/ifm-ai/pan2-guardrail  # PAN 2 guardrails
vllm serve IFM/FastPAN2 --omni --port 8000 --diffusion-attention-backend FASTVIDEO_VSA
```

The repository is private until release; set `HF_TOKEN`.

Text-to-video, 5 s:

```bash
curl -X POST http://localhost:8000/v1/videos/sync \
  -H "Accept: video/mp4" \
  -F "prompt=<prompt.json" \
  -F "size=1248x704" \
  -F "num_frames=121" \
  -F "fps=24" \
  -F "seed=1234" \
  --output fastpan2_t2v.mp4
```

Image-to-video adds `-F "input_reference=@first_frame.jpg"`. Leave
`num_inference_steps`, `guidance_scale` and `negative_prompt` unset.

Offline, with the shared examples:

```bash
export DIFFUSION_ATTENTION_BACKEND=FASTVIDEO_VSA
python examples/offline_inference/text_to_video/text_to_video.py \
  --model IFM/FastPAN2 --prompt "$(cat prompt.json)" \
  --num-inference-steps 8 --guidance-scale 1 \
  --height 704 --width 1248 --num-frames 121 --output fastpan2_t2v.mp4

python examples/offline_inference/image_to_video/image_to_video.py \
  --model IFM/FastPAN2 --image first_frame.jpg --prompt "$(cat prompt.json)" \
  --num-inference-steps 8 --guidance-scale 1 \
  --height 704 --width 1248 --num-frames 121 --output fastpan2_i2v.mp4
```

## Verification

A 5 s request returns a 121-frame 704x1248 MP4 at 24 fps. The server log
shows `FASTVIDEO_VSA` resolved for the DiT attention and 8 denoising steps per
request.

## Notes

- Memory: about 95 GiB (97,114 MiB reported by the worker) peak per GPU for 121 frames on one B300 (no offload).
- Latency (warm, 1x B300, 121 frames, 704x1248, text encoding, 8 forwards and
  VAE decode included): 19.1-19.8 s offline (8 forwards: 8.2 s); 22.5-23.2 s for `/v1/videos/sync` with MP4 encoding. With `--usp 2` on 2x B300 the 8 forwards take 6.6 s and the request about 20.4 s.
- The VAE decodes in bf16, as for PAN 2.
- Known limitations: CUDA only; no CFG parallelism or cache backend (the
  student has no guidance and nothing to cache); ring and all-gather sequence
  parallelism are refused, as for PAN 2.

## Supported features

| Feature | Status |
| --- | --- |
| Single GPU, resident | Validated (B300) |
| [Ulysses sequence parallelism](../../docs/user_guide/diffusion/parallelism/overview.md) | Runtime-checked with `--usp 2` (5 s T2V): output within the bf16 rounding band of 1 GPU |
| Tensor parallelism | Implemented as for PAN 2 (heads are sharded, VSA2 is per head); not validated |
| CFG parallelism, Cache-DiT, TeaCache | Refused at startup |
| Layerwise offload | Not validated |

## Qualification evidence

Measured on 1x B300 against the reference implementation (FastVideo PR #2124 at `2d8a3ae1`, all offloads off),
same prompt, seed 1234, 704x1248, 121 frames:

| Check | Result |
| --- | --- |
| VSA2 vs FastVideo `vsa2_train` kernel (random inputs, 3 geometries) | identical tile selection; output rel-L2 0.0024-0.0028 |
| T2V final latents vs FastVideo | cosine 0.971-0.986 (FastVideo's own fused vs unfused kernels: 0.983) |
| T2V frames vs FastVideo | PSNR 25.0-28.2 dB, SSIM 0.89-0.93 (FastVideo fused vs unfused: 27.1 dB, 0.93) |
| I2V frames vs FastVideo | PSNR 39.0 dB, SSIM 0.983 |
| Warm latency, T2V 5 s, 1x B300 | vLLM-Omni 19.1-19.8 s, FastVideo 13.1 s (denoising 8.2 s vs 7.0 s) |

The distilled 8-step sampler amplifies bf16 rounding, so outputs match the reference within the band its own kernel
variants span rather than bit for bit.
