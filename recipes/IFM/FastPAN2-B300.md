# FastPAN2 on B300

> Text-to-video and image-to-video in eight transformer forwards (or 1-32 on request) with FastPAN2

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
| Sampling | From the checkpoint's `fastvideo_inference.json`: shift 9, no CFG; 8 forwards (the trained partition) by default, `num_inference_steps` 1-32 on FastVideo's balanced partition of the same 32-interval grid |
| Attention | VSA2 on 128-token (4x4x8) tiles at sparsity 0.9, selected automatically (`FASTVIDEO_VSA`) |
| Rejected | `num_inference_steps` outside 1-32, `guidance_scale` other than 1, a negative prompt, another `flow_shift` (HTTP 400) |

The pipeline reads `fastvideo_inference.json` at load and refuses a contract it
does not implement. It runs the DiT attention on `FASTVIDEO_VSA` (VSA2) by
itself; a server that explicitly configures another backend for it is refused
at startup, because that backend would run the student with dense attention.
Step counts other than 8 were not distilled for: 8 is the trained partition.

VSA2 runs on FastVideo's fused `vsa2_train` kernels when they are available on
an sm_100a / sm_103a GPU (B200, GB200, B300): point `FASTVIDEO_VSA2_TRAIN_DIR`
at a FastVideo checkout's `fastvideo-kernel/vsa2_train` (it builds on first
use with `nvcc` and `ninja`). Otherwise it runs its portable path (a torch
router and the shared Triton block-sparse kernel). The log line
`FastPAN2 VSA2 provider:` says which one ran;
`--diffusion-attention-config '{"per_role": {"pan2.joint": {"backend": "FASTVIDEO_VSA", "fastvideo_vsa_provider": "triton"}}}'`
forces the portable path.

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
vllm serve IFM/FastPAN2 --omni --port 8000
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
`guidance_scale` and `negative_prompt` unset; `-F "num_inference_steps=4"`
trades quality for speed.

Offline, with the shared examples:

```bash
python examples/offline_inference/text_to_video/text_to_video.py \
  --model IFM/FastPAN2 --prompt "$(cat prompt.json)" \
  --height 704 --width 1248 --num-frames 121 --output fastpan2_t2v.mp4

python examples/offline_inference/image_to_video/image_to_video.py \
  --model IFM/FastPAN2 --image first_frame.jpg --prompt "$(cat prompt.json)" \
  --height 704 --width 1248 --num-frames 121 --output fastpan2_i2v.mp4
```

## Verification

A 5 s request returns a 121-frame 704x1248 MP4 at 24 fps. The server log
shows `FASTVIDEO_VSA` resolved for `pan2.joint`, the `FastPAN2 VSA2 provider:`
line, and 8 denoising steps per request.

## Notes

- Memory: about 95 GiB (97,114 MiB reported by the worker) peak per GPU for 121 frames on one B300 (no offload).
- Latency (warm, 1x B300, 121 frames, 704x1248, text encoding, the forwards and
  VAE decode included, offline `Omni.generate`): 13.2 s with the fused
  `vsa2_train` kernels, 13.5 s on the portable path (8 forwards: about 7.7 s and
  8.2 s); 9.2 s at 4 forwards and 21.9 s at 16 (portable). End-to-end time is
  sensitive to host CPU load: a busy host added up to 6 s per request.
- The VAE decodes in bf16, as for PAN 2.
- Known limitations: CUDA only; no CFG parallelism or cache backend (the
  student has no guidance and nothing to cache); ring and all-gather sequence
  parallelism are refused, as for PAN 2.

## Supported features

| Feature | Status |
| --- | --- |
| Single GPU, resident | Validated (B300) |
| [Ulysses sequence parallelism](../../docs/user_guide/diffusion/parallelism/overview.md) | Runtime-checked with `--usp 2` (5 s T2V, portable path): output within the bf16 rounding band of 1 GPU; the 8 forwards took 6.6 s |
| FastVideo `vsa2_train` fused kernels | Used automatically when available (B300 validated); portable path otherwise |
| `num_inference_steps` other than 8 | 1-32 accepted (FastVideo's balanced partition); 4 and 16 run on B300, not distilled for |
| Tensor parallelism | Implemented as for PAN 2 (heads are sharded, VSA2 is per head); not validated |
| CFG parallelism, Cache-DiT, TeaCache | Refused at startup |
| Layerwise offload | Not validated |

## Qualification evidence

Measured on 1x B300 against the reference implementation (FastVideo PR #2124 at `2d8a3ae1`, all offloads off),
same prompt, seed 1234, 704x1248, 121 frames:

| Check | Result |
| --- | --- |
| VSA2 vs FastVideo `vsa2_train` kernel (random inputs, 3 geometries) | identical tile selection; output rel-L2 0.0024-0.0028 |
| T2V final latents vs FastVideo (8 steps) | cosine 0.970-0.986, fused and portable paths alike (FastVideo's own fused vs unfused kernels: 0.983) |
| T2V frames vs FastVideo (8 steps) | PSNR 24.9-28.2 dB, SSIM 0.89-0.93 (FastVideo fused vs unfused: 27.1 dB, 0.93) |
| I2V frames vs FastVideo (8 steps) | PSNR 39-41 dB, SSIM 0.98-0.99 |
| Warm latency, T2V 5 s, 1x B300, same host | vLLM-Omni 13.2 s (fused) / 13.5 s (portable), FastVideo 13.1 s |

The distilled 8-step sampler amplifies bf16 rounding, so outputs match the reference within the band its own kernel
variants span rather than bit for bit.
